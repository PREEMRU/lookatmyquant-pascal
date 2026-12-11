"""A byte-bounded GPU LRU for immutable staged expert records."""

from __future__ import annotations

from bisect import bisect_left
from collections import OrderedDict

import torch


class PackedExpertCache:
    """Used under the staging pool lock, with GPU reuse ordered by a stream fence."""

    def __init__(self, device: torch.device, capacity: int, headroom: int):
        self.device = device
        self.capacity = capacity
        self.headroom = headroom
        self.hits = self.misses = self.hit_bytes = 0
        self.used = 0
        self._arena = None
        self._disabled = False
        self._ranges = [(0, capacity)]
        self._entries: OrderedDict[tuple[int, int], tuple[int, int]] = OrderedDict()
        self._stream = None
        self._ready = torch.cuda.Event()

    def ensure_allocated(self) -> bool:
        if self._arena is not None:
            return True
        if self._disabled or self.capacity <= 0:
            return False
        free, _ = torch.cuda.mem_get_info(self.device)
        if free < self.capacity + self.headroom:
            self._disabled = True
            return False
        try:
            self._arena = torch.empty(self.capacity, device=self.device, dtype=torch.uint8)
        except torch.cuda.OutOfMemoryError:
            self._disabled = True
            return False
        return True

    def wait(self, stream: torch.cuda.Stream) -> None:
        if self._stream is not None and self._stream != stream:
            stream.wait_event(self._ready)

    def record(self, stream: torch.cuda.Stream) -> None:
        self._ready.record(stream)
        self._stream = stream

    def lookup(self, key: tuple[int, int], record_size: int) -> torch.Tensor | None:
        entry = self._entries.get(key)
        if entry is None:
            self.misses += 1
            return None
        self._entries.move_to_end(key)
        self.hits += 1
        self.hit_bytes += record_size
        offset, size = entry
        return self._arena.narrow(0, offset, size)

    def put(self, key: tuple[int, int], source: torch.Tensor) -> None:
        size = source.numel()
        span = (size + 255) & ~255
        if span > self.capacity or key in self._entries:
            return
        while True:
            for i, (start, length) in enumerate(self._ranges):
                if length >= span:
                    if length == span:
                        del self._ranges[i]
                    else:
                        self._ranges[i] = (start + span, length - span)
                    self._arena.narrow(0, start, size).copy_(source, non_blocking=True)
                    self._entries[key] = (start, size)
                    self.used += span
                    return
            _, (start, evicted_size) = self._entries.popitem(last=False)
            released = (evicted_size + 255) & ~255
            self.used -= released
            self._release(start, released)

    def _release(self, start: int, size: int) -> None:
        i = bisect_left(self._ranges, (start, 0))
        if i and self._ranges[i - 1][0] + self._ranges[i - 1][1] == start:
            prior_start, prior_size = self._ranges.pop(i - 1)
            start, size = prior_start, prior_size + size
            i -= 1
        if i < len(self._ranges) and start + size == self._ranges[i][0]:
            _, next_size = self._ranges.pop(i)
            size += next_size
        self._ranges.insert(i, (start, size))

    def close(self) -> None:
        if self._stream is not None:
            self._ready.synchronize()
        self._arena = None
        self._entries.clear()
        self._ranges = [(0, self.capacity)]
        self._stream = None
        self.used = 0
