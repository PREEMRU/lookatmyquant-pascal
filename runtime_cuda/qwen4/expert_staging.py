"""One bounded pinned upload per layer for single-token split MoE."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from math import prod
from threading import Lock

import numpy as np
import torch

from .codec import _COLD_PART_DTYPES, ColdExpertBlobStore, rtr_wpr, unpack_signs_np


_TORCH_DTYPES = {
    "uint8": torch.uint8, "int8": torch.int8, "int32": torch.int32, "uint32": torch.uint32,
    "float16": torch.float16, "float32": torch.float32,
}
_SLOT_BYTES = 16 << 20
_VRAM_HEADROOM = 1 << 30
GROUPED_STAGED_FORMATS = frozenset(("rtr3", "rtr4"))


@dataclass(frozen=True, slots=True)
class _Part:
    side: str
    name: str
    offset: int
    size: int
    dtype: torch.dtype
    shape: tuple[int, ...]

    def view(self, buffer: torch.Tensor) -> torch.Tensor:
        return buffer.narrow(0, self.offset, self.size).view(self.dtype).reshape(self.shape)


@dataclass(frozen=True, slots=True)
class _Record:
    expert: int
    start: int
    size: int
    formats: tuple[str, str]
    parts: tuple[_Part, ...]
    signs: tuple[_Part, ...]
    end: int


@dataclass(slots=True)
class _Slot:
    host: memoryview
    pinned: torch.Tensor
    device: torch.Tensor
    copied: torch.cuda.Event
    consumed: torch.cuda.Event
    stream: torch.cuda.Stream | None = None


@dataclass(frozen=True, slots=True)
class StagedProjection:
    side: str
    fmt: str
    experts: list[int]
    codes: torch.Tensor
    scales: torch.Tensor
    offsets: torch.Tensor


class ColdExpertStaging:
    """Two model-wide slots; a lease spans upload and all dependent kernels."""

    def __init__(self, store: ColdExpertBlobStore, device: torch.device, slot_bytes: int = _SLOT_BYTES):
        self.store = store
        self.device = device
        self.slot_bytes = slot_bytes
        self._lock = Lock()
        self._slots: list[_Slot] = []
        self._next_slot = 0
        self._disabled = False
        self._closed = False

    def _plan(self, layer: int, expert: int, start: int, hidden: int, inner: int) -> _Record | None:
        layout, file_size = self.store.record_layout(layer, expert)
        offset, size = layout["offset"], layout["nbytes"]
        if offset < 0 or size <= 0 or offset + size > file_size:
            raise ValueError(f"invalid file extent for cold expert {(layer, expert)}")

        start = (start + 255) & ~255
        end = start + size
        pos = start
        sign_pos = (end + 3) & ~3
        parts, signs = [], []
        keys = set()
        for field in layout["parts"]:
            side, name, dtype = field["side"], field["name"], field["dtype"]
            shape = tuple(field["shape"])
            itemsize = np.dtype(_COLD_PART_DTYPES[dtype]).itemsize
            nb = field["nbytes"]
            if (side not in ("gu", "dn") or (side, name) in keys or any(dim < 0 for dim in shape)
                    or nb != prod(shape) * itemsize or pos + nb > end):
                raise ValueError(f"invalid {side}.{name} layout for cold expert {(layer, expert)}")
            keys.add((side, name))
            alignment = max(itemsize, 4) if name == "codes" else itemsize
            if pos % alignment:
                return None
            parts.append(_Part(side, name, pos, nb, _TORCH_DTYPES[dtype], shape))
            if name in ("s_in_bits", "s_out_bits"):
                width = inner if name == "s_in_bits" else (2 * inner if side == "gu" else hidden)
                if dtype != "uint8" or len(shape) != 1 or nb < (width + 7) // 8:
                    raise ValueError(f"invalid {side}.{name} signs for cold expert {(layer, expert)}")
                signs.append(_Part(side, name[:-5], sign_pos, width * 4, torch.float32, (width,)))
                sign_pos += width * 4
            pos += nb
        if pos != end:
            return None  # The reference reader also accepts records with trailing padding.
        return _Record(expert, start, size, (layout["gu_fmt"], layout["dn_fmt"]),
                       tuple(parts), tuple(signs), max(end, sign_pos))

    @staticmethod
    def _pack_projection_offsets(slot, rows, staged, hidden, inner, end, projections) -> int:
        groups = {}
        eligible = 0
        for row in rows:
            if not all(fmt in GROUPED_STAGED_FORMATS for fmt in row.formats):
                continue
            row_parts = []
            for side, fmt, m, n in zip(("gu", "dn"), row.formats, (2 * inner, hidden), (hidden, inner)):
                data = staged[row.expert][side]
                codes, scales = data["codes"], data["scales"]
                if (codes.dtype not in (torch.int32, torch.uint32, torch.uint8)
                        or scales.dtype not in (torch.float16, torch.float32)
                        or codes.nbytes != m * rtr_wpr(n, fmt) * 4 or scales.numel() != m):
                    break
                code_dtype = torch.int32 if codes.dtype == torch.uint8 else codes.dtype
                code_offset = codes.storage_offset() * codes.element_size() // 4
                row_parts.append(((side, fmt, code_dtype, scales.dtype), code_offset, scales.storage_offset()))
            if len(row_parts) != 2:
                continue
            eligible += 1
            for key, code_offset, scale_offset in row_parts:
                groups.setdefault(key, []).append((row.expert, code_offset, scale_offset))
        if eligible < 2:
            return end

        start = (end + 3) & ~3
        if start + eligible * 16 > len(slot.host):
            return end  # The per-expert staged projections can still use the slab.
        for (side, fmt, code_dtype, scale_dtype), members in groups.items():
            experts, codes, scales = zip(*members)
            n = len(members)
            host_offsets = np.frombuffer(slot.host, dtype=np.int32, count=2 * n, offset=start).reshape(2, n)
            host_offsets[0] = codes
            host_offsets[1] = scales
            device_offsets = slot.device.narrow(0, start, 8 * n).view(torch.int32).reshape(2, n)
            projections.append(StagedProjection(side, fmt, list(experts), slot.device.view(code_dtype),
                                                slot.device.view(scale_dtype), device_offsets))
            start += 8 * n
        return start

    def _allocate(self) -> bool:
        if self._slots:
            return True
        free, _ = torch.cuda.mem_get_info(self.device)
        if free < _VRAM_HEADROOM + 2 * self.slot_bytes:
            self._disabled = True
            return False
        slots = []
        try:
            for _ in range(2):
                pinned = torch.empty(self.slot_bytes, dtype=torch.uint8, pin_memory=True)
                gpu = torch.empty_like(pinned, device=self.device)
                slots.append(_Slot(memoryview(pinned.numpy()), pinned, gpu, torch.cuda.Event(), torch.cuda.Event()))
        except torch.cuda.OutOfMemoryError:
            self._disabled = True
            return False
        self._slots = slots
        return True

    @contextmanager
    def batch(
        self, layer: int, experts: list[int], hidden: int, inner: int, *,
        projections: list[StagedProjection] | None = None,
    ):
        """Yield per-expert CUDA views valid until this lease exits, or an empty mapping for fallback."""
        with self._lock:
            if self._closed:
                raise RuntimeError("cold expert staging is closed")
            if self._disabled or not experts:
                yield {}
                return

            rows = []
            end = 0
            for expert in experts:
                row = self._plan(layer, expert, end, hidden, inner)
                if row is None or row.end > self.slot_bytes:
                    yield {}
                    return
                rows.append(row)
                end = row.end
            if not self._allocate():
                yield {}
                return

            slot = self._slots[self._next_slot]
            self._next_slot ^= 1
            stream = torch.cuda.current_stream(self.device)
            if slot.stream is not None:
                # The CPU may write the pinned slab as soon as DMA completes.
                slot.copied.synchronize()
                if slot.stream != stream:
                    stream.wait_event(slot.consumed)

            staged = {}
            for row in rows:
                dest = slot.host[row.start:row.start + row.size]
                if self.store.raw_records:
                    self.store.read_expert_into(layer, row.expert, dest)
                    raw = {"gu": {}, "dn": {}}
                else:
                    raw = self.store.get_expert_raw(layer, row.expert, into=dest)
                expert_tensors = {"gu": {}, "dn": {}}
                for part in row.parts:
                    expert_tensors[part.side][part.name] = part.view(slot.device)
                    if self.store.raw_records and part.name in ("s_in_bits", "s_out_bits"):
                        raw[part.side][part.name] = np.frombuffer(slot.host, dtype=np.uint8,
                                                               count=part.size, offset=part.offset)
                for part in row.signs:
                    expanded = np.frombuffer(slot.host, dtype=np.float32, count=part.shape[0], offset=part.offset)
                    expanded[:] = unpack_signs_np(raw[part.side][part.name + "_bits"], part.shape[0])
                    expert_tensors[part.side][part.name] = part.view(slot.device)
                staged[row.expert] = expert_tensors

            if projections is not None:
                end = self._pack_projection_offsets(slot, rows, staged, hidden, inner, end, projections)
            slot.device[:end].copy_(slot.pinned[:end], non_blocking=True)
            slot.copied.record(stream)
            slot.stream = stream
            try:
                yield staged
            finally:
                slot.consumed.record(stream)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            for slot in self._slots:
                if slot.stream is not None:
                    slot.consumed.synchronize()
            self._slots.clear()
