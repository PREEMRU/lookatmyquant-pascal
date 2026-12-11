"""Small reusable pinned D2H transfer for split-MoE routing."""

from threading import Lock

import torch


class RouteHandoff:
    def __init__(self, device: torch.device, experts_per_token: int, mode: str):
        self.mode = mode
        self._lock = Lock()
        self._host = torch.empty((1, experts_per_token), dtype=torch.long, pin_memory=True)
        self._complete = torch.cuda.Event()
        self._router_ready = torch.cuda.Event()
        self._copy_stream = torch.cuda.Stream(device=device)

    def launch_and_read(self, indices: torch.Tensor, enqueue_shared):
        if self.mode == "sync":
            routes = indices.cpu()[0].tolist()
            return routes, enqueue_shared()
        with self._lock:
            if self.mode == "separate":
                self._router_ready.record(torch.cuda.current_stream(indices.device))
                self._copy_stream.wait_event(self._router_ready)
                with torch.cuda.stream(self._copy_stream):
                    self._host.copy_(indices, non_blocking=True)
                    self._complete.record(self._copy_stream)
            else:
                self._host.copy_(indices, non_blocking=True)
                self._complete.record(torch.cuda.current_stream(indices.device))
            try:
                work = enqueue_shared()
            finally:
                # The source stays alive here until the pinned read has finished.
                self._complete.synchronize()
            return self._host[0].tolist(), work
