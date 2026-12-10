"""Opt-in metrics for a single Qwen4 benchmark request."""
from collections import defaultdict
from contextlib import closing, nullcontext
from dataclasses import asdict
from pathlib import Path
import time

import torch

from ..inkling.tuning import gpu_info, tuning_for


_MAX_TRACE_RECORDS = 16_384


def _proc_fields(path, wanted, multiplier=1):
    try:
        lines = Path(path).read_text().splitlines()
    except OSError:
        return {}
    fields = {}
    for line in lines:
        name, _, value = line.partition(":")
        if name in wanted:
            fields[name] = int(value.split()[0]) * multiplier
    return fields


def _storage():
    return _proc_fields("/proc/self/io", {"read_bytes", "write_bytes", "rchar", "wchar"})


def measure_tokens(target, tokens, *, trace_steps=0, nvtx=False):
    """Consume and close the stream, attributing work to the next emitted token."""
    device = target.device
    cuda = device.type == "cuda"
    if nvtx and not cuda:
        raise ValueError("--qwen4-nvtx requires a CUDA device")
    layers = {"prefill": defaultdict(lambda: [0, 0, 0]), "decode": defaultdict(lambda: [0, 0, 0])}
    storage = {"prefill": {}, "decode": {}}
    trace = []
    dropped_trace_records = 0
    output = []
    intervals = []
    store = target.cold_store

    def observe(layer, expert, bytes_read):
        nonlocal dropped_trace_records
        phase = "decode" if output else "prefill"
        counters = layers[phase][layer]
        counters[0] += 1
        counters[1] += bool(bytes_read)
        counters[2] += bytes_read
        if len(output) < trace_steps:
            if len(trace) < _MAX_TRACE_RECORDS:
                trace.append({"step": len(output), "layer": layer, "expert": expert, "read_bytes": bytes_read})
            else:
                dropped_trace_records += 1

    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    before = _storage()
    previous_observer = None
    if store is not None:
        previous_observer = store.read_observer
        store.read_observer = observe
    start = time.perf_counter()
    last = start
    try:
        with closing(tokens):
            while True:
                phase = "decode" if output else "prefill"
                scope = torch.cuda.nvtx.range(f"qwen4:{phase}") if nvtx else nullcontext()
                with scope:
                    token = next(tokens, None)
                if token is None:
                    break
                now = time.perf_counter()
                intervals.append(now - last)
                last = now
                if not output:
                    after = _storage()
                    storage["prefill"] = {key: value - before[key] for key, value in after.items() if key in before}
                    before = after
                output.append(token)
    finally:
        if store is not None:
            store.read_observer = previous_observer
    if output:
        storage["decode"] = {key: value - before[key] for key, value in _storage().items() if key in before}

    phases = {}
    for phase, rows in layers.items():
        phases[phase] = {
            "cold_requests": sum(row[0] for row in rows.values()),
            "cold_misses": sum(row[1] for row in rows.values()),
            "expert_read_bytes": sum(row[2] for row in rows.values()),
            "process_io": storage[phase],
            "layers": [
                {"layer": layer, "cold_requests": row[0], "cold_misses": row[1], "expert_read_bytes": row[2]}
                for layer, row in sorted(rows.items())
            ],
        }
    device_data = {"device": str(device)}
    memory = {"process_bytes": _proc_fields("/proc/self/status", {"VmRSS", "VmHWM", "VmSwap"}, 1024)}
    if cuda:
        device_data.update(gpu=asdict(gpu_info(device)), tuning=asdict(tuning_for(device)))
        memory.update(
            cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
            cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
        )
    return output, {
        "token_intervals_seconds": intervals,
        "phases": phases,
        "expert_trace": trace,
        "trace_steps": trace_steps,
        "dropped_trace_records": dropped_trace_records,
        "device": device_data,
        "memory": memory,
        "router_mode": target.active_router_mode,
        "configured_kv_mode": target.kv_mode,
    }
