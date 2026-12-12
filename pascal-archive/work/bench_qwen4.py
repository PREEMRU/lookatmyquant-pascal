"""Measure full LookAtMyQuant Qwen4 generation on the local CUDA device."""
import argparse
import json
from pathlib import Path
import resource
import subprocess
import time

import torch

from runtime_cuda import eos_ids, open_model, stream_tokens
from runtime_mlx.runtime import encode_prompt


def process_io():
    with open("/proc/self/io") as status:
        return {key: int(value) for key, value in (line.split(":") for line in status)}


def gpu_mib():
    info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    return int(info.splitlines()[0])


def process_memory():
    with open("/proc/self/status") as status:
        rows = (line.split(":") for line in status if line.startswith(("VmRSS:", "VmHWM:", "VmSwap:")))
        host = {key + "_mib": int(value.strip().split()[0]) / 1024 for key, value in rows}
    return host | {
        "torch_gpu_allocated_mib": torch.cuda.memory_allocated() / 2**20,
        "torch_gpu_reserved_mib": torch.cuda.memory_reserved() / 2**20,
        "torch_gpu_max_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "torch_gpu_max_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "gpu_total_system_used_mib": gpu_mib(),
    }


def emit(record):
    print(json.dumps(record, ensure_ascii=False), flush=True)


def measure(loaded, tokenizer, prompt, count, label):
    stop = eos_ids(loaded, tokenizer)
    ids = encode_prompt(tokenizer, prompt, thinking=False)
    store = loaded.target.cold_store
    baseline = process_io()
    expert_bytes, misses, hits = store.bytes_read, store.misses, store.hits
    stats = {}
    tokens = []
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for token in stream_tokens(
        loaded, ids, max_tokens=count, eos_ids=stop, temperature=0.0, prefill_chunk=16, stats_out=stats,
    ):
        tokens.append(token)
        if len(tokens) == 1:
            emit({"phase": label + "_first_token", "elapsed_s": time.perf_counter() - start, "token": token})
    seconds = time.perf_counter() - start
    io_end = process_io()
    emit({
        "phase": label,
        "router_mode": loaded.target.active_router_mode,
        "total_inference_s": seconds,
        "stats": stats,
        "output": tokenizer.decode(tokens, skip_special_tokens=True),
        "token_ids": tokens,
        "expert_cache_hits": store.hits - hits,
        "expert_cache_misses": store.misses - misses,
        "expert_pread_mb": (store.bytes_read - expert_bytes) / 1e6,
        "expert_cache_mib": store.cur_bytes / 2**20,
        "process_storage_read_mb": (io_end["read_bytes"] - baseline["read_bytes"]) / 1e6,
        "process_storage_write_mb": (io_end["write_bytes"] - baseline["write_bytes"]) / 1e6,
        "process_read_calls_bytes_mb": (io_end["rchar"] - baseline["rchar"]) / 1e6,
        **process_memory(),
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--tokens", type=int, default=24)
    parser.add_argument("--stock-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(6)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA preflight failed")
    emit({"phase": "before_load", "gpu": torch.cuda.get_device_name(), **process_memory()})
    start = time.perf_counter()
    before = process_io()
    with open_model(args.checkpoint, device="cuda", router_mode="stock", global_kv="bf16") as (loaded, tokenizer):
        torch.cuda.synchronize()
        emit({"phase": "loaded", "load_s": time.perf_counter() - start,
              "storage_read_mb": (process_io()["read_bytes"] - before["read_bytes"]) / 1e6, **process_memory()})
        measure(loaded, tokenizer, "Сколько будет 17 × 23? Ответь одним числом.", 8, "stock_first")
        prompt = "Перечисли десять крупнейших планет и спутников Солнечной системы. Напиши пронумерованный список на русском."
        measure(loaded, tokenizer, prompt, args.tokens, "stock_benchmark")
        if not args.stock_only and "fast" in loaded.target.router_modes:
            loaded.target.set_router_mode("fast")
            measure(loaded, tokenizer, prompt, args.tokens, "fast_benchmark")
    emit({"phase": "done", "resource_max_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024})


if __name__ == "__main__":
    main()
