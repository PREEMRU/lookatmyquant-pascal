"""Single-request parity and wall-clock measurements, natural page cache. Run from repo root."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import time

import torch

from bench_qwen4 import process_io, process_memory
from runtime_cuda import eos_ids, open_model, stream_tokens
from runtime_cuda.qwen4.expert_cache import PackedExpertCache
from runtime_mlx.runtime import encode_prompt

ANCHOR = "Перечисли десять крупнейших планет и спутников Солнечной системы. Напиши пронумерованный список на русском."
CODE = "Напиши на Python функцию, которая объединяет пересекающиеся интервалы. Дай код и два примера."
SEASONS = "Объясни по-русски небольшими абзацами, почему сменяются времена года и почему расстояние до Солнца не является основной причиной."
CONTEXT = "Наблюдатели записывали высоту солнца, продолжительность дня и температуру на разных широтах. "
DEFAULT_CASES = ("anchor", "code", "context")
CASES = {
    "anchor": (ANCHOR, 128),
    "code": (CODE, 24),
    "context": (CONTEXT * 8 + SEASONS, 24),
    "long": (CONTEXT * 48 + SEASONS, 24),
}
CAPS = {"A": 512, "B": 768, "C": 1024}


def emit(**row):
    print(json.dumps(row, ensure_ascii=False), flush=True)


def digest(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def measure(model, tok, name, prompt, limit, cap, label):
    staging = model.target.layers[0].mlp.expert_staging
    if staging.device_cache is not None:
        staging.device_cache.close()
    torch.cuda.empty_cache()
    cache = PackedExpertCache(model.target.device, cap << 20, 1 << 30)
    staging.device_cache = cache
    ids = encode_prompt(tok, prompt, thinking=False)
    store = model.target.cold_store
    stop = eos_ids(model, tok)
    def counters():
        return dict(physical=process_io()["read_bytes"], logical=store.bytes_read,
                    cached=cache.hit_bytes, hits=cache.hits, misses=cache.misses)
    counters0 = counters()
    tokens, clocks = [], []
    device = model.target.device
    free_before_prefill = torch.cuda.mem_get_info(device)[0]
    torch.cuda.reset_peak_memory_stats(device)
    stats = {}
    start = time.perf_counter()
    for token in stream_tokens(model, ids, max_tokens=limit, eos_ids=stop, temperature=0.,
                               prefill_chunk=16, stats_out=stats):
        clocks.append(time.perf_counter())
        tokens.append(token)
        if len(tokens) == 1:
            counters1 = counters()
            free_after_prefill = torch.cuda.mem_get_info(device)[0]
            prefill_peak_allocated = torch.cuda.max_memory_allocated(device)
            prefill_peak_reserved = torch.cuda.max_memory_reserved(device)
            torch.cuda.reset_peak_memory_stats(device)
    counters2 = counters()
    free_after_decode = torch.cuda.mem_get_info(device)[0]
    decode_peak_allocated = torch.cuda.max_memory_allocated(device)
    decode_peak_reserved = torch.cuda.max_memory_reserved(device)
    intervals = [(b-a)*1000 for a,b in zip(clocks, clocks[1:])]
    allocated_cache_bytes = cache._arena.nbytes if cache._arena is not None else 0
    assert allocated_cache_bytes == cap << 20, (name, label, cap, allocated_cache_bytes)
    memory = process_memory()
    memory["torch_gpu_max_allocated_mib"] = max(prefill_peak_allocated, decode_peak_allocated) / 2**20
    memory["torch_gpu_max_reserved_mib"] = max(prefill_peak_reserved, decode_peak_reserved) / 2**20
    if name == "anchor":
        assert digest(tokens[:24]) == "1da288ba83a4e4aae6b11bac25a6aac5dc478e368de5ff8414e8f990352abd50"
    emit(case=name, arm=label, cache_mib=cap, input_ids=ids, ids=tokens, sha256=digest(tokens),
         epoch_finish=time.time(), cap=limit, eos=tokens[-1] in stop, steps_ms=intervals,
         ttft=clocks[0]-start, tps=1000/statistics.mean(intervals),
         p50=statistics.median(intervals), p95=sorted(intervals)[int(.95*(len(intervals)-1))],
         prefill={k:counters1[k]-counters0[k] for k in counters2},
         decode={k:counters2[k]-counters1[k] for k in counters2},
         input_tokens=len(ids), cache_allocated_bytes=allocated_cache_bytes, cache_used_bytes=cache.used,
         free_before_prefill_mib=free_before_prefill / 2**20,
         free_after_prefill_mib=free_after_prefill / 2**20,
         free_after_decode_mib=free_after_decode / 2**20,
         prefill_peak_allocated_mib=prefill_peak_allocated / 2**20,
         prefill_peak_reserved_mib=prefill_peak_reserved / 2**20,
         decode_peak_allocated_mib=decode_peak_allocated / 2**20,
         decode_peak_reserved_mib=decode_peak_reserved / 2**20, **memory)
    return tokens


def output_switch(target):
    from runtime_cuda.inkling.pascal_gemv import PascalFixedLUTStage
    changes = []
    torch.manual_seed(2612)
    with torch.inference_mode():
        for layer in target.layers:
            op = getattr(layer, "out_proj", None) or layer.o_proj
            ref = op._stage
            if ref is None:
                continue
            mats = [(op.fmt, op.m, op.codes, op.scales, op.lut)]
            fast = PascalFixedLUTStage.try_create(ref, mats, target.device)
            if fast is None:
                continue

            def dispatch(x, ref=ref, fast=fast):
                return fast(x) if fast.supports(x) else ref(x)

            for _ in range(2):
                x = torch.randn((1, op.n), device=target.device)
                assert torch.equal(fast(x).view(torch.int32), ref(x).view(torch.int32))
                xb = x.bfloat16()
                expected = op(xb)
                try:
                    op._stage = dispatch
                    assert torch.equal(op(xb).view(torch.int16), expected.view(torch.int16))
                finally:
                    op._stage = ref
            changes.append((op, ref, dispatch))
    emit(eligible_outputs=len(changes), formats=[op.fmt for op, _, _ in changes])
    assert changes

    def toggle(enabled):
        for op, ref, fast in changes:
            op._stage = fast if enabled else ref
    return toggle


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="../models/qwen4-5.3-13.5gb", type=Path)
    parser.add_argument("--order", default="ABCCBA")
    parser.add_argument("--fixed-cache", type=int, choices=CAPS.values(), help="Hold this cache size across arms.")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=DEFAULT_CASES)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--joint", action="store_true", help="B=head + fixed outputs + 1024 MiB cache vs A=512.")
    mode.add_argument("--head", action="store_true", help="A=stock head, B=isolated prototype. Both caches 512 MiB.")
    args = parser.parse_args()
    if (args.head or args.joint) and (set(args.order) != {"A","B"} or args.fixed_cache):
        parser.error("Use --order ABBA or BAAB with a pilot and omit --fixed-cache.")
    torch.set_num_threads(6)
    emit(flags={k:v for k,v in os.environ.items() if k.startswith("LAMQ")}, **vars(args) | {"model":str(args.model)})
    start = time.perf_counter()
    with open_model(args.model, device="cuda", router_mode="stock", global_kv="bf16") as (model,tok):
        torch.cuda.synchronize()
        assert model.target.active_router_mode == "stock"
        assert sum(getattr(getattr(layer,"qkvz_fused",None),"pascal_stage",None) is not None
                   for layer in model.target.layers) == 28
        head_groups = getattr(model.target.lm_head, "_fast_groups", ())
        emit(load_s=time.perf_counter()-start,
             pascal_head_groups=sum(g.get("pascal_stage") is not None for g in head_groups),
             pascal_output_projections=sum(
                 (getattr(layer, "out_proj", None) or layer.o_proj)._pascal_stage is not None
                 for layer in model.target.layers
             ),
             **process_memory())
        if args.head or args.joint:
            from head_probe import install
            switch = install(model.target.lm_head)
        if args.joint:
            outputs = output_switch(model.target)
        warm = measure(model,tok,"warmup","Сколько будет 17 × 23? Ответь одним числом.",8,512,"A")
        assert tok.decode(warm,skip_special_tokens=True).strip() == "391"
        for case in args.cases:
            reference = None
            for label in args.order:
                if args.head or args.joint:
                    switch(label == "B")
                capacity = args.fixed_cache or (512 if args.head else CAPS[label])
                if args.joint:
                    outputs(label == "B")
                    capacity = 1024 if label == "B" else 512
                result = measure(model,tok,case,*CASES[case],capacity,label)
                if reference is None:
                    reference = result
                assert result == reference, (case,label)


if __name__ == "__main__":
    main()
