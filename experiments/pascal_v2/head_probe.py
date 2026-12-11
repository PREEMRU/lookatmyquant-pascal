"""Isolated dispatch on this pack; loaded only by the benchmark process."""
import ctypes
from functools import lru_cache
import json
from pathlib import Path
import statistics
import sys

import torch
from safetensors.torch import load_file

from runtime_cuda.inkling.gemv import gemv_spec
from runtime_cuda.inkling.pascal_gemv import PascalFixedLUTStage
from runtime_cuda.qwen4.model import PackedQwen4LMHead

LIB = Path("../optimization-profile/v2/rtr_probe.so")


@lru_cache(maxsize=1)
def native():
    fn = ctypes.CDLL(str(LIB.resolve())).project
    fn.argtypes = [ctypes.c_int] + [ctypes.c_void_p]*5 + [ctypes.c_int]*2 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


def stage_candidate(ref, mats, *, arena_probe=False):
    dev = mats[0][2].device
    fixed = PascalFixedLUTStage.try_create(ref, mats, dev)
    if fixed is not None:
        return fixed
    if (torch.cuda.get_device_capability(dev) != (6,1) or ref.split_k != 1
            or (ref.BLOCK_M,ref.BLOCK_C,ref.num_warps) != (16,32,4 if arena_probe else 2)):
        return None
    prepared = []
    for fmt,m,codes,scales,lut in mats:
        if fmt not in ("rtr2","rtr3","rtr4"):
            return None
        bits = int(fmt[-1])
        _,_,g,_,hm,ch,_,_,_ = gemv_spec(fmt,lut)
        assert not hm and ref.n % ch == 0 and lut.numel() == 4096
        assert codes.is_contiguous() and codes.nbytes == m * ref.n * bits // 8 and codes.data_ptr() % 4 == 0
        assert scales.is_contiguous() and scales.dtype == torch.float16 and scales.numel() == m
        levels = (lut.half() if g > 1 else lut).float().contiguous()
        prepared.append((bits,codes,scales,levels,m))
    def call(x):
        assert x.is_contiguous() and x.dtype == torch.float32 and x.shape == (len(mats),ref.n)
        out = x.new_empty(ref.total)
        for i,(bits,codes,scales,levels,m) in enumerate(prepared):
            error = native()(bits,x.data_ptr()+i*ref.n*4,codes.data_ptr(),scales.data_ptr(),
                             levels.data_ptr(),out.data_ptr()+ref.offsets[i]*4,m,ref.n,
                             torch.cuda.current_stream(dev).cuda_stream)
            if error:
                raise RuntimeError(f"CUDA launch failed with code {error}")
        return out
    return call


def install(head):
    pairs = []
    buckets = iter(head.buckets)
    for group in head._fast_groups:
        if group["kind"] == "single":
            next(buckets)
            continue
        bs = [next(buckets) for _ in range(group["n_mats"])]
        mats = [(b["fmt"], b["m"], b["codes"], b["scales"], b["lut"]) for b in bs]
        ref = group["stage"]
        fast = stage_candidate(ref,mats)
        assert fast is not None, [b["fmt"] for b in bs]
        def dispatch(x, fast=fast, ref=ref):
            if x.ndim == 2 and x.is_contiguous():
                return fast(x)
            return ref(x)
        pairs.append((group,ref,dispatch))
    def switch(enabled):
        for group,ref,dispatch in pairs:
            group["stage"] = dispatch if enabled else ref
    return switch


def milliseconds(fn):
    for _ in range(3):
        fn()
    samples = []
    for _ in range(5):
        a,b = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(8):
            fn()
        b.record()
        b.synchronize()
        samples.append(a.elapsed_time(b)/8)
    return statistics.median(samples)


def compare(label, ref, fast, xs):
    if fast is None:
        print(json.dumps(dict(label=label, eligible=False)),flush=True)
        return
    errors = [int((ref(x).view(torch.int32) != fast(x).view(torch.int32)).sum()) for x in xs]
    print(json.dumps(dict(label=label, errors=errors,
                          ref_ms=milliseconds(lambda:ref(xs[0])),
                          fast_ms=milliseconds(lambda:fast(xs[0])))),flush=True)


def main():
    root = Path(sys.argv[1])
    dev = torch.device("cuda")
    torch.manual_seed(2612)
    torch.set_num_threads(6)
    head = PackedQwen4LMHead(root,load_file(root/"luts.safetensors",device="cuda"),dev)
    with torch.inference_mode():
        for group,bs in zip([g for g in head._fast_groups if g["kind"]=="stage"],
                            [head.buckets[1:9],head.buckets[9:]]):
            mats = [(b["fmt"],b["m"],b["codes"],b["scales"],b["lut"]) for b in bs]
            ref = group["stage"]
            xs = [torch.randn((len(mats),head.D),device=dev) for _ in range(4)]
            compare([m[0] for m in mats],ref,stage_candidate(ref,mats),xs)
        switch = install(head)
        xs = [torch.randn((1,head.D),device=dev).bfloat16() for _ in range(4)]
        switch(False)
        refs = [head(x) for x in xs]
        baseline = milliseconds(lambda:head(xs[0]))
        switch(True)
        errors = [int((ref.view(torch.int32)!=head(x).view(torch.int32)).sum()) for ref,x in zip(refs,xs)]
        fast = milliseconds(lambda:head(xs[0]))
        print(json.dumps(dict(label="full-head",errors=errors,ref_ms=baseline,fast_ms=fast,
                              proceed=not any(errors) and baseline-fast >= 6)),flush=True)


if __name__ == "__main__":
    main()
