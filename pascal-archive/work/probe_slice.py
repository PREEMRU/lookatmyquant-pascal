"""Measure selected real Qwen4 projections without a full checkpoint."""
import ctypes
import json
from pathlib import Path
import resource
import statistics
import time

import torch
from safetensors.torch import load_file

from runtime_cuda.format_metadata import PERIODIC_RTR_KSEQ, rtr_period_offsets
from runtime_cuda.inkling.formats import rht_in
from runtime_cuda.qwen4.model import _packed_matvec_or_matmul

root = Path(__file__).parent
sample = root / "hf-metadata" / "3.5-10.6GB"
ptr = ctypes.c_void_p
library = ctypes.CDLL(str(root / "pascal_rtr.so"))
launch = library.lamq_pascal_rtr_gemv
launch.argtypes = [ptr] * 6 + [ctypes.c_int] * 3 + [ptr]
launch.restype = ctypes.c_int
launch_lm = library.lamq_pascal_lm_gemv
launch_lm.argtypes = [ptr] * 5 + [ctypes.c_int] * 3 + [ptr]
launch_lm.restype = ctypes.c_int


def row_offsets(columns, fmt, device):
    period = PERIODIC_RTR_KSEQ[fmt]
    bases = torch.arange(columns // len(period) - 1, -1, -1, dtype=torch.int32)
    offsets = bases[:, None] * sum(period) + torch.tensor(rtr_period_offsets(period), dtype=torch.int32)
    return offsets.flatten().to(device)


def timed(function, samples, synchronize=lambda: None):
    function()
    synchronize()
    measurements = []
    for _ in range(samples):
        start = time.perf_counter()
        function()
        synchronize()
        measurements.append(time.perf_counter() - start)
    return statistics.median(measurements) * 1000


def run_gpu(codes, offsets, scales, lut, rotated, output):
    rows, words_per_row = codes.shape
    status = launch(
        codes.data_ptr(), offsets.data_ptr(), scales.data_ptr(), lut.data_ptr(),
        rotated.data_ptr(), output.data_ptr(), rows, rotated.numel(), words_per_row,
        torch.cuda.current_stream().cuda_stream,
    )
    if status:
        raise RuntimeError(f"CUDA launch returned {status}")
    return output


def run_lm(codes, bits, scales, lut, rotated, output):
    status = launch_lm(
        codes.data_ptr(), scales.data_ptr(), lut.data_ptr(), rotated.data_ptr(), output.data_ptr(),
        output.numel(), rotated.numel(), bits, torch.cuda.current_stream().cuda_stream,
    )
    if status:
        raise RuntimeError(f"CUDA LM launch returned {status}")
    return output


@torch.inference_mode()
def main():
    torch.set_num_threads(6)
    torch.manual_seed(219)
    meta = json.loads((sample / "head_meta.json").read_text())
    _, columns = meta["shape"]
    x = torch.randn(1, columns) / columns**0.5
    head = load_file(sample / "head_packed.safetensors")
    luts = load_file(sample / "luts.safetensors")
    reference = []
    prepared = []
    for info in meta["buckets"]:
        prefix = f"b{info['bucket']}."
        fmt, rows = info["fmt"], info["rows"]
        if fmt == "fp16":
            dense = head[prefix + "dense"]
            reference.append(lambda dense=dense: torch.nn.functional.linear(x, dense.float()))
            dense_gpu, x_gpu = dense.float().to("cuda"), x.to("cuda")
            prepared.append(lambda a=dense_gpu, b=x_gpu: torch.nn.functional.linear(b, a))
            continue
        codes = head[prefix + "codes"]
        scales = head[prefix + "scales"]
        signs = head[prefix + "s_in"].float()
        lut = head.get(prefix + "lut", luts.get(fmt))
        def evaluate(fmt=fmt, codes=codes, scales=scales, signs=signs, lut=lut, rows=rows):
            return torch.cat([
                _packed_matvec_or_matmul(x, fmt, c, s, lut, c.shape[0], columns, s_in=signs)
                for c, s in zip(codes.split(1024), scales.split(1024), strict=True)
            ], dim=-1)
        reference.append(evaluate)
        rotated = rht_in(x, signs).flatten()
        codes_gpu = codes.to("cuda").contiguous()
        scales_gpu = scales.to(device="cuda", dtype=torch.float32).contiguous()
        lut_gpu = lut.to(device="cuda", dtype=torch.float32).contiguous()
        act_gpu = rotated.to("cuda")
        out = torch.empty(rows, device="cuda")
        if fmt in PERIODIC_RTR_KSEQ:
            kernel, layout = run_gpu, row_offsets(columns, fmt, "cuda")
        else:
            kernel, layout = run_lm, int(fmt[2:])
        args = (codes_gpu, layout, scales_gpu, lut_gpu, act_gpu, out)
        prepared.append(lambda fn=kernel, args=args: fn(*args))
        wanted = evaluate().flatten()
        result = prepared[-1]().cpu()
        torch.testing.assert_close(result, wanted, atol=2e-6, rtol=2e-4)
        print(f"{prefix} {fmt} {rows}x{columns} max_abs={(result-wanted).abs().max().item():.7g}", flush=True)

    def torch_head():
        logits = torch.empty(meta["shape"][0])
        for bucket, evaluate in zip(meta["buckets"], reference, strict=True):
            rows = head[f"b{bucket['bucket']}.rows"].long()
            logits[rows] = evaluate()[0]
        return logits

    def cuda_head():
        return torch.cat([evaluate().reshape(-1) for evaluate in prepared])

    print(f"CPU all {meta['shape'][0]} logits (1024-row chunks, FP32 inputs): {timed(torch_head, 3):.1f} ms", flush=True)
    order = torch.cat([head[f"b{info['bucket']}.rows"].long() for info in meta["buckets"]])
    torch.testing.assert_close(cuda_head().cpu(), torch_head()[order], atol=2e-6, rtol=2e-4)
    print(f"CUDA all {meta['shape'][0]} logits (pre-rotated FP32 inputs, resident weights, bucket order): {timed(cuda_head, 20, torch.cuda.synchronize):.2f} ms", flush=True)
    sample_layer = load_file(sample / "layer_00_packed.safetensors")
    key = "lin.linear_attn.in_proj_qkv."
    codes = sample_layer[key + "codes"]
    scales = sample_layer[key + "scales"]
    signs = sample_layer[key + "s_in"].float()
    fmt = "rtr3"
    lut = sample_layer.get(key + "lut", luts[fmt])
    nrows = codes.shape[0]

    def cpu_qkv():
        return torch.cat([
            _packed_matvec_or_matmul(x, fmt, c, s, lut, c.shape[0], columns, s_in=signs)
            for c, s in zip(codes.split(1024), scales.split(1024), strict=True)
        ], dim=-1)

    gpu_args = (
        codes.to("cuda").contiguous(), row_offsets(columns, fmt, "cuda"),
        scales.float().to("cuda").contiguous(), lut.float().to("cuda").contiguous(),
        rht_in(x, signs).to("cuda").contiguous(), torch.empty(nrows, device="cuda"),
    )
    qkv_error = (run_gpu(*gpu_args).cpu() - cpu_qkv().flatten()).abs().max().item()
    torch.testing.assert_close(run_gpu(*gpu_args).cpu(), cpu_qkv().flatten(), atol=2e-6, rtol=2e-4)
    cpu_qkv_ms = timed(cpu_qkv, 10)
    cuda_qkv_ms = timed(lambda: run_gpu(*gpu_args), 30, torch.cuda.synchronize)
    print(f"Real layer 0 QKV {nrows}x{columns} {fmt}: CPU {cpu_qkv_ms:.1f} ms; CUDA {cuda_qkv_ms:.2f} ms; max_abs={qkv_error:.7g}", flush=True)
    print(f"GPU max allocated/reserved MiB: {torch.cuda.max_memory_allocated()/2**20:.1f}/{torch.cuda.max_memory_reserved()/2**20:.1f}", flush=True)
    print(f"Process RSS peak MiB incl. torch, samples, pinned data: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.1f}", flush=True)


if __name__ == "__main__":
    main()
