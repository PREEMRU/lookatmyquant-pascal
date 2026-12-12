"""Test the unmodified upstream packed linear on real layer-0 weights."""
from pathlib import Path
import time

import torch
from safetensors.torch import load_file
from runtime_cuda.qwen4.model import PackedQwen4Linear

root = Path(__file__).parent / "hf-metadata" / "3.5-10.6GB"
key = "lin.linear_attn.in_proj_qkv."
packed = load_file(root / "layer_00_packed.safetensors")
format_luts = load_file(root / "luts.safetensors")
tensors = {name[len(key):]: value for name, value in packed.items() if name.startswith(key)}
torch.set_num_threads(6)
torch.manual_seed(219)
fmt, shape = "rtr3", (8192, 2048)
cpu = PackedQwen4Linear(fmt, shape, tensors, format_luts, torch.device("cpu"))
gpu = PackedQwen4Linear(fmt, shape, tensors, {k: v.cuda() for k, v in format_luts.items()}, torch.device("cuda"))

with torch.inference_mode():
    for length in (1, 8):
        x = (torch.randn(length, shape[1]) / shape[1] ** 0.5).bfloat16()
        wanted = cpu(x).float()
        x_gpu = x.cuda()
        got = gpu(x_gpu).cpu().float()
        torch.testing.assert_close(got, wanted, atol=6e-5, rtol=0.01)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(10):
            gpu(x_gpu)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 100
        print(f"Upstream packed QKV of shape {shape}, T={length}: PASS, max_abs={(wanted-got).abs().max().item():.7g}, {elapsed:.3f} ms")
