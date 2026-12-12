"""Check actual layer-0 formats, widths and residual projections on CUDA."""
import json
from pathlib import Path
import traceback

import torch
from safetensors.torch import load_file
from runtime_cuda.qwen4.model import PackedQwen4Linear

root = Path(__file__).parent / "hf-metadata" / "3.5-10.6GB"
packed = load_file(root / "layer_00_packed.safetensors")
luts = load_file(root / "luts.safetensors")
gpu_luts = {key: value.cuda() for key, value in luts.items()}
linears = json.loads((root / "layer_00_meta.json").read_text())["linears"]
torch.set_num_threads(6)
torch.manual_seed(219)
failed = 0

with torch.inference_mode():
    for name, info in linears.items():
        key = f"lin.{name}."
        tensors = {field[len(key):]: value for field, value in packed.items() if field.startswith(key)}
        fmt, shape = info["fmt"], tuple(info["shape"])
        try:
            cpu = PackedQwen4Linear(fmt, shape, tensors, luts, torch.device("cpu"))
            gpu = PackedQwen4Linear(fmt, shape, tensors, gpu_luts, torch.device("cuda"))
            for length in (1, 8):
                x = (torch.randn(length, shape[1]) / shape[1] ** 0.5).bfloat16()
                wanted = cpu(x).float()
                got = gpu(x.cuda()).cpu().float()
                torch.testing.assert_close(got, wanted, atol=6e-5, rtol=0.01)
            print(f"PASS {name} {fmt} {shape} T=1,8", flush=True)
        except Exception as exc:
            failed += 1
            print(f"FAIL {name} {fmt} {shape}: {exc}", flush=True)
            traceback.print_exc()
raise SystemExit(bool(failed))
