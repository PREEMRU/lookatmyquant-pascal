import sys
import time
import traceback

import torch
import triton
import triton.language as tl


@triton.jit
def vector_add(x, y, out, N: tl.constexpr):
    index = tl.arange(0, N)
    tl.store(out + index, tl.load(x + index) + tl.load(y + index))


def probe(name, callback):
    try:
        callback()
        print(f"{name}: PASS", flush=True)
    except Exception as exc:
        print(f"{name}: FAIL ({type(exc).__name__}) {exc}", flush=True)
        traceback.print_exc()


def check_dtype(dtype):
    torch.manual_seed(912)
    x, y = [torch.randn(1024, 1024).to('cuda', dtype=dtype) for _ in range(2)]
    add = (x + y).cpu().float()
    ref_add = (x.cpu().float() + y.cpu().float()).to(dtype).float()
    torch.testing.assert_close(add, ref_add, atol=0, rtol=0)
    print(f"  add: matches CPU reference at {dtype}")
    reference = x.cpu().float() @ y.cpu().float()
    result = (x @ y).cpu().float()
    max_error = (result - reference).abs().max()
    torch.testing.assert_close(result, reference.to(dtype).float(), atol=0.005, rtol=0.012 if dtype is torch.bfloat16 else 0.001)
    for _ in range(4):
        x @ y
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(30):
        x @ y
    torch.cuda.synchronize()
    print(f"  GEMM 1024 max abs error vs FP32 CPU={max_error.item():.6g}; ms={(time.perf_counter()-start)*1000/30:.3f}")


def check_triton():
    x = torch.arange(256, device='cuda', dtype=torch.float32)
    y = torch.zeros_like(x)
    vector_add[(1,)](x, x, y, 256)
    torch.cuda.synchronize()
    torch.testing.assert_close(y, x * 2)


def check_qwen_kernel():
    from runtime_cuda.qwen4.model import qwen4_rms_norm
    x = torch.arange(256, device='cuda', dtype=torch.bfloat16).reshape(1, -1) / 8
    weight = torch.zeros(256, device=x.device, dtype=x.dtype)
    y = qwen4_rms_norm(x, weight)
    torch.cuda.synchronize()
    torch.testing.assert_close(y, (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)).to(x.dtype))


def check_h2d():
    for mib in (2, 128):
        src = torch.empty(mib * 2**20, dtype=torch.uint8, pin_memory=True)
        src.fill_(7)
        dst = torch.empty_like(src, device='cuda')
        dst.copy_(src, non_blocking=True)
        torch.cuda.synchronize()
        start = time.perf_counter()
        repeat = 40
        for _ in range(repeat):
            dst.copy_(src, non_blocking=True)
        torch.cuda.synchronize()
        print(f"  pinned H2D {mib} MiB: {src.nbytes*repeat/(time.perf_counter()-start)/1e9:.2f} GB/s")
        assert int(dst[-1]) == 7


def check_bf16_sdpa():
    q, k, v = [torch.randn((1, 2, 8, 64)).bfloat16().cuda() for _ in range(3)]
    attention = torch.nn.functional.scaled_dot_product_attention
    result = attention(q, k, v, is_causal=True).cpu()
    expected = attention(q.cpu().float(), k.cpu().float(), v.cpu().float(), is_causal=True).bfloat16()
    torch.testing.assert_close(result, expected, atol=0.004, rtol=0.02)


def check_bf16_conv():
    x = torch.randn((1, 64, 16)).bfloat16().cuda()
    w = torch.randn((64, 1, 4)).bfloat16().cuda()
    conv = torch.nn.functional.conv1d
    result = conv(x, w, groups=64).cpu()
    expected = conv(x.cpu().float(), w.cpu().float(), groups=64).bfloat16()
    torch.testing.assert_close(result, expected, atol=0.007, rtol=0.02)


if __name__ == '__main__':
    torch.set_num_threads(6)
    print(f"torch={torch.__version__}; build CUDA={torch.version.cuda}; triton={triton.__version__}; available={torch.cuda.is_available()}")
    print(f"GPU={torch.cuda.get_device_name()}; capability={torch.cuda.get_device_capability()}; wheel={torch.cuda.get_arch_list()}")
    print(f"BF16 native={torch.cuda.is_bf16_supported(including_emulation=False)}; with emulation={torch.cuda.is_bf16_supported()}")
    print(f"VRAM free/total bytes={torch.cuda.mem_get_info()}")
    if "triton" in sys.argv:
        probe("Triton vector addition", check_triton)
    elif "lamq" in sys.argv:
        probe("LookAtMyQuant Qwen4 RMSNorm", check_qwen_kernel)
    else:
        for tested_dtype in (torch.float32, torch.float16, torch.bfloat16):
            probe(str(tested_dtype), lambda: check_dtype(tested_dtype))
        probe("BF16 SDPA", check_bf16_sdpa)
        probe("BF16 depthwise conv1d", check_bf16_conv)
        probe("PCIe copy", check_h2d)
