"""Exact single-token packed GEMV with block-local lookup tables on SM 6.1."""

from functools import lru_cache
from pathlib import Path
import warnings

import torch

_CHUNK = {"lm4": 16, "lm5": 32, "lm6": 16, "lm8": 8}
_RTR_CHUNK = {"rtr2": 16, "rtr3": 32, "rtr4": 8}
_INT32_MAX = (1 << 31) - 1


@lru_cache(maxsize=1)
def _load_extension():
    try:
        from torch.utils.cpp_extension import load_inline

        return load_inline(
            name="lamq_cuda_pascal_fixed_lut",
            cpp_sources=[
                f"torch::Tensor {name}(torch::Tensor x, std::vector<int64_t> bits, "
                "std::vector<torch::Tensor> codes, std::vector<torch::Tensor> scales, "
                "std::vector<torch::Tensor> luts, std::vector<int64_t> rows);"
                for name in ("launch_pascal_gemv", "launch_pascal_rtr")
            ],
            cuda_sources=Path(__file__).with_suffix(".cu").read_text(),
            functions=["launch_pascal_gemv", "launch_pascal_rtr"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_61,code=sm_61"],
        )
    except (OSError, RuntimeError, ImportError) as exc:
        warnings.warn(f"Pascal CUDA GEMV unavailable, using Triton: {exc}", RuntimeWarning, stacklevel=2)
        return None


class _PascalGEMVStage:
    def __init__(self, module, mats, n, device):
        self.module = module
        self.n = n
        self.device = torch.device(device)
        self.bits = [int(fmt[-1]) for fmt, _, _, _, _ in mats]
        self.rows = [m for _, m, _, _, _ in mats]
        self.codes = [codes for _, _, codes, _, _ in mats]
        self.scales = [scales for _, _, _, scales, _ in mats]
        self.luts = [table for _, _, _, _, table in mats]

    def supports(self, x):
        return (x.device == self.device and x.dtype == torch.float32 and x.is_contiguous()
                and x.shape == (len(self.rows), self.n))


class PascalFixedLUTStage(_PascalGEMVStage):
    @classmethod
    def try_create(cls, stage, mats, device):
        # The warp-sized butterfly matches the reference reduction at this geometry.
        if (device.type != "cuda" or torch.cuda.get_device_capability(device) != (6, 1)
                or stage.split_k != 1
                or (stage.BLOCK_M, stage.BLOCK_C, stage.num_warps) != (16, 32, 2)):
            return None
        n = stage.n
        for fmt, m, codes, scales, table in mats:
            if fmt not in _CHUNK or m <= 0 or n <= 0 or n % _CHUNK[fmt] != 0:
                return None
            bits = int(fmt[2:])
            if (codes.dtype not in (torch.uint8, torch.uint32, torch.int32)
                    or codes.nbytes != m * n * bits // 8 or codes.data_ptr() % 4
                    or scales is None or scales.dtype != torch.float16 or scales.shape != (m,)
                    or table is None or table.dtype != torch.float32 or table.shape != (1 << bits,)
                    or not all(t.device == codes.device and t.is_contiguous() for t in (codes, scales, table))):
                return None
        module = _load_extension()
        return cls(module, mats, n, mats[0][2].device) if module is not None else None

    def __call__(self, x):
        return self.module.launch_pascal_gemv(x, self.bits, self.codes, self.scales, self.luts, self.rows)


class PascalRTRStage(_PascalGEMVStage):
    """Fixed-step RTR groups using the same scalar states as DenseStage."""

    @classmethod
    def try_create(cls, stage, mats, device):
        from .gemv import gemv_spec

        if (device.type != "cuda" or torch.cuda.get_device_capability(device) != (6, 1)
                or stage.split_k != 1
                or (stage.BLOCK_M, stage.BLOCK_C, stage.num_warps) != (16, 32, 2)
                or not 1 <= len(mats) <= 8):
            return None
        n = stage.n
        packed = []
        for fmt, m, codes, scales, table in mats:
            chunk = _RTR_CHUNK.get(fmt)
            if chunk is None or not 0 < m <= _INT32_MAX - 31 or n <= 0 or n % chunk:
                return None
            bits = int(fmt[-1])
            if (n * bits > _INT32_MAX or m * (n * bits // 32) > _INT32_MAX
                    or codes.dtype not in (torch.uint8, torch.uint32, torch.int32)
                    or codes.nbytes != m * n * bits // 8 or codes.data_ptr() % 4
                    or scales is None or scales.dtype != torch.float16 or scales.shape != (m,)
                    or table is None or table.dtype != torch.float32 or table.shape != (4096,)
                    or not all(t.device == codes.device and t.is_contiguous() for t in (codes, scales, table))):
                return None
            if codes.device.type != "cuda" or (device.index is not None and codes.device != device):
                return None
            if packed and codes.device != packed[0][2].device:
                return None
            lm, step, group, logk, mult, ref_chunk, _, state_width, _ = gemv_spec(fmt, table, unused=True)
            if (lm or step != bits or mult or logk != 12 or ref_chunk != chunk
                    or state_width != 12 + (group - 1) * bits):
                return None
            packed.append((fmt, m, codes, scales, table, group))
        module = _load_extension()
        if module is None:
            return None
        # The reference multitable packs each level to FP16 before accumulating in FP32.
        prepared = [(fmt, m, codes, scales, table.half().float() if group > 1 else table)
                    for fmt, m, codes, scales, table, group in packed]
        return cls(module, prepared, n, prepared[0][2].device)

    def __call__(self, x):
        return self.module.launch_pascal_rtr(x, self.bits, self.codes, self.scales, self.luts, self.rows)
