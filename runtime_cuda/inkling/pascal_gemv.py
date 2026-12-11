"""Exact single-token fixed-rate GEMV with a block-local LUT on SM 6.1."""

from functools import lru_cache
from pathlib import Path
import warnings

import torch

_CHUNK = {"lm4": 16, "lm5": 32, "lm6": 16, "lm8": 8}


@lru_cache(maxsize=1)
def _load_extension():
    try:
        from torch.utils.cpp_extension import load_inline

        return load_inline(
            name="lamq_cuda_pascal_fixed_lut",
            cpp_sources=(
                "torch::Tensor launch_pascal_gemv(torch::Tensor x, std::vector<int64_t> bits, "
                "std::vector<torch::Tensor> codes, std::vector<torch::Tensor> scales, "
                "std::vector<torch::Tensor> luts, std::vector<int64_t> rows);"
            ),
            cuda_sources=Path(__file__).with_suffix(".cu").read_text(),
            functions=["launch_pascal_gemv"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_61,code=sm_61"],
        )
    except (OSError, RuntimeError, ImportError) as exc:
        warnings.warn(f"Pascal CUDA GEMV unavailable, using Triton: {exc}", RuntimeWarning, stacklevel=2)
        return None


class PascalFixedLUTStage:
    def __init__(self, module, mats, n, device):
        self.module = module
        self.n = n
        self.device = torch.device(device)
        self.bits = [int(fmt[2:]) for fmt, _, _, _, _ in mats]
        self.rows = [m for _, m, _, _, _ in mats]
        self.codes = [codes for _, _, codes, _, _ in mats]
        self.scales = [scales for _, _, _, scales, _ in mats]
        self.luts = [table for _, _, _, _, table in mats]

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

    def supports(self, x):
        return (x.device == self.device and x.dtype == torch.float32 and x.is_contiguous()
                and x.shape == (len(self.rows), self.n))

    def __call__(self, x):
        return self.module.launch_pascal_gemv(x, self.bits, self.codes, self.scales, self.luts, self.rows)
