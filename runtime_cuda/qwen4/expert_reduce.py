"""Ordered BF16 reduction for single-token split Qwen4 MoE."""

import torch
import triton
import triton.language as tl


@triton.jit
def _ordered_bf16_expert_reduce(EXPERTS, WEIGHTS, SHARED, OUT, H, K: tl.constexpr, BLOCK: tl.constexpr):
    cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < H
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for expert in tl.static_range(K):
        values = tl.load(EXPERTS + expert * H + cols, mask=mask, other=0).to(tl.float32)
        weight = tl.load(WEIGHTS + expert).to(tl.float32)
        weighted = (values * weight).to(tl.bfloat16).to(tl.float32)
        acc = (acc + weighted).to(tl.bfloat16).to(tl.float32)
    shared = tl.load(SHARED + cols, mask=mask, other=0).to(tl.float32)
    tl.store(OUT + cols, (acc + shared).to(tl.bfloat16), mask=mask)


def ordered_expert_reduce(
    rows: list[torch.Tensor], weights: list[torch.Tensor], shared: torch.Tensor,
) -> torch.Tensor:
    """Reduce expert rows and route weights in their supplied expert-ID order."""
    experts = torch.cat(rows) if len(rows) > 1 else rows[0].contiguous()
    ordered_weights = torch.cat(weights) if len(weights) > 1 else weights[0].contiguous()
    shared = shared.contiguous()
    out = torch.empty_like(shared)
    width = shared.shape[-1]
    with torch.cuda.device(experts.device):
        _ordered_bf16_expert_reduce[(triton.cdiv(width, 256),)](
            experts, ordered_weights, shared, out, width, len(rows), 256, num_warps=4, enable_fp_fusion=False,
        )
    return out
