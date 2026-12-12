import triton
import triton.language as tl

@triton.jit
def _q4_rmsnorm_kernel(
    X_ptr, W_ptr, Y_ptr,
    eps,
    G_SIZE: tl.constexpr,
    W_MOD: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    gid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    m = offs < G_SIZE
    x = tl.load(X_ptr + gid * G_SIZE + offs, mask=m, other=0.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / G_SIZE + eps)
    w_off = (gid % W_MOD) * G_SIZE + offs
    w = tl.load(W_ptr + w_off, mask=m, other=0.0).to(tl.float32)
    y = x * inv_rms * (1.0 + w)
    tl.store(Y_ptr + gid * G_SIZE + offs, y.to(tl.bfloat16), mask=m)

@triton.jit
def _q4_qsa_score_groups_kernel(
    IQ, K, POS, RANK, first_row, T, G,
    sqb, sqt, sqh, sqd, skb, skg, skd, sp,
    H: tl.constexpr, D: tl.constexpr, GS: tl.constexpr,
    BLOCK_H: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_G: tl.constexpr,
):
    row = tl.program_id(0)
    query = first_row + row
    b = (query // T).to(tl.int64)
    t = (query % T).to(tl.int64)
    g0 = tl.program_id(1) * BLOCK_G
    g = g0 + tl.arange(0, BLOCK_G)
    completed = (tl.load(POS + t * sp).to(tl.int64) + 1) // GS
    if g0 < completed:
        h = tl.arange(0, BLOCK_H)
        d = tl.arange(0, BLOCK_D)
        q_ptr = IQ + b * sqb + t * sqt
        q = tl.load(q_ptr + h[:, None] * sqh + d[None, :] * sqd,
                    (h[:, None] < H) & (d[None, :] < D), other=0.)
        k_ptr = K + b * skb + g.to(tl.int64) * skg
        k = tl.load(k_ptr[:, None] + d[None, :] * skd,
                    ((g < G) & (g < completed))[:, None] & (d[None, :] < D), other=0.)
        if q.dtype != k.dtype:
            q = q.to(tl.float32)
            k = k.to(tl.float32)
        dots = tl.dot(q, tl.trans(k), input_precision="ieee", out_dtype=tl.float32)
        score = tl.sum(tl.maximum(dots, 0.), axis=0)
        bits = tl.where(g < completed, score.to(tl.int32, bitcast=True), -1)
    else:
        bits = tl.full((BLOCK_G,), -1, tl.int32)
    # The signed high word orders every nonnegative FP32 score above padding.
    # The low word makes earlier IDs win ties, including ties among padding IDs.
    rank = (bits.to(tl.int64) << 32) | (G - 1 - g).to(tl.uint32).to(tl.int64)
    tl.store(RANK + row * G + g, rank, mask=g < G)

