"""Batch BF16 projections using the observed MACA AR GEMV reduction tree."""
import torch
import triton
import triton.language as tl


@triton.jit
def _halve(accum, tiles: tl.constexpr, half: tl.constexpr):
    lo, hi = tl.split(tl.permute(tl.reshape(accum, (tiles, 2, half)), (0, 2, 1)))
    return lo + hi


@triton.jit
def _eight(tile, rows: tl.constexpr):
    ev, od = tl.split(tl.reshape(tile, (rows, 64, 4, 2)))
    e02, e13 = tl.split(tl.reshape(ev, (rows, 64, 2, 2)))
    o02, o13 = tl.split(tl.reshape(od, (rows, 64, 2, 2)))
    e0, e2 = tl.split(e02)
    e1, e3 = tl.split(e13)
    o0, o2 = tl.split(o02)
    o1, o3 = tl.split(o13)
    return e0, e1, e2, e3, o0, o1, o2, o3


@triton.jit
def _linear(X, W, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr, UNROLL: tl.constexpr, BLOCKS: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    lane = tl.arange(0, 64)
    even = tl.full((BM, BN, 64), 0, tl.float32)
    odd = tl.full((BM, BN, 64), 0, tl.float32)
    for block in range(BLOCKS):
        for offset in tl.static_range(UNROLL):
            group = block * UNROLL + offset
            base = group * 512 + lane * 8
            k = base[:, None] + tl.arange(0, 8)[None, :]
            x = tl.load(X + m[:, None, None] * K + k[None, :, :],
                        (m[:, None, None] < M) & (k[None, :, :] < K), 0).to(tl.float32)
            w = tl.load(W + n[:, None, None] * K + k[None, :, :],
                        (n[:, None, None] < N) & (k[None, :, :] < K), 0).to(tl.float32)
            x0, x1, x2, x3, x4, x5, x6, x7 = _eight(x, BM)
            w0, w1, w2, w3, w4, w5, w6, w7 = _eight(w, BN)
            even = even + x0[:, None, :] * w0[None, :, :]
            even = even + x1[:, None, :] * w1[None, :, :]
            even = even + x2[:, None, :] * w2[None, :, :]
            even = even + x3[:, None, :] * w3[None, :, :]
            odd = odd + x4[:, None, :] * w4[None, :, :]
            odd = odd + x5[:, None, :] * w5[None, :, :]
            odd = odd + x6[:, None, :] * w6[None, :, :]
            odd = odd + x7[:, None, :] * w7[None, :, :]
    accum = even + odd
    accum = _halve(accum, BM * BN * 4, 8)
    accum = _halve(accum, BM * BN * 4, 4)
    accum = _halve(accum, BM * BN * 4, 2)
    accum = _halve(accum, BM * BN * 4, 1)
    q02, q13 = tl.split(tl.reshape(accum, (BM * BN, 2, 2)))
    q0, q2 = tl.split(q02)
    q1, q3 = tl.split(q13)
    result = tl.reshape(q0 + (q1 + (q2 + q3)), (BM, BN))
    tl.store(Y + m[:, None] * N + n[None, :], result,
             (m[:, None] < M) & (n[None, :] < N))


def linear(x, weight, out, row_tile=2, col_tile=8, warps=4, unroll=2):
    m, k = x.shape
    n = weight.shape[0]
    assert x.is_contiguous() and weight.is_contiguous() and out.is_contiguous()
    assert weight.shape[1] == k and out.shape == (m, n)
    groups = triton.cdiv(k, 512)
    assert groups % unroll == 0
    _linear[(triton.cdiv(m, row_tile), triton.cdiv(n, col_tile))](
        x, weight, out, m, n, k, row_tile, col_tile, unroll, groups // unroll,
        num_warps=warps, enable_fp_fusion=False,
    )
    return out
