"""MACA AR-order 256-wide reduction for batched Q/K attention heads."""
import triton
import triton.language as tl


@triton.jit
def norm_ar_heads(Input, Weight, Output, EPS: tl.constexpr, LANES: tl.constexpr, LOG_LANES: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, LANES)
    acc = tl.full((LANES,), 0, tl.float32)
    for packet in tl.static_range(64 // LANES):
        k = (packet * LANES + lane) * 4
        for component in tl.static_range(4):
            value = tl.load(Input + row * 256 + k + component).to(tl.float32)
            acc = acc + value * value
    for stage in tl.static_range(LOG_LANES - 1, -1, -1):
        a, b = tl.split(tl.reshape(acc, (1 << stage, 2)))
        acc = a + b
    var = tl.sum(acc, 0) * (1.0 / 256)
    col = tl.arange(0, 256)
    x = tl.load(Input + row * 256 + col).to(tl.float32)
    w = tl.load(Weight + col).to(tl.float32)
    normalized = x * tl.rsqrt(var + EPS)
    tl.store(Output + row * 256 + col, normalized * (1.0 + w))


def normalize(x, weight, eps):
    assert x.is_contiguous() and x.ndim == 3 and x.shape[-1] == 256
    heads = x.shape[1]
    assert heads in (4, 24)
    lanes, log_lanes = (32, 5) if heads == 24 else (64, 6)
    out = x.new_empty(x.shape)
    norm_ar_heads[(x.shape[0] * heads,)](
        x, weight, out, eps, lanes, log_lanes, num_warps=1, enable_fp_fusion=False
    )
    return out
