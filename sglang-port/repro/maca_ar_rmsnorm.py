"""Batched replay of the MACA 512-lane AR variance reduction for width 5120."""
import triton
import triton.language as tl


@triton.jit
def variance_ar512(Input, Out, SQUARE_INPUT: tl.constexpr = False):
    row = tl.program_id(0)
    lane = tl.arange(0, 512)
    acc = tl.full((512,), 0, tl.float32)
    for packet in tl.static_range(3):
        vec = packet * 512 + lane
        for component in tl.static_range(4):
            value = tl.load(Input + row * 5120 + vec * 4 + component,
                            vec < 1280, other=0)
            if SQUARE_INPUT:
                value = value.to(tl.float32)
                value = value * value
            acc = acc + value
    for span in tl.static_range(8, 5, -1):
        left, right = tl.split(tl.trans(tl.reshape(acc, (2, 1 << span))))
        acc = left + right
    for span in tl.static_range(5, -1, -1):
        left, right = tl.split(tl.reshape(acc, (1 << span, 2)))
        acc = left + right
    tl.store(Out + row, tl.sum(acc, 0) * (1.0 / 5120))
