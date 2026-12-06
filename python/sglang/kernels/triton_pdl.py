"""PDL intrinsics used by Triton kernels with a non-PDL specialization."""

import triton
import triton.language as tl

try:
    from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait
except ImportError:
    # Older Triton dependency scanners resolve callees even in constexpr-dead
    # branches. These backends launch with PDL disabled.
    @triton.jit
    def gdc_wait():
        tl.static_assert(False, "PDL requires Triton CUDA GDC intrinsics")

    @triton.jit
    def gdc_launch_dependents():
        tl.static_assert(False, "PDL requires Triton CUDA GDC intrinsics")
