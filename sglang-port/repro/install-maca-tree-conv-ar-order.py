"""Accumulate four-tap verification convolution in AR tap order."""
import sys
from pathlib import Path

p = Path(sys.argv[1]) / "python/sglang/kernels/ops/mamba/causal_conv1d_triton.py"
s = p.read_text()
anchor = "                acc += matrix_x * matrix_w\n\n                # move to parent"
assert s.count(anchor) == 1
s = s.replace(anchor, """                if KERNEL_WIDTH == 4:
                    if j == 0:
                        tap3 = matrix_x
                    elif j == 1:
                        tap2 = matrix_x
                    elif j == 2:
                        tap1 = matrix_x
                    else:
                        tap0 = matrix_x
                else:
                    acc += matrix_x * matrix_w

                # move to parent""")
a = s.index("                # move to parent", s.index("                        tap3 = matrix_x"))
b = s.index("\n        else:", a)
s = s[:b] + """
            if KERNEL_WIDTH == 4:
                acc += tap0 * w_col0
                acc += tap1 * w_col1
                acc += tap2 * w_col2
                acc += tap3 * w_col3
""" + s[b:]
compile(s, str(p), "exec")
p.write_text(s)
