import sys
from pathlib import Path

module = Path(sys.argv[1])
source = module.read_text()
before = "b_beta = 1.0 / (1.0 + tl.exp(-b_b))"
after = "b_beta = tl.sigmoid(b_b).to(b.dtype.element_ty).to(tl.float32)"
assert source.count(before) == 2
source = source.replace(before, after)
compile(source, str(module), "exec")
module.write_text(source)
