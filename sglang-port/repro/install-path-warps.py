import sys
from pathlib import Path
path = Path(sys.argv[1])
source = path.read_text()
start = source.index("    _gdn_tree_paths_kernel[")
end = source.index("    return o", start)
call = source[start:end]
assert call.count("num_warps=1") == 1
path.write_text(source[:start] + call.replace("num_warps=1", "num_warps=2") + source[end:])
