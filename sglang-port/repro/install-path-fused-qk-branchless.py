import sys
from pathlib import Path

path = Path(sys.argv[1])
source = path.read_text()
marker = "@triton.jit\ndef _gdn_tree_paths_kernel("
normalizer = """@triton.jit
def _normalize_tree_qk(q, k, q_dst, k_dst, qt, qh, kt, kh,
                       H: tl.constexpr, K: tl.constexpr, BK: tl.constexpr):
    token, head = tl.program_id(0), tl.program_id(1)
    col = tl.arange(0, BK)
    xq = tl.load(q + token * qt + head * qh + col, col < K, other=0).to(tl.float32)
    xk = tl.load(k + token * kt + head * kh + col, col < K, other=0).to(tl.float32)
    qn = xq / tl.sqrt(tl.sum(xq * xq) + 1e-6)
    kn = xk / tl.sqrt(tl.sum(xk * xk) + 1e-6)
    offset = (token * H + head) * K + col
    tl.store(q_dst + offset, qn, col < K)
    tl.store(k_dst + offset, kn, col < K)


"""
assert source.count(marker) == 1
source = source.replace(marker, normalizer + marker)
start = source.index("def _gdn_tree_paths_kernel(")
end = source.index("def _gdn_tree_wy_kernel(", start)
section = source[start:end]
for name in ("q", "k"):
    line = f"        b_{name} = b_{name} / (tl.sqrt(tl.sum(b_{name} * b_{name}) + 1e-6))\n"
    assert section.count(line) == 1
    section = section.replace(line, "")
source = source[:start] + section + source[end:]
marker = "    _gdn_tree_paths_kernel[(NV, bs * N, HV)]("
assert source.count(marker) == 1
source = source.replace(marker, """    q_norm, k_norm = (torch.empty(t.shape, device=t.device, dtype=torch.float32) for t in (q, k))
    _normalize_tree_qk[(T, H)](
        q, k, q_norm, k_norm, q.stride(1), q.stride(2), k.stride(1), k.stride(2),
        H, K, BK, num_warps=1,
    )
    q, k = q_norm, k_norm
""" + marker)
source = source.replace("import triton\n", "import torch\nimport triton\n", 1) if "\nimport torch\n" not in source else source
compile(source, str(path), "exec")
path.write_text(source)
