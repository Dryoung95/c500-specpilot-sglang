import json
from pathlib import Path

import torch
from safetensors import safe_open

from check_w12 import benchmark
from sglang.kernels.ops.layernorm.c500_verify_norm import add_norm

MODEL = Path("/data/specpilot-data/shared/models/Qwen3.8-27B")


@torch.inference_mode()
def main():
    torch.manual_seed(303)
    index = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
    k = "model.language_model.layers.0.input_layernorm.weight"
    with safe_open(MODEL / index[k], framework="pt", device="cpu") as f:
        w = f.get_tensor(k).cuda()
    cases = []
    for i in range(12):
        x = torch.randn((32, 5120), device="cuda", dtype=torch.bfloat16) * (0.01 if i % 2 else 1.0)
        residual = torch.randn_like(x)
        cases.append((x, residual))

    def reference(x, residual):
        s = x + residual
        y = s.float()
        y = y * (y.pow(2).mean(-1, keepdim=True) + 1e-6).rsqrt()
        return (y * (1 + w.float())).bfloat16(), s

    unequal = 0
    total = 0
    for x, residual in cases:
        a, sa = reference(x, residual)
        b, sb = add_norm(x, residual, w, 1e-6)
        assert torch.equal(sa.view(torch.int16), sb.view(torch.int16))
        unequal += torch.count_nonzero(a.view(torch.int16) != b.view(torch.int16)).item()
        total += a.numel()
    a = benchmark([lambda x=x,r=r: reference(x, r) for x,r in cases])
    b = benchmark([lambda x=x,r=r: add_norm(x, r, w, 1e-6) for x,r in cases])
    print(json.dumps(dict(native_ms=a, fused_ms=b, speedup=a/b,
                          norm_output_differences=unequal, elements=total)), flush=True)


if __name__ == "__main__":
    main()
