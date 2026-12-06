"""Bench the MACA W12 operator independently of any serving framework."""
import json
from pathlib import Path
import statistics

import torch
import torch.nn.functional as F
from safetensors import safe_open

from w12_maca_plugin import W12PackedWeight, get_ext

MODEL = Path("/data/specpilot-data/shared/models/Qwen3.8-27B")


def benchmark(ops):
    for op in ops:
        op()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for op in ops:
            op()
    samples = []
    for _ in range(5):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(30):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / 30 / len(ops))
    return statistics.median(samples)


@torch.inference_mode()
def main():
    get_ext()
    index = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
    torch.manual_seed(27)
    for name, suffixes in (
        ("gate_up", ("mlp.gate_proj", "mlp.up_proj")),
        ("down", ("mlp.down_proj",)),
        ("qkvz", ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z")),
        ("gdn_out", ("linear_attn.out_proj",)),
    ):
        weights = []
        for layer in (0, 8, 16, 24):
            parts = []
            for suffix in suffixes:
                key = f"model.language_model.layers.{layer}.{suffix}.weight"
                with safe_open(MODEL / index[key], framework="pt", device="cpu") as shard:
                    parts.append(shard.get_tensor(key))
            weights.append(torch.cat(parts).cuda() if len(parts) > 1 else parts[0].cuda())
        packed = [W12PackedWeight(w, verify_bit_exact=True) for w in weights]
        n, k = weights[0].shape
        for m in (16, 32):
            xs = [torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 0.15 for _ in weights]
            pairs = list(zip(xs, weights, packed))
            ref = [F.linear(x, w) for x, w, _ in pairs]
            out = [p.linear(x) for x, _, p in pairs]
            assert all(torch.isfinite(t).all() for t in out)
            unequal = sum(torch.count_nonzero(x.view(torch.int16) != y.view(torch.int16)).item()
                          for x, y in zip(ref, out))
            error = max((x.float() - y.float()).abs().max().item() for x, y in zip(ref, out))
            a = benchmark([lambda x=x, w=w: F.linear(x, w) for x, w, _ in pairs])
            b = benchmark([lambda x=x, p=p: p.linear(x) for x, _, p in pairs])
            print(json.dumps(dict(shape=name, m=m, n=n, k=k, mcblas_ms=a, w12_ms=b, speedup=a/b,
                                  output_mismatches=unequal, total=m*n*len(weights), max_abs=error,
                                  packed_ratio=sum(p.w12_bytes for p in packed)/sum(w.nbytes for w in weights))),
                  flush=True)


if __name__ == "__main__":
    main()
