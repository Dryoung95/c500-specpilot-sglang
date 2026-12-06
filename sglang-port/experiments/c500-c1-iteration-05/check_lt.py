import json
import statistics
from pathlib import Path

import torch
from safetensors import safe_open
from torch.utils.cpp_extension import load

ROOT = Path(__file__).resolve().parent
MODEL = ROOT.parent / "shared/models/Qwen3.8-27B"
SHAPES = {
    "gate_up": ("mlp.gate_proj", "mlp.up_proj"),
    "down": ("mlp.down_proj",),
    "qkvz": ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z"),
    "gdn_out": ("linear_attn.out_proj",),
}


def graph_time(ops):
    for op in ops:
        op()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for op in ops:
            op()
    for _ in range(8):
        graph.replay()
    values = []
    for _ in range(5):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(32):
            graph.replay()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end) / 32 / len(ops))
    return statistics.median(values)


@torch.inference_mode()
def main():
    api = load("specpilot_c500_lt_probe", [str(ROOT / "lt_probe.cpp")],
               extra_include_paths=["/opt/maca/include", "/opt/maca/include/mcblas", "/opt/maca/include/mcr"],
               extra_cflags=["-O2"], extra_ldflags=["-L/opt/maca/lib", "-lmcblasLt"],
               with_cuda=True)
    index = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
    torch.manual_seed(5130)
    for name, suffixes in SHAPES.items():
        ws = []
        for layer in (0, 8, 16, 24):
            parts = []
            for suffix in suffixes:
                key = f"model.language_model.layers.{layer}.{suffix}.weight"
                with safe_open(MODEL / index[key], framework="pt", device="cpu") as f:
                    parts.append(f.get_tensor(key))
            ws.append((torch.cat(parts) if len(parts) > 1 else parts[0]).cuda())
        n, k = ws[0].shape
        xs = [torch.randn((32, k), device="cuda", dtype=torch.bfloat16) * 0.15 for w in ws]
        refs = [x @ w.T for x, w in zip(xs, ws)]
        outs = [torch.empty_like(t) for t in refs]
        base_ops = [lambda x=x, w=w, out=out: torch.mm(x, w.T, out=out)
                    for x, w, out in zip(xs, ws, outs)]
        baseline = graph_time(base_ops)
        print(json.dumps(dict(shape=name, m=32, n=n, k=k, mcblas_ms=baseline)), flush=True)
        try:
            plan = api.Plan(32, n, k, xs[0])
        except RuntimeError as exc:
            print(json.dumps(dict(shape=name, error=str(exc))), flush=True)
            continue
        print(json.dumps(dict(shape=name, choices=plan.size())), flush=True)
        for algo in range(plan.size()):
            ops = [lambda x=x, w=w, out=out: plan.run(x, w, out, algo)
                   for x, w, out in zip(xs, ws, outs)]
            try:
                ms = graph_time(ops)
            except RuntimeError as exc:
                print(json.dumps(dict(shape=name, algo=algo, error=str(exc))), flush=True)
                continue
            diff = sum(torch.count_nonzero(a.view(torch.int16) != b.view(torch.int16)).item()
                       for a, b in zip(refs, outs))
            print(json.dumps(dict(shape=name, algo=plan.label(algo), ms=ms, speedup=baseline/ms,
                                  different=diff, elements=32*n*len(ws))), flush=True)


if __name__ == "__main__":
    main()
