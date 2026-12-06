"""Compare C500 verify-width GEMMs with the MACA PyTorch linear path."""
import argparse
import json
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from safetensors import safe_open

@triton.jit
def linear_kernel(x, w, output, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SWAP: tl.constexpr):
    m = tl.arange(0, BM)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    xp = x + m[:, None] * K + k[None, :]
    wp = w + n[:, None] * K + k[None, :]
    if SWAP:
        acc = tl.zeros((BN, BM), dtype=tl.float32)
    else:
        acc = tl.zeros((BM, BN), dtype=tl.float32)
    for offset in range(K // BK):
        a = tl.load(xp + offset * BK, mask=m[:, None] < M, other=0)
        b = tl.load(wp + offset * BK, mask=n[:, None] < N, other=0)
        if SWAP:
            acc = tl.dot(b, tl.trans(a), acc)
        else:
            acc = tl.dot(a, tl.trans(b), acc)
    if SWAP:
        acc = tl.trans(acc)
    tl.store(output + m[:, None] * N + n[None, :], acc, mask=(m[:, None] < M) & (n[None, :] < N))


def load(root, index, tensor):
    with safe_open(root / index[tensor], framework="pt", device="cpu") as f:
        return f.get_tensor(tensor).cuda()


def graph_time(operation):
    operation()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        operation()
    for _ in range(8):
        graph.replay()
    samples = []
    for _ in range(3):
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(24):
            graph.replay()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop) / 24)
    return statistics.median(samples)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    weights = json.loads((args.model / "model.safetensors.index.json").read_text())["weight_map"]
    torch.manual_seed(2281)
    layer_sets = {
        "gate_up": (0, 8, 16, 24),
        "down": (0, 8, 16, 24),
        "qkvz": (0, 8, 16, 24),
        "gdn_out": (0, 8, 16, 24),
    }
    for name, layers in layer_sets.items():
        tensors = []
        for layer in layers:
            prefix = f"model.language_model.layers.{layer}."
            if name == "gate_up":
                gate = load(args.model, weights, prefix + "mlp.gate_proj.weight")
                up = load(args.model, weights, prefix + "mlp.up_proj.weight")
                tensors.append(torch.cat((gate, up), dim=0))
            elif name == "qkvz":
                qkv = load(args.model, weights, prefix + "linear_attn.in_proj_qkv.weight")
                z = load(args.model, weights, prefix + "linear_attn.in_proj_z.weight")
                tensors.append(torch.cat((qkv, z), dim=0))
            else:
                suffix = {
                    "down": "mlp.down_proj.weight",
                    "gdn_out": "linear_attn.out_proj.weight",
                }[name]
                tensors.append(load(args.model, weights, prefix + suffix))
        n, k = tensors[0].shape
        x = torch.randn((32, k), device="cuda", dtype=torch.bfloat16)
        outs = [torch.empty((32, n), device="cuda", dtype=x.dtype) for _ in tensors]
        expected = [F.linear(x, w) for w in tensors]
        baseline = graph_time(lambda: [F.linear(x, w) for w in tensors]) / len(tensors)
        print(json.dumps(dict(shape=name, m=32, n=n, k=k, ref_ms=baseline)), flush=True)
        for bn, bk, stages, warps in ((32,128,1,4),(64,64,1,4),(64,128,1,4),
                                      (64,64,2,4),(64,128,2,4),(128,64,2,4),
                                      (64,64,2,8),(128,64,2,8)):
            if k % bk:
                continue
            for swap in (False, True):
                def run():
                    for w, out in zip(tensors, outs):
                        linear_kernel[(triton.cdiv(n, bn),)](
                            x, w, out, 32, n, k, 32, bn, bk, swap,
                            num_stages=stages, num_warps=warps,
                        )
                try:
                    ms = graph_time(run) / len(tensors)
                except (triton.CompilationError, triton.OutOfResources) as exc:
                    print(json.dumps(dict(shape=name, tile=[bn,bk,stages,warps], swap=swap, error=str(exc)[-280:])), flush=True)
                    continue
                unequal = sum(torch.count_nonzero(a.view(torch.int16) != b.view(torch.int16)).item()
                              for a, b in zip(outs, expected))
                max_abs = max((a.float() - b.float()).abs().max().item() for a, b in zip(outs, expected))
                print(json.dumps(dict(shape=name, tile=[bn,bk,stages,warps], swap=swap, ms=ms,
                                      speedup=baseline/ms, unequal=unequal, total=32*n*len(tensors),
                                      max_abs=max_abs)), flush=True)


if __name__ == "__main__":
    main()
