import itertools
import json
import sys

import torch
from safetensors import safe_open

from check_lt import MODEL, SHAPES, graph_time

sys.path.insert(0, str(MODEL.parents[2] / "c500-c1-iteration-04"))
from w12_maca_plugin import W12PackedWeight, _ensure_p_buf, get_ext


@torch.inference_mode()
def main():
    index = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
    ext = get_ext()
    torch.manual_seed(138)
    shapes = {"lm_head": ()} if "--head" in sys.argv else SHAPES
    for shape, suffixes in shapes.items():
        pairs = []
        for layer in ((0,) if shape == "lm_head" else (0, 8, 16, 24)):
            parts = []
            keys = [f"model.language_model.layers.{layer}.{suffix}.weight" for suffix in suffixes]
            for key in keys or ["lm_head.weight"]:
                with safe_open(MODEL / index[key], framework="pt", device="cpu") as shard:
                    parts.append(shard.get_tensor(key))
            w = (torch.cat(parts) if len(parts) > 1 else parts[0]).cuda()
            x = torch.randn((32, w.shape[1]), device="cuda", dtype=torch.bfloat16) * 0.15
            pairs.append((x, w))
        baseline = graph_time([lambda x=x, w=w: x @ w.T for x, w in pairs])
        refs = [x @ w.T for x,w in pairs]
        packed = [(x, W12PackedWeight(w, verify_bit_exact=True, is_head=shape == "lm_head")) for x,w in pairs]
        n,k = pairs[0][1].shape
        probe = []
        for sk, warps, wn, stages in itertools.product((1, 2, 4, 8, 16), (2,4), (1,2), (1,2)):
            if (k//64) % sk or sk * 32 * n > max(2 * 32 * n, 16 * 32 * 34816):
                continue
            buf = _ensure_p_buf(sk * 32 * n, pairs[0][0].device)
            def run(x,p):
                return ext.w12_v3_forward(x,p.q_mma,p.b_mma,p.scale,p.esc_row_ptr,p.esc_cols,
                                          p.esc_w_tilde,buf,False,sk,warps,wn,stages)
            ops = [lambda x=x,p=p: run(x,p) for x,p in packed]
            try:
                ys = [fn() for fn in ops]
                ms = graph_time(ops)
            except RuntimeError as exc:
                print(json.dumps(dict(shape=shape, config=[sk, warps, wn, stages], error=str(exc))),flush=True)
                continue
            d = sum(torch.count_nonzero(y.view(torch.int16) != ref.view(torch.int16)).item()
                    for y,ref in zip(ys,refs))
            err = max((y.float()-ref.float()).abs().max().item() for y,ref in zip(ys,refs))
            row = dict(shape=shape, config=[sk,warps,wn,stages], baseline_ms=baseline, ms=ms,
                       speedup=baseline/ms, different=d, elements=32*n*len(refs), max_abs=err)
            probe.append(row)
            print(json.dumps(row),flush=True)
        print("BEST",json.dumps(max(probe,key=lambda row:row["speedup"])),flush=True)


if __name__ == "__main__":
    main()
