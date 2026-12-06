"""Compare persistent BF16 weight layouts and N-split dispatch at verify width 32."""
import json
import torch
from safetensors import safe_open
from check_lt import MODEL, SHAPES, graph_time


@torch.inference_mode()
def main():
    index = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
    torch.manual_seed(5130)
    for name, suffixes in SHAPES.items():
        samples = []
        for layer in (0, 8, 16, 24):
            parts = []
            for suffix in suffixes:
                key = f"model.language_model.layers.{layer}.{suffix}.weight"
                with safe_open(MODEL / index[key], framework="pt", device="cpu") as f:
                    parts.append(f.get_tensor(key))
            w = (torch.cat(parts) if len(parts) > 1 else parts[0]).cuda()
            x = torch.randn((32, w.shape[1]), device="cuda", dtype=torch.bfloat16) * 0.15
            samples.append((x, w))
        baseline = graph_time([lambda x=x,w=w: x @ w.T for x,w in samples])
        refs = [x @ w.T for x,w in samples]
        for label in ("transposed-weight", "transposed-output", "split-n-2", "split-n-4"):
            ops = []
            for x, w in samples:
                if label == "transposed-weight":
                    wt = w.T.contiguous()
                    ops.append(lambda x=x, wt=wt: x @ wt)
                elif label == "transposed-output":
                    ops.append(lambda x=x, w=w: (w @ x.T).T.contiguous())
                else:
                    parts = tuple(w.chunk(int(label[-1])))
                    ops.append(lambda x=x, parts=parts: torch.cat([x @ part.T for part in parts], dim=1))
            actual = [op() for op in ops]
            d = sum(torch.count_nonzero(a.view(torch.int16) != b.view(torch.int16)).item()
                    for a, b in zip(actual, refs))
            ms = graph_time(ops)
            print(json.dumps(dict(shape=name, layout=label, baseline_ms=baseline, ms=ms,
                                  speedup=baseline/ms, different=d)),flush=True)


if __name__ == "__main__":
    main()
