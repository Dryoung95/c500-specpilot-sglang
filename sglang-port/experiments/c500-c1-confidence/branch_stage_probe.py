"""Save graph activations along the common MMLU verification path."""

import os
import sys
from pathlib import Path

import torch


DIRECTORY = os.environ.get("SPECPILOT_C500_BRANCH_STAGE_DIR")
STAGES = {}


def record(batch, layer, stage, tensor):
    if DIRECTORY is None or layer > 10 or not batch.forward_mode.is_target_verify():
        return
    if not isinstance(tensor, torch.Tensor) or tensor.shape[0] != 32:
        return
    key = (layer, stage)
    if key not in STAGES:
        STAGES[key] = torch.empty_like(tensor, memory_format=torch.contiguous_format)
    STAGES[key].copy_(tensor)


def record_gdn_replay(batch, layer, state, slots, q, k, v, a, b, a_log, dt_bias, parents, ancestors):
    if DIRECTORY is None or layer != 2 or not batch.forward_mode.is_target_verify():
        return
    for name, value in (
        ("q", q), ("k", k), ("v", v), ("a", a), ("b", b), ("a_log", a_log), ("dt_bias", dt_bias),
        ("parents", parents), ("ancestors", ancestors), ("slots", slots),
        ("state", state.index_select(0, slots.to(torch.int64))),
    ):
        if value is None:
            continue
        key = (layer, f"replay_{name}")
        if key not in STAGES:
            STAGES[key] = torch.empty_like(value, memory_format=torch.contiguous_format)
        STAGES[key].copy_(value)


def dump(batch, prefix_lens, tree_step, tree_acc, logits):
    if DIRECTORY is None or batch.reqs[0].rid != "mmlu-branch-probe":
        return
    prefix = int(prefix_lens[0])
    if prefix not in (139, 142, 149):
        return
    path = tree_acc["path"][0].cpu()
    path = path[path >= 0]
    torch.save({
        "path": path,
        "tokens": tree_step["tokens"][0].cpu(),
        "parents": tree_step["parents"][0].cpu(),
        "depth": tree_step["depth"][0].cpu(),
        "root_logits": logits[0, [4563, 22903]].float().cpu(),
        "stages": {key: value.cpu() for key, value in STAGES.items() if not key[1].startswith("replay_")},
        "replay": {key[1][7:]: value.cpu() for key, value in STAGES.items() if key[1].startswith("replay_")},
    }, Path(DIRECTORY) / f"activations-{prefix}.pt")


def summarize(root, candidate):
    import json

    results = []
    for prefix in (139, 142, 149):
        ref, alt = (torch.load(folder / f"activations-{prefix}.pt", weights_only=True)
                    for folder in (root, candidate))
        paths = [r["path"] for r in (ref, alt)]
        tokens = [r["tokens"][path].tolist() for r, path in zip((ref, alt), paths)]
        shared = next((i for i, (a, b) in enumerate(zip(*tokens)) if a != b), min(map(len, tokens)))
        assert shared > 0
        assert ref["stages"].keys() == alt["stages"].keys()
        assert ref["stages"]
        difference = []
        for (layer, stage), value in ref["stages"].items():
            a = value.index_select(0, paths[0][:shared]).contiguous()
            b = alt["stages"][layer, stage].index_select(0, paths[1][:shared]).contiguous()
            mismatch = (a.view(torch.uint8) != b.view(torch.uint8)).reshape(shared, -1, a.element_size()).any(-1)
            if mismatch.any():
                difference.append({
                    "layer": layer,
                    "stage": stage,
                    "different_elements_per_path_row": mismatch.sum(1).tolist(),
                    "max_abs_difference": (a.float() - b.float()).abs().max().item(),
                })
        results.append({
            "seq_len": prefix,
            "shared_tokens": shared,
            "stages_count": len(ref["stages"]),
            "root_logits": [r["root_logits"].tolist() for r in (ref, alt)],
            "different_stages": difference,
        })
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    summarize(Path(sys.argv[1]), Path(sys.argv[2]))
