"""Compare target cache contents at the first divergent MMLU prefix."""

import hashlib
import json
import sys
from pathlib import Path


REQUEST_ID = "mmlu-branch-probe"
FIRST_DIVERGENT_PREFIX = 149


def _hash(tensor):
    import torch

    data = tensor.contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(data).hexdigest()


def dump(directory, runner, batch, prefix_lens, tree_step, tree_acc, logits):
    prefix = int(prefix_lens[0])
    if prefix > FIRST_DIVERGENT_PREFIX:
        return

    path = [node for node in tree_acc["path"][0].tolist() if node >= 0]
    pred = logits[0, [4563, 22903]].float().tolist()
    tokens = tree_step["tokens"][0].tolist()
    row = {
        "prefix": prefix,
        "path": path,
        "tokens": [tokens[i] for i in path],
        "root_logits": pred,
    }
    if prefix < FIRST_DIVERGENT_PREFIX:
        import torch

        req_pool = runner.req_to_token_pool
        kv_pool = runner.token_to_kv_pool
        backend = runner.attn_backend
        if not hasattr(backend, "linear_attn_backend"):
            backend = backend.decode_backend if backend.spec_attn_is_decode else backend.prefill_backend
        linear = backend.linear_attn_backend
        state_index = int(linear.forward_metadata.mamba_cache_indices[0])
        mamba = req_pool.get_speculative_mamba2_params_all_layers()
        layer_ids = req_pool.mamba_pool.mamba_layer_ids
        row["conv"] = dict(zip(layer_ids, map(_hash, mamba.conv[0][:, state_index])))
        row["temporal"] = dict(zip(layer_ids, map(_hash, mamba.temporal[:, state_index])))
        assert not runner.kv_index_translator.is_translating
        req_index = int(batch.req_pool_indices[0])
        slots = req_pool.req_to_token[req_index, prefix : prefix + len(path)].to(torch.int64)
        row["keys"] = {}
        row["values"] = {}
        for layer in kv_pool.full_attention_layer_id_mapping:
            key, value = kv_pool.get_kv_buffer(layer)
            key = key.index_select(0, slots)
            value = value.index_select(0, slots)
            row["keys"][layer] = [_hash(t) for t in key]
            row["values"][layer] = [_hash(t) for t in value]
    with (Path(directory) / "state.jsonl").open("a") as handle:
        print(json.dumps(row), file=handle, flush=True)


def run(directory):
    import requests

    from prefix_trace import load_rows, request

    frozen = Path(__file__).resolve().parent.parent / "c500-c1-iteration-04/norm-native-reduction/results.jsonl"
    prompt = next(row["input_ids"] for row in load_rows(frozen) if row["id"] == "mmlu/all/test/1")
    with requests.Session() as session:
        output_ids = request(session, REQUEST_ID, prompt, 13)
    (Path(directory) / "request.json").write_text(json.dumps(output_ids) + "\n")


def summarize(control, candidate):
    from prefix_trace import load_rows

    output_ids = [json.loads((root / "request.json").read_text()) for root in (control, candidate)]
    assert output_ids[0][:11] == output_ids[1][:11]
    assert [ids[11] for ids in output_ids] == [4563, 22903]
    results = {"output_ids": output_ids, "rounds": []}
    controls = load_rows(control / "state.jsonl")
    candidates = load_rows(candidate / "state.jsonl")
    assert [r["prefix"] for r in controls] == [r["prefix"] for r in candidates] == [139, 142, 149]
    for a, b in zip(controls, candidates):
        row = {
            "prefix": a["prefix"],
            "accepted_paths": [a["path"], b["path"]],
            "root_logits": [a["root_logits"], b["root_logits"]],
            "same_accepted_tokens": a["tokens"] == b["tokens"],
        }
        for key in ("conv", "temporal", "keys", "values"):
            if key in a:
                assert row["same_accepted_tokens"], row
                assert a[key].keys() == b[key].keys()
                row[f"{key}_different_layers"] = [
                    int(layer) for layer, value in a[key].items() if value != b[key][layer]
                ]
                if key in ("keys", "values"):
                    positions = {
                        a["prefix"] + i
                        for layer in a[key]
                        for i, (x, y) in enumerate(zip(a[key][layer], b[key][layer]))
                        if x != y
                    }
                    row[f"{key}_different_positions"] = sorted(positions)
        results["rounds"].append(row)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    if sys.argv[1] == "--compare":
        summarize(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        run(sys.argv[1])
