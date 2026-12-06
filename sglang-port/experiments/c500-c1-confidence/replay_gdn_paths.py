"""Check GDN row invariance and benchmark path-table reuse on C500."""

import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "c500-c1-iteration-20261203"))
from check_wy_ancestors import graph_measure, load_reference, same_bits

from sglang.srt.speculative import specpilot_tree_gdn as gdn


def inputs(capture):
    qkv = capture["stages"][(2, "gdn_conv_output")].cuda()
    replay = {key: tensor.cuda() for key, tensor in capture["replay"].items()}
    n, hv, v, k = qkv.shape[0], *replay["state"].shape[1:]
    h = (qkv.shape[-1] - hv * v) // (2 * k)
    q, key, value = qkv.split((h * k, h * k, hv * v), -1)
    scratch_rows = torch.zeros(1, device=q.device, dtype=torch.int32)
    slots = scratch_rows
    parents = capture["parents"].view(1, n).to(device=q.device, dtype=torch.int32)
    states = replay["state"]
    if "parents" in replay:
        actual_parents = replay["parents"]
        assert torch.equal(actual_parents[:, 1:], parents[:, 1:]), (actual_parents, parents)
        parents = actual_parents
        for name, view in (("q", q), ("k", key), ("v", value)):
            assert same_bits(view.view(replay[name].shape), replay[name]), name
        slots = replay["slots"]
        states = states.new_zeros((int(slots[0]) + 1, hv, v, k))
        states.index_copy_(0, slots.to(torch.int64), replay["state"])
    return {
        "A_log": replay["a_log"],
        "a": replay["a"],
        "dt_bias": replay["dt_bias"],
        "q": q.view(1, n, h, k),
        "k": key.view(1, n, h, k),
        "v": value.view(1, n, hv, v),
        "b": replay["b"],
        "ssm_states": states,
        "cache_indices": slots,
        "parents": parents,
        "scratch_rows": scratch_rows,
        "kn_buf": torch.empty((1, n, h, k), device=q.device, dtype=torch.float32),
        "v_buf": torch.empty((1, n, hv, v), device=q.device, dtype=q.dtype),
        "g_buf": torch.empty((1, n, hv), device=q.device, dtype=torch.float32),
        "beta_buf": torch.empty((1, n, hv), device=q.device, dtype=torch.float32),
        "n_nodes": n,
    }


def select(tensor, path):
    return tensor[0].index_select(0, path.to(tensor.device))


def check_paths(parents, paths):
    for tree, table in zip(parents.tolist(), paths.tolist()):
        for node, entries in enumerate(table):
            expected = []
            if node not in tree[1:]:
                while True:
                    expected.append(node)
                    if node == 0:
                        break
                    node = tree[node]
            assert entries[0] == len(expected)
            assert entries[1:1 + len(expected)] == expected


def compare_outputs(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    diff = (a.contiguous().view(torch.uint8) != b.contiguous().view(torch.uint8))
    return {
        "different_elements": int(diff.reshape(*a.shape, a.element_size()).any(-1).sum()),
        "max_abs_difference": (a.float() - b.float()).abs().max().item(),
    }


def replay(root, candidate):
    ref, alt = (torch.load(directory / "activations-142.pt", weights_only=True)
                for directory in (root, candidate))
    paths = [r["path"] for r in (ref, alt)]
    assert torch.equal(ref["tokens"][paths[0]], alt["tokens"][paths[1]])
    assert len(paths[0]) == len(paths[1]) == 7
    arms = [inputs(r) for r in (ref, alt)]
    assert same_bits(arms[0]["ssm_states"], arms[1]["ssm_states"])
    for name in ("a", "b"):
        a, b = (options[name].index_select(0, path.cuda()) for options, path in zip(arms, paths))
        assert same_bits(a, b), name
    for name in ("q", "k", "v"):
        a, b = (select(options[name], path) for options, path in zip(arms, paths))
        assert same_bits(a, b), name

    gdn._K_GDN_WY = True
    reference_engine = Path(os.environ.get(
        "SPECPILOT_GDN_REFERENCE_ENGINE", Path(__file__).with_name("engine")
    ))
    old = load_reference(reference_engine / "python/sglang/srt/speculative/specpilot_tree_gdn.py")
    old._K_GDN_WY = True
    ancestors = [gdn.build_wy_ancestors(arm["parents"]) for arm in arms]
    for capture, actual_anc in zip((ref, alt), ancestors):
        if "ancestors" in capture["replay"]:
            assert same_bits(actual_anc.cpu(), capture["replay"]["ancestors"])
    original_wy = [old.gdn_tree_paths_verify(**arm, ancestors=anc) for arm, anc in zip(arms, ancestors)]
    wy = [gdn.gdn_tree_paths_verify(**arm, ancestors=anc) for arm, anc in zip(arms, ancestors)]
    capture_deltas = [{
        "original_vs_capture": compare_outputs(capture["stages"][(2, "gdn_wy_output")], original[0].cpu()),
        "prototype_control_vs_original": compare_outputs(original, output),
    } for capture, original, output in zip((ref, alt), original_wy, wy)]
    print(json.dumps({"capture_deltas": capture_deltas}), file=sys.stderr, flush=True)
    assert all(row["original_vs_capture"]["different_elements"] == 0 for row in capture_deltas)
    assert all(row["prototype_control_vs_original"]["different_elements"] == 0 for row in capture_deltas)

    gdn._ORDER_WY_GATES = True
    ordered_wy = [gdn.gdn_tree_paths_verify(**arm, ancestors=anc) for arm, anc in zip(arms, ancestors)]
    gdn._WY_ORDERED_SOLVE = True
    ordered_solve_wy = [gdn.gdn_tree_paths_verify(**arm, ancestors=anc) for arm, anc in zip(arms, ancestors)]
    gdn._WY_ORDERED_SOLVE = False
    gdn._ORDER_WY_GATES = 2
    wide_gates_wy = [gdn.gdn_tree_paths_verify(**arm, ancestors=anc) for arm, anc in zip(arms, ancestors)]
    gdn._ORDER_WY_GATES = False
    gdn._K_GDN_WY = False
    direct = []
    tables = []
    performance = []
    for arm, anc in zip(arms, ancestors):
        table = gdn.build_gdn_paths(arm["parents"])
        check_paths(arm["parents"], table)
        baseline = gdn.gdn_tree_paths_verify(**arm)
        scratch_names = ("kn_buf", "v_buf", "g_buf", "beta_buf")
        scratch = {name: arm[name].clone() for name in scratch_names}
        optimized = gdn.gdn_tree_paths_verify(**arm, paths=table)
        assert same_bits(baseline, optimized)
        assert all(same_bits(arm[name], scratch[name]) for name in scratch_names)
        performance.append({
            "paths_us": graph_measure(lambda: gdn.gdn_tree_paths_verify(**arm)),
            "path_table_us": graph_measure(lambda: gdn.gdn_tree_paths_verify(**arm, paths=table)),
            "table_build_us": graph_measure(lambda: gdn.build_gdn_paths(arm["parents"])),
        })
        direct.append(baseline)
        tables.append(optimized)
        gdn._K_GDN_WY = True
        performance[-1]["wy_us"] = graph_measure(lambda: gdn.gdn_tree_paths_verify(**arm, ancestors=anc))
        gdn._ORDER_WY_GATES = True
        performance[-1]["wy_ordered_gates_us"] = graph_measure(lambda: gdn.gdn_tree_paths_verify(**arm, ancestors=anc))
        gdn._WY_ORDERED_SOLVE = True
        performance[-1]["wy_ordered_solve_us"] = graph_measure(lambda: gdn.gdn_tree_paths_verify(**arm, ancestors=anc))
        gdn._WY_ORDERED_SOLVE = False
        gdn._ORDER_WY_GATES = 2
        performance[-1]["wy_wide_gates_us"] = graph_measure(lambda: gdn.gdn_tree_paths_verify(**arm, ancestors=anc))
        gdn._ORDER_WY_GATES = False
        gdn._K_GDN_WY = False
    results = {
        name: compare_outputs(*(select(t, path) for t, path in zip(ts, paths)))
        for name, ts in (
            ("original_wy", original_wy), ("wy", wy),
            ("wy_ordered_gates", ordered_wy), ("wy_ordered_solve", ordered_solve_wy),
            ("wy_wide_gates", wide_gates_wy),
            ("paths", direct), ("path_table", tables),
        )
    }
    results["capture_deltas"] = capture_deltas
    results["timings"] = performance
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    with torch.inference_mode():
        replay(Path(sys.argv[1]), Path(sys.argv[2]))
