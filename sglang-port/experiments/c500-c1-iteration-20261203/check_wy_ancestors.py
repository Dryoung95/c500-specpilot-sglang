import importlib.util
import json
import random
import statistics
import sys
from pathlib import Path

import torch

from sglang.srt.speculative import specpilot_tree_gdn as candidate
from sglang.srt.utils import is_maca


def load_reference(path):
    spec = importlib.util.spec_from_file_location("reference_tree_gdn", path)
    reference = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = reference
    spec.loader.exec_module(reference)
    return reference


def tree_layout(width, kind, rng):
    parents = [-1]
    for child in range(1, width):
        if kind == "chain":
            parent = child - 1
        elif kind == "star":
            parent = 0
        else:
            parent = rng.randrange(child)
        parents.append(parent)
    expected = torch.zeros((1, width, width), dtype=torch.bool)
    for node in range(1, width):
        parent = parents[node]
        while parent >= 0:
            expected[0, node, parent] = True
            parent = parents[parent]
    path = [width - 1]
    while parents[path[-1]] >= 0:
        path.append(parents[path[-1]])
    return parents, expected, list(reversed(path))


def graph_measure(function):
    for _ in range(2):
        function()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        function()
    for _ in range(10):
        graph.replay()
    measurements = []
    for _ in range(5):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(50):
            graph.replay()
        end.record()
        end.synchronize()
        measurements.append(1000 * start.elapsed_time(end) / 50)
    return statistics.median(measurements)


def same_bits(left, right):
    return torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8))


def main():
    reference = load_reference(Path(sys.argv[1]))
    assert is_maca(), "This microbenchmark requires the C500 MACA runtime"
    assert candidate.reuse_wy_ancestors(1, 32)
    torch.manual_seed(1776)
    rng = random.Random(1776)
    h, hv, k, v = 16, 48, 128, 128
    dtype = torch.bfloat16
    matched = total = 0
    for width in (16, 24, 32):
        for kind in ("chain", "star", "random"):
            parents, expected, committed_path = tree_layout(width, kind, rng)
            parents = torch.tensor([parents], device="cuda", dtype=torch.int32)
            layout = candidate.build_wy_ancestors(parents)
            layout_host = layout.cpu()
            if layout_host.ndim == 2:
                layout_host = ((layout_host[..., None] >> torch.arange(width)) & 1).bool()
            assert torch.equal(layout_host, expected), (width, kind)
            state = torch.randn((2, hv, v, k), device="cuda") * 0.05
            qkv = torch.randn((1, width, (2 * h * k) + hv * v), device="cuda", dtype=dtype)
            q, key, value = qkv.split([h * k, h * k, hv * v], dim=-1)
            options = dict(
                A_log=torch.randn(hv, device="cuda"),
                a=torch.randn((width, hv), device="cuda", dtype=dtype),
                dt_bias=torch.randn(hv, device="cuda", dtype=dtype),
                q=q.view(1, width, h, k),
                k=key.view(1, width, h, k),
                v=value.view(1, width, hv, v),
                b=torch.randn((width, hv), device="cuda", dtype=dtype),
                ssm_states=state,
                cache_indices=torch.ones(1, device="cuda", dtype=torch.int32),
                parents=parents,
                scratch_rows=torch.ones(1, device="cuda", dtype=torch.int32),
                n_nodes=width,
            )
            ref_inputs = dict(
                kn_buf=torch.zeros((2, width, h, k), device="cuda"),
                v_buf=torch.zeros((2, width, hv, v), device="cuda", dtype=dtype),
                g_buf=torch.zeros((2, width, hv), device="cuda"),
                beta_buf=torch.zeros((2, width, hv), device="cuda"),
            )
            new_inputs = {key: torch.zeros_like(tensor) for key, tensor in ref_inputs.items()}
            oracle = reference.gdn_tree_paths_verify(**options, **ref_inputs)
            result = candidate.gdn_tree_paths_verify(**options, **new_inputs, ancestors=layout)
            bitwise = same_bits(oracle, result)
            equal_scratch = all(same_bits(ref_inputs[key], new_inputs[key]) for key in ref_inputs)
            path = torch.full((1, width), -1, dtype=torch.int64, device="cuda")
            path[0, :len(committed_path)] = torch.tensor(committed_path, device="cuda")
            commit_options = dict(
                state_slots=options["cache_indices"], scratch_rows=options["scratch_rows"],
                path=path, accept_len=torch.tensor([len(committed_path) - 1], device="cuda", dtype=torch.int32),
            )
            ref_state, new_state = state[None].clone(), state[None].clone()
            reference.gdn_tree_commit(
                temporal=ref_state, **commit_options,
                **{key: tensor[None] for key, tensor in ref_inputs.items()},
            )
            candidate.gdn_tree_commit(
                temporal=new_state, **commit_options,
                **{key: tensor[None] for key, tensor in new_inputs.items()},
            )
            equal_state = same_bits(ref_state, new_state)
            total += 1
            matched += int(bitwise and equal_scratch and equal_state)
            print(json.dumps(dict(width=width, kind=kind, equal_output=bitwise,
                                  equal_commit_inputs=equal_scratch, equal_committed_state=equal_state,
                                  differing_values=int(torch.count_nonzero(oracle != result)),
                                  max_abs=(oracle.float() - result.float()).abs().max().item())),
                  flush=True)
            if kind == "random":
                ref_us = graph_measure(lambda: reference.gdn_tree_paths_verify(**options, **ref_inputs))
                new_us = graph_measure(lambda: candidate.gdn_tree_paths_verify(**options, **new_inputs, ancestors=layout))
                mask_us = graph_measure(lambda: candidate.build_wy_ancestors(parents))
                print(json.dumps(dict(width=width, verify_old_us=ref_us,
                                      verify_new_us=new_us, one_time_mask_us=mask_us)), flush=True)
    print(f"{matched}/{total} match for masks, BF16 outputs, commit inputs, and FP32 committed states")
    if matched != total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
