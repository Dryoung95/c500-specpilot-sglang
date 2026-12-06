"""Check C1 WY launch tiles against the deployed 64-column, 8-warp kernel."""
import json
import os
import random

import torch

from check_wy_ancestors import graph_measure, same_bits, tree_layout
from sglang.srt.speculative import specpilot_tree_gdn as wy


@torch.inference_mode()
def main():
    torch.manual_seed(14287)
    rng = random.Random(177)
    n, h, hv, d = 32, 16, 48, 128
    dtype = torch.bfloat16
    shallow_sweep = os.environ.get("C1_CHECK_SHALLOW_WY") == "1"
    if shallow_sweep:
        cfg = [(64, 8), (32, 4)]
    elif os.environ.get("C1_WY_SMALL_TILES") == "1":
        cfg = [(32, 4), (32, 2), (16, 1), (16, 2), (16, 4), (32, 1), (64, 2)]
    else:
        cfg = [(bv, nw) for bv in (32, 64, 128) for nw in (4, 8, 16)]
    for tree in ("chain", "random", "star"):
        parents, _, _ = tree_layout(n, tree, rng)
        parents_t = torch.tensor([parents], device="cuda", dtype=torch.int32)
        layout = wy.build_wy_ancestors(parents_t)
        qkv = torch.randn((1, n, (2 * h + hv) * d), device="cuda", dtype=dtype)
        q, key, value = qkv.split([h * d, h * d, hv * d], dim=-1)
        opts = dict(
            A_log=torch.randn(hv, device="cuda"),
            dt_bias=torch.randn(hv, device="cuda"),
            a=torch.randn((n, hv), device="cuda", dtype=dtype),
            b=torch.randn((n, hv), device="cuda", dtype=dtype),
            q=q.view(1, n, h, d), k=key.view(1, n, h, d), v=value.view(1, n, hv, d),
            ssm_states=torch.randn((2, hv, d, d), device="cuda") * 0.05,
            cache_indices=torch.ones(1, device="cuda", dtype=torch.int32),
            parents=parents_t, ancestors=layout, scratch_rows=torch.ones(1, device="cuda", dtype=torch.int32),
            n_nodes=n,
        )
        scratch = dict(
            kn_buf=torch.zeros((2, n, h, d), device="cuda"),
            v_buf=torch.zeros((2, n, hv, d), device="cuda", dtype=dtype),
            g_buf=torch.zeros((2, n, hv), device="cuda"),
            beta_buf=torch.zeros((2, n, hv), device="cuda"),
        )
        wy._X4_WY_BV, wy._X4_WY_WARPS = 64, 8
        if shallow_sweep:
            wy._SKIP_SHALLOW_WY = False
        expected = wy.gdn_tree_paths_verify(**opts, **scratch)
        ref_scratch = {k: v.clone() for k, v in scratch.items()}
        for bv, nw in cfg:
            wy._X4_WY_BV, wy._X4_WY_WARPS = bv, nw
            if shallow_sweep:
                wy._SKIP_SHALLOW_WY = (bv, nw) != (64, 8)
            for x in scratch.values():
                x.zero_()

            def run():
                return wy.gdn_tree_paths_verify(**opts, **scratch)

            try:
                actual = run()
                expected_bits = same_bits(actual, expected)
                scratch_bits = all(same_bits(x, ref_scratch[k]) for k, x in scratch.items())
                us = graph_measure(run)
            except Exception as exc:
                import triton

                if not isinstance(exc, (triton.CompilationError, triton.OutOfResources)):
                    raise
                print(json.dumps(dict(tree=tree, bv=bv, warps=nw, error=str(exc)[-300:])), flush=True)
                continue
            print(json.dumps(dict(tree=tree, bv=bv, warps=nw, us=us,
                                  same_output=expected_bits, same_scratch=scratch_bits)), flush=True)


if __name__ == "__main__":
    assert os.environ["SPECPILOT_K_GDN_WY"] == "1"
    main()
