"""Tune the time-major GDN convolution without changing its arithmetic."""
import json
import random

import torch

from check_wy_ancestors import graph_measure, same_bits, tree_layout
from sglang.srt.speculative.specpilot_db_conv import tree_conv_verify


@torch.inference_mode()
def main():
    torch.manual_seed(1454)
    rng = random.Random(1454)
    n, dim = 32, 10240
    dtype = torch.bfloat16
    for kind in ("random", "chain", "star"):
        parents, _, _ = tree_layout(n, kind, rng)
        parents[0] = 0
        parent = torch.tensor([parents], device="cuda", dtype=torch.int32)
        x = torch.randn((1, n, dim), device="cuda", dtype=dtype).transpose(1, 2)
        state = torch.randn((2, 3, dim), device="cuda", dtype=dtype).transpose(1, 2)
        weight = torch.randn((dim, 4), device="cuda", dtype=dtype)
        xin = torch.zeros((2, n, dim), device="cuda", dtype=dtype)
        i = torch.ones(1, device="cuda", dtype=torch.int32)
        opts = dict(conv_state_indices=i, xin=xin, xin_indices=i, parents_given=True,
                    retrieve_next_token=parent, retrieve_next_sibling=parent,
                    retrieve_parent_token=parent)
        reference = tree_conv_verify(x, state, weight, None, "silu", **opts)
        reference_xin = xin.clone()
        for block, warps in ((128,4),(32,1),(32,4),(64,2),(64,4),(128,2),(256,4),(256,8)):
            xin.zero_()

            def run():
                return tree_conv_verify(x, state, weight, None, "silu", block_n=block,
                                       num_warps=warps, **opts)

            result = run()
            correct = same_bits(reference, result) and same_bits(reference_xin, xin)
            print(json.dumps(dict(tree=kind, tile=block, warps=warps, exact=correct, us=graph_measure(run))),
                  flush=True)


if __name__ == "__main__":
    main()
