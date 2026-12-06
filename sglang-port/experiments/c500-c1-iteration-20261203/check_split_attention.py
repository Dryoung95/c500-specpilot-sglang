import json
from random import Random

import torch

from check_wy_ancestors import graph_measure, tree_layout
from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul
from sglang.srt.speculative.specpilot_d8_attn import tree_attention


def main():
    torch.manual_seed(905)
    rng = Random(905)
    dtype = torch.bfloat16
    width, hq, hkv, d = 32, 24, 4, 256
    for length in (512, 4096):
        for kind in ("chain", "random"):
            _, ancestors, _ = tree_layout(width, kind, rng)
            tree_mask = ancestors[0].cuda() | torch.eye(width, device="cuda", dtype=torch.bool)
            visible = torch.cat((torch.ones((width, length), device="cuda", dtype=torch.bool), tree_mask), dim=1)
            packed = visible.flatten().to(torch.uint8)
            slots = length + width + 23
            locations = torch.randperm(slots, device="cuda")[:length + width]
            prefix_slots, node_slots = locations[:length], locations[length:]
            k = torch.randn((slots, hkv, d), device="cuda", dtype=dtype)
            v = torch.randn_like(k)
            keys, values = k[node_slots], v[node_slots]
            q = torch.randn((width, hq, d), device="cuda", dtype=dtype)
            gate = torch.randn_like(q)
            o = torch.empty_like(q)
            q_offsets = torch.tensor([0, width], device="cuda", dtype=torch.int32)
            kv_offsets = torch.tensor([0, length], device="cuda", dtype=torch.int32)
            mask_offsets = torch.tensor([0, packed.numel()], device="cuda", dtype=torch.int64)
            head = torch.arange(hq, device="cuda") // (hq // hkv)
            s = d ** -0.5

            def reference():
                extend_attention_fwd(
                    q, keys, values, o, k, v, q_offsets, kv_offsets, prefix_slots, packed, True,
                    mask_offsets, width, 1.0, 1.0, sm_scale=s, page_size=1,
                )
                fused_sigmoid_mul(o.view(width, -1), gate, inplace=True)

            def candidate(splits):
                return tree_attention(
                    q, k, v, prefix_slots, kv_offsets[1:], node_slots, packed,
                    gate, s, width, splits=splits, bm=32, bn=32, num_warps=4,
                    pdl=False, packed_tree=True,
                ).view_as(q)

            reference()
            k_float, v_float = (tensor[locations][:, head, :].float() for tensor in (k, v))
            scores = torch.einsum("nhd,khd->nhk", q.float(), k_float) * s
            weights = scores.masked_fill(~visible[:, None, :], float("-inf")).softmax(-1)
            expected = torch.einsum("nhk,khd->nhd", weights, v_float)
            expected = expected.to(dtype).float() * gate.float().sigmoid()
            baseline_rmse = (o.float() - expected).square().mean().sqrt().item()
            ref_us = graph_measure(reference) if kind == "random" else None
            for splits in (4, 8, 16):
                out = candidate(splits)
                assert torch.isfinite(out).all(), (length, kind, splits)
                err = out.float() - expected
                rmse = err.square().mean().sqrt().item()
                max_abs = err.abs().max().item()
                print(json.dumps(dict(length=length, tree=kind, splits=splits,
                                      reference_rmse=baseline_rmse, candidate_rmse=rmse,
                                      candidate_max_abs=max_abs, reference_us=ref_us,
                                      candidate_us=graph_measure(lambda: candidate(splits)) if ref_us else None)),
                      flush=True)
                # Allow the usual differences in BF16 softmax/output rounding.
                assert rmse <= baseline_rmse * 1.5 and max_abs < 0.01, (length, kind, splits)


if __name__ == "__main__":
    main()
