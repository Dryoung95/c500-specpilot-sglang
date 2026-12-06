"""Install eager single-request tree decode on a disposable SGLang engine."""
import sys
import shutil
from pathlib import Path

module = Path(sys.argv[1])
source = module.read_text()
device_metadata = "--device-metadata" in sys.argv[2:]
if device_metadata:
    target = module.parents[3] / "kernels/ops/attention/specpilot_tree_decode_metadata.py"
    shutil.copyfile(Path(__file__).with_name("tree_decode_metadata.py"), target)
start = source.index("    def forward_extend(")
marker = "        # Split-KV EAGLE-verify fast path"
index = source.index(marker, start)
body = '''        metadata = self.forward_metadata
        if (
            forward_batch.forward_mode.is_target_verify()
            and forward_batch.batch_size == 1
            and metadata.custom_mask is not None
            and metadata.custom_mask.dtype in (torch.bool, torch.uint8)
            and sliding_window_size == -1
            and self.page_size == 1
            and not self.use_mla
            and not self.enable_deterministic
            and sinks is None
            and score_mod is None
            and aux_tensors is None
            and save_kv_cache
        ):
            nodes = q.shape[0]
            prefix_length = int(kv_indptr[1])
            width = prefix_length + nodes
            mask_start = int(metadata.mask_indptr[0])
            mask = metadata.custom_mask[mask_start:mask_start + nodes * width].reshape(nodes, width)
            visible = mask.nonzero()
            physical = torch.cat((kv_indices[:prefix_length],
                                  forward_batch.out_cache_loc.to(kv_indices.dtype)))
            decode_indices = physical[visible[:, 1]].contiguous()
            lengths = mask.sum(dim=1, dtype=torch.int32)
            decode_indptr = torch.cat((lengths.new_zeros(1), lengths.cumsum(0, dtype=torch.int32)))
            splits = torch.empty_like(lengths)
            for i in range(nodes):
                self.get_num_kv_splits(splits[i:i + 1], lengths[i:i + 1])
            heads = layer.tp_q_head_num
            logits = q.new_empty((nodes, heads, self.max_kv_splits, layer.v_head_dim),
                                 dtype=torch.float32)
            lse = q.new_empty((nodes, heads, self.max_kv_splits), dtype=torch.float32)
            key, value = self.token_to_kv_pool.get_kv_buffer(layer.layer_id)
            self.decode_attention_fwd(
                q.view(nodes, heads, layer.qk_head_dim), key, value,
                o.view(nodes, heads, layer.v_head_dim), decode_indptr, decode_indices,
                logits, lse, splits, self.max_kv_splits, layer.scaling,
                k_descale, v_descale, logit_cap=logits_soft_cap,
                xai_temperature_len=layer.xai_temperature_len, enable_lean=False,
            )
            return o

'''
if device_metadata:
    a = body.index("            prefix_length =")
    b = body.index("            key, value", a)
    body = body[:a] + '''            from sglang.kernels.ops.attention.specpilot_tree_decode_metadata import (
                build_tree_decode_metadata,
            )

            heads = layer.tp_q_head_num
            # Build once for this verification forward. All full-attention
            # layers share the logical-to-physical mapping and scratch.
            first_layer = getattr(self, "_c500_tree_decode_first_layer", layer.layer_id)
            self._c500_tree_decode_first_layer = first_layer
            if layer.layer_id == first_layer or not hasattr(metadata, "_c500_tree_decode"):
                if not getattr(self, "_c500_tree_decode_logged", False):
                    print("C500 tree attention: using device decode metadata", flush=True)
                    self._c500_tree_decode_logged = True
                csr = build_tree_decode_metadata(
                    metadata.custom_mask, kv_indptr, metadata.mask_indptr,
                    kv_indices,
                    (metadata.out_cache_loc_full_physical
                     if metadata.out_cache_loc_full_physical is not None
                     else forward_batch.out_cache_loc),
                    self.max_context_len,
                    self.max_kv_splits, self.device_core_count,
                    heads, layer.tp_k_head_num, self.static_kv_splits,
                )
                logits = q.new_empty(
                    (nodes, heads, self.max_kv_splits, layer.v_head_dim), dtype=torch.float32
                )
                lse = q.new_empty((nodes, heads, self.max_kv_splits), dtype=torch.float32)
                metadata._c500_tree_decode = (*csr, logits, lse)
            decode_indptr, decode_indices, splits, logits, lse = metadata._c500_tree_decode
''' + body[b:]
source = source[:index] + body + source[index:]
compile(source, str(module), "exec")
module.write_text(source)
