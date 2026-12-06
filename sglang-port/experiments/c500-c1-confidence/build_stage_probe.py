"""Add graph capture buffers to an isolated copy of the confidence engine."""

import shutil
import sys
from pathlib import Path


def update(root, name, replacements):
    path = root / name
    source = path.read_text()
    for old, new in replacements:
        assert source.count(old) == 1, (name, old)
        source = source.replace(old, new)
    compile(source, str(path), "exec")
    path.write_text(source)


def build(engine):
    root = engine / "python/sglang/srt"
    probe = Path(__file__).with_name("branch_stage_probe.py")
    shutil.copyfile(probe, root / "speculative/branch_stage_probe.py")
    import_line = "from sglang.srt.speculative import branch_stage_probe as _branch_stage\n"
    update(root, "models/qwen3_5.py", [
        ("from sglang.srt.speculative import specpilot_d8_attn", import_line + "from sglang.srt.speculative import specpilot_d8_attn"),
        ("""        projected_states_qkvz, projected_states_ba = self._forward_input_proj(
            hidden_states
        )

        if _is_xpu""", """        projected_states_qkvz, projected_states_ba = self._forward_input_proj(
            hidden_states
        )
        _branch_stage.record(forward_batch, self.layer_id, "gdn_norm_input", hidden_states)
        _branch_stage.record(forward_batch, self.layer_id, "gdn_qkvz_projection", projected_states_qkvz)
        _branch_stage.record(forward_batch, self.layer_id, "gdn_ba_projection", projected_states_ba)

        if _is_xpu"""),
        ("""        attn_result = self.attn(
            forward_batch,""", """        _branch_stage.record(forward_batch, self.layer_id, "gdn_conv_input", mixed_qkv)
        attn_result = self.attn(
            forward_batch,"""),
        ("""        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(z_shape_og)
        core_attn_out = core_attn_out.reshape(
            *core_attn_out.shape[:-2],
            core_attn_out.shape[-2] * core_attn_out.shape[-1],
        )

        output, _ = self.out_proj(core_attn_out)
        return output""", """        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(z_shape_og)
        core_attn_out = core_attn_out.reshape(
            *core_attn_out.shape[:-2],
            core_attn_out.shape[-2] * core_attn_out.shape[-1],
        )
        _branch_stage.record(forward_batch, self.layer_id, "gdn_gated_norm", core_attn_out)
        output, _ = self.out_proj(core_attn_out)
        _branch_stage.record(forward_batch, self.layer_id, "gdn_output_projection", output)
        return output"""),
        ("""        if _d8_attn.enabled():  # SPECPILOT_D8: one-kernel tree-verify attention (+ output gate)""",
         """        _branch_stage.record(forward_batch, self.layer_id, "attention_input", hidden_states)
        _branch_stage.record(forward_batch, self.layer_id, "attention_q", q)
        _branch_stage.record(forward_batch, self.layer_id, "attention_k", k)
        _branch_stage.record(forward_batch, self.layer_id, "attention_v", v)
        if _d8_attn.enabled():  # SPECPILOT_D8: one-kernel tree-verify attention (+ output gate)"""),
        ("""        attn_output = self.attn(q, k, v, forward_batch)

        if self.attn_output_gate:""", """        attn_output = self.attn(q, k, v, forward_batch)
        _branch_stage.record(forward_batch, self.layer_id, "attention_core", attn_output)

        if self.attn_output_gate:"""),
        ("""        output, _ = self.o_proj(attn_output)
        return output""", """        _branch_stage.record(forward_batch, self.layer_id, "attention_gate", attn_output)
        output, _ = self.o_proj(attn_output)
        _branch_stage.record(forward_batch, self.layer_id, "attention_output_projection", output)
        return output"""),
        ("""            # Process deepstack embeddings if provided""", """            _branch_stage.record(forward_batch, layer_idx, "layer_hidden", hidden_states)
            _branch_stage.record(forward_batch, layer_idx, "layer_residual", residual)

            # Process deepstack embeddings if provided"""),
    ])
    update(root, "layers/attention/linear/gdn_backend.py", [
        ("import torch\n", "import torch\n" + import_line),
        ("""            mixed_qkv = mixed_qkv_processed.transpose(1, 2).view(seq_len, -1)""",
         """            mixed_qkv = mixed_qkv_processed.transpose(1, 2).view(seq_len, -1)
            _branch_stage.record(forward_batch, layer.layer_id, "gdn_conv_output", mixed_qkv)"""),
        ("""                core_attn_out = gdn_tree_paths_verify(
                    A_log=layer.A_log,""", """                _branch_stage.record_gdn_replay(
                    forward_batch, layer.layer_id, ssm_states, cache_indices[:bs_v],
                    query, key, value, a, b, layer.A_log, layer.dt_bias,
                    retrieve_parent_token, forward_metadata.specpilot_wy_ancestors,
                )
                core_attn_out = gdn_tree_paths_verify(
                    A_log=layer.A_log,"""),
        ("""                    ancestors=forward_metadata.specpilot_wy_ancestors,
                )
            elif use_replayssm_fold:""",
         """                    ancestors=forward_metadata.specpilot_wy_ancestors,
                )
                _branch_stage.record(forward_batch, layer.layer_id, "gdn_wy_output", core_attn_out.squeeze(0))
            elif use_replayssm_fold:"""),
    ])
    update(root, "speculative/dflash_worker_v2.py", [
        ("        if SIMULATE_ACC_LEN > 0:", """        if os.getenv("SPECPILOT_C500_BRANCH_STAGE_DIR") and tree_acc is not None:
            from sglang.srt.speculative.branch_stage_probe import dump

            dump(batch, prefix_lens, tree_step, tree_acc, logits_output.next_token_logits)

        if SIMULATE_ACC_LEN > 0:"""),
    ])


if __name__ == "__main__":
    build(Path(sys.argv[1]))
