"""Run tree GDN output normalization with the AR tile shape in one launch."""
import sys
from pathlib import Path

python = Path(sys.argv[1]) / "python/sglang"
kernel = python / "kernels/ops/attention/fla/layernorm_gated.py"
source = kernel.read_text()
start = source.index("def _layer_norm_fwd(")
end = source.index("\n\nif _is_npu:", start)
body = source[start:end]
body = body.replace('    activation: str = "swish",\n', '    activation: str = "swish",\n    rows_per_block_override=None,\n')
marker = "    rows_per_block = calc_rows_per_block(M, x.device)"
assert body.count(marker) == 1
body = body.replace(marker, """    rows_per_block = (
        calc_rows_per_block(M, x.device)
        if rows_per_block_override is None
        else rows_per_block_override
    )""")
source = source[:start] + body + source[end:]
compile(source, str(kernel), "exec")
kernel.write_text(source)

model = python / "srt/models/qwen3_5.py"
source = model.read_text()
marker = "        core_attn_out = self.norm(core_attn_out, z)\n        core_attn_out = core_attn_out.reshape(z_shape_og)"
assert source.count(marker) == 2
before, _, after = source.rpartition(marker)
source = before + """        if forward_batch.forward_mode.is_target_verify():
            from sglang.kernels.ops.attention.fla.layernorm_gated import (
                _layer_norm_fwd,
                calc_rows_per_block,
            )

            core_attn_out, _, _ = _layer_norm_fwd(
                core_attn_out,
                self.norm.weight,
                self.norm.bias,
                self.norm.eps,
                z=z,
                group_size=self.norm.group_size,
                norm_before_gate=self.norm.norm_before_gate,
                is_rms_norm=True,
                activation=self.norm.activation,
                rows_per_block_override=calc_rows_per_block(
                    self.num_v_heads // self.attn_tp_size, core_attn_out.device
                ),
            )
        else:
            core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(z_shape_og)""" + after
compile(source, str(model), "exec")
model.write_text(source)
