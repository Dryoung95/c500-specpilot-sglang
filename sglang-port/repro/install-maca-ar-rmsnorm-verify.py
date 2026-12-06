"""Select AR-order Gemma RMSNorm for the assembled C500 Qwen verifier."""
import sys
from pathlib import Path

engine = Path(sys.argv[1]) / "python/sglang/srt"
module = engine / "layers/maca_ar_rmsnorm.py"
module.write_text(Path(__file__).with_name("maca_ar_rmsnorm.py").read_text() + '''

from contextvars import ContextVar
from functools import wraps

target_verify = ContextVar("c500_qwen_target_verify", default=False)


def use_ar_norm_for_verify(forward):
    @wraps(forward)
    def wrapped(self, input_ids, positions, forward_batch, *args, **kwargs):
        if not forward_batch.forward_mode.is_target_verify():
            return forward(self, input_ids, positions, forward_batch, *args, **kwargs)
        token = target_verify.set(True)
        try:
            return forward(self, input_ids, positions, forward_batch, *args, **kwargs)
        finally:
            target_verify.reset(token)

    return wrapped
''')

model = engine / "models/qwen3_5.py"
source = model.read_text()
marker = "        input_deepstack_embeds: Optional[torch.Tensor] = None,\n    ) -> Union[torch.Tensor, PPProxyTensors]:"
assert source.count(marker) == 1
start = source.rindex("    def forward(", 0, source.index(marker))
source = source[:start] + "    @_c500_verify_ar_norm\n" + source[start:]
source += "\n"
marker = "class Qwen3_5ForCausalLM("
assert source.count(marker) == 1
source = source.replace(marker, """from sglang.srt.layers.maca_ar_rmsnorm import use_ar_norm_for_verify as _c500_verify_ar_norm


""" + marker)
compile(source, str(model), "exec")
model.write_text(source)

layernorm = engine / "layers/layernorm.py"
source = layernorm.read_text()
start = source.index("class GemmaRMSNorm(")
end = source.index("\nclass ", start + 1)
section = source[start:end]
marker = "        variance = x.pow(2).mean(dim=-1, keepdim=True)"
assert section.count(marker) == 1
section = section.replace(marker, """        from sglang.srt.layers.maca_ar_rmsnorm import target_verify, variance_ar512

        squares = x.pow(2)
        if (_is_maca and target_verify.get() and orig_dtype == torch.bfloat16
                and x.ndim == 2 and x.shape[1] == 5120 and x.shape[0] > 1):
            variance = x.new_empty((x.shape[0], 1))
            variance_ar512[(x.shape[0],)](squares.contiguous(), variance, num_warps=8)
        else:
            variance = squares.mean(dim=-1, keepdim=True)""")
source = source[:start] + section + source[end:]
compile(source, str(layernorm), "exec")
layernorm.write_text(source)
