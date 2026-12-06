"""Install the batched AR-order Q/K reduction in the diagnostic verifier."""
import sys
from pathlib import Path

root = Path(sys.argv[1]) / "python/sglang/srt"
module = root / "layers/maca_ar_qk_norm_fused.py"
module.write_text(Path(__file__).with_name("maca_ar_qk_norm_fused.py").read_text())
path = root / "models/qwen3_5.py"
source = path.read_text()
mark = '        """Apply Q/K normalization with optional alt_stream overlap."""\n'
assert source.count(mark) == 1
source = source.replace(mark, mark + """        from sglang.srt.layers.maca_ar_rmsnorm import target_verify

        if (is_maca() and target_verify.get()
                and (self.num_heads, self.num_kv_heads, self.head_dim) == (24, 4, 256)
                and q.dtype == k.dtype == torch.bfloat16):
            from sglang.srt.layers.maca_ar_qk_norm_fused import normalize as fused_norm

            def normalize(tensor, heads, norm):
                x = tensor.reshape(-1, heads, 256).contiguous()
                return fused_norm(x, norm.weight, norm.variance_epsilon).reshape(tensor.shape)

            return normalize(q, 24, self.q_norm), normalize(k, 4, self.k_norm)
""")
compile(source, str(path), "exec")
path.write_text(source)
