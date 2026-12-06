"""Install AR-order BF16 projections in an isolated C500 verifier engine."""
import sys
from pathlib import Path

engine = Path(sys.argv[1]) / "python/sglang/srt"
kernel = engine / "layers/maca_ar_gemv.py"
kernel.write_text(Path(__file__).with_name("maca_ar_gemv_vector.py").read_text())
grouped = engine / "layers/maca_grouped_gemv.py"
grouped.write_text(Path(__file__).with_name("maca_grouped_gemv.py").read_text())
unquant = engine / "layers/quantization/unquant.py"
source = unquant.read_text()
anchor = "\ndef _can_accumulate_into_addend("
assert source.count(anchor) == 1
source = source.replace(anchor, '''
_c500_logged_projection_shapes = set()


def _c500_verify_linear(x, weight, bias):
    from sglang.srt.layers.maca_ar_rmsnorm import target_verify
    if target_verify.get() and bias is None and x.ndim == 2 and x.shape[0] > 1:
        from sglang.srt.layers.maca_ar_gemv import linear
        shape = tuple(weight.shape)
        if (shape in {(16384, 5120), (5120, 6144), (14336, 5120),
                      (34816, 5120), (5120, 17408), (16480, 5120), (96, 5120)}
                and x.dtype == weight.dtype == torch.bfloat16
                and x.is_cuda and x.is_contiguous() and weight.is_contiguous()):
            if shape not in _c500_logged_projection_shapes:
                import logging
                logging.getLogger(__name__).info("C500 AR-order projection %s", shape)
                _c500_logged_projection_shapes.add(shape)
            if shape == (96, 5120):
                from sglang.srt.layers.maca_grouped_gemv import grouped_gemv

                return grouped_gemv(x, weight)
            output = x.new_empty((x.shape[0], shape[0]))
            if shape == (5120, 6144):
                return linear(x, weight, output, 16, 16, 4)
            return linear(x, weight, output, 8, 8, 4)
    return F.linear(x, weight, bias)

''' + anchor)
count = source.count("return F.linear(x, layer.weight, bias)")
assert count == 2, count
source = source.replace("return F.linear(x, layer.weight, bias)",
                        "return _c500_verify_linear(x, layer.weight, bias)")
marker = "    else:\n        return F.linear(x, weight, bias)\n\n    if addend is not None:"
assert source.count(marker) == 1
source = source.replace(marker, marker.replace("F.linear", "_c500_verify_linear"))
compile(source, str(unquant), "exec")
unquant.write_text(source)
