# MetaX C500 Qwen3.8-27B + DFlash2

Run inside the MACA SGLang image. Set `INFER_VENV` to the image's Python prefix
(default `/opt/conda`). The launcher preserves the image's MACA library paths.
Install Python compatibility packages, when needed, under
`$SPECPILOT_DATA/shared/maca-python`. The assembled SpecPilot engine takes
precedence on the import path. Use the image's PyTorch, Triton, and sgl_kernel.

Put the two revisions listed in [config.json](config.json) under
`$SPECPILOT_DATA/shared/models` using the configured directory names.

```bash
export SPECPILOT_DATA=/data/specpilot-data
export INFER_VENV=/opt/conda
"$INFER_VENV/bin/python" -m pip install --no-deps \
  --target "$SPECPILOT_DATA/shared/maca-python" \
  -r settings/c500_cl_qwen38-27b_dflash2/requirements-maca.txt
export SPECPILOT_SETTING=c500_cl_qwen38-27b_dflash2
bash scripts/serve.sh c500_cl_qwen38-27b_dflash2 ar 0
bash scripts/stop.sh 30000
bash scripts/serve.sh c500_cl_qwen38-27b_dflash2 stock 0
bash scripts/stop.sh 30000
bash scripts/serve.sh c500_cl_qwen38-27b_dflash2 final 0
```

This configuration uses BF16, Triton attention, and eager execution,
with a 4096-token context and one active request. Stock verifies an 8-token chain. Final reuses the existing
SpecPilot tree implementation with a 32-node budget and GDN path validation.
W2 and two-level verification are disabled. The final configuration removes the
inherited 4 GiB reserve for optional features outside this BF16 configuration.
The static fraction is 0.95 and the KV token cap is 4096 for all three modes.

All three modes generated 64 tokens on the C500 at temperature zero with the
configured revisions. The stock chain matched the AR token IDs. The final tree
matched after passing the ancestor mask to Triton attention. The original
Triton path used a causal mask and first diverged at output position 38.

AR captures a batch-size-1 decode graph with eager prefill. On MACA 3.1.0.14
the 64-token greedy smoke test matched eager AR token for token. Set
`stock.ar_flags` to an empty list to rerun the eager AR baseline.
