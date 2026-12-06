# SpecPilot MACA SGLang port

Snapshot of the C500 migration based on upstream SpecPilot commit
`1058dc29481150e66ae11b8e8cf55ed60caf254a`.

The best completed pass measured 1.746× geometric mean of paired request
throughput ratios against MACA SGLang BF16 AR, 34.17 wall tok/s and
57.71 GiB peak GPU memory. All 20 complete output token ID sequences
matched AR. The two-pass rerun of this configuration was stopped on
request. The previous configuration reproduced 1.709× and 1.707× with
20/20 matches on each pass. The 8× goal remains open and optimization is
paused. Results use the fixed 20-request workload.

## Reproduce on the C500 image

1. Check out the upstream commit above at `/data/SpecPilot`.
2. From that checkout, run `git apply --check /path/to/specpilot-c500.patch`
   and `git apply /path/to/specpilot-c500.patch`.
3. Set up the pinned model snapshots and MACA image Python dependencies
   as described in the patched repository's
   `settings/c500_cl_qwen38-27b_dflash2/README.md`.
4. Place `results/c500-ar-graph-20.json` at
   `/data/specpilot-data/work/bench/c500-ar-graph-20.json`. Verify it with
   `sha256sum -c repro/sglang-ar-reference.sha256`.
5. Run the `repro/sglang-*.sh` launcher. It assembles the isolated SGLang
   engine, runs a prefix check, records the 20-request benchmark and checks
   output token IDs. The launcher uses port 30000 and GPU 0.
