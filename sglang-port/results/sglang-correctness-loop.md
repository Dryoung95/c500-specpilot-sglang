# C500 SpecPilot / SGLang correctness gate

Reference is the existing graph-mode SGLang BF16 AR result in
`/data/specpilot-data/work/bench/c500-ar-graph-20.json`. Keep the model
revisions, prompts, generation options and request concurrency fixed.
A candidate passes only when all 20 full output-ID sequences match,
including their lengths. Run timing after this gate. Compute the geometric
mean of the 20 per-request throughput ratios against the fixed reference.
The speed target is 8×.

## Investigations

- 16-node Tree-WY with IEEE GDN reaches 4/20 exact matches and 4.27×
  geometric-mean throughput. Treat the speed as diagnostic only.
- Rowwise LM head did not move any of the 16 first divergence positions.
- The deterministic GEMM experiment also changed reference AR tokens.
  Equality under that alternate AR execution does not satisfy the gate.
- The mbpp-185 single-request eager trace reproduces the original AR output
  prefix and finds the first AR/Tree output discrepancy at token 22
  (1-based). On the shared prefix the first layer normalized input agrees
  exactly, while its QKVZ projection differs from the first compared row.
  GDN discrepancies appear downstream. The trace does not isolate the
  contribution of GDN arithmetic from propagation of projection changes.

## Next experiment

Run `sglang-row-proj-trace.sh` with the same 16-node tree. In the diagnostic
engine only, recompute layer 0 verification projections one row at a time
through the existing projection dispatch. Compare the saved tensors with
`python analyze-row-proj-trace.py`. Check QKVZ, BA, GDN, and the first output
divergence before deciding which operator to investigate next. The trace
synchronizes with the host and the row loop is diagnostic, so neither is a
performance measurement.

The row projection experiment finished. For all 21 shared-prefix decode
rows, the recorded QKVZ and BA projections matched AR exactly. The first
row still had 438 different GDN output elements (maximum 0.00390625),
and the output still first diverged at token 22 (90410 vs 14235).
Use `sglang-gdn-input-trace.sh` and `analyze-gdn-input-trace.py`
to compare post-convolution QKV, gates and incoming root state.

`check-sglang-correctness.py` implements the full-output gate. The record
`wy16-full-token-gate.log` shows the 16 first divergences from the
archived benchmark, and `sglang-ar-reference.sha256` pins the baseline file.

On the first matched row (position 67), post-Conv1D QKV, gates a/b, and
the incoming SSM state match AR exactly. The different GDN output on that
row therefore exists with identical recorded tensor inputs. This isolates
a difference between the AR and Tree-WY recurrence implementations.
Run the same trace with WY disabled, retaining the SGLang path recurrence.

Disabling WY left the first root GDN mismatch at 438 elements and the first
token mismatch at 22. The server logs confirm AR uses SGLang's Triton
packed decode path. Source inspection identified a common arithmetic
difference in both tree paths: packed decode rounds sigmoid(b) to the
input dtype before recurrence, while the tree keeps it as FP32. The
`sglang-path-beta-trace.sh` diagnostic mirrors that rounding in the tree
while leaving the AR baseline unchanged.

For every recurrence candidate, compare the first root output with
identical inputs, then the next root's incoming state after a real
accepted path. Advance to the 20-request graph-mode run after the short
repro moves in the expected direction. If the tree still changes a greedy
decision, use the recorded first mismatch to probe a common prefix and
locate the earliest remaining operator discrepancy. Recheck the full
gate after each performance change and use repeated timings once it
passes.

Matching AR's beta rounding with the path recurrence produces exact
layer-0 GDN output on all 21 shared-prefix decode rows, plus exact
incoming SSM state at the second tree root. First full-model output
divergence is still at token 22. The permanent configuration has not
adopted this diagnostic patch. `sglang-wy-beta-20.sh` applies only the
rounding change in a separate graph-mode engine and runs the full gate.
The path and WY recurrence results must be evaluated separately.

Despite exact GDN recurrence on the first layer, that layer's final hidden
state still differs on all 21 compared rows. On the initial root, max
absolute difference is 0.00048828125 and the residual is exact.
`sglang-gdn-downstream-trace.sh` captures gated norm, attention output
projection and MLP input/output for the next localization step.

## Graph-mode WY beta result

The real C500 run completed 20/20 generation requests. The strict token
gate returned 2/20 exact matches, versus 4/20 with the prior candidate.
Throughput was 78.28 tok/s aggregate, 4.334× per-request geometric
mean against AR, 6.36 accepted tokens per verification by the benchmark
counter, and 57.65 GiB peak. These are diagnostic numbers because token
equality failed. See `wy-beta-20-token-gate.log` and
`/data/specpilot-data/wy-beta-20/bench/c500-sglang-wy-beta-20.json`.
The graph result does not establish recurrence parity for WY.

The post-GDN probe found two independently observable differences on
the initial root. Gated norm was exact, but attention output projection
differed in 5 entries. The MLP input was exact, but MLP output differed
in 371 entries. The next probe recomputes those two layer-0 operations
one row at a time through the original operators in
`sglang-row-downstream-trace.sh`. Treat rowwise execution as a diagnostic.

Rowwise layer-0 attention output projection and MLP, combined with the
prior rowwise inputs and beta rounding, give 23/23 identical output
tokens on the mbpp-185 short request. All eight recorded layer-0 stages
are exact for 23 shared decode rows. The first row first differs at
model layer 1 (zero-based), with hidden max difference 0.00024414 and
residual max difference 0.00097656. The short run is eager and
instrumented. `sglang-row-downstream-prefix.sh` checks two 128-token
prefixes against the archived graph AR, including gsm8k-1182, which
diverged at token 4 on the graph WY beta candidate.

Extended the same eager diagnostic to 128 tokens against the stored AR
prefix. gsm8k-1182 matched all 128 tokens. mbpp-185 matched the first 42,
then differed (AR 9989, tree 10033). The next localization target is
model layer 1 and later stages with the layer-0 intervention in place.

With layer 0 and layer 1 both using rowwise BF16 linears and the path
recurrence plus beta rounding, all eight recorded layer-1 stages
matched on 21 shared-prefix decode rows. The first remaining difference
on the initial root moved to layer 2 (zero-based). Full logits still
selected a different token at position 22 on mbpp-185, showing that the
token divergence position alone is not a monotonic layer diagnostic.

An mcTracer capture on real layer-0 fused gate/up weights and input
confirmed that AR (one row) uses `b16gemvt_wave_kernel<4, 4, 8, ...>`;
the 16-row path uses a tiled BF16 GEMM. The native
`mcblasTSTgemvStridedBatched` with stride-zero shared weight matched all
557056 output elements, but measured about 3.46 ms vs 0.25 ms for GEMM
and 3.59 ms for the rowwise reference. The native call is a useful
correctness control for this shape, but its speed leaves the shared
weight traffic problem unsolved. See `mcblas-batched-gemv.log`.

`sglang-model-rowwise-prefix.sh` checks an isolated eager target model
with rowwise BF16 linear dispatch in every decoder layer during tree
verification. It retains the original AR and uses the tree path with
beta rounding. This is a slow diagnostic to expose any remaining
numerical differences beyond batched linear dispatch.

The all-layer rowwise diagnostic reproduced the 128-token outcomes from
the layer-0-only experiment. The independent position-108 trace (the
42nd output token consumed to predict token 43) confirmed that layer 0
is already different there, with 855 differing hidden elements and 24
residual elements. Early layer parity was insufficient to extrapolate
across later tree blocks. The next trace captures layer-0 stages and
GDN inputs on all shared rows through that later divergence.

The first GEMV reduction-layout search matched a small sample on several
layouts. On 9,551 sampled outputs across eight real and eight random
rows, the best layouts still had 31 discrepancies. No approximation
from this search qualifies as an exact GEMV replacement.

The 45-token all-rowwise trace found the earliest observed layer-0
difference at input position 91, before the GDN recurrence, in Gemma
RMSNorm. On the real embedding and learned norm weight, the batched
native PyTorch formula reproduced the captured difference exactly
(one BF16 element, abs 0.001953125). Applying the same formula to a
single row matched the archived AR activation. The tree root state
first differed at position 97; the trace alone does not assign all of
that state error to RMSNorm. Matching every GemmaRMSNorm invocation to
AR shape in the isolated model-forward probe caused mbpp-185's first
output difference to move back to token 22. Further work needs
stage-level isolation of normalization, attention and state arithmetic
rather than selecting approximate kernels by a single divergence index.

The layer-0-only input RMSNorm intervention (all-layer rowwise linears
and path beta rounding held fixed) restored exact layer-0 normalized
inputs, projections, post-Conv1D QKV, GDN outputs and sampled root
states on the 42-token common prefix. The prior position-97 root
state mismatch (386,030 elements) disappeared. Token 43 still
diverged. The earliest remaining layer-0 stage mismatch is the gated
norm at position 99 (one BF16 element). The short trace does not measure
the candidate's performance.

Adding rowwise layer-0 gated normalization made all eight recorded
layer-0 activations exact at all 42 common-prefix inputs, with exact
post-convolution QKV, gates and sampled GDN root states. Full output
still diverged at token 43 (AR 9989, tree 10033). The first differing
decoder layer is 3 on position 67 (the first full-attention layer) and
1 on position 108 (the input producing the divergent token), using
zero-based layer numbers. See first-gated-layer-differences.log.
The final engine and scripts are diagnostic only, and the regular
configuration was restored after this run.

The second decoder layer matched AR through its attention output on
all 42 shared decode inputs. The first MLP-input mismatch was at
position 97 (one BF16 element). Only changing this layer's post-attention
RMSNorm to run with the AR row shape restored exact outputs at all
eight captured stages and both GDN streams across the 42 positions.
Token 43 remained different. At input position 108, the earliest
remaining difference moved to decoder layer 2 (zero-based). At the
initial decode position 67, it was decoder layer 3, the first full
attention layer, so the next run captures its QKV, gate, raw attention
and MLP stages.

The 5120-wide reduction-order reconstruction was exact on the initial
32 generated rows, but on a larger range of magnitudes it differed
on 83/512 BF16-derived rows and 68/512 FP32 rows. It is unsuitable
as an exact batched RMSNorm replacement in its current form.

The full-attention stage trace completed for layer 3 (zero-based).
On the first root at position 67, its normalized input, post-RoPE
Q/K, V and output gate all match exactly. Raw attention differs in
835 elements (max abs 0.0078125). This difference is observable before
the output gate or projection. To distinguish the attention kernel's
arithmetic from the cache contents and indexing, the next comparison
needs the actual visible prefix KV and the root's cache entry.
See full-attn-stage-differences.log. The normal config was restored
and the frozen AR result passed its SHA-256 check.

The first full-attention root sees all 67 prefix KV pairs plus its own
KV, in the same logical order as AR. All captured entries matched.
Independent C500 replays reproduced the tree extend output and AR
decode output exactly on those tensors, including the 835-element
difference between kernels. Packing all 16 tree nodes into one
decode-kernel call with per-node visible-KV indices matched AR at
14 of the 15 comparable positions. At position 74, the captured Q
already differs by one element. This replay uses a fixed split count
that matches this short AR context. An integrated variant needs
capture-safe KV metadata, the reference split policy across lengths,
and reuse of the shared prefix buffers to avoid per-node KV copies.
See full-attn-kernel-replay.log.

Integrated eager tree decode in an isolated final engine
(`install-tree-decode-attention.py`). It builds per-node visible KV
indices from the real boolean mask and calls the original decode split
selector separately for each node, preserving single-request policy.
The batched decode kernel directly uses the existing physical KV pool.
On a real 45-token mbpp-185 request, all ten captured layer-3 stages
are exact at the first root, and its earliest decoder-layer mismatch
moves from layer 3 to layer 6 (zero-based). The complete request still
differs, now first at token 22 rather than 43 in the preceding
diagnostic. Position 74 still has the earlier captured Q discrepancy.
This eager diagnostic uses host indexing and dynamic nonzero; its
timings are not a candidate speed measurement. For a graph candidate,
compute visible indices and row lengths once on-device with reusable
buffers, and preserve single-request split policy per node. Verify
layer-stage parity and then the fixed-token gate.

Added a two-launch Triton metadata builder for single-request tree
decode. It compacts each visible suffix into ordered physical KV
indices, reuses the actual prefix KV pool, and reproduces the
single-request dynamic decode split policy per node. The attention
layers reuse the index and scratch tensors within each verification.
The C500 test matches the eager reference for eight prefix lengths
from 0 to 4096, including the captured real tree mask at length 67.
A single captured graph also replays correctly after changing prefix
length, mask and draft slots. See tree-decode-metadata.log.

The first graph attempt bypassed the new branch because SGLang's
captured mask uses uint8 (eager uses bool). That run was stopped.
After accepting both mask dtypes, the server logs confirm that the
new branch is compiled into the 16-node target verify graph. The
standalone GPU metadata check does not establish end-to-end token
parity. The graph benchmark uses the fixed 20 requests with the
unmodified GDN WY path and will count all reported token differences.

The first active graph run produced 0/20 exact outputs and early
divergences at tokens 3–6, so its 5.337× is invalid. The replay probe
showed the packed KV indptr was frozen from graph warmup (17 entries
per node), while the graph's input mask, prefix length and draft
physical locations did update. The metadata cache survived warmup
and skipped building the indices when the graph was captured.
Rebuilding at the first eligible attention layer on each target
forward records both metadata kernels in the graph, and the remaining
layers share the rebuilt buffers. The same probe on real replays now
matches all checked lengths, masks, slots and indices, including 68–82
visible tokens for the first mbpp tree. The 23-token checks match AR
on gsm8k-1182 and diverge at token 22 on mbpp-185. The corrected full
20-request run is sglang-tree-device-fixed-20.sh.

The corrected active graph completed all 20 requests. Four complete
token sequences match the frozen AR reference. The archived JSON,
per-request first-divergence log and aggregate diagnostic numbers
are identified by tree-device-fixed-20. The run used one measured pass.

With corrected graph tree decode held fixed, the exact-path recurrence
plus BF16 beta rounding completed all 20 requests: 7 exact, 64.53
aggregate tok/s, 3.406× geomean, accept length 6.04, peak 57.66 GiB.
It retains all four matches from the WY run and additionally matches
gsm8k-211, gsm8k-877 and mbpp-52. Since recurrence implementation and
beta precision changed together, the run does not attribute the gain
to one of those changes alone.

On the 13 mismatches, teacher-forcing the archived AR prefix as a
prefill request and generating one token gave the free-running AR
choice in six cases and the free-running tree choice in seven cases.
This comparison takes the prefill path, so it does not directly
reproduce recurrent decode state or compare verification logits.
The original logprob-enabled request hit the tree worker's explicit
NotImplementedError; the successful retry requests token IDs only.
See sglang-tree-device-path-beta-prefix.log and its error companion.

Graph-mode real decode capture for mbpp-185 at output token 22
(last common input token 1149, position 87) confirmed AR scores
24.25 and 24.125 for IDs 90410 and 14235 respectively. Tree logits
are 24.125 for both, and the actual greedy decision is 14235.
The LM-head input has 4526/5120 differing entries, max abs 0.1875.
Re-evaluating the two original BF16 weight rows in FP64 reproduces
the rounded production scores for both inputs. The unrounded AR
scores favor 90410 (24.19071 vs 24.17968); the tree's unrounded
scores favor 14235 (24.15569 vs 24.16193). An FP32 head or a changed
tie-break alone therefore cannot restore AR on this example. Focus
on upstream state and activations. The first AR hidden capture was
overwritten by an eager call. Restricting the probe to actual graph
capture and rerunning AR fixed the measurement.

Graph-mode first-layer probes show exact norm input on the first mbpp-185
decode row, then nine differing QKVZ entries (max 0.03125). At the input
that predicts output token 22, QKVZ differs in 11 entries. Recomputing
only the first-layer input projections using the original one-row
dispatch inside graph capture makes QKVZ, BA, GDN and gated norm exact
at both positions. The attention output projection still differs in
five entries at each position. The real 24-token request now matches AR
exactly, including the original divergence. This intervention is a
diagnostic, with no new timing or 20-request correctness claim.

The graph-mode 20-request run without probes tested only layer-0
rowwise QKVZ/BA on the 7/20 path-beta candidate. It regressed to
3/20 exact. The 24-token mbpp-185 success does not generalize to
the fixed full test. Artifact: tree-device-first-row-20-summary.json
and tree-device-first-row-20-token-gate.log. Do not adopt the variant.

The WY solve already uses IEEE FP32 dot on MACA. An isolated experiment
replaced its polynomial solve by FP32 forward substitution in ancestor
order, while retaining BF16 beta rounding, packed tree decode and
graph mode. The 20-request gate regressed from 6/20 to 4/20, so this
operation order is not adopted. See tree-wy-substitution-20-summary.json
and tree-wy-substitution-20-token-gate.log.

With BF16 beta rounding and graph tree decode held fixed, expanding
Tree-WY from 16 to 32 nodes increased accept length from 6.14 to 6.25,
but reduced aggregate throughput from 93.31 to 79.35 tok/s and exact
matches from 6/20 to 4/20. Relative geomean speed dropped from 4.88×
to 4.17×. Keep the scope fixed and investigate verification cost and
upstream numeric parity before widening this configuration further.

The graph GDN state probe compares layer-0 SSM inputs at each
common-prefix tree root against the AR decode at the same position.
It shows a state mismatch after the first accepted block with the
original batched projection, and the first-root state was exact.
See graph-gdn-root-differences.log and the independent controlled
row-projection rerun graph-gdn-root-row-differences.log.

Replayed the first layer's QKVZ using the real 21 shared activations
and checkpoint weights in FP64, followed by a single BF16 rounding.
It disagrees with the frozen AR arithmetic in 18 of 344,064 values
and with tree arithmetic in 168. Six mismatches are on entries where
AR and tree already agree. An accurate dot product alone is therefore
insufficient for exact AR tensor parity on real activations. See
replay-qkvz-precision.py and its output log.

Tree-WY BV=32 (16 nodes, BF16 beta, graph tree decode) completed
the fixed 20-request benchmark. The default BV=64 comparator had
6/20 and 4.883×, whereas BV=32 gave 5/20 and 4.890×. The speed
difference is small for a single pass and exactness regressed.

On the path recurrence with BF16 beta and graph tree decode, reducing
the verify kernel V tile from 32 to 16 preserved every full output
across the 20 requests. Candidate aggregate throughput rose from
64.53 to 76.39 tok/s and geomean speed from 3.406× to 4.052× vs AR.
AR exactness is still 7/20. See tree-device-path-bv16-20-summary.json.

V tiles 16, 8 and 4 preserved identical outputs for every request
on the BF16-beta path recurrence. Tile 8 measured 77.74 tok/s and
4.133×, tile 4 measured 72.30 tok/s and 3.856×. Both remain 7/20
against AR. The data favor tile 8 over tile 4 on this one-pass test.

With verification V tile 8, changing the GDN commit tile from 32 to 8
preserved all 20 complete outputs. One pass measured 77.90 tok/s and
4.144× versus 77.74 tok/s and 4.133×. No isolated commit time was
collected, so the pass cannot establish a commit-specific improvement.

## Fixed-workload optimization loop

The frozen SGLang AR JSON must pass sglang-ar-reference.sha256. Keep
the checkpoint revisions, inputs, greedy sampling, output cap and
concurrency fixed. Run GPU experiments serially. Compare complete
token ID arrays, including output length, for every request. Record
the first differing position (one-based) and continue numerical
diagnosis on the same AR prefix when a candidate fails. Save each
candidate's launch recipe, code changes, and raw benchmark JSON.

The AR-order four-tap GDN convolution, exact projections and head,
grouped BA, and fused AR-order Q/K norm passed 20/20 (19,967 tokens).
The run measured 1.007655× per-request geometric mean throughput,
19.056 aggregate tok/s, 6.076 tokens per verification round and
57.625 GiB peak. See tree-device-ar-conv-order-20-comparison.json.
Keep this configuration as the correctness reference.

First isolate the LM head by testing the original batched head with all
other components held fixed. If it diverges, inspect native and exact
logits on identical hidden inputs. A top-k replay is diagnostic until
candidate coverage is established. Replay the AR-order model projection
kernels on real activations, seek lower cost at the same reduction
order, and profile the complete verification round before the next
isolated change. Recheck 20/20 for every promoted configuration.
Report isolated timing with repeated passes before accepting a speed
gain. The endpoint is 20/20 with a per-request geometric mean of at
least 8× against the frozen AR SGLang run.

The native LM head also passed 20/20 with the same 3,286 rounds.
One pass measured 1.047786×, 19.811 aggregate tok/s and 57.625 GiB.
The next ablation restores native GEMM for MLP gate/up and down only.
Its initial launch inherited the concurrent head probe's trace flag
through the shared setting file. That attempt was stopped and logged
separately. The clean retry starts after the probe has exited and the
unmodified setting has been restored.

Independent replay of the mt-bench-66 head capture compared 928
verification rows with identical hidden states. Native GEMM differed
from AR-order logits by at most 0.125 and preserved all 928 greedy
winners. The observed maximum is specific to those captured rows.
The local stable argsort API required a keyword dimension; the
corrected audit is graph-mt66-native-head-errors-retry.json.

The clean MLP ablation differs from its native-head reference in
only unquant.py across 1,704 assembled engine Python files. Its
launcher retains the same tree width and recurrence settings.
At the current acceptance length, 8× requires about 40.33 ms per
verification round by the same end-to-end geometric mean metric,
versus the measured 307.90 ms. If both native MLP projections pass
20/20, the queued follow-up tests native full-attention QKV while
retaining the MLP change. If they fail, it isolates native MLP down
on top of the last passing reference. See queue-sglang-next-projection-20.sh.

Synchronized server trace replay for mt-bench-66 (58 rounds per
head variant) attributes 97.3% of timed-stage duration to target
verification with the native head. Median stage times are 7.55 ms
draft, 349.97 ms verify, 0.39 ms accept and 0.76 ms commit. These
probe runs include diagnostic instrumentation, and the timed stages
stop before writing the committed target hidden states into the
draft cache. Compare end-to-end speed only from the uninstrumented
20-request result. See c500-verify-trace-stage-comparison.json.

Native GEMM for both MLP projections measured 2.335140×,
44.0246 aggregate tok/s and 138.37 ms/verify geometric mean,
with 6.081 tokens per verification. It returned only 3/20 complete
sequences identical to AR. Earliest divergence: gsm8k-1182,
output position 4, AR 4145 versus native-MLP 6673. The native-head
candidate remains the 20/20 performance reference. The next
benchmark was launched with only MLP down switched to GEMM.
After that benchmark, queue-native-mlp-prefix-replay.sh uses the
earliest mismatch from the down-only result if present, otherwise
from the both-native result. It records free-running output and a
one-step forced-prefill probe, with AR logprobs where supported.
The forced-prefill result is a diagnostic of that prefill input;
decode graph recurrence requires separate state/activation probes.

Queued an AR-order GEMV unroll microbenchmark after the MLP ablations
and prefix diagnostics. The candidate keeps per-lane addition and
wave reduction order, and changes only the loop schedule. Compare
each variant against real layer 0/2/28 activations and native one-row
BF16 outputs, then time graph replay at the same tile sizes. Only
promote variants with zero differences and a measurable time reduction.

Native GEMM for MLP down alone passed 4/20 (1.321589×,
25.3391 aggregate tok/s). On gsm8k-1182, AR graph decode reproduced
4145 at output position 4. A fresh AR prefill including the first
three generated tokens instead produced 6673, the same ID as the
down-only tree result, with logprob 0.125 higher than 4145.
This establishes a prefill/decode discrepancy in AR itself for
this prefix. Use the free-running graph decode as the reference
and use the forced prefill result only as a diagnostic.

Native gate/up alone reproduced divergences at mbpp-185 token 22
and mbpp-250 token 31. The prefix screen passed gsm8k-1182.
The full run was skipped. Both MLP projections therefore have
independent evidence of loss of AR parity with native GEMM.

The correctness gate now checks the frozen AR digest and compares
each timed pass's full-output digest to the reference token array.
A synthetic second-pass mismatch correctly returns failure.

The first GEMV unroll trial failed in MACA Triton when evaluating a
local JIT constexpr in static_assert. Moved divisibility and loop
bound calculation to the launcher, keeping the arithmetic order.
The GPU retry waits for the active TLV run to exit.

The native-Q two-level run loaded real weights, captured graphs
and generated all three short prefixes. It diverged at tokens
5, 22 and 30 for gsm8k-1182, mbpp-185 and mbpp-250 respectively.
The 32-node single-stage control with the same 16-token drafter
lattice reproduced all three prefixes and entered the 20-question
benchmark. It rules out verification width alone on these three
prefixes. An AR-order Q-pass probe is queued after the long runs
to distinguish Q arithmetic from shared-state/layout effects; its
trace labels proposal and exact rounds separately.

The deferred two-level trace now audits the proposal-to-exact prefix,
proposal tokens and chain depths, exact slot permutation, and slot
uniqueness. A synthetic noncontiguous path passed and a changed slot
permutation was rejected. This audit checks handoff metadata before
target verification; it does not compare target KV contents or GDN state.

The 32-node single-stage control passed 20/20 complete outputs
(19,967 tokens). It averaged 6.1494 tokens per round against
6.0764 for the 16-node native-head reference, using 3,247 rounds
instead of 3,286. End-to-end geometric mean ms/round rose from
307.90 to 578.55. It measured 0.562160× versus frozen AR,
10.6727 aggregate tok/s and 57.797 GiB peak. This makes the
32-node control suitable for isolating the TLV mismatch while
the 16-node configuration remains the performance reference.
The 16-node unrolled MLP long test launched after the control.

TLV Q-state probe: all 15 proposal steps changed the committed
convolution buffer, while temporal state, the two graph variants,
and the checked tree and slot metadata passed. Restoring the conv
buffer made the three fixed prefixes exact (96 tokens total). The
kernel fix skips the early convolution history write when a tree
mask and intermediate buffers are both present. Node windows are
retained for the final accepted-path commit. With the same AR-order
Q projections, the kernel fix passed 13/13 state and handoff checks
and all three prefixes. The production-timing candidate combines
this fix with native Q GEMM and runs with trace disabled.

Offline midpoint audit on 16 real layer-0 activations and 4,096
sampled checkpoint rows per projection found that 12.09% (gate)
and 12.22% (up) are too near a BF16 midpoint for the modeled
AR-order rounding bound alone. With an additional hypothetical
32-level FP32 candidate reduction bound, the shares rise to
17.64% and 17.94%. The audit assumes normal finite FP32
intermediates and does not model the actual mcBLAS reduction order.
It measures pessimism of the bound, not empirical error rate or
fallback kernel speed. See audit-maca-ar-projection-rounding.log.

Eight-node TLV passed 20/20 (19,967 tokens), delivering 1.469682×
per-request geometric mean vs frozen AR, 30.184 aggregate tok/s,
7.063 tokens per verification and 233.92 ms per round. Sixteen
nodes remain ahead on the primary geometric mean (1.510229×),
although eight nodes lead in aggregate throughput on these single
passes. See tree-device-ar-tlv-readonly-native-q8-20-comparison.json.

The 16-node configuration passed 20/20 in each of two repeated
passes, at 1.510356× and 1.504423×. Median per-request latency
aggregation yields 1.507364×. The 8-node follow-up changes only MLP
gate/up from four warps to two; its three prefixes passed and the
full benchmark started. The isolated layer-0 gate/up timing dropped
from 0.972 ms to 0.903 ms, implying about 4.44 ms per verifier pass
if the same difference holds across all 64 layers. This is a
microbenchmark extrapolation, pending end-to-end measurement.

At 12 rows, all 16 tested MLP projection/tile combinations were
exact across three repeats. Gate/up already uses the fastest tile.
Down improves from 1.0447 ms (BM=8, 2 warps) to 0.9534 ms (BM=4,
4 warps) in the layer-0 replay. Multiplying the 0.0914 ms difference
by 64 layers estimates 5.85 ms per TLV round. Holding acceptance
fixed, this would move the observed 12-node result from about 1.344×
to 1.367×. This is a microbenchmark extrapolation. The Q-only WY
experiment has started on the 16-node reference geometry.

## Sustained C500 SGLang optimization

Keep the model revisions, 20 request IDs, prompts, greedy decoding,
2048-token limit, concurrency one, and frozen SGLang AR baseline fixed.
Verify the baseline digest before judging a candidate. Screen three
known sensitive prefixes, then compare all full token sequences for all
20 requests. Record request ID and first divergent token on any failure
and replay the shared prefix before promoting further changes. Retain
the prior passing candidate as the reference for each isolated change.

Rank exact candidates by geometric mean of per-request throughput
ratios. Record wall throughput, tokens per verification, round timings,
and peak memory alongside the ratio. Repeat the full workload for a
promotion near the target or when performance differences are small.
Completion requires repeated exact runs at or above 8×.

Q-only WY and exact-order attention projection unrolling reached
1.599323× with 20/20 exact, 31.313 wall tok/s, 10.593 tokens per
verification, and 339.74 ms effective geomean per round. Holding each
request's verification count fixed, the equivalent target is 67.92 ms
per round. The exact graph alone measured about 274 ms on the earlier
fixed-prefix trace. Prioritize changes that reduce exact verification
cost while preserving the AR reductions and accepted state. Use
selector measurements to establish its maximum contribution before
investing in draft-side changes.

The next candidate changes the MLP down-projection unroll from 2 to 34
at the existing geometry. The three prefix screens passed with 96/96
tokens. The 20-request run and subsequent vocabulary selector
microbenchmark are scheduled sequentially on the same C500.

The wider gate/up tile sweep is queued after the full run and selector
microbenchmark. It uses the same checkpoint and 16 traced AR inputs
from each of layers 0, 2, and 28. Each configuration is compared
elementwise with the per-row native AR GEMV, then timed by graph replay.
The current 16-by-8 tile is included as an in-run timing reference.
Existing attention-output tests showed that full unrolling worsens
the GDN output projection (0.345 to 0.354 ms). The isolated gain
on full-attention output (0.345 to 0.337 ms) amounts to about 0.13 ms
over its 16 layers, so keep the output tiles unchanged this round.

A native projection dispatch check is queued after the gate/up sweep.
It compares standard GEMM and both stride-zero batched matrix-vector
operand orientations with one native AR GEMV per token. It uses real
gate/up and QKVZ checkpoint tensors with layer-0 AR activations. Results
are scored on BF16 disagreement count and CUDA graph timing. An exact
result would still require additional layer coverage and the full token
gate before substitution.

MLP down unroll 34 completed with 20/20 full token equality, 1.620551×
per-request geometric mean vs frozen AR, and 31.728 wall tok/s.
Verification remained 1,885 rounds and 10.59257 tokens per round.
The effective geometric mean round time fell from 339.74 to 335.29 ms
with the same 57.71 GiB peak. This is one full timing pass.
See tree-device-ar-tlv-readonly-native-q16-20-qwy-attn-unroll-down-comparison.json.

Standalone draft selector microbenchmark (16 synthetic BF16 hidden
rows and real checkpoint weights) measured 1.662 ms for the vocabulary
projection, 0.256 ms for top-k, and 1.896 ms combined. These are graph
replay timings outside SGLang. The scale of the isolated top-k cost
supports continuing the exact projection investigation.
See c500-dflash-selector-topk.json.

The gate/up sweep selected BM=16, BN=16, four warps, and unroll 10.
All three sampled layers matched the BF16 AR projection elementwise.
The three-layer geometric mean latency ratio is 0.84234 relative to
BM=16 and BN=8, with roughly 0.265 ms saved per sampled layer.
A sequential full run is now active. An engine hash comparison confirms
the gate/up dispatch tile is the only Python source change.

Both native batched operand orientations failed AR projection parity.
They also ran slower than the tuned exact tile. For gate/up, native
GEMM differed in 806 BF16 elements, while the two batched variants
differed in 806 and 812. The corresponding QKVZ counts were 137, 225,
and 219. See bench-c500-native-projection-dispatch.log.

The wider gate/up tile passed the three fixed prefix screens (96/96)
and entered the 20-request run. A paired-accumulator Triton test is
queued after that run. It puts the two independent FP32 accumulation
chains in a trailing size-two dimension to give the compiler a different
thread-layout option. It retains each chain's operation order and the
final AR reduction order. The microbenchmark compares three traced
layers against native row-wise AR and uses the wider tile as its timing
control. No inference dispatch changes are required for this check.

A bandwidth calibration is queued behind the full workload and paired
accumulator sweep. It reads the real target checkpoint's BF16 text and
LM-head payload sizes from shard metadata and measures 2 GiB device
copy and reduction graph replay. Translating those measured streaming
rates to one target weight pass will help estimate the portion of the
67.92 ms round budget used by weight traffic. Copy and reduction rates
are empirical calibration, not theoretical hardware ceilings.

Checkpoint metadata gives 48.706 GB of BF16 weights in the target
text layers plus 2.543 GB for the LM head. At 67.92 ms, two full
streams would require ~1,509 GB/s before compute or draft traffic.
A CPU exponent-window audit found that 96.7–97.1% of 512-weight
groups fit in a four-bit exponent delta across five real matrices.
With a base exponent, offset, and raw fallback group, those matrices
would use approximately 12.19–12.21 bits per weight. A Triton prototype
now reconstructs BF16 bits before the original AR accumulation. It
still needs actual GPU parity and timing before engine integration.

The exponent-block packer passed a CPU bitwise round trip over all
65,536 BF16 bit patterns through the compact path and again through
the raw path. Mixed compact/raw samples from the gate projection and
GDN QKV each passed on all 1,310,720 checkpoint words. This validates
the stored representation. The separate GPU GEMV benchmark will check
the Triton decode and AR reduction together.

The wider gate/up tile finished the gated run at 20/20 exact full
outputs and 1.708626× vs frozen SGLang AR, up from 1.620551×.
Wall throughput rose from 31.728 to 33.442 tok/s. The same acceptance
and peak VRAM held (1,885 rounds, 10.59257 tokens/verify, 57.71 GiB).
Effective geometric mean round time fell from 335.29 to 318.01 ms,
closely matching the prior 64-layer extrapolation of 17 ms. Treat this
as a single full timing pass. See the down-gate-wide comparison JSON.

All 24 paired-accumulator configurations matched native AR on the
sampled projection values. The fastest paired variant was ~2.62 ms
versus 1.41–1.43 ms of the current gate/up tile. The exponent-block
Triton prototype also passed all eight paired projection/tile checks
and reduced payload by 23.8%, but its best gate/up and QKVZ times were
3.12 and 1.53 ms versus 1.42 and 0.69 ms. Keep both prototype changes
out of the measured SGLang configuration.

The standalone 2 GiB stream measured 1.44 TB/s aggregate copy traffic
and 1.58 TB/s read reduction. At the read reduction rate, one 51.25 GB
target weight stream would take 32.34 ms and two would take 64.69 ms.
The current fixed-acceptance 8× budget is 67.92 ms. This leaves roughly
3.23 ms for all other work in a model that assumes two full streams and
the measured read rate. It is a calibration rather than a hardware
upper bound. Next experiments should reduce target weight traffic or
increase acceptance alongside exact verifier improvements.

A two-pass reproduction of the 1.709× candidate is running with the
same source selection and AR digest. The per-pass report checks the
full outputs independently for both timing passes.

A proposal-only Q MLP ablation is queued after the two repeat passes.
Its candidate omits the dense MLP residual contribution at 16 of 64
layers, keeping Q attention, GDN and the hidden capture shapes.
The exact phase and AR dispatch do not take the ablation branch.
Each variant uses the same three prefixes up to 256 tokens, checks
AR token identity and records verification round counts and latency.
This probes the acceptance cost of reducing Q weight traffic before
considering a full benchmark. Using the sampled native BF16 MLP GEMM
times, removing 16 MLPs would save roughly 6–7 ms if those timings
generalize. At the current 318 ms effective round time, a roughly 2%
loss in tokens per round could erase that saving.

Using the 20 observed completion lengths and a constant effective
318.01 ms geometric mean round cost, an oracle accepting 16 tokens
every round yields approximately 2.36× vs AR. An oracle accepting
32 yields 4.67× if widening were free. Thus acceptance improvements
need to accompany a material round-cost reduction at plausible widths.
See c500-acceptance-budget.json. The queued Q MLP ablation now captures
synchronized timings for each phase in both variants as well as the
request's actual round count. Use the traced timings to diagnose the
change and reserve throughput claims for uninstrumented full passes.

The native MACA wave-GEMV source now compiles with an explicit
device-side contraction-off pragma. The compiler accepts the pragma
and the resulting device IR contains no contraction metadata. This
keeps the arithmetic policy explicit before reading the GPU parity
result. The shared object was rebuilt successfully.

The wider gate/up configuration reproduced full output identity in
both timing passes (20/20 each). The geometric means vs frozen AR
were 1.709441× and 1.706580×, with wall throughput 33.460 and 33.370
tok/s. The repeated run reported 57.75 GiB peak. Full sequences for
the first pass are archived, and both timing passes passed the output
digest gate. The Q MLP skip control started after the service stopped.

The Q-only 16-layer MLP skip passed all 768 screened output tokens,
but reduced accepted output from 768/73 to 768/147 tokens per round.
Median Q verification fell from 54.33 to 47.97 ms, while exact
verification stayed near 238 ms. This loss of acceptance outweighs
the Q saving, so keep the full Q MLP. The three extra traced rounds
per arm are the final verification rounds omitted by request metrics.
See c500-q-mlp-skip-comparison.json.

The native wave projection passed exact parity. Its apparent 8-row
advantage disappeared when compared with the actual 8-row Triton
tile (8,8,2,10): ~0.913 vs ~0.903 ms. The earlier comparison used
a 16-row tile. At 16 rows, native also trails the deployed Triton
tile. An isolated launcher was prepared, but the fair microbenchmark
did not justify spending a full run on it. The current experiment
sweeps wider MLP down tiles at 16 rows on three real layer captures.

The 16-row down-projection sweep selected BM=16, BN=16, four warps,
unroll 17. All three sampled layers were exact, ~0.880–0.881 ms
versus ~0.980–0.982 ms in the prior tile. The 64-layer estimate is
~6.45 ms saved per exact verify. The isolated 20-request run has
started using the same gate/up selection and frozen AR workload.

Per-projection microbenchmarks extrapolated to their decoder-layer
counts total about 214 ms per exact pass, including about 147 ms for
the two MLP projections. This is a sum of isolated timings, not a
trace breakdown. Compared with the prior ~238 ms exact trace, it
supports prioritizing an arithmetic-preserving MLP redesign over
additional scheduler or draft selector tuning. See
c500-exact-projection-cost.json.

The wider down tile passed the full 20/20 output gate. It improved
geomean vs frozen AR from 1.708626× to 1.745936× (34.17 wall tok/s).
Effective round cost decreased 6.80 ms, with 1,885 rounds and peak
57.71 GiB. This is one full run. The Q INT8 probe did not beat
native BF16 for either sampled projection. Triton gate/up was
0.270 vs 0.269 ms and QKVZ was 0.173 vs 0.145 ms, with 2.42% and
2.00% relative L2 error. PyTorch rejected 16 rows and the image's
sgl_kernel binding was unavailable. No INT8 change was promoted.

A two-pass reproduction of the wider down tile is active. Its
benchmark records full output IDs for both timed passes, and the
gate checks the full sequences against the frozen reference.

The wider-down repeat engine matches all 1,705 Python source hashes
from the single-pass configuration. The queued fusion probe now tests
the activation's intermediate BF16 cast and division order separately,
with native row-wise projection and the installed MACA activation as
the reference.
