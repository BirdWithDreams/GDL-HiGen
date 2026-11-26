# Width-64 WS p=0 validation-spike diagnostic

Date: 2026-11-23. Branch: `new-datasets`.

## Scope and decision

This is a bounded forward-only analysis of the existing run
`exp/protocol-engineering/ws0-width64-smoke100`, not a new training experiment.
The historical validation losses are reproduced exactly. Two distinct problems
are supported by controlled comparisons:

1. Validation is extremely sensitive to stored versus current-batch BatchNorm
   statistics. The parent GraphGPS BatchNorm chain is a sufficient intervention
   site; changing only parent SignNet BatchNorm is not sufficient.
2. The legacy multinomial normalization is sensitive to invalid padded logits.
   It can produce large finite penalties even though the intended masked
   categorical distribution has not changed. Increasing arithmetic precision
   alone does not remove this issue.

**Recommendation:** defer an LR-selection pilot that uses the current validation
loss. First review and version a stable masked-multinomial implementation, with
explicit tests of its intended likelihood, and resolve the evaluation BatchNorm
policy. Neither a loss correction nor a new BatchNorm policy is implemented here.
The counterfactual batch-statistics losses below are diagnostic evidence, not
replacement validation scores or evidence of improved generation.

## Design and artifact integrity

Four saved checkpoints (steps 25, 50, 75, 100) were loaded on CPU. A single bank
of the 12 development graphs, in six batches of two, was constructed using the
historical validation seed **9000001** and cloned for every pass. Source IDs:
`40, 106, 70, 99, 113, 79, 47, 73, 17, 60, 68, 25`.
Input hashes cover numerical model inputs and sampled targets, including PyG
batch indexing metadata. The exact bank and batch hashes are in
[`results/target-bank.json`](results/target-bank.json). No test graphs are used.

The process-local instrumentation wraps original operations, observes original
return values and normalization locals, and restores wrappers, profiling hooks,
module modes and RNG state even on exceptions. The original model/loss source
files are not edited. In original mode, plain and instrumented forwards agree
exactly at step 50; an independent repeat agrees exactly. All four original-mode
losses agree with the historical history. Every compared pass starts with the
same RNG state; in these eval forwards it also finishes with that same state.

There were **108 primary diagnostic forwards plus 42 targeted follow-up
forwards**, zero backward calls, zero optimizer updates and zero generated
graphs. Unit tests separately exercise three existing-checkpoint forwards per
test-suite execution. The initial five-test suite and the final six-test suite
were run; the final six-test suite passed. No optimizer is stepped or model
gradient newly computed.

Parameter/buffer fingerprints are unchanged after every instrumented forward;
BatchNorm counterfactuals pass no running buffers to functional BatchNorm, so
neither running statistics nor batch counters update. Saved run files and
checkpoints are hash-checked; an existing historical integrity manifest also
verifies **1,126 archived files unchanged**. See
[`analysis/verification.json`](analysis/verification.json) and
[`results/verification.json`](results/verification.json).

## Controlled BatchNorm comparison

Dropout remains disabled in every mode. Only the specified BatchNorm modules
use current-batch statistics instead of their saved running statistics. Their
learned affine parameters and epsilon remain unchanged. Other operations use
the original code and original tensors.

| Step | A: original eval | B: all BN use batch statistics | Only parent SignNet BN changed | All BN except parent SignNet changed |
|---:|---:|---:|---:|---:|
| 25 | 1.688106 | 1.513354 | 1.729521 | 1.511278 |
| 50 | 49.080335 | 1.036370 | 48.690198 | 1.037008 |
| 75 | 46.600700 | 0.824312 | 48.238747 | 0.825102 |
| 100 | 31.377136 | 0.753255 | 32.059045 | 0.743605 |

Thus near-zero SignNet running variance is not, by itself, an explanation of
these spikes. Leaving those modules on stored statistics while changing other
BatchNorm modules almost removes the spike. The follow-up narrows the
intervention at the largest spike, step 50:

| BatchNorm modules changed at step 50 | Loss |
|---|---:|
| None (original eval) | 49.080335 |
| All parent encoder BN | 1.038132 |
| Parent GraphGPS layer BN only | 1.046736 |
| Parent random-walk encoding BN only | 49.081737 |
| Entire first parent GPS layer's BN | 1.065195 |
| Parent GPS layers after the first | 1.042841 |
| First parent attention BN only | 48.538374 |

This is controlled evidence that the parent GraphGPS normalization pathway can
account for the high loss in this batch bank. It does not uniquely identify one
bad module: changing either the first full layer or later layers can compensate
for the discrepancy. Whether the stored-statistics mismatch originates in
small batches, running-statistic lag, train/eval activation differences or their
interaction remains unproven. Batch-statistics evaluation depends on validation
batch composition and must not be silently adopted as a scientific correction.

Raw SignNet input means/variances, running means/variances, epsilon, counters,
standardized mean discrepancies and variance ratios are in each primary JSON.
The follow-up additionally records the parent GPS and random-walk BN inputs and
statistics in `all_recorded_batchnorm_statistics`.

## Which loss components produce the spikes?

The following are contributions to the final validation scalar, including the
original hierarchy averaging and averaging over six batches. They are not raw
unscaled per-target NLLs. Level 0 is coarse; level 1 is leaf.

| Step | Coarse community total | Leaf cutset binomial | Leaf multinomial | Leaf mixture KL attribution | Leaf bipartite total | Validation total |
|---:|---:|---:|---:|---:|---:|---:|
| 25 | 0.391248 | 0.596451 | 0.310695 | 0.027429 | 0.362284 | 1.688106 |
| 50 | 0.203277 | 5.145492 | 10.889137 | 32.495857 | 0.346569 | 49.080335 |
| 75 | 0.171771 | 6.636810 | 0.241480 | 38.615436 | 0.935201 | 46.600700 |
| 100 | 0.152751 | 12.647498 | 17.798299 | approximately 0 | 0.778589 | 31.377136 |

For mixture prior probabilities pi, component losses L_k and posterior
q_k proportional to pi_k exp(-L_k), the exact identity is

`-log(sum_k pi_k exp(-L_k)) = sum_k q_k L_k + KL(q || pi)`.

This decomposes the existing mixture objective; **KL is not an added
regularizer**. At steps 50 and 75, much of the penalty comes from disagreement
between the mixture prior and the components that explain the targets. At step
100, binomial and multinomial terms dominate instead. The problem is principally
the leaf community mechanism, not the bipartite branch. At step 50 leaf community
loss contributes 48.530487 of 49.080335 (98.88%).

The decomposition retains the original normalization coefficients. Maximum
per-scalar reconstruction discrepancy over all primary modes is 1.13e-5 from
FP32/FP64 rounding. Exact, separately resolved component and level tables are
in [`analysis/component-contributions.csv`](analysis/component-contributions.csv)
and [`analysis/level-contributions.csv`](analysis/level-contributions.csv).

## Numerical normalization evidence

The original multinomial code subtracts a maximum over **all columns**, including
masked padding, then exponentiates and applies the mask. It uses
`log(sum(exp(centered_logits) * mask) + EPS)`, with EPS approximately 1.192e-6.
When an invalid padding logit dominates the maximum, valid exponentials can be
tiny or underflow. The added EPS then changes the normalization rather than
merely protecting an otherwise valid calculation.

A test holds two valid logits at -1000 and -1001, target counts [1,0], total
count 1. Adding an invalid masked column with logit 0 changes the legacy NLL
by more than 900, despite leaving the intended categorical distribution
unchanged. Masked logsumexp is invariant in this fixture. This establishes a
padding-sensitive numerical defect independently of model quality.

A **shadow-only** computation masks before FP64 logsumexp, without the additive
EPS floor. It explicitly handles empty-support zero-count cases; impossible
positive-count events stay nonfinite. It does not feed back into any model
operation. The same captured mixture logits, other losses and original
aggregation coefficients are used for the shadow total.

| Step, original eval activations | Original loss | Shadow masked-logsumexp total |
|---|---:|---:|
| 25 | 1.688106 | 1.684372 |
| 50 | 49.080335 | 10.012579 |
| 75 | 46.600700 | 13.117458 |
| 100 | 31.377136 | 13.772444 |

At step 50, recomputing **the same legacy formula** in FP64 gives **49.080333**;
this is not a generic float32 precision explanation. The stable masked formula
gives 10.012579, still substantially above the batch-statistics loss. With parent
GPS BN changed, original/same-formula-FP64/masked-FP64 totals are respectively
1.046736 / 1.046736 / 1.046733. The normalization issue and activation-statistics
issue interact; these interventions do not establish an additive attribution.

| Step, original eval | Positive-count probability sums below EPS | Padding maxima above valid maxima | Positive-target exponent underflows |
|---:|---:|---:|---:|
| 25 | 117 | 300 | 0 |
| 50 | 195 | 351 | 146 |
| 75 | 135 | 288 | 133 |
| 100 | 117 | 249 | 24 |

These are operation-level counts: probability sums count target/mixture rows,
and underflows count candidate positions, not independent graphs. No positive
targets fall outside masks. All-BN batch mode has zero below-EPS positive-count
rows and zero positive-target exponent underflows at all four checkpoints.

There are **no raw NaN or Inf component NLLs or pre-nan_to_num values** in the
observed primary passes. Thus nan_to_num is not hiding a nonfinite event in
these reproductions. Finite, distorted probabilities are the demonstrated
concern. Diagnostic JSON represents any nonfinite values explicitly as strings
`NaN`, `Infinity`, `-Infinity`; finite summaries are labeled finite-only.

## Aggregation, graph attribution and gradient limits

The observed graph normalization denominator is always 2.0000011920928955.
Nonzero part counts and sampled-target denominators are unchanged between
checkpoints/modes. Changing aggregation counts does not explain the spikes.
Original averaging is preserved, including its nonzero-part/graph convention;
these findings do not validate that convention for every possible dataset.

The effect is distributed, not attributable to one extreme development graph.
At step 50, weighted per-source totals range from 18.0474 (source 73) to 61.0697
(source 70); the largest graph accounts for 10.37% of the overall loss and the
top three for 30.73%. At step 75 these shares are 9.99%/29.69%; at step 100 they
are 13.21%/35.41%. `normalized_graph_total` in
[`analysis/per-source.csv`](analysis/per-source.csv) is 12 times that source's
contribution to the full validation average, retaining original weighting.

The optional per-module gradient recorder reads existing `.grad` tensors only.
They are absent in loaded checkpoints/forward-only passes, and are reported
unavailable, not zero. Actual component-specific gradient attribution would
require a separately authorized backward diagnostic. It has not been done.
[`analysis/optimizer-gradient-proxy.csv`](analysis/optimizer-gradient-proxy.csv)
instead records the stored Adam second-moment increment
`sum(v_end - beta2^(end-start) v_start)` by module. This is an interval-weighted
squared-gradient proxy, not an instantaneous gradient norm. Its parent SignNet
concentration cannot be used as proof that SignNet BN caused validation spikes.
Steps 80 and 94 have historical total gradient norms but no saved checkpoint;
their exact component gradients cannot be reconstructed from those totals.

## Tests, warnings and remaining work

Six isolated tests passed: explicit nonfinite serialization; shadow masking and
empty support; original-padding sensitivity/shadow invariance; BN/dropout/buffer
and tensor-version preservation; exception/RNG/mode restoration and optional
gradient recording; actual-checkpoint original-hook parity and fixed-bank
identity. See [`test-output.log`](test-output.log). Existing warnings remain:
optional GraphGym lightning dependency, deprecated multidimensional indexing,
future meshgrid indexing requirement, and unclosed cached-file ResourceWarnings
in the historical loader. No historical source was changed to suppress them.

This is one WS p=0 smoke run with 12 development graphs, not evidence of behavior
across datasets or training seeds. No generation quality is assessed here.
Before an LR pilot, agree on a separately versioned loss-normalization fix and
evaluation-normalization policy, rerun bounded checkpoint parity/diagnostics,
then predefine LR and gradient-stability criteria. Do not switch the entire
model to train mode for validation, recalibrate BN on validation data, silently
turn on clipping, or infer that lowering LR alone resolves this discrepancy.
If the source of the BN mismatch remains unclear, the smallest additional
intervention is a fixed training-only calibration bank versus the same held-fixed
development bank, on cloned model states, with explicit buffer isolation. That
is a future diagnostic, not performed here.

## Reproduction and source navigation

Commands executed from the repository root (existing output directories refuse
overwrite; do not delete archived outputs just to rerun):

```sh
.venv/bin/python -B reports/validation-spike-diagnostic/test_diagnostic.py
.venv/bin/python -u -B reports/validation-spike-diagnostic/diagnose.py
.venv/bin/python -u -B reports/validation-spike-diagnostic/extend.py
.venv/bin/python -u -B reports/validation-spike-diagnostic/analyze.py
```

Primary instrumentation is in `diagnose.py`; the justified step-50 targeted
follow-up and same-legacy-formula FP64 control are in `extend.py`.
`analyze.py` postprocesses existing records and reads stored optimizer moments;
it performs no model forwards. Original operations are
`model_higen.py` (hierarchical and mixture loss aggregation), `utils/loss.py`
(binomial/multinomial likelihoods), and the parent encoder's existing GPS and
SignNet modules. `scripts/protocol_training.py` defines the original fixed
development bank construction. The run identity verifies source/cache identity.

Detailed logits, targets, raw nonfinite counts, probability sums, denominators,
and per-module BN records: `results/step-*-*.json` and
`follow-up-step50/*.json`. Compact tables: `results/summary.csv`,
`follow-up-step50/summary.csv`, and `analysis/*.csv`. Historical loss comparisons
are observations; counterfactual normalizations and proposed remedies are
explicitly separated above. All additions are confined to this new directory.
