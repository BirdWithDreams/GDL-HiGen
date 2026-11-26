# Final numerical corrections for width-64 HiGen

2026-11-23, branch `new-datasets`. This report supplements rather than edits
`reports/validation-spike-diagnostic/REPORT.md` and
`reports/protocol-engineering/`. No historical artifact or source implementation
is replaced. Commands and source navigation are in [README.md](README.md).

## Decision

The pipeline is ready for a **bounded, validation-based LR and budget pilot**
under the explicitly versioned corrected protocol. It is not evidence of
convergence, adequate capacity, good generation quality, or cross-dataset
stability. Gradient spikes remain and must be monitored in that pilot.

Adopt two engineering changes:

1. An opt-in stable masked multinomial likelihood, `masked-logsumexp-v2`.
2. A training-only recalibration of parent GraphGPS BatchNorm on disposable
   inference copies, `train_only_parent_gps_cumulative_v1`. Validation and
   generation then use ordinary evaluation mode with frozen statistics.

The first is a numerical implementation correction of the intended likelihood.
The second is an explicit inference-policy change, not a purely algebraic
correction. It changes predictions relative to the old saved-statistics policy
and must be disclosed when comparing future experiments with historical ones.
There are no changes to architecture, hierarchy construction, node ordering,
decoding, mixture family, capacity, LR, clipping or scientific training budget.

## Stable masked likelihood and mathematical validity

Let V be the valid positions, y_j nonnegative integer target counts, N their
sum, and z_j the logits for one mixture component. The corrected computation is

```
log p_j = z_j - logsumexp_{i in V}(z_i),  j in V
NLL = -sum_{j:y_j>0} y_j log p_j
      - lgamma(N+1) + sum_j lgamma(y_j+1).
```

Invalid padded logits are removed before nonlinear operations and cannot affect
the probabilities or gradients over V. There is no probability floor and no
additive EPS in this normalization. For finite logits on nonempty support,
the derivative is the intended `N*p_j - y_j` on valid positions, and zero on
padding. Targets with zero count do not multiply negative infinity. The input
logits are not modified in place.

The pure function explicitly defines empty support with zero trials to have
NLL 0 and zero gradient. Positive counts outside support or assigned only
zero-probability support have NLL +infinity. Valid NaN/+infinity logits,
nonbinary masks, nonfinite/negative/noninteger counts or counts inconsistent
with N raise explicit errors. Masked padding may contain arbitrary values,
including nonfinites, because it is not part of the distribution. At the model
boundary an infinite component NLL is an explicit failure, not a finite
sanitized value. The hierarchy-loss boundary also fails before legacy
`nan_to_num` could hide a nonfinite total.

The `logitsigm` alternative is implemented as normalized log-sigmoid weights
with the same stable support handling; the active protocol uses `logit` mode.
No decoder probability or sampling operation was changed. The original
`utils/loss.py` remains byte-identical and remains the default outside the
opt-in context.

Tests verify an analytical multinomial value and gradient, a 70-digit Decimal
reference, finite-difference gradchecks for both modes, reductions, arbitrary
padding invariance, no input mutation, degenerate support and invalid input
failures. This validates the individual multinomial likelihood. The unchanged
HiGen objective still applies its existing mixture and hierarchical averaging;
we do not reinterpret that weighted objective as an exact normalized joint
graph likelihood or change its nonzero-part/graph denominator convention.

## Why ordinary stored BatchNorm statistics were insufficient

The first new run changed only the likelihood. It retained ordinary eval
semantics, disabled dropout during validation and did not recalibrate BN.
It completed 100 updates, but large validation losses persisted. A fixed-checkpoint
comparison then recalibrated parent GPS BN using **all 84 training hierarchies
only**, with the same deterministic recipe at every checkpoint. No validation
or test graphs participated in calibration.

| Optimizer step | Historical likelihood + stored BN | Corrected likelihood + stored BN | Same corrected checkpoint + training-only calibrated BN |
|---:|---:|---:|---:|
| 25 | 1.688106 | 1.497253 | 1.586889 |
| 50 | 49.080335 | 9.084363 | 1.047980 |
| 75 | 46.600700 | 23.181880 | 0.832350 |
| 100 | 31.377136 | 17.940724 | 0.760466 |

The last two columns compare identical learned weights and validation targets.
The historical column is context, not a pure BN contrast: changing the
likelihood also changes training gradients and the optimization trajectory.

The prior diagnostic localized a sufficient intervention to the parent GPS BN
chain; parent SignNet alone was insufficient. Therefore this correction leaves
SignNet BN, random-walk encoding BN and non-parent BN unchanged. It retains all
BN affine weights, layer epsilon values and architecture. The original cause of
the stored-statistics mismatch (lag, small-batch estimates, dropout-related
activation shift, or an interaction) has not been uniquely identified.

### Exact inference policy

- Deep-copy the checkpointed model. Set the entire copy to eval; dropout remains
  disabled, including attention dropout. Never put the whole model in train mode.
- Select only `_BatchNorm` modules whose names contain `gnn_parent_mdl` and
  `.GNN_model.layers.`. Reset their buffers on the copy and set only those BN
  modules to batch-statistics behavior, using cumulative averaging
  (`momentum=None`) for one fixed pass.
- Use all training hierarchies in canonical cached order, batch size 2, fixed
  target/global seed **9100001**. All 42 batches are used. The calibration recipe
  is fixed, not tuned over validation scores or test data.
- Return the copy to ordinary eval. Restore all global and training-dataset RNG
  state. Freeze the derived statistics for validation or generation. Discard the
  copy after use; the training model and optimizer remain untouched.

The batch-averaged running means/variances are standard cumulative BN estimates;
they are **not exact population-weighted moments**. In particular, averages of
within-batch variances are not the same as pooled variance over a heterogeneous
dataset. Calibration batch size/order, target seed, source IDs, source-cache
hashes and selected module counters are part of provenance. Variable-size
IMDB graphs may make this limitation more important. Use the same recipe in
matched studies; do not silently tune calibration to each condition's validation
performance.

This is preferable to using validation-batch statistics: the evaluated graph's
batch does not fit the inference normalization. The corrected loss alone did
not justify retaining the old stored buffers, whereas this narrow train-only
intervention removes the demonstrated spikes without changing training.

Training and validation use the same corrected likelihood and unchanged
hierarchical loss aggregation, but not identical network-mode behavior:
training retains dropout and batch-statistics BN; validation disables dropout
and uses the frozen training-derived BN statistics. Consequently their scalar
losses need not agree, even on structurally identical ring lattices. Calibration
does not turn teacher-forced validation into a representation-neutral quality
measure or make it a substitute for generated-graph diagnostics.

## Bounded smoke tests and restoration

Two matched WS p=0 runs were executed in new directories:

- `exp/protocol-engineering/ws0-width64-stable-v2-smoke100`: corrected likelihood,
  stored BN control; 100 uninterrupted updates.
- `exp/protocol-engineering/ws0-width64-stable-calibrated-v2-smoke100`: same
  corrected training with calibrated inference; deliberately interrupted after
  update 37 and resumed to exactly update 100.

Each uses the original 84/12/24 split, width 64, eight GPS layers, two community
layers, four Transformer heads, six mixtures, unchanged dropout/encodings,
BFSDC ordering and SC0 hierarchy cache. Initialization materializes **2,012,845**
trainable parameters, matching the previous smoke test. LR remains **0.0005**,
Adam, weight decay 0, constant schedule and **no gradient clipping**. Checkpoints
25/50/75/100 and periodic checkpoints are retained. This task made **200 real
HiGen optimizer updates total**, plus six toy updates in unit tests. No LR
sweep or full research run was launched.

Training seed is **1101**; the existing derived training/order/target seeds are
1001101 / 2001101 / 3001101. Validation targets use **9000001**. The archived
12 validation source IDs and the full numerical target-bank fingerprint match
the previous diagnostic exactly. Initialization remains training-only.

At every shared checkpoint (25/50/75/100), the uninterrupted and interrupted/
resumed runs have **bitwise-identical model, optimizer, RNG, sampler, scheduler
and parameter inventory**. Their entire training-loss histories are identical.
Only validation scores differ because the inference policy differs. This
simultaneously verifies exact restoration and that calibration does not change
the training trajectory. See [restoration.json](restoration.json).

| Quantity | Historical smoke | Corrected training (both new runs) |
|---|---:|---:|
| First training loss | 1.990717 | 1.990717 |
| Update-100 training loss | 0.804596 | 0.809748 |
| Median pre-clipping gradient norm | 1.082110 | 1.527184 |
| Maximum gradient norm | 236.470932 at 80 | 53.609322 at 79 |
| Gradient norms above 10 | 2 | 6 |

The maximum is lower, but there are more norms above 10. One short trajectory
does not establish that optimization is stable across LRs, longer runs or seeds.
No clipping was silently enabled. Both new runs completed without a numerical
failure record. Each reached 100 updates = approximately 2.38 training epochs
(42 updates per full epoch). Recorded update-plus-validation durations were
about 7.99 seconds for the ordinary-eval control and 14.88 seconds for the
calibrated run; these exclude process startup, serialization outside measured
regions and separate diagnostics/generation. Calibration overhead must be
accounted for when selecting validation frequency for longer pilots.

## Normalization diagnostics

Bounded original-versus-calibrated forwards were run on corrected steps 50 and
100, with the same frozen validation bank. Raw logit/target/NLL summaries,
positive-target log probabilities and padding-dominance/legacy-exponential
underflow diagnostics are retained in
[normalization-check/records.json](normalization-check/records.json).

All observed corrected NLLs are finite. A FP64 diagnostic normalization of
the captured logits has maximum probability-sum error **2.71e-14**. This is a
high-precision check on the model logits, not a claim of that error bound for
every FP32 operation in training. Active training arithmetic remains the
existing FP32 protocol. The old all-column exponentiation can still underflow
on pathological saved-statistics activations; the corrected likelihood does not
use that exponentiation/epsilon-floor calculation.

The corrected kernel was called 375 times in the ordinary-eval control with
zero nonfinite results. Final-policy invocation records additionally include
calibration and both validation modes; they are retained separately for the
interruption and resume. All nonfinite failures would remain explicit.

## Generation and validation-only evaluation

Exactly **three** samples were generated from final-policy step 100 using seed
**501101**, continuous RNG and the unchanged decoder. Generation uses the same
train-only calibrated inference policy. The calibrated BN artifact/hash,
checkpoint hash, fitting source IDs, training-derived root statistics and RNG
continuity are saved alongside the original weighted graphs.

All **3/3** graphs pass basic structural validity and weighted hierarchy
consistency, and all are connected. They contain **53 nodes and 60 binary
edges** each, with unit weights, mean degree **2.264151**, density **0.043541**,
zero local clustering and zero triangles. All three are topologically distinct.
The source graphs have 30 nodes, degree 4, density 0.137931 and clustering 0.5.
Sizes were not forced and poor outputs were not filtered.

Evaluation used **12 validation references**, not the held-out test set. With
the existing PSD Laplacian-TV kernel, bandwidth 1, normalized graph histograms,
100 clustering bins and biased V-statistic, degree/clustering MMD² are
**1.231628 / 1.264241**. The separately named historical kernel gives
0.785990 / 0.786939. These kernels have different scales; PSD MMD² here may
exceed 1. Node-count W1 is **23 nodes**. These three-sample scores verify the
interface, not generation quality or a scientific improvement.

Artifacts are under the final run's
`generation-step-00000100/`: `generated.pickle.xz`, `sampling.json`,
`inference-bn-buffers.pt`, `provenance.json` and
`validation-evaluation/metrics.json`. There were no generation failures; the
command preserves partial outputs and a failure record if a future run fails.

## Tests and implementation inventory

**10 isolated tests passed**: seven numerical/engine tests in `tests.log`, and
three BN-policy tests in `bn-tests.log`. They cover analytical and high-precision
values; gradient checks; padding invariance; empty/impossible support; explicit
invalid/nonfinite failure; exception restoration of scoped patches; fixed-step
resume/checkpoint preservation; BN module scope; learned-weight and unrelated
buffer preservation; deterministic calibration; RNG/mode/exception restoration;
and disjoint training-only calibration identities. The real 100-update matched
restoration comparison and three-graph validation evaluation additionally passed.

Added source files:

- `scripts/protocol_numerics.py`: pure likelihood and opt-in fail-fast context.
- `scripts/protocol_stable.py`: ordinary-eval corrected-likelihood control runner.
- `scripts/protocol_bn_calibration.py`: training-only disposable calibration.
- `scripts/protocol_calibrated.py`: final policy runner and bounded generation/
  development-evaluation entry point.
- `scripts/test_protocol_numerics.py`,
  `scripts/test_protocol_bn_calibration.py`: bounded tests.
- Six `configs/protocol/width64_*_stable_v2.yaml` controls and six
  `width64_*_stable_calibrated_v2.yaml` final-policy configurations for WS, BA
  and IMDB A/B. Only WS p=0 was trained here.
- This report directory: reproducible diagnostic/postprocessing scripts,
  tables, logs, plots, identity/restoration and integrity records.

The existing runner/metrics files, original likelihood, model, dataset caches,
historical configurations and reports remain byte-identical. Integrity checks
cover **2,678 existing files** from before this task. See
[summary/integrity.json](summary/integrity.json). No commit or push was made.

## Limitations and readiness

- The corrected method is opt-in through the new runner. Loading a checkpoint
  with a historical entry point will not reproduce its calibrated inference
  policy. Training checkpoints intentionally retain training-time BN buffers;
  frozen derived inference buffers are separate, reproducible artifacts.
- Scoped aliases support the existing single-process CPU runner, not concurrent
  different protocols in one Python process. GPU/MPS/multiworker behavior is
  not validated. Historical resume remains dependent on the historical source
  identity; none of those files was edited.
- Calibration is proven useful on one WS p=0 seed. BA/IMDB configurations have
  the same explicit policy, but no new BA/IMDB training, generation or evaluation
  was run. Their variable hierarchies require a bounded preflight in the next
  pilot; insufficient initialization coverage or unexercised selected BN modules
  fails explicitly.
- Gradient spikes, source structural duplicates, hierarchy-dependent objectives,
  graph-size mismatch and weak early generation remain unresolved scientific
  concerns. Existing GraphGym optional-lightning, indexing/meshgrid warnings
  persist. A font-cache permission warning during generation was nonfatal;
  generation and evaluation completed. No warning was suppressed by editing
  historical code.
- Numerical correction and the inference-policy change mean these scores should
  not be folded silently into historical tables as if the protocol were unchanged.

Proceed to a small predefined **development-only** LR/budget pilot, using the
same training-only calibration rule across candidates, matched seeds/cohorts,
fixed optimizer updates, unchanged clipping policy, and finite loss/gradient/
parameter monitoring. Use both validation objective and generated structural
diagnostics; falling teacher-forced loss alone does not establish generation
fidelity. Do not select settings against the previously inspected test results.
