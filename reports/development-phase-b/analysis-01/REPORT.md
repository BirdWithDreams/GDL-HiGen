# Phase B: corrected width-64 HiGen development pilot

**Recommendation: reconsider constant LR 0.0005 for long runs; do not freeze a
universal 30,000-update budget; the main experiments are not ready to launch.**
The engineering pipeline completes finite training, but longer optimization
brings much larger gradient tails, worse IMDB generation and hierarchy failures,
and no correction of WS graph size. This does not identify the best replacement
LR or prove an architectural inability to fit the datasets.

This report uses saved records only. No training, model construction/forward,
graph generation, checkpoint evaluation or model-code change was performed.
Existing checkpoint/Adam tensors and frozen inference BN buffers were inspected
without running networks. All six planned checkpoint evaluations are available;
WS/5,000 is the original inherited Phase A evaluation, not a new sample set.

## 1. Completion, controls and integrity

Both runs have **15,000 consecutive history rows** and completion reason
`fixed_update_budget`, with early stopping disabled. Both finish at epoch index
357 and source cursor 12: 357 full epochs plus six updates, approximately
357.14 epochs. WS adds exactly 10,000 updates to Candidate A's preserved
5,000-update prefix; IMDB starts fresh and performs 15,000. This is not a
20,000-update WS run or a reset of its optimizer.

Sources:

- `exp/protocol-engineering/phase-b-ws0-a/` (seed 1101), including `lineage.json`.
- `exp/protocol-engineering/phase-b-imdb-a/` (seed 51101).
- Original `exp/protocol-engineering/lr-phase-a-ws0-a/` for the inherited baseline.
- `configs/protocol/phase_b_ws0.yaml` and `phase_b_imdb_a.yaml`.
- `reports/development-phase-b/comparison-01/`, the preparation README,
  `reports/lr-pilot-phase-a/analysis-01/REPORT.md`, and
  `reports/numerical-stability-v2/REPORT.md`.

Both use width 64, two community GNN layers, eight GPS layers, four Transformer
heads, six mixtures, unchanged encodings/dropout/SC0/BFSDC, Adam LR **0.0005**,
weight decay 0 and **no clipping**. Every logged LR is exactly 0.0005.
`masked-logsumexp-v2` and `train_only_parent_gps_cumulative_v1` remain active.
There are 60 calibrated validation checks per full trajectory, every 250 updates.
The WS Phase B diagnostic file has 40 checks; its first 20 come from the
unaltered Phase A record. The two must not be mistaken for missing validation.

The 84/12/24 train/development/test source identities are preserved. All structural
results use the same 12 validation graphs within each dataset; no held-out test
metrics were used. Root requests and sampling seed **601101** are identical
across checkpoints within each dataset, with continuous RNG inside each set.
Thus deterioration is not explained by different sampled root-size/budget lists.
Model-dependent decoder paths still consume randomness differently.

Checkpoint, generated-artifact, sampling, inherited-evaluation and inference-BN
hashes match the saved provenance. WS history's first 5,000 rows match the parent
exactly. Saved identities match current source hashes. See `verification.json`
and `inputs-sha256.json` for the input inventory and preservation checks.

## 2. Training, validation and gradients

| Dataset | Updates | Mean training loss | Median calibrated validation | Gradient median | Gradient P99 | Maximum gradient | Count >1,000 |
|---|---|---:|---:|---:|---:|---:|---:|
| WS p=0 | 1–5,000 | 0.651801 | 0.607957 | 0.071951 | 1.866969 | 53.61 | 0 |
| WS p=0 | 5,001–10,000 | 0.637528 | 0.663938 | 0.080342 | 5.836734 | 305.85 | 0 |
| WS p=0 | 10,001–15,000 | 0.561319 | 0.702346 | 1.055964 | 1,962.326977 | 284,420.16 | 77 |
| IMDB A | 1–5,000 | 0.807644 | 0.843681 | 1.938555 | 38.052555 | 2,678.75 | 1 |
| IMDB A | 5,001–10,000 | 0.762193 | 0.831169 | 2.385457 | 357.467424 | 57,665.38 | 22 |
| IMDB A | 10,001–15,000 | 0.752416 | 0.843790 | 3.126642 | 813.042397 | 37,068.21 | 41 |

These are descriptive within-run statistics, not independent replicates or
confidence intervals. Gradients are total pre-clipping L2 norms; post-clipping
values are identical because clipping is disabled. Quantiles use NumPy linear
empirical quantiles. Thresholds are reporting cutoffs, not proposed clipping rules.

For WS, the best validation loss is **0.606317 at update 2,000**; at 5,000 /
10,000 / 15,000 it is **0.607298 / 2.191343 / 0.693179**. The largest calibrated
excursion is **2.559452 at 12,000**. Training loss falls substantially late while
validation's typical level rises. This is a training/development mismatch, not
proof of convergence or a uniquely diagnosed overfitting mechanism. WS has one
source isomorphism class, but its model-consumed hierarchy/encoding targets are
not necessarily identical across source identities.

For IMDB, the best validation loss is **0.811817 at 4,000**; the three generation
checkpoints have **0.825890 / 0.846548 / 0.858788**. Validation improves early,
then tends to worsen modestly even as training loss declines. The final single
training loss (1.205698) is noisy and should not replace the rolling/block means.

Across all 15,000 updates, gradient median/P95/P99/max are:

| Dataset | Median | P95 | P99 | Maximum | >100 | >1,000 | >10,000 | >100,000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| WS p=0 | 0.109310 | 22.966704 | 323.803279 | 284,420.15625 | 335 | 77 | 11 | 2 |
| IMDB A | 2.256892 | 57.937323 | 387.062053 | 57,665.37500 | 483 | 64 | 7 | 0 |

WS's maximum occurs at **12,366**, with training loss only **0.521078**. IMDB's
maximum is at **8,777**, with loss **0.491164**. Therefore a moderate scalar loss
is not evidence of small derivatives. Neither the component causing these spikes
nor the effect of a particular LR change can be established from total norms.
The earlier SignNet diagnostic is a hypothesis source, not new attribution for
these later events.

![Full trajectories and trailing 500-update means](learning-dynamics.png)

![Gradient distributions by successive 5,000-update blocks](gradient-block-distributions.png)

### Numerical execution and Adam state

There are **zero recorded failure events, zero logged nonfinite losses/norms and
zero nonfinite multinomial results**. The six saved model/optimizer snapshots are
finite, with no negative Adam second-moment entries. All **628 initialized Adam
states** have step counters equal to their checkpoint's global update count.
LR remains 0.0005, betas (0.9, 0.999), epsilon 1e-8 and weight decay 0. Parameter
inventories remain 2,012,845 for WS and 2,014,445 for IMDB, with unchanged active
capacity. These checks do not suggest an accidental optimizer reset or mid-run
materialization of additional parameters.

However, finite is not synonymous with stable. Sum of Adam second moments
across active optimizer states grows as follows:

| Dataset | 5,000 | 10,000 | 15,000 |
|---|---:|---:|---:|
| WS p=0 | 1.91 | 96.84 | 10,638,809.02 |
| IMDB A | 4,476.34 | 1,077,941.62 | 1,037,532.82 |

This is an unnormalized accumulator diagnostic, not a loss or gradient norm.
It demonstrates large changes in gradient history. Adam adaptively rescales
updates, so constant nominal LR does not imply constant effective parameter
steps. No claim about exact effective step sizes or a responsible submodule is
made without the missing per-update component instrumentation.

## 3. Saved generation quality

All sets contain **60 retained samples**, for **360 samples total**. All 360 are
basic-valid and connected. **Weighted hierarchy validity differs**: WS remains
60/60; IMDB falls from 60/60 to 53/60 and 52/60. The topology metrics include all
60 measurable leaves at every checkpoint, including hierarchy failures—there is
no valid-only filtering.

| Dataset | Update | Degree PSD MMD² ↓ | Clustering PSD MMD² ↓ | Mean nodes | Node W1 ↓ | Mean clustering | Mean triangles | Hierarchy valid | Topology classes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| WS p=0 | 5,000 | 1.080381 | 1.197085 | 50.000 | 20.000 | 0.005408 | 1.167 | 60/60 | 58 |
| WS p=0 | 10,000 | 1.081019 | 1.264241 | 50.000 | 20.000 | 0.000000 | 0.000 | 60/60 | 60 |
| WS p=0 | 15,000 | 1.007064 | 1.218871 | 50.000 | 20.000 | 0.008000 | 0.583 | 60/60 | 51 |
| IMDB A | 5,000 | 0.127238 | 0.452838 | 18.667 | 3.200 | 0.740651 | 156.367 | 60/60 | 60 |
| IMDB A | 10,000 | 0.408019 | 0.836203 | 46.800 | 26.033 | 0.168121 | 56.700 | 53/60 | 60 |
| IMDB A | 15,000 | 0.441810 | 0.796587 | 51.817 | 30.983 | 0.200966 | 74.350 | 52/60 | 59 |

The metric contract is unchanged: positive-weight binary projection for topology,
per-graph normalized degree histograms, 100 bins on [0,1] for node clustering,
PSD Laplacian-TV kernel `exp(-TV/1)`, and biased MMD² V-statistic including
diagonals. Values may exceed 1. Separately saved historical kernel outputs are
not substituted. Graph mean clustering is a different diagnostic from the
per-graph node-clustering histogram used by MMD. W1s are unpaired empirical
distribution distances, not arbitrary graph-index errors.

![MMD and node-count W1 across predefined checkpoints](quality-trajectories.png)

| Dataset/checkpoint | Mean degree | Mean density | Binary edges | Weighted mass | Maximum edge weight |
|---|---:|---:|---:|---:|---:|
| Real WS validation | 4.0000 | 0.137931 | 60.000 | 60.000 | 1 |
| WS 5,000 | 2.3133 | 0.047211 | 57.833 | 60.000 | 3 |
| WS 10,000 | 2.3920 | 0.048816 | 59.800 | 60.000 | 2 |
| WS 15,000 | 2.3547 | 0.048054 | 58.867 | 60.000 | 2 |
| Real IMDB validation | 9.8840 | 0.567830 | 109.167 | 109.167 | 1 |
| IMDB 5,000 | 7.6299 | 0.483719 | 75.650 | 93.117 | 9 |
| IMDB 10,000 | 3.2765 | 0.098583 | 79.983 | 86.100 | 5 |
| IMDB 15,000 | 3.1016 | 0.081361 | 85.483 | 91.717 | 4 |

All entries except maximum weights are means over graphs; mean degree must not
be reconstructed from mean edges/mean nodes. The IMDB root requests have the
same mean weight budget **93.116667** at every checkpoint, which differs from
the validation mean because fitting uses the training cohort only. Sampling
variability and train/development distribution differences matter, but cannot
explain the temporal drift with identical root-request lists.

Structural uniqueness is high but is not fidelity: IMDB has 60/60/59 classes;
WS has 58/60/51. A faithful WS p=0 generator should reproduce a single ring-lattice
isomorphism class, so greater diversity is not inherently better here.

![Means against real validation references](generated-reference-means.png)

## 4. Graph sizes, communities and validity

### WS: the incorrect size behavior persists

Every WS sample at all three checkpoints has **50 nodes**, composed of **five
10-node communities**. Real source/development hierarchies have five six-node
communities and 30 nodes. None of these 180 samples reaches 30 nodes; node W1
stays 20. There is no transition to correct size, despite 10,000 extra updates.

The weighted mass remains 60. With positive integer weights and at most 60
binary edges, a 50-node graph has mean degree at most 2.4, below the real 4.
This arithmetic limit explains why counting preserved weight mass as generation
success would be misleading. The prior read-only decoder investigation showed
that 30 nodes are representable; weight-budget stopping and learned allocation
produce size rather than enforcing the requested count. The Phase B evidence
does not prove which learned operation prevents the desired allocation.

Degree MMD² is slightly lower at 15,000, but clustering MMD² and triangle counts
are worse than at 5,000. The small change in mean clustering (0.0054 to 0.008)
is negligible against the real 0.5. Longer training has not produced meaningful
joint structural fidelity.

### IMDB: expanding communities and a heavy size tail

The 12 validation graphs have mean size **20.833**, range **12–58**, mean local
clustering **0.952009** and mean triangles **507.667** (range 35–4,060). This is
a small, variable and highly clustered development cohort, not a topology-matched
counterpart of WS. Raw triangle counts depend strongly on size and density.

| Community distribution | Mean size | Median | Maximum | Communities above training maximum 27 | At configured cap 56 | Underfilled budgets |
|---|---:|---:|---:|---:|---:|---:|
| IMDB training reference | 6.437 | 5 | 27 | — | 0 | — |
| IMDB validation reference | 6.410 | 5 | 19 | — | 0 | — |
| Generated 5,000 | 6.627 | 5 | 36 | 1/169 | 0 | 0 |
| Generated 10,000 | 17.333 | 8 | 56 | 44/162 | 8 | 8 |
| Generated 15,000 | 18.396 | 16 | 56 | 44/169 | 9 | 8 |

Community statistics pool communities equally; communities from one graph are
not independent experimental samples. Exact reference/generated frequencies and
quantiles are in `results.json` and `community-records.csv`.

Mean generated community count per graph stays near **2.82 / 2.70 / 2.82**.
The real validation mean is 3.25 (39 communities in 12 graphs), and the training
mean is 2.94 (247 in 84).
The principal observed size change is expanding communities, not a large increase
in their number. Generated graph sizes range to **144 at 10,000 and 171 at
15,000**, well beyond the 55-node training maximum. The sampled root-request
versus realized-node absolute error is **1.50 / 28.87 / 33.82** nodes. This is a
within-sample request/reconstruction diagnostic, distinct from the unpaired
validation W1 in the main table; root requests are genuinely paired to their
own generated output, unlike unrelated real and generated graph indices.

**All hierarchy-invalid sample IDs coincide with underfilled internal community
budgets at the 56-node generation-loop ceiling.** At 10,000, eight underfilled
communities occur in seven graphs; at 15,000, eight occur in eight graphs. One
additional 56-node community at 15,000 fully consumes its budget and is not
invalid. Reaching the cap alone is therefore not sufficient to diagnose failure.

For example, IMDB/10,000 sample 10 allocates budget **381** to one community,
but its 56-node realized partition contains only **55** units. The bounded
per-community generation loop cannot continue after its configured ceiling.
The saved records establish the location and nature of the incomplete
allocation. They do not establish why the learned predictor spreads weight so
thinly, or whether changing LR, capacity or completion policy would fix it.
This is a decoder/completion interaction to resolve before protocol freeze,
not evidence that source graphs should be filtered or output sizes forced.

Original weighted outputs are preserved. Mean mass deficit relative to the
same requested roots is 0 / 7.0167 / 1.4000; the final validity rate worsens
slightly even though the average missing mass decreases. Counting invalid graphs
and measuring severity of missing budget answer different questions.

![Full graph/community-size empirical distributions](size-distributions.png)

![Binary edges, weighted mass, requested budgets and validity](weights-validity.png)

## 5. Variable-sized hierarchies and BN calibration

Every recorded calibration uses all 84 training sources only, fixed seed
9100001, one pass of 42 batches, dropout disabled, and the same selected **40
parent GPS BN modules**. Every module has 42 recorded calls per calibration;
all records report unchanged learned parameters. Derived saved means/variances
are finite with no negative variances (see `bn-buffer-diagnostics.json`). No
training-only shape failure, missing branch or calibration exception is recorded.

For IMDB, ordinary-BN and calibrated validation losses differ on average by
only **0.000696** (maximum absolute difference **0.016298** over the 60 checks).
Consequently these records do not support a large BN mode discrepancy as the
established explanation for late structural deterioration. They do not prove
BN irrelevant: no new activation/input diagnostic was run, and cumulative
calibration averages batches equally rather than estimating exact pooled
moments across different-sized graphs. Validation/cached source variation and
sample correlations remain limitations.

WS still has larger stored-versus-calibrated differences, particularly in its
inherited early prefix. The new late excursions occur under the agreed
calibrated policy, not because validation silently switched to stored BN or
updated running statistics from validation graphs. No policy is changed here.

![Recorded ordinary versus calibrated validation losses](bn-validation-modes.png)

## 6. Cost of 30,000 updates

| Dataset | Logged 15k update+validation compute | Linear logged 30k estimate | Artifact-elapsed 30k estimate |
|---|---:|---:|---:|
| WS p=0 | 21.21 min | 42.42 min | 56.87 min |
| IMDB A | 18.58 min | 37.16 min | 48.02 min |

The WS elapsed proxy is based on the new 10,000-update stage (18.96 min), not
mistakenly treating it as a fresh 15,000-update run. IMDB's actual 15,000-update
artifact interval is 24.01 min. Intervals use initialization-record mtime to
completion mtime; they can include pauses and are not instrumented active CPU
wall-time traces. They assume timestamps have not been externally altered.

Logged update/validation seconds exclude process startup, checkpoint writes,
printing and the runner's whole-history CSV rewriting at each update. That
rewriting overhead can grow with history length, so the estimates are not
bounds. Recent 5,000-update logged rates give similar compute projections
(42.37 min WS; 36.03 min IMDB). **Roughly an hour per 30,000-update model on this
Mac** is a planning scale, with I/O/workload headroom and no guarantee. Do not
apply it unchanged to unmeasured graph families or larger cohorts.

Saved 60-sample calibration+generation times are WS: 5.24/5.29 seconds at
10,000/15,000; IMDB: 3.45/6.00/6.25 seconds. They exclude the subsequently run
metric computation and some supplementary output handling. Expanded generated
sizes can change future generation cost. A 30,000-update budget would be about
714.29 epochs on these cohorts; computational feasibility is not evidence that
this budget is scientifically appropriate.

## 7. Decision and next evidence needed

**Learning rate: reconsider the long constant schedule.** LR 0.0005 works early
and remains finite, but the growing gradient tails and worsening development
outcomes do not support retaining it blindly for 30,000 updates. These records
cannot identify a best smaller LR or prove that LR causes every failure. Phase A
only tested the beginning of a cosine schedule; it did not establish its behavior
after 15,000 updates. Do not claim decay is already validated or silently enable
clipping.

**Budget: do not freeze 30,000 universally.** There is no demonstrated sustained
structural improvement that warrants doubling this budget. Equally, the better
IMDB/5,000 result does not prove 5,000 optimal for all datasets. Training-loss
plateaus do not prove generation convergence; WS's late falling loss alongside
worsening gradients/validation makes that shortcut especially inappropriate.
No conclusion that either architecture cannot represent the real graphs follows.

**Main experiments: not ready for protocol freeze.** Keep the corrected
likelihood and explicit training-only inference policy as the controlled baseline,
but resolve the following with bounded development work before committing the
full multi-seed matrix:

1. A predefined matched stability comparison of the current constant schedule
   against one explicit lower-LR or decay alternative, retaining fixed budgets,
   seeds, clipping policy and checkpoint routing. Include a second matched seed
   if feasible. Assess gradient tails, calibrated loss, full structural metrics
   and hierarchy validity together; do not select using the inspected test set.
2. Review the completion contract using the already identified cap/budget-failure
   samples. If a decoder/completion change is proposed, document it as a versioned
   intervention and test separately; do not repair/filter historical generations
   or force their sizes to the target.
3. Predeclare final budget and checkpoint comparisons only after the resulting
   structural/validity trajectories support them. Preserve this pilot's negative
   and mixed results regardless of the next decision.

One training seed per dataset and one generation seed, twelve validation graphs,
WS's degenerate topology, IMDB duplicates/heterogeneity, correlated communities,
size-sensitive triangle/density statistics and simultaneous structural changes
limit inference. All results are development findings, not held-out confirmation
or significance tests. The observations justify caution about protocol freeze;
they do not establish a unique failure mechanism or convergence time.
Generation is observed only at three predefined checkpoints per dataset;
intermediate generation behavior remains unobserved and no extra checkpoint
was selected or evaluated after seeing these results.

## Reproducible outputs

Run from the repository root only when reproducing into a new sibling analysis
directory (copy the scripts first; completed outputs refuse overwrite):

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B reports/development-phase-b/analysis-01/analyze.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B reports/development-phase-b/analysis-01/supplement.py
```

Tables: `generation-summary.csv`, `generation-table.md`, `training-blocks.csv`,
`validation-history.csv`, `checkpoint-optimizer.csv`, `gradient-spikes-over-1000.csv`,
`community-records.csv`, `per-graph-saved-statistics.csv`, `cost-projections.csv`.
Full-precision summaries: `results.json`, `bn-buffer-diagnostics.json`,
`bn-mode-differences.json`. All seven figure sets have PNG and PDF versions.
Input and execution-boundary verification is in the JSON manifests. The scripts
import no model/decoder/evaluator and invoke none; Torch is used only for saved
state inspection. A nonfatal font-cache warning occurred while creating plots.
Previous results, models, configurations and source code remain untouched.
