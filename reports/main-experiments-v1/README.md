# Frozen main research experiments v1

**2026-11-24 generation correction:** use
`scripts/run_main_generation_compat_v1.sh` for generation/evaluation commands
below in place of `scripts/run_main_v1.sh`. Training, calibration and analysis
commands stay unchanged. See [root-type recovery](root-type-recovery/REPORT.md)
for the demonstrated constructor type bug, preserved failure and regression tests.

Prepared for manual execution on branch `new-datasets`. **Preparation does not
launch any training, generation, baseline sampling, or scientific evaluation.**
The development decision is [final-decision/REPORT.md](../final-lr-comparison/final-decision/REPORT.md).
The corrected likelihood and inference policy are documented in
[numerical-stability-v2/REPORT.md](../numerical-stability-v2/REPORT.md).

## Exact matrix

| RQ | Condition | Source/selection seed | SC0 offset | Training seeds | Sampling seeds |
|---|---|---:|---:|---|---|
| 1 | WS p=0, n=30 k=4 | 141000 | 2718 | 1101, 2202, 3303 | 501101, 502202, 503303 |
| 1 | WS p=0.1, n=30 k=4 | 142000 | 2718 | 11101, 12202, 13303 | 511101, 512202, 513303 |
| 1 | WS p=1, n=30 k=4 | 143000 | 2718 | 21101, 22202, 23303 | 521101, 522202, 523303 |
| 1 | BA n=30 m=2 | 241000 | 2718 | 41101, 42202, 43303 | 541101, 542202, 543303 |
| 2 | IMDB A | 341000 | 2718 | 51101, 52202, 53303 | 551101, 552202, 553303 |
| 2 | IMDB B | same cohort | 7001 | 51101, 52202, 53303 | 551101, 552202, 553303 |

There are **18 fresh models**, 270,000 planned updates, and 3,240 planned generated
samples (18 × three checkpoints × 60). Final test reporting reuses the 1,080
terminal-checkpoint samples; it does not draw another set. Source cohorts contain
120 graphs each; A/B share their cohort. Splits are the archived
`RandomState(2026).permutation(120)` slices **84/12/24**. Synthetic source seeds
are base seed + index 0…119. IMDB seed selects the archived TU source IDs. SC0
offset is applied by the archived per-source preprocessing convention, not a
training RNG seed. Never regenerate these cohorts for these main runs.

The exact per-job paths, seeds and config hashes are in [matrix.csv](matrix.csv)
and [manifest.json](manifest.json). The manifest includes all source IDs, split
IDs, full cache-file hashes, resolved model settings, training-only fitting
statistics, environment and run identity hashes. Each run independently checks
its configuration/code/data identity against this seal before execution.

## Frozen settings and permitted differences

- Adam, **constant LR 0.0001**, weight decay 0, batch size 2, CPU single thread,
  no AMP, workers 0. Exactly **15,000 optimizer updates**. This is 357 complete
  42-update epochs plus six batches (357.143 epoch equivalents). No early stopping.
- Primary checkpoint **15,000**; secondary **5,000/10,000**. Periodic recovery
  checkpoints and calibrated validation every **250 updates**. No checkpoint
  selection by test or validation score. The inherited schedule horizon field
  remains 30,000 for serialization compatibility; a constant schedule does not
  decay and the stage terminates at 15,000.
- Width 64 for embedding/community/GPS, community GNN depth 2, GPS depth 8,
  standard Transformer with four heads, six mixture components, existing
  mix-multinomial decoder and mode-based allocation, BFSDC, one canonical order,
  SC0/two levels. Existing SignNet/RWSE/Cycles, attention dropout .5, GPS dropout
  0, BatchNorm and all other architecture settings are retained.
- Likelihood `masked-logsumexp-v2`; inference
  `train_only_parent_gps_cumulative_v1`. Calibrate only the parent GPS BN modules
  on a disposable copy, one canonical pass over the 84 training hierarchies,
  batch 2, seed 9100001, dropout off. No validation/test fitting. The original
  model, optimizer and checkpoint BN buffers are never recalibrated in place.
- Gradient clipping **disabled**. Log pre-clipping gradients, loss, calibrated
  validation, LR, timing, numerical failures and ordinary-eval diagnostic loss.
- Training seeds reuse the historical mapping. Global training/order/target RNG
  seeds are training seed + 1,000,000 / +2,000,000 / +3,000,000. Training-only shape
  initialization targets use 8000001; fixed validation targets use 9000001.
- Input projection width uses **training maximum source nodes**: 30 synthetic,
  55 IMDB. Prior materialized inventories are 2,012,845 and 2,014,445 trainable
  parameters respectively (1,600 input-projection parameters differ). This
  preparation does not instantiate models; each actual run records constructor
  and materialized inventories. Hidden capacity and architecture match, but total
  parameter counts are not literally equal across graph families.
- Dataset IDs, cache identity, train-derived sparsity/root/coarse/part statistics,
  and input size necessarily differ across conditions. These are documented data
  consequences, not hyperparameter tuning. A/B have identical raw IDs, train
  split, root fitting statistics and input width; their training hierarchies and
  the statistics derived from those hierarchies are the treatment.
- **Both IMDB conditions use A's validation hierarchies** and identical raw
  validation/test references. Calibrated teacher-forced loss still depends on the
  chosen common representation; generation metrics compare original topology.

## Terminal commands

Run from the repository root. Each action is explicit; training never launches
generation or evaluation automatically. These commands have been prepared but
**not executed** during preparation:

```bash
cd '/Users/fatihtekin/Desktop/MAI/Semester 3/Graph Deep Learning/GDL-HiGen'

# All 18 runs, sequential CPU; --resume starts missing runs and resumes durable ones.
caffeinate -i bash scripts/run_main_v1.sh train --resume

# After training: 60 original weighted samples at EACH of 5k/10k/15k.
caffeinate -i bash scripts/run_main_v1.sh generate-validation --resume

# Development references only, at all three predefined checkpoints.
caffeinate -i bash scripts/run_main_v1.sh evaluate-validation --resume

# Train-only simple generators and real-versus-real calibration, development routing.
caffeinate -i bash scripts/run_main_v1.sh calibrate-validation --resume

# Frozen final reporting only: reuse 15k samples against the 24 test graphs.
caffeinate -i bash scripts/run_main_v1.sh evaluate-final --resume
caffeinate -i bash scripts/run_main_v1.sh calibrate-final --resume

# Pure saved-record analysis: choose a fresh output directory on each invocation.
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/higen-main-mpl .venv/bin/python -u -B \
  -m scripts.analyze_main_v1 --output reports/main-experiments-v1/analysis-01
```

Run a selected job or subset by appending matrix job names to the shell command:

```bash
caffeinate -i bash scripts/run_main_v1.sh train --resume ws0-seed1101
caffeinate -i bash scripts/run_main_v1.sh train --resume imdb-a-seed51101 imdb-b-seed51101

# Direct equivalents, including an individual checkpoint:
.venv/bin/python -u -B -m scripts.main_research_v1 train --job ws0-seed1101 --resume
.venv/bin/python -u -B -m scripts.main_research_v1 generate-validation --job ws0-seed1101 --steps 5000 --resume
.venv/bin/python -u -B -m scripts.main_research_v1 evaluate-validation --job ws0-seed1101 --steps 5000 --resume
.venv/bin/python -u -B -m scripts.main_research_v1 evaluate-final --job ws0-seed1101 --resume

# Status/inventory do not run models or evaluate.
bash scripts/run_main_v1.sh status
.venv/bin/python -B -m scripts.main_research_v1 jobs
```

The matrix and script produce exact commands for every job; no environment or
seed substitutions are required. `generate-validation` only generates and records
samples; the separate `evaluate-validation` command computes structural metrics.

## Resume, failure recovery and disk use

The batch script creates unique logs and an exit-status TSV under
`exp/main-research-v1/logs/`. It stops on the first failure by default.
`--continue-on-error` permits other jobs to proceed and returns a failing overall
exit code. Signals still stop the batch. Inspect failures; never silently exclude
a run from the report.

Training uses the established full-state checkpoint engine: model, Adam moments,
scheduler, global and dataset RNG, sampler permutation/cursor, exact update and
history. A normal Ctrl-C/SIGTERM requests a durable boundary checkpoint. Resume
with the same command and `--resume`; completed jobs are skipped after identity
checks. A hard kill resumes the latest committed periodic checkpoint, rolling
back any uncommitted history tail. Nonempty runs without a checkpoint, recorded
numerical failures, or identity changes fail explicitly. Investigate rather than
delete run folders or edit the seal to bypass protection. No development
checkpoint is imported or relabeled as a main result.

Generation commits `sample-000.pt` … `sample-059.pt`, including RNG-after states,
the unchanged weighted output and completion trace. Interruption resumes at the
last committed sample boundary without replacing earlier draws. A decoder failure
creates `failure.json`, keeps all completed draws, and saves any returned hierarchy
that failed conversion. Such a failure is blocked from automatic retry: investigate
and explicitly document any future remedy. Invalid/incomplete returned graphs are
ordinary retained draws, not exceptions or resampling candidates. Never fill
missing draws by duplicates or discard invalid draws to reach a favorable count.

Completed generation/evaluation is skipped with provenance checks under `--resume`.
An evaluation failure may leave a partial directory without `metrics.json`; inspect
and preserve it under a clearly labeled failure directory before retrying the same
saved graphs. Do not regenerate graphs to repair an evaluator failure. Calibration
also blocks silent replacement of partial baseline artifacts.

The existing engine refreshes `latest.pt` every 250 steps; it does **not** archive
60 numbered periodic snapshots. It preserves three designated numbered files at
5k/10k/15k plus `latest.pt` and `final.pt`. Existing terminal full-state checkpoints
are about 23.9 MB each, suggesting roughly 2 GiB for five retained files × 18 runs,
plus logs, generation and temporary writes. About 105 GiB was free at preparation.
Do not prune designated checkpoints mid-study.
Generation journals add 60 small RNG/graph records per checkpoint.

## Evaluation and calibration contract

The existing `protocol_metrics` implementation remains unchanged. Positive-weight
binary projection is used only on copies for unweighted topology. Original
weighted graphs remain intact, and weighted hierarchy validity is separate from
basic validity/connectivity. MMD is the **biased V-statistic**, diagonals included,
with normalized per-graph histograms and PSD Laplacian-TV kernel
`exp(-TV/1)`, 100 bins over [0,1] for clustering and padded integer degree bins.
No bandwidth tuning or size matching. Historical squared-TV kernel values are
also emitted under separate names; do not merge their scales with PSD values.

Report unpaired empirical node W1 (nodes) and absolute mean difference separately,
density W1 (edge fraction), mean-degree/clustering and triangle W1 (triangles per
graph), full scalar arrays, binary/weighted edges and maximum weights, root-budget
deficits, community-size distributions, connectivity, exact topology diversity,
and per-sample basic/weighted-hierarchy errors. If any leaf is unmeasurable, topology
metrics are unavailable for the complete set; a valid-only subset is not substituted.
Completion diagnostics retain the decoder's own flags and remaining-budget fields,
including unavailable fields as null. Weighted consistency is checked independently
by the original validator and does not imply matching requested root mass.

Calibration uses five unique source cohorts (shared IMDB baseline for A/B), three
seeds **81001,82002,83003**, 60 samples/method/seed. ER samples train empirical
joint size/density; degree-conditioned graphs use a train graph and **20 × E fixed
edge-switch attempts**, retain zero-acceptance/ disconnected results, preserve
degree sequence, and make no uniform-mixing claim. Once saved, the same baseline
graphs are scored against development and final references. Seeds, sampled train
source IDs, attempts/acceptances and artifact hashes are recorded.

Real-real calibration uses seeds **91001,92002,93003**: disjoint *training-only*
subsets of 12 versus 60 graphs for development, 24 versus 60 for final sample-count
calibration. No replacement; repeats overlap across seeds. This estimates finite-
sample metric variation on the fixed training cohort, not an independent-dataset
confidence bound. Neither baseline nor calibration fits held-out graphs. WS p=0
is one structural isomorphism class despite 120 source IDs; its real-real MMD/W1
degeneracy must not be described as a diverse regular-graph population.

## Analysis and interpretation plan

`analyze_main_v1` reads saved records only. It exports per-seed results, mean and
**sample SD (ddof=1)** over the three run-level metrics, matched IMDB B-minus-A
differences at every checkpoint, individual-seed points plus mean/SD plots, full
community/completion diagnostics, calibration records and missing/failure status.
It requires all three finite values for each aggregate; an incomplete condition
never appears as a three-seed mean. Graphs/communities are not independent model
replicates. Use 15k for the primary result, secondary checkpoints only to explain
trajectories. Do not select the best checkpoint after inspecting final test scores.

Historical test cohorts have already been inspected. Final reporting is therefore
a frozen-protocol evaluation on previously exposed held-out identities, **not a
pristine confirmatory test**. Some IMDB structures are isomorphic across identity-
disjoint splits. WS0 seed1101 and IMDB A seed51101 contributed to development
selection; repeating those seeds is not new independent evidence. Main seed
results must be counted once; never pool pilot reruns as extra training replicas.
Matched A/B sampling seeds do not guarantee graph-index pairing because decoder
paths consume RNG differently. A/B interventions compare full hierarchy
representations (including membership/order and fitted hierarchy statistics), not
triangle placement alone. Three training seeds and one source cohort per condition
give limited uncertainty; RQ1 graph families differ in multiple structural properties.

Known finite decoder limits, wrong graph sizes, nonmonotonic fidelity, IMDB
underfilled budgets and cumulative equal-batch BN approximations remain reported
limitations. The inherited per-community node cap is training-derived (31 WS/BA,
56 IMDB), not a forced total generated size. Nothing here changes that decoder.

Original sources: [WS](../ws-multiseed-2026-11-13/REPORT.md),
[BA](../ba-multiseed-2026-11-13/REPORT.md), [IMDB](../imdb-binary/REPORT.md),
[A/B](../imdb-hierarchy-sensitivity/REPORT.md),
[tensor audit](../imdb-tensor-audit/REPORT.md),
[metric audit](../evaluation-audit/METHODOLOGY.md).
