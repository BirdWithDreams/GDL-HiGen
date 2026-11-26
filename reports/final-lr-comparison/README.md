# Final bounded constant-LR comparison — prepared, not launched

The question is whether **constant Adam LR 0.0001**, compared with **0.0005**,
improves both optimization stability and generation fidelity by 15,000 updates.
Neither improved stability nor improved fidelity is assumed in advance.

**No training, model initialization/forward, optimizer update, graph generation
or scientific evaluation was run during preparation.** Configuration/metadata,
pure schedule and mocked CLI-routing tests only were performed. Neither new
experiment directory has been created. Main experiments remain unlaunched.

Authoritative context:
`reports/development-phase-b/analysis-01/REPORT.md`,
`reports/lr-pilot-phase-a/analysis-01/REPORT.md`,
`reports/numerical-stability-v2/REPORT.md`.

## New runs and controls

| Condition | Config | New run | Seed | Total updates |
|---|---|---|---:|---:|
| WS p=0 | `configs/protocol/final_lr_ws0_1e-4.yaml` | `exp/protocol-engineering/final-lr-ws0-1e-4` | 1101 | 15,000 |
| IMDB A | `configs/protocol/final_lr_imdb_a_1e-4.yaml` | `exp/protocol-engineering/final-lr-imdb-a-1e-4` | 51101 | 15,000 |

**Both start fresh at update 0**, including fresh Adam state; neither continues
from a 5,000-update checkpoint. Their archived baselines are respectively:

- `exp/protocol-engineering/phase-b-ws0-a`
- `exp/protocol-engineering/phase-b-imdb-a`

The baselines are read-only and are not rerun. WS baseline's preserved Phase A
prefix and supported state-preserving continuation form one total 15,000-update
trajectory, so comparing it with a fresh matched-initialization trajectory is
appropriate. It is not a warm start for the new lower-LR run. The future analysis
also verifies matching materialized initial-weight hashes before interpreting
results as an LR-only comparison.

The only changed scientific setting is **Adam LR 0.0005 → 0.0001**. New run
provenance records the lower-LR experiment and pins the existing baseline identity
and final checkpoint hashes. Resolution verifies the baselines against their
original configs/code/cache/environment identities, then compares all resolved
settings and protocols with the new configurations, allowing only LR and stage/
fresh-run provenance to differ. There is no identity-check bypass.

Held fixed within each dataset:

- Width 64, two community GNN layers, eight GPS layers, standard Transformer/four
  heads, six mixtures; unchanged encodings, normalization layers and dropout.
- `masked-logsumexp-v2` and `train_only_parent_gps_cumulative_v1`.
- Same archived 120-source cohort, 84/12/24 disjoint split, SC0 hierarchy cache,
  BFSDC ordering, training-derived root statistics and input-width rule.
- Batch size 2, weight decay 0, Adam defaults, constant schedule, **no clipping**.
- Same initialization/training/order/target seed recipe. Derived training/order/
  target seeds are seed+1,000,000 / +2,000,000 / +3,000,000.
- Validation every 250 updates, fixed validation target seed 9000001, common
  validation cache, training-only calibration seed 9100001/full canonical pass.
- Checkpoint steps **5,000 / 10,000 / 15,000**, durable latest every 250 updates.
- **60 new graphs per lower-LR checkpoint**, generation seed **601101** set once
  per set with continuous RNG; no per-graph reset. Different decoder paths can
  consume different RNG amounts, so matching seeds does not pair samples by index.
- Unchanged decoder, mixture argmax, mode-based weight allocation and completion
  policy. Generated size is not forced, weights are preserved, failures retained.
- Same validation-only reference IDs, PSD Laplacian-TV MMD kernel/bandwidth 1,
  clustering bins 100, biased V-statistic and positive-weight binary projection.

The inherited schedule horizon is 30,000 only as unchanged metadata; the schedule
is constant and **execution stops at 15,000**, with early stopping disabled.
No automatic extension or main-experiment launch is supported by these commands.
Input width remains dataset-dependent: WS 30, IMDB 55. This preserves baseline
capacity within each dataset (previously materialized 2,012,845 and 2,014,445
parameters), rather than altering capacity to equalize cross-family totals.
No model was materialized again merely to prepare this comparison.

## Exact terminal commands

From the repository root:

```sh
cd '/Users/fatihtekin/Desktop/MAI/Semester 3/Graph Deep Learning/GDL-HiGen'
```

Start the fresh WS lower-LR run:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 caffeinate -i .venv/bin/python -u -B -m scripts.final_lr_comparison train \
  --config configs/protocol/final_lr_ws0_1e-4.yaml \
  --run-dir exp/protocol-engineering/final-lr-ws0-1e-4
```

Start IMDB separately, preferably after WS finishes:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 caffeinate -i .venv/bin/python -u -B -m scripts.final_lr_comparison train \
  --config configs/protocol/final_lr_imdb_a_1e-4.yaml \
  --run-dir exp/protocol-engineering/final-lr-imdb-a-1e-4
```

Use this entry point, not the old Phase B CLI (which intentionally requires LR
0.0005 and WS continuation). Neither new training command generates graphs or
runs structural evaluation. Validation is the existing calibrated teacher-forced
objective, not held-out test evaluation.

### Safe resume

Ctrl-C requests a checkpoint at a safe optimizer-update boundary. Resume using
the identical config, code, environment and directory, adding `--resume`:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 caffeinate -i .venv/bin/python -u -B -m scripts.final_lr_comparison train \
  --config configs/protocol/final_lr_ws0_1e-4.yaml \
  --run-dir exp/protocol-engineering/final-lr-ws0-1e-4 --resume
```

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 caffeinate -i .venv/bin/python -u -B -m scripts.final_lr_comparison train \
  --config configs/protocol/final_lr_imdb_a_1e-4.yaml \
  --run-dir exp/protocol-engineering/final-lr-imdb-a-1e-4 --resume
```

Resume restores model, optimizer, scheduler position, global/dataset RNG,
source permutation/cursor and history. It does not create a new initial model
trajectory or reset Adam. An abrupt kill can replay up to 249 unsaved updates;
uncommitted CSV tails are rolled back to the last durable state. An interrupted
`final.pt`/completion reason is not successful budget completion. Success is
`fixed_update_budget` at 15,000. Do not modify configs to extend budgets, delete
artifacts to bypass identity checks, or point these commands at baseline folders.

## Manual generation and validation-only evaluation

After checkpoints exist:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 caffeinate -i .venv/bin/python -u -B -m scripts.final_lr_comparison generate-evaluate \
  --config configs/protocol/final_lr_ws0_1e-4.yaml \
  --run-dir exp/protocol-engineering/final-lr-ws0-1e-4 \
  --steps 5000 10000 15000 --count 60 --sampling-seed 601101
```

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 caffeinate -i .venv/bin/python -u -B -m scripts.final_lr_comparison generate-evaluate \
  --config configs/protocol/final_lr_imdb_a_1e-4.yaml \
  --run-dir exp/protocol-engineering/final-lr-imdb-a-1e-4 \
  --steps 5000 10000 15000 --count 60 --sampling-seed 601101
```

All six lower-LR checkpoint sets are **new generations when manually executed**;
in particular, lower-LR update 5,000 must never inherit the old 0.0005 samples.
The baseline evaluations remain read-only, including WS's inherited A/5,000 set.

The route is fixed to `validation`/`development`, with no test CLI option. Only
training graphs fit BN or root statistics. All weighted outputs remain intact;
topology metrics use the same binary projection as the baselines. Invalid or
incomplete outputs/failure records remain in the artifacts and validity counts;
undefined metrics are not replaced by results on a filtered subset.

You may process `--steps 5000` first, then `--steps 10000 15000`. Existing
output directories refuse overwrite. If a set fails, inspect its failure/partial
records before planning a retry; do not silently replace samples or results.
No generation/evaluation command has been executed during this preparation.

## Saved-record analysis command

After results are available (also handles missing runs/checkpoints):

```sh
.venv/bin/python -B -m scripts.analyze_final_lr \
  --output reports/final-lr-comparison/comparison-01
```

This script runs no models and imports no Torch/decoder/evaluator. It reads the
four run directories, including the old WS inherited evaluation pointer. It
checks matched validation references, metric kernel, sampling seed/root requests,
materialized initial-weight hashes and logged source order. It verifies saved
evaluation/provenance/artifact hashes and the pinned baseline final checkpoints.
Source ordering is compared over the common completed prefix when a new run is
unfinished; missing metrics remain unavailable rather than invented.

Outputs under the new comparison directory:

- `comparison.json`: all saved structural diagnostics, paired checkpoint deltas
  (lower minus baseline), full-history and 5,000-update-block gradient summaries.
- `training-trajectories.csv`: all per-update losses, calibrated validation checks,
  LR, pre/post-clipping norms and timing from the four saved histories.
- `checkpoint-comparison.csv`: node-count frequencies/W1, community distributions,
  degree/clustering PSD MMD², density, clustering/triangles and W1, basic/hierarchy
  validity, connectivity, diversity, binary edges versus weighted mass,
  communities at the cap and unspent internal budgets.
- Numerical failure counts, recorded nonfinite counters and explicit missing/
  undefined metrics; no valid-only metric substitution.
- `learning-comparison`, `structural-comparison`, `gradient-distributions`
  figures (PNG/PDF); median/P95/P99/maximum and spike counts are in JSON.
- `REPORT.md` as a concise saved-record status table; a human scientific synthesis
  should assess stability and fidelity jointly rather than choosing one metric.
- `input-record-hashes.json` for preservation checks.

The analysis uses saved per-graph/node/community/weight records only. It does not
recalculate MMD on new graphs or evaluate another checkpoint. Use a new comparison
directory for a later snapshot; output overwrite is refused. There is one training
seed per dataset and one sampling seed, so no significance or generality claim
is supported. Lower LR may improve stability without fixing the decoder's size/
completion behavior; this is an outcome to measure, not an assumption.

## The 56-node ceiling: fixed for this experiment

Source inspection confirms an **explicit finite per-community generation bound**,
not a NetworkX reconstruction miscount or a hard-coded literal 56:

- `utils/graph_helper.py:647–649` builds `max_num_nodes[level]` as the length of a
  training-node-count bincount, i.e. training maximum plus one. IMDB training
  maximum 55 therefore gives leaf-level limit **56**; WS maximum 30 gives 31.
- `model_higen.py:137` stores that value for a conditional generation level;
  line 230 iterates `range(self.max_num_nodes)`. It applies to each generated
  child partition, not to the sum of leaf nodes in the reconstructed graph.
- `model_higen.py:986–988` handles ordinary weight-budget completion, but the
  outer bounded loop can end before a partition exhausts its allocation.
  Existing collation then assembles the partial partitions. The saved hierarchy
  validator reports budget inconsistencies; this is not silently corrected here.

The previous Phase B records localize the invalid IMDB outputs to underfilled
56-node communities. A cap hit alone need not be invalid: one cap-reaching
community at 15,000 fully spent its budget. The fact that a finite loop exists
is demonstrable; author intent behind every completion edge case is not. The
inspection does **not** demonstrate an unintended counting bug requiring a
patch, nor establish that returning a budget-incomplete hierarchy is desirable.
It is a known bounded-decoding limitation to retain and report while isolating LR.

No cap, edge budget, mode decision, completion rule or output node count is
changed. Do not increase the bound or force outputs to requested root sizes in
this comparison. Whether a different completion policy should be studied later
requires a separate explicit methodological decision.

## Verification performed (preparation only)

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B -m scripts.test_final_lr_comparison
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B -m scripts.final_lr_comparison check \
  --configs configs/protocol/final_lr_ws0_1e-4.yaml configs/protocol/final_lr_imdb_a_1e-4.yaml
```

Nine small checks pass: exact resolved baseline matching; rejection of changed
ordering/model settings; rejection of changed baseline pins/continuation configs;
constant-LR schedule values/restoration with a dummy LR dictionary (no optimizer);
mocked fresh training CLI routing without bootstrap; mocked generation routing
without inherited baseline samples; descriptive statistics/nonfinite reporting;
and mismatched validation-reference rejection. A serialization-only fixture also
checks provenance/hash rejection and underfilled-budget extraction without a
real model or graph artifact. The mocked CLI test prints
`mocked_command_only`; it does not train. Models were forbidden during config
resolution. Checkpoint step lists, 15,000-update limit, no stopping/clipping, seeds
and all controls are verified without initializing a network.

See `unit-checks.log`, `preflight.json`, `preparation-verification.json` and
`historical-before.json`. Existing optional GraphGym-Lightning warnings are
nonfatal during config resolution. No historical code, configs, runs, decoder,
results or reports were edited. No baseline was rerun. No commit/push was made.

New files: the two YAMLs, `scripts/final_lr_comparison.py`,
`scripts/analyze_final_lr.py`, `scripts/test_final_lr_comparison.py`, and this
preparation directory. The entry point reuses the tested corrected training and
inference engines with no likelihood/architecture/completion changes.
