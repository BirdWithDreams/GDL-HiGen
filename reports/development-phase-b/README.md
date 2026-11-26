# Phase B — prepared for manual execution only

**No Phase B training, generation or checkpoint evaluation has been launched.**
The actual output directories below have not been created. Bounded checks used
checkpoint serialization/loading in temporary directories and one fresh,
untrained IMDB model for training-only initialization/calibration.

This preparation follows `reports/lr-pilot-phase-a/analysis-01/REPORT.md` and
`reports/numerical-stability-v2/REPORT.md`. Constant LR is provisional: Phase A
favored A on initial learning/overall stability and B on MMD, with neither
producing faithful sizes. Phase B does not resolve that uncertainty by assumption.

## Fixed protocol

| Setting | WS p=0 continuation | IMDB A development |
|---|---|---|
| Config | `configs/protocol/phase_b_ws0.yaml` | `configs/protocol/phase_b_imdb_a.yaml` |
| Run directory | `exp/protocol-engineering/phase-b-ws0-a` | `exp/protocol-engineering/phase-b-imdb-a` |
| Start | Exact Candidate A update 5,000 | Fresh initialization |
| Stop | Total update 15,000 (10,000 new) | Update 15,000 (15,000 new) |
| Model seed | 1101 | 51101 |
| Checkpoints | 5,000 / 10,000 / 15,000 | 5,000 / 10,000 / 15,000 |
| Validation / durable latest frequency | Every 250 updates | Same |
| Generation | 60 graphs/checkpoint; reuse existing A/5,000 set | 60 graphs/checkpoint |
| Sampling seed | 601101, once per set | 601101, once per set |

Both use width 64, two community layers, eight GPS layers, four Transformer
heads, six mixtures, unchanged encodings/dropout, Adam LR **0.0005**, weight decay
0, constant schedule, **no clipping**, SC0/two levels/BFSDC,
`masked-logsumexp-v2`, and `train_only_parent_gps_cumulative_v1`.
The schedule horizon remains 30,000, but **the stage stops at 15,000**. The
30,000-update final research budget is provisional and is not launched or
prepared as an automatic continuation here. Early stopping is disabled.

Source cohorts/splits are the archived 120-graph cohorts, disjoint **84/12/24**.
IMDB uses the standard A cache (SC0 offset 2718), not a new A/B sensitivity study.
Training-only input-width fitting is preserved: 30 for WS, 55 for IMDB. Therefore
the same width-64 architecture materializes 2,012,845 versus 2,014,445 parameters
(the 1,600-parameter projection difference is unchanged from the existing
protocol; exact total capacity is not identical across datasets).

Training/order/target seeds follow the existing seed+1,000,000 / +2,000,000 /
+3,000,000 rules. Validation seed stays 9000001. Calibration seed stays 9100001,
with one full canonical-order training-only pass, batch size 2, dropout disabled,
and frozen cumulative parent GPS BN statistics on a disposable copy. No
validation/test sources fit BN or generation statistics. Sampling starts from
the documented seed at each checkpoint and advances continuously for 60 graphs;
model-dependent RNG consumption means corresponding sample indices are not
necessarily paired identical random draws.

## Explicit WS stage transition

Use **`scripts.development_phase_b`**, not the historical runner or Phase A
entry point. The new command performs a declared import into a new run:

1. Validate the named original `step_00005000.pt` against the **pinned checkpoint
   byte hash**, pinned parent identity hash, and its unchanged Phase A config,
   source/cache/code/environment identity.
2. Require the same resolved model, hierarchy/cache identities, root fitting,
   calibration and numerical policies. Only the stage budget/checkpoint list
   and stage/lineage metadata may differ. A changed LR or source hierarchy is
   not accepted as this continuation.
3. Preserve model tensors, Adam moments and groups, global/dataset RNG, current
   source permutation/cursor, full 5,000-row history, initialization and parameter
   inventories. Scheduler position remains 5,000 and the constant 30,000-update
   horizon/base LR remain unchanged. Only its stage-budget field changes.
4. Publish a new identity, `lineage.json`, resolved/protocol/init records and
   imported `latest.pt` / `step_00005000.pt` atomically into the new directory.
   The old checkpoint's file bytes are never rewritten. Imported checkpoint
   bytes differ because the new stage identity is explicit; scientific state
   is preserved and separately verified.
5. Let the unchanged fixed-update engine restore that **new, valid stage
   identity** normally and begin update **5,001**, with no shape-initialization
   forward or optimizer reset on the imported model.

This is a supported, checked stage migration, not turning off the old identity
check or editing its 5,000-update YAML. The original source checkpoint remains
pinned even if `latest.pt` elsewhere later changes. Temporary bootstrap staging
is outside the parent run and is published only after complete serialization.
An abrupt kill during staging can leave an unreferenced bootstrap temporary
folder; it does not replace the original or partially publish the target run.

## Exact manual commands

Start at the repository root:

```sh
cd '/Users/fatihtekin/Desktop/MAI/Semester 3/Graph Deep Learning/GDL-HiGen'
```

WS continuation (creates the new stage identity/import, then continues):

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 caffeinate -i .venv/bin/python -u -B -m scripts.development_phase_b train \
  --config configs/protocol/phase_b_ws0.yaml \
  --run-dir exp/protocol-engineering/phase-b-ws0-a
```

IMDB A, fresh 15,000-update development run (prefer sequential execution):

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 caffeinate -i .venv/bin/python -u -B -m scripts.development_phase_b train \
  --config configs/protocol/phase_b_imdb_a.yaml \
  --run-dir exp/protocol-engineering/phase-b-imdb-a
```

These training commands do not generate graphs or run structural evaluation.
The WS 5,000 checkpoint exists immediately after import; IMDB's appears only
after its first 5,000 updates. WS history includes its original Phase A prefix.
15,000 total updates are approximately 357.14 epochs (42 updates/full epoch).

### Safe resumption

Ctrl-C requests a durable checkpoint at an update boundary. Resume the existing
new stage using the identical command plus `--resume`:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 caffeinate -i .venv/bin/python -u -B -m scripts.development_phase_b train \
  --config configs/protocol/phase_b_ws0.yaml \
  --run-dir exp/protocol-engineering/phase-b-ws0-a --resume
```

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 caffeinate -i .venv/bin/python -u -B -m scripts.development_phase_b train \
  --config configs/protocol/phase_b_imdb_a.yaml \
  --run-dir exp/protocol-engineering/phase-b-imdb-a --resume
```

Do not reuse the first-start WS command without `--resume`: it refuses an
existing directory instead of importing again. If bootstrap completed but the
process stopped before update 5,001, `--resume` restores the imported update
5,000 snapshot. An abrupt training interruption resumes from the last durable
state and may replay up to 249 unsaved updates; uncommitted CSV tails are rolled
back by the inherited engine. Graceful interruption records `interrupted`, not
successful budget completion. `fixed_update_budget` at 15,000 denotes completion.
Do not change settings, source files, code or environment in a running stage;
identity mismatches are explicit failures. Do not edit these configs to extend
them to 30,000; a later stage needs a separately reviewed continuation contract.

## Validation-only generation and evaluation

Once the relevant checkpoints exist, run:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 caffeinate -i .venv/bin/python -u -B -m scripts.development_phase_b generate-evaluate \
  --config configs/protocol/phase_b_ws0.yaml \
  --run-dir exp/protocol-engineering/phase-b-ws0-a \
  --steps 5000 10000 15000 --count 60 --sampling-seed 601101
```

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 caffeinate -i .venv/bin/python -u -B -m scripts.development_phase_b generate-evaluate \
  --config configs/protocol/phase_b_imdb_a.yaml \
  --run-dir exp/protocol-engineering/phase-b-imdb-a \
  --steps 5000 10000 15000 --count 60 --sampling-seed 601101
```

**WS update 5,000 is reused, not regenerated.** The command verifies the imported
weights against the evaluated parent, validates its original checkpoint/sample/
evaluation bindings, common reference IDs and inference/sampling policies, then
writes an inherited-evaluation pointer plus supplementary community statistics
in the new stage. It does not copy the old metric values into a fabricated new
checkpoint evaluation. The other five checkpoint/condition combinations generate
60 new samples only when you explicitly execute these commands later.

Each new generation uses the unchanged decoder and the same frozen train-only
calibrated inference policy. Root statistics come from training hierarchies only.
The evaluation route is fixed to **validation/development** and exposes no test
switch. Generated sizes are not forced; weighted outputs stay intact. Invalid
or partial generations remain recorded. Undefined topology metrics remain
unavailable rather than silently using a valid-only subset. Community errors
remain recorded and make those size distributions explicitly incomplete.

The primary metrics remain PSD Laplacian-TV degree/clustering MMD² (bandwidth 1,
100 clustering bins, biased V-statistic), with historical kernel outputs stored
separately. Other outputs include graph-size frequencies/W1, density, mean degree,
mean clustering, triangle distributions/W1, connectivity, diversity and basic/
weighted-hierarchy validity. New supplementary records include:

- Per-community node counts, size frequencies and communities-per-graph counts.
- Internal binary edge counts, original weighted internal mass, maximum weights
  and coarse self-loop budgets, without changing either representation.
- Original training and validation community-size distributions/source IDs from
  the pinned caches; no test hierarchy is used for these reference summaries.
- Existing evaluation records retain graph-level binary edges versus weighted
  mass; the comparison script includes both.

Run only available checkpoints, e.g. `--steps 5000`. After completing one,
invoke only the remaining steps. Existing generation directories/inherited
pointers refuse overwrite; inspect failure/partial records before planning any
retry. These commands have **not** been executed during preparation.

## Saved-record comparison (no models)

```sh
.venv/bin/python -B -m scripts.compare_phase_b \
  --runs exp/protocol-engineering/phase-b-ws0-a exp/protocol-engineering/phase-b-imdb-a \
  --output reports/development-phase-b/comparison-01
```

Outputs: `COMPARISON.md`, `comparison.json`, `checkpoints.csv` when records exist.
It reads both ordinary and inherited evaluation locations, checks inherited
metric-file hashes, reports missing/failed generations and never runs a model.
It includes all predefined checkpoints without selecting a best one. WS and
IMDB metrics are dataset-specific diagnostics, not paired causal comparisons;
reference size, density and source structural diversity differ.

## Expected output locations

Under each new run:

- `identity.json`, `protocol.json`, `resolved-config.json`, `initialization.json`;
  WS additionally has `lineage.json`.
- `history.csv`, `numerics-through-*.json`, completion/failure records.
- `checkpoints/latest.pt`, `final.pt`, `step_00005000.pt`,
  `step_00010000.pt`, `step_00015000.pt`.
- `generation-step-000XXXXX/` for each newly generated set: original
  `generated.pickle.xz`, sampling/provenance records, derived inference BN
  buffers, `validation-evaluation/metrics.json`, `community-diagnostics.json`.
- WS baseline: `inherited-evaluations/step_00005000.json` and
  `communities_00005000.json`, referencing the original A metrics/graphs.
- `community-references.json`: pinned training/validation community sizes.

## Checks actually performed

**Nine bounded unit/integration tests passed**, without optimizer updates:

1. Matched WS/IMDB resolved architecture/protocol contracts and stage limits.
2. Actual parent checkpoint contract migration preserves all scientific state;
   weights and full Adam state load into a fresh WS model **without a forward**;
   scheduler resumes at update 5,001 and sampler cursor/permutation are retained.
3. Temporary-directory atomic import/serialization roundtrip and refusal to
   overwrite, with parent bytes unchanged.
4. Changed parent hashes/scientific settings rejected.
5. Scoped generation checkpoint-list extension restores Phase A globals even
   on exception; no generation is invoked by this test.
6. Tiny hand-specified graph fixture verifies weighted/binary community statistics
   and explicit error retention.
7. Community reference routing opens train/dev fixture files only, never test.
8. Saved-record comparison handles missing runs and rejects test references.
9. Actual inherited A/5,000 provenance and imported-weight binding are verified
   in a temporary stage; community diagnostics are stubbed, so no new sample
   statistics, generation or checkpoint evaluation is run by this test.

**IMDB compatibility check passed:** all 84 training and 12 validation cached
target sets collate. Training graph sizes are 12–55; validation 12–58. Coarse
sizes are 2–7 / 2–8, and community sizes 1–27 / 1–19. A fresh untrained model
made **one training-only shape-initialization forward plus 42 training-only
calibration forwards**. All **40** selected parent GPS BN modules were exercised,
with at least **four effective observations** per call; no BN singleton failure,
new lazy materialization, parameter mutation or RNG contamination occurred.
The original model and RNG remain unchanged after calibration; no validation
model forward or checkpoint evaluation was performed. This verifies shape/state
compatibility on the fixed bank, not future trained-checkpoint numerical stability.
Cumulative BN estimates remain equal-batch averages, not exact pooled moments.

Reproduction checks (do not start training):

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B -m scripts.test_development_phase_b
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B -m scripts.development_phase_b check \
  --configs configs/protocol/phase_b_ws0.yaml configs/protocol/phase_b_imdb_a.yaml
```

`reports/development-phase-b/check_imdb.py` is the isolated fresh-model check;
its completed outputs refuse overwrite. Existing GraphGym optional-Lightning
and PyTorch indexing/meshgrid warnings persist. No numerical failure occurred.
See `unit-tests.log`, `preflight.json`, `imdb-integration.json`, and
`preparation-verification.json` for exact evidence and hashes.

New source files: `scripts/development_phase_b.py`, `scripts/phase_b_records.py`,
`scripts/compare_phase_b.py`, `scripts/test_development_phase_b.py`, plus the two
new YAMLs. Historical runners, decoder, likelihood, BN policy, datasets, old
configs, checkpoints, results and reports were not edited. Original artifact
integrity is checked against `historical-before.json`. No commit or push was made.
