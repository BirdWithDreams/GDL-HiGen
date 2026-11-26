# Corrected HiGen LR pilot — Phase A, prepared only

Prepared on branch `new-datasets`. **No Phase A training, graph generation or
scientific evaluation has been executed. Phase B is not started.** Only small
configuration/scheduler/record-reader unit checks were run; they construct no
HiGen model and perform no optimizer updates.

Use the new `scripts.lr_pilot_phase_a` entry point. It reuses the corrected
likelihood, training-only parent GPS BN calibration, original decoder and
fixed-update engine. Historical runner/config/source files remain unchanged.
**Do not use `scripts.protocol_training` or `scripts.protocol_calibrated` directly
for these pilot configs:** their unextended scheduler couples cosine horizon to
stage budget, which would incorrectly end cosine decay at update 5,000.

## Fixed design

| Setting | Candidate A | Candidate B |
|---|---|---|
| Configuration | `configs/protocol/lr_phase_a_ws0_a.yaml` | `configs/protocol/lr_phase_a_ws0_b.yaml` |
| Optimizer | Adam, weight decay 0 | Same |
| LR | Constant 0.0005 | Peak 0.0005, 250-update linear warmup, cosine to 0.00005 at update 30,000 |
| Phase A optimizer updates | 5,000 | 5,000 |
| Schedule horizon | 30,000 (irrelevant to constant LR) | 30,000 |
| Checkpoint steps | 1,000 / 2,500 / 5,000 | Same |
| Validation frequency | Every 250 optimizer updates | Same |
| Durable latest checkpoint | Every 250 updates, designated steps and graceful interruption | Same |
| Gradient clipping | Disabled | Disabled |

The short warmup was unspecified numerically; **250 updates** is the explicit
preparation choice (5% of Phase A; 0.83% of the full schedule horizon), not a
setting selected from results. The shared 250-update validation/checkpoint
cadence is a documented pilot choice to bound training-only calibration overhead.
All other model, optimizer, source-cohort, seed, target-sampling and evaluation
settings match between candidates. Existing historical settings are not edited.

Both use width-64 HiGen, seed **1101**, archived WS p=0 training/development/test
sources (84/12/24), SC0/two levels, BFSDC, six mixtures, the existing encodings,
backbone and dropout. Likelihood is `masked-logsumexp-v2`; inference policy is
`train_only_parent_gps_cumulative_v1`. Calibration uses the same 84 training
hierarchies, canonical cache order, batch size 2 and seed **9100001**, on a
copy. Validation uses fixed targets at seed **9000001**, with dropout disabled
and frozen training-derived BN buffers. Training/order/target RNG seeds remain
1001101 / 2001101 / 3001101.

There are 42 optimizer updates per full epoch, so 5,000 updates are approximately
119.05 epochs. The engine stops mid-epoch at exactly 5,000; early stopping is off.
The 30,000-update schedule horizon is not permission to train past that boundary.

For one-indexed update k and warmup W=250, candidate B uses:

```
k <= W: LR(k) = 0.0005 * k/W
k > W:  LR(k) = 0.00005 + 0.00045/2 *
                    (1 + cos(pi * (k-W)/(30000-W)))
```

| Update | A | B |
|---:|---:|---:|
| 1 | 0.0005000000 | 0.0000020000 |
| 250 | 0.0005000000 | 0.0005000000 |
| 1,000 | 0.0005000000 | 0.0004992947 |
| 2,500 | 0.0005000000 | 0.0004936788 |
| 5,000 — stop | 0.0005000000 | 0.0004722834 |
| 30,000 — formula check only | 0.0005000000 | 0.0000500000 |

Thus Phase A mainly contrasts warmup plus mild early decay against constant LR;
it does not examine the full low-LR portion of candidate B. The complete formulas
and horizon are checkpointed. No Phase B command is provided or executed.

## Manual terminal commands

Start from the repository root:

```sh
cd '/Users/fatihtekin/Desktop/MAI/Semester 3/Graph Deep Learning/GDL-HiGen'
```

Train candidate A:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 caffeinate -i .venv/bin/python -u -B -m scripts.lr_pilot_phase_a train \
  --config configs/protocol/lr_phase_a_ws0_a.yaml \
  --run-dir exp/protocol-engineering/lr-phase-a-ws0-a
```

Train candidate B separately, preferably after A finishes:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 caffeinate -i .venv/bin/python -u -B -m scripts.lr_pilot_phase_a train \
  --config configs/protocol/lr_phase_a_ws0_b.yaml \
  --run-dir exp/protocol-engineering/lr-phase-a-ws0-b
```

Neither training command generates graphs or launches structural evaluation.
Validation losses are teacher-forced development losses, not held-out tests.

## Safe interruption and resume

Ctrl-C requests a checkpoint at a safe update boundary. Resume using the same
config, code, environment and run directory, with `--resume`:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 caffeinate -i .venv/bin/python -u -B -m scripts.lr_pilot_phase_a train \
  --config configs/protocol/lr_phase_a_ws0_a.yaml \
  --run-dir exp/protocol-engineering/lr-phase-a-ws0-a --resume
```

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 caffeinate -i .venv/bin/python -u -B -m scripts.lr_pilot_phase_a train \
  --config configs/protocol/lr_phase_a_ws0_b.yaml \
  --run-dir exp/protocol-engineering/lr-phase-a-ws0-b --resume
```

Model, optimizer, scheduler/horizon position, global/dataset RNG, source permutation
and cursor restore from `checkpoints/latest.pt`. Graceful interruption preserves
the completed update; abrupt interruption can replay up to 249 unsaved updates.
The inherited engine rolls back uncommitted CSV rows to the durable checkpoint.
There is no patience state to reset. Designated checkpoint aliases are preserved.
After interruption, `final.pt`/`completion.json` may record `interrupted`; only
`fixed_update_budget` at step 5,000 means Phase A finished.

Do not change a config, schedule horizon, budget, source cache or code to resume;
the identity check rejects such changes. In particular, changing the budget to
30,000 is not a supported Phase B continuation. That requires a separately
reviewed continuation protocol later. Never delete old artifacts to bypass an
identity mismatch.

## Manual generation and validation-only evaluation

After the relevant checkpoints exist, generate **60 graphs per checkpoint** and
perform development evaluation for candidate A:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 caffeinate -i .venv/bin/python -u -B -m scripts.lr_pilot_phase_a generate-evaluate \
  --config configs/protocol/lr_phase_a_ws0_a.yaml \
  --run-dir exp/protocol-engineering/lr-phase-a-ws0-a \
  --steps 1000 2500 5000 --count 60 --sampling-seed 601101
```

For candidate B:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 caffeinate -i .venv/bin/python -u -B -m scripts.lr_pilot_phase_a generate-evaluate \
  --config configs/protocol/lr_phase_a_ws0_b.yaml \
  --run-dir exp/protocol-engineering/lr-phase-a-ws0-b \
  --steps 1000 2500 5000 --count 60 --sampling-seed 601101
```

These commands are **prepared, not executed**. They use all three predefined
checkpoints, not a retrospectively chosen best one. To process only an available
checkpoint, use e.g. `--steps 1000`. The command processes checkpoints sequentially
and refuses an existing generation directory; after completing 1,000, invoke
`--steps 2500 5000` rather than regenerating it. A failure preserves partial
samples and a failure record; inspect it before planning a retry.

The same fixed starting sampling seed is used across candidates and checkpoints.
Within a 60-sample set it is set once: the RNG advances continuously and is never
reset per graph. Different decoder paths may consume different amounts of RNG,
so this does not guarantee identical random draws for corresponding graph indices.
Root statistics and calibration use training sources only. Size is not forced,
weighted outputs remain intact, invalid samples are retained, and affected metrics
become unavailable rather than silently using a valid-only subset.

References are hard-coded to `validation` / `development`; no CLI test route is
exposed. Metrics retain the PSD Laplacian-TV MMD² (bandwidth 1; clustering bins
100; biased V-statistic), separately named historical kernel outputs, node-count
W1, density, mean degree/clustering, triangle diagnostics, connectivity, diversity
and basic/weighted-hierarchy validity. WS p=0 references have identical ring-lattice
topology, so 12 reference IDs do not represent 12 distinct structures.

## Expected outputs

Each run directory contains:

- `history.csv`: per-update training loss, calibrated validation loss when due,
  LR, pre/post-clipping gradient norms and timing.
- `identity.json`, `protocol.json`, `resolved-config.json`, `initialization.json`.
- `checkpoints/latest.pt`, `final.pt`, `step_00001000.pt`,
  `step_00002500.pt`, `step_00005000.pt`, and completion/failure records.
- `numerics-through-*.json`: ordinary-versus-calibrated validation diagnostics
  per invocation; checkpointed history is the durable calibrated-loss record.
- `generation-step-00001000/`, `generation-step-00002500/`,
  `generation-step-00005000/`, each with original `generated.pickle.xz`,
  `sampling.json`, derived inference BN buffers, provenance and
  `validation-evaluation/metrics.json`.

Compare saved records only (works with incomplete runs and missing evaluations):

```sh
.venv/bin/python -B -m scripts.compare_lr_phase_a \
  --runs exp/protocol-engineering/lr-phase-a-ws0-a exp/protocol-engineering/lr-phase-a-ws0-b \
  --output reports/lr-pilot-phase-a/comparison-01
```

Outputs: `COMPARISON.md`, `comparison.json`, and `checkpoints.csv` (when histories
exist). The script imports no model/Torch, runs no evaluation, leaves missing
metrics missing, reports failures, and checks that paired structural results use
the same validation source IDs. Use a new comparison directory for later snapshots.
One seed is exploratory evidence; do not infer generality, convergence or choose
hyperparameters against the previously inspected held-out test results.

## Checks performed

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B -m scripts.test_lr_phase_a
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B -m scripts.lr_pilot_phase_a check \
  --configs configs/protocol/lr_phase_a_ws0_a.yaml configs/protocol/lr_phase_a_ws0_b.yaml
```

Seven unit checks passed: analytical LR values and independent horizon;
scheduler restoration and changed-budget rejection; scoped engine restoration
on exception; matching resolved configs with model construction prohibited;
generation-contract rejection; missing-run handling; and saved-record
validation/test routing. Checkpoint names/validation cadence are verified in
resolved settings; actual fixed-step training and full model resume were already
verified in the corrected engineering smoke test. No pilot training is needed
or executed to prepare this stage. Existing GraphGym optional-Lightning warnings
remain nonfatal during config inspection.

See `unit-checks.log`, `preflight.json`, and `preparation-verification.json`.
New implementation files are `scripts/lr_pilot_phase_a.py`,
`scripts/compare_lr_phase_a.py`, `scripts/test_lr_phase_a.py`, and the two configs.
The only execution-time extension to training is the scoped scheduler class;
its horizon and stage budget are both checkpointed. The new 60-sample entry point
reuses the corrected inference policy and unchanged decoder/evaluator. It does
not alter the existing three-sample engineering command.
