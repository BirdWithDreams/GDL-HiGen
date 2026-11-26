# Phase B saved-record research analysis

Read [REPORT.md](REPORT.md). The recommendation is to reconsider long constant
LR 0.0005, not freeze 30,000 updates yet, and postpone the main experiment launch
until a bounded stability/completion follow-up is reviewed.

Both runs completed 15,000 updates. All six saved evaluations are available;
WS/5,000 is correctly inherited from Phase A. No training, generation, model
forward or new checkpoint evaluation occurred. Six existing checkpoints and six
saved inference-BN buffer files were deserialized solely for tensor inspection.
No model/decoder/evaluator is imported or called by the analysis scripts.

Outputs:

- `results.json`: complete full-precision summaries and distribution frequencies.
- `generation-table.md`, `generation-summary.csv`: all six structural results.
- `training-blocks.csv`, `validation-history.csv`: complete validation history
  and three 5,000-update training/gradient blocks.
- `gradient-spikes-over-1000.csv`, `checkpoint-optimizer.csv`: exact extreme
  events and finite Adam-state/step-counter evidence.
- `community-records.csv`, `per-graph-saved-statistics.csv`: saved sample details,
  including root requests and all weighted hierarchy failures. No samples dropped.
- `bn-buffer-diagnostics.json`, `bn-mode-differences.json`: saved calibration
  statistics and recorded validation-mode differences; no new forwards.
- `cost-projections.csv`: logged-compute and artifact-elapsed estimates, with
  limitations described in the report.
- `inputs-sha256.json`, `verification.json`, `supplement-verification.json`,
  `final-verification.json`: input preservation and execution boundaries.

Seven PNG/PDF figure pairs show learning dynamics, gradient block distributions,
MMD/node-W1 trajectories, generated/reference means, complete graph/community-size
CDFs, weight/validity trends, and recorded BN validation modes. WS size CDFs
coincide at every checkpoint; coincident curves are intentional.

Reproduction order from the repository root:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B reports/development-phase-b/analysis-01/analyze.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B reports/development-phase-b/analysis-01/supplement.py
```

Existing outputs refuse overwrite. Copy the scripts/report to a new sibling
analysis directory before reproducing, and use that path in the commands.
Neither script creates experimental runs or uses held-out test metrics.
