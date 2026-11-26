# Phase A saved-record analysis

Start with [REPORT.md](REPORT.md). Overall selection is inconclusive; A is the
provisional simpler default, while B is better on both saved MMD metrics.

All six evaluations are present. No model was loaded or executed. There was no
new training, graph generation or checkpoint evaluation. Input integrity checks
cover 59 unchanged files, including the existing comparison and saved checkpoint,
generation and metrics artifacts.

Key outputs:

- `training-table.md`, `generation-table.md`: concise numeric tables.
- `gradient-summary.csv`, `gradient-spike-events.csv`: full-history percentiles
  and exact spike events.
- `validation-history.csv`: all 20 checks per candidate, calibrated and ordinary
  BN diagnostic losses kept separate.
- `training-windows.csv`, `block-training-summary.csv`: rolling and phase summaries.
- `generation-summary.csv`, `paired-checkpoint-deltas.csv`: all checkpoints and
  B-minus-A contrasts.
- `per-graph-saved-statistics.csv`, `size-stratified-generation.csv`,
  `saved-weight-diagnostics.csv`: original recorded sample statistics, including
  the final 10/50-node B output regimes and preserved weighted edge mass.
- `results.json`, `supplement.json`: full precision and distribution summaries.
- `inputs-sha256.json`, `verification.json`, `final-verification.json`: integrity
  and execution boundaries.

Seven scientific figure sets are supplied as PNG and PDF: training dynamics,
gradient distributions, rolling training loss, structural MMD, generated
summaries/reference lines, generated distributions, and final size–clustering
coupling. The rolling-loss figure intentionally zooms vertically; the main
training-dynamics figure shows the full range. Histogram plots use graph mean
clustering; MMD uses per-graph histograms of node clustering coefficients.

Reproduction order from the repository root:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B reports/lr-pilot-phase-a/analysis-01/analyze.py
.venv/bin/python -B reports/lr-pilot-phase-a/analysis-01/supplement.py
.venv/bin/python -B reports/lr-pilot-phase-a/analysis-01/finalize.py
```

Completed output directories refuse overwrite. For a new reproduction, copy the
scripts and report into a new sibling analysis directory first; use those paths
in the commands. No model/evaluator import is used. `finalize.py` performs the
same saved-record delta/integrity calculation used in the final analysis.
No training, generation, evaluation or Phase B command is required for this
analysis; do not rerun completed generation commands.
