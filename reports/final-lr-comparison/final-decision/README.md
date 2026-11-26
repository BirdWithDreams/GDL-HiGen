# Final HiGen configuration decision

Read [REPORT.md](REPORT.md). The final recommendation is **constant Adam LR
0.0001, 15,000 fixed optimizer updates**, with no further LR search. Freeze this
common bounded protocol for the main comparative experiments, while retaining
all size/completion failures as measured outcomes. This is not a claim that
15,000 optimizes fidelity or that the model has converged.

The report covers four completed runs, twelve existing checkpoint evaluations
and 720 retained samples. It explicitly preserves the unfavorable IMDB validity/
triangle findings and the better early higher-LR checkpoint; no favorable-only
checkpoint or graph subset is substituted.

- `decision.json`: machine-readable recommendation; not an executable main-run config.
- `training-summary.csv`, `training-blocks.csv`, `validation-history.csv`: full
  gradient percentile/spike comparisons and objective trajectories.
- `primary-table.md`, `generation-summary.csv`, `paired-checkpoint-deltas.csv`:
  all twelve structural results and lower-minus-baseline deltas.
- `saved-per-graph-statistics.csv`, `saved-community-records.csv`: complete saved
  sample distributions, including hierarchy-invalid outputs and budget deficits.
- `results.json`: full precision, exact node/community frequencies and controls.
- `inputs-sha256.json`, `verification.json`, `final-verification.json`: input
  integrity and zero model/training/generation/evaluation execution.

Five PNG/PDF figure pairs: learning comparison, gradient distributions, structural
comparison (three reused unchanged from comparison-01), plus final size/community
CDFs and secondary-quality/weighted-budget comparisons derived from saved records.

Reproduction from the repository root, into a copied new sibling directory
(completed outputs refuse overwrite):

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B reports/final-lr-comparison/final-decision/analyze.py
```

The analysis imports no model, Torch, decoder or evaluator. It reads existing
scalar records and hashes archived files; it never evaluates another checkpoint.
Plots were visually inspected. No architecture, decoder, metric, configuration,
historical result, commit or push was changed; main experiments remain unlaunched.
