# Phase 1: evaluation methodology audit

Start with [REPORT.md](REPORT.md) for findings and [METHODOLOGY.md](METHODOLOGY.md) for metric definitions, baseline construction and scientific controls.

**Canonical complete output: [`results-v2/`](results-v2/).** It contains 115 existing model-checkpoint evaluations, 50 random-baseline replicates, and 200 real-real calibration comparisons. No HiGen training, generation, checkpoint edits, source edits or decoder changes occurred. All new writes are inside this audit directory.

## Important finding

The historical Gaussian **squared-TV** kernel is not positive semidefinite in general. All historical numbers reproduce, but their name “MMD²” does not guarantee a nonnegative squared distance. The audit supplies a graph-realizable negative counterexample, negative scores in actual real-real comparisons, and Gram-matrix diagnostics. Historical numbers are preserved without clipping or replacement. Read this caveat before using the comparison plots as a leaderboard.

## Reproduce

From the repository root, using the existing CPU environment:

```sh
.venv/bin/python -B reports/evaluation-audit/audit.py --mode inventory
.venv/bin/python -B reports/evaluation-audit/audit.py --mode smoke

# Choose a NEW output directory; completed or partial runs are never overwritten.
AUDIT_OUT=reports/evaluation-audit/results-reproduction
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -u -B reports/evaluation-audit/audit.py --mode run --output "$AUDIT_OUT"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -u -B reports/evaluation-audit/kernel_audit.py --results "$AUDIT_OUT"
.venv/bin/python -B reports/evaluation-audit/report.py --results "$AUDIT_OUT"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B reports/evaluation-audit/verify.py --results "$AUDIT_OUT"
```

`--mode run` generates **only explicitly labeled random-graph calibration baselines**, never HiGen graphs. It reads the existing weighted outputs. Baselines are fitted only from the 84 training sources. Inventory exits before analysis if a required graph/checkpoint/metadata file is absent. It never attempts regeneration.

The installed python-igraph provides exact BLISS canonical labeling; no packages were installed. Version records are in `results-v2/protocol.json`. Existing pickle artifacts are trusted local research files and should not be replaced with untrusted downloads.

## Source and result navigation

| File | Contents |
|---|---|
| `availability.json` | Required-file availability and fixed inclusion list |
| `smoke.json` | Isolated metric, validity, switching and isomorphism smoke checks |
| `results-v2/protocol.json` | Predefined counts, seeds, metric settings and environment |
| `results-v2/inventory.json` | All analyzed graph/checkpoint/metric/sampling paths |
| `results-v2/sources.json` | Exact 84/12/24 positions and source IDs; cache verification, source properties and cross-split structural overlap |
| `results-v2/higen-per-run.csv` | All 115 per-checkpoint scalar, MMD, validity and diversity summaries |
| `results-v2/runs.jsonl` | Per-run details including every per-sample hierarchy failure and original-metric reproduction |
| `results-v2/baseline-per-seed.csv` | Five seeds × two methods × five datasets |
| `results-v2/baselines/` | All 3,000 new random baseline graphs, fit-source IDs, seeds and switching diagnostics |
| `results-v2/real-real-per-resample.csv` | 20 disjoint-training and 20 training-versus-test comparisons per dataset |
| `results-v2/calibration/` | Exact resample positions and per-comparison graph statistics |
| `results-v2/comparison.md` | HiGen/baseline/calibration mean ± sample SD table |
| `results-v2/scalar-comparison.md` | Mean size/density/degree/clustering/triangles and W1 discrepancies, including IMDB swaps |
| `results-v2/source-comparison.md` | Source sizes, distinct topologies and test/train structural overlap |
| `results-v2/summary.json`, `summary.csv` | Machine-readable aggregate tables |
| `results-v2/historical-weight-diagnostics.csv` | Positive-edge counts versus weighted mass; original weights are retained |
| `results-v2/kernel-counterexample.json` | Explicit graph-realizable negative biased-MMD example |
| `results-v2/kernel-gram-diagnostics.csv`, `kernel-summary.json` | Definiteness checks on 740 kernel matrices and actual negative real-real scores |
| `results-v2/integrity.json`, `kernel-integrity.json`, `verification.json` | Input hashes, unchanged-input checks, exact baseline replay and script hashes |
| `results-v2/plots/` | Calibrated scores, empirical distributions, size diagnostics, all extended trajectories and kernel definiteness |
| `commands.json` | Executed pipeline commands, outcomes and implementation issues |

## Preserved development attempts

`results/` is an incomplete initial attempt: its new analysis script mistakenly treated one cached `HG` object as a list of hierarchy objects. The loader was corrected to use the actual archived representation. `results-v1/` is a second incomplete attempt, interrupted during a slow NetworkX exact-isomorphism comparison. The final run uses exact BLISS canonical labeling and finished without skipping samples. Neither directory is included in summaries. They are retained as audit history, not experimental results.

The first igraph import emitted a nonfatal fontconfig cache warning. Matplotlib's writable cache is inside this directory; all delivered plots rendered successfully. Historical metric helper incompatibilities (such as deprecated `np.float`) were identified but not modified.
