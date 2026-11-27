# Matched HiGen–GRAN ordering study

The preparation and smoke tests are complete. The full comparison covers BFSDC and three fixed-hierarchy all-level permutations, with three training seeds per model and order. The three HiGen BFSDC models and their saved generations are reused and scored with the shared evaluator. An OS version difference does not disqualify these archives. See the [protocol](../../protocol.md) and [diagnostic report](../../reports/2026-11-22-gran-comparison-diagnostics.md).

## Launch from the repository root

```sh
.venv/bin/python -m experiments.gran_comparison.run_study study --check-only --output exp/gran_comparison_study_reuse_20261122
.venv/bin/python -m experiments.gran_comparison.run_study study --output exp/gran_comparison_study_reuse_20261122
```

The first command checks the prepared caches, environment and smoke artifacts. The second scores the three archived HiGen BFSDC runs and trains 21 new models sequentially at 1,000 epochs each. Use the new output path to preserve the stopped attempt under the previous plan. Run other ORCA-based evaluations at a different time because they share a temporary file. Use `--model higen` or `--model gran`, `--order bfsdc` or `--order order_6578` (also `6579` or `6580`), and `--seed 1234` (also `1235` or `1236`) to launch a subset. Use the same output directory for later invocations.

Press Ctrl+C to interrupt. Rerun the command to reuse completed training and evaluation. Unfinished training starts again at epoch 1 in a new attempt directory. An interrupted evaluation reruns using the completed checkpoints. The launcher prints the current log path when each stage begins. From a second terminal, run `tail -F <printed-log-path>` to follow that stage. Use `find exp/gran_comparison_study_reuse_20261122 -name completed.json | wc -l` to count completed models.

## Analyze after all 24 runs finish

```sh
.venv/bin/python -m experiments.gran_comparison.analyze \
  --study exp/gran_comparison_study_reuse_20261122 \
  --output results/gran_comparison \
  --report "reports/$(date +%F)-gran-comparison.md"
```

This verifies saved provenance, checkpoint selection and evaluation audits. It produces per-seed paired results, signed and absolute changes, separate generation variability, and a dated report.

## Rebuild inputs and diagnostics

Use new directories, and pass them as `--inputs` and `--smoke-dir` to the study launcher.

```sh
OMP_NUM_THREADS=1 .venv/bin/python -m experiments.gran_comparison.inputs \
  --output exp/gran_comparison_inputs_rebuilt
OMP_NUM_THREADS=1 .venv/bin/python -m experiments.gran_comparison.run_study study \
  --inputs exp/gran_comparison_inputs_rebuilt \
  --smoke --output exp/gran_comparison_diagnostics_rebuilt
```

## GRAN source and adaptations

The two vendored files come from commit `fc9c04a3f002c55acf892f864c03c6040947bc6b`. The original MIT notice is in [vendor/LICENSE](vendor/LICENSE). The dataset file has one unused wildcard import removed to avoid importing the other repository's `utils` under HiGen's module name. The model uses ordinary tensor indexing at eight attention feature lookups so current and newer PyTorch interpret the index consistently. The local loader supplies one ordered adjacency per graph and uses upstream prefix assembly, collation, loss and sampling. See the [pinned source tree](https://github.com/lrjconan/GRAN/tree/fc9c04a3f002c55acf892f864c03c6040947bc6b).

The custom CPU loop matches graph exposures and batch size with HiGen. GRAN uses its own model, fixed at width 128, three propagation layers, one node per block, stride one and at most eight sampled prefixes per graph. Shared scoring preserves native output vertices, including isolates, and strips loops in both models. The original GRAN runner strips all-zero rows and columns, which would remove sampled isolates. The common conversion is part of this comparison's protocol.
