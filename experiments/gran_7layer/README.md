# Seven-layer GRAN comparison

This follow-up reuses the 12 completed HiGen models and evaluations from `exp/gran_comparison_study_reuse_20261122/`. It trains GRAN with seven GNN layers and width 128, matching the two ENZYMES architecture details reported in the HiGen paper. The same local split, four order conditions, three training seeds, checkpoint candidates and evaluator are used. Other settings remain the local single-order study configuration.

From the repository root, run the 12 GRAN training and evaluation jobs:

```sh
.venv/bin/python -m experiments.gran_7layer.run_study study \
  --output exp/gran_7layer_study_20261124
```

The launcher resumes by model when run again with the same output path. An interrupted training attempt restarts at epoch 1 in a new directory, while a completed training run is reused if evaluation needs a retry. It prints each stage's log path. Do not run other ORCA evaluations concurrently because they share a temporary file.

After all 12 GRAN runs complete, generate the comparison with the saved HiGen results:

```sh
.venv/bin/python -m experiments.gran_7layer.analyze \
  --study exp/gran_7layer_study_20261124 \
  --output results/gran_comparison_7layer \
  --report "reports/$(date +%F)-gran-comparison-7layer.md"
```

The result is a controlled local comparison. The paper used DFS as GRAN's default and does not fully specify its random ordering procedure. Our study uses the shared BFSDC leaf order and fixed-hierarchy permutations.
