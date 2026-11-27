# Seven-layer GRAN DFS baseline

The comparison trains three GRAN models using DFS order, one each for training seeds 1234, 1235 and 1236. It uses the completed seven-layer architecture and same topology-grouped ENZYMES split. Each component starts at its highest-degree node, with equal-degree ties and DFS neighbor traversal resolved by the original BFSDC leaf index. The resulting traversal was checked against the vendored GRAN loader's DFS on all 562 cached graphs.

From the repository root:

```sh
.venv/bin/python -m experiments.gran_dfs.run_study study \
  --output exp/gran_dfs_study_20261125
```

The command trains each model for 1,000 epochs and evaluates checkpoints 400, 600, 800 and 1000 using the same validation rule and generation seeds as the seven-layer study. It uses the shared structural MMD evaluator. Logs and checkpoints are saved in the study directory. Rerun the same command after interruption. Completed training is reused, unfinished training starts in a new attempt directory at epoch 1, and incomplete evaluations are retried. Avoid running another ORCA-based evaluation at the same time.

After all three are complete, produce the local DFS-versus-existing-permutations comparison:

```sh
.venv/bin/python -m experiments.analyze_gran_dfs \
  --study exp/gran_dfs_study_20261125 \
  --output results/gran_dfs_comparison \
  --report "reports/$(date +%F)-gran-dfs-comparison.md"
```

The existing GRAN permuted orders keep HiGen's communities contiguous. This study does not train new unrestricted-random GRAN models. Its DFS baseline choice was made after the earlier results were observed, so the comparison is exploratory. The paper does not fully specify the random-order implementation or the Table 12 checkpoint selection.
