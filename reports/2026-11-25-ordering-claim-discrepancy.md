# Why the local HiGen–GRAN ordering result differs from the paper

## Finding and scope

The evidence does not identify a single cause. It identifies differences in the experimental question, data, ordering and generator, plus strong dependence on one HiGen BFSDC training seed. No isolated intervention has established which difference causes the observed result.

The local study compares 12 HiGen and 12 seven-layer GRAN models on the topology-grouped 562-graph ENZYMES cache. Split seed 1234 gives 360 training, 89 validation and 113 test graphs. Each model uses BFSDC and three fixed-hierarchy all-level orderings, seeds 6578–6580. Training seeds are 1234–1236. Three generation seeds, 1234–1236, are replicates from each trained model. Checkpoints 400, 600, 800 and 1000 were selected per model by minimum mean validation MMD across degree, clustering, orbit and spectral metrics and generation replicates. Selected test scores use gaussian_tv and 112 graphs per generation seed. [Full study report](2026-11-25-gran-comparison-7layer.md).

The predeclared statistic is the absolute change in a model's test MMD from its own BFSDC model, averaged over matched training and ordering seed cells. The paired HiGen-minus-GRAN difference for orbit is +0.014141, with a descriptive crossed-bootstrap range of +0.005088 to +0.027812. The 0.005 MMD margin classifies orbit as lower sensitivity for GRAN. The lower endpoint is just 0.000088 above the margin. Degree, clustering and spectral are inconclusive under the same rule. The ranges resample only three training and three ordering seeds. The paper's claim is not reproduced by this local experiment; the evidence does not establish what would happen under the paper's exact setup.

## 1. The measurement changes the conclusion

| Metric | HiGen mean signed Δ | GRAN mean signed Δ | HiGen mean absolute Δ | GRAN mean absolute Δ |
| --- | ---: | ---: | ---: | ---: |
| Degree | -0.020327 | +0.002337 | 0.022130 | 0.002450 |
| Clustering | -0.008222 | +0.002377 | 0.009701 | 0.002377 |
| Orbit | -0.012382 | -0.004798 | 0.019576 | 0.005435 |
| Spectral | -0.004651 | +0.005701 | 0.007413 | 0.005701 |

Signed Δ is permuted minus BFSDC test MMD after averaging three generation replicates for each trained model. Negative values indicate improvement. The table then averages the nine training-seed and ordering-seed cells, each reusing one of three BFSDC models. The local protocol treats an improvement and deterioration of the same size as equally sensitive. HiGen's average shift can therefore be larger even while its scores improve. For degree, clustering and spectral, the directions of the local average shifts are consistent with the paper's qualitative narrative of HiGen improving or changing little while GRAN degrades, though the sizes and baseline scores differ. Orbit improves on average for both. The paper's Table 12 reports scores rather than this absolute-shift bootstrap statistic.

## 2. The baseline and perturbation differ

The paper's Appendix E.2 reports BFS ordering within HiGen communities and says baseline GRAN used DFS. It labels π1 as default and π2 as random. Table 12 also contains separate unlabeled baseline rows and describes π3 using the same symbol rather than a definition. It does not fully specify random permutation sampling, seed roles, whether partitions change or which checkpoints yielded the values. These ambiguities limit a precise reconstruction. The ordering caption and table were checked visually in the local paper, page 24. [Published paper](https://proceedings.iclr.cc/paper_files/paper/2024/file/a4b6ad6b48850c0c331d1259fc66a69c-Paper-Conference.pdf).

The local baseline gives both models HiGen's BFSDC-derived flat leaf sequence. Each perturbation keeps communities contiguous and composes a block-order permutation with within-community permutations. GRAN sees this flat order. HiGen also sees the permuted parent order and its community-conditioned objectives. Identity draws are replaced with rotations for non-singleton blocks and communities. The order distribution differs from an unrestricted uniform shuffle, and no evidence establishes it as the paper's random-order method. Matching flat orders controls one aspect of the comparison but changes GRAN's baseline from DFS.

Directly counted from all 360 training graphs:

| Training order | Flat noninitial nodes with no earlier neighbor | Within-community noninitial nodes with no earlier neighbor |
| --- | ---: | ---: |
| BFSDC | 507 / 11,483 (4.4%) | 0 / 10,184 (0.0%) |
| Seed 6578 | 1,859 / 11,483 (16.2%) | 1,308 / 10,184 (12.8%) |
| Seed 6579 | 1,830 / 11,483 (15.9%) | 1,310 / 10,184 (12.9%) |
| Seed 6580 | 1,849 / 11,483 (16.1%) | 1,301 / 10,184 (12.8%) |

These are teacher-forced training targets, not generated graph connectivity. Each graph contributes multiple nodes, and counts are not independent model replicates. The mean per-graph normalized pairwise inversion fractions of the three flat permutations relative to BFSDC were 0.5075, 0.5130 and 0.5190. These describe displacement under our mappings and do not establish equivalence to unrestricted uniform permutations.

## 3. Weak HiGen baseline and limited independent models

For BFSDC degree MMD the three HiGen model means are 0.081536, 0.038822 and 0.031853 for training seeds 1234–1236. The corresponding seven-layer GRAN values are 0.002062, 0.004577 and 0.004055. HiGen's seed-1234 baseline is much worse than its other two trained models. The differences in absolute shifts, averaged over the three ordering seeds, are +0.048773, +0.007323 and +0.002945 by training seed. The first seed contributes most of the +0.019680 overall degree difference.

As a descriptive sensitivity check only, averaging the other two seed-row means gives +0.005134 for degree and +0.008113 for orbit. These are not replacement estimates. Excluding an unfavorable seed after inspecting test results is not justified, and two seeds are inadequate for inference. Seed 1234 remains in every primary table. The baseline difference can magnify a shift and may contribute to the discrepancy, but the cause of that model's score is unknown. Matching numeric seed labels across model types does not force equal random draws.

## 4. Generator and graph-size differences are measurable

The local study disables HiGen's connected-prefix constraint for all arms because reordered communities have zero-edge prefixes. The original local ENZYMES config uses is_connected_graph: true. The paper describes a connectivity constraint for connected graph experiments, but does not establish the exact flag or code version used for every Table 12 run. The choice also changes generation support. Every train, validation and test graph in the local split is connected.

A read-only analysis of the 72 saved selected-checkpoint sample batches (two models × four orders × three trained models × three generation seeds, 112 graphs per batch) found:

| Model and order | Mean nodes | Mean edges | Disconnected graphs | Graphs with isolated nodes |
| --- | ---: | ---: | ---: | ---: |
| HiGen BFSDC | 38.74 | 67.03 | 202 / 1,008 | 0 / 1,008 |
| HiGen 6578 | 38.02 | 68.09 | 582 / 1,008 | 0 / 1,008 |
| HiGen 6579 | 37.97 | 67.95 | 546 / 1,008 | 0 / 1,008 |
| HiGen 6580 | 38.94 | 67.95 | 636 / 1,008 | 0 / 1,008 |
| GRAN BFSDC | 34.49 | 68.18 | 235 / 1,008 | 52 / 1,008 |
| GRAN 6578 | 34.49 | 67.66 | 604 / 1,008 | 202 / 1,008 |
| GRAN 6579 | 34.49 | 69.25 | 560 / 1,008 | 184 / 1,008 |
| GRAN 6580 | 34.49 | 67.68 | 615 / 1,008 | 212 / 1,008 |

The local test reference mean is 32.69 nodes and 62.27 edges, with zero disconnected graphs. Training graphs are connected and average 32.90 nodes. The 1,008 values in each row pool three independently trained models with three generation seeds and 112 samples per model/seed. They characterize the saved sample sets; they are not 1,008 independent trained models.

Both model families show more disconnected selected samples for reordered arms. HiGen removes isolated nodes during generation, while the local GRAN adapter retains sampled vertices, including isolates. The shared evaluator strips self-loops and otherwise retains vertices. The original GRAN runner removes all-zero rows and columns, corresponding to removal of isolated nodes. This can change structural metrics and paper comparability. HiGen's root statistics draw training graph node and edge budgets jointly, but the generated leaf size can differ from the root count; GRAN draws graph size from the empirical training distribution. HiGen's mean node count exceeds the test reference mean by about 5.3–6.2 nodes, versus about 1.8 for GRAN. These are observed differences, not evidence that a particular mechanism caused an MMD change.

The exploratory HiGen NumEdges_None generator also has characterized strict-exceedance, row-overshoot and cap behavior. Earlier traces found budget overruns and some cap exhaustion on a different legacy split using one model per arm. Those traces establish possible implementation behavior, not its rate in these 24 models or its contribution to their scores. See reports/2026-11-16-normal-generation-cap-traces.md and reports/2026-11-16-stopping-semantics-review.md.

## 5. Data, model and evaluation differ

The paper reports 587 ENZYMES graphs, while the original supplied local data contains 562. The local 360/89/113 split additionally groups isomorphic leaf topologies before assignment; it has zero cross-split topology matches under the recorded attribute-agnostic audit. The paper reports a random 80/20 split with 20% of training held out for validation, without establishing the exact memberships used for Table 12. The different data and split can change both MMD and sensitivity.

The local seven-layer GRAN uses width 128, matching two ENZYMES architecture details reported in the paper. Its block size one, stride one, prefix sampling cap of eight, optimizer settings and one-order objective are local choices. HiGen and GRAN use their own generator mechanisms and can differ in effective training exposure even with identical graph-level epochs and batch sizes. The paper's exact Table 12 training configurations, checkpoint rule, output cleanup and code provenance are not fully established. Local checkpoint selection minimizes the average of four validation MMDs across three generation seeds; it does not choose the test minimum. The paper reports GNN-based metrics as well as structural MMD; this comparison covers only structural MMD. A separate fixed-epoch test comparison is not yet available.

The paper's Table 9 and Table 12 appear internally inconsistent for the unlabeled GRAN baseline on Enzyme: Table 9 labels orbit 0.0211 and spectral 0.0346, while Table 12 labels orbit 0.0346 and spectral 0.0211. The same degree, clustering and GNN values appear beside those reversed entries. The pages were inspected visually. The table caption also describes π3 circularly and leaves the relationship between the unlabeled baseline and π1 rows unclear. These are reporting ambiguities, not proof of which entries or underlying runs are wrong. A precise metric-by-metric reproduction requires clarification or author-supplied artifacts.

## Priorities for resolving the uncertainty

1. Audit the saved selected samples by training seed, ordering seed and metric, including graph size, connectivity and isolate treatment. The summary here is a first pass; the machine-readable file contains per-model details. Assess whether MMD changes track those properties without treating correlations as causes.
2. On validation data, compare a carefully specified DFS-to-random GRAN intervention with the current shared-BFSDC-to-fixed-hierarchy intervention, preserving completed results. Before a new long run, predeclare comparable seeds, candidates, model configuration and graph conversion. The paper's exact randomization remains unknown. Prepare and verify commands for the user to run.
3. Investigate HiGen's root-to-leaf node counts, connected-prefix handling and generation budget/cap behavior on the current split and checkpoints. Use matched generation settings and separately label changed generators. Do not tune on test scores.
4. Increase independent training and ordering seeds if feasible. Retain all existing seeds. Report model-to-model and generation-replicate variability separately.
5. Compare MMD with the available single-graph conditional edge-loss evaluator on validation, under its documented limitations. This is a different estimand and is not full graph NLL. A hierarchy-specific architecture ablation is needed to test a causal hierarchy claim.

## Sources and checks

Existing results and model/config/checkpoint paths are in results/gran_comparison_7layer_20261125/comparison.json, results/gran_comparison_3layer_20261124/comparison.json, exp/gran_comparison_study_reuse_20261122/ and exp/gran_7layer_study_20261124/. The generated-graph audit used each model's already selected checkpoint and saved graphs.pickle.xz files and native count audit entries. experiments/analyze_ordering_discrepancy.py documents the calculation; results/ordering_discrepancy_20261125.json preserves per-model/seed and training-cache counts. The previous comparison checked checkpoint hashes, sample hashes, validation selection, graph counts, split identities and zero recorded ORCA failures. This audit independently recalculated sample graph node, edge and connectivity summaries, input-prefix counts and saved paired summaries. It did not train models, generate samples or rescore MMD. The paper's 10 GIN initializations concern its GNN-based metric evaluation; the paper does not clearly establish an equivalent number of independently trained models for its ordering table.
