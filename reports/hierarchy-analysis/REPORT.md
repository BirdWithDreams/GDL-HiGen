# Cached SC0 hierarchy analysis

Research question: how structural organization influences decomposition and how that decomposition relates to HiGen quality.

| Condition | Train N/E | Communities | Mean / max community size | Modularity | Within / between edge share | Stability ARI | Degree / clustering MMD² | Generated N |
|---|---:|---:|---:|---:|---:|---:|---:|
| WS p=0 | 30.0/60.0 | 5.00 | 6.00/6.00 | 0.550 | 0.750/0.250 | 0.356 | 0.67228/0.76335 | 42.00 |
| WS p=0.1 | 30.0/60.0 | 4.74 | 6.46/7.85 | 0.528 | 0.751/0.249 | 1.000 | 0.25145/0.31488 | 33.67 |
| WS p=1 | 30.0/60.0 | 4.92 | 6.44/9.18 | 0.371 | 0.616/0.384 | 1.000 | 0.02886/0.02676 | 32.33 |
| BA | 30.0/56.0 | 4.85 | 6.52/9.20 | 0.343 | 0.602/0.398 | 1.000 | 0.08513/0.06115 | 33.33 |
| IMDB | 18.9/90.5 | 2.94 | 6.57/10.00 | 0.255 | 0.776/0.224 | 0.411 | 0.24574/0.20566 | 22.12 |

## Method and verification

Command: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg .venv/bin/python -B -m scripts.analyze_hierarchy`. The script reads 84 cached training hierarchies per condition from the exact cache paths in metrics.json; it does not rewrite them. Each two-level HG is converted to coarse and leaf NetworkX graphs. The coarse node `child_nodes` list defines the partition of leaf nodes. We assert a complete disjoint partition, agreement with each leaf `part_id_of_node`, no leaf self-loops, and exact equality between aggregated leaf edge weights and coarse edge weights, including coarse self-loops for within-community edges. Source leaf edges have unit weight. Modularity is NetworkX unweighted modularity of this partition. Within-edge share counts leaf edges once. Community sizes are pooled across all 84 training graphs and plotted, while table means average per graph.

Stability is a deliberately small pilot: for each condition, choose three cached training graphs at minimum, median and maximum edge count; rerun the original SC0 search (same K range, 1,000 initializations per K) with seeds 7001 and 7002. ARI compares the resulting node partitions, is invariant to cluster label names, is 1 for identical partitions, around 0 for chance agreement, and can be negative. Individual selected IDs, sizes and both pairwise and cached-partition comparisons are in metrics.json. The historical cache uses its original graph-specific seeds. The three-graph pilot is not a population stability estimate.

## Observations and interpretation

The three WS conditions share N=30 and E=60, so their partition contrast is especially interpretable descriptively. Ring lattices have the highest modularity (0.550), yet the worst generation MMD². Fully rewired WS has lower modularity (0.371), a smaller within-edge share (0.616), and the best MMD². BA has similar low modularity and within-edge share to WS p=1, with intermediate MMD². Thus higher SC0 modularity alone does not predict better generation. The ring lattice has identical topology for all 120 source seeds; its modest ARI (0.356) reflects symmetry and alternative equivalent boundaries, not diverse source structures.

IMDB is smaller on average in the training split (18.93 nodes) but much denser (0.545 versus about 0.13 for synthetic sources). Its 0.776 within-edge share is high despite low modularity (0.255), because density and the modularity null model differ. Its pilot ARI varies substantially (0.704, -0.091, 0.621); larger samples are needed. Generated-node counts also differ from source sizes: WS p=0 42 versus 30, WS p=0.1 33.67 versus 30, WS p=1 32.33 versus 30, BA 33.33 versus 30, IMDB 22.12 versus 22.42 held-out. Dataset-level correlations cannot identify a causal mechanism.

## Competing hypotheses and next controlled experiment

1. Partition ambiguity, especially symmetric or densely connected graphs, disrupts learning of stable community boundaries. 2. The within/between edge-mass allocation and community-size distribution, rather than modularity itself, drives errors. 3. Native graph-family features and size/density differences dominate, with decomposition statistics merely correlated.

Recommended single experiment: on one fixed WS p=0.1 training cohort and split, build several SC0 hierarchies from different coarsening seeds while keeping raw graphs, architecture, graph-size fitting, training/sampling seeds and update budget fixed. Train matched replicates and evaluate degree/clustering MMD², size error and hierarchy validity. Compare runs by measured ARI and edge allocation. This varies decomposition while holding source topology and density fixed. Predeclare a seed set and avoid selecting partitions by test outcomes.

Plot: [decompositions.png](decompositions.png). Full per-condition community-size vectors and pilot seed pairs: [metrics.json](metrics.json). Historical metrics are copied from prior reports; no training or generation was performed.
