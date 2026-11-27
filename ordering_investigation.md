# Random ordering and connected-prefix investigation

2026-11-09. This is an investigation, not a completed random-ordering experiment.

## Paper and code

Appendix E.2 (PDF page 24) says HiGen was trained with default BFS and random orderings and reports ENZYMES metrics in Table 12. It describes the default ordering within communities at all levels, but does not specify the exact randomization algorithm, seed, or whether partitions were kept fixed. Section 6 (PDF page 9) discusses within-community ordering conditional on the parent ordering. Thus neither a whole-graph shuffle nor the current fixed-hierarchy leaf-only permutation can be identified from the paper alone as the exact published procedure.

`utils/dataset/dataset_preprocessing.py` has a `rand` branch that shuffles the whole input graph with Python `random.shuffle` before constructing the hierarchy; `graph_reorder.py` then groups nodes by partitions without BFS sorting. This differs from `utils/within_community.py`, which starts with the existing fixed hierarchy and permutes only leaf-community nodes, leaving parent order and membership fixed. The regular entry point seeds NumPy and PyTorch but not Python's `random`. Cached preprocessing names do not include a permutation seed. Moreover, the currently checked-in `get_coarsened_graphs` only supports spectral coarsening and raises for Louvain. Do not assume the original `rand` branch reproduces the paper or works with the present Louvain configuration; precomputed BFSDC caches alone do not establish what random-order implementation produced Table 12.

## Connected-prefix constraint

The ENZYMES configuration sets `model.is_connected_graph: true`. In `get_augmented_graph`, for each noninitial node the training target reserves one edge to preceding nodes; when the true cutset is zero, the adjusted target becomes negative. `HigenData.__getitem__` excludes that sample. The sampling cap also applies before this filter, so the number of omitted samples in a training epoch is not simply the total number of zero-prefix nodes in the cache.

The multinomial generation path adds the reserved edge back to the predicted cutset for every noninitial node, and subtracts the reserved amount from remaining weight. Consequently this is a model support assumption as well as a training filter: an arbitrary order can contain disconnected prefixes even when the completed community is connected. Simply removing the filter while leaving the reservation enabled supplies an invalid negative binomial target and does not make generation support that order.

A focused three-node path example with node order 0, 1, 2 and edges (0,2), (1,2) produced cutset 0 and adjusted target -1 with the flag enabled, and cutset 0 and adjusted target 0 with it disabled. This checks sample construction only; it does not verify loss, training, stopping, generation or metric behavior when the flag is disabled.

## Next controlled checks

1. Test `is_connected_graph: false` on synthetic zero-prefix cases through sample construction, loss and gradients, plus generation termination, valid edge weights and graph counts. Check both levels and community/bipartite paths. Compare with the true setting on connected-prefix inputs. Do not infer correctness from finite loss alone.
2. If that setting works, treat it as a separate model configuration: train fresh BFSDC and random-order models with the flag false, paired seeds and identical splits and evaluation. Compare them with each other; the existing true-flag BFSDC models remain a separate reference. Document any changes to graph support and generation behavior.
3. As an alternative under the existing model, evaluate seeded random connected-prefix orderings, which preserve the constraint but sample only a subset of permutations. Label that intervention explicitly; it cannot answer sensitivity to arbitrary random orders.
4. Keep paper-style global input shuffling and fixed-hierarchy within-community shuffling distinct. For the former, separately decide whether to rebuild partitions or control them; a fixed hierarchy does not reproduce partition changes, and rerunning partitioning introduces another variable. Both need explicit seeded caches and structural checks.
