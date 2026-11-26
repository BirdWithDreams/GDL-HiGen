# WS p=0 SC0 hierarchy sensitivity: phase 1

**Decision:** Do not retrain on these alternative seeds. The node partitions differ, but the tested alternatives encode the same intrinsic hierarchy. A training run would test arbitrary ring coordinates rather than substantively different decompositions.

## Reused data and commands

Branch `new-datasets`. Source cache: `data/ws/ws120_n30_k4_p000/e60ed6fa4d05819b/`; its manifest fixes the 120 n=30, k=4, p=0 graphs (dataset seed 141000), disjoint 84/12/24 split, and archived BFSDC SC0 hierarchies. All p=0 sources have the same ring-lattice topology. We selected the first three **training** source IDs in that fixed split: 53, 42, 16. They are separate identities but identical topology, so the three are a reproducibility check rather than three independent structural examples. The test set was not used. Original WS model settings and results are in `configs/ws_multiseed/` and `reports/ws-multiseed-2026-11-13/`.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -B -m scripts.analyze_ws0_sensitivity
```

Script: `scripts/analyze_ws0_sensitivity.py`. It reruns the original SC0 spectral search over K=3..7, n_init=1000 and modularity selection, using deterministic clustering seeds 7001–7006 on each source graph. It only reads source graphs and cached artifacts; new results are in `phase1.json`. No hierarchy cache, source graph, model checkpoint or historical report was changed.

## Partition results

| Source IDs | Seed pairs | ARI range / mean | Dihedral equivalent | Weighted coarse isomorphic | Community sizes | Within / between edges | Modularity |
|---|---:|---:|---:|---:|---|---:|---:|
| 53, 42, 16 | 15 per source | 0.275–1.000 / 0.549 | 15/15 per source | 15/15 per source | 6,6,6,6,6 | 45 / 15 | 0.550 |

ARI measures agreement for the same labeled nodes after correcting for chance: 1 means identical partitions; low values here show that assignments move around the ring. To distinguish this from structural variation, we canonicalized every partition over all 30 rotations and 30 reflections of the n=30 ring and compared the resulting sets of node blocks. All 45 seed pairs were equivalent under this dihedral symmetry. These transformations are automorphisms of the p=0 source graph.

We also constructed coarse graphs by summing original unit edges between community pairs, including within-community edges as self-loops, and checked graph isomorphism with exact node community size/internal-edge attributes and edge weights. Every pair passed. Each coarse graph has five nodes, five self-loops of weight 9, five between-community edges of weight 3, and weighted degree 24 at every coarse node. All 84 **archived training** hierarchies have the same community-size and coarse-weight signature; no invalid child partition was found. The archived BFSDC hierarchy uses its own node order, so its signature comparison does not by itself prove an explicit ring-coordinate automorphism, but the signature is consistent with the new seed results.

## Interpretation and next test

**Observed:** Different SC0 seeds change which labeled ring vertices share a community; across the six tested seeds, the partition shape and weighted coarse structure are invariant. The source distribution is degenerate for p=0, so repeating it across source IDs does not add structural diversity. The earlier low pilot ARI alone therefore overstated evidence for meaningful hierarchy ambiguity. This analysis does not establish how HiGen would respond to arbitrary relabelings; it establishes that the proposed seed intervention does not vary intrinsic hierarchy structure in the tested case.

**Hypothesis, untested:** If an input family permits alternative SC0 partitions with different community sizes or edge allocations, the learned decomposition may affect generation quality. A better hierarchy-sensitive experiment is to screen IMDB-BINARY training graphs for seed pairs with genuinely nonisomorphic weighted coarse graphs, then compare matched HiGen runs on the same source IDs and split. Preselect seed pairs using training graphs only and evaluate against the unchanged held-out test set. Keep the model architecture and optimizer budget fixed, and isolate cache identities.

No phase-2 training seeds or configurations were chosen because the condition for training was not met. No retraining, generation or evaluation took place. No commit or push was made.
