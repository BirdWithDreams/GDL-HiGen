# Why IMDB clustering changes with the SC0 seed

**Scope.** This is a read-only analysis of the archived IMDB-BINARY 120-source cohort, its identical 84/12/24 split, both cached SC0 hierarchies (offsets 2718 and 7001), and six existing generation artifacts. No model was trained and no graph was regenerated. The 84 training sources are used for paired hierarchy statistics; the unchanged 24 held-out sources are used only as the previously fixed evaluation reference. The cache manifests have identical source-ID order, splits and training-only input capacity 55; their `raw_graphs.pickle` files have identical SHA-256 hashes. The analysis asserts that every paired leaf topology is isomorphic and that each source has exactly the same total triangle count under both offsets. All 84 checks passed.

## Paired source hierarchy results

Each triangle is counted once by enumerating node triples in the unweighted leaf graph. `Within` means all three vertices have the same leaf `part_id_of_node`; `two` and `three` mean vertices occupy exactly two or three communities. Crossing = two + three. A zero-triangle graph would receive crossing fraction 0. Edges are counted once, and coarse edge weights, including self-loops, are asserted equal to the leaf edge allocations. Community size and modularity come from the SC0 partition stored in each hierarchy. The existing sensitivity report provides exact weighted coarse isomorphism, yielding 14 nonisomorphic and 70 isomorphic pairs.

| Training subset | n | Offset | Communities | Internal / external edges | Modularity | Triangles total | Within / two / three | Crossing share | Nonzero community pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 84 | 2718 | 2.94 | 67.36 / 23.13 | 0.255 | 358.01 | 212.58 / 132.02 / 13.40 | 0.304 | 2.23 |
| All | 84 | 7001 | 2.96 | 66.18 / 24.31 | 0.255 | 358.01 | 198.83 / 138.43 / 20.75 | 0.307 | 2.26 |
| Nonisomorphic coarse | 14 | 2718 | 2.57 | 133.21 / 70.64 | 0.042 | 1406.50 | 713.00 / 617.57 / 75.93 | 0.525 | 2.21 |
| Nonisomorphic coarse | 14 | 7001 | 2.71 | 126.14 / 77.71 | 0.043 | 1406.50 | 630.50 / 656.00 / 120.00 | 0.541 | 2.43 |
| Isomorphic coarse | 70 | 2718 | 3.01 | 54.19 / 13.63 | 0.298 | 148.31 | 112.50 / 34.91 / 0.90 | 0.260 | 2.23 |
| Isomorphic coarse | 70 | 7001 | 3.01 | 54.19 / 13.63 | 0.298 | 148.31 | 112.50 / 34.91 / 0.90 | 0.260 | 2.23 |

Across all 84 sources, the alternative assigns on average 1.18 fewer edges inside communities and 1.18 more between communities. It places 13.75 more triangles per graph across boundaries on average, but the **total triangle count remains identical per source**. The pooled training set has 30,073 triangles under either offset; crossing triangles total 12,216 versus 13,371. The mean *per-graph* crossing share changes only 0.304→0.307 because high-triangle sources carry much of the absolute difference. The 70 coarse-isomorphic pairs have exactly the same recorded community-size distribution, edge budgets, modularity and triangle placement, although their original-node membership may differ. All changes in these measured allocations occur among the 14 nonisomorphic pairs.

Within those 14 graphs, crossing-triangle changes have mixed signs: seven increase and seven decrease. Source 525 contributes +1,761 crossing triangles and source 562 contributes −875; together they account for 58.7% of the sum of absolute changes, and the five largest account for 82.8%. Thus the unweighted mean shift is strongly concentrated in a few dense sources. This descriptive concentration does not establish which sources drove learning. Per-source size, community sizes, triangle categories, edge budgets and signed paired changes are in `paired-per-source.csv` and `.json`.

HiGen models internal community edges and between-community edges through distinct generation components. Moving a triangle across a boundary changes whether its edges are all assigned to one internal budget or spread over internal and community-pair budgets. The mean number of *nonzero* community pairs changes little (2.226→2.262); changes in budget magnitude and placement are more salient than a broad increase in pair count. This is a representation change that could alter the training targets seen by those components. The present aggregate statistics do not measure a model component’s learned response directly.

## Existing generated graphs

Generated leaf graphs were read from the original weighted `.pickle.xz` artifacts and projected to binary copies using strictly positive edge weights; all 60 outputs per run were retained, including incomplete weighted hierarchies. `Triangles` is a per-graph count, `triangles/node` accounts partly for size, clustering is mean local clustering, and transitivity is a global closed-triplet ratio. The held-out reference has 22.42 mean nodes, 551.67 mean triangles, 0.945 mean local clustering and 0.781 mean transitivity. Different source and generated graph-size distributions make raw triangle counts especially hard to compare.

| Training seed | Offset | Triangles / graph | Triangles / node | Mean clustering | Transitivity | Clustering MMD² |
|---:|---:|---:|---:|---:|---:|---:|
| 51101 | 2718 | 30.28 | 1.153 | 0.646 | 0.250 | 0.18146 |
| 51101 | 7001 | 11.30 | 0.416 | 0.269 | 0.124 | 0.44350 |
| 52202 | 2718 | 61.13 | 2.604 | 0.603 | 0.405 | 0.26257 |
| 52202 | 7001 | 39.53 | 1.654 | 0.475 | 0.331 | 0.45526 |
| 53303 | 2718 | 25.62 | 1.085 | 0.616 | 0.286 | 0.17296 |
| 53303 | 7001 | 41.43 | 1.609 | 0.574 | 0.300 | 0.23856 |

Across training seeds, generated mean clustering falls from 0.621 ± 0.022 to 0.439 ± 0.155, while clustering MMD² rises from 0.20566 ± 0.04947 to 0.37911 ± 0.12186. Mean triangle count falls from 39.01 ± 19.30 to 30.76 ± 16.88, but one seed (53303) produces *more* triangles under offset 7001 despite lower local clustering. Triangle count, local clustering and histogram MMD² measure different features; size and density also change. The existing sensitivity report records 178/180 versus 177/180 valid weighted hierarchies, and all generated binary leaves are connected. Invalid outputs remain in these statistics.

## What the evidence supports

**Verified representation change:** The same source graph triangles were redistributed across SC0 community boundaries, concentrated in 14 structurally changed training hierarchies. **Verified generation change:** With matched model and sampling seeds, the offset-7001 models produced lower mean local clustering for all three seeds and worse clustering-distribution MMD² for all three seeds. Degree MMD² changed less consistently, as documented in the sensitivity report. **Hypothesis:** altered internal/pair edge budgets and triangle placement changed the learning targets enough to reduce triangle closure during generation. These observations do not prove that route: community membership can change without a coarse nonisomorphism, dense high-impact graphs may dominate training, and the stochastic optimizer/model can amplify a localized input change.

The most informative next intervention is a **training-only, source-local cache swap**: start with the offset-2718 hierarchy cache, replace only the 14 nonisomorphic training hierarchies with their offset-7001 counterparts, leave the other 70 training hierarchies and all validation/test hierarchies fixed, then train paired models under the same seeds and budget. A complementary swap of the 70 coarse-isomorphic pairs would isolate membership/order effects. Both swaps need new cache identities and predeclared validation checks; held-out results should be evaluated only after these interventions are fixed. Comparing the two swaps would test whether the 14 structural changes are sufficient to reproduce the clustering decline. It would still not by itself distinguish internal-edge from between-community mechanisms; that would require a further controlled intervention on one budget type.

## Reproduction and files

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/higen-matplotlib .venv/bin/python -u -B -m scripts.analyze_imdb_hierarchy_mechanism
.venv/bin/python -B -m scripts.report_imdb_hierarchy_mechanism
```

Run from the repository root with the existing `.venv`. The analysis script reads only the archived caches and generated artifacts; it writes solely to `reports/imdb-hierarchy-mechanism/`. The output includes `paired-per-source.csv`, `paired-per-source.json`, `summary.json`, `paired-source-changes.png`, `generated-structure.png` and this report. `summary.json` records artifact paths and hashes. Historical configuration, source, cache, checkpoint and generation files were not modified. No architecture or evaluation rule changed.
