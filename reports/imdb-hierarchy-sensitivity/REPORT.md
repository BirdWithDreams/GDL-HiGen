# IMDB-BINARY SC0 hierarchy sensitivity

**Question:** Does a different SC0 seed change intrinsic hierarchical structure, and does that change HiGen generation quality?

## Design and phase-1 decision

The archived original TU selection (seed 341000) and disjoint source-ID split (seed 2026; 84/12/24) are reused exactly. Screening uses only training sources. Twelve representative graphs were fixed by equally spaced ranks after sorting the 84 training graphs by undirected edge count, breaking ties by selection index. The selected selection indices are 35, 15, 116, 65, 49, 92, 90, 74, 11, 42, 85, 10. Their TU source IDs are 521, 530, 188, 487, 60, 817, 943, 404, 400, 159, 51, 650. Each gets original SC0 seed `2718 + TU source ID` and candidate seeds `7001 + TU source ID` and `7002 + TU source ID`. The original SC0 K range, `n_init=1000`, modularity selection and two-level construction are used. No test graph or generation metric selected the candidate seeds.

In the 12-graph screen, 3 graphs have at least one nonisomorphic candidate coarse graph; 7/36 seed pairs are nonisomorphic. Pairwise ARI ranges -0.124 to 1.000. ARI compares assignments on the same original node IDs, corrects for chance and is invariant to community label permutations. Weighted coarse isomorphism compares community size at nodes and exact aggregated edge weights, including self-loops for internal edges. Nonisomorphism establishes a structural difference beyond renamed communities. Phase 2 was therefore justified. Candidate offset 7001 was selected by the predeclared simple rule: first candidate offset with any nonisomorphic coarse graph. Offset 7002 was screened but not trained; this keeps the experiment small and avoids outcome-based selection.

The isolated full offset-7001 cache reproduces all 120 source IDs in the same order, the same 84/12/24 split, and training-only network capacity 55. The SC0 offset is the only config difference besides experiment output directory; original model, likelihood, BFSDC node ordering, optimizer, 30 epochs, 60-output sampling seeds and positive-weight binary evaluation are unchanged. Both versions used three paired training seeds 51101, 52202, 53303 and respective sampling seeds 551101, 552202, 553303. Archived offset 2718 models are reused, while offset 7001 has three newly trained models. Baseline and alternative use configuration-specific cache IDs.

## Full training hierarchy comparison

Across all 84 training hierarchies, **14/84** offset-7001 weighted coarse graphs are nonisomorphic to their archived counterparts. The affected TU source IDs are 159, 650, 596, 455, 441, 240, 334, 525, 189, 325, 51, 371, 291, 562. For the remaining 70, coarse isomorphism does not imply identical original-node assignments. The full cache comparison was made after selecting the offset; it did not select configurations.

| SC0 offset | Mean communities | Mean modularity | Mean internal / external edges |
|---|---:|---:|---:|
| 2718 | 2.940 | 0.25507 | 67.36 / 23.13 |
| 7001 | 2.964 | 0.25531 | 66.18 / 24.31 |

Both source cohorts have the same graph sizes and edges; differences above come from SC0 assignments. Small aggregate differences can coexist with genuinely different partitions on individual graphs. Modularity is descriptive, not a hierarchy-quality score. Per-graph sizes, modularity and edge allocations are in `full-training-hierarchies.json`; pilot ARIs and coarse isomorphism are in `phase1.json`.

## Paired generation results

All numbers below use the historical biased histogram MMD² implementation: normalized per-graph degree histograms or 100-bin clustering histograms, Gaussian kernel on total-variation distance with bandwidth 1, diagonal terms retained. All 24 held-out graphs and 60 generated graphs per run are included. Generated topology is a copy with positive weighted edges projected to binary; original weighted outputs remain untouched. The test split was evaluated only after fixed final-epoch generation.

| Offset | Degree MMD² | Clustering MMD² | Nodes | Mean degree | Density | Valid weighted HG / 60 |
|---|---:|---:|---:|---:|---:|---:|
| 2718 | 0.24574 ± 0.07480 | 0.20566 ± 0.04947 | 22.12222 ± 2.01552 | 4.37853 ± 0.76841 | 0.22623 ± 0.05576 | 59.33333 ± 0.57735 |
| 7001 | 0.26177 ± 0.07972 | 0.37911 ± 0.12186 | 22.68889 ± 1.34312 | 4.10389 ± 1.13770 | 0.20500 ± 0.04762 | 59.00000 ± 0.00000 |

Paired alternative minus archived baseline: degree MMD² 0.26177 ± 0.07972 versus 0.24574 ± 0.07480, mean paired change +0.01603; clustering MMD² mean paired change +0.17344. These are three paired seeds, not a confidence interval.

| Train seed | Offset | Degree MMD² | Clustering MMD² | Nodes | Density | Valid HG | Binary topology classes / 60 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 51101 | 2718 | 0.30840 | 0.18146 | 23.15 | 0.188 | 59/60 | 55 |
| 51101 | 7001 | 0.34361 | 0.44350 | 21.38 | 0.152 | 59/60 | 35 |
| 52202 | 2718 | 0.16292 | 0.26257 | 19.80 | 0.290 | 60/60 | 60 |
| 52202 | 7001 | 0.18434 | 0.45526 | 22.62 | 0.244 | 59/60 | 60 |
| 53303 | 2718 | 0.26589 | 0.17296 | 23.42 | 0.200 | 59/60 | 56 |
| 53303 | 7001 | 0.25735 | 0.23856 | 24.07 | 0.219 | 59/60 | 60 |

Held-out mean size is 22.42 nodes and mean density is 0.523. Both offsets underproduce density; mean generated node counts obscure distribution errors, detailed in `results.json`. All 360 generated binary graphs (180 per offset) were connected. Topology diversity varies by training seed: the alternative had 35, 60 and 60 exact binary isomorphism classes, versus archived 55, 60 and 56. Generated community counts, modularity and largest sizes are in `results.json` (greedy modularity communities on binary leaves); those statistics describe generated topology, not necessarily SC0 partitions.

Archived weighted HG validity was 178/180; alternative weighted HG validity is **177/180**. The three alternative invalid samples (IDs 56, 25, 7 for the respective seeds) have unspent coarse edge mass when the inherited community node cap terminates generation. They were not repaired, resampled or omitted from MMD² or graph statistics. Original weighted artifacts are preserved. Connectivity of binary leaves does not imply weighted hierarchical consistency.

## Interpretation and limits

**Observation:** The candidate coarsening offset creates genuine coarse-structure differences for 14 of 84 training graphs. In all three paired training seeds, clustering MMD² rises under offset 7001 (0.18146→0.44350, 0.26257→0.45526, 0.17296→0.23856). Degree MMD² changes are smaller and mixed in direction. This controlled offset intervention demonstrates that this HiGen pipeline is sensitive to a change in SC0 seed on IMDB. It does not isolate the effect of weighted coarse isomorphism alone: even sources with isomorphic coarse graphs may have changed membership or node ordering. Nor does it establish that offset 2718 is generally better; two preselected offsets and three model seeds support a local comparison only. The original IMDB source cohort contains repeated isomorphic topologies, including six test sources matching training structures by isomorphism; source IDs remain disjoint.

**Hypothesis:** Changes in community edge allocation and training subgraph composition may affect learned clustering. Other plausible mechanisms include seed-dependent node memberships despite coarse isomorphism and interactions with the generation node cap. A focused follow-up would compare additional predeclared SC0 offsets and track per-source decomposition features against validation errors, then evaluate held-out metrics once. No choice here was based on held-out performance.

## Commands, runtimes and preservation

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -B -m scripts.analyze_imdb_hierarchy_sensitivity
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -B -m scripts.run_imdb_hierarchy_sensitivity
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/higen-matplotlib .venv/bin/python -u -B -m scripts.summarize_imdb_hierarchy_sensitivity
.venv/bin/python -B -m scripts.report_imdb_hierarchy_sensitivity
```

Phase-2 command records and exact subprocess argv are in `commands.json`. New preprocessing took 69.06 s; three new training runs took 155.36 s combined; full phase-2 command total 253.80 s. Three new models each completed 1,260 optimizer steps, 3,780 total, with first/last step losses recorded in `results.json`. The three archived models also each completed 1,260 steps. Generation and evaluation logs remain in this report directory. New config files are in `configs/imdb_hierarchy_sensitivity/`; new cache and checkpoint paths are recorded in `dataset-audit.json` and `commands.json`. Historical data, configurations, checkpoints and outputs were read only. The additional source files implement screening, matched execution, summarization and reporting; the HiGen model and preprocessing method were not changed.

Plots: [paired-quality.png](paired-quality.png) and [hierarchy-differences.png](hierarchy-differences.png). Raw results: [phase1.json](phase1.json), [full-training-hierarchies.json](full-training-hierarchies.json), [results.json](results.json).
