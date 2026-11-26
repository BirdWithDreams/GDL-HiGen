# IMDB-BINARY hierarchy group-swap experiment

**Question.** Which group of SC0 hierarchy changes accounts for the observed change in generated clustering distribution?

## Four fixed configurations and validity of the comparison

All variants use the exact archived original TU 120-source selection (selection seed 341000), the same source-ID split (split seed 2026; 84/12/24), the same original HiGen architecture, BFSDC ordering, likelihood, optimizer and training settings. A and B are archived results. C and D are new isolated hybrid caches:

| Variant | 14 weighted-coarse-nonisomorphic training sources | Other 70 training sources | Validation and test hierarchy files |
|---|---|---|---|
| A | SC0 offset 2718 | SC0 offset 2718 | A |
| B | SC0 offset 7001 | SC0 offset 7001 | B |
| C | SC0 offset 7001 | SC0 offset 2718 | A |
| D | SC0 offset 2718 | SC0 offset 7001 | A |

The 14 IDs were recovered deterministically from `reports/imdb-hierarchy-mechanism/paired-per-source.json`, using its `coarse_nonisomorphic` field: 159, 650, 596, 455, 441, 240, 334, 525, 189, 325, 51, 371, 291, 562 (set order). Source-ID selection did not use generated quality. C swaps exactly 14; D swaps exactly 70. Both caches have distinct identities. All 240 C/D hierarchy files were checked byte for byte against the intended A/B source file. Every graph passed source-topology preservation and weighted hierarchy consistency; root node count, root edge mass, two levels and `hg_name` match the original source. Graph order, labels and split IDs are preserved.

**Validation hierarchy confound audit.** All 12 A/B validation and all 24 A/B test hierarchy *files* differ. Their source IDs and raw topologies match. The runner fits generation statistics solely on training hierarchies, trains only on training files, saves the fixed epoch-30 checkpoint and performs no validation-based model selection. Generation and evaluation use the same 24 raw held-out reference graphs across all 12 runs; this identity was checked exactly. Thus the different archived B validation/test representations do not enter the fitted model or reported evaluation under this protocol. C and D deliberately use A validation/test hierarchy files to keep the new runs identical there. This comparison would need re-evaluation if the runner later began using validation or test hierarchies for checkpoint selection or inference.

All four conditions use model seeds 51101, 52202, 53303 and corresponding sampling seeds 551101, 552202, 553303. Each model completed 30 epochs and 1,260 optimizer updates; 60 outputs were generated using the inherited sampler with one initial sampling seed per run. Configuration model/train/test blocks, BFSDC order and resolved training-only input width 55 match. All 12 checkpoint model-state key/shape signatures are identical (1,716 entries, including 26 lazy entries); archived IMDB reports 211,613 initialized trainable parameters. No architecture or parameter-count change was introduced by the hybrid loader. The 12 new/archived evaluations share reference IDs and metric conventions.

## Results: mean ± sample SD across three matched training seeds

| Variant | Degree MMD² ↓ | Clustering MMD² ↓ | Mean local clustering | Triangles/graph | Nodes | Density | Valid weighted HG / 180 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 0.24574 ± 0.07480 | 0.20566 ± 0.04947 | 0.62149 ± 0.02172 | 39.01111 ± 19.29997 | 22.12222 ± 2.01552 | 0.22623 ± 0.05576 | 178/180 |
| B | 0.26177 ± 0.07972 | 0.37911 ± 0.12186 | 0.43928 ± 0.15548 | 30.75556 ± 16.87577 | 22.68889 ± 1.34312 | 0.20500 ± 0.04762 | 177/180 |
| C | 0.24786 ± 0.11726 | 0.37722 ± 0.11800 | 0.47935 ± 0.12211 | 41.41111 ± 26.31154 | 22.48889 ± 1.75629 | 0.22082 ± 0.07480 | 178/180 |
| D | 0.23635 ± 0.10378 | 0.31194 ± 0.08142 | 0.56140 ± 0.06926 | 40.96667 ± 33.19152 | 21.95556 ± 1.93235 | 0.22884 ± 0.08243 | 178/180 |

All 720 generated binary leaf graphs were connected (180 per variant). Weighted hierarchy failures were retained in all primary metrics and diagnostics; no graph was repaired, filtered or resampled. The held-out source mean node count is 22.42 and mean density 0.523. All four variants underproduce density and clustering relative to the held-out graphs. Mean triangle counts are strongly affected by size and density and should not be read as a direct clustering-fidelity score.

## Per-seed results and differences from A

| Seed | Variant | Degree MMD² | Clustering MMD² | Δ clustering MMD² vs A | Generated clustering | Triangles | Nodes | Density | Valid HG / 60 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 51101 | A | 0.30840 | 0.18146 | +0.00000 | 0.646 | 30.28 | 23.15 | 0.188 | 59/60 |
| 51101 | B | 0.34361 | 0.44350 | +0.26204 | 0.269 | 11.30 | 21.38 | 0.152 | 59/60 |
| 51101 | C | 0.36113 | 0.37062 | +0.18916 | 0.340 | 16.48 | 22.75 | 0.152 | 59/60 |
| 51101 | D | 0.30976 | 0.25395 | +0.07249 | 0.612 | 28.92 | 23.48 | 0.181 | 59/60 |
| 52202 | A | 0.16292 | 0.26257 | +0.00000 | 0.603 | 61.13 | 19.80 | 0.290 | 60/60 |
| 52202 | B | 0.18434 | 0.45526 | +0.19268 | 0.475 | 39.53 | 22.62 | 0.244 | 59/60 |
| 52202 | C | 0.12698 | 0.49838 | +0.23581 | 0.566 | 68.92 | 20.62 | 0.300 | 60/60 |
| 52202 | D | 0.11762 | 0.40503 | +0.14246 | 0.590 | 78.50 | 19.78 | 0.324 | 60/60 |
| 53303 | A | 0.26589 | 0.17296 | +0.00000 | 0.616 | 25.62 | 23.42 | 0.200 | 59/60 |
| 53303 | B | 0.25735 | 0.23856 | +0.06560 | 0.574 | 41.43 | 24.07 | 0.219 | 59/60 |
| 53303 | C | 0.25545 | 0.26266 | +0.08970 | 0.533 | 38.83 | 24.10 | 0.211 | 59/60 |
| 53303 | D | 0.28167 | 0.27685 | +0.10390 | 0.482 | 15.48 | 22.60 | 0.182 | 59/60 |

Clustering MMD² rises versus A in all three seeds under C and all three under D. Mean paired changes are C−A **0.17156**, D−A **0.10628**, and B−A **0.17344**. On this metric, swapping the 14 structurally changed sources has a larger mean effect than swapping the remaining 70. C nearly reproduces the full B mean discrepancy, but D also changes it, so the 14 are not the only influential group.

The exploratory interaction contrast is `B − C − D + A`, calculated within each matched training seed. For clustering MMD² it is +0.00040, -0.18558, -0.12800, mean **-0.10439**. A negative value says the full B discrepancy is *less* than the sum of separate C and D effects on the MMD² scale. This is nonadditivity, not proof of a particular biological or model mechanism. Three training seeds do not give a precise population interaction estimate.

## Interpretation, controls and limitations

**Observed intervention:** C and D swap groups of complete HG objects, including community membership, BFSDC-reordered node representation, internal and pair edge budgets, and any resulting subgraph sampling targets. The original source graphs and network architecture are unchanged. C isolates the 14 graphs with changed weighted coarse structure as a group; D isolates the 70 with coarse-isomorphic structure but possibly changed membership/order. Neither isolates triangle placement independently of these other properties.

**Supported local result:** The 14-graph structural group has the larger paired mean effect on clustering-distribution fidelity for these seeds. The 70-graph group also shifts fidelity. The full change is nonadditive. These data support sensitivity of this HiGen training/generation pipeline to both hierarchy groups, with a stronger measured effect from the 14 in this fixed experiment. They do not show that triangle placement, rather than another bundled hierarchy feature, caused the outcome. A focused next intervention would vary only the 14-source partition budget/triangle allocation while holding node assignments or training subgraphs otherwise controlled, if technically feasible, and pre-register additional matched seeds. Validation-only diagnostics should guide that design; held-out test metrics must not select it.

**Scientific and implementation limits:** Three seeds, one 120-source cohort, and exact topology duplication across some source-ID splits constrain generality. A/B validation/test HG files differ but are operationally unused for model fitting and final-epoch selection here. The existing generation node-cap issue remains: A/C/D each have 178/180 fully consistent weighted HGs, B has 177/180. All remain in metrics. Checkpoint signatures show equal architecture; parameter count follows the common model config and input width. The hybrid loader adds source-file routing and cache identity, not a new coarsening algorithm or HiGen model component.

## Reproduction, files and timings

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -B -m scripts.prepare_imdb --config configs/imdb_hierarchy_sensitivity/higen_imdb_swap_C_seed51101.yaml --report-dir reports/imdb-hierarchy-swap/C
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -B -m scripts.prepare_imdb --config configs/imdb_hierarchy_sensitivity/higen_imdb_swap_D_seed51101.yaml --report-dir reports/imdb-hierarchy-swap/D
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -B -m scripts.run_imdb_hierarchy_swap
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/higen-matplotlib .venv/bin/python -u -B -m scripts.analyze_imdb_hierarchy_swap
.venv/bin/python -B -m scripts.report_imdb_hierarchy_swap
```

Run commands were executed from repository root with the existing Apple Silicon Python 3.10 CPU environment. Preprocessing audits and cache manifests are under `C/` and `D/`; exact training/generation/evaluation argv, exit codes and wall times are in `commands.json`. Six new models required **303.16 seconds of training** and **361.04 seconds for all 18 run/evaluation commands**, plus hybrid cache validation. New updates total 7,560; the four-configuration analysis includes 15,120 archived-plus-new optimizer steps. First/last losses and per-run validity details are in `results.json`; no model or source artifact from A/B was rewritten. Plots: [paired-quality.png](paired-quality.png), [generated-structure.png](generated-structure.png). Machine-readable results: [per-seed.csv](per-seed.csv), [results.json](results.json).
