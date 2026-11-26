"""Render four-cell IMDB hierarchy swap report from recorded artifacts."""
import json
from pathlib import Path

OUT=Path('reports/imdb-hierarchy-swap')
r=json.loads((OUT/'results.json').read_text())
commands=json.loads((OUT/'commands.json').read_text())
rows={(x['variant'],x['training_seed']):x for x in r['per_seed']}

def f(x):return f'{x:.5f}'
def cell(v,k):
 x=r['aggregate'][v][k]
 return f"{x['mean']:.5f} ± {x['sample_sd']:.5f}"

lines=['# IMDB-BINARY hierarchy group-swap experiment','',
'**Question.** Which group of SC0 hierarchy changes accounts for the observed change in generated clustering distribution?', '',
'## Four fixed configurations and validity of the comparison','',
'All variants use the exact archived original TU 120-source selection (selection seed 341000), the same source-ID split (split seed 2026; 84/12/24), the same original HiGen architecture, BFSDC ordering, likelihood, optimizer and training settings. A and B are archived results. C and D are new isolated hybrid caches:', '',
'| Variant | 14 weighted-coarse-nonisomorphic training sources | Other 70 training sources | Validation and test hierarchy files |',
'|---|---|---|---|',
'| A | SC0 offset 2718 | SC0 offset 2718 | A |',
'| B | SC0 offset 7001 | SC0 offset 7001 | B |',
'| C | SC0 offset 7001 | SC0 offset 2718 | A |',
'| D | SC0 offset 2718 | SC0 offset 7001 | A |', '',
'The 14 IDs were recovered deterministically from `reports/imdb-hierarchy-mechanism/paired-per-source.json`, using its `coarse_nonisomorphic` field: 159, 650, 596, 455, 441, 240, 334, 525, 189, 325, 51, 371, 291, 562 (set order). Source-ID selection did not use generated quality. C swaps exactly 14; D swaps exactly 70. Both caches have distinct identities. All 240 C/D hierarchy files were checked byte for byte against the intended A/B source file. Every graph passed source-topology preservation and weighted hierarchy consistency; root node count, root edge mass, two levels and `hg_name` match the original source. Graph order, labels and split IDs are preserved.', '',
'**Validation hierarchy confound audit.** All 12 A/B validation and all 24 A/B test hierarchy *files* differ. Their source IDs and raw topologies match. The runner fits generation statistics solely on training hierarchies, trains only on training files, saves the fixed epoch-30 checkpoint and performs no validation-based model selection. Generation and evaluation use the same 24 raw held-out reference graphs across all 12 runs; this identity was checked exactly. Thus the different archived B validation/test representations do not enter the fitted model or reported evaluation under this protocol. C and D deliberately use A validation/test hierarchy files to keep the new runs identical there. This comparison would need re-evaluation if the runner later began using validation or test hierarchies for checkpoint selection or inference.', '',
'All four conditions use model seeds 51101, 52202, 53303 and corresponding sampling seeds 551101, 552202, 553303. Each model completed 30 epochs and 1,260 optimizer updates; 60 outputs were generated using the inherited sampler with one initial sampling seed per run. Configuration model/train/test blocks, BFSDC order and resolved training-only input width 55 match. All 12 checkpoint model-state key/shape signatures are identical (1,716 entries, including 26 lazy entries); archived IMDB reports 211,613 initialized trainable parameters. No architecture or parameter-count change was introduced by the hybrid loader. The 12 new/archived evaluations share reference IDs and metric conventions.', '',
'## Results: mean ± sample SD across three matched training seeds','',
'| Variant | Degree MMD² ↓ | Clustering MMD² ↓ | Mean local clustering | Triangles/graph | Nodes | Density | Valid weighted HG / 180 |',
'|---|---:|---:|---:|---:|---:|---:|---:|']
for v in 'ABCD':
 lines.append(f"| {v} | {cell(v,'degree_mmd2')} | {cell(v,'clustering_mmd2')} | {cell(v,'mean_clustering')} | {cell(v,'mean_triangles')} | {cell(v,'mean_nodes')} | {cell(v,'mean_density')} | {r['aggregate'][v]['valid_hierarchy_total']}/180 |")
lines += ['',
'All 720 generated binary leaf graphs were connected (180 per variant). Weighted hierarchy failures were retained in all primary metrics and diagnostics; no graph was repaired, filtered or resampled. The held-out source mean node count is 22.42 and mean density 0.523. All four variants underproduce density and clustering relative to the held-out graphs. Mean triangle counts are strongly affected by size and density and should not be read as a direct clustering-fidelity score.', '',
'## Per-seed results and differences from A','',
'| Seed | Variant | Degree MMD² | Clustering MMD² | Δ clustering MMD² vs A | Generated clustering | Triangles | Nodes | Density | Valid HG / 60 |',
'|---:|---|---:|---:|---:|---:|---:|---:|---:|']
for seed in (51101,52202,53303):
 for v in 'ABCD':
  x=rows[v,seed];delta=x['clustering_mmd2']-rows['A',seed]['clustering_mmd2']
  lines.append(f"| {seed} | {v} | {f(x['degree_mmd2'])} | {f(x['clustering_mmd2'])} | {delta:+.5f} | {x['mean_clustering']:.3f} | {x['mean_triangles']:.2f} | {x['mean_nodes']:.2f} | {x['mean_density']:.3f} | {x['valid_hierarchy']}/60 |")
lines += ['',
'Clustering MMD² rises versus A in all three seeds under C and all three under D. Mean paired changes are C−A **'+f(r['paired_delta_from_A']['C']['clustering_mmd2']['mean'])+'**, D−A **'+f(r['paired_delta_from_A']['D']['clustering_mmd2']['mean'])+'**, and B−A **'+f(r['paired_delta_from_A']['B']['clustering_mmd2']['mean'])+'**. On this metric, swapping the 14 structurally changed sources has a larger mean effect than swapping the remaining 70. C nearly reproduces the full B mean discrepancy, but D also changes it, so the 14 are not the only influential group.', '',
'The exploratory interaction contrast is `B − C − D + A`, calculated within each matched training seed. For clustering MMD² it is '+', '.join(f'{x:+.5f}' for x in r['interaction']['clustering_mmd2']['per_seed'])+', mean **'+f(r['interaction']['clustering_mmd2']['mean'])+'**. A negative value says the full B discrepancy is *less* than the sum of separate C and D effects on the MMD² scale. This is nonadditivity, not proof of a particular biological or model mechanism. Three training seeds do not give a precise population interaction estimate.', '',
'## Interpretation, controls and limitations','',
'**Observed intervention:** C and D swap groups of complete HG objects, including community membership, BFSDC-reordered node representation, internal and pair edge budgets, and any resulting subgraph sampling targets. The original source graphs and network architecture are unchanged. C isolates the 14 graphs with changed weighted coarse structure as a group; D isolates the 70 with coarse-isomorphic structure but possibly changed membership/order. Neither isolates triangle placement independently of these other properties.', '',
'**Supported local result:** The 14-graph structural group has the larger paired mean effect on clustering-distribution fidelity for these seeds. The 70-graph group also shifts fidelity. The full change is nonadditive. These data support sensitivity of this HiGen training/generation pipeline to both hierarchy groups, with a stronger measured effect from the 14 in this fixed experiment. They do not show that triangle placement, rather than another bundled hierarchy feature, caused the outcome. A focused next intervention would vary only the 14-source partition budget/triangle allocation while holding node assignments or training subgraphs otherwise controlled, if technically feasible, and pre-register additional matched seeds. Validation-only diagnostics should guide that design; held-out test metrics must not select it.', '',
'**Scientific and implementation limits:** Three seeds, one 120-source cohort, and exact topology duplication across some source-ID splits constrain generality. A/B validation/test HG files differ but are operationally unused for model fitting and final-epoch selection here. The existing generation node-cap issue remains: A/C/D each have 178/180 fully consistent weighted HGs, B has 177/180. All remain in metrics. Checkpoint signatures show equal architecture; parameter count follows the common model config and input width. The hybrid loader adds source-file routing and cache identity, not a new coarsening algorithm or HiGen model component.', '',
'## Reproduction, files and timings','',
'```sh',
'OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -B -m scripts.prepare_imdb --config configs/imdb_hierarchy_sensitivity/higen_imdb_swap_C_seed51101.yaml --report-dir reports/imdb-hierarchy-swap/C',
'OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -B -m scripts.prepare_imdb --config configs/imdb_hierarchy_sensitivity/higen_imdb_swap_D_seed51101.yaml --report-dir reports/imdb-hierarchy-swap/D',
'OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -B -m scripts.run_imdb_hierarchy_swap',
'OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/higen-matplotlib .venv/bin/python -u -B -m scripts.analyze_imdb_hierarchy_swap',
'.venv/bin/python -B -m scripts.report_imdb_hierarchy_swap',
'```', '',
'Run commands were executed from repository root with the existing Apple Silicon Python 3.10 CPU environment. Preprocessing audits and cache manifests are under `C/` and `D/`; exact training/generation/evaluation argv, exit codes and wall times are in `commands.json`. Six new models required **'+f'{sum(c["seconds"] for c in commands if c["log"].endswith("-train.log")):.2f}'+' seconds of training** and **'+f'{sum(c["seconds"] for c in commands):.2f}'+' seconds for all 18 run/evaluation commands**, plus hybrid cache validation. New updates total 7,560; the four-configuration analysis includes 15,120 archived-plus-new optimizer steps. First/last losses and per-run validity details are in `results.json`; no model or source artifact from A/B was rewritten. Plots: [paired-quality.png](paired-quality.png), [generated-structure.png](generated-structure.png). Machine-readable results: [per-seed.csv](per-seed.csv), [results.json](results.json).']
(OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
print('Wrote',OUT/'REPORT.md')
