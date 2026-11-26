# Barabási–Albert multi-seed HiGen investigation — 2026-11-13

## Outcome and comparison

Research question: **How does the structural organization of a graph dataset affect
the quality of hierarchical graph generation?** This adds preferential-attachment
BA graphs to the archived WS investigation. All three fixed BA models completed;
no commit/push and no historical result replacement. The architecture and primary
metric implementations are unchanged.

| Dataset | Degree MMD² ↓ | Clustering MMD² ↓ | Generated nodes | Generated mean degree |
| --- | --- | --- | --- | --- |
| WS p=0.0 | 0.67228 ± 0.06899 | 0.76335 ± 0.03924 | 42.00000 ± 8.00000 | 2.27692 ± 0.21867 |
| WS p=0.1 | 0.25145 ± 0.07711 | 0.31488 ± 0.16243 | 33.66667 ± 1.15470 | 3.16493 ± 0.25360 |
| WS p=1.0 | 0.02886 ± 0.01729 | 0.02676 ± 0.01395 | 32.33333 ± 1.15470 | 3.54929 ± 0.17424 |
| BA n=30,m=2 | 0.08513 ± 0.04535 | 0.06115 ± 0.01325 | 33.33333 ± 1.52753 | 3.20259 ± 0.11830 |

Mean ± **sample SD (ddof=1)** across three run-level results. Node count and degree
first average each run's 60 outputs. These are between-model/sampling-seed SDs, not
confidence intervals or uncertainty across source cohorts. BA and WS models each
use 30 epochs / 1,260 updates, 84/12/24 splits, and 60 outputs/model.

## Complete individual BA results

| Train seed | Sampling seed | Degree MMD² | Clustering MMD² | Nodes mean (SD) | Mean degree | Mean clustering | Valid / 60 | Topology classes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 41101 | 541101 | 0.117557 | 0.072758 | 35.000 (0.000) | 3.06952 | 0.14527 | 60 | 60 |
| 42202 | 542202 | 0.033312 | 0.063979 | 32.000 (0.000) | 3.29583 | 0.12338 | 60 | 60 |
| 43303 | 543303 | 0.104533 | 0.046708 | 33.000 (0.000) | 3.24242 | 0.27938 | 60 | 60 |

| Seed | Node range | Node W1 | Binary edges mean | Connected | Weight mass mean | Max edge weight |
| --- | --- | --- | --- | --- | --- | --- |
| 41101 | 35–35 | 5.000 | 53.717 | 100.0% | 56.00 | 2.0 |
| 42202 | 32–32 | 2.000 | 52.733 | 100.0% | 56.00 | 2.0 |
| 43303 | 33–33 | 3.000 | 53.500 | 100.0% | 56.00 | 2.0 |

All 180/180 BA outputs pass weighted HG checks.
All 180/180 binary outputs are connected.
No output was filtered, size-matched, deduplicated, binarized in place, padded or
forced to 30 nodes. Per-graph results, degree histograms and community diagnostics
are in the evaluation JSONs. [per-seed.csv](per-seed.csv), [aggregate.json](aggregate.json)
and [per-run-details.json](per-run-details.json) preserve full precision.

## Dataset, preprocessing and integrity

`networkx.barabasi_albert_graph(n=30,m=2,seed=241000+sample_id)` for IDs 0…119, with
the NetworkX default **star on m+1 nodes** as initial graph. Exactly one call/seed,
no retries, resampling or component removal. All 120 graphs are connected with
30 nodes and **56 edges**, mean degree **3.733333**, not WS's 60 edges/degree four.
This was verified against installed NetworkX 3.4.2; its behavior agrees with the
[official BA generator documentation](https://networkx.org/documentation/stable/reference/generated/networkx.generators.random_graphs.barabasi_albert_graph.html).
No custom initial graph was chosen to equalize edge counts.

Source cohort descriptors (120 graphs, graph-wise averages): clustering
0.24416; within-graph degree SD
2.65357; max degree 12.74167;
degree Gini 0.32411; actual SC0 community count
4.925, largest community
9.242, modularity
0.34168. Complete per-source properties and
hub/community descriptors: [manifest.json](manifest.json), [dataset-audit.json](dataset-audit.json).

SC0 is unchanged: two actual levels, K=3…7 for these 30-node graphs, n_init=1000,
modularity selection, seed 2718+sample_id; BFSDC and one canonical order. Every
reconstructed source leaf is isomorphic to the raw graph with unit weights, and
every HG has exact coarse/leaf weight consistency. No synthetic demo HG path.
Preprocessing/audit took 116.18 s, excluding initial interpreter startup.

BA cache ID **3124433ea041b3e0**, rooted at `data/ba/ba120_n30_m2/3124433ea041b3e0`. Identity covers
generator/default initialization, n/m/count/raw seeds, split and coarsening settings,
ordering, preprocessing sources and dependency versions. All model seeds share
this one cohort/cache; the model and sampling seeds are not part of dataset identity.
Manifest mismatches fail explicitly; overwrite really rebuilds selected HGs.

Disjoint split: `RandomState(2026).permutation(120)`, 84/12/24 slices:

- train (84): `53,42,16,61,46,116,90,41,10,74,105,71,67,34,78,18,117,65,104,52,50,118,4,39,119,108,8,44,84,110,75,94,13,92,66,109,21,45,23,97,82,5,95,85,19,72,57,30,111,91,43,83,0,15,93,98,59,62,80,87,107,63,86,100,14,12,88,11,22,58,32,101,81,55,31,35,49,24,9,37,36,3,89,64`.
- dev (12): `40,106,70,99,113,79,47,73,17,60,68,25`.
- test (24): `38,48,33,20,102,103,7,96,27,114,54,2,112,76,69,51,28,29,115,77,56,26,6,1`.

Actual loaded HG IDs match these indices in both training and generation. PMF,
degree/root/size statistics and sparsity ratios fit only the 84 training graphs.
Test references never enter model fitting or checkpoint selection. SC0 is applied
independently per source graph. Validation is unused for this fixed-budget design;
only final epoch 30 is evaluated after all three training/generation jobs finish.

## Integration gate before full experiments

A separate six-graph cohort (seeds 9241000…9241005) uses a 4/1/1 split. First two
graphs passed actual fresh SC0 preprocessing/isomorphism/HG checks in 3.65 seconds.
Then one epoch trained two steps with finite losses **2.3784056, 2.3083699** and
generated three valid HGs. Integration evaluation used its **validation** sample,
not the 120-graph experiment's test set. Full dispatch required
`integration-gate.json` to pass. No full-budget run began before this gate.

## Training, sampling, runtime and reproducibility

Same model dictionary and optimizer configuration as archived WS multi-seed:
smoke-width CustomGatedGCN+Transformer, eight GPS layers, width 16, six-component
mix_multinomial, SignNet/RWSE/Cycles, BFSDC and original NumEdges/mode/approximate-mode
sampler. Adam LR=0.0005, batch two, five sampled subgraphs, zero workers, no AMP,
one CPU OMP/OpenBLAS thread. No architectural, likelihood or permutation changes.

Training seeds **41101,42202,43303**; sampling seeds **541101,542202,543303**. All
initialized materialized-parameter hashes differ. Each sampling seed is set once
after checkpoint load; RNG state advances continuously through 60 graphs with no
per-graph reset. Genuine duplicates under the existing sampler are retained.
Independent draws need not be unique; modal decisions remain part of the method.

| Seed | Updates | Epoch 1 NLL | Epoch 30 NLL | Training method s | Training process s | Generation process s |
| --- | --- | --- | --- | --- | --- | --- |
| 41101 | 1260 | 2.22594 | 1.12041 | 57.93 | 62.18 | 7.90 |
| 42202 | 1260 | 2.19836 | 1.13571 | 58.63 | 62.69 | 7.20 |
| 43303 | 1260 | 2.23952 | 1.11983 | 58.26 | 62.24 | 8.10 |

Full-budget optimization totals **3,780 updates**, plus two separate integration
steps. All step losses are finite. Primary subprocess total (full preprocessing,
three training/generation jobs and three evaluations): **332.93 s**.
Training methods total **174.81 s**, already
included in process times; do not double-count them. Representative replay took
7.73 s. Exact stage timings/argv/exit codes: [commands.json](commands.json).
Each primary command is bounded to 300 s, evaluation to 60 s, and runs sequentially.
No failed run or remedy was silently excluded.

All three metrics sets recomputed exactly on unchanged weighted files. Representative
seed 41101 reproduced all 60 serialized outputs byte-for-byte;
replays are not counted as additional evaluation draws. [replay.json](replay.json)
and per-run details record fingerprints, RNG continuity and checkpoint/output hashes.
This does not establish cross-platform training identity or repeat training of a
fixed seed. Exact environment is in `environment.txt` / `platform.txt`; no packages
were installed/upgraded for BA.

## Evaluation and hubs

The existing shared evaluator (historical CLI name `scripts.evaluate_ws`) routes to
the appropriate BA/WS cache. It uses the **unchanged** binary positive-edge projection
and primary comparison functions from `utils/structural_metrics.py`. Every node is
retained; original weighted HGs remain untouched. Validate positive finite integer
weights, two nonempty undirected levels, leaf loop prohibition, parent memberships,
and exact coarse/leaf weight aggregation before reporting validity. All outputs
remain in topology metrics even if marked invalid; none failed here.

Degree MMD² uses normalized per-graph degree histograms on common integer support;
clustering MMD² uses 100 fixed bins on [0,1]. Biased estimator including diagonals:
`mean K(real,real)+mean K(gen,gen)-2 mean K(real,gen)`, with
`K=exp(-TV²/(2*sigma²))`, TV=L1/2, sigma=1. All 24 test references and all 60 generated
graphs have equal graph weight. No metric bandwidth/bin tuning using test results.
Node W1 is in nodes; mean degree is per-graph 2E/N averaged over graphs; clustering
is unweighted; connectivity is the connected-graph fraction.

Descriptive hub diagnostics were fixed before full results: graph maximum degree,
maximum/(N−1), degree q90, fractions of nodes with degree ≥8 and ≥12, degree-mass
share at degree ≥8, top ceil(0.1*N) degree share, Gini and Freeman centralization.
CCDF curves are graph-wise P(D≥k), averaged equally over graphs, not pooled over
unequal graph sizes. There is **no fitted power-law exponent** or claim that 30-node
graphs establish asymptotic scale-free behavior.

| Set / seed | Mean max degree | Normalized max degree | P(D≥8) | P(D≥12) | Top-decile degree share | Degree Gini | Degree centralization |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BA test (24) | 13.12500 | 0.45259 | 0.08889 | 0.03611 | 0.28051 | 0.32597 | 0.34698 |
| 41101 | 16.85000 | 0.49559 | 0.08476 | 0.05095 | 0.41079 | 0.43845 | 0.42987 |
| 42202 | 13.50000 | 0.43548 | 0.05208 | 0.03021 | 0.30895 | 0.31452 | 0.35111 |
| 43303 | 14.85000 | 0.46406 | 0.12121 | 0.05253 | 0.44050 | 0.44514 | 0.38614 |

Across BA model seeds, mean maximum degree is 15.06667 ± 1.68548,
fraction degree≥8 is 0.08602 ± 0.03458, and degree Gini is
0.39937 ± 0.07356. These diagnostics reveal hub reproduction more directly
than the full degree histogram alone. Maxima, absolute thresholds and the number
of top-decile nodes are influenced by generated node count; normalized measures
are provided alongside, without erasing size mismatch.

The mean degree MMD² lies below WS p=0.1 but above WS p=1; the same is true for
clustering MMD². Degree ranges overlap the p=1 seed results, so the aggregate
ordering should not be treated as a reliable single-model ranking. BA generated
mean degree 3.203 is below the reference 3.733,
while its mean maximum degree exceeds the held-out 13.125. Gini and top-decile
degree share also tend to exceed the reference: some hub concentration is
reproduced, but it is unevenly calibrated across seeds. The top-decile comparison
has an extra caveat: generated N=32–35 selects four top nodes by ceil(0.1*N), while
real N=30 selects three. The normalized maximum and Gini avoid that rounding rule.
Mean generated clustering also varies substantially across models; a low histogram
MMD alone is not complete evidence of accurate hub or community reproduction.

Structural diversity uses exact binary isomorphism classes, with WL hashes only
for candidate bucketing; labeled weighted uniqueness is recorded separately.
Class occupancies are in per-run details. Constant node counts or repeated
topologies are observed outcomes, not seed-reset artifacts. Generation traces
retain correct root N=30 and BA mass=56; multinomial mass-stopping does not impose
an exact total leaf-node count. No size or weight reconstruction rule was modified.

![BA versus WS](comparison.png)

![BA losses and degree tails](training_hubs.png)

## BA versus WS: interpretation limits

The comparison table places BA next to the existing WS estimates under the same
model, epoch/update budget, source/split counts, generation count and primary
metric settings. BA and WS are **different graph families**, not a controlled
hub-only intervention: mean degree/edge count (56 versus 60), triangles, degree
variance, community organization and growth construction all differ. Training and
sampling seed numbers also differ, so these are not paired runs. Data-derived
per-level loop bounds use training HGs as before and can differ with organization.
A quality difference cannot be attributed to hubs alone or SC0 alone.

One shared BA source cohort/split and three model seeds quantify only conditional
model/sampling variation. Sample SD is imprecise with three models. Finite-reference
biased MMD, mode-based sampling, node-count mismatch and weighted-to-binary projection
all limit conclusions. p=0 WS remains one deterministic topology; it is not comparable
to 120 distinct structural examples. Retrospective WS hub diagnostics use **read-only
archived artifacts**, written only into this BA report (`ws-retrospective-hubs.json`);
historical WS primary metrics/reports are not regenerated or edited.

## Exact commands and artifacts

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR=/tmp/higen-matplotlib
.venv/bin/python -u -B -m scripts.prepare_ba --config configs/ba_multiseed/higen_ba_integration.yaml --limit 2 --rebuild
.venv/bin/python -u -B main.py -c configs/ba_multiseed/higen_ba_integration.yaml --gpu -1 --tag integration
.venv/bin/python -u -B main.py -c exp/ba_integration/ba6_n30_m2_integration/-integration/config.yaml --gpu -1 --test --model_name 1 --tag generation
.venv/bin/python -B -m scripts.evaluate_ws --config configs/ba_multiseed/higen_ba_integration.yaml --generated exp/ba_integration/ba6_n30_m2_integration/-integration/-generation/gen_graphs_epoch_0000001.pickle.xz --split dev --hub-diagnostics
.venv/bin/python -B -m scripts.test_ba_integration
.venv/bin/python -B -m scripts.test_ws_integration
.venv/bin/python -B -m scripts.test_ws_multiseed
.venv/bin/python -B -m scripts.check_ba_integration
.venv/bin/python -u -B -m scripts.run_ba_multiseed
.venv/bin/python -u -B -m scripts.analyze_ba_multiseed
.venv/bin/python -B -m scripts.verify_ba_multiseed
.venv/bin/python -B -m scripts.report_ba_multiseed
```

Output redirections are the named logs/JSON files in this report directory. The
full driver records exact subprocess argv and performs full preparation with
`scripts.prepare_ba --config configs/ba_multiseed/higen_ba_seed41101.yaml --report-dir reports/ba-multiseed-2026-11-13`.
Each model uses its corresponding config/seed tag, then the saved config and
`--test --model_name 30 --tag generation60`. Evaluation adds `--hub-diagnostics`.
The driver refuses existing run directories to avoid accidental overwrite.

Local original artifacts are under `exp/ba_multiseed/ba120_n30_m2/-seed<seed>/`
(checkpoint/config/losses), `-generation60/` (weighted pickle.xz), and `-replay60/`
(representative replay). Raw graphs and HGs are under the manifest's `data/ba/`
namespace. They are ignored by Git but retained on disk. Complete configuration
values: `configs/ba_multiseed/` and archived `seed*-checkpoint-config.yaml`.

## Change log and historical preservation

- Created `EXPERIMENT_LOG.md` before implementation to preserve the research
  question, WS design/results/limits and links. Historical WS configuration/report
  contents and weighted outputs/checkpoints are fingerprinted. **218
  historical files are verified unchanged**, including the original reports/CSVs.
  Copies of the three shared source files changed for BA are in `source-before-ba/`.
- Added `utils/dataset/barabasi_albert.py`: configurable ordinary BA generator,
  raw/manifest storage, deterministic splits, namespaced SC0 HG cache, no filtering.
  Reuses existing HG conversion, split and raw-statistics helpers.
- Added `utils/dataset/synthetic_cache.py`; extended dataset dispatch and runner's
  supported-generator checks so BA receives the same loading/provenance/training
  path as WS. No model computations changed. The added dispatcher source changes
  future WS cache fingerprints by design; historical namespaces and artifacts
  remain intact and are not silently reused under a changed fingerprint.
- Added `utils/hub_metrics.py`; the existing evaluator now uses family-aware cache
  routing and optional hub diagnostics. Primary metric code/kernel remains unchanged.
- Added BA integration/full configs, preparation/test/driver/analysis/replay/report
  scripts, `.gitignore` entry for BA caches, README/log documentation. Distinguish
  the two-step integration gate from the three full-budget runs.

No scientific architecture, backbone, likelihood, ordering, coarsening algorithm,
initialization count, sampler policy, node constraint, learning rate or augmentation
setting was changed. No fatal errors/remedies were required. Nonfatal inherited
warnings remain for optional Lightning, list-based indexing deprecated after
PyTorch 2.8, and unspecified meshgrid indexing. Three BA-specific contract tests,
five WS regression contracts, actual source/HG audits, integration gate and
three full-run audits all pass.
The two-graph cache audit additionally verifies that matching hierarchies are reused
without rewriting and that forced fresh SC0 rebuilds exactly reproduce the originals.
The gate was initially checked inline before dispatch; `check_ba_integration`
repeats the equivalent check as a reusable command after completion.

## Next scientific steps

Use a preregistered **degree-preserving rewiring control** on BA graphs to vary
clustering/community organization while retaining each degree sequence; separately
vary hub concentration with edge/node counts controlled. Preserve connectedness
handling explicitly rather than silently conditioning a source distribution.
Replicate source cohorts and use at least five model seeds before inference.
Report hub-tail/size/diversity diagnostics jointly with MMD; the present family
comparison does not isolate a hub effect. A separate sampling-policy ablation
(existing approximate mode versus stochastic sampling) may clarify collapse, but
was not applied here. Do not force N=30 or claim a power-law exponent from these
small graphs. Scale nodes only after tiny preprocessing/training timing pilots.
