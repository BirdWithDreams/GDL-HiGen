# HiGen reproducibility experiment log

Research question: **How does the structural organization of a graph dataset
affect the quality of hierarchical graph generation?** Branch: `new-datasets`.
Entries preserve historical artifacts; no automatic commits or pushes.

## Shared methodological decisions

- Native Apple Silicon CPU environment: Python 3.10.22, PyTorch 2.8.0, PyG 2.6.1.
- Current baseline is the existing smoke-width HiGen: CustomGatedGCN+Transformer,
  eight GPS layers, width 16, six-component mix_multinomial, SignNet/RWSE/Cycles,
  BFSDC ordering, two-level SC0, original NumEdges/mode/approximate-mode sampler.
- SC0 retains its cluster-count search and 1,000 initializations; explicit seeds.
  Namespaced caches include generation, split, coarsening parameters and sources.
- Disjoint deterministic splits; generation PMF/degree/node statistics fit on
  training data only. Fixed final checkpoints; no test-based model selection.
- Preserve weighted outputs. Evaluate binary positive-edge projections retaining
  all nodes, without size forcing, graph rejection, deduplication or resampling.
- Primary metrics are biased per-graph histogram MMD², Gaussian-TV convention
  `exp(-TV²/2)`, sigma=1, normalized degree histograms and 100 clustering bins [0,1].
- Sampling seeds set once per model after load, never reset between graphs.
  Mode-based choices may cause genuine duplicates or constant generated sizes.
- Sample SD across run-level metrics uses ddof=1; distinguish training/sampling
  seed variation from uncertainty across source cohorts or graph families.

## Completed investigations — 2026-11-13

| Study | Source / budget / generation | Main results | Detailed record |
|---|---|---|---|
| CPU smoke | Three handcrafted HGs; one epoch; three generated graphs | Pipeline and hierarchical validity verified; environment/generation bug fixes documented | [Smoke report](reports/macos-smoke-2026-11-13/REPORT.md) |
| WS integration | n=30, k=4, p=0/0.1/1; 30 samples each; p=0.1 trained one epoch; 24/3/3 split | p=0.1 degree/clustering MMD² 0.25244/0.41429; generated N=22, not forced to 30 | [Integration report](reports/ws-integration-2026-11-13/REPORT.md) |
| WS preliminary comparison | Same three conditions; 30 graphs; 20 epochs / 240 updates; one model seed; 30 generated/model | p=0: 0.77041/0.78694, N=52; p=0.1: 0.36334/0.39640, N=39; p=1: 0.04609/0.06904, N=34 | [Preliminary report](reports/ws-preliminary-2026-11-13/REPORT.md) |
| WS multi-seed validation | 120 graphs/condition; 84/12/24; 30 epochs / 1,260 updates/model; three training seeds/condition; 60 generated/model | Mean degree/clustering MMD²: p=0 0.67228/0.76335; p=0.1 0.25145/0.31488; p=1 0.02886/0.02676. All 540 generated HGs valid and connected | [Multi-seed report](reports/ws-multiseed-2026-11-13/REPORT.md), [seed CSV](reports/ws-multiseed-2026-11-13/per-seed.csv), [protocol](reports/ws-multiseed-2026-11-13/PROTOCOL.md) |

WS multi-seed degree MMD² mean ± sample SD: **0.67228 ± 0.06899**, **0.25145 ±
0.07711**, **0.02886 ± 0.01729**. Clustering: **0.76335 ± 0.03924**, **0.31488 ±
0.16243**, **0.02676 ± 0.01395**, in p=0/0.1/1 order. The observed ranking survives
seed variation, but is not a universal or causal result. p=0 is a degenerate ring
lattice, not 120 distinct structural examples. Generated size is a soft-conditioned
outcome under the multinomial mass-stopping path; its mismatch remains reported.
Dataset size, updates and seeds changed together between studies; finite-reference
MMD bias also changes. Three seeds and one cohort per condition limit inference.

Historical WS configurations remain in `configs/higen_ws_*.yaml`,
`configs/ws_preliminary/`, and `configs/ws_multiseed/`. Detailed reports preserve
the exact raw/split/coarsening/training/sampling seeds, source fingerprints,
environment, commands, checkpoints, weighted outputs, validity and diversity.
Do not regenerate reports in place when adding a new investigation.

## Planned next investigation — Barabási–Albert

BA n=30, m=2, 120 independently seeded samples; fixed 84/12/24 split, unchanged
baseline, SC0 and metric settings. First a bounded preprocessing/training/generation
integration check; then three independent 30-epoch runs and 60 generated/model.
Record maximum degree and degree-tail diagnostics alongside the shared metrics.
BA and WS differ in multiple properties, including edge count (default BA has 56
edges versus WS 60), so any difference cannot be attributed to hubs alone.

## Completed BA investigation — 2026-11-13

The plan above completed without architecture, likelihood, ordering, coarsening
or sampler-policy changes. All 120 BA graphs were preserved; the separate short
integration gate and three full 30-epoch models passed. Full budget: **3,780 updates**
(1,260/model), 60 generated/model; all **180/180** HGs valid and connected, with
60 distinct binary topologies per run. Historical WS artifacts remain unchanged.

BA degree MMD²: **0.08513 ± 0.04535**; clustering MMD²: **0.06115 ± 0.01325**.
Generated N: **33.33 ± 1.53**; mean degree: **3.20259 ± 0.11830**. SDs are sample
SD across three model/sampling-seed run means. These means lie between WS p=1
and p=0.1, but this is a graph-family comparison, not evidence of a hub-only effect.
Generated maximum degree averages 15.07 versus 13.13 in the held-out BA graphs;
hub concentration and size calibration remain imperfect. No node-count forcing.

[BA report](reports/ba-multiseed-2026-11-13/REPORT.md) ·
[per-seed results](reports/ba-multiseed-2026-11-13/per-seed.csv) ·
[fixed protocol](reports/ba-multiseed-2026-11-13/protocol.json).

## Completed IMDB-BINARY investigation — 2026-11-13

Original uncleaned TU Dortmund IMDB-BINARY downloaded via PyG TUDataset. The
1,000-graph catalog has N=12–136 and E=26–1,249; all graphs are connected and
loop-free. No dataset-specific license was supplied in the downloaded files or
TU listing; redistribution permission remains unverified. No classification
labels or source/artificial node features enter HiGen.

Uniform seeded selection of 120 source identities (seed 341000), 84/12/24 split
(seed 2026), no LCC reduction or deduplication. Full catalog has 537 exact topology
classes; selection has 99. Six test sources match training topology (five shared
classes / 17 cross-split pairs), despite disjoint IDs; generalization is therefore
not topology-disjoint. Source relabeling and SC0 preserve the selected graphs.

Same HiGen method and 30-epoch / 1,260-update budget, three model seeds and 60
outputs/model. Dataset input capacity is training-only max N=55 rather than the
synthetic width 30 (400 extra input-projection parameters; hidden architecture
unchanged). Degree MMD² **0.24574 ± 0.07480**, clustering **0.20566 ± 0.04947**;
generated N **22.12 ± 2.02**, mean degree **4.37853 ± 0.76841**, density
**0.22623 ± 0.05576** versus held-out **0.52298**. All 180 binary outputs are connected,
but only **178/180** weighted HGs are consistent: two dense-root samples hit the
existing community-node cap with edge mass unspent. All outputs remain in metrics;
no size forcing, graph replacement, cap change or post-hoc mass repair.

IMDB degree discrepancy is similar to WS p=0.1; clustering is lower, while both
exceed BA/WS p=1 means. Variable size, high density/transitivity, duplicates and
capacity differences prevent a causal real-world-versus-synthetic attribution.
Investigate topology-disjoint evaluation and a separately declared termination/
cap ablation using validation before further claims. Historical results preserved.

[IMDB report](reports/imdb-binary/REPORT.md) ·
[per-seed results](reports/imdb-binary/per-seed.csv) ·
[generation failures](reports/imdb-binary/generation-issues.json).

## Cached SC0 hierarchy analysis — 2026-11-13

Analyzed all 84 cached training hierarchies for each of five conditions without retraining or rewriting artifacts. Verified coarse child assignments against leaf parent labels and exact edge-weight aggregation. WS p=0 has modularity 0.550 but the poorest MMD²; WS p=1 has modularity 0.371 and the best MMD². Small three-graph/condition SC0 seed pilot found ARI 0.356 for symmetric WS p=0 and 0.411 mean for IMDB, versus 1.000 for the other three conditions. The pilot is descriptive; graph size and density differ substantially for IMDB. Details, full table, commands, plots and controlled next experiment: [hierarchy analysis](reports/hierarchy-analysis/REPORT.md).

## WS p=0 hierarchy sensitivity — 2026-11-13

Phase-1 SC0 seed screen on existing p=0 training source IDs 53, 42, 16 used seeds 7001–7006, original K=3..7 search and n_init=1000. Pairwise ARI varied 0.275–1.000 (mean 0.549), but all 45 seed pairs were equivalent under ring rotation/reflection and had isomorphic weighted coarse graphs. Every partition had five communities of six, within/between edges 45/15 and modularity 0.550. All 84 archived training HGs have the same coarse-weight signature. Thus seed variation moves boundaries on the symmetric ring without producing a substantively different hierarchy in this screen. The conditional retraining experiment was not launched. See [phase-1 report](reports/hierarchy-sensitivity/REPORT.md) and [full seed-pair results](reports/hierarchy-sensitivity/phase1.json).

## IMDB-BINARY SC0 hierarchy sensitivity — 2026-11-13

A training-only, 12-graph SC0 screen using base offsets 2718, 7001 and 7002 found nonisomorphic weighted coarse graphs for three selected sources. The matched full-cache comparison of archived offset 2718 versus offset 7001 found nonisomorphic weighted coarse graphs for **14/84** training sources, with unchanged original TU source IDs, split, training-only network capacity, BFSDC order and HiGen method. Three new offset-7001 models were trained with the same model/sampling seeds as the archived baseline, 30 epochs and 1,260 optimizer steps per model. Sixty outputs per model were evaluated against the same 24 held-out sources using the unchanged binary-projection MMD² convention. Degree MMD² was **0.26177 ± 0.07972** at offset 7001 versus archived **0.24574 ± 0.07480**; clustering MMD² was **0.37911 ± 0.12186** versus **0.20566 ± 0.04947**, higher for all three paired training seeds. Alternative weighted hierarchy validity was 177/180 versus archived 178/180; all outputs remain in metrics and original weighted artifacts remain unchanged. This is a local coarsening-seed sensitivity result, not proof that one partition statistic causes performance differences. See [detailed report](reports/imdb-hierarchy-sensitivity/REPORT.md), [phase-1 seed screen](reports/imdb-hierarchy-sensitivity/phase1.json) and [per-seed results](reports/imdb-hierarchy-sensitivity/results.json).

## IMDB hierarchy triangle and edge-budget mechanism audit — 2026-11-13

Read-only paired analysis of all 84 archived IMDB training graphs under SC0 offsets 2718 and 7001. The two caches have identical source-ID order, splits, input capacity and byte-identical raw graph pickles. Every source retains its total triangle count. The 14 weighted-coarse-nonisomorphic pairs account for every measured change in community-size distribution, internal/between edge budgets and triangle placement; the other 70 pairs have identical measured allocation summaries even though node membership may differ. Offset 7001 moves on average 1.18 edges and 13.75 triangles per source from within to between-community placement. Changes are concentrated in dense sources and mixed in sign. Existing generated artifacts show mean local clustering 0.621 ± 0.022 (2718) versus 0.439 ± 0.155 (7001), alongside clustering MMD² 0.20566 ± 0.04947 versus 0.37911 ± 0.12186. The proposed edge-budget mechanism remains a hypothesis. A source-local hierarchy-cache swap restricted to the 14 structurally changed training graphs is the next discriminating intervention. Full paired source statistics, generated-triangle data, plots and commands: [mechanism report](reports/imdb-hierarchy-mechanism/REPORT.md).

## IMDB-BINARY hierarchy group-swap experiment — 2026-11-13

Four matched conditions isolate groups of archived SC0 hierarchy changes: A uses offset 2718 for all 84 training graphs; B uses 7001 for all; C swaps only the 14 training sources with nonisomorphic weighted coarse graphs to 7001; D swaps only the other 70 to 7001. New C/D caches have distinct identities and byte-exact source hierarchy origins; source IDs, 84/12/24 split, raw held-out references, HiGen model configuration and input width are unchanged. Archived A/B validation/test HG files differ, but the runner uses neither for training, training-only generation-statistic fitting nor fixed epoch-30 checkpoint selection. C/D use A validation/test HGs. Three matched training seeds per condition; C/D each completed 30 epochs, 1,260 optimizer updates/model and 60 generated graphs/model. Mean clustering MMD²: A **0.20566 ± 0.04947**, B **0.37911 ± 0.12186**, C **0.37722 ± 0.11800**, D **0.31194 ± 0.08142**. Paired mean increases versus A are +0.17344 (B), +0.17156 (C) and +0.10628 (D); C has the larger isolated group effect. The mean interaction contrast B−C−D+A is −0.10439 on the MMD² scale. All 720 generated binary graphs are connected; weighted hierarchy consistency is A 178/180, B 177/180, C 178/180, D 178/180, with every output retained in metrics. This local comparison isolates groups of HG changes, not triangle placement alone, and three seeds do not establish generality. Detailed configurations, commands, per-seed metrics, plots, validity and caveats: [swap report](reports/imdb-hierarchy-swap/REPORT.md).

## Final IMDB training-representation audit — 2026-11-14

Read-only audit of actual archived `HigenData.__getitem__` and PyG collation for the 70 coarse-isomorphic pairs, using three controlled RNG resets. Of 70 pairs, 26 have exact matching numeric/tensor forward-boundary inputs (matching NaN padding treated equal), 43 differ in edge/candidate array order but preserve canonical weighted edge/target mappings, and source 968 has a changed labeled cross-community target mapping. All paired dataset-local sampling RNG post-states match. Initial materialized model hashes match across A/B/C/D within each training seed. Full historical batch trajectories were not logged and cannot be verified retrospectively; the audit uses isolated one-graph collation rather than replaying all original minibatches. D is a complete representation change, not an identical-input or pure-coarse-structure control. Existing swap conclusions remain valid at that scope; no new training is required. [Final tensor audit](reports/imdb-tensor-audit/REPORT.md).

## Planned extended convergence study — preparation complete, 2026-11-20

Prepared terminal-owned fresh runs for WS p=0 and IMDB A/B (SC0 offsets 2718/7001), using the exact archived HG/source/split files. Nine planned models use historical seeds, unchanged architecture/capacity within each comparison, Adam LR 0.0005 and the original effectively inactive MultiStepLR milestone. Maximum 1,000 epochs, 42 updates/epoch, 42,000 updates/model; early stopping disabled. Old epoch-30 checkpoints lack RNG/sampler state, so they are not described as exactly resumable. All nine fresh initialized-parameter hashes match the historical runs. Independent generation/evaluation is predefined at epochs 30/100/200/400/600/800/1000, 60 outputs/model, unchanged raw test references and metric convention.

New standalone `scripts.extended_training` implements atomic complete-epoch checkpoints (latest every epoch, designated every 50 plus epoch 30), full optimizer/scheduler/RNG restoration, graceful SIGINT handling, separate fixed-RNG sampled dev loss every 10 epochs, epoch logs/CSV histories, evaluation/aggregation/plots and historical-file verification. It does not invoke cache rebuilding or alter core HiGen behavior. The final bounded smoke harness uses 25 updates in separate private directories and verifies exact tested CPU state/loss continuation, validation isolation, and nine valid generated smoke HGs across the three conditions. Aggregation/plot tests use explicitly labeled archived-data fixtures only. All 762 pinned historical artifacts verify unchanged. **No full extended-training run has been launched; the user will execute them from their Mac terminal.** See [execution guide](reports/extended-training/README.md), [inspection](reports/extended-training/INSPECTION.md), [preparation evidence](reports/extended-training/PREPARATION_REPORT.md), and [run manifest](reports/extended-training/experiment-manifest.json).

## Planned extended-study policy revision — conservative early stopping, 2026-11-20

At the user's request, the unstarted extended protocol now uses validation every 50 epochs, a minimum of 300 completed epochs and a 1,000-epoch cap. Meaningful improvement is a relative decrease of at least 0.1% from the previous raw best dev loss. Patience is 150 epochs since the last meaningful improvement; training loss/trend does not gate stopping. Best raw loss, best epoch, last meaningful epoch and termination reason are checkpointed with optimizer/RNG state. Best/final aliases preserve numbered periodic and designated snapshots. Nonfinite dev loss fails explicitly. Evaluation discovers existing comparison/best/final epochs, and aggregation uses actual observed epochs. This is an explicit validation-based methodological change from the earlier fixed-budget plan, not a claim of convergence. Isolated policy and six-update controller/resume tests passed; no full model was launched. Original plan preserved in `reports/extended-training/protocol-history/`; current rules/commands: [extended guide](reports/extended-training/README.md).
