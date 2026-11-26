# IMDB-BINARY HiGen investigation — 2026-11-13

## Outcome

Research question: **How does the structural organization of a graph dataset affect
the quality of hierarchical graph generation?** Three models completed 30 epochs /
1,260 updates each and generated 60 graphs/model. All 180 outputs are retained in
metrics. **178/180 weighted HGs are consistent; all 180 binary graphs are connected.**
Two generation failures are explicitly diagnosed below, not hidden through replacement.
No automatic commit/push; historical synthetic reports/results are preserved.

| Dataset | Degree MMD² ↓ | Clustering MMD² ↓ | Generated N | Generated mean degree |
| --- | --- | --- | --- | --- |
| WS p=0.0 | 0.67228 ± 0.06899 | 0.76335 ± 0.03924 | 42.00000 ± 8.00000 | 2.27692 ± 0.21867 |
| WS p=0.1 | 0.25145 ± 0.07711 | 0.31488 ± 0.16243 | 33.66667 ± 1.15470 | 3.16493 ± 0.25360 |
| WS p=1.0 | 0.02886 ± 0.01729 | 0.02676 ± 0.01395 | 32.33333 ± 1.15470 | 3.54929 ± 0.17424 |
| BA | 0.08513 ± 0.04535 | 0.06115 ± 0.01325 | 33.33333 ± 1.52753 | 3.20259 ± 0.11830 |
| IMDB-BINARY | 0.24574 ± 0.07480 | 0.20566 ± 0.04947 | 22.12222 ± 2.01552 | 4.37853 ± 0.76841 |

Mean ± sample SD (ddof=1) across three run-level results; N/degree first average
each run's 60 graphs. SD is conditional model/sampling variability, not uncertainty
across source cohorts. Cross-dataset numbers do not identify a real-world-versus-
synthetic causal effect; n, density, triangles, edge counts, duplicates and input
capacity differ simultaneously.

## Dataset provenance and usage status

Downloaded using installed PyG **TUDataset 2.6.1**, `cleaned=False`,
`use_node_attr=False`, `use_edge_attr=False`, and no transforms/pre-filters:
`https://www.chrsmrrs.com/graphkerneldatasets/IMDB-BINARY.zip`.
The [TU collection](https://chrsmrrs.github.io/datasets/docs/datasets/) lists
IMDB-BINARY as 1,000 graphs, average 19.77 nodes/96.53 undirected edges, source [14].
The [TU bibliography](https://chrsmrrs.github.io/datasets/docs/bibliography/)
attributes it to Yanardag and Vishwanathan, **Deep Graph Kernels**, KDD 2015.
[PyG documentation](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.TUDataset.html)
distinguishes original and cleaned/non-isomorphic variants. The original variant
was intentionally used; cleaned=True would change the requested source distribution.

The extracted archive contains only adjacency, graph-indicator and classification-
label text files. **No dataset-specific license/README or explicit usage grant was
found in those files or the TU dataset listing.** Public benchmark access is not
treated as permission to redistribute or commercially reuse the data. Raw files
remain local/ignored by Git; license status is unresolved rather than assigned the
repository's code license. Current IMDb bulk-data terms are not assumed to be the
license of this historical TU-derived archive. Cite TU and the original source;
confirm terms with the provider before redistribution. Raw SHA256 fingerprints and
provenance are in `source-audit.json` and the selection cache manifest.

Only `num_nodes` and `edge_index` enter the NetworkX loader. Classification `y` and
any `x` are never copied, selected on, stratified on or passed to HiGen. No Constant,
OneHotDegree, labels or external/artificial node features are added. Existing HiGen
adjacency features and SignNet/RWSE/Cycles remain native model-derived structural
encodings. Downloading TU's label file for provenance does not use labels as targets.

## Catalog, selection, connectivity and preprocessing effects

The actual PyG graphs were compared exactly with the original TU adjacency and
graph-indicator files, including every node. Reverse adjacency entries are represented
once as undirected edges; PyG's directed edge count is twice our undirected E.
No raw self-loops or disconnected graphs were found. Known integer-node relabeling
preserves edge sets; every HG leaf is checked isomorphic to its selected source.

Min / mean / max:

| Property | Full original catalog (1000) | Selected cohort (120) |
| --- | --- | --- |
| nodes | 12.000 / 19.773 / 136.000 | 12.000 / 19.817 / 60.000 |
| edges | 26.000 / 96.531 / 1249.000 | 26.000 / 99.133 / 785.000 |
| density | 0.095 / 0.521 / 1.000 | 0.129 / 0.543 / 1.000 |
| degree_mean | 3.889 / 8.886 / 29.000 | 4.154 / 9.144 / 29.000 |
| average_clustering | 0.833 / 0.947 / 1.000 | 0.851 / 0.948 / 1.000 |

Selection is `RandomState(341000).permutation(1000)[:120]`, without replacement,
class stratification, graph-size restriction, deduplication or resampling. This seed
was fixed before examining selected distributions. All source IDs and exact
statistics are recorded. Largest-connected-component inspection found **zero
removed nodes and zero removed edges** across the entire catalog. Actual loading
uses `to_remove_minor_CG=False` and preserves topology; a future disconnected input
would fail visibly rather than be reduced silently. Raw graphs retain source_index
(zero-based TU order) and tu_graph_id=source_index+1. Node IDs are locally relabeled
without semantic attributes; graph identity is preserved in manifest and HG IDs.

### Duplicates and structural overlap

The full catalog has **537 exact isomorphism classes**, versus 825 distinct labeled
edge sets. The selected 120 graphs have **99 topology classes**. Exact grouping uses
size/edge/WL-hash candidate buckets followed by VF2++ isomorphism, not hash equality
alone. Two-second per-comparison bounds were used; **no unresolved comparisons**
remain (`isomorphism_exact=True`). Full class memberships are archived.

| Split pair | Shared topology classes | Source-ID pairs | Interpretation |
| --- | --- | --- | --- |
| train_dev | 5 | 10 | verified exact unweighted isomorphism |
| train_test | 5 | 17 | verified exact unweighted isomorphism |
| dev_test | 2 | 3 | verified exact unweighted isomorphism |

Splits are disjoint by source identity but **not topology-disjoint**. In particular,
six of the 24 test sources have an isomorphic counterpart in training: five shared
classes and 17 source pairs. Train/dev/test contain 74/12/23 distinct topology classes.
This prevalence is reported, not removed by changing the distribution or choosing
another seed. It limits claims about unseen-structure generalization.

## Splits, SC0, caching and model configuration

Use `RandomState(2026).permutation(120)`, disjoint 84/12/24 slices. Exact selected
source IDs and split positions are in `manifest.json`; source identities by split:

- train (84): TU zero-based source indices `277,159,272,364,427,188,943,398,650,404,999,596,169,455,369,982,767,487,710,441,87,470,800,241,185,94,240,658,593,987,719,77,16,817,334,374,307,922,525,189,873,790,325,51,474,371,688,625,63,820,804,511,123,530,247,393,743,362,611,25,228,373,766,636,821,152,672,400,291,562,566,542,128,268,100,521,60,644,523,70,420,968,888,490`.
- dev (12): TU zero-based source indices `358,676,814,191,211,928,335,903,285,288,73,410`.
- test (24): TU zero-based source indices `582,682,136,841,847,352,162,74,155,749,396,47,738,763,102,121,666,223,683,856,346,956,936,192`.

Model seeds **51101,52202,53303**, sampling seeds **551101,552202,553303**. Every run
uses the same cohort/cache/split. Actual loaded HG IDs and training/generation
provenance match the manifest. Only 84 training graphs fit PMF, root/degree/size
statistics, node loop bounds and sparsity ratios. Test references are used only
after all training/generation; fixed epoch-30 checkpoints, no held-out selection.

SC0 uses the original supported two levels and original sqrt(N)-based K search,
1,000 initializations and maximum modularity; per-source random_state is
2718+TU source_index. K varies with graph size, not a new clustering method.
All 120 HGs pass unit-weight leaf preservation and coarse/leaf consistency.
Preparation/audit took **64.42 s** (process time recorded separately).
Mean source SC0 communities 3.008, largest
community 10.183, modularity
0.25586. Generated greedy community diagnostics
refer to a different partition algorithm and are separately labeled in outputs.

Cache ID **156e72e4b6362d89**; identity includes original raw-file hashes,
exact selected IDs, selection/split/source coarsening seeds, component policy,
ordering, versions and preprocessing source hashes. A changed identity creates a
new namespace, not stale-HG reuse. Matching HGs are reused across the three models.

**Dataset-specific input capacity:** config max_num_nodes_all=`train_max` resolves
to **55**, the largest training graph, not selected test max 60 or full-catalog max
136. This sets the adjacency projection's input width. The same rule is used during
checkpoint loading. Native HiGen per-level loop limits remain training-derived
(leaf limit 56); no global generated-size forcing. Compared with fixed-n synthetic
width 30 this adds **400 input-projection parameters** (16×25); the backbone pattern,
hidden width, layers and likelihood remain unchanged. This required variable-size
configuration adjustment is a comparison limitation, not an undisclosed architecture
ablation. The model reports 211,613 initialized trainable parameters.

All `model` dictionary settings and optimizer settings otherwise match WS/BA:
CustomGatedGCN+Transformer, eight GPS layers, width 16, six-component mix_multinomial,
BFSDC, one canonical order, SignNet/RWSE/Cycles, NumEdges, existing mode/approximate-mode
sampler; Adam LR=.0005, batch two, five sampled subgraphs, no effective decay,
zero workers, CPU one OMP/OpenBLAS thread, no AMP. No TU classification features.

## Integration gate, implementation issues and runtime

The six-source integration subset comes **only from main training IDs**, including
the largest/densest training graph (source 650, N=55, E=785). Tiny source IDs:
`650,277,159,272,364,427`. Its separate 4/1/1 split
trained one epoch/two steps (losses 1.666469, 4.351790), then generated three valid
HGs. Its validation sample was used for the smoke evaluation; no main test data.
Two-source SC0 checks ran before training. The passing gate allowed full dispatch.

Initial catalog audit stalled in legacy VF2 on a redundant known-relabeling check.
It was interrupted (log `source-audit-initial-interrupted.log`); the check was replaced
by exact edge comparison under the known mapping. Duplicate grouping and HG
preservation use exact VF2++, an equivalent unweighted matcher, with bounded source
duplicate checks. The revised catalog audit completed in about one second with
no unresolved pairs. This is an implementation/performance fix, not a scientific
method change. Historical diversity contracts still pass.

| Seed | Updates | Epoch 1 NLL | Epoch 30 NLL | Training method s | Train process s | Generate process s |
| --- | --- | --- | --- | --- | --- | --- |
| 51101 | 1260 | 2.65882 | 0.83610 | 45.34 | 49.30 | 6.43 |
| 52202 | 1260 | 2.51677 | 0.85420 | 45.34 | 49.30 | 6.39 |
| 53303 | 1260 | 2.16917 | 0.82487 | 46.38 | 50.48 | 6.51 |

All step losses are finite. Full models total **3,780 optimizer updates**, plus two
separate integration steps. Primary subprocess time including full preparation,
three training/generation/evaluation jobs: **244.76 s**;
training methods total **137.07 s**, already
included in process times. Replay took 6.85 s. No primary command
failed or was replaced; source-audit interruption and output-validity failures are
reported separately. Source audits were not externally wall-timed before the
interruption, so that initial audit cost is not included in the primary total.

### Two generated hierarchy failures — retained, not repaired

Source 650 (55 nodes, 785 edges) is a training graph, legitimately sampled as root
statistics. Seed 51101 sample 56 generated community budget **414**, but spent only
**55** after reaching **56 nodes**; its total leaf count is 60. Seed 53303 sample 7
had budget **710**, spent only **55** at the same limit; total leaf count 57. Both
partitions remain marked incomplete and coarse/leaf mass fails equality. Full
diagnoses/traces: [generation-issues.json](generation-issues.json).

This is the existing training-derived per-community cap interacting with learned
mass-stopping on a dense example. It is not source alteration, label leakage or
NetworkX conversion. Changing the cap, redistributing leftover mass or forcing N
would change the reconstruction policy; **none was done**. All 180 topologically
valid binary graphs, including those two inconsistent HGs, remain in primary
metrics. Report 178/180 HG validity rather than silently excluding them. The smoke
gate did not guarantee that every later sampled root would complete.

## Evaluation, graph sizes, density and diversity

| Train seed | Sampling seed | Degree MMD² | Clustering MMD² | Nodes mean (within SD) | Mean degree | Mean density | Mean clustering | Valid HG / 60 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 51101 | 551101 | 0.308396 | 0.181462 | 23.150 (7.252) | 3.88264 | 0.18802 | 0.64550 | 59 |
| 52202 | 552202 | 0.162924 | 0.262575 | 19.800 (6.675) | 5.26368 | 0.29021 | 0.60323 | 60 |
| 53303 | 553303 | 0.265891 | 0.172958 | 23.417 (8.757) | 3.98928 | 0.20046 | 0.61574 | 59 |

| Seed | Node range | Node W1 | Mean binary E | Connected | Topology classes / 60 | Mean root-size abs error | Mean weighted mass | Max weight | Greedy communities | Greedy modularity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 51101 | 11–60 | 5.300 | 46.767 | 100.0% | 55 | 5.733 | 83.567 | 143.0 | 3.217 | 0.32735 |
| 52202 | 12–62 | 5.167 | 55.000 | 100.0% | 60 | 3.783 | 74.333 | 14.0 | 2.833 | 0.31149 |
| 53303 | 12–57 | 3.950 | 46.383 | 100.0% | 56 | 5.467 | 76.317 | 17.0 | 2.900 | 0.40421 |

Held-out reference means: **N=22.417**, mean degree
**9.78576**, density **0.52298**,
clustering **0.94500**. Across model seeds, generated
density is **0.22623 ± 0.05576** and clustering **0.62149 ± 0.02172**.
Generated mean N **22.122** is close to the reference mean,
but node-count W1 **4.80556 ± 0.74393** and within-run ranges expose distribution
and conditioning mismatch. Mean absolute error versus each graph's own sampled
root size is **4.99444 ± 1.05729**. No generated graph is forced
to its sampled size or to N=30. Variable root sizes come only from training graphs.

The main deficiency is density/triangle reproduction: much lower binary mean degree,
density and clustering than these dense, highly transitive source graphs. Weighted
mass can concentrate on a few edges; binary projection does not retain multiplicity.
Two dense-root outputs additionally lose mass through the cap. Thus acceptable mean
node count is not sufficient evidence of structural fidelity.

Compared with archived synthetics, the IMDB mean degree discrepancy is close to
WS p=0.1 and higher than BA or WS p=1; clustering discrepancy is below WS p=0.1
but above BA and WS p=1. This describes the observed metrics, not an ordinal claim
that a real-world family is inherently harder or easier. Reference sample sets,
structural distributions, and input projection capacity differ.

Primary metric implementations/kernel settings are unchanged: normalized per-graph
degree histograms; 100 clustering bins [0,1]; biased estimator including diagonal
terms `mean K(real,real)+mean K(gen,gen)-2 mean K(real,gen)`, with
`K=exp(-TV²/(2*sigma²))`, TV=L1/2 and sigma=1. All 24 test graphs and all 60 outputs
are included per model, equal graph weight, no size matching or filtering. Fresh
positive-edge binary projections retain all nodes; original weighted files remain
unchanged. Density is **2E/[N(N−1)]** per simple undirected graph, averaged graph-wise;
mean degree is per-graph 2E/N, not a pooled edge/node ratio. Connectivity is a fraction.
No metric/kernel tuning using test results.

Exact binary isomorphism diversity is 55/60/56 classes for the three runs, while
all weighted labeled outputs are distinct. WL hashes only bucket candidates; exact
VF2++ determines classes. RNG states advance continuously through all 60 samples,
with no per-graph reset. The existing modal/approximate-mode sampler remains;
duplicates are genuine discrete-sampler outputs, not accidental reseeding.
All metrics recomputed exactly; seed 51101's entire 60-output weighted file replayed
byte-for-byte, including its reproducible failure. Replay does not establish validity
and is not counted as additional evaluation samples.

![Sizes and density](size_density.png)

![Comparison with synthetics](comparison.png)

![Training curves](training.png)

## Exact commands and artifacts

```bash
# One-time authorized download (original, uncleaned TU dataset):
.venv/bin/python -B -c "from torch_geometric.datasets import TUDataset; d=TUDataset(root='data/imdb/tu',name='IMDB-BINARY',cleaned=False,use_node_attr=False,use_edge_attr=False); print(len(d))"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR=/tmp/higen-matplotlib
.venv/bin/python -u -B -m scripts.audit_imdb_source
.venv/bin/python -u -B -m scripts.prepare_imdb --config configs/imdb_binary/higen_imdb_integration.yaml --limit 2
.venv/bin/python -u -B main.py -c configs/imdb_binary/higen_imdb_integration.yaml --gpu -1 --tag integration
.venv/bin/python -u -B main.py -c exp/imdb_integration/imdb6_integration/-integration/config.yaml --gpu -1 --test --model_name 1 --tag generation
.venv/bin/python -B -m scripts.evaluate_ws --config configs/imdb_binary/higen_imdb_integration.yaml --generated exp/imdb_integration/imdb6_integration/-integration/-generation/gen_graphs_epoch_0000001.pickle.xz --split dev
.venv/bin/python -B -m scripts.test_imdb_integration
.venv/bin/python -B -m scripts.check_imdb_integration
.venv/bin/python -u -B -m scripts.run_imdb_multiseed
.venv/bin/python -u -B -m scripts.analyze_imdb
.venv/bin/python -B -m scripts.verify_imdb
.venv/bin/python -B -m scripts.report_imdb
```

Logs are redirected to this directory. `commands.json` records exact subprocess
argv, times, bounds and exit status. The integration gate was asserted inline
from `integration-evaluation.json` and its two-step loss history before full
dispatch; `integration-gate.json` records it. Full preparation is dispatched with
`scripts.prepare_imdb --config configs/imdb_binary/higen_imdb_seed51101.yaml --report-dir reports/imdb-binary`.
The driver refuses existing run directories. Commands are sequential, bounded to
300 seconds (evaluation 60); no adaptive budget or checkpoint changes.
The gate was initially asserted inline; `check_imdb_integration` replays the same
check as a reusable command after completion.

All configuration values: `configs/imdb_binary/` and archived checkpoint configs.
Local original weighted outputs/checkpoints: `exp/imdb_binary/imdb_binary120/-seed<seed>/`,
with `-generation60/` and representative `-replay60/`. Raw download: `data/imdb/tu/`;
namespaced selected raw/HG cache: `data/imdb/cache/imdb_binary120/156e72e4b6362d89`. All data/experiments are
ignored by Git but preserved locally. Package/platform snapshots are in
`environment.txt`/`platform.txt`; no environment package changes were needed.

## Changes, preservation and limits

- Added structure-only IMDB TU loader, deterministic selection/source-ID manifests,
  supported-generator routing, unique caches and train-only input-width resolution.
  No LCC filtering or automatic source deduplication. Prior synthetic artifacts
  remain unchanged; changed dispatcher sources intentionally invalidate future
  cache fingerprints instead of reusing historical HGs under new source hashes.
- Added audit/preparation/integration tests, fixed experiment configs/driver,
  analysis/plots/replay/report scripts and ignored raw-data paths. The existing
  evaluator's historical `evaluate_ws` name now supports the TU loader; its new
  density section does not alter primary comparison outputs.
- Replaced slow exact legacy VF2 checks by exact VF2++/known-map edge equality.
  This improves implementation performance without changing topology or metrics.
- Fourteen contracts pass (3 IMDB, 5 WS baseline, 3 diversity/multi-seed, 3 BA),
  including exact recomputation of archived BA metrics. Source/HG/split/RNG audits
  pass. Generated-HG validation deliberately reports two failures; do not describe
  the entire generated set as fully hierarchy-valid.
- Historical reports, configs and outputs are fingerprinted and verified unchanged.
  EXPERIMENT_LOG.md appends this investigation rather than replacing WS/BA results.
  No architecture/backbone/likelihood/ordering/coarsening method was changed; the
  dataset-specific input projection width adjustment and cap failures are explicit.

Real-world versus synthetic is **not an isolated intervention**. IMDB has variable
sizes, much higher density/transitivity, different degree/edge-mass distributions,
duplicate structures and a wider input projection. Across runs there is one shared
cohort/split and only three model/sampling seeds; SD is not a confidence interval.
Source-ID disjointness does not imply unseen topology: 6/24 test sources match train
structures. Model-selection test leakage was prevented, but structural overlap
still limits generalization claims. Some of the catalog itself represents repeated
topology, so 1,000 sources are not 1,000 independent structural examples.

Next: preregister a topology-group-disjoint split/cohort experiment without silently
changing this baseline; replicate selections/model seeds; investigate cap/termination
using training/validation only in an explicit ablation with failure reporting.
Compare size/density-matched synthetic controls before attributing differences to
real-world provenance or a single organization property. Preserve weighted and
binary diagnostics jointly. Do not fix the two failures by post-hoc mass allocation
or force generated size; any such policy is a distinct scientific intervention.

Nonfatal inherited warnings remain for optional Lightning, legacy tensor indexing
after PyTorch 2.8, and meshgrid indexing. Exact logs preserve them. Data license
ambiguity remains unresolved; source audit interruption was remedied, while the
two sampler cap failures remain an observed limitation requiring attention.
