"""Build the IMDB report from audited source, runtime and evaluation records."""
import json
from pathlib import Path

import numpy as np


ROOT=Path('reports/imdb-binary')


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])


if __name__=='__main__':
    a=json.loads((ROOT/'aggregate.json').read_text());details=json.loads((ROOT/'per-run-details.json').read_text())
    rows=[v['row'] for v in details.values()];source=json.loads((ROOT/'source-audit.json').read_text())
    audit=json.loads((ROOT/'dataset-audit.json').read_text());manifest=json.loads((ROOT/'manifest.json').read_text())
    commands=json.loads((ROOT/'commands.json').read_text());protocol=json.loads((ROOT/'protocol.json').read_text())
    replay=json.loads((ROOT/'replay.json').read_text());issues=json.loads((ROOT/'generation-issues.json').read_text())
    ws=json.loads(Path('reports/ws-multiseed-2026-11-13/aggregate.json').read_text());ba=json.loads(Path('reports/ba-multiseed-2026-11-13/aggregate.json').read_text())
    pm=lambda g,k:f'{g[k]["mean"]:.5f} ± {g[k]["sample_sd"]:.5f}'
    comparison=table(['Dataset','Degree MMD² ↓','Clustering MMD² ↓','Generated N','Generated mean degree'],
                     [[f'WS p={ws[label]["p"]}',*[pm(ws[label],k) for k in ('degree_mmd2','clustering_mmd2','nodes_mean','mean_degree')]] for label in ('p000','p010','p100')]+
                     [['BA',*[pm(ba,k) for k in ('degree_mmd2','clustering_mmd2','nodes_mean','mean_degree')]],
                      ['IMDB-BINARY',*[pm(a,k) for k in ('degree_mmd2','clustering_mmd2','nodes_mean','mean_degree')]]])
    perseed=table(['Train seed','Sampling seed','Degree MMD²','Clustering MMD²','Nodes mean (within SD)','Mean degree','Mean density','Mean clustering','Valid HG / 60'],
                  [[r['training_seed'],r['sampling_seed'],f'{r["degree_mmd2"]:.6f}',f'{r["clustering_mmd2"]:.6f}',
                    f'{r["nodes_mean"]:.3f} ({r["nodes_sd_within_run"]:.3f})',f'{r["mean_degree"]:.5f}',
                    f'{r["mean_density"]:.5f}',f'{r["mean_clustering"]:.5f}',r['valid_hierarchies']] for r in rows])
    diagnostics=table(['Seed','Node range','Node W1','Mean binary E','Connected','Topology classes / 60','Mean root-size abs error','Mean weighted mass','Max weight','Greedy communities','Greedy modularity'],
                      [[r['training_seed'],f'{r["nodes_min"]}–{r["nodes_max"]}',f'{r["node_count_w1"]:.3f}',f'{r["binary_edges_mean"]:.3f}',
                        f'{r["connectivity_fraction"]:.1%}',r['topology_classes'],f'{r["mean_abs_sampled_size_error"]:.3f}',
                        f'{r["weighted_mass_mean"]:.3f}',r['max_edge_weight'],f'{r["greedy_community_count"]:.3f}',f'{r["greedy_modularity"]:.5f}'] for r in rows])
    runtime=table(['Seed','Updates','Epoch 1 NLL','Epoch 30 NLL','Training method s','Train process s','Generate process s'],
                  [[r['training_seed'],r['optimizer_steps'],f'{r["epoch1_loss"]:.5f}',f'{r["epoch30_loss"]:.5f}',
                    f'{r["training_seconds"]:.2f}',f'{r["train_process_seconds"]:.2f}',f'{r["generation_process_seconds"]:.2f}'] for r in rows])
    src_table=table(['Property','Full original catalog (1000)','Selected cohort (120)'],
                    [[k,*[f'{source[s][k]["min"]:.3f} / {source[s][k]["mean"]:.3f} / {source[s][k]["max"]:.3f}' for s in ('full_summary','selected_summary')]]
                     for k in ('nodes','edges','density','degree_mean','average_clustering')])
    overlap=table(['Split pair','Shared topology classes','Source-ID pairs','Interpretation'],
                  [[k,len(v['shared_isomorphism_classes']),len(v['source_pairs']),'verified exact unweighted isomorphism'] for k,v in source['cross_split_isomorphism'].items()])
    e=json.loads((ROOT/'seed51101-evaluation.json').read_text());reference=e['reference_summary'];comm=audit['raw_communities']
    splittext='\n'.join(f'- {key} ({len(indices)}): TU zero-based source indices `{",".join(str(manifest["source_ids"][i]) for i in indices)}`.' for key,indices in manifest['splits'].items())
    text=f'''# IMDB-BINARY HiGen investigation — 2026-11-13

## Outcome

Research question: **How does the structural organization of a graph dataset affect
the quality of hierarchical graph generation?** Three models completed 30 epochs /
1,260 updates each and generated 60 graphs/model. All 180 outputs are retained in
metrics. **178/180 weighted HGs are consistent; all 180 binary graphs are connected.**
Two generation failures are explicitly diagnosed below, not hidden through replacement.
No automatic commit/push; historical synthetic reports/results are preserved.

{comparison}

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

{src_table}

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

{overlap}

Splits are disjoint by source identity but **not topology-disjoint**. In particular,
six of the 24 test sources have an isomorphic counterpart in training: five shared
classes and 17 source pairs. Train/dev/test contain 74/12/23 distinct topology classes.
This prevalence is reported, not removed by changing the distribution or choosing
another seed. It limits claims about unseen-structure generalization.

## Splits, SC0, caching and model configuration

Use `RandomState(2026).permutation(120)`, disjoint 84/12/24 slices. Exact selected
source IDs and split positions are in `manifest.json`; source identities by split:

{splittext}

Model seeds **51101,52202,53303**, sampling seeds **551101,552202,553303**. Every run
uses the same cohort/cache/split. Actual loaded HG IDs and training/generation
provenance match the manifest. Only 84 training graphs fit PMF, root/degree/size
statistics, node loop bounds and sparsity ratios. Test references are used only
after all training/generation; fixed epoch-30 checkpoints, no held-out selection.

SC0 uses the original supported two levels and original sqrt(N)-based K search,
1,000 initializations and maximum modularity; per-source random_state is
2718+TU source_index. K varies with graph size, not a new clustering method.
All 120 HGs pass unit-weight leaf preservation and coarse/leaf consistency.
Preparation/audit took **{audit['seconds']:.2f} s** (process time recorded separately).
Mean source SC0 communities {np.mean([x['sc0_count'] for x in comm]):.3f}, largest
community {np.mean([x['sc0_largest'] for x in comm]):.3f}, modularity
{np.mean([x['sc0_modularity'] for x in comm]):.5f}. Generated greedy community diagnostics
refer to a different partition algorithm and are separately labeled in outputs.

Cache ID **{audit['cache_id']}**; identity includes original raw-file hashes,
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
`{','.join(map(str,protocol['integration_source_ids']))}`. Its separate 4/1/1 split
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

{runtime}

All step losses are finite. Full models total **3,780 optimizer updates**, plus two
separate integration steps. Primary subprocess time including full preparation,
three training/generation/evaluation jobs: **{sum(c['seconds'] for c in commands):.2f} s**;
training methods total **{sum(r['training_seconds'] for r in rows):.2f} s**, already
included in process times. Replay took {replay['seconds']:.2f} s. No primary command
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

{perseed}

{diagnostics}

Held-out reference means: **N={reference['nodes_mean']:.3f}**, mean degree
**{reference['mean_degree']:.5f}**, density **{e['density']['reference_mean']:.5f}**,
clustering **{reference['mean_clustering']:.5f}**. Across model seeds, generated
density is **{pm(a,'mean_density')}** and clustering **{pm(a,'mean_clustering')}**.
Generated mean N **{a['nodes_mean']['mean']:.3f}** is close to the reference mean,
but node-count W1 **{pm(a,'node_count_w1')}** and within-run ranges expose distribution
and conditioning mismatch. Mean absolute error versus each graph's own sampled
root size is **{pm(a,'mean_abs_sampled_size_error')}**. No generated graph is forced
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
namespaced selected raw/HG cache: `{audit['cache_path']}`. All data/experiments are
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
'''
    (ROOT/'REPORT.md').write_text(text)
    print(comparison);print(perseed)
