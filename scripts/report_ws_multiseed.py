"""Write the completed experiment report directly from audited artifacts."""
import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path('reports/ws-multiseed-2026-11-13')


def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |'] +
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])


if __name__ == '__main__':
    protocol = json.loads((ROOT/'protocol.json').read_text())
    agg = json.loads((ROOT/'aggregate.json').read_text())
    details = json.loads((ROOT/'per-run-details.json').read_text())
    dataset = json.loads((ROOT/'dataset-audit.json').read_text())
    commands = json.loads((ROOT/'commands.json').read_text())
    reproducibility = json.loads((ROOT/'reproducibility.json').read_text())
    rows = [d['row'] for d in details.values()]
    assert len(rows) == 9 and len(reproducibility) == 9
    labels = ('p000','p010','p100')
    pm = lambda a,k: f'{a[k]["mean"]:.5f} ± {a[k]["sample_sd"]:.5f}'
    summary_table = table(['p','Degree MMD² ↓','Clustering MMD² ↓','Generated node count','Generated mean degree'],
                          [[agg[l]['p'], *[pm(agg[l],k) for k in ('degree_mmd2','clustering_mmd2','nodes_mean','mean_degree')]] for l in labels])
    per_seed = table(['p','Train seed','Sampling seed','Degree MMD²','Clustering MMD²','Nodes mean (within-run SD)','Mean degree','Valid / 60','Topology classes / 60'],
                     [[r['p'],r['training_seed'],r['sampling_seed'],f'{r["degree_mmd2"]:.6f}',f'{r["clustering_mmd2"]:.6f}',
                       f'{r["nodes_mean"]:.3f} ({r["nodes_sd_within_run"]:.3f})',f'{r["mean_degree"]:.5f}',r['valid_hierarchies'],r['topology_classes']] for r in rows])
    runtime_table = table(['p','Seed','Optimizer steps','Epoch 1 NLL','Epoch 30 NLL','Training method s','Training process s','Generation process s'],
                         [[r['p'],r['training_seed'],r['optimizer_steps'],f'{r["epoch1_loss"]:.5f}',f'{r["epoch30_loss"]:.5f}',
                           f'{r["training_seconds"]:.2f}',f'{r["train_process_seconds"]:.2f}',f'{r["generation_process_seconds"]:.2f}'] for r in rows])
    diagnostics = table(['p','Seed','Node range','Node W1','Binary edges mean','Mean clustering','Connected','Weight mass mean','Max weight','Largest topology class'],
                        [[r['p'],r['training_seed'],f'{r["nodes_min"]}–{r["nodes_max"]}',f'{r["node_count_w1"]:.3f}',f'{r["binary_edges_mean"]:.3f}',
                          f'{r["mean_clustering"]:.5f}',f'{100*r["connectivity_fraction"]:.1f}%',f'{r["weighted_mass_mean"]:.2f}',r['max_edge_weight'],
                          f'{100*r["largest_topology_class_fraction"]:.1f}%'] for r in rows])
    community_table = table(['p','Seed','HG communities','Largest HG community','HG partition modularity','Greedy communities','Greedy modularity'],
                            [[r['p'],r['training_seed'],f'{r["hg_community_count_mean"]:.3f}',f'{r["hg_largest_community_mean"]:.3f}',
                              f'{r["hg_partition_modularity_mean"]:.5f}',f'{r["greedy_community_count_mean"]:.3f}',
                              f'{r["greedy_modularity_mean"]:.5f}'] for r in rows])
    raw_rows = []
    for label in labels:
        manifest = json.loads((ROOT/f'{label}-manifest.json').read_text())
        props, comm = manifest['graphs'], dataset[label]['raw_communities']
        raw_rows.append([agg[label]['p'],manifest['cache_id'],f'{np.mean([g["average_clustering"] for g in props]):.5f}',
                         f'{np.mean([g["degree_std"] for g in props]):.5f}',
                         f'{np.mean([g["sc0_count"] for g in comm]):.3f}',f'{np.mean([g["sc0_largest"] for g in comm]):.3f}',
                         f'{np.mean([g["sc0_modularity"] for g in comm]):.5f}',agg[label]['raw_diversity']['exact_binary_isomorphism_classes']])
    raw_table = table(['p','Cache ID','Mean clustering','Mean degree SD within graph','SC0 community count','Largest SC0 community','SC0 modularity','Raw topology classes / 120'],raw_rows)
    old = list(csv.DictReader(Path('reports/ws-preliminary-2026-11-13/comparison.csv').open()))
    previous = table(['p','Previous degree MMD²','New degree mean ± SD','Previous clustering MMD²','New clustering mean ± SD','Previous N','New N mean ± SD'],
                     [[old[i]['p'],f'{float(old[i]["degree_mmd2"]):.5f}',pm(agg[l],'degree_mmd2'),f'{float(old[i]["clustering_mmd2"]):.5f}',
                       pm(agg[l],'clustering_mmd2'),old[i]['generated_nodes_mean'],pm(agg[l],'nodes_mean')] for i,l in enumerate(labels)])
    ordering = {}
    for field in ('degree_mmd2','clustering_mmd2'):
        ordering[field] = {'means_order_p1_p01_p0': agg['p100'][field]['mean'] < agg['p010'][field]['mean'] < agg['p000'][field]['mean'],
                          'all_observed_seed_ranges_separated':
                          max(r[field] for r in rows if r['p']==1.) < min(r[field] for r in rows if r['p']==.1)
                          and max(r[field] for r in rows if r['p']==.1) < min(r[field] for r in rows if r['p']==0.)}
    (ROOT/'ordering.json').write_text(json.dumps(ordering,indent=2)+'\n')
    trend = '\n'.join(f'- {field}: p=1 < p=0.1 < p=0 mean ordering **{v["means_order_p1_p01_p0"]}**; '
                       f'complete observed seed-range separation **{v["all_observed_seed_ranges_separated"]}**.' for field,v in ordering.items())
    failures = [r for r in commands if r['returncode'] != 0 or r['failure']]
    observed = sum(r['valid_hierarchies'] for r in rows)
    connected = sum(round(r['connectivity_fraction']*60) for r in rows)
    method_seconds = sum(r['training_seconds'] for r in rows)
    primary_seconds = sum(r['seconds'] for r in commands)
    prep_seconds = sum(r['seconds'] for r in dataset.values())
    replays = [r['generation_replay'] for r in reproducibility.values() if r['generation_replay']['performed']]
    text = f'''# Watts–Strogatz multi-seed validation — 2026-11-13

## Completion and primary results

Completed all nine models, each with 30 epochs / 1,260 optimizer steps and 60
generated graphs. Total: **11,340 updates and 540 primary generated outputs**.
Branch `new-datasets`; no commit or push. Command failures recorded: **{len(failures)}**.
No condition or seed was excluded. Exact fixed design is in [PROTOCOL.md](PROTOCOL.md)
and [protocol.json](protocol.json), recorded before training/test evaluation.

{summary_table}

Entries are arithmetic means ± **sample SD (ddof=1)** over three training runs per
condition. Node count and degree first average the 60 graphs within each run;
their SDs are between-run SDs, not SDs of a pooled 180-graph set. They are not
confidence intervals. Full precision: [aggregate.csv](aggregate.csv),
[aggregate.json](aggregate.json); seed-level export: [per-seed.csv](per-seed.csv).

## Individual-seed results

{per_seed}

Different seed numbers across conditions are independent runs, not matched seed
pairs. Within a condition all three runs share exactly the same cohort, split
and HG cache. A shared test set makes these run-level metrics correlated with
respect to dataset uncertainty; the reported SD measures training/sampling-seed
variation on that fixed cohort, not population uncertainty across datasets.

## Dataset, coarsening, splits and leakage controls

Ordinary NetworkX Watts–Strogatz with n=30, k=4, p=0/0.1/1; exactly 120 RNG calls per
condition, using seeds 141000–141119, 142000–142119 and 143000–143119. These are fresh
cohorts, not nested extensions of the old 30 samples. All 360 selected raw graphs
are connected and have 30 nodes, 60 binary edges and mean degree four. No filtering,
resampling or largest-component extraction occurred. Any disconnected sample would
have been retained raw and caused explicit failure rather than distribution change.

**p=0 is degenerate:** all 120 RNG seeds yield the same ring-lattice topology. It
is not 120 independent structural examples. Sample IDs are disjoint across splits,
but there is no unseen p=0 topology in the held-out set.

{raw_table}

The SC0 columns use the actual HG partition (modularity on the unit-weight leaf),
not a different community detector. Full per-graph source properties and communities
are in the three manifests and [dataset-audit.json](dataset-audit.json). The latter
also records deterministic greedy-modularity diagnostics.

Splits use `RandomState(2026).permutation(120)` with contiguous 84/12/24 slices.
Exact IDs are archived in each manifest and every `*-data-provenance.json`.
Every source graph was checked for leaf isomorphism, unit weights and exact HG
weight consistency before training. Source/cache/version identities match; all
three model seeds within a condition resolve to the same cache. Parameter hashes
of initialized materialized model weights are distinct for all nine runs.

Actual runner train/dev/test IDs are checked against the manifest; generation
provenance equals training provenance. Root PMF, generation degree statistics,
level/node limits and sparsity statistics fit **only the 84 training graphs**.
SC0 is applied independently per graph; there is no estimator fitted jointly across
train/test graphs. Fixed max_num_nodes_all=30 comes from the declared design.
The driver finishes all nine training/generation jobs before opening test metrics.
There is no checkpoint ranking, test-based tuning or adaptive training; validation
remains held out but unused for the fixed-final-checkpoint protocol.

## Model and training protocol

All model dictionaries are identical to the previous preliminary baseline:
CustomGatedGCN+Transformer, eight GPS layers, width 16, six-component
mix_multinomial, SignNet/RWSE/Cycles, BFSDC, one canonical ordering, NumEdges
completion and unchanged mode/approximate-mode sampler. Adam LR=0.0005, batch two,
five sampled subgraphs per example, zero workers, no effective decay, CPU, no AMP,
one OMP/OpenBLAS thread. The same 30-epoch budget is 42 steps/epoch and 2,520 graph
presentations per model. Only the fixed epoch-30 checkpoint is evaluated.
This preserves the existing smoke-width method; it is not the paper's full-size model.

{runtime_table}

All logged step losses are finite. Full 30-epoch loss curves/timings are in
`per-run-details.json`; all 1,260 step losses remain in each local `train_stats.p`.
Training NLLs are mean batch losses, not held-out likelihoods or direct quality metrics.

Measured runtime totals:

- SC0 preparation + all-source artifact audits: **{prep_seconds:.2f} s**.
- Nine training methods, including setup/checkpointing but excluding dataset runner
  construction: **{method_seconds:.2f} s**.
- Primary 27 subprocesses (training, generation, evaluation), including interpreter
  startup, cache loading and output: **{primary_seconds:.2f} s**.
- Additional three representative generation replays: **{sum(r['seconds'] for r in replays):.2f} s**.
- Summarization/diversity time is separately in `summary-runtime.json`.

These are measured stage times, not total chat elapsed time. Do not add training
method time to subprocess time: it is already included. Every model job ran
sequentially; no competing model processes were launched. Per-command limits were
300 s for training/generation and 60 s for evaluation. No timeout or failed run
was silently replaced. All exact argv, exit codes and stage timings: [commands.json](commands.json).

## Generated validity, size, weights and diversity

**{observed}/540** generated HGs pass weighted hierarchy validity checks;
**{connected}/540** binary graphs are connected. Every output is included in metrics.
No size matching, deduplication, resampling, graph rejection, padding or clipping.

{diagnostics}

Generated community diagnostics (means over 60 graphs):

{community_table}

HG communities are the generated parent memberships, whereas greedy communities
are obtained independently from the binary topology. Their modularities refer to
different partitions and must not be conflated. Source SC0 partitions and learned
HG partitions likewise provide descriptive organization diagnostics, not a shared
externally fitted detector. All per-graph greedy results remain in evaluation JSON.

Validity checks include two nonempty undirected levels; positive finite integer
weights; no forbidden leaf self-loops; complete consistent parent memberships; and
exact coarse/leaf aggregated weight equality. Individual failures, if any, are
retained as explicit entries in each evaluation JSON rather than excluded.
Binary projection keeps all nodes and edges with weight >0 in a fresh unweighted
graph; original weighted artifacts remain byte-for-byte intact.

Diversity definitions:

- `unique_labeled_weighted`: distinct labeled nodes/weighted-edge sets.
- `unique_labeled_binary`: distinct labeled positive-edge topologies.
- `topology_classes`: **exact binary graph isomorphism classes**, ignoring labels.
  Size, edge count and five-iteration WL hashes are used only to form candidate
  buckets; NetworkX exact isomorphism checks decide classes. This is not a claim
  that WL hashes are collision-free. Class occupancies and the largest class
  fraction distinguish structural collapse from label/weight variation.

Every generated batch has a distinct recorded Torch RNG state, its post-state
equals the next batch's pre-state, and all 60 batches advance the state. There are
**zero RNG resets inside a graph loop**. Each sampling seed is set once after
checkpoint load. Duplicates therefore arise under the existing discrete sampler,
not because each graph restarts with the same seed. The sampler still uses modal
mixture/binomial decisions and stochastic multinomial best-of draws: these are
independent draws from that existing sampler, not newly enabled fully ancestral
sampling. Independence does not imply uniqueness, particularly for degenerate
root statistics and mode-based choices.

Every trace records a sampled N=30 root target. The prior node-count mismatch is
preserved: multinomial communities terminate according to remaining edge mass,
with per-community loop limits, without enforcing the sum of community sizes to
30. max_num_nodes_all sets an input-feature size, not a global output-size bound.
No reconstruction or scientific stopping rule was changed. Per-sample budgets,
sizes and completion flags are archived in `*-size-trace.json`.

## Metrics and reproducibility

Primary metrics compare all 60 generated binary graphs with all 24 test references
from that condition. For degree, each graph contributes a normalized degree
histogram on common integer support. Clustering uses unweighted local coefficients,
100 fixed bins on [0,1]. The same biased MMD² estimator is used everywhere:

`mean(K(real,real)) + mean(K(gen,gen)) - 2*mean(K(real,gen))`, including diagonals,
with `k(x,y)=exp(-TV(x,y)^2/(2*sigma^2))`, `TV=L1/2`, `sigma=1`.

No bandwidth/bin selection using test results. Each graph has equal weight in its
sample set. Secondary node-count W1 is in nodes; here real counts are all 30 so it
equals mean absolute count error. Mean degree is per-graph 2E/N averaged across
graphs; connectivity is a fraction. Generated greedy community diagnostics and
per-graph degree/clustering properties are in evaluation files; raw SC0 statistics
use a separately labeled partition convention. No DGL/GIN dependency was added.

The existing five estimator/projection/data contracts and three new multi-seed/
exact-diversity contracts pass. Identical-input/disjoint-degree-support analytic
tests verify the kernel/estimator, alongside duplication/order invariance.
All nine comparison results were recomputed exactly. A prespecified representative
model (replicate 1) in each condition generated its entire 60-graph set again with
the same seed; all three replay files are byte-identical. Replay samples are
verification only and **not counted as additional independent evaluation samples**.
Checksums confirm projection/evaluation never changes weighted files. See
[reproducibility.json](reproducibility.json). Three independent model seeds do not
constitute repeated training of a fixed seed; cross-platform training identity is
not established.

## Comparison with the preliminary experiment

{previous}

Mean-order checks for the requested p=1 better than p=0.1 better than p=0 pattern:

{trend}

These flags describe the observed metrics/ranges, not a significance test. The
larger study increases source graphs 4×, test references 8×, generated graphs/run
2×, and optimizer steps/model 5.25× (240 → 1,260). It adds three training seeds, but
uses only one source cohort/split per condition. Any change relative to the pilot
combines new data, a different training budget and initialization/sampling seeds;
it cannot isolate an individual causal factor. p=0 remains structurally degenerate.
Node-count bias and sparse/low-clustering projections remain important confounds.
More generated samples cannot by themselves fix mode collapse or size mismatch.

The empirical direction is consistent with the preliminary result: random-like
p=1 graphs are closer under these metrics than the small-world p=0.1 graphs, and
the regular lattice is furthest. Source SC0 modularity is highest at p=0 and lowest
at p=1, so stronger measured community organization did not translate into better
generation quality for this configured model/sampler. This is descriptive, not a
causal claim about hierarchy: rewiring simultaneously changes degree variability,
clustering and community structure. All nine runs have constant node count within
their 60 samples; between-model variation and topology/edge variation still exist.

The changed reference sample size can also change the finite-sample bias of the
biased MMD² estimator. Lower new values therefore cannot be attributed solely to
extra training or more source graphs. No factor was varied in isolation.

## Commands, configuration and artifacts

[PROTOCOL.md](PROTOCOL.md) gives top-level commands and exact seeds. All nine
complete source YAMLs are in `configs/ws_multiseed/`; archived snapshot configs,
actual split IDs, RNG/size traces, initialized-weight hashes and checkpoint/output
checksums accompany this report. `source-manifest.json` fingerprints experiment
code/configs, while `environment.txt` and `platform.txt` record installed packages,
Python and macOS. No dependency installation or upgrade was needed.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR=/tmp/higen-matplotlib
.venv/bin/python -u -B -m scripts.prepare_ws_multiseed
.venv/bin/python -B -m scripts.test_ws_integration
.venv/bin/python -B -m scripts.test_ws_multiseed
.venv/bin/python -u -B -m scripts.run_ws_multiseed
.venv/bin/python -u -B -m scripts.summarize_ws_multiseed
.venv/bin/python -u -B -m scripts.verify_ws_multiseed
.venv/bin/python -B -m scripts.report_ws_multiseed
```

Logs/JSON are redirected to this report directory as shown in PROTOCOL.md.
The driver refuses existing run directories to prevent accidental overwrite. A
failed command is recorded and halts dispatch; no fallback seed or distribution
is substituted. All nine models completed, so no subset or replacement was needed.

Local original outputs (ignored by Git):
`exp/ws_multiseed/ws120_n30_k4_<condition>/-seed<seed>/` contains the final checkpoint,
configuration and losses; `-generation60/` holds weighted graph pickle.xz files;
`-replay60/` holds representative deterministic replays. Raw/HG caches remain in
`data/ws/<condition>/<cache_id>/`.

![Primary metrics and seed results](comparison.png)

![All seed training curves](training_loss.png)

![Generated size distributions](node_distributions.png)

![Source community organization](raw_organization.png)

![Diversity and degree diagnostics](diversity_degree.png)

## Changes, warnings and scientific implications

- Added nine `configs/ws_multiseed/` configurations and a fixed protocol/driver;
  original one-epoch and preliminary configs remain unchanged. Changes in dataset
  size, split and training budget are the explicitly requested experimental design.
- `higen_runner.py`: optional separate sampling seed set once after model load;
  continuous-RNG hashes per batch; initialized materialized-parameter fingerprint.
  These enforce/audit reproducibility. Separating the sampling seed changes a
  particular reproducible draw sequence, not the original sampler's probability
  logic, architecture, learned weights or graph reconstruction rule. Configurations
  without sampling_seed retain their previous RNG behavior.
- `utils/graph_diversity.py`: exact unweighted isomorphism diversity with separate
  labeled/weighted uniqueness; no graph filtering or artifact modifications.
- Added preparation, contract, dispatch, summary/plot, verification and report
  scripts. They audit source/HG/split identity, seed independence, counts, actual
  steps, metrics, RNG continuity and output immutability. No coarsening source or
  structural metric/kernel setting was changed for this validation.
- README/report additions record results and limitations. Earlier uncommitted
  integration/smoke fixes remain preserved. No automatic commit or push.

No fatal errors or runtime remedies were required in the nine primary runs.
Nonfatal baseline warnings remain for optional Lightning in GraphGym, deprecated
list-based tensor indexing after PyTorch 2.8, and unspecified meshgrid indexing.
Pinned Python 3.10 / CPU PyTorch 2.8.0 / PyG 2.6.1 were retained. Exact warnings are
in run logs. No scientific architecture, backbone, probability distribution,
permutation methodology or SC0 initialization budget was modified.

## Limits and next experiment

The larger test set and training-seed replication reduce the fragility of the
single-run, three-reference pilot, but do not establish a universal relationship
between organization and hierarchical generation quality. Three seeds give an
imprecise SD. There is no independent dataset/coarsening-seed replication, no
confidence interval or formal hypothesis test, and p=0 has just one topology.
Seed numbers differ across conditions, so individual runs are not paired.
Binary metrics also hide multiplicity and are entangled with node-count errors.
SC0 and greedy modularity depend on partition algorithms/resolution.

Recommended next experiment: retain this fixed architecture and sampler while
replicating **source cohorts/splits** for p>0 and at least five model seeds; keep
the test sealed and choose any training budget/checkpoint on validation only.
Report joint node-count/degree/clustering and structural-diversity diagnostics,
not just MMD averages. Separately preregister a **sampling-policy ablation**
(existing approximate mode versus fully stochastic draws) to test whether low
diversity/size behavior is a sampling effect. That would be an explicit scientific
change and was not applied here. Treat an exact-node-count constraint or alternate
likelihood as another distinct experiment, never postprocess outputs to N=30.
Only then scale n=30 to larger n with tiny SC0/CPU timing pilots and fixed comparable
optimizer-step budgets; do not extrapolate these wall times linearly.
'''
    (ROOT/'REPORT.md').write_text(text)
    print(summary_table)
    print(trend)
