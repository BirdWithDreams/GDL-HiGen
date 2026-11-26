"""Write the BA experiment record from audited artifacts; keep WS reports immutable."""
import csv
import json
from pathlib import Path

import numpy as np


ROOT=Path('reports/ba-multiseed-2026-11-13')


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])


if __name__=='__main__':
    aggregate=json.loads((ROOT/'aggregate.json').read_text())
    details=json.loads((ROOT/'per-run-details.json').read_text());rows=[d['row'] for d in details.values()]
    audit=json.loads((ROOT/'dataset-audit.json').read_text());manifest=json.loads((ROOT/'manifest.json').read_text())
    protocol=json.loads((ROOT/'protocol.json').read_text());commands=json.loads((ROOT/'commands.json').read_text())
    replay=json.loads((ROOT/'replay.json').read_text());history=json.loads((ROOT/'historical-preservation.json').read_text())
    ws=json.loads(Path('reports/ws-multiseed-2026-11-13/aggregate.json').read_text())
    evals=[json.loads((ROOT/f'seed{r["training_seed"]}-evaluation.json').read_text()) for r in rows]
    pm=lambda a,k: f'{a[k]["mean"]:.5f} ± {a[k]["sample_sd"]:.5f}'
    summary=table(['Dataset','Degree MMD² ↓','Clustering MMD² ↓','Generated nodes','Generated mean degree'],
                  [[f'WS p={ws[label]["p"]}',*[pm(ws[label],k) for k in ('degree_mmd2','clustering_mmd2','nodes_mean','mean_degree')]] for label in ('p000','p010','p100')]+
                  [['BA n=30,m=2',*[pm(aggregate,k) for k in ('degree_mmd2','clustering_mmd2','nodes_mean','mean_degree')]]])
    seeds=table(['Train seed','Sampling seed','Degree MMD²','Clustering MMD²','Nodes mean (SD)','Mean degree','Mean clustering','Valid / 60','Topology classes'],
                [[r['training_seed'],r['sampling_seed'],f'{r["degree_mmd2"]:.6f}',f'{r["clustering_mmd2"]:.6f}',
                  f'{r["nodes_mean"]:.3f} ({r["nodes_sd_within_run"]:.3f})',f'{r["mean_degree"]:.5f}',f'{r["mean_clustering"]:.5f}',r['valid_hierarchies'],r['topology_classes']] for r in rows])
    hubs=table(['Set / seed','Mean max degree','Normalized max degree','P(D≥8)','P(D≥12)','Top-decile degree share','Degree Gini','Degree centralization'],
               [['BA test (24)',*[f'{evals[0]["hubs"]["reference"]["mean"][k]:.5f}' for k in ('max_degree','normalized_max_degree','fraction_degree_ge8','fraction_degree_ge12','top10pct_degree_share','degree_gini','degree_centralization')]]]+
               [[r['training_seed'],*[f'{r[k]:.5f}' for k in ('max_degree_mean','normalized_max_degree','tail_fraction_ge8','tail_fraction_ge12','top10_degree_share','degree_gini','degree_centralization')]] for r in rows])
    runtime=table(['Seed','Updates','Epoch 1 NLL','Epoch 30 NLL','Training method s','Training process s','Generation process s'],
                  [[r['training_seed'],r['optimizer_steps'],f'{r["epoch1_loss"]:.5f}',f'{r["epoch30_loss"]:.5f}',
                    f'{r["training_seconds"]:.2f}',f'{r["train_process_seconds"]:.2f}',f'{r["generation_process_seconds"]:.2f}'] for r in rows])
    diag=table(['Seed','Node range','Node W1','Binary edges mean','Connected','Weight mass mean','Max edge weight'],
               [[r['training_seed'],f'{r["nodes_min"]}–{r["nodes_max"]}',f'{r["node_w1"]:.3f}',f'{r["binary_edges_mean"]:.3f}',
                 f'{r["connected_fraction"]:.1%}',f'{r["weighted_mass_mean"]:.2f}',r['maximum_edge_weight']] for r in rows])
    raw=manifest['graphs'];comm=audit['raw_communities'];rawh=audit['source_hubs']['mean']
    test=evals[0]['reference_summary']
    splits='\n'.join(f'- {key} ({len(ids)}): `{",".join(map(str,ids))}`.' for key,ids in manifest['splits'].items())
    text=f'''# Barabási–Albert multi-seed HiGen investigation — 2026-11-13

## Outcome and comparison

Research question: **How does the structural organization of a graph dataset affect
the quality of hierarchical graph generation?** This adds preferential-attachment
BA graphs to the archived WS investigation. All three fixed BA models completed;
no commit/push and no historical result replacement. The architecture and primary
metric implementations are unchanged.

{summary}

Mean ± **sample SD (ddof=1)** across three run-level results. Node count and degree
first average each run's 60 outputs. These are between-model/sampling-seed SDs, not
confidence intervals or uncertainty across source cohorts. BA and WS models each
use 30 epochs / 1,260 updates, 84/12/24 splits, and 60 outputs/model.

## Complete individual BA results

{seeds}

{diag}

All {sum(r['valid_hierarchies'] for r in rows)}/180 BA outputs pass weighted HG checks.
All {sum(round(60*r['connected_fraction']) for r in rows)}/180 binary outputs are connected.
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
{np.mean([g['average_clustering'] for g in raw]):.5f}; within-graph degree SD
{np.mean([g['degree_std'] for g in raw]):.5f}; max degree {rawh['max_degree']:.5f};
degree Gini {rawh['degree_gini']:.5f}; actual SC0 community count
{np.mean([c['sc0_count'] for c in comm]):.3f}, largest community
{np.mean([c['sc0_largest'] for c in comm]):.3f}, modularity
{np.mean([c['sc0_modularity'] for c in comm]):.5f}. Complete per-source properties and
hub/community descriptors: [manifest.json](manifest.json), [dataset-audit.json](dataset-audit.json).

SC0 is unchanged: two actual levels, K=3…7 for these 30-node graphs, n_init=1000,
modularity selection, seed 2718+sample_id; BFSDC and one canonical order. Every
reconstructed source leaf is isomorphic to the raw graph with unit weights, and
every HG has exact coarse/leaf weight consistency. No synthetic demo HG path.
Preprocessing/audit took {audit['seconds']:.2f} s, excluding initial interpreter startup.

BA cache ID **{audit['cache_id']}**, rooted at `{audit['cache_path']}`. Identity covers
generator/default initialization, n/m/count/raw seeds, split and coarsening settings,
ordering, preprocessing sources and dependency versions. All model seeds share
this one cohort/cache; the model and sampling seeds are not part of dataset identity.
Manifest mismatches fail explicitly; overwrite really rebuilds selected HGs.

Disjoint split: `RandomState(2026).permutation(120)`, 84/12/24 slices:

{splits}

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

{runtime}

Full-budget optimization totals **3,780 updates**, plus two separate integration
steps. All step losses are finite. Primary subprocess total (full preprocessing,
three training/generation jobs and three evaluations): **{sum(c['seconds'] for c in commands):.2f} s**.
Training methods total **{sum(r['training_seconds'] for r in rows):.2f} s**, already
included in process times; do not double-count them. Representative replay took
{replay['seconds']:.2f} s. Exact stage timings/argv/exit codes: [commands.json](commands.json).
Each primary command is bounded to 300 s, evaluation to 60 s, and runs sequentially.
No failed run or remedy was silently excluded.

All three metrics sets recomputed exactly on unchanged weighted files. Representative
seed {replay['training_seed']} reproduced all 60 serialized outputs byte-for-byte;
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

{hubs}

Across BA model seeds, mean maximum degree is {pm(aggregate,'max_degree_mean')},
fraction degree≥8 is {pm(aggregate,'tail_fraction_ge8')}, and degree Gini is
{pm(aggregate,'degree_gini')}. These diagnostics reveal hub reproduction more directly
than the full degree histogram alone. Maxima, absolute thresholds and the number
of top-decile nodes are influenced by generated node count; normalized measures
are provided alongside, without erasing size mismatch.

The mean degree MMD² lies below WS p=0.1 but above WS p=1; the same is true for
clustering MMD². Degree ranges overlap the p=1 seed results, so the aggregate
ordering should not be treated as a reliable single-model ranking. BA generated
mean degree {aggregate['mean_degree']['mean']:.3f} is below the reference 3.733,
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
  contents and weighted outputs/checkpoints are fingerprinted. **{history['files_verified']}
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
'''
    (ROOT/'REPORT.md').write_text(text)
    print(summary);print(seeds);print(hubs)
