# Watts–Strogatz integration — 2026-11-13

## Result and experimental scope

On branch `new-datasets`, the p=0.1 condition completed real two-level SC0
preprocessing of 30 samples, one CPU training epoch (12 optimizer steps),
three-graph generation, hierarchy validation, and basic held-out structural
comparisons. No samples were removed, resampled, or reduced to their largest
component. No commits or pushes were made.

The research question is: **How does the structural organization of a graph
dataset affect the quality of hierarchical graph generation?** This run validates
the infrastructure for that comparison. It does not answer the research question:
only one condition was trained, for one epoch, with three held-out references.

The working tree already contained the macOS smoke environment, model generation
bug fixes, visualization fixes, validator, README additions, and smoke report.
Those prior changes were retained. This task introduces no new changes to
`model_higen.py` or `utils/vis_helper.py`.

## Dataset definition, seeds, and measured properties

Each condition calls `networkx.watts_strogatz_graph(n=30, k=4, p=p,
seed=base_seed + sample_id)` exactly once per sample, with sample IDs 0–29.
This is the ordinary WS generator, not `connected_watts_strogatz_graph`.
All 90 selected samples happen to be connected. No conditioning or retries occur.
All have 30 nodes and 60 undirected, unweighted edges and no self-loops.

| Config / condition | Raw seeds | Connected | Across-cohort degree range | Mean within-graph degree SD | Mean average clustering |
|---|---|---:|---|---:|---:|
| `higen_ws_p000.yaml`, p=0 | 41000–41029 | 30/30 | 4–4 | 0 | 0.500000 |
| `higen_ws_p010.yaml`, p=0.1 | 42000–42029 | 30/30 | 2–7 | 0.612949 | 0.389952 |
| `higen_ws_p100.yaml`, p=1 | 43000–43029 | 30/30 | 2–9 | 1.335324 | 0.107453 |

Every graph has mean degree four. The SD column averages each graph's population
degree SD, not the SD of cohort means. Per-sample seeds, node/edge counts,
connectivity/components, degree min/max/mean/SD/histogram, and average unweighted
clustering are in [manifest-p000.json](manifest-p000.json),
[manifest-p010.json](manifest-p010.json), and [manifest-p100.json](manifest-p100.json).

At p=0, distinct independent RNG seeds all yield the identical deterministic ring
lattice. These are 30 generated samples, but not 30 distinct graph structures.
This degeneracy is intrinsic to the requested condition and was not hidden through
perturbation or deduplication. For future seeds producing disconnected graphs,
the loader records and preserves the raw cohort then explicitly fails rather
than silently filtering or changing the distribution. Supporting such graphs
requires a separately reviewed preprocessing decision.

## Preprocessing, caches, and splits

The WS loader enters through `get_multilevel_graph_dataset` and calls the existing
`get_HG_of_orders`, NetworkX-to-PyG conversion, and SC0 implementation. It passes
`to_remove_minor_CG=False`. SC0 keeps the existing K=3…7 search for these 30-node
graphs, `n_init=1000`, and highest-modularity selection. Coarsening seed is
`2718 + sample_id`, passed as the spectral estimator's `random_state`; repeated
K candidates use that explicit seed. BFSDC is unchanged. No cheaper clustering
or reduced initialization count was substituted.

Namespaces under `data/ws/<condition>/<cache_id>/` include generator parameters,
raw seed, number of samples, coarsening seed/algorithm/levels, ordering, level
alignment, split settings, relevant dependency versions, and SHA256 hashes of
the WS/preprocessing/coarsening/reordering/conversion/graph-helper sources.
Cached raw cohorts, per-graph HGs, and runner split files share this namespace.
A manifest mismatch raises an error. `is_overwrite_precompute=true` or the
preparation CLI's `--rebuild` actually recomputes each selected HG. A matching
cache is reused only when overwrite is false; missing HGs are built.

Current cache IDs:

- p=0: `2b810fb814e1ca10` — raw cohort only; no SC0/training.
- p=0.1: `955b0c33b434de2e` — all 30 raw graphs and HGs.
- p=1: `e727219aa359e941` — raw cohort only; no SC0/training.

Splits use `numpy.random.RandomState(2026).permutation(30)`, then disjoint slices:

- Train, 24 IDs: `14,10,21,22,23,8,11,3,18,9,28,15,29,4,16,17,7,0,27,2,12,5,19,20`.
- Validation, 3 IDs: `25,13,24`.
- Test, 3 IDs: `26,6,1`.

All three configurations use these same index assignments on their independently
seeded cohorts. Model/root-size statistics are fitted only on the training split.
The runner's old prefix-based overlapping validation slice is fixed for newly
prepared datasets, and test/total counts account for validation correctly.
Pre-existing legacy cached splits are not migrated automatically; WS always
constructs and audits its split files from the manifest's deterministic rule.
WS configs explicitly enable seeded shuffling; other configs retain their default
nonshuffled ordering while gaining disjoint slices on fresh preprocessing.

## Baseline and execution

All `model` settings are exactly equal to `configs/higen_smoke.yaml`, verified by
the contract test: CustomGatedGCN+Transformer, eight GPS layers, width 16,
`mix_multinomial`, six mixture components, SignNet/RWSE/Cycles, and the same
generation/completion/sampling and augmentation options. BFSDC and one canonical
ordering are unchanged. These are the existing small smoke model dimensions,
not a claim to reproduce the paper's full-size benchmark setup.

Training seed: 1234 for Python, NumPy, and PyTorch. Adam LR=0.0005, batch size two,
five sampled subgraphs per example, zero workers, no AMP, one epoch. Only p=0.1
was trained. CPU thread environment was limited to one for predictable small-run
overhead. No packages were installed or upgraded during this task. Versions are
in [environment.txt](environment.txt); platform/Python in [platform.txt](platform.txt).

Executed experiment commands (from repository root; output redirected to the
matching report log/JSON files):

```bash
git status --short --branch
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR=/tmp/higen-matplotlib
.venv/bin/python -B -m scripts.prepare_ws -c configs/higen_ws_p010.yaml --limit 2 --rebuild
.venv/bin/python -B -m scripts.prepare_ws -c configs/higen_ws_p000.yaml --raw-only
.venv/bin/python -B -m scripts.prepare_ws -c configs/higen_ws_p100.yaml --raw-only
.venv/bin/python -B main.py -c configs/higen_ws_p010.yaml --gpu -1 --tag integration
/usr/bin/time -p .venv/bin/python -B main.py -c exp/ws/ws_n30_k4_p010/-integration/config.yaml --gpu -1 --test --model_name 1 --tag generation
.venv/bin/python -B -m scripts.evaluate_ws --config configs/higen_ws_p010.yaml --generated exp/ws/ws_n30_k4_p010/-integration/-generation/gen_graphs_epoch_0000001.pickle.xz
.venv/bin/python -B -m scripts.test_ws_integration
.venv/bin/python -B -m scripts.check_ws_artifacts
/usr/bin/time -p .venv/bin/python -B main.py -c exp/ws/ws_n30_k4_p010/-integration/config.yaml --gpu -1 --test --model_name 1 --tag generation-repeat
git diff --check
```

The tiny test ran before training and asserted that its two reconstructed leaves
were isomorphic to the original raw samples. These HGs were then reused; training
built the remaining 28. The artifact audit was run twice, the second time adding
an explicit all-30 coarse/leaf weight check. Each audit reused two HGs and then
forced two fresh SC0 rebuilds; it did not retrain or alter the cohort.

| Stage | Runtime evidence |
|---|---|
| Initial tiny two-HG preparation and isomorphism checks | 3.5371 s, `preprocess-tiny.log` |
| Training invocation, log creation through final epoch loss | 26.213 s, timestamp interval in `train.log`; includes remaining SC0 preprocessing, excludes initial interpreter startup |
| Train/dev/test counts logged through final epoch loss | 0.678 s, includes model/loader setup and 12 optimizer steps |
| Generation invocation including cache load, plots, startup | 4.07 s wall, `generation.log` |
| Model generation per graph/batch | 0.03646 s mean, batch size one, `generation.log` |
| Matching 30-HG cache loading during generation | 0.1003 s, `preprocessing-generation-cache.json` |
| Final all-30 audit plus two SC0 rebuilds | 3.3945 s, `artifact-audit.log` |
| Repeated generation invocation | 4.06 s wall, `generation-repeat.log` |

The full training invocation was not wrapped in an external wall timer, so its
log interval is reported explicitly rather than presented as total process time.
Evaluation runtime is recorded directly in `evaluation.json`.

## Training, generated graphs, and comparisons

Twelve finite batch losses, range 1.744806–2.618640, mean **2.0828521649042764**.
The epoch loss is the runner's mean batch NLL, not a held-out likelihood. Exact
values are in [training-results.json](training-results.json). Validation is split
correctly but the existing trainer does not use it for early stopping or model
selection; no validation loss is claimed. The single epoch-one checkpoint was
used without selecting among checkpoints.

| Generated sample | Nodes | Edges | Connected | Leaf self-loops | Edge-weight sum | Maximum weight | Average topology clustering |
|---|---:|---:|---|---:|---:|---:|---:|
| 0 | 22 | 34 | yes | 0 | 60 | 13 | 0.319697 |
| 1 | 22 | 36 | yes | 0 | 60 | 13 | 0.393398 |
| 2 | 22 | 36 | yes | 0 | 60 | 13 | 0.385823 |

All three have two nonempty undirected levels, positive finite integer weights,
valid community membership, and exact coarse/leaf weight aggregation. All 30
preprocessed training/reference HGs also retain unit-weight leaves isomorphic to
their raw inputs and pass hierarchy checks. Generated weighted mass is preserved,
but their node/edge counts do not match the raw 30-node/60-edge binary samples.
`NumEdges` with a multinomial distribution does not enforce those binary counts.
No clipping, binarization, size matching, rejection, or sample replacement was done.

The same checkpoint and seeds generated **byte-identical** serialized outputs on
repeat (SHA256 `f3b0671eee2c0021cfd4486e7facc191c72e45d1d9cba5b8a6fd6211233100c0`).
This verifies same-environment generation reproducibility, not cross-platform
equivalence or repeated training reproducibility. See [reproducibility.json](reproducibility.json).

Basic test-reference comparisons include all three generated graphs and all three
raw held-out samples (IDs 26,6,1):

- Degree histogram MMD²: **0.25243636844057527**.
- Clustering histogram MMD²: **0.4142920420335392**.

Convention: unweighted graph topology; NetworkX degree and clustering ignore stored
edge weights. Graph artifacts stay unchanged. Each per-graph histogram is
normalized; clustering uses 100 fixed bins on [0,1]. The biased MMD² estimator uses
`k(x,y)=exp(-TV(x,y)^2/(2*sigma^2))`, sigma=1, including diagonal self-kernel terms.
No reference/generated graph is filtered or matched by size. This is a small,
explicit comparison path independent of DGL and the broken legacy evaluation CLI.
It is not a claim to match all paper benchmark conventions. Details and per-graph
properties are in [evaluation.json](evaluation.json).

## Modification log and implications

| File(s) | Change | Reason / scientific implications |
|---|---|---|
| `utils/dataset/watts_strogatz.py` | Configurable ordinary WS generator; per-sample statistics; deterministic split helper; manifest and source/config/version-based HG cache; no filtering/retries; explicit disconnected failure | Adds the requested synthetic cohorts without conditioning their distribution. Cache identity prevents reuse across incompatible configurations; explicit overwrite is honored. |
| `utils/dataset/dataset_preprocessing.py` | Dispatch WS configurations to the new loader | Reuses the existing HG conversion and ordering rather than synthetic smoke HGs. Existing dataset dispatch remains available. |
| `utils/dataset/graph_corsening.py` | Optional spectral `random_state`; forward per-sample coarsening seed | Makes the existing SC0 randomness reproducible without changing K search or initialization count. Other callers retain `random_state=None`. |
| Same coarsening file | Initialize best modularity at negative infinity instead of zero | Prevents a missing partition when all candidate modularities are nonpositive. This affects that edge case; tested WS samples have positive winners, so it does not alter their selected objective. |
| `higen_runner.py` | Prepare WS namespace; pass dataset config; never drop incomplete WS HGs; deterministic disjoint split selection and saved indices; corrected counts | Fixes train/dev leakage for fresh splits. WS runs reconstruct split files from all matching HGs instead of relying on legacy cached split discovery. No validation-driven model selection added. |
| `main.py` | Seed Python `random` alongside NumPy/PyTorch | Completes RNG setup; no ordering method changed. May change previously unseeded Python-random paths; BFSDC baseline is unchanged. |
| Same entrypoint | Clear training-resume flag before constructing a test runner | Keeps generation outputs in the requested test directory instead of accidentally redirecting them into the training folder. No change to weights or generation math. |
| `configs/higen_ws_p000.yaml`, `higen_ws_p010.yaml`, `higen_ws_p100.yaml` | Separate cohorts, seed ranges and experiments; one CPU epoch; 24/3/3 splits | All model dictionaries match the existing smoke baseline; dataset/split/path/device settings change. |
| `utils/structural_metrics.py` | HG validity checks and explicitly defined degree/clustering histogram MMD² | Adds basic topology evaluation without optional DGL dependencies or artifact postprocessing. Weight convention is disclosed above. |
| `scripts/prepare_ws.py`, `scripts/evaluate_ws.py` | Bounded preprocessing/raw-only and held-out evaluation CLIs | Makes integration steps runnable independently. |
| `scripts/test_ws_integration.py`, `scripts/check_ws_artifacts.py` | Contracts, seed checks, source/config cache separation, reconstruction/split/cache/rebuild audits | Four contracts pass; actual artifact checks pass. Does not add training. |
| `.gitignore`, README, this report and attached logs/JSON | Ignore local WS caches; document setup, commands, outputs and limitations | No scientific behavior change. Prior smoke changes remain separate in the working tree. |

## Warnings and work before a full comparison

No fatal errors occurred in this integration run. Nonfatal warnings remain for
optional Lightning in GraphGym, list-based tensor indexing deprecated after
PyTorch 2.8, and missing explicit meshgrid indexing. The environment remains
pinned to PyTorch 2.8.0. Raw p=0 degeneracy and generated nonbinary weights/count
mismatch are experimental limitations, not errors concealed by preprocessing.

Before drawing conclusions: agree on a common training budget and checkpoint
selection procedure; train p=0 and p=1; increase independent cohorts and generated
samples; repeat model/data seeds and quantify uncertainty; include raw and
coarsened organization summaries; establish the intended weighted-vs-binary metric
convention and node-count diagnostics. Do not silently switch distributions or
completion heuristics to improve this pilot result. SC0 cluster choice itself is
part of the hierarchy construction and should be reported alongside quality.

The legacy full evaluation CLI, DGL/GIN metrics, spectral/orbit comparisons, and
old non-WS split caches have not been repaired or validated here. Disconnected WS
support is deliberately fail-fast. No full-scale or all-condition SC0/training
run has been started.

Local output locations (ignored by Git):

- Training checkpoint/config/stats: `exp/ws/ws_n30_k4_p010/-integration/`.
- Generated compressed HGs, PNGs and model summary:
  `exp/ws/ws_n30_k4_p010/-integration/-generation/`.
- Repeat generation: same parent under `-generation-repeat/`.
- Raw cohorts/HGs/split files: the `data/ws/<condition>/<cache_id>/` namespaces above.

Sources checked for generator and seed semantics:
[NetworkX WS](https://networkx.org/documentation/stable/reference/generated/networkx.generators.random_graphs.watts_strogatz_graph.html),
[scikit-learn SpectralClustering](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.SpectralClustering.html).
