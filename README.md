# HiGen: Hierarchical Graph Generative Networks

<!-- research-handover:start -->
## Completed dataset and hierarchy research handover

Start with the [teammate quick-start](docs/research-handover/README.md) for the
completed dataset/hierarchical-representation contribution, canonical results,
reproduction and artifact-transfer requirements, and documentation-only GPU
extension recommendations. The [comprehensive report](docs/research-handover/RESEARCH_HANDOVER.md)
also has a [standalone HTML version](docs/research-handover/RESEARCH_HANDOVER.html).
Historical and teammate documentation below is preserved.
<!-- research-handover:end -->

Official pytorch implementation for
**HiGen ([paper](https://arxiv.org/abs/2305.19337) )**

> **Abstract**
Most real-world graphs exhibit a hierarchical structure, which is often overlooked by existing graph generation methods.
To address this limitation, we propose a novel graph generative network that captures the hierarchical nature of graphs and successively generates the graph sub-structures in a coarse-to-fine fashion.
At each level of hierarchy, this model generates communities in parallel, followed by the prediction of cross-edges between communities using separate neural networks.
This modular approach enables scalable graph generation for large and complex graphs.
Moreover, we model the output distribution of edges in the hierarchical graph with a multinomial distribution and derive a recursive factorization for this distribution.
This enables us to generate  community graphs with integer-valued edge weights in an autoregressive manner.
Empirical studies demonstrate the effectiveness and scalability of our proposed generative model, achieving state-of-the-art performance in terms of graph quality across various benchmark datasets.

This implementation adapts and used the codes of the [GraphGPS model](https://github.com/rampasek/GraphGPS) in this work.
Additionally, the structure-based metrics from [GRAN](https://github.com/lrjconan/GRAN) and the GNN-based metrics from [GGM-metrics](https://github.com/uoguelph-mlrg/GGM-metrics) are employed for evaluating the generated graph samples.

## Usage
**TRAIN**
To train the model, simply run:
- ```python main.py -c configs/{conf}.yaml```

For more specific training, run the following scripts
- ```python main.py -c configs/higen_Enz.yaml --hp dist=mix_multinomial+PartBern,layer_type_gps=CustomGatedGCN+BiasedTransformer```

**Dataset Preprocessing**

To train on a new dataset, the code first needs to perform graph coarsening to create hierarchical graphs (HGs) from a raw graph dataset in NetworkX. The current version includes Spectral Clustering (SC). To use SC for coarsening, set `dataset.coarsening_alg=SC0` and `dataset.is_overwrite_precompute=true` in the yaml file.

## Dependencies
This package is mainly built upon:
`Python 3.8`, `PyTorch 1.13.1`, `torch-geometric 2.2`

Rest of  dependencies can be installed via

  ```pip install -r requirements.txt```

## Windows environment and smoke run

Use Python 3.10 and the dependency versions in `pyproject.toml` / `uv.lock`:

```powershell
uv sync --locked
.\.venv\Scripts\python.exe main.py -c configs/higen_smoke.yaml
```

The CUDA environment uses PyTorch 2.8.0 with CUDA 12.9 and matching prebuilt
PyG extensions. NumPy stays below 2 for compatibility with pyemd 1.0.0.
The smoke config builds three synthetic hierarchical graphs, trains for one
epoch, and saves a checkpoint under `exp/smoke`. Its caches are stored under
`data/smoke`; rerunning rebuilds these synthetic caches. To run on CPU, append
`--gpu -1`.

## Datasets
Datasets should be unzipped to directory: `data`

## Apple Silicon CPU smoke run

Verified with Python 3.10.22, PyTorch 2.8.0, and PyG 2.6.1. This setup
supports the existing synthetic smoke configuration; it is not a replacement
for all optional dataset/evaluation dependencies. Xcode Command Line Tools
are needed to build the native CPU `torch-scatter` extension.

```bash
uv python install 3.10
uv venv --python 3.10 .venv
uv --no-config pip install --python .venv/bin/python -r requirements-macos-smoke.txt
MAX_JOBS=2 uv --no-config pip install --python .venv/bin/python --no-build-isolation torch-scatter==2.1.2
export MPLBACKEND=Agg
export MPLCONFIGDIR="$PWD/.venv/matplotlib-cache"
.venv/bin/python -B main.py -c configs/higen_smoke.yaml --gpu -1
.venv/bin/python -B main.py -c exp/smoke/simple/-/config.yaml --gpu -1 --test --model_name 1
.venv/bin/python -B scripts/validate_smoke.py exp/smoke/simple/-
```

`--no-config` bypasses the CUDA-specific uv sources in `pyproject.toml`.
Run these commands from the repository root. The default run directory is
`exp/smoke/simple/-`; rerunning overwrites its epoch-one checkpoint and generated
graphs. The saved configuration points generation to the checkpoint. Use only
trusted local pickle artifacts with the validator.

See [the smoke experiment record](reports/macos-smoke-2026-11-13/REPORT.md)
for exact versions, losses, validity checks, implementation fixes, and limitations.

## Hierarchical Graph Generation

### Watts–Strogatz integration experiments

`configs/higen_ws_p000.yaml`, `higen_ws_p010.yaml`, and `higen_ws_p100.yaml`
define separate 30-graph conditions with 30 nodes, k=4, and p=0/0.1/1.
The one-epoch CPU baseline preserves all model settings and BFSDC ordering from
`higen_smoke.yaml`. These are integration configurations, not converged benchmarks.

After installing the macOS environment above, run from the repository root:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR="$PWD/.venv/matplotlib-cache"
.venv/bin/python -B -m scripts.prepare_ws -c configs/higen_ws_p010.yaml --limit 2 --rebuild
.venv/bin/python -B main.py -c configs/higen_ws_p010.yaml --gpu -1 --tag integration
.venv/bin/python -B main.py -c exp/ws/ws_n30_k4_p010/-integration/config.yaml --gpu -1 --test --model_name 1 --tag generation
.venv/bin/python -B -m scripts.evaluate_ws --config configs/higen_ws_p010.yaml --generated exp/ws/ws_n30_k4_p010/-integration/-generation/gen_graphs_epoch_0000001.pickle.xz
.venv/bin/python -B -m scripts.test_ws_integration
```

To generate another condition's raw cohort without coarsening/training, use
`scripts.prepare_ws` with its configuration and `--raw-only`. The loader records
every graph and its seed/properties, uses disjoint 24/3/3 splits, and namespaces
raw/HG/split artifacts by configuration, preprocessing source hashes, and library
versions. `--rebuild` forces actual coarsening; otherwise only missing matching
hierarchies are built. Disconnected inputs are retained raw and fail explicitly
instead of being filtered or replaced. Use trusted local pickle artifacts only.

See the [WS integration report](reports/ws-integration-2026-11-13/REPORT.md) for
results, exact seeds/splits, runtime evidence, evaluation conventions, and limits.

The [controlled preliminary comparison](reports/ws-preliminary-2026-11-13/REPORT.md)
uses `configs/ws_preliminary/`: the same 240 optimizer steps (20 epochs) and 30
generated samples for every p, with final-checkpoint-only evaluation. Its commands,
CSV, plots, size traces and provenance audits are recorded in that report.
`python -B -m scripts.run_ws_preliminary` executes that bounded protocol and refuses
to overwrite completed checkpoints. Binary topology evaluation preserves all
weighted outputs. The size traces explain why the multinomial reconstruction does
not necessarily realize its sampled 30-node target; no node-count forcing is used.

The [multi-seed validation](reports/ws-multiseed-2026-11-13/REPORT.md) expands to
120 graphs per condition, fixed 84/12/24 splits, three model seeds, 30 epochs
(1,260 optimizer steps/model), and 60 generated samples/model. Its nine configs
are in `configs/ws_multiseed/`. Preparation, sequential execution and reporting
commands are in the accompanying `PROTOCOL.md`; the driver refuses to overwrite
existing runs. The report includes per-seed results, sample SDs, exact topology
diversity and RNG-continuity audits. All weighted artifacts are retained.

Barabási–Albert cohorts are supported through `dataset.generator: barabasi_albert`
and a `dataset.ba` block (`n`, `m`, `num_graphs`, `seed`). The three BA configs in
`configs/ba_multiseed/` use n=30, m=2, 120 graphs, 84/12/24 splits and the unchanged
WS model/budget. `scripts.prepare_ba` supports bounded `--limit` preparation and
explicit `--rebuild`; the shared `scripts.evaluate_ws` CLI also evaluates BA and
adds optional `--hub-diagnostics` without changing primary metrics.
See [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) for preserved history and the
[BA report](reports/ba-multiseed-2026-11-13/REPORT.md) for commands, results, hubs,
plots and cross-family limitations. Original weighted files remain intact.

Original TU IMDB-BINARY is supported by `dataset.generator: imdb_binary` and a
`dataset.imdb` block (`root`, `num_graphs`, `selection_seed`). The configurations
in `configs/imdb_binary/` use 120 unfiltered source identities, 84/12/24 splits,
two-level SC0 and the established three-seed budget. Input width is fitted to the
training maximum only. `scripts.audit_imdb_source` records provenance, exact
raw/PyG topology agreement, source duplicates and cross-split isomorphism overlap;
`scripts.prepare_imdb --limit 2` performs bounded real preprocessing.
See [the IMDB report](reports/imdb-binary/REPORT.md) for execution, density/size
diagnostics, unresolved license status and the two retained generation-cap failures.
No labels, source features, size filtering or LCC reduction are used.

| |  | |
| :---: | :---: | :---: |
|<img width="200" alt="HG_L2" src="_img/HG_L2.png">  | <img width="400" alt="Comm_gen" src="_img/Comm_gen.png">| <img width="400" alt="BP_gen" src="_img/BP_gen.png">|

| |  |
| :---: | :---: |
|<img width="400" alt="Comm_AR" src="_img/Comm_AR.png">	| <img width="200" alt="mnbn" src="_img/mnbn.png"> |

## Cite
To cite this [paper](https://arxiv.org/abs/2305.19337):.

```
@article{karami2023higen,
  title={HiGen: Hierarchical Graph Generative Networks},
  author={Karami, Mahdi},
  journal={arXiv preprint arXiv:2305.19337},
  year={2023}
}

```

## Questions/Bugs
Please, submit a Github issue.

## Redesigned protocol: Step A engineering infrastructure

The versioned width-64 fixed-update runner and PSD evaluator are documented in
[reports/protocol-engineering/README.md](reports/protocol-engineering/README.md).
They use explicit archived caches, exact mid-epoch resume, validation/test routing,
and separate output directories. Historical workflows and artifacts are preserved.
Only bounded unit/integration tests have been run; the documented 100-update smoke
command has **not** been executed. Constant LR and disabled clipping are engineering
defaults, not a selected final scientific training protocol.
