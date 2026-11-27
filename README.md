# HiGen: Hierarchical Graph Generative Networks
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

## Apple Silicon smoke run

Create a separate Python 3.10 environment and install the Mac dependencies:

```sh
uv venv .venv --python 3.10
uv --no-config pip install --python .venv/bin/python -r requirements-macos.txt
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python main.py -c configs/higen_smoke_mps.yaml
```

The smoke configuration runs one epoch on MPS and saves its checkpoint under
`exp/smoke`. For other configurations, set `device: mps` and `use_gpu: true`.
Run without `--amp`: the MPS training path currently uses float32. The fallback
allows supported PyTorch operations without MPS kernels to run on the CPU;
other configurations and generation may require additional compatibility work.

To compare training speed on CPU and MPS, run:

```sh
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python scripts/benchmark_devices.py
```

Use `--config` for another dataset and model configuration, and `--warmup`,
`--steps`, and `--repeats` to adjust the benchmark. The script alternates device
order, runs float32 training steps including data loading and transfers, and
synchronizes MPS before and after each step. It writes timings and losses to
`exp/benchmark/results.json` and the run log alongside it. The default synthetic
smoke workload is small; use a representative dataset for performance decisions.

## Datasets
Datasets should be unzipped to directory: `data`

## Hierarchical Graph Generation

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

### Reproducing the ENZYMES experiment

A separate configuration and cache preserve the existing experiment. The supplied
`data/ENZYMES.pkl` contains 562 graphs supplied with the original code; the reason it differs from the paper's
600-graph dataset is unknown. The audit and graph IDs for the new disjoint split
are in `data/paper_split/enzyme/split_manifest.json`. To recreate the split in a
new directory, run `python scripts/prepare_enzyme_split.py --output <new-directory>`;
set `dataset.data_path` in the configuration to its parent directory. The script
copies the existing precomputed train/test graphs; it does not reconstruct the
missing original graphs or repeat Louvain partitioning.

For a separate topology-grouped split, supply `--topology-grouped` and a new
output directory. The current seeded split is `data/confirmatory_split/enzyme/`;
its manifest records the topology groups and audit. Grouping ignores attributes,
so isomorphic leaf topologies cannot cross splits even if their attributes differ.
Models must be retrained for this split; the legacy results remain separate.

Train a fresh model with `python main.py -c configs/higen_Enz_paper.yaml`.
This configuration uses the paper's learning rate and an explicit generation
completion setting. The exact generation setting used for the paper is unknown.

To train independent CPU runs for multiple seeds from one configuration:

```sh
.venv/bin/python scripts/train_seeds.py --config configs/higen_Enz_paper.yaml --seeds 1234,1235,1236 --output exp/bfsdc_multiseed
```

If a matched community-block study is interrupted, stop its original process
first and restart the study with:

```sh
MPLCONFIGDIR=/tmp/higen_mpl .venv/bin/python scripts/run_community_block_study.py \
  --output exp/community_block_study_20261117 --resume
```

This reuses verified completed models and evaluations. Each unfinished model is
trained again from epoch 1 with its original seed in a new attempt directory;
its partial checkpoints and logs are preserved. Partial evaluations restart in
new directories. Progress and commands are recorded in the latest
`resume_history/invocation_*/state.json`. The restart checks the recorded source,
cache, environment, configurations and checkpoint hashes. It refuses to start
while a recorded process is still active. The outer orchestration script is
allowed to differ because this restart support changes it; model, training and
evaluation source changes are rejected.

If the output directory already exists, the launcher refuses to overwrite it.
Each seed gets a scoped source and input provenance snapshot, including cache and
split hashes, package inventory, Git state, command and seed roles. Pass
`--permutation-seed` for a fixed permuted cache; an omitted value is recorded as
unknown/not applicable. Training also records actual loaded graph order, the
runner-saved configuration and checkpoint hashes after execution. These records
do not prove inputs were unchanged during a run. Each seed gets an input YAML,
training log and separate checkpoint directory. `runs.json` records commands,
checkpoint paths and status. Runs execute sequentially and stop on failure;
choose a new output directory to preserve prior runs. Add `--prepare-only` to inspect the
configurations without training. The shared precomputed dataset and split are
unchanged; the base configuration must disable resume and preprocessing overwrite.
Evaluate each checkpoint directory separately with the evaluator below.

To prepare a separate fixed-hierarchy within-community ordering:

```sh
.venv/bin/python scripts/prepare_within_community.py --seed 5678 --output data/within_community_5678
```

This reads the existing BFSDC split and writes a new dataset, `config.yaml`, and
`permutations.json` containing old-to-new node mappings and the permutation seed.
The output must not exist. It keeps the communities and parent graph fixed,
rebuilds community and cross-community edges, and checks weighted adjacency,
membership, and hierarchy totals for every graph. Every non-singleton community
changes order; identity random draws are replaced by a rotation. Positional
features are computed by the existing training path rather than stored in these
caches. The implementation rejects unexpected cached attributes and is limited to
the current two-slot ENZYMES hierarchy. Use the generated configuration with
`scripts/train_seeds.py` after resolving the issue below.

**Experiment limitation:** with `is_connected_graph: true`, the training loader
skips nodes that have no edge to earlier nodes in their community. Random orders
can create such nodes, so the resulting objective may omit training cases. The
preparation script records their counts and warns; a successful smoke run does
not establish a controlled comparison. Investigate this behavior before running
the ablation or changing the model assumptions.

### Disconnected-prefix diagnostic

Run the following from the repository root when ready (it is not run automatically):

```sh
.venv/bin/python scripts/check_disconnected_prefix.py --output exp/disconnected_prefix_check
```

The output directory must be new. The CPU diagnostic uses the existing ENZYMES
cache and creates an isolated configuration with `is_connected_graph: false`.
It checks a synthetic three-node zero-prefix case, finds a real reordered cached
graph with a zero-prefix case, checks loader retention, exercises both levels and
the bipartite path, runs 16 optimizer steps across four reordered graphs, reloads a checkpoint,
generates 12 graphs, and computes diagnostic metrics against a few validation
graphs. It writes the graph, checkpoint, generated samples and `report.json` in
the output directory. A failure raises an error and is recorded in the report.
The orbit metric uses a shared temporary file; do not run it concurrently with
another ORCA evaluation. `--graphs`, `--training-graphs`, and `--steps` control
the generated sample count, training graph count, and optimizer steps. This small check
does not establish full correctness, convergence, or meaningful metric quality.

### Paired ordering pilot

To prepare a fixed-hierarchy within-community cache and train a BFSDC pilot
followed by the corresponding reordered pilot:

```sh
python scripts/train_ordering_pilot.py --output exp/ordering_pilot
```

The output directory must not exist. By default, each model trains on CPU for
50 epochs with training seed 1234, and the separate permutation seed is 5678.
Change these with `--epochs`, `--training-seed`, `--permutation-seed`, or
`--gpu`. Both runs use the same split, training settings and
`is_connected_graph: false`; only the cached node ordering differs. The script
prints progress and saves `bfsdc.log`, `within_community.log`, input configs,
the generated cache and `runs.json` under the output directory. Each run saves
checkpoints in its own directory. A 1,000-epoch run saves epochs 400, 600,
800 and 1,000 (and epoch 200); other durations use an interval that also saves
the final epoch. For durations relatively prime to 200 this means saving every
epoch. It stops if preparation or the first
run fails, preserving the artifacts; pick a new output directory to restart.

This is a short engineering pilot, not a full paper reproduction. It does not
evaluate checkpoints automatically, and its 50-epoch checkpoint is not among the
standard full-run selection epochs. A successful run alone does not establish a
controlled ordering effect or prove arbitrary-order generation is correct.
For the completed 50-epoch pilot, run these sequentially from the repository
root. Each uses its own training configuration and cache; the second checks its
settings and split against the first. Both output directories must be new.
ORCA uses a shared temporary file, so do not run the evaluations concurrently.

```sh
.venv/bin/python scripts/evaluate_checkpoints.py --config exp/ordering_pilot/bfsdc.yaml --model-dir 'exp/ordering_pilot/checkpoints/enzyme/-bfsdc' --epochs 50 --seeds 1234,1235,1236 --output results/ordering_pilot_bfsdc
.venv/bin/python scripts/evaluate_checkpoints.py --config exp/ordering_pilot/within_community.yaml --model-dir 'exp/ordering_pilot/checkpoints/enzyme/-within_community' --epochs 50 --seeds 1234,1235,1236 --output results/ordering_pilot_within_community --compare-audit results/ordering_pilot_bfsdc/audit.json
```

Run the second command only after the first succeeds. The evaluator writes
per-seed generated graphs, scores, logs and audits. Epoch 50 is the only
candidate, so there is no meaningful checkpoint selection. These three seeds
measure generation variability for one training run, not training-seed
uncertainty. Compare the two false-connectivity pilots with each other; the
older full BFSDC baseline used true. A passing audit does not establish
arbitrary-order generation correctness. See `protocol.md` for audit limits.

For a full run, select a checkpoint on validation MMD and evaluate it on test:

```
python scripts/evaluate_checkpoints.py --config <run-config.yaml> --model-dir <checkpoint-directory> --epochs 400,600,800,1000 --seeds 1234,1235,1236 --output <new-results-directory>
```

The selection criterion is the unweighted mean of degree, clustering, spectral,
and orbit MMD across the listed generation seeds, using the total-variation kernel
for comparison with Table 9. Test results are computed only for the selected
checkpoint. Use checkpoints trained on this split: old checkpoints trained on the
previous split have seen some graphs now assigned to validation and test.

To score the saved epoch-1000 graphs for the paired full runs without generating
again, run this from the repository root. The output files must not exist. The
script checks the current settings and split against each original audit, validates
graph counts, recalculates validation scores against the saved values, and records
test scores and ORCA counts. Run sequentially because ORCA uses a shared temporary
file; do not run other ORCA evaluations concurrently.

```sh
for seed in 1234 1235 1236; do
  for ordering in bfsdc within; do
    .venv/bin/python scripts/audit_saved_evaluation.py \
      --results-dir "results/ordering_full_seed_${seed}_${ordering}" \
      --epoch 1000 \
      --output "results/ordering_full_seed_${seed}_${ordering}/epoch_1000_audit.json" || break 2
  done
done
```

The new audit contains per-generation-seed test scores; average those within each
trained model before calculating variability across training seeds. Saved records
cannot recover individual generation attempts or independently prove training
provenance. A failed run may leave a partial output file; inspect it before retrying.

## Research artifact retention

Git tracks research code, configurations, reports, and compact evaluation evidence in
`results/`, including saved generated samples and provenance archives. TensorBoard
events, model summaries, and logs are local outputs. New data files, the paper PDF,
and `exp/` (including checkpoints and full run records) are not added to Git.
Data files already tracked in the repository remain tracked.

Keep an independent backup of the excluded data and experiment directories, including
checkpoints, source snapshots, configurations, manifests, and logs referenced by the
reports. Git alone cannot reproduce or audit every run. No external backup location
has been established by this policy. Regenerated caches must be checked against the
recorded manifests and hashes before reuse; do not overwrite existing runs.
