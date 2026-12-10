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

## Reproducibility project (GDL course)

This fork is a university reproducibility study of HiGen. Its final report is
**[`gdl_final_report.pdf`](gdl_final_report.pdf)** in this directory:
*Reproducibility and Critical Extensions of HiGen: Hierarchical Graph Generative Networks*.
It is a copy of the report compiled on `andrii/paper-fixes`, where its LaTeX source,
figures and supporting reports are kept under `artifacts/reports/final-report/`.
The LaTeX template under [`report/`](report/) is the course template and is separate from the final report.

The work is split across three branches. They are **not merged** into `main`, because their
changes to shared model, data and evaluation code would alter each other's results.
Each branch's final commit is frozen with a tag, so it can be reproduced exactly.
To reproduce a result, check out its tag, not `main`:

| Tag | Branch | Commit | Contents |
| --- | --- | --- | --- |
| `paper-fixes-final` | `andrii/paper-fixes` | `0ecbea4` | Paper-fidelity fixes (all behind config switches whose defaults keep the released behaviour), reproduction tooling and protocols, backbone ablation (GraphGPS/GRIT/GatedGCN+), final report |
| `permutation-final` | `permutation-ablations` | `dc7fa31` | Node-ordering and permutation-sensitivity experiments (within-community augmentation, confirmatory orderings), their results and audits, and the ordering-contribution write-up |
| `synthetic-experiments-v1` | `new-datasets` | `be7b139` | New datasets (Watts–Strogatz, Barabási–Albert, IMDB-B), with a separate train/dev/test split, hierarchy cache and provenance records. Includes all raw results (about 200 MB) and a research summary in `reports/final-research-report/` |

```bash
git fetch --tags
git checkout paper-fixes-final   # or permutation-final, synthetic-experiments-v1
```

Each tag carries its own environment files (`pyproject.toml` / `uv.lock`) and configs.
`main` itself contains the released HiGen code, the Windows/CUDA smoke setup, the report template and the final report PDF.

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
