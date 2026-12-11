# Reproducibility and Critical Extensions of HiGen

This repository accompanies our reproducibility study and critical extensions of **HiGen: Hierarchical Graph Generative Networks** ([Karami, ICLR 2024](https://arxiv.org/abs/2305.19337)).

- **Final Report:** [`report/gdl_report.pdf`](report/gdl_report.pdf) (LaTeX sources and figures in [`report/`](report/))
- **Paper-vs-Code Audit:** [`docs/higen-paper-vs-code.md`](docs/higen-paper-vs-code.md)
- **Full Experiment Guide:** [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md)

---

## Repository Structure

```text
├── main.py              # Unified single-command entry point for all experiments (RQ1–RQ5)
├── higen_runner.py      # Epoch- and step-based HiGen trainer, sampler, and evaluator
├── model_higen.py       # HiGen model with paper-fidelity switches, leaf repair, GRIT/GatedGCN+
├── model_gran.py        # 7-layer GRAN baseline runner (RQ4 matched node-ordering comparison)
├── utils/               # Backbones, encoders, datasets (WS/BA/IMDB-B), orderings, metrics, BN cal
├── configs/             # One self-contained YAML config per experiment in the report
│   ├── higen_smoke.yaml
│   ├── rq1_reproduction/
│   ├── rq2_noise/
│   ├── rq3_backbones/
│   ├── rq4_ordering/
│   └── rq5_regimes/
├── data/                # Tracked benchmark datasets and archives (SBM, ENZYMES, Protein, Ego)
├── docs/                # Paper-vs-code audit and experiment protocol documentation
└── report/              # Final report LaTeX sources, figures, bibliography, and compiled PDF
```

---

## Setup

### 1. Python Environment

Use Python 3.10 with [`uv`](https://docs.astral.sh/uv/) and the locked dependencies in `pyproject.toml` / `uv.lock`:

```bash
uv sync --locked
```

### 2. Compile ORCA (required for 4-orbit MMD in RQ1–RQ4)

- **Linux / macOS:**
  ```bash
  g++ -O2 -std=c++11 -o utils/orca/orca utils/orca/orca.cpp
  ```
- **Windows (Visual Studio x64 Developer Prompt):**
  ```bat
  cl /nologo /O2 /EHsc utils\orca\orca.cpp /Fe:utils\orca\orca.exe /Fo:utils\orca\orca.obj
  ```
  You may also point `HIGEN_ORCA` to a compiled ORCA binary anywhere on your system.

### 3. Optional W&B Logging

Weights & Biases tracking is **disabled by default**. To enable it for a run, install `wandb` and set `WANDB_MODE`:

```bash
WANDB_MODE=online WANDB_PROJECT=higen-reproducibility python main.py -c <config.yaml>
```

Use `WANDB_MODE=offline` to record locally without network access.

---

## Quick Verification

Run the 1-epoch synthetic smoke check (append `--gpu -1` to run on CPU):

```bash
python main.py -c configs/higen_smoke.yaml
```

---

## Running Every Experiment in the Report

Every experiment in [`report/gdl_report.pdf`](report/gdl_report.pdf) runs with **one command**. Multi-seed and multi-ordering experiments use one universal config with `--seed` and `--ordering_seed` CLI arguments (which automatically scope the output folder under `exp/`). Append `--gpu -1` for CPU execution.

| RQ | Experiment | Command |
| --- | --- | --- |
| **RQ1** | SBM (released code, clean split) | `python main.py -c configs/rq1_reproduction/sbm_higen_released.yaml` |
| **RQ1** | SBM (corrected parent lookup & loss) | `python main.py -c configs/rq1_reproduction/sbm_higen_corrected_train.yaml` |
| **RQ1** | SBM (all training & sampler fixes) | `python main.py -c configs/rq1_reproduction/sbm_higen_corrected_full.yaml` |
| **RQ1** | SBM HiGen-m (released sampler) | `python main.py -c configs/rq1_reproduction/sbm_higen_m.yaml` |
| **RQ1** | SBM HiGen-m (leaf repair) | `python main.py -c configs/rq1_reproduction/sbm_higen_m_leaf_repair.yaml` |
| **RQ1** | ENZYMES (1,000 epochs, EMD-MMD) | `python main.py -c configs/rq1_reproduction/enzymes_higen.yaml` |
| **RQ1** | Protein / DD2 (1,600 epochs) | `python main.py -c configs/rq1_reproduction/protein_higen.yaml` |
| **RQ1** | Ego / Ego2 (2,025 epochs) | `python main.py -c configs/rq1_reproduction/ego_higen.yaml` |
| **RQ2** | SBM 20-set sampling noise | `python main.py -c configs/rq2_noise/sbm_sampling_noise_20sets.yaml --eval_only --checkpoint <ckpt.pth>` |
| **RQ3** | SBM GraphGPS (8L, masked) | `python main.py -c configs/rq3_backbones/sbm_graphgps.yaml` |
| **RQ3** | SBM GRIT (8L, RRWP + masked) | `python main.py -c configs/rq3_backbones/sbm_grit.yaml` |
| **RQ3** | SBM GatedGCN+ (8L / 12L) | `python main.py -c configs/rq3_backbones/sbm_gatedgcnplus_l8.yaml` (or `_l12.yaml`) |
| **RQ3** | SBM GraphGPS (no community mask) | `python main.py -c configs/rq3_backbones/sbm_graphgps_nomask.yaml` |
| **RQ4** | ENZYMES HiGen (BFSDC) | `python main.py -c configs/rq4_ordering/enzymes_higen_bfsdc.yaml --seed 1234` |
| **RQ4** | ENZYMES HiGen (shuffled order) | `python main.py -c configs/rq4_ordering/enzymes_higen_shuffled.yaml --seed 1234 --ordering_seed 5678` |
| **RQ4** | ENZYMES HiGen (community-block) | `python main.py -c configs/rq4_ordering/enzymes_higen_community_block.yaml --seed 1234 --ordering_seed 5678` |
| **RQ4** | ENZYMES HiGen (augmented) | `python main.py -c configs/rq4_ordering/enzymes_higen_augmented.yaml --seed 1234` |
| **RQ4** | ENZYMES 7-layer GRAN (BFSDC) | `python main.py -c configs/rq4_ordering/enzymes_gran_bfsdc.yaml --seed 1234` |
| **RQ4** | ENZYMES 7-layer GRAN (shuffled) | `python main.py -c configs/rq4_ordering/enzymes_gran_shuffled.yaml --seed 1234 --ordering_seed 5678` |
| **RQ5** | Watts–Strogatz ($p = 0, 0.1, 1.0$) | `python main.py -c configs/rq5_regimes/ws_p000.yaml --seed 1101` (also `ws_p010.yaml`, `ws_p100.yaml`) |
| **RQ5** | Barabási–Albert ($n=30, m=2$) | `python main.py -c configs/rq5_regimes/ba.yaml --seed 41101` |
| **RQ5** | IMDB-BINARY (Hierarchy A / B) | `python main.py -c configs/rq5_regimes/imdb_hierarchy_a.yaml --seed 51101` (or `imdb_hierarchy_b.yaml`) |

See [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) for the exact seed lists and evaluation details of each study.

---

## Frozen Development Tags (Exact Historical Provenance)

The original development branches remain frozen as Git tags for exact bit-for-bit audit of historical logs and artifacts:

| Tag | Branch | Scope |
| --- | --- | --- |
| `paper-fixes-final` | `andrii/paper-fixes` | Paper-fidelity fixes, SBM/benchmark reproduction, backbone ablation, report sources |
| `permutation-final` | `permutation-ablations` | ENZYMES ordering sensitivity, 7-layer GRAN comparison, within-community augmentation |
| `synthetic-experiments-v1` | `new-datasets` | WS, BA, and IMDB-BINARY hierarchy sensitivity experiments and raw outputs |

---

## Citation

Original HiGen paper:

```bibtex
@inproceedings{karami2024higen,
  title     = {HiGen: Hierarchical Graph Generative Networks},
  author    = {Karami, Mahdi},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2024}
}
```
