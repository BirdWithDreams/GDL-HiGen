# Experiment Protocol & Config Guide

Every experiment reported in [report/gdl_report.pdf](../report/gdl_report.pdf) is driven by a single YAML config under `configs/` and executed via `main.py`:

```bash
python main.py -c configs/<experiment>.yaml [--seed SEED] [--ordering_seed ORD_SEED] [--gpu GPU]
```

To skip training and run evaluation on an existing checkpoint (or re-evaluate with a different sampler / 20-set noise protocol):

```bash
python main.py -c configs/<experiment>.yaml --eval_only --checkpoint <path/to/model_snapshot.pth>
```

---

## Research Questions & Config Mapping

### RQ1 — Reproducing HiGen (Tables 1–3)

| Report Table / Row | Config | Notes |
| --- | --- | --- |
| Table 2 — SBM released code | `configs/rq1_reproduction/sbm_higen_released.yaml` | 96k updates, batch size 2, disjoint Louvain+BFSDC split auto-built from `data/sbm_200.pt`, 3×40 TV-MMD ×10³ |
| Table 2 — SBM corrected training, released sampler | `configs/rq1_reproduction/sbm_higen_corrected_train.yaml` | Enables `fix_parent_lookup` and `fix_loss_reduction` |
| Table 2 — SBM corrected training, corrected sampler | `configs/rq1_reproduction/sbm_higen_corrected_full.yaml` | Adds `fix_gen_prefix_block`, `leaf_stop_inclusive`, `gen_sampler: ancestral` (can also run `--eval_only` on the corrected-training checkpoint) |
| Table 2 — SBM HiGen-m (released sampler) | `configs/rq1_reproduction/sbm_higen_m.yaml` | Multinomial leaf (`dist: mix_multinomial`) |
| Table 2 — SBM HiGen-m (leaf repair) | `configs/rq1_reproduction/sbm_higen_m_leaf_repair.yaml` | Without-replacement leaf sampling (`leaf_without_replacement: no_replace`; can run `--eval_only` on a HiGen-m checkpoint) |
| Table 3 — ENZYMES | `configs/rq1_reproduction/enzymes_higen.yaml` | 1,000 epochs, batch size 8, EMD-based MMD, disjoint split auto-built from `data/enzyme.zip` |
| Table 3 — Protein (DD2) | `configs/rq1_reproduction/protein_higen.yaml` | 1,600 epochs, batch size 8, TV-based MMD ×10³, disjoint split from `data/DD2.zip` |
| Table 3 — Ego (Ego2) | `configs/rq1_reproduction/ego_higen.yaml` | 2,025 epochs, batch size 8, TV-based MMD ×10³, disjoint split from `data/Ego2.zip` |

### RQ2 — Sampling Noise (Figure 2)

| Report Figure | Config | Command |
| --- | --- | --- |
| Figure 2 — 20-set sampling noise & real-vs-real band | `configs/rq2_noise/sbm_sampling_noise_20sets.yaml` | `python main.py -c configs/rq2_noise/sbm_sampling_noise_20sets.yaml --eval_only --checkpoint <ckpt.pth>` |

### RQ3 — Graph Backbone Ablation on SBM (Figure 3, Table 4)

| Backbone | Params | Config |
| --- | --- | --- |
| GraphGPS (8 layers, community mask) | 10.6M | `configs/rq3_backbones/sbm_graphgps.yaml` |
| GRIT (8 layers, RRWP + community mask) | 9.9M | `configs/rq3_backbones/sbm_grit.yaml` |
| GatedGCN+ (8 layers, no attention) | 8.5M | `configs/rq3_backbones/sbm_gatedgcnplus_l8.yaml` |
| GatedGCN+ (12 layers, no attention) | 10.8M | `configs/rq3_backbones/sbm_gatedgcnplus_l12.yaml` |
| GraphGPS (8 layers, no community mask) | 10.6M | `configs/rq3_backbones/sbm_graphgps_nomask.yaml` |

### RQ4 — Node Ordering Sensitivity vs. 7-Layer GRAN on ENZYMES (Table 5)

All RQ4 configs automatically construct the isomorphism-grouped ENZYMES split from `data/enzyme.zip` (`split_mode: topology_grouped`), disable the leaf connectivity rule (`is_connected_graph: false`), select among epochs `{400, 600, 800, 1000}` by mean validation TV-MMD (unscaled), and evaluate 3 sets of 112 graphs.

Use `--seed {1234,1235,1236}` for the three training seeds and `--ordering_seed {5678,5679,5680}` for the three shuffled orderings:

| Condition | Config |
| --- | --- |
| HiGen (BFSDC) | `configs/rq4_ordering/enzymes_higen_bfsdc.yaml` |
| HiGen (shuffled within + community blocks) | `configs/rq4_ordering/enzymes_higen_shuffled.yaml` |
| HiGen (shuffled community blocks only) | `configs/rq4_ordering/enzymes_higen_community_block.yaml` |
| HiGen (per-epoch within-community augmentation) | `configs/rq4_ordering/enzymes_higen_augmented.yaml` |
| 7-layer GRAN (matched BFSDC) | `configs/rq4_ordering/enzymes_gran_bfsdc.yaml` |
| 7-layer GRAN (matched shuffled order) | `configs/rq4_ordering/enzymes_gran_shuffled.yaml` |

### RQ5 — Beyond Community Graphs: WS, BA, IMDB-B (Figure 4)

All RQ5 configs use hidden size 64, 8 GraphGPS layers, $K=6$ mixture components, `dist: mix_multinomial`, `multinomial_loss: masked_logsumexp`, 15,000 updates (`batch_size: 2`, `lr: 1e-4`), parent-GPS BatchNorm recalibration before evaluation, positive-definite Laplacian-TV MMD², BLISS exact-isomorphism uniqueness, and training-fitted Erdős–Rényi / degree-preserving rewiring baselines.

| Condition | Config | Seeds used in report (`--seed`) |
| --- | --- | --- |
| Watts–Strogatz $p = 0.0$ (ring lattice) | `configs/rq5_regimes/ws_p000.yaml` | `1101`, `2202`, `3303` |
| Watts–Strogatz $p = 0.1$ (small-world) | `configs/rq5_regimes/ws_p010.yaml` | `11101`, `12202`, `13303` |
| Watts–Strogatz $p = 1.0$ (random) | `configs/rq5_regimes/ws_p100.yaml` | `21101`, `22202`, `23303` |
| Barabási–Albert ($n=30, m=2$) | `configs/rq5_regimes/ba.yaml` | `41101`, `42202`, `43303` |
| IMDB-BINARY Hierarchy A (SC0 seed 2718) | `configs/rq5_regimes/imdb_hierarchy_a.yaml` | `51101`, `52202`, `53303` |
| IMDB-BINARY Hierarchy B (SC0 seed 7001) | `configs/rq5_regimes/imdb_hierarchy_b.yaml` | `51101`, `52202`, `53303` |

> **Note on IMDB-BINARY:** On first run, PyTorch Geometric automatically downloads `IMDB-BINARY` into `data/imdb/tu/`. All other benchmarks (`SBM`, `ENZYMES`, `DD2`, `Ego2`) and synthetic families (`WS`, `BA`) are fully self-contained offline.

---

## Outputs

Every run writes checkpoints, logs, and `evaluation_summary.json` into its scoped output directory under `exp/`. Passing `--seed` or `--ordering_seed` automatically scopes the output folder so multiple seeds never overwrite each other.
