# Backbone ablation: GraphGPS vs GRIT vs GatedGCN+

Status: **exploratory ablation, not a reproduction.** SBM **job 75398** has been running since
2026-11-18 07:57 UTC on Piz: `normal` QoS, one `blas` **1g** slice (RTX PRO 6000 Blackwell MIG
1g.24gb), 8 CPUs, 28 GB RAM, 3-day limit.

History: job 75371 (one 2g slice) was submitted on 2026-11-17 and pended for about 10.5 h on
`Resources`, so it was cancelled while still pending. At the user's request, the user's DD2 defence
job 75370 was stopped with SIGTERM to free its 1g slice. That stop was graceful: restart state saved
at step 37,298, W&B run 420e62d6, exit 130, and it is resumable. The same verified source was then
resubmitted as 75398, with the 1g resources of the job it replaced. All arms share this slice, so
the arm comparison is unaffected. Wall-clock times are not comparable with earlier 2g runs.

W&B runs: GraphGPS `39332cf8`, GRIT `2f969c5f`, GatedGCN+ `c0281f7d`. At startup the source hashes
(69 files) and W&B access were verified, and the cross-arm data checks passed at steps 0, 64, 128
and 192. The three arms advanced together at about 0.9 s per update. That projects to about 24 h of
training plus 30 evaluations; the first evaluation is at step 3,200. Process peaks at step 64 were
2.3 GB (GraphGPS), 3.6 GB (GRIT) and 2.3 GB (GatedGCN+).

The local smoke check below only shows that the arms train and generate.

Deployment record: no `rsync` was available on the local Windows host, so the 70 listed files went
over `tar`-over-`ssh` into a new, empty directory
(`/home/zhuraa/projects/GDL-HiGen/exp/backbone-ablation-20261117/source`). All 69 manifest hashes
were then verified on Piz with `sha256sum -c`. Receipts are in `exp/ablation_backbone/receipts/`
(`transfer-1`, `submit-1` for 75371, `submit-2` for 75398). Logs: `<source>/.piz-slurm/logs/75398.{out,err}`. Per-arm logs:
`<source>/results/<arm>.log`.

## Question

HiGen embeds the parent graph and the cross-community (bipartite) graph with GraphGPS
(HiGen Appendix C.1 and D; `context_parent: GPSModel_indv`, `gnn_aug_bipart: GPSModel`). This
ablation replaces both GraphGPS roles and keeps everything else fixed:

| Arm | Parent and bipartite backbone | Config |
|---|---|---|
| Baseline | GraphGPS: 8 × (CustomGatedGCN + Transformer/BiasedTransformer) | `configs/paper_candidate_<ds>_higen.yaml` |
| GRIT | 8 GRIT layers with RRWP (Ma et al., ICML 2023) | `configs/ablation_backbone/<ds>_higen_grit.yaml` |
| GatedGCN+ | 8 GatedGCN layers with residual, BN and FFN, no global attention (Luo et al., ICML 2025) | `configs/ablation_backbone/<ds>_higen_gatedgcnplus.yaml` |

GRIT asks whether a newer graph transformer helps. GatedGCN+ asks whether HiGen needs global
attention at all. The community GNN (`gnn_aug_part: GATgran`), node features, link-prediction
heads, loss, optimizer, data and splits are identical across arms. Configs exist for SBM, enzyme,
Ego2 and DD2. Each differs from its baseline only in the keys listed below.

## Implementation mapping

### GRIT

Reference: https://github.com/LiamMa/GRIT (MIT). Port in `utils/layer/grit_layer.py`,
`utils/encoder/rrwp_encoder.py` and `GRITModel` in `utils/gnn_model.py`. It is selected with
`context_parent: GRIT_indv` and `gnn_aug_bipart: GRIT`.

| Setting | GRIT reference | Here | Note |
|---|---|---|---|
| Layer arithmetic | `grit/layer/grit_layer.py` | Same: signed-sqrt pair scores, clamp 5, sparse softmax, edge-enhanced values, degree scaler, BN, FFN ×2 | `opt_einsum` replaced by `torch.einsum` |
| RRWP | `add_full_rrwp`, `ksteps` 21 (ZINC) / 17 (peptides), identity included | Same values, computed per batch on the GPU, `ksteps: 21` | HiGen builds partial graphs on the fly, so there is no dataset transform. `test_backbones.RRWPTests` checks it against a restatement of the reference. |
| RRWP weights | Unit weights (GRIT datasets have none) | Unit weights (`rrwp_weighted: false`) | Also matches HiGen's RWSE on parent and bipartite graphs, which is unweighted. |
| Full attention | `pad_to_full_graph: True` | All ordered pairs within a graph | |
| Node input | TypeDict encoder + Linear(RRWP diagonal) | HiGen features (SignNet+RWSE+Cycles, parent features) → `pre_emb` + Linear(RRWP diagonal) | **Departure.** HiGen's node PEs are kept so that the arms share inputs. |
| Edge input | TypeDict edge encoder + Linear(RRWP), summed on coalesce | LazyLinear(edge weight) + Linear(RRWP), summed | **Departure.** HiGen edges carry weights, not types. |
| Candidate edges (`edge_index_aug`) | n/a | A separate LazyLinear edge type, summed into the pair features | Mirrors HiGen's GatedGCN, which also treats them as a separate edge type. |
| Community mask (SBM) | `masked_rrwp_linear` drops pairs | Pairs forbidden by `bipart_attention_mask` are dropped | `mask_bipart_attention` is kept at the baseline value (true for SBM). |
| Width, depth, heads, dropout, attention dropout, norm | ZINC: 64, 10, 8, 0.0, 0.2, BN | From `gt` (SBM: 128, 8, 4, 0.0, 0.5, BN) | **Departure, intentional.** This matches the GraphGPS baseline size. |
| Optimizer and schedule | AdamW, cosine with warm-up | HiGen: Adam 5e-4 | Kept fixed across arms. |
| Pair output | Used by edge heads in some tasks | Not used. HiGen's link heads read node embeddings. | The last layer's `O_e` and `batch_norm1_e` receive no gradient. |
| HiGen tensors | n/a | `edge_index` and `edge_attr` are not modified. Only `batch.x` is written. | Unit test |

GRIT-specific options live in the `grit:` config section. Defaults are in `GRIT_DEFAULTS` and
are written out in every GRIT config.

### GatedGCN+

Reference: https://github.com/LUOyk1999/GNNPlus (MIT), `GNNPlus/layer/gatedgcn_layer.py`. One
GNN+ block is GatedGCN → BN → act → dropout → residual → BN → FFN(×2) with residual → BN. HiGen's
`GPSLayer` with `layer_type: CustomGatedGCN+None` computes exactly this.
`test_backbones.GatedGCNPlusTests` checks the composition. The config sets `gt.layer_type` and
`model.layer_type_gps` to `CustomGatedGCN+None`. `arg_helper` copies `layer_type_gps` over `gt`.

| Setting | GNN+ | Here | Note |
|---|---|---|---|
| Residual, FFN, BN | yes | yes | |
| Positional encodings | RWSE | HiGen's SignNet+RWSE+Cycles | Same input as the baseline |
| Dropout | 0.05 (ZINC) | `gt.dropout` (0.0) | Kept at the baseline value |
| Candidate edges | n/a | HiGen's typed concatenation inside `GatedGCNLayer` | Same as the baseline local branch |
| Community mask | n/a | Disabled (`mask_bipart_attention: false`) | There is no attention to mask. This difference is part of the treatment. |

## Unreported or ambiguous choices

- The GRIT and GatedGCN+ hyperparameters are not tuned for HiGen. Both inherit the GraphGPS
  sizes. Parameter counts differ (see the smoke check).
- `ksteps: 21` comes from GRIT's ZINC config. SBM communities and bipartite unions are larger than
  ZINC molecules, but longer walks were not tested.
- Raw edge weights go into linear edge encoders, as in the baseline. They are not normalised.
- GRIT's memory grows with the square of the graph size. Leaf-level bipartite graphs contain every
  node of the graph (SBM ≤ 188, DD2 up to several hundred), so DD2 may need a smaller batch size.

## Running (SBM, job 75398; see Status)

One Slurm job runs the three arms concurrently on one GPU slice. Each arm is its own W&B training
run (project `higen-reproducibility`, group `sbm-backbone-ablation-seed1234-20261117`,
names `backbone-<arm>-seed1234`). Evaluations attach to those runs. There are no evaluation-only runs.

| Setting | Value | Source |
|---|---|---|
| Data | `data/scaling-v1/small` on Piz: the disjoint, sorted 128/32/40 train/validation/test split | Same as the lookup-pair, 96,000-step and fidelity-flag runs |
| Model and optimizer | Width 128, 8 layers, 20 mixtures, Adam 5e-4, no weight decay, no schedule, no AMP, batch 2, seed 1234, padding caps [6, 201] | HiGen Appendix D mapping, as in `docs/fidelity-flags-20261116/PROTOCOL.md` |
| Held fixed in all arms | `fix_parent_lookup: true` (corrected lookup, as in the 96,000-step and defence runs); released loss reduction, generation prefix, stopping rule and sampler | `docs/paper-fidelity-flags.md` |
| Budget | 96,000 optimizer updates (1,500 epochs of 128 graphs) | Suite budget (`docs/SBM_SUITE_PROTOCOL.md`); our choice, not a paper value |
| Evaluation | Every 3,200 updates (30 points): train and validation NLL; 3 sampling seeds (1234, 2345, 3456) × 40 generated graphs; TV-kernel MMD (degree, clustering, 4-orbit, spectral) against validation and test | `utils/sbm_monitor.py` estimator, as in the fidelity runs |
| Selection | `single` (rank-sum on validation; test never used for selection); `final` as a reference | `docs/paper-fidelity-flags.md` |
| Cross-arm check | Every 64 updates, all arms must agree on the data manifest and the data-order and prefix-sampling RNG state | Initial weights and dropout RNG differ by architecture, so they are not compared |
| Checkpoints | Rolling restart state every 64 updates. Full checkpoints at step 0 and every evaluation step. Resumes the same W&B run IDs. | |
| Determinism | `torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, memory-efficient SDPA off, TF32 on | As in `main.py` and the earlier runs |

Files (`scripts/agent/exp/backbone-ablation/`):
- `run_backbone.py`: one arm. It checks that the arm's YAML differs from the GraphGPS baseline only
  in backbone keys.
- `launch_all.py`: verifies the source hashes and W&B access, then runs the three arms. If one arm
  fails it stops the others and keeps the checkpoints.
- `launch.sbatch`: environment, the same as the fidelity-flag job.
- `prepare_deployment.py`: writes `deployment_files.txt` and `deployment_manifest.json` (69 hashed files).

Proposed resources: `--account=team --qos=normal --partition=blas --gres=gpu:2g:1 --cpus-per-task=8
--mem=48G --time=3-00:00:00 --container-image=/slurm/containers/massif-uv.sqsh`. The single-arm
96,000-update run took 8 h 24 min on one `blas` 2g slice, with a similar evaluation schedule. Three
concurrent arms were about 1.2–1.3× slower per epoch each in the local concurrency check. GRIT
evaluation cost was not measured on Piz. The 3-day limit is a margin, and the job can resume if it
runs out.

Deployment, with the `piz-slurm` skill helpers (remote root
`/home/zhuraa/projects/GDL-HiGen/exp/backbone-ablation-20261117/source`):
1. Run `prepare_deployment.py` again after any code change.
2. Run `sync.sh` with `deployment_files.txt`: a dry run first, then the transfer, which must end `VERIFIED`.
3. Check the free `normal` QoS capacity and the `blas` 2g slices.
4. Run `submit.sh` on `scripts/agent/exp/backbone-ablation/launch.sbatch` with the sync receipt and
   the resources above.

Local verification of the runner: `run_backbone.py --smoke --no-peer` ran all three arms (8 updates,
evaluations at 4 and 8) under the deterministic settings. The arms' cross-arm evidence was identical
at steps 0 and 8. A resumed GRIT run reloaded its step-8 evaluation unchanged and continued to step 12.
Outputs are in `exp/ablation_backbone/runner-smoke-20261117*`.

## Verification

- Unit tests: `tests/test_backbones.py` (RRWP against the reference formula, pair orientation,
  masking, permutation equivariance, graph independence, untouched HiGen tensors, GNN+
  composition), plus the existing `tests/test_bipart_attention.py`.
- Local smoke check (SBM, width 128, 8 layers, one epoch, batch size 2, RTX 3060 Ti, W&B off,
  backend settings as in `main.py`): `scripts/agent/exp/backbone-ablation/smoke_backbones.py`.
  Results are in `exp/ablation_backbone/smoke-20261117/results.json`. Every arm trained with finite
  gradients, gave a finite validation objective, and generated non-empty graphs in both
  bipartite modes (`all`, `ar`). GRIT received a boolean community mask on every bipartite call,
  and some of those masks were non-trivial. One-epoch objectives are not comparable results.

  | Arm | Parameters (total) | Bipartite backbone | Parent backbone (leaf level) | Peak CUDA memory | 1-epoch train time |
  |---|---|---|---|---|---|
  | GraphGPS | 10.61 M | 1.85 M | 1.72 M | 2.69 GB | 30 s |
  | GRIT | 9.88 M | 1.53 M | 1.51 M | 3.49 GB | 29 s |
  | GatedGCN+ | 8.50 M | 1.33 M | 1.19 M | 2.58 GB | 25 s |

  Running the smoke check without `main.py`'s `enable_mem_efficient_sdp(False)` gives a non-finite
  GraphGPS gradient on the first step (logs `exp/ablation_backbone/*-no-backend-flags*`). GRIT and
  GatedGCN+ do not use SDPA, and they passed either way. Any launcher must set the same flags as
  `main.py`.
