# Backbone ablation: GraphGPS vs GRIT vs GatedGCN+

Status: **exploratory ablation, not a reproduction.** SBM **job 75398** ran from
2026-11-18 07:57 UTC on Piz: `normal` QoS, one `blas` **1g** slice (RTX PRO 6000 Blackwell MIG
1g.24gb), 8 CPUs, 28 GB RAM, 3-day limit. It **completed** on 2026-11-19 at 07:59 UTC (elapsed
24 h 02 min, exit 0, `BACKBONE_ABLATION_COMPLETE`). All arms reached 96,000 updates, ran 30 evaluations
and passed every cross-arm data check through step 96,000. All three W&B runs are `finished`.

Result (single seed 1234; test MMD ×1000, mean ± std over 3 sampling seeds; the `single` checkpoint
is the lowest rank-sum over the four validation MMDs, so the test set is never used for selection):

| Arm | `single` step | Degree | Clustering | 4-orbit | Spectral | `final` (96k) Degree / Clust / 4-orbit / Spectral |
|---|---|---|---|---|---|---|
| GraphGPS | 60,800 | 5.9 ± 1.2 | 51.7 ± 0.1 | 59.0 ± 9.3 | 7.4 ± 1.2 | 3.5 / 51.4 / 62.6 / 7.6 |
| GRIT | 64,000 | 4.6 ± 1.3 | 50.5 ± 0.5 | 58.2 ± 11.4 | 6.9 ± 0.8 | 7.5 / 52.9 / 65.7 / 6.9 |
| GatedGCN+ | 25,600 | 8.3 ± 2.2 | 52.8 ± 0.9 | 81.1 ± 12.6 | 9.1 ± 0.8 | 14.8 / 55.1 / 109.0 / 11.3 |

GRIT and GraphGPS are within seed spread of each other. GatedGCN+, which has no attention, is
clearly worse on 4-orbit, spectral and degree MMD. All arms overfit heavily: validation NLL rises
from about 1.03 at step 3,200 to 3.1 (GraphGPS), 3.8 (GRIT) and 5.8 (GatedGCN+) at 96k, while
train-graph NLL falls to about 0.2. The rise is almost all at the leaf level. Validation MMDs do
not degrade in step with the NLL.
Plot: `artifacts/reports/ablation-backbone/metric-dynamics-final.png`. Selection details:
`artifacts/reports/ablation-backbone/checkpoint-selection-final.json`. Both are built from the full
W&B history (`exp/ablation_backbone/wandb-history/history-final-20261122.json`) by
`scripts/agent/exp/backbone-ablation/{fetch,plot}_wandb_history.py`.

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

Report for the local-split run: `artifacts/reports/ablation-backbone/REPORT.md`.

### Second comparison: the authors' released split (job 76194)

Status: **completed.** Resumed as job 76337 (2026-11-23 17:47 UTC, `normal` QoS, 1g slice) from step
44,800; it completed on 2026-11-24 at 07:24 UTC (elapsed 12 h 37 min, exit 0). All three arms reached 96,000
updates and 30 evaluations, and the cross-arm data checks passed through step 96,000. Results:
`artifacts/reports/ablation-backbone/REPORT.md` ("Second comparison"), selection
`checkpoint-selection-paper-split.json`, plot `paper-split-dynamics-final.png` (both built by
`scripts/agent/exp/backbone-ablation/final_results.py` from the per-step `metrics.json`). See "Recovery
after the quota failure" below. History of the first attempt (job 76194):

The job ran from 2026-11-22 09:35 UTC on one `blas` 1g slice and
stopped at 23:00 UTC: `OSError: [Errno 122] Disk quota exceeded` in GatedGCN+, after which the
peer-failure rule stopped GraphGPS and GRIT. All arms had reached 50,688 updates with 15 intact
evaluations (to 48,000).

Before the error was raised, the network filesystem silently truncated checkpoint writes.
`check_outputs.py` loaded every file (`exp/ablation_backbone/receipts/integrity-20261123.txt`):
- The last intact checkpoint common to all arms is **`step_000044800.pth`**.
- `step_000048000.pth` is broken in every arm.
- `state_latest.pth` is broken for GraphGPS and GRIT; GatedGCN+'s is valid at 50,688.

Resuming requires pointing each `latest.json` at `step_000044800.pth` and moving the broken files
aside. Partial plot: `artifacts/reports/ablation-backbone/paper-split-dynamics-partial.png`.
It is the same three-arm comparison with the same code, configs, seed, optimizer, 96,000 updates,
evaluation schedule and selection rules. Only the split differs.

| Setting | Paper | Released implementation | This run |
|---|---|---|---|
| Split | Section 5 / Appendix D: random 80/20 train/test; 20% of training used for validation; no seed or IDs given | `data/SBM.zip` (DFS only): train = sbm0–159, validation = sbm0–39 (inside train), test = sbm160–199. This is the unshuffled 80/20 split, and the released runner takes validation as the first graphs of the training list. | The released membership exactly: **160 train / 40 validation / 40 test**. Validation graphs are training graphs; test is disjoint from train. |
| Hierarchies | Two-level Louvain, BFS sorted by cutset (Appendix E) | DFS order only, so the cache is not usable with BFSDC | Byte-identical BFSDC files from the local-split run (`data/paper_candidates`, the same hashes as Piz `data/scaling-v1/small`), reassigned to the released membership |

Verification:
- `prepare_paper_split.py` confirmed that the membership equals the released cache and that all 200 leaf graphs are isomorphic to the authors' graphs with the same ID (self-loops removed).
- The 240 data files (`data/paper-split-v1`, `manifest.json`) were hashed after transfer and again in the allocation (`DATA_VERIFIED`).
- Each arm logs `SPLIT {160, 40, 40, validation_train_overlap 40, test_train_overlap 0}` and asserts both counts.
- Source: 71 manifest hashes were verified (`SOURCE_AND_WANDB_VERIFIED`), and the cross-arm data checks passed through step 128 at startup.
- Local smoke: `exp/ablation_backbone/smoke-paper-split-20261122*` (4 steps per arm, no W&B).

Departures and consequences:
- **Validation overlaps training**, as in the released code. Selection on validation MMDs is therefore optimistic: it selects for how well the model reproduces training graphs. Report both the `single` (overlapping validation) and `final` checkpoints, and do not compare this run's selection with the disjoint run as if they used the same rule.
- With 160 training graphs, 96,000 updates at batch 2 equal 1,200 epochs, against 1,500 in the local-split run. The update count is kept the same rather than the epoch count.
- The test graphs are the authors' 40 graphs, so test MMDs can be compared with the HiGen paper's setting. They are still not a reproduction of Table 1: the training protocol, sampler and evaluator follow the rest of this document.

Running record:
- W&B group `sbm-backbone-ablation-paper-split-seed1234-20261122`: GraphGPS `cd53f029`, GRIT `60a38777`, GatedGCN+ `3911fe8d`, named `backbone-papersplit-<arm>-seed1234`.
- Remote source: `/home/zhuraa/projects/GDL-HiGen/exp/backbone-ablation-papersplit-20261122/source`.
- Receipts: `exp/ablation_backbone/receipts/{transfer-papersplit-1,submit-papersplit-1}`.
- The first job's deployment manifest is kept as `scripts/agent/exp/backbone-ablation/deployment_manifest-75398.json`.
- Speed is about 0.83 s per update in lockstep, so about 24 h including the 30 evaluations.

### Third: mask control `graphgps_nomask` (job 76201)

Status: **completed.** Resumed as job 76338 (2026-11-23 17:47 UTC, `normal` QoS) from step 67,200; it
completed on 2026-11-23 at 21:50 UTC (elapsed 3 h 03 min, exit 0). It reached 96,000 updates and 30 evaluations, and
`MATCH_REFERENCE_VERIFIED` held through step 96,000. Results: `artifacts/reports/ablation-backbone/analysis/ANALYSIS.md`
("Update 2026-11-24"), `checkpoint-selection-mask-control.json`, `mask-control-dynamics-final.png`.
See "Recovery after the quota failure" below. First attempt (job 76201): **failed at 79,936 updates** (2026-11-22 22:51 UTC, `Disk quota exceeded`, the
same event as 76194). 24 evaluations (to 76,800) and 1,250 reference data checks (all passed) are
intact. Silent truncation broke `step_000070400`–`step_000080000.pth` and `state_latest.pth`; the
last intact checkpoint is **`step_000067200.pth`**. Partial results and the corrected interpretation:
`artifacts/reports/ablation-backbone/analysis/ANALYSIS.md` ("Update 2026-11-23").

Original submission: started 2026-11-22 12:44 UTC on Piz with **`filler` QoS**: one `blas` 1g slice, 8 CPUs,
28 GB, 3-day limit. Both `normal` slots were in use (76194 and an unrelated job). Filler jobs can be
preempted, and Piz then requeues them (`JobRequeue=1`, `PreemptMode=REQUEUE`). The runner resumes from
`results/graphgps_nomask/latest.json`, and the W&B run ID is derived from the output path, so a
requeued job continues the same run. After any requeue, check that `MATCH_REFERENCE_VERIFIED` continues
past the resume step.

Startup record:
- `SOURCE_AND_WANDB_VERIFIED` (73 files).
- `MATCH_REFERENCE_VERIFIED` against job 75398 at steps 0, 64 and 128.
- W&B run `3b7b2d09`.
- About 0.37 s per update running alone, so about 10 h of training plus 30 evaluations.
- Remote source: `/home/zhuraa/projects/GDL-HiGen/exp/backbone-ablation-nomask-20261122/source`.
- Receipts: `exp/ablation_backbone/receipts/{transfer-nomask-1,submit-nomask-1}`.

**Why:** the model analysis (`artifacts/reports/ablation-backbone/analysis/ANALYSIS.md`) found a
confound. In the two masked arms the between-community edge predictor is pair-agnostic: per-graph NLL
is identical across GraphGPS and GRIT. GatedGCN+, which has no mask, learns pair-specific scores and
overfits them. Its deficit therefore mixes "no global attention" with "no community mask". This arm
separates the two.

**What changes:** `configs/ablation_backbone/SBM_higen_graphgps_nomask.yaml` is the GraphGPS baseline
with `model.mask_bipart_attention: false`. Without `attn_bias`, the BiasedTransformer branch runs full
attention with key-padding only (`utils/layer/gps_layer.py`, the `attn_bias is None` path). Its
parameters are identical to the masked baseline, and nothing else differs from it (checked by
`ALLOWED_DIFFERENCES` and the `expected_backbone` assertion). The resulting 2 × 2 reading:

| | Community mask | No mask |
|---|---|---|
| Global attention | GraphGPS (75398) | **GraphGPS no-mask (this arm)** |
| No global attention | not applicable | GatedGCN+ (75398) |

**Design: one arm with a reference data stream.** Running the arm alone departs from the
"one comparison, one job" rule. Re-running all four arms in one allocation would cost four arms of
compute instead of one, and would not reproduce 75398 bitwise anyway, because of dropout RNG streams. Instead,
`run_backbone.py --reference-matching` compares the arm's data barrier, at every 64 updates, with the
record job 75398 wrote for the same step (`results/matching/graphgps-*.json`, 1,501 records). Each
record holds the data-file manifest hash and the dataset/prefix RNG hash. Any difference stops the run.
The arm therefore trains on exactly the same batches and prefix samples as the original arms.

Everything else is the same as 75398: data `data/scaling-v1/small`, seed, 96,000 updates, evaluation
every 3,200 updates and the same selection rules. W&B uses the same group
(`sbm-backbone-ablation-seed1234-20261117`) and the run name `backbone-graphgps_nomask-seed1234`.

**Prepared and verified:**
- **Unit tests:** all 30 pass.
- **Local 128-step run** (`exp/ablation_backbone/nomask-prep-20261122/`, W&B off): `data_streams_sha256` equals job 75398's records at steps 0, 64 and 128. `data_sha256` differs locally only because the local data path differs; on Piz the path is the same.
- **Deployment:** manifest has 73 hashed files; batch file `scripts/agent/exp/backbone-ablation/launch_nomask.sbatch`. The paper-split job's manifest is kept as `deployment_manifest-76194.json`.
- **Changes to the shared scripts:** the cross-arm barrier waits only for `--peers`, which `launch_all.py` sets to the arms it launches. `launch_all.py --arms` selects the arms. Defaults reproduce the original three-arm behaviour.

### Recovery after the quota failure (2026-11-23)

1. **Space:** 293 old HiGen checkpoints (25.4 GB) were deleted after approval. All validation-selected,
   final, resume and initial checkpoints were kept (`artifacts/audit/piz-storage-20261123.md`).
2. **Durable checkpoints:** `run_backbone.py` now writes each checkpoint and `latest.json` through one
   descriptor with `fsync`, checks the byte count, and only then renames it into place. A serialized
   checkpoint must also pass a zip CRC check. A quota error now stops the run with the previous
   checkpoint intact, instead of silently truncating files. The payload is unchanged (`restore`
   reads it). A local save/resume test passed (`exp/ablation_backbone/durable-save-test-20261123`).
3. **Deployment:** the new `run_backbone.py` and `launch_all.py` were copied into both existing source
   folders, so the results paths, and therefore the W&B run IDs, stay the same. The old files are kept
   as `*.pre-resume-20261123`, and both `deployment_manifest.json` files were updated (71 and 73
   files verified).
4. **Reset** (`scripts/agent/exp/backbone-ablation/reset_after_quota.py`; receipt
   `exp/ablation_backbone/receipts/reset-resume-20261123.txt`): broken checkpoints, the old
   `latest.json` and zero-byte `.tmp` files were moved (not deleted) to
   `results/quota-failure-20261122/`. Each `latest.json` now points to the last intact retained
   checkpoint: 44,800 for all paper-split arms (in lockstep) and 67,200 for the no-mask control.
5. **Resubmission:** 76337 (paper split) and 76338 (no-mask) on `normal` QoS. Startup passed
   `DATA_VERIFIED`, `SOURCE_AND_WANDB_VERIFIED`, the cross-arm barriers and, for no-mask, the 75398
   reference barriers. Evaluations already saved by the first attempt (48,000 for the paper split,
   70,400–76,800 for no-mask) are reused without recomputation.
   **Correction 2026-11-24:** the startup check compared only the first replayed steps. The full comparison
   of `history.jsonl` after completion shows:
   - Exact replay (max difference 0.0 at every replayed step) for paper-split GraphGPS and GatedGCN+
     (44,864–50,688) and for no-mask (67,264–79,936).
   - **GRIT diverges.** It is exact through step 46,016, then differs from 46,080 on (largest logged-loss
     difference 0.021). The data stream is unaffected (all cross-arm checks pass). GRIT's attention uses
     `torch_scatter` atomic additions, which `torch.use_deterministic_algorithms(True)` does not
     police; this is the likely source.
   - Consequence: GRIT's reused 48,000 evaluation (written 2026-11-22) comes from the first-attempt
     trajectory, not from the `step_000048000.pth` now on disk. Every other GRIT evaluation (51,200
     onward) comes from the resumed trajectory. No selection rule picks step 48,000 for GRIT, so the
     reported results are unaffected. A model-based analysis at that step must regenerate samples from
     the checkpoint.
6. **Consequences:** `history.jsonl` and W&B contain duplicate rows for the replayed steps
   (44,864–50,688 and 67,264–79,936). Analyses keep the last row per step, which belongs to the
   trajectory of the checkpoints on disk. Values are identical, except for GRIT's from 46,080 to 50,688.

### Fourth: HiGen-m arm `higen_m` (job 76478, 2026-11-24)

Status: **running.** Job 76478 (`normal`, `blas`, 1g slice, 8 CPUs, 28 GB, 3-day limit) was submitted on
2026-11-24 at 10:52 UTC and started at once (`SOURCE_AND_WANDB_VERIFIED`, 77 files). The same job runs the
generation-seed stability analysis described below as a second process. That process cannot stop
training. Receipt: `/home/zhuraa/projects/GDL-HiGen/exp/backbone-ablation-higenm-20261124/submission.json`.
Logs: `.../logs/76478.{out,err}` and `.../seed-stability/run.log`.

**What:** the paper's HiGen-m variant on SBM with the GraphGPS backbone. Everything else is identical to
the GraphGPS baseline of job 75398: data stream, split, seed, 96,000 updates, evaluation and selection.

Paper (arXiv 2305.19337v3, Section 5, "Model Architecture"):
- **HiGen** models leaf community edges with a mixture of Bernoulli (sigmoid), because leaf edges are
  binary.
- **HiGen-m** uses a mixture of multinomials at all levels. At the leaf it uses the normalised sigmoid
  `sigmoid(z_i) / Σ_j sigmoid(z_j)`, which the paper reports as slightly better than softmax. Higher
  levels use softmax in both variants.
- Paper SBM row for HiGen-m (Table 1): 0.0017 / 0.0503 / 0.0604 / 0.0068 (×1000: 1.7 / 50.3 / 60.4 / 6.8).
  The same table gives HiGen 1.9 / 49.8 / 35.2 / 4.6.

Implementation mapping:
- `configs/ablation_backbone/SBM_higen_m.yaml` is `configs/paper_candidate_SBM_higen_m.yaml` renamed.
  Relative to the baseline it changes only `model.dist: mix_multinomial` (instead of
  `mix_multinomial+PartBern`) and `model.LP_model: b10_m142_s1` (instead of `b10_m12_s1`).
- In `model_higen.py`, `Link_Prediction_Model.forward` handles `m142` at the leaf level with
  `is_logit_mn='logitsigm'`, which is `softmax(logsigmoid(z))`, the normalised sigmoid. Other levels keep
  the `m12` softmax.
- `run_backbone.py` allows these two keys for this arm only (`ARM_ALLOWED_DIFFERENCES`). It asserts
  `(dist, LP_model)` per arm (`EXPECTED_LEAF`) and the GraphGPS backbone with the mask.
- The shared settings of the ablation are unchanged:
  - `fix_parent_lookup=True`;
  - `fix_loss_reduction=False`, `fix_gen_prefix_block=False`;
  - `gen_sampler='released'`;
  - `leaf_stop_inclusive=False`, which applies only to Bernoulli leaves.

Known caveat (`docs/higen-paper-vs-code.md` §4.2b): the multinomial leaf can put several units of budget
on one edge, while SBM graphs are simple. Evaluation projects graphs to simple graphs, as for all arms. The
generation statistics record the effect on edge counts.

Design: like the no-mask arm, it runs alone with `--reference-matching` against job 75398's recorded data
stream. Launcher: `launch_higen_m.sbatch`. W&B group `sbm-backbone-ablation-seed1234-20261117`, run name
`backbone-higen_m-seed1234`. Deployed to `/home/zhuraa/projects/GDL-HiGen/exp/backbone-ablation-higenm-20261124/source`.
All 75 manifest hashes were verified on Piz (`exp/ablation_backbone/receipts/transfer-higenm-1`).

Code identity: all model and utility files are byte-identical to job 75398's after normalising line
endings. The hashes differ only because the Windows working copy now has CRLF. Batch scripts were
converted back to LF, and `.gitattributes` now forces LF for `*.sbatch` and `*.sh`.

Local check (`exp/ablation_backbone/higenm-prep-20261124/`, W&B off, 128 updates): `data_streams_sha256`
equals job 75398's records at steps 0, 64 and 128. `data_sha256` differs only because of the local data
path, as in the no-mask check.

### Fifth: tuning screen for GRIT and GatedGCN+ (jobs 76481, 76482, 2026-11-24)

Six configurations, 32,000 updates each, on `filler` QoS. Design, paper evidence, checks and running
record: [TUNING_PLAN.md](TUNING_PLAN.md).

### Generation-seed stability (in job 76478, 2026-11-24)

`scripts/agent/exp/backbone-ablation/analysis/seed_stability.py` regenerates 20 sampling seeds × 40 graphs
for each checkpoint:
- the selected and final checkpoints of the three 75398 arms: GraphGPS 60.8k and 96k, GRIT 64k and 96k,
  GatedGCN+ 25.6k and 96k;
- the no-mask control at 96k, which is both its selected and its final checkpoint.

It uses exactly the evaluator's procedure (roots from `stat_HG_pmf.sample2`, TV MMD against test and
validation) and adds a real-vs-real reference: 200 random 40-graph training subsets against test. It runs
on Piz, on the same GPU type as the training-time evaluations, so the first three seeds (1234, 2345, 3456)
should reproduce the logged values. Output: `/home/zhuraa/projects/GDL-HiGen/exp/backbone-ablation-higenm-20261124/seed-stability/`.

A first local attempt on an RTX 3060 Ti was stopped after 10 seeds, because long generation runs on Piz.
Its first three seeds did not reproduce the server's graphs: test degree MMD at GraphGPS 60.8k was
9.3 / 7.1 / 5.5 locally against 6.9 / 4.6 / 6.3 on Piz. The evaluator code is identical, so autoregressive
sampling diverges across GPUs from small numerical differences. The server values lie inside the local
spread. No W&B run is created; the results are analysis only.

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
