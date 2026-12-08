# Backbone ablation on SBM: GraphGPS vs GRIT vs GatedGCN+

**Status:** exploratory ablation, one training seed. This is **not** a reproduction of the HiGen paper's
Table 1; it uses our training protocol and our evaluator. Three comparisons, all completed:
1. the three backbones on a local disjoint split (job 75398, the main result below);
2. the same three on the authors' released split (jobs 76194 → 76337, see
   [Second comparison](#second-comparison-the-authors-released-split));
3. a GraphGPS arm without the community attention mask on the local split (jobs 76201 → 76338, see
   conclusion 2 and [analysis/ANALYSIS.md](analysis/ANALYSIS.md)).

Protocol and implementation mapping: [docs/ablation-backbone/PROTOCOL.md](../../../docs/ablation-backbone/PROTOCOL.md).

## Question

HiGen uses GraphGPS (GatedGCN + Transformer) for two roles: parent-graph embeddings and bipartite
(cross-community) embeddings. Does a newer backbone in those two roles change generation quality,
and does the attention part matter?

| Arm | Parent and bipartite backbone | Global attention | Community attention mask | Parameters |
|---|---|---|---|---|
| **GraphGPS** (baseline) | GatedGCN + biased Transformer, 8 layers | full Transformer | yes | 10.6 M |
| **GRIT** (Ma et al., ICML 2023) | GRIT layers with RRWP encodings (K = 21), 8 layers | sparse GRIT attention over all pairs | yes (forbidden pairs dropped) | 9.9 M |
| **GatedGCN+** (Luo et al., ICML 2025) | GatedGCN with BN, FFN and residuals, 8 layers | none | not applicable | 8.5 M |

All three arms keep the same community-generation GNN (GAT), output heads, mixture model, loss and
sampler. The configuration check confirms that only the backbone keys differ.

## Setup

| Setting | Value |
|---|---|
| Data | 200 SBM graphs (SPECTRE), 2-level Louvain hierarchy, BFSDC ordering |
| Split | **Local disjoint split**: random shuffle with seed 1234, 128 train / 32 validation / 40 test, no graph shared between splits |
| Training | Adam, learning rate 5e-4, no weight decay, batch 2, **96,000 updates** (1,500 epochs), seed 1234, deterministic kernels, corrected parent lookup |
| Shared data stream | Every arm sees identical batches and prefix samples, verified every 64 steps (1,500 checks, all passed) |
| Evaluation | Every 3,200 updates (30 points): NLL on train and validation graphs; 3 sampling seeds × 40 generated graphs; TV-kernel MMD (degree, clustering, 4-orbit, spectral) against validation and test |
| Checkpoint selection | `single`: one checkpoint per arm, lowest rank-sum of the four **validation** MMDs. The test set is never used for selection. |
| Hardware | Piz job 75398: one RTX PRO 6000 Blackwell MIG 1g.24gb slice shared by the three arms, 24 h, exit 0 |
| Tracking | W&B project `higen-reproducibility`, group `sbm-backbone-ablation-seed1234-20261117`: GraphGPS `39332cf8`, GRIT `2f969c5f`, GatedGCN+ `c0281f7d` |

## Main result

Test MMD ×1000 (lower is better), mean ± std over 3 sampling seeds, at each arm's `single` checkpoint:

| Arm | Chosen step | Degree | Clustering | 4-orbit | Spectral |
|---|---|---|---|---|---|
| GraphGPS (baseline) | 60,800 | 5.9 ± 1.2 | 51.7 ± 0.1 | 59.0 ± 9.3 | 7.4 ± 1.2 |
| **GRIT** | 64,000 | **4.6 ± 1.3** | **50.5 ± 0.5** | **58.2 ± 11.4** | **6.9 ± 0.8** |
| GatedGCN+ | 25,600 | 8.3 ± 2.2 | 52.8 ± 0.9 | 81.1 ± 12.6 | 9.1 ± 0.8 |

Robustness to the selection rule (test MMD ×1000):

| Arm | Last checkpoint (96k): Deg / Clu / Orb / Spec | Per-metric best validation (released rule, optimistic): Deg / Clu / Orb / Spec |
|---|---|---|
| GraphGPS | 3.5 / 51.4 / 62.6 / 7.6 | 2.6 / 50.7 / 58.9 / 6.3 |
| GRIT | 7.5 / 52.9 / 65.7 / 6.9 | 3.5 / 51.0 / 55.9 / 6.2 |
| GatedGCN+ | 14.8 / 55.1 / 109.0 / 11.3 | 6.4 / 52.8 / 77.9 / 8.1 |

## Conclusions

1. **GRIT matches GraphGPS but does not beat it reliably.** At the selected checkpoints GRIT is lower
   on all four MMDs, but every gap is within one sampling-seed std. Under the other two selection
   rules the order changes for some metrics (for example GraphGPS is better on degree MMD at
   step 96k). One training seed cannot separate the two arms.
2. **Removing global attention hurts.** GatedGCN+ is clearly worse on 4-orbit (81 vs 58–59), spectral
   (9.1 vs 6.9–7.4) and degree MMD. On validation, its 4-orbit curve stays above both other arms from
   about 10k updates on, and its spectral curve from about 20k on. The gap
   holds under all three selection rules. **Update 2026-11-23:** the analysis
   ([analysis/ANALYSIS.md](analysis/ANALYSIS.md)) first suspected a confound, because GatedGCN+ also has
   no community mask. The completed GraphGPS no-mask control (jobs 76201 → 76338, all 30 evaluations;
   updated 2026-11-24) rules that out. Without the mask, GraphGPS keeps the 4-orbit fit of the masked
   arm (mean test 4-orbit MMD over 48k–96k: 62.2 vs 64.3; GatedGCN+ 99.5) and the same pair-agnostic
   between-community predictor. At its selected checkpoint it matches the masked baseline
   (5.5 / 51.7 / 60.6 / 6.5 vs 5.9 / 51.7 / 59.0 / 7.4). It does become intermittently unstable:
   3 of 30 evaluations have about 150-node graphs. The attention component matters; GRIT's sparse
   relative-encoding attention works about as well as GraphGPS's Transformer. The released-split
   comparison below repeats this ordering.
   **Update 2026-11-29 (tuning screen, below):** most of the GatedGCN+ deficit is a depth effect, not an
   attention effect. With 12 message-passing layers instead of 8 (the GNN+ setting for the SBM-like
   PATTERN benchmark), its test 4-orbit MMD over 19.2k–32k drops from 105 to 83 (GraphGPS: 69), and
   spectral drops from 8.9 to 7.7 (GraphGPS: 7.0). The remaining gap is 4-orbit only. This is a 32k-update
   screen with one seed; full-length runs would confirm it. Revised reading: attention is not essential;
   it substitutes for depth.
3. **All arms overfit heavily, so checkpoint selection matters.** NLL on the training graphs falls
   to about 0.2. Validation NLL is lowest at the first evaluation (step 3,200, about 1.03 for every
   arm) and rises to 3.1 (GraphGPS), 3.8 (GRIT) and 5.8 (GatedGCN+) at 96k. The rise is almost all
   at the leaf level. Generation MMDs plateau after about 15k updates and do not degrade with the
   NLL. Selecting by validation NLL would pick step 3,200 for every arm, which is far from the best
   generation quality, so we select by validation MMDs.
4. **The evaluation noise is large.** Between consecutive evaluations after about 20k updates,
   GraphGPS validation degree MMD moves between 4 and 13, and validation 4-orbit MMD between 61 and 97. Differences
   smaller than this spread should not be read as backbone effects.

## Dynamics

![Metric dynamics](metric-dynamics-final.png)

Row 1 shows training loss, train-vs-validation NLL and validation NLL by level. Rows 2–3 show
validation and test MMDs, with bands for ±1 std over the sampling seeds. ★ marks each arm's selected
checkpoint.

## Second comparison: the authors' released split

Same code, configs, seed, data stream rule, 96,000 updates, evaluation schedule and selection rules.
Only the split differs. It is the membership of the authors' `data/SBM.zip`: train sbm0–159, validation
sbm0–39 (**inside the training set**, as in the released runner), test sbm160–199. With 160 training
graphs, 96,000 updates are 1,200 epochs. Jobs 76194 (stopped by the disk-quota failure at 50,688
updates) and 76337 (resumed from step 44,800, completed 2026-11-24 07:24 UTC, exit 0). W&B group
`sbm-backbone-ablation-paper-split-seed1234-20261122`: GraphGPS `cd53f029`, GRIT `60a38777`,
GatedGCN+ `3911fe8d`.

Because validation graphs are training graphs, the `single` rule here selects for how well the model
reproduces its training graphs, and validation NLL is not a generalisation signal. The test set is
disjoint from training. The late-training mean is therefore the steadiest comparison.

Test MMD ×1000 (lower is better):

| Arm | `single` step | `single`: Deg / Clu / Orb / Spec (± std over 3 sampling seeds) | `final` (96k) | Per-metric best validation (optimistic) | **Mean over the 16 evaluations 48k–96k** |
|---|---|---|---|---|---|
| GraphGPS | 16,000 | 4.0±0.5 / 51.9±0.4 / 60.0±11.1 / 4.7±0.4 | 4.5 / 50.7 / 54.6 / 6.1 | 4.0 / 50.4 / 54.6 / 4.6 | **7.0 / 52.1 / 75.3 / 6.5** |
| GRIT | 92,800 | 4.2±1.1 / 51.7±0.4 / 71.5±15.0 / 5.7±0.4 | 7.6 / 53.8 / 85.6 / 6.5 | 6.3 / 52.1 / 61.7 / 5.1 | **7.8 / 53.1 / 77.7 / 6.4** |
| GatedGCN+ | 16,000 | 7.8±1.3 / 51.9±0.4 / 63.6±7.0 / 5.7±0.6 | 8.2 / 51.6 / 94.6 / 7.9 | 5.9 / 50.8 / 63.6 / 5.7 | **12.0 / 53.0 / 97.2 / 10.4** |

For context only, the HiGen paper's Table 1 reports 1.9 / 49.8 / 35.2 / 4.6 on this test set. Our
protocol differs (training length, sampler, evaluator), so this is not a reproduction, but the
4-orbit gap (55–60 at best vs 35) is large.

![Released-split dynamics](paper-split-dynamics-final.png)

Findings:
1. **The local-split conclusions hold.** GRIT and GraphGPS are indistinguishable over the late
   evaluations (every mean differs by less than the step-to-step std). GatedGCN+ is worse on degree,
   4-orbit and spectral MMD from about 20k updates on. Its 4-orbit mean is 97 against 75–78.
2. **Early selection hides the GatedGCN+ deficit.** Both GraphGPS and GatedGCN+ are selected at
   16k, before GatedGCN+ degrades, so their `single` rows look similar except for degree. Under
   `final` or the late mean the gap is clear.
3. **GatedGCN+ is unstable on this split.** Its NLL on training graphs jumps from about 0.2 to
   0.7–1.7 at 32k, 70.4k, 76.8k–80k and 89.6k–92.8k (1.6–3.2 on the validation graphs, which are
   also training graphs), and recovers in between. At 54.4k its
   samples have 146 nodes on average (spectral MMD 30). On the local split the same arm's
   training NLL fell smoothly; one seed cannot tell whether the split or chance causes this.
   GraphGPS and GRIT train smoothly to a training-graph NLL of 0.22 and 0.26.
4. **Evaluation noise dominates the single-checkpoint numbers.** GraphGPS test 4-orbit moves between
   54.5 and 109.2 across the late evaluations (48k–96k), so `single` and `final` rows can reorder the arms.

Replay note: after the resume, GraphGPS and GatedGCN+ reproduced the first attempt's training
losses exactly. GRIT matched through step 46,016 (the first 19 logged replay steps) and then
drifted from step 46,080 (largest difference 0.021 in a logged loss). GRIT's attention uses `torch_scatter`
atomic additions over all node pairs, which `torch.use_deterministic_algorithms` does not cover;
this is the likely cause. The data stream stayed identical (all cross-arm checks passed). One
consequence: GRIT's 48,000 evaluation was reused from the first attempt, so it belongs to the
first-attempt trajectory, not to the `step_000048000.pth` now on disk. No selection rule picks
that step.

## HiGen-m on SBM (job 76478, 2026-11-29)

HiGen-m is the paper's variant with multinomial leaves and a normalised sigmoid. Here it uses the
GraphGPS backbone and is otherwise identical to the GraphGPS arm of job 75398: same data stream, verified
at all 1,501 barriers, same split, same 96,000 updates and same selection. W&B
`backbone-higen_m-seed1234`.

| Test MMD ×1000 | Step | Degree | Clustering | 4-orbit | Spectral |
|---|---|---|---|---|---|
| HiGen (GraphGPS), `single` | 60,800 | 5.9 | 51.7 | 59.0 | 7.4 |
| **HiGen-m, `single`** | 32,000 | **38.0** | **69.8** | **176.2** | **23.2** |
| HiGen-m, `final` | 96,000 | 107.0 | 90.6 | 263.5 | 52.7 |
| HiGen-m, mean over 48k–96k | | 145 ± 85 | 126 ± 81 | 205 ± 43 | 107 ± 82 |
| Paper HiGen-m (Table 1) | | 1.7 | 50.3 | 60.4 | 6.8 |

**HiGen-m is not reproduced, and it is far worse than HiGen.** The mechanism is visible in the samples:
- **Wasted budget:** about 5% of leaf edges get a multinomial count above 1 (up to 9) on a binary-edge
  dataset. Budget the coarse level assigned to a community is spent on repeated edges, so communities end up
  25–74 distinct edges short (HiGen overshoots by 9–22).
- **Too many nodes:** HiGen-m keeps adding nodes. For the same roots, graphs have 164–190 nodes against 111
  for HiGen (real graphs about 105), and within-community density falls to 0.11 (HiGen 0.28).

This is the defect listed in `docs/higen-paper-vs-code.md` §4.2b. The paper's HiGen-m row is close to its
HiGen row, so the released configuration probably differs from what the authors ran.
Plot: [higen-m-dynamics-final.png](higen-m-dynamics-final.png); selection:
[checkpoint-selection-higen-m.json](checkpoint-selection-higen-m.json).

## Generation-seed stability (job 76478, 2026-11-29)

**Setup:** 20 sampling seeds × 40 graphs for each of seven fixed checkpoints, scored against the 40 test
graphs. The three training-time seeds reproduce the logged values exactly (difference 0.0) on Piz.
Summary: [seed-stability/summary.json](seed-stability/summary.json); plot:
[seed-stability/seed-stability.png](seed-stability/seed-stability.png).

| Test MMD ×1000, 20 seeds: mean ± std [min, max] | Degree | Clustering | 4-orbit | Spectral |
|---|---|---|---|---|
| GraphGPS selected (60.8k) | 7.2 ± 1.7 [4.6, 13.2] | 52.0 ± 0.7 | 67.3 ± 10.4 [48.9, 91.3] | 7.0 ± 0.8 |
| GraphGPS final (96k) | 3.8 ± 1.2 | 51.3 ± 0.9 | 62.2 ± 12.9 | 7.6 ± 1.1 |
| GRIT selected (64k) | 4.7 ± 1.1 | 50.9 ± 0.8 | 63.4 ± 9.8 | 6.8 ± 0.8 |
| GRIT final (96k) | 7.6 ± 1.5 | 52.5 ± 0.8 | 60.1 ± 6.7 | 7.4 ± 0.9 |
| GatedGCN+ selected (25.6k) | 7.9 ± 3.0 | 53.0 ± 0.6 | 83.1 ± 11.6 | 9.4 ± 1.2 |
| GatedGCN+ final (96k) | 15.7 ± 3.4 | 54.8 ± 0.8 | 110.1 ± 9.3 | 11.1 ± 1.4 |
| No-mask (96k) | 5.4 ± 1.5 | 51.5 ± 0.7 | 57.7 ± 8.4 | 6.7 ± 0.7 |
| Real vs real (200 training subsets) | 4.0 ± 1.9 | 49.8 ± 0.6 | 42.2 ± 8.3 | 6.4 ± 0.8 |

Findings:
1. **One 40-graph sample is a noisy measurement.** At a fixed checkpoint, the coefficient of variation is
   20–37% for degree, 8–21% for 4-orbit, 11–15% for spectral and 1–2% for clustering. A single GraphGPS
   seed can give degree anywhere from 4.6 to 13.2 and 4-orbit from 49 to 91.
2. **Selection suffers a winner's curse.** The checkpoint chosen on three seeds looks better than it is.
   With 20 seeds, GraphGPS's selected checkpoint scores 7.2 / 52.0 / 67.3 / 7.0, against the 5.9 / 51.7 /
   59.0 / 7.4 it was selected on.
3. **How much of the step-to-step wobble is sampling noise:** about 10–25% of the variance for degree and
   clustering, and about half for 4-orbit. The rest is real change between checkpoints.
4. **GRIT vs GraphGPS stays a tie.** At the selected checkpoints GRIT is better on degree and clustering
   (p < 0.001 over seeds), but at the final checkpoints it is worse on both (p < 0.001). Which arm "wins"
   depends on the checkpoint, not on the backbone.
5. **GatedGCN+ (75398 setting) is worse on 4-orbit and spectral at both checkpoints** (p < 0.001).
6. **The best final checkpoints match real data on degree** (GraphGPS 3.8 vs real 4.0) but stay
   15–20 points above it on 4-orbit.

These tests use 20 sampling seeds of one trained model. They say nothing about training-seed variance.

## Tuning screen for GRIT and GatedGCN+ (jobs 76481, 76482, 2026-11-29)

**Setup:** six configurations from the GRIT and GNN+ papers' settings for the SBM-like PATTERN and
CLUSTER benchmarks. Each ran 32,000 updates on job 75398's data stream (501 of 501 barriers verified).
- **Score:** each validation MMD averaged over 19.2k–32k, divided by the 75398 base arm over the same
  steps, then averaged over the four metrics. Below 1 is better.
- **Noise yardstick:** about ±4–5% of the score.

Design: [docs/ablation-backbone/TUNING_PLAN.md](../../../docs/ablation-backbone/TUNING_PLAN.md).

| Configuration | Score (validation) | Same on test | Validation NLL at 32k | Notes |
|---|---|---|---|---|
| `grit_l12` (12 layers) | 1.46 | 1.55 | 3.30 | degree ×2.2, spectral ×1.5 |
| `grit_do01` (dropout 0.1) | 1.02 | 0.97 | 3.35 | within noise |
| `grit_attn02` (attention dropout 0.2) | 1.04 | 1.01 | 3.13 | within noise |
| **`gatedgcnplus_l12`** (12 layers) | **0.87** | **0.87** | 4.37 | 4-orbit ×0.76, degree ×0.85 |
| `gatedgcnplus_do02` (dropout 0.2) | 1.33 | 1.29 | 3.97 | degree ×2.3, 4-orbit ×0.81 |
| `gatedgcnplus_l16_do02` (16 layers, dropout 0.2) | 0.91 | 0.97 | **2.19** | 4-orbit ×0.69, degree ×1.11 |

Absolute test MMD ×1000, mean over 19.2k–32k:

| Arm | Degree | Clustering | 4-orbit | Spectral |
|---|---|---|---|---|
| GraphGPS | 6.5 | 52.3 | 69.5 | 7.0 |
| GRIT | 6.8 | 53.1 | 72.6 | 7.4 |
| GatedGCN+ (75398 setting) | 7.9 | 55.1 | 105.0 | 8.9 |
| GatedGCN+ 12 layers | 6.6 | 53.8 | 82.8 | 7.7 |
| GatedGCN+ 16 layers, dropout 0.2 | 10.4 | 53.0 | 77.8 | 7.5 |

Findings:
1. **GRIT's defaults are already as good as anything in this grid.** Dropout changes nothing beyond noise,
   and 12 layers hurt.
2. **Depth fixes most of the GatedGCN+ deficit.** At 12 layers it nearly matches GraphGPS on degree and
   spectral and closes about 60% of the 4-orbit gap. 16 layers with dropout narrows 4-orbit further but
   worsens degree.
3. **Dropout cuts likelihood overfitting but not MMD.** Validation NLL at 32k falls from about 4 to 2.2 with
   16 layers and dropout 0.2, yet the sample-based scores do not improve correspondingly. Dropout at 8 layers
   doubles degree MMD.
4. **Next step (not run):** continue `gatedgcnplus_l12` (and possibly `gatedgcnplus_l16_do02`) to
   96,000 updates. The runner resumes from the 32k state.

Plot: [tuning/tuning-dynamics.png](tuning/tuning-dynamics.png); scores: [tuning/tuning-summary.json](tuning/tuning-summary.json).

## Cost

| Arm | Peak GPU memory | Relative speed |
|---|---|---|
| GraphGPS | 2.7 GiB | The arms ran in lockstep on one slice (about 0.9 s per update including evaluation), so per-arm speed was not isolated |
| GRIT | 4.3 GiB | Dense per-batch RRWP over all node pairs |
| GatedGCN+ | 2.6 GiB | |

## Limitations

- One training seed. The GRIT-vs-GraphGPS question needs several seeds.
- The main result uses our split, not the paper's split. The authors' released SBM split puts 30 of
  the 40 graphs in our test set into their training set. The released-split comparison above gives
  the same ordering, but its validation set overlaps training.
- The GRIT and GNN+ settings (RRWP K = 21, BN momentum, FFN width) follow those papers' defaults.
  They were not tuned for HiGen; the GraphGPS baseline also uses the authors' settings untuned.
- Evaluation uses 40 generated graphs per sampling seed. MMD with 40 reference graphs is a noisy
  estimator.

## Model-behaviour analysis

[analysis/ANALYSIS.md](analysis/ANALYSIS.md) analyses the checkpoints locally. It finds no
memorisation and no mode collapse, and that overfitting is confined to the within-community edge model.
The bipartite backbone swap does not affect the likelihood in the attention arms. Within-community degree
over-dispersion and community density drive the MMD noise.

## Files

- HiGen-m, seed stability and tuning (2026-11-29): results downloaded without checkpoints to
  `exp/ablation_backbone/final-20261129/`. Scripts: `final_results.py` (comparison `higen-m`),
  `analysis/seed_stability_summary.py` and `tuning_summary.py`.

- Plot and selection: [metric-dynamics-final.png](metric-dynamics-final.png), [checkpoint-selection-final.json](checkpoint-selection-final.json)
- Released split and mask control, built from the per-step `metrics.json` files by
  `scripts/agent/exp/backbone-ablation/final_results.py`:
  [paper-split-dynamics-final.png](paper-split-dynamics-final.png),
  [checkpoint-selection-paper-split.json](checkpoint-selection-paper-split.json),
  [mask-control-dynamics-final.png](mask-control-dynamics-final.png),
  [checkpoint-selection-mask-control.json](checkpoint-selection-mask-control.json).
  The mask-control file recomputes the 75398 arms from their `metrics.json` and matches
  `checkpoint-selection-final.json` exactly. Downloaded results (without checkpoints):
  `exp/ablation_backbone/final-20261124/`.
- W&B history snapshot: `exp/ablation_backbone/wandb-history/history-final-20261122.json`
- Scripts: `scripts/agent/exp/backbone-ablation/` (`run_backbone.py`, `launch_all.py`, `fetch_wandb_history.py`, `plot_wandb_history.py`)
- Checkpoints, generated graphs and per-step metrics on Piz: `/home/zhuraa/projects/GDL-HiGen/exp/backbone-ablation-20261117/source/results/<arm>/`
