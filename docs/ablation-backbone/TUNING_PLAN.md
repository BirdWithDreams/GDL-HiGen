# Tuning of the GRIT and GatedGCN+ arms (screening stage)

Status: **submitted 2026-11-24 on `filler` QoS:** job 76481 (GRIT variants) and job 76482 (GatedGCN+ variants),
both pending for capacity at submission. This is exploratory tuning with one training seed. It is not part
of any paper reproduction.

## Why

Both arms ran with their own papers' default settings, untuned for HiGen. The GraphGPS baseline uses the
HiGen authors' settings, also untuned by us. The question is whether tuning changes the ranking:
GRIT ≈ GraphGPS, GatedGCN+ worse. All arms overfit heavily, and every backbone used dropout 0.

## Evidence from the backbone papers (read 2026-11-24)

**SBM link:** PATTERN and CLUSTER, benchmarks in both papers, are themselves SBM-generated graphs. Their
tuned settings are therefore the closest guide.

**GRIT** (Ma et al., ICML 2023, arXiv 2305.17589, Appendix B.3, Tables 9–10):
- No grid search; they follow GraphGPS and adjust to parameter budgets.
- Tuned settings on the SBM-like benchmarks:

  | Benchmark | Layers | Dropout | Attention dropout | RRWP K |
  |---|---|---|---|---|
  | PATTERN | 10 | 0 | 0.2 | 21 |
  | CLUSTER | 16 | 0.01 | 0.5 | 32 |

- Other datasets use dropout 0–0.1 and attention dropout 0.1–0.5.
- RRWP K is insensitive between 7 and 42 (Table 6, ZINC), so it was dropped from the grid.

**GNN+** (Luo et al., ICML 2025, arXiv 2502.09263, Section 4 and Tables 12–13; the per-dataset values come from a
model summary of the HTML, not verbatim):
- Search space: dropout {0.05, 0.1, 0.15, 0.2, 0.3}, 3–20 layers, and toggles for each of the six
  components.
- Tuned settings for GatedGCN+:

  | Benchmark | Layers | Dropout | PE |
  |---|---|---|---|
  | PATTERN | 12 | 0.2 | RWSE-32 |
  | CLUSTER | 16 | 0.2 | RWSE-20 |

- Their finding: "a very low dropout rate is both sufficient and optimal", with 97% of optimal rates ≤ 0.2.
  Residual connections are essential for deep models.

## Grid (six configurations, 32,000 updates each)

| Arm | Change from the 75398 setting | Source |
|---|---|---|
| `grit_l12` | `model.layers_gps` 8 → 12 | GRIT PATTERN/CLUSTER use 10/16 layers |
| `grit_do01` | `model.dropout_gps` 0 → 0.1 | GRIT dropout range 0–0.1; targets overfitting |
| `grit_attn02` | `gt.attn_dropout` 0.5 → 0.2 | GRIT PATTERN/ZINC |
| `gatedgcnplus_l12` | `model.layers_gps` 8 → 12 | GNN+ PATTERN |
| `gatedgcnplus_do02` | `model.dropout_gps` 0 → 0.2 | GNN+ PATTERN/CLUSTER |
| `gatedgcnplus_l16_do02` | layers 16, dropout 0.2 | GNN+ CLUSTER |

Implementation and scope:
- `model.layers_gps` and `model.dropout_gps` override `gt.layers` and `gt.dropout`
  (`utils/arg_helper.py`). They apply to both the parent and the bipartite backbone, as in the base arms.
- The input positional encodings (SignNet + RWSE-8 + cycles) are shared by all arms and stay unchanged.
  GNN+ used RWSE-20/32 on PATTERN/CLUSTER; that is not tested here.
- Configs: `configs/ablation_backbone/tuning/SBM_<arm>.yaml`, written by
  `scripts/agent/exp/backbone-ablation/prepare_tuning_configs.py`. That script checks that only the listed
  keys and the names differ from the base config.
- `run_backbone.py`:
  - `TUNING` maps each arm to its base arm and overrides;
  - `ARM_ALLOWED_DIFFERENCES` allows exactly those keys;
  - the backbone assertion uses the base arm;
  - layers, dropout and attention dropout are asserted per arm.
- `launch_all.py` gained `--steps` and `--complete-name`. Defaults keep the old behaviour.

## Protocol

- **Data stream:** every arm is checked against job 75398's recorded stream every 64 updates
  (`--reference-matching`) and against its two lockstep peers. The baseline arms' first 32k updates are
  therefore an exact reference and need no rerun.
- **Local checks** (`exp/ablation_backbone/tuning-prep-20261124/`):
  - All six arms train for 128 steps in smoke mode.
  - Smoke mode uses only 4 training graphs, so its stream cannot match. That run is kept as
    `local-run-smoke-invalid`.
  - Without smoke mode, `gatedgcnplus_l16_do02` (dropout and depth together) gives
    `data_streams_sha256` equal to job 75398's at steps 0 and 64. Dropout draws from the torch RNG, while
    the data stream uses the dataset's numpy RNG.
- **Score:** the mean of the four validation MMDs over the last five evaluations (19.2k–32k), each
  normalised by the base arm's value over the same window (job 75398), then averaged.
  - A configuration counts as better only if its gain exceeds the noise measured by the seed-stability
    test (job 76478).
  - Test values are reported but not used for choosing.
- **Continuation:** winners are continued to 96,000 updates in a later job. The runner resumes from
  `latest.json`; `complete.json` must be moved aside first.
- **W&B:** group `sbm-backbone-tuning-seed1234-20261124`, runs `tune-<arm>-seed1234`.

## Running record

- **Deployment:** `/home/zhuraa/projects/GDL-HiGen/exp/backbone-ablation-tuning-20261124/source`. All 85
  manifest hashes were verified on Piz (`exp/ablation_backbone/receipts/transfer-tuning-1`).
- **Jobs:** 76481 (`launch_tuning.sbatch grit`) and 76482 (`launch_tuning.sbatch gatedgcnplus`).
  - Settings: `filler`, `blas`, 1g slice, 8 CPUs, 28 GB, 2-day limit, `Requeue=1`, logs appended.
  - Receipt: `<stage>/submission.json`.
- **On preemption:** Slurm requeues the job and the arms resume. After a requeue, check that
  `MATCH_REFERENCE_VERIFIED` continues.
- **Expected run time:** at submission all `blas` slices were busy. The earliest free 1g slice is expected
  when HiGen-m (job 76478) finishes, in about 14 h. A run then takes about 10–14 h (three arms in lockstep
  at about 0.9–1.1 s per update, plus 10 evaluations).

- **Completed:**
  - 76481 (GRIT) started 2026-11-24 20:31 and ended 2026-11-25 06:17 UTC (9 h 46 min).
  - 76482 (GatedGCN+) started 2026-11-25 00:20 and ended 08:42 UTC (8 h 22 min).
  - Both exited 0. All six arms passed all 501 reference barriers. No preemption.
- **Results** (scored 2026-11-29 by `scripts/agent/exp/backbone-ablation/tuning_summary.py`; see
  `artifacts/reports/ablation-backbone/REPORT.md`, tuning section):
  - Scores, validation (test): `grit_l12` 1.46 (1.55), `grit_do01` 1.02 (0.97), `grit_attn02` 1.04 (1.01),
    `gatedgcnplus_l12` **0.87** (0.87), `gatedgcnplus_do02` 1.33 (1.29), `gatedgcnplus_l16_do02` 0.91 (0.97).
  - Noise yardstick: ±4.6% (GRIT), ±3.9% (GatedGCN+).
  - Only `gatedgcnplus_l12` beats twice the noise on both validation and test. `gatedgcnplus_l16_do02`
    does so on validation only.
- **Next:** continue `gatedgcnplus_l12` to 96,000 updates. Not yet submitted.

## Limits

- One training seed.
- Six configurations are a coarse search: "no improvement" means "none found in this small grid".
- The GraphGPS baseline is not tuned the same way, which favours the tuned arms.
