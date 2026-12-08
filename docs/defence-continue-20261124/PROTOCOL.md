# Defence continuation: Ego2 and DD2 baselines, Enzyme test evaluation (2026-11-24)

Status: **prepared**; see "Running record" for the job. Exploratory, paper-aligned runs with documented
departures. **Not a reproduction** of the HiGen paper's Table 1.

## What this job does

One Slurm job on one `blas` **2g** MIG slice (48 GB), `normal` QoS, three workers:

| Worker | What | State before this job |
|---|---|---|
| `Ego2/control` | Resume HiGen (Bernoulli leaf) training on Ego from `latest.json` | step 34,300 of 294,000 (3,000 epochs × 98 steps); 12 evaluations; W&B `8d6f83e0` |
| `DD2/control` | Resume HiGen training on Protein (DD) from `latest.json` | step 37,298 of 354,000 (3,000 epochs × 118 steps); 12 evaluations; W&B `420e62d6` |
| `enzyme-test` | Score the finished Enzyme runs (control `61782b27`, penalty) on the test set from their saved samples | both arms finished at 45,000 updates (1,000 epochs), 40 evaluations each, validation only |

Training code, data, split, settings and evaluation are unchanged from
`docs/defence-baselines-20261115/PROTOCOL.md` and `docs/defence-20261114/PROTOCOL.md`. The only source
change is `memory_monitor.py`, which used to assert a 24 GB slice and now also accepts 48 GB. The
original is kept as `memory_monitor.py.pre-continue-20261124`, and `deployment_manifest.json` was updated
(old copy `*.pre-continue-20261124`). Remote stage: `/home/zhuraa/projects/GDL-HiGen/exp/defence-continue-20261124`
(`launch_continue.py`, `launch.sbatch`, `enzyme_test_eval.py`, `stage_manifest.json`). Local copies:
`scripts/agent/exp/defence-continue-20261124/`.

## Why a 2g slice

Ego2 failed three times on the 1g slice (jobs 75207, 75221, 75246), each time a few thousand steps after
starting, with `NVML_SUCCESS == r INTERNAL ASSERT FAILED` in `CUDACachingAllocator`. That assertion is
how the PyTorch allocator fails on a MIG slice when it runs out of memory. Ego2's logged peak is
17.5 GiB reserved on a 23.6 GiB slice, and larger batches exceed the slice. DD2 peaks at 10.2 GiB. Both fit together in
48 GB. Running them in one job also follows the "one comparison, one job" rule. Speed on a shared
2g slice was not measured before submission.

## Paper mapping (Ego, Protein, Enzyme)

Source: arXiv 2305.19337v3, Section 5, Appendix D, Tables 1, 4, 5, 9 and 10. Implementation mapping
as in the earlier defence protocols.

| Setting | Paper | This run |
|---|---|---|
| Data | Ego 757 graphs (50–300 nodes in the text, max 399 in Table 4); Protein 918 (100–500 nodes); Enzyme 587 (10–125 nodes) | Author archives: Ego 757, DD 918, Enzyme **562** |
| Split | "random" 80/20 train/test, 20% of training for validation | Shuffle with seed 1234: train 64%, validation 16% (disjoint), test 20%. Enzyme 360 / 90 / 112 |
| Model | GraphGPS 8 layers; hidden 64 (Protein, Ego), 128 (Enzyme); 20 mixtures; Adam 5e-4 | Same |
| Epochs and batch size | **not stated** | Author configs: Ego and DD 3,000 epochs with batch 5; Enzyme 1,000 epochs with batch 8 |
| Checkpoint selection, number of samples, seeds | **not stated** | One checkpoint by validation rank-sum, also reporting `final`; 3 sampling seeds × validation-sized sets |
| Metrics | Protein: TV MMD (Deg, Clus, Orbit, Spec). Enzyme: Gaussian EMD (Deg, Clus, Orbit). Ego: Deg, Clus, Orbit, GNN RBF, FD (Table 10 says Gaussian EMD) | TV and Gaussian EMD for all; GNN-based and FD metrics **not computed** |
| Paper HiGen numbers | Enzyme 0.012 / 0.038 / 7.2e-4; Protein 0.0012 / 0.0435 / 0.0234 / 0.0025; Ego 0.0472 / 0.0031 / 0.0387 | for comparison only |

## Enzyme test evaluation (`enzyme_test_eval.py`)

- **Inputs:** each of the 40 evaluations per arm saved its 3 × 90 generated graphs. The test set was never
  scored. Because the samples do not depend on the reference set, they are scored against the 112 test
  graphs now. No model is loaded and no checkpoint is needed; most intermediate Enzyme checkpoints were
  deleted on 2026-11-23, but every sample file was kept.
- **Split reconstruction:** the split is rebuilt from each run's `training.yaml` and checked against its
  `data_manifest.json`. All train and validation file hashes must match.
- **Metrics:** the same functions as training time. Gaussian EMD for degree, clustering and spectral, and
  a Gaussian kernel on 4-orbit counts (the paper's Enzyme columns are degree, clustering and orbit), plus
  the TV-kernel MMD used elsewhere. Graphs are projected to simple undirected graphs. The script counts
  how many graphs this projection changes.
- **Consistency check:** at the final step the validation EMD is recomputed along the original code path
  and must equal the saved value (difference below 1e-9). Otherwise nothing is attached to W&B.
- **Selection (validation only):**
  - `single_emd`: lowest rank-sum of validation EMD degree, clustering and orbit;
  - `single_tv`: lowest rank-sum of the four validation TV MMDs (the rule used for the other runs);
  - `released`: per-metric validation minimum (optimistic);
  - `final`.
- **Reference:** real-vs-real scores, 20 random 90-graph subsets of the training graphs and the 90
  validation graphs, each against test.
- **W&B:** summary keys `test_eval/...` and the result JSON are attached to the existing training runs
  (`resume='must'`). No new runs are created.
- **Smoke run:** CPU job 76474 on `adula` scored the final step only, with one reference subset and no W&B.

## Expected duration (measured on 1g slices, one run per slice)

| Run | Remaining steps | Speed | Evaluations left | Estimate |
|---|---|---|---|---|
| Ego2 | 259,700 | 1.54 s/step (job 75246) | 106 × 10.5 min | about 130 h ≈ 5.4 days |
| DD2 | 316,702 | 1.96 s/step (job 75370) | 107 × 10.5 min | about 191 h ≈ 8.0 days |

**Measured in job 76477** (shared 2g slice, first 10 minutes, Enzyme evaluation running on the CPUs at the
same time): Ego2 1.52 s/step, DD2 1.35 s/step. Remaining training is therefore about 109 h (Ego2) and
119 h (DD2), plus about 19 h of evaluations each: **about 5.3 days for Ego2 and 5.7 days for DD2**, finishing
around 2026-11-29/30. Both fit inside the 7-day limit unless evaluations slow down on the shared slice.
The partition limit is 7 days. If DD2 is not finished then, the job is resubmitted: on SIGTERM
`run_study.py` saves its full state and exits with code 130. Sharing one 2g slice may change these speeds.
Both runs show validation NLL rising since about 9k (DD2) and 15k (Ego2) steps, with noisy MMDs. The
remaining epochs follow the author configuration, not a measured need.

## Running record

- **Smoke job 76474** (CPU, `adula`, 2026-11-24): it scored the final step of both arms in 853 s, with no W&B.
  - Split 360 / 90 / 112, train and validation hashes equal to the runs' manifests.
  - The simple-graph projection changed 0 Enzyme graphs.
  - Validation EMD recomputed along the original path is exact for degree, clustering and orbit. Spectral
    differs by 5e-7 to 2e-5 because the eigenvalues were computed on a different CPU/BLAS; the paper's Enzyme
    columns do not include spectral.
  - The deployed check requires a difference below 1e-9 on all four metrics. In the main job it passed
    exactly (see below), so no separate W&B attachment was needed.
  - Real-vs-real reference (one 90-graph training subset vs test): EMD degree 0.0062, clustering 0.0068,
    orbit 0.0045, spectral 0.0197.
- **Job 76477** (`normal`, `blas`, 2g slice, 10 CPUs, 56 GB, 7-day limit, `--signal=B:TERM@1800`), submitted
  2026-11-24 10:51 UTC; started at once.
  - `SOURCE_VERIFIED` (138 source files + stage manifest) and `ORCA_VERIFIED` for Ego2 and DD2.
  - Started Ego2 from 34,300 and DD2 from 37,298. The Enzyme test evaluation started in parallel.
  - Logs: `<stage>/logs/76477.{out,err}`, `<source>/results/{Ego2,DD2}/control.log`, `<stage>/results/enzyme-test.log`.
  - Receipt: `<stage>/submission.json`.
- **Enzyme test evaluation finished** at 2026-11-24 ~12:30 UTC (5,817 s, worker exit 0).
  - Validation recompute difference 0.0 on all four metrics. The run was on the same node type as
    training, so the spectral round-off seen on `adula` did not occur.
  - The summary was attached to W&B runs `61782b27` (control) and `c37690f1` (penalty) by the job itself.
  - Report: `artifacts/reports/defence-continue-20261124/ENZYME_TEST.md`.
- **DD2 failed on 2026-11-28 at 17:52 UTC** at step 191,750, exit 1, `END DD2 1`.
  - Cause: the PyTorch allocator assertion (`NVML_SUCCESS == r`) during generation for the step-191,750
    evaluation. This is the MIG out-of-memory signature, here while sharing the 2g slice with Ego2. DD2's
    process peak had grown to 15.3 GiB reserved.
  - Its checkpoint `step_000191750.pth` and `latest.json` were saved before the evaluation. The empty
    evaluation folder `step_000191750` remains, and the resumed run does not redo that evaluation, so DD2
    has one evaluation fewer.
  - Ego2 continues alone in job 76477: step 196,000 of 294,000 (67%) on 2026-11-29 at 09:10 UTC.
- **DD2 resubmitted alone** as job 78950 on 2026-11-29 at 09:11 UTC.
  - Settings: `normal`, `blas`, 1g slice, 8 CPUs, 28 GB, 5-day limit, `--signal=B:TERM@1800`, using the
    existing DD2-only launcher `exp/defence-dd2-20261117/launch.sbatch`.
  - Receipt: `exp/defence-dd2-20261117/submission-20261129.json`.
  - Estimate at the 1g speed measured earlier (1.96 s/step): about 4 days.
- **Ego2 timing:** about 98,000 steps remain (about 39 h of training plus 40 evaluations). The job should
  finish around 2026-12-01, close to its 7-day limit (2026-12-01 11:52 UTC). If it is stopped, it saves
  its state and can be resubmitted.
