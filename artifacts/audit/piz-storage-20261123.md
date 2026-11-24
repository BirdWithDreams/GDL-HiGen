# Piz home storage audit (2026-11-23)

**Trigger:** both HiGen jobs (76194, 76201) failed on 2026-11-22 with `Disk quota exceeded`.
`/home/zhuraa` holds about 600 GB, which is probably the quota. This audit was read-only; nothing has
been deleted.

Inputs:
- `scripts/agent/maintenance/piz_storage_scan.py`; raw scan in `exp/maintenance-20261123/clues_scan.json`.
- `du`/`find` measurements on the Piz login node.

| Top level | Size |
|---|---|
| `USI-PCC/clues-foundation-models` | 495 GB |
| `USI-PCC/CLUES` (older repo, last modified 2026-08-05) | 8 GB (5.7 GB `.venv`) |
| `projects/GDL-HiGen` | 55 GB |
| `projects/bird0-*` | about 14 GB |
| `~/.cache` | 36 GB |

## GDL-HiGen: proposed deletion (awaiting confirmation)

- **What goes:** every checkpoint (`*.pth`, over 1 MB) in the nine pre-ablation experiment folders,
  except those referenced by a `latest.json`. That is **345 files, 29.85 GB**, listed in
  `exp/maintenance-20261123/higen_delete.txt`.
- **What stays:** 41 checkpoints, 4.0 GB (`higen_keep.txt`). These include the DD2 defence run's resume
  state (`defence-baselines-20261115/.../DD2/control/state_latest.pth`) and each run's final or resume
  checkpoint.

| Folder | Files to delete |
|---|---|
| `exp/piz` | 144 |
| `exp/defence-20261114` | 84 |
| `exp/lookup-fixed-96000-20261112` | 30 |
| `exp/defence-baselines-20261115` | 30 |
| `exp/mixture-control-20261113` | 24 |
| `exp/lookup-pair-4800-20261112` | 12 |
| `exp/lookup-pair-20261111` | 8 |
| `exp/entropy-control-20261113` | 7 |
| `exp/fidelity-flags-20261116` | 6 |

Everything that is not a checkpoint stays: metrics, histories, generated graphs, logs, reports, and
`exp/piz/73651/wandb-sdk` and `exp/piz/73590/orca`, which the current jobs need. The backbone-ablation
folders (75398, 76194, 76201) are not touched. `projects/GDL-HiGen/.uv-cache` (7.5 GB) would free
nothing: all its files are hard links shared with `.venv`.

### Analysis value of the listed checkpoints (checked 2026-11-23)

`scripts/agent/maintenance/checkpoint_value.py` read every run's `evaluations/step_*/metrics.json` and
found the validation-selected steps under three rules: `single` rank-sum, per-metric minima, and
minimum validation NLL. Result: `exp/maintenance-20261123/checkpoint_value.json`.

**What survives without checkpoints.** Every evaluated step keeps:
- `generated_graphs.pickle.xz`, the saved samples;
- `metrics.json`, with all scalars, per-graph **train and validation** NLL (`losses_by_graph`) and
  per-sample structure statistics.

Sample-based re-analysis therefore stays possible at every evaluated step: MMDs with other kernels,
SBM validity, novelty and memorisation, and dynamics. The checkpoint is needed only for model-based
work: per-graph **test** NLL, new samples (other samplers, more graphs, fixed size targets),
representation or weight analysis, and resuming or fine-tuning. Such work targets the selected and
final models.

**Problem with the first list.** It would have removed the validation-selected checkpoint of every
long run:
- defence Enzyme control and penalty, DD2 and Ego2;
- fidelity-flags (fixed and released);
- lookup-fixed-96000;
- SBM production R1, R2, R5, R9 and R10.

These are exactly the models a future analysis like `ablation-backbone/analysis` would load.

**Revised proposal.** Keep, in addition to the 41 `latest.json` checkpoints:
- every validation-selected step (`single`, per-metric minima, minimum NLL);
- the `initial.pth` and `starts/*.pth` initialisations.

That adds 52 files (4.5 GB), so the deletion becomes **293 files, 25.4 GB**
(`exp/maintenance-20261123/higen_delete_revised.txt`; extra keeps in `higen_keep_selected.txt`). The 73590/73625 throughput
benchmarks (8–128 updates) have no analysis value and are deleted entirely.

Of the 293, **58 files (5.2 GB) have no saved samples.** They are intermediate probe points of the
short diagnostic studies:
- lookup-pair 0–320;
- lookup-pair-4800 1,280–4,480;
- the mixture-control and entropy-control probe steps;
- `step_000000000` initial states;
- superseded rolling states.

Their findings are recorded in the reports. Deleting them only rules out re-probing those exact
intermediate models. Keeping them too leaves a 235-file, 20.2 GB deletion.

### Executed 2026-11-23 (revised list, approved by the user)

Checks before deleting:
- `higen_delete_revised.txt` shares no entry with the 93 kept checkpoints (`higen_keep.txt` and `higen_keep_selected.txt`).
- It contains only `.pth` files inside the nine old folders, and no `wandb-sdk`, `orca`, `prepared` or DD2 resume files.
- Every listed file existed as a regular file.

Result:
- **293 files (25.37 GB) were permanently deleted.** Files with sizes are in
  `exp/maintenance-20261123/deleted_receipt.txt`; the run log is `delete-run.log`.
- After deletion, none of the 293 remained and all 93 kept checkpoints were present.
- `exp/piz/73651/wandb-sdk` and `exp/piz/73590/orca` are intact.
- `projects/GDL-HiGen` went from 55 GB to about 32 GB (`exp` is now 24 GB).

## Caches (re-creatable)

| Item | Space actually freed | Note |
|---|---|---|
| `~/.cache/uv` | 14.5 GB | Cache-only files; another 10.3 GB is shared with environments and would stay |
| `~/.cache/wandb/artifacts` | about 12 GB | Local W&B artifact cache, newest 2026-11-22 |
| `clues-foundation-models/.uv-cache` | 13.5 GB | Cache-only files; 14 GB shared with `.venv` |
| `~/.cache/huggingface` | 2.4 GB | Model downloads; re-downloaded on next use |

## clues-foundation-models: candidates (the owner decides)

The project's `AGENTS.md` says to preserve:
- datasets, caches, checkpoints and intended run outputs;
- `data/clues_v2_clean`, `data/clues_v2_clean_v3` and `data/clues_v2_sync_g08`;
- `data/clues_v2.2026-10-07`, the previous extraction, kept on purpose.

`data/clues_v2` and `data/clues_v2_face` are the current experiment inputs. The candidates below are
only items that look stale, derived or duplicated. "Refs" counts mentions of the folder name in the
project's code, configs and docs.

| Candidate | Size | Newest file | Refs | Why it might go / why not |
|---|---|---|---|---|
| Local W&B run directories in `artifacts/runs/*/**/wandb/` | about 14 GB (`clues_blink_paper` about 12.2 GB, `clues_v2_tare` about 1.6 GB) | 2026-11-19 | – | All 68 runs are online-mode, so their data is on the W&B server. The local copies (`.wandb`, logs, config yaml) are redundant once synced. |
| `data/clues_v2_video` | 72.2 GB | 2026-09-27 | 15 | 512×512 / face crops at 10 fps, derived from the hires MP4s by `scripts/prepare_clues_video.py`, so re-creatable. Video experiments may still use it. |
| `data/mod` | 46.6 GB (3.1 GB checkpoint-like) | 2026-09-14 | 6 | External MOD dataset, untouched since mid-September |
| `data/clues_video` | 38.1 GB | 2026-09-26 | 11 | CLUES v1 video crops, superseded by v2. `prepare_clues_video.py` still names it. |
| `artifacts/runs/clues_v2_tare/tare-review-cv0-extratrees-sw6-s42` | about 14.5 GB | 2026-10-29 | – | 30 ExtraTrees `.joblib` models of about 450 MB each, one per blendshape, from a single review run |
| `artifacts/runs/clues_v2_tare` other outputs | 13.3 GB CSV, 4.2 GB JSON, 8.8 GB `.ckpt` | 2026-10-29 | 116 | Prediction tables and checkpoints; the protocol says to preserve them |
| `artifacts/benchmark` | 10.9 GB | 2026-08-18 | 177 | August benchmark outputs (normalization, chronos, mantis, moment) |
| `data/prepared_cache` | 8.6 GB | 2026-10-23 | 9 | Preprocessing cache, re-creatable; the protocol asks to keep caches |
| `data/clues_v2_face.2026-09-28` | 5.9 GB | 2026-10-03 | 4 | Older face-track snapshot, superseded by `data/clues_v2_face` |
| `USI-PCC/CLUES` | 8 GB (5.7 GB `.venv`) | 2026-08-05 | – | Older repository; the `.venv` is re-creatable |
| `data/clues_v1_face`, `data/clues_v1_clean` | 4.7 + 2.9 GB | 2026-09-29 | 15 / 24 | CLUES v1 derivatives |
| `data/pamap2` | 3.1 GB | 2026-09-11 | 0 | Benchmark dataset, not referenced in code |
| `artifacts/huggingface` | 0.9 GB | 2026-08-17 | 0 | Unreferenced |

No CLUES jobs were running or queued at the time of the audit.
