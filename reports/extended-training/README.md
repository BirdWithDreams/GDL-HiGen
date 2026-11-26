# Extended HiGen training with conservative automatic early stopping

**Prepared for your terminal. No full run has been launched by Codex.** This revised protocol supersedes the fixed-1,000-epoch/no-stopping preparation; the old plan is retained in `protocol-history/`. Historical 30-epoch experiments, datasets, caches and checkpoints remain unchanged.

## Stopping rules

| Setting | Rule |
|---|---|
| Maximum | 1,000 epochs / at most 42,000 optimizer updates |
| Minimum | Complete at least 300 epochs / 12,600 updates |
| Validation | Every 50 completed epochs, on the same 12 dev sources |
| Meaningful improvement | At least a 0.1% relative decrease from the previous best recorded validation loss |
| Patience | 150 epochs since the last meaningful validation improvement |
| Stop | At a validation check, both minimum duration and patience have been reached |
| Training loss | Logged with its trailing-window change; **never gates stopping** |
| Nonfinite validation | Explicit failure; never counted as ordinary stagnation |

The first finite validation observation initializes the best loss and patience clock. Before epoch 300, validation and best tracking already operate, but stopping is forbidden. For example, a flat validation curve starting at epoch 50 stops at 300; a meaningful improvement at 250 moves the earliest stagnation stop to 400.

**Best checkpoint versus patience:** every strictly lower finite validation loss updates `best-validation.pt`. The patience clock resets only if that one observation improves on the *previous raw minimum* by at least 0.1%. A change from 1.0000 to 0.9995 saves a new best but does not reset patience. Several such subthreshold record decreases do not automatically accumulate against an older reference. For signed losses the threshold uses the absolute previous best; equality at zero never resets patience. A tiny floating-point boundary allowance is used when checking the exact 0.1% threshold.

This is a validation-selected stopping protocol, not proof of convergence. It is a declared methodological change from the previous fixed-budget plan. Test MMD² never enters the stopping decision.

## Conditions and fixed settings

| Condition | SC0 / archived cache ID | Training seeds | Sampling seeds |
|---|---|---|---|
| `ws0` | 2718 / `e60ed6fa4d05819b` | 1101, 2202, 3303 | 501101, 502202, 503303 |
| `imdb-a` | 2718 / `156e72e4b6362d89` | 51101, 52202, 53303 | 551101, 552202, 553303 |
| `imdb-b` | 7001 / `ef7be498dd55f128` | 51101, 52202, 53303 | 551101, 552202, 553303 |

Exact historical 120-source cohorts and source-ID-disjoint 84/12/24 splits are pinned. Original architecture, BFSDC, input width (WS 30; IMDB 55), likelihood, target sampling and Adam settings remain fixed. Batch 2 means 42 updates per completed epoch. LR is 0.0005, weight decay 0; the original MultiStepLR milestone is at epoch 1,000,000,000, so it does not decay by 1,000. All fresh initial materialized-parameter hashes match the historical seeds.

Old 30-epoch checkpoints lack RNG state, so these are fresh runs. Version-1 extended checkpoints without the new stopper state are **not silently migrated**. All nine full runs were unstarted when this policy was introduced. Code/config/cache/environment identity changes block continuation; there is no force-reset-patience option.

## Start from your Mac terminal

```sh
cd '/Users/fatihtekin/Desktop/MAI/Semester 3/Graph Deep Learning/GDL-HiGen'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR=/tmp/higen-matplotlib

# Optional preflight: no training, raw generation or SC0 reconstruction
.venv/bin/python -u -B -m scripts.extended_training prepare
.venv/bin/python -B -m scripts.extended_training verify-history
```

One seed per condition:

```sh
caffeinate -i .venv/bin/python -u -B -m scripts.extended_training train --condition ws0 --seed 1101
caffeinate -i .venv/bin/python -u -B -m scripts.extended_training train --condition imdb-a --seed 51101
caffeinate -i .venv/bin/python -u -B -m scripts.extended_training train --condition imdb-b --seed 51101
```

Or run three seeds sequentially for a condition:

```sh
caffeinate -i .venv/bin/python -u -B -m scripts.extended_training train --condition ws0 --all-seeds
caffeinate -i .venv/bin/python -u -B -m scripts.extended_training train --condition imdb-a --all-seeds
caffeinate -i .venv/bin/python -u -B -m scripts.extended_training train --condition imdb-b --all-seeds
```

Run these yourself; no full/background process was launched during preparation. A normal early stop lets `--all-seeds` proceed to the next seed. A manual interruption or error stops the sequence. Avoid simultaneous training jobs.

## Live logs and safe resume

```sh
tail -f reports/extended-training/ws0/seed1101/training.log
.venv/bin/python -B -m scripts.extended_training status

# Same pattern for imdb-a or imdb-b
caffeinate -i .venv/bin/python -u -B -m scripts.extended_training train --condition ws0 --seed 1101 --resume
```

Each epoch logs loss, its change over the available trailing window of at most 50 epochs, LR, steps, timing and ETA **to the 1,000-epoch cap**. ETA cannot predict early stopping. Validation logs include raw best, best epoch, meaningful-improvement status and stale epochs. `history.csv` and `history.json` retain these fields. A missing validation value means the check was not scheduled.

Ctrl+C requests a safe stop after the current complete epoch. Resumption restores model, optimizer, scheduler, counters, RNGs, **best loss/epoch and last meaningful improvement epoch**. The original bounded `next(iterator)` DataLoader behavior is preserved. An abruptly killed mid-epoch process resumes the previous complete boundary, replaying only discarded partial work.

A run already marked early-stopped or maximum-completed is a no-op on `--resume`; its patience is not reset. A malformed/old checkpoint without matching stopping state is rejected explicitly. Terminal closure can kill a foreground process; Codex disconnection does not affect a command you launched yourself.

`caffeinate -i` prevents idle sleep only. Keep the Mac powered and lid open. For terminal persistence you may use your own tmux session or explicitly launch `nohup` yourself:

```sh
# OPTIONAL; not launched by Codex
nohup caffeinate -i .venv/bin/python -u -B -m scripts.extended_training train --condition ws0 --all-seeds > reports/extended-training/ws0-launch.log 2>&1 &
echo $!
```

A wrapper PID is not necessarily the Python child; use the correct Python PID for SIGINT. A forced kill or power loss loses the partial epoch, not the last atomic checkpoint.

## Checkpoints and stopping record

Within each `condition/seedNNNNN/`:

- `checkpoints/latest.pt`: full state at every complete epoch.
- `checkpoints/epoch_NNNN.pt`: every 50 epochs plus designated 30/100/200/400/600/800/1000 when reached. All existing designated/periodic files are preserved.
- `checkpoints/best-validation.pt`: full state at the lowest observed finite validation loss.
- `checkpoints/final.pt`: full state at automatic stagnation stop or the 1,000-epoch cap.
- `completion.json`: actual stopping epoch, step, reason, best epoch/loss and last meaningful improvement epoch.

Every checkpoint includes model, optimizer, scheduler, Python/NumPy/Torch CPU and dataset-local RNG states, history, configuration identity, cache identity and early-stopper state. Best/final aliases do not delete numbered checkpoints. Writes use temporary files, flush/fsync and atomic replacement. `final.pt` is not a replacement for the complete-epoch resume policy on a manual interruption.

Allow roughly 1.1 GB for nine maximum-length checkpoint sets (including latest/best/final), and at least 3 GB free for the whole study. Earlier stops reduce retained numbered snapshots. No checkpoint is automatically deleted. Actual memory/runtime remain graph- and machine-dependent; the previous tens-of-minutes/model planning estimate is an upper-budget extrapolation, not a measurement of this new stopping policy.

## Evaluate only checkpoints that exist

Evaluation is independent of training, uses the same fixed raw test references and sampling seeds, generates 60 outputs/checkpoint and retains weighted failures in every metric. It does not feed back into stopping.

```sh
# Default: discover available designated comparison epochs, plus best and final
.venv/bin/python -u -B -m scripts.extended_training evaluate --condition ws0 --seed 1101
.venv/bin/python -u -B -m scripts.extended_training evaluate --condition imdb-a --seed 51101
.venv/bin/python -u -B -m scripts.extended_training evaluate --condition imdb-b --seed 51101

# Optional: all existing numbered checkpoints, plus best/final (more generation work)
.venv/bin/python -u -B -m scripts.extended_training evaluate --condition imdb-a --seed 51101 --all-checkpoints

# Explicit epochs: unavailable ones are announced and skipped
.venv/bin/python -u -B -m scripts.extended_training evaluate --condition ws0 --seed 1101 --epochs 30 100 200 400 600 800 1000
```

Best/final aliases are deduplicated by their actual epoch. Available epochs and roles are recorded in `evaluation-discovery.json`. If none are available, no generation starts. Completed evaluation outputs with matching checkpoint hashes are retained and skipped on repeat calls; incomplete or mismatched outputs require inspection and are never overwritten silently.

To evaluate all completed models using discovered checkpoints:

```sh
for seed in 1101 2202 3303; do
  .venv/bin/python -u -B -m scripts.extended_training evaluate --condition ws0 --seed "$seed" || break
done
for condition in imdb-a imdb-b; do
  for seed in 51101 52202 53303; do
    .venv/bin/python -u -B -m scripts.extended_training evaluate --condition "$condition" --seed "$seed" || break
  done
done
```

Run evaluation after training to avoid CPU contention. Graph-size distributions/W1, degree/clustering MMD², local clustering, density, triangles, transitivity, connectivity and weighted consistency are unchanged. No invalid graph is filtered. Failed generation retains its completed prefix separately.

## Aggregate and plot

```sh
.venv/bin/python -u -B -m scripts.extended_training aggregate
.venv/bin/python -u -B -m scripts.extended_training plot
```

Aggregation now uses **observed evaluation epochs**, including early final/best epochs, rather than assuming epoch 1,000 exists. CSV/JSON retain per-seed results, available-seed mean/sample SD, same-epoch paired IMDB gaps and historical epoch-30 comparisons. SD is null when fewer than two seeds exist. Do not equate different stopping epochs across models: paired same-epoch comparisons use only common evaluated epochs. `--all-checkpoints` can supply more common periodic epochs if needed.

Plots include individual training/validation histories and available-checkpoint quality/size/density curves. No missing checkpoint is imputed. Report stopping epochs alongside best/final metrics; never select a best checkpoint by test MMD².

## Validation and scientific scope

Validation is the mean of six native model losses on fixed sampled dev targets, in eval mode/no-grad with mode/state/buffer and RNG restoration. It is a teacher-forced diagnostic, not exhaustive graph likelihood. Training uses stochastic targets and train mode. A/B dev HGs differ, so their losses also involve different targets; use them for per-run stopping, not as an isolated cross-condition fidelity measure.

This new protocol selects a duration and a best checkpoint using validation. It does not prove convergence and may stop at different budgets across A/B/seeds. Compare generation at common epochs as well as explicitly labeled final/best states. Raw test references have been examined in prior exploratory research; resulting curves are not a new untouched confirmatory test.

## Smoke evidence

`early-stopping-tests.json`, `early-stopping-verified.log` and `early-stopping-smoke-verified/` record the current tests. Policy tests cover minimum 300, patience 150, exact/subthreshold relative improvements, zero losses and NaN/Inf failure. A scaled three-epoch controller test uses **six real-model optimizer updates**, with deliberately scripted validation values only in the isolated test harness; these are not scientific validation observations. It verifies best/final full states, designated preservation, identical interrupted/resumed model/optimizer/scheduler/RNG/loss state, stopped-run resume no-op and missing-checkpoint discovery. Prior real validation-isolation and generation tests remain in their separate preparation directories.

Reproduction command (the existing test directory is protected from overwrite):

```sh
.venv/bin/python -u -B -m scripts.test_extended_early_stopping
```

All nine full-run directories remain unstarted. The earlier fixed-budget preparation records in `PREPARATION_REPORT.md`/`INSPECTION.md` are historical preparation evidence; their no-stopping/every-10-epoch statements are superseded by this README and the appended early-stopping amendment.
