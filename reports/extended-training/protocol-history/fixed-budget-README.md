# Extended HiGen training — prepared, not executed

**You launch the full runs from your Mac terminal. No full training was launched during preparation.**

This isolated CLI pins the existing archived input files. It never invokes raw dataset generation, SC0 coarsening, legacy cache preparation, or the historical runner's cache-writing constructor. All new outputs go under `reports/extended-training/`.

## Fixed protocol

| Condition | Archived cache ID | Training seeds | Generation seeds |
|---|---|---|---|
| `ws0` | `e60ed6fa4d05819b` | 1101, 2202, 3303 | 501101, 502202, 503303 |
| `imdb-a` (SC0 2718) | `156e72e4b6362d89` | 51101, 52202, 53303 | 551101, 552202, 553303 |
| `imdb-b` (SC0 7001) | `ef7be498dd55f128` | 51101, 52202, 53303 | 551101, 552202, 553303 |

Each run: **1,000 epochs, 42 optimizer steps/epoch, 42,000 total**, batch size 2, all 84 historical training source identities, no early stopping. Three conditions × three seeds = **378,000 planned updates**. No model width/backbone/likelihood/ordering changes. Same Adam LR 0.0005, weight decay 0, MultiStepLR milestone 1,000,000,000, gamma 0.3. The LR therefore does not decay within this study. WS width 30; both IMDB widths 55. Existing local target sampling (up to five part steps, all-bipart mode) is retained.

**Start from scratch**, using historical model seeds. Old checkpoints have `model`, `optimizer`, `scheduler`, and `step` (epoch), but lack training RNG and sampler state. They cannot support exact continuation. New epoch-30 results are saved separately, compared with the original archive, and never substituted for it.

## 1. Open the repository and environment

```sh
cd '/Users/fatihtekin/Desktop/MAI/Semester 3/Graph Deep Learning/GDL-HiGen'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR=/tmp/higen-matplotlib
```

The CLI also supplies these defaults and sets Torch CPU threads to 1. Use the existing `.venv`; no additional packages were required. Do not change code or package versions mid-run/resume: the checkpoint identity checks intentionally reject changed code/config/cache/environment. Consult `INSPECTION.md` and `experiment-manifest.json` before starting.

Optional preparation recheck (no training/coarsening):

```sh
.venv/bin/python -u -B -m scripts.extended_training prepare
.venv/bin/python -u -B -m scripts.extended_training verify-history
```

Preparation validates the pinned cache and original initialization hashes. It writes reviewable planned configs under `reports/extended-training/configs/`; execution uses the corresponding pinned historical config plus the documented extended protocol. Run identities include code, configuration, environment and data-file fingerprints. Missing or invalid archived data stops execution rather than rebuilding it.

## 2. Train one model in the foreground

```sh
# WS p=0, first historical seed
caffeinate -i .venv/bin/python -u -B -m scripts.extended_training train --condition ws0 --seed 1101

# IMDB A, first matched seed
caffeinate -i .venv/bin/python -u -B -m scripts.extended_training train --condition imdb-a --seed 51101

# IMDB B, the same matched seed
caffeinate -i .venv/bin/python -u -B -m scripts.extended_training train --condition imdb-b --seed 51101
```

`caffeinate -i` inhibits idle system sleep while the command runs. It does not guarantee work continues through closing the Mac lid, shutdown, a forced sleep or a lost terminal. Keep the Mac powered and the lid open. No Codex connection is needed after you launch the standalone command.

Use one model at a time to avoid CPU/memory contention. The CLI takes an exclusive per-run lock and refuses a fresh launch over an existing checkpoint.

## 3. Train the three seeds of one condition sequentially

```sh
caffeinate -i .venv/bin/python -u -B -m scripts.extended_training train --condition ws0 --all-seeds
caffeinate -i .venv/bin/python -u -B -m scripts.extended_training train --condition imdb-a --all-seeds
caffeinate -i .venv/bin/python -u -B -m scripts.extended_training train --condition imdb-b --all-seeds
```

Execute these commands yourself, sequentially. `--all-seeds` stops on a failure or a graceful interruption; it does not silently skip a failed model. Resume an interrupted model explicitly, then launch any remaining unstarted seed with `--seed`.

## 4. Monitor progress

The launching terminal prints one summary per epoch, validation notices every 10 epochs, checkpoint messages, interruption/failure messages and completion. Per-batch model debug output is disabled; existing library warnings are retained.

From another terminal:

```sh
tail -f reports/extended-training/ws0/seed1101/training.log
# Or for IMDB A/B:
tail -f reports/extended-training/imdb-a/seed51101/training.log
.venv/bin/python -B -m scripts.extended_training status
```

`history.csv` and `history.json` record epoch, global step, train loss, validation loss, LR and timing. A null/empty validation field means it was not scheduled at that epoch. Validation records are also in the persistent terminal log. ETA is an empirical running estimate, not a completion guarantee.

## 5. Stop and resume safely

Press **Ctrl+C once**. The handler announces the request, finishes the current epoch and atomically saves the complete epoch before exiting. The next command starts the following epoch; no completed epoch is skipped or repeated.

```sh
caffeinate -i .venv/bin/python -u -B -m scripts.extended_training train --condition ws0 --seed 1101 --resume
caffeinate -i .venv/bin/python -u -B -m scripts.extended_training train --condition imdb-a --seed 51101 --resume
caffeinate -i .venv/bin/python -u -B -m scripts.extended_training train --condition imdb-b --seed 51101 --resume
```

Resume restores model, optimizer, scheduler, completed epoch, global step, full recorded history, Python/global NumPy/Torch CPU RNG and dataset-local NumPy RNG. The historical bounded `next(iterator)` training loop is preserved: exhausting RandomSampler with an extra `next` can otherwise consume an extra permutation and change subsequent RNG state.

If the process dies mid-epoch (terminal closure/SIGHUP, forced kill, power loss or numerical failure), the latest **previous complete epoch** is replayed from its saved boundary state. Partial optimizer work is intentionally discarded, not claimed as resumable. No mid-epoch sampler cursor is promised. `latest.pt` is saved every completed epoch via temporary-file + flush/fsync + atomic replacement. Regular designated checkpoint files are saved before the latest pointer is advanced. Failure tracebacks remain in `failures.log`; invocation commands and resume events remain in `invocations.jsonl` and `training.log`.

A hard termination before the initial epoch-0 checkpoint is written leaves no resumable state; do not mistake an incomplete initialization directory for a completed run. Revisit its failure log before choosing a fresh output directory.

### Terminal lifetime

The simplest reliable arrangement is a dedicated foreground Terminal window that stays open, with `caffeinate`. For independence from terminal disconnection, you may optionally use an already installed `tmux`, or explicitly launch with `nohup` yourself:

```sh
# OPTIONAL: you launch this; Codex has not started any background process.
nohup caffeinate -i .venv/bin/python -u -B -m scripts.extended_training train --condition ws0 --seed 1101 > reports/extended-training/ws0-seed1101-launch.log 2>&1 &
echo $!
```

Record that PID. Stopping a wrapper PID may not deliver a signal to its Python child; locate the Python process before sending SIGINT or use a terminal multiplexer with Ctrl+C. Do not force-kill unless necessary; a forced termination rolls back the partial epoch as described above. `caffeinate` handles idle sleep, not terminal persistence.

## 6. Checkpoints and storage

Each run writes `checkpoints/latest.pt` and designated `epoch_NNNN.pt` files at every 50 epochs, plus epoch 30. The requested 100/200/400/600/800/1000 epochs are included. This is **21 designated files + latest**, not 1,000 retained snapshots. No designated file is automatically deleted.

New checkpoints contain model, optimizer, scheduler, epoch, optimizer step, RNG states, complete history, elapsed time, initial-parameter hash and configuration/cache/code/environment identities. The model payload uses the original state-dict layout; the additional wrapper supports reliable training continuation.

The old full checkpoints are about 3.4 MB each. Allow approximately **1 GB for nine sets of new checkpoints**, and **at least 3 GB free overall** for checkpoints, generated artifacts, audit records and plots. `storage-estimate.json` records the preflight space check (over 100 GiB available here). Latest is rewritten each epoch, so cumulative write I/O exceeds retained file size. Preserve all designated comparison snapshots; any future manual retention decision must be explicit.

## 7. Separate generation/evaluation

Do this in a separate terminal command, preferably after training to avoid CPU contention. It cannot alter training RNG state.

```sh
# Evaluate one designated checkpoint
.venv/bin/python -u -B -m scripts.extended_training evaluate --condition ws0 --seed 1101 --epochs 30

# Evaluate the predeclared learning-curve checkpoints of one model
.venv/bin/python -u -B -m scripts.extended_training evaluate --condition imdb-a --seed 51101 --epochs 30 100 200 400 600 800 1000
.venv/bin/python -u -B -m scripts.extended_training evaluate --condition imdb-b --seed 51101 --epochs 30 100 200 400 600 800 1000

# All WS model seeds, once checkpoints exist
for seed in 1101 2202 3303; do
  .venv/bin/python -u -B -m scripts.extended_training evaluate --condition ws0 --seed "$seed" --epochs 30 100 200 400 600 800 1000 || break
done

# All matched IMDB seeds, both conditions
for condition in imdb-a imdb-b; do
  for seed in 51101 52202 53303; do
    .venv/bin/python -u -B -m scripts.extended_training evaluate --condition "$condition" --seed "$seed" --epochs 30 100 200 400 600 800 1000 || break
  done
done
```

Missing checkpoints stop the command. Existing evaluation directories are never silently overwritten. If you already evaluated epoch 30, pass only the remaining epochs in the later command.

Each epoch gets 60 outputs with the historical per-model sampling seed, seeded once after model loading, never per graph. Reusing that seed across checkpoints provides matched random initialization for generation; different model paths may consume different later draws, so it does not pair every resulting edge draw. Weighted outputs are saved intact; strictly positive binary projection and the archived degree/clustering MMD² kernel/bins are unchanged. All invalid weighted HGs stay in structural metrics. Reports include graph-size distribution/W1, mean local clustering/degree, density, triangle count, global transitivity, connectivity, validity errors and generation RNG audits. If generation crashes after some completed outputs, the partial prefix and traceback are preserved separately, not pooled into the primary 60-output analysis.

The metrics compare the same raw 24-source test cohort; no checkpoint is selected by test MMD². These predefined checkpoint curves are an **exploratory learning-curve analysis** on previously examined references, not a fresh unbiased test-set selection procedure.

## 8. Aggregate and plot

```sh
.venv/bin/python -u -B -m scripts.extended_training aggregate
.venv/bin/python -u -B -m scripts.extended_training plot
```

Outputs:

- `per-seed.csv`, `aggregate.json`: degree/clustering MMD² and all diagnostics; summaries state how many seeds completed. Sample SD is null with one seed, never fabricated as a three-seed estimate.
- `paired-imdb.csv`, `aggregate.json`: each paired `B − A` clustering-MMD² difference at each evaluated epoch, mean/sample SD over available pairs, and descriptive first-to-last gap evolution/sign changes. A changing/nonzero gap is not automatically statistical significance or convergence.
- `epoch30_vs_historical` in `aggregate.json`: new epoch-30 metric differences from the original archive. Fresh baselines remain distinct even if values match exactly.
- `plots/train_loss.png`, `plots/validation_loss.png`.
- `plots/mmd2_clustering.png`: WS curve and matched IMDB A/B curves.
- `plots/mmd2_degree.png`, `plots/mean_clustering.png`, `plots/nodes_mean.png`, `plots/density.png`: individual seeds and mean ± sample SD.

No empty/missing run is imputed. Do not call a model converged merely because its training loss decreases.

## Validation interpretation

The original model supports a teacher-forced loss on the same augmented structures. Every 10 epochs this workflow evaluates the 12 dev sources in six batches of two, with a fixed deterministic validation sampling seed `9000000 + training_seed`. It uses `model.eval()` and `no_grad`, then restores model state/buffers, mode flags and global/local RNGs. It rejects initialization of an unused lazy parameter during validation.

The recorded quantity is the **mean of six native model batch losses on fixed sampled validation targets**. It matches the training loss's batch-mean reporting convention, but is not an exhaustive per-graph normalized likelihood or full held-out log probability. Training loss uses stochastic targets and train mode; validation uses fixed targets and eval mode, so their values are not interchangeable. A/B preserve their original distinct dev hierarchies: cross-condition validation losses also involve different decompositions. Use validation trends within condition; primary topology comparison remains the fixed raw-reference generation metrics. Validation never updates weights, selects a checkpoint or stops a run.

## Evidence and remaining limits

See `smoke-results.json`, `smoke-release-execution.log`, `INSPECTION.md` and `PREPARATION_REPORT.md`. The final bounded test performs 25 optimizer updates in isolated `smoke-release/` directories (including one discarded partial-epoch step), not any of the nine full models. Exact state equality was observed for the tested WS interruption/resumption and validation isolation; both IMDB variants had finite isolated validation and successful generation/evaluation checks. This is evidence at those tested CPU boundaries, not proof of cross-platform or 1,000-epoch bitwise identity.

Full runs remain **NOT STARTED**. The scientific outcome is unknown until you execute and evaluate them. Historical-based planning estimates are roughly 25–35 minutes/model before additional checkpoint, gradient-check and validation overhead, approximately 4–6 hours for nine sequential models; measure actual ETA rather than treating these extrapolations as results. Thermal throttling, disk I/O, graph-dependent work and failures may change runtime. Do not run nine concurrent jobs on the Mac. There is no tested peak-memory measurement; the serialized model/checkpoints are small, but HG objects, autograd and dense attention add overhead. Monitor Activity Monitor/memory pressure and preserve checkpoints if the system becomes constrained.

Postprocessing was additionally tested with `scripts.test_extended_training_postprocessing` using clearly labeled archived-data fixtures under `postprocessing-fixture/`. Those plots and aggregates demonstrate the software path only; they are not new extended-training results and are excluded from the primary run directories.
