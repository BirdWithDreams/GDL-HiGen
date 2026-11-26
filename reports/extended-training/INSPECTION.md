# Archived implementation inspection

## What was actually inspected

`EXPERIMENT_LOG.md`; the consolidated report and its source-map/table assets; WS multi-seed, original IMDB, IMDB sensitivity and hierarchy-swap report/config/result records; original per-step/epoch histories and checkpoints; the three pinned manifests and serialized HGs; `higen_runner.py`, `utils/train_helper.py`, `utils/arg_helper.py`, `utils/higen_data.py`, `utils/graph_helper.py`, `model_higen.py`, `scripts/evaluate_ws.py` and shared topology metrics. `experiment-manifest.json` contains all nine original paths/seeds and all source identities/split indices. The long exact lists are preserved there rather than transcribed manually.

## Original state and training semantics

- Original checkpoints have exactly `model`, `optimizer`, `scheduler`, `step`. `step=30` denotes the epoch; actual optimizer count 1,260 comes from `train_stats.p`, not that field.
- Optimizer state exists and is Adam with LR 0.0005. MultiStepLR has milestone `1000000000`, gamma 0.3 and final original `last_epoch=30`; no decay happened within 30 epochs and none is due by 1,000.
- Python, NumPy, Torch, dataset-local NumPy and sampler states are absent. Loading weights/optimizer/scheduler is not exact historical continuation. Fresh model seeds were therefore selected.
- Original DataLoader: 84 training graphs, batch 2, shuffle true, zero workers, no drop-last, 42 updates/epoch. `HigenData` has its own seeded NumPy RandomState for selecting up to five part steps; joint all-bipart targets are constructed dynamically. This sampling policy is retained.
- Original training explicitly calls `next(iterator)` exactly 42 times, not a loop to StopIteration. The new loop matches this detail: fully exhausting the underlying RandomSampler can consume an extra final `randperm`, which changes the future global Torch state.
- Fixed final checkpoint; no dev loss in the old runner, no early stopping or validation checkpoint selection. Dev/test HGs were loaded but not used for generation-statistic fitting.
- Root statistics, node/degree limits and sparsity ratios fit only training HGs. The new workflow calls the same PMF class and train-only computations.
- Each generation job seeds once after model loading and retains the original approximate-mode/mode decisions. Samples need not be unique; no per-graph reset is introduced.

## Compatibility and validation decisions

The new module bypasses the original runner's cache-writing setup and snapshot helper. It reads existing HG pickle files and uses the original HigenData, model class, optimizer semantics and generation implementation. Code changes are confined to new scripts/documentation; core model/preprocessing files are not edited.

The objective can be computed on dev augmented graphs. A separate fixed validation RNG stream, eval mode/no gradients, model-state/buffer backup and mode/RNG restoration prevent monitoring from advancing training streams. Fresh unpickling prevents HG feature computation from mutating disk caches. Validation's mean native batch loss is a sampled teacher-forced diagnostic, not an exact full graph likelihood. A/B dev representation differences are retained and limit direct loss comparison across those variants.

The model's unused lazy parameters require trusted local checkpoint loading and careful state handling. New checkpoints keep that layout; validation is forbidden from newly materializing an unused lazy parameter. Existing scientific issues—soft output-size conditioning and per-community cap failures—are retained and reported, not repaired.

## Original identities and comparability

All 9 newly constructed initial materialized model hashes equal the corresponding archived hashes. Same model dictionaries, source cohorts, source order, deterministic 84/12/24 splits, BFSDC and capacity rule are pinned. WS uses width 30; IMDB A/B use 55. Per-source SC0 seed is offset plus source identity as previously documented. IMDB B's pinned cache is `ef7be498dd55f128`, from the completed sensitivity study, not a newly recomputed namespace.

Full-run identities record all `utils/**/*.py`, model/CLI source hashes, original configuration, source-file fingerprints, environment and protocol. Cache/source/code/package identity changes block resume/evaluation instead of silently continuing a different experiment. `prepare` never builds a missing cache: it fails with the missing path.
