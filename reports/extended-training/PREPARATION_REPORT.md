# Preparation outcome — 20 November 2026

**Status: ready for user-controlled terminal execution; nine full runs NOT STARTED.** This is preparation and bounded smoke evidence, not an extended-training scientific result.

## Implementation

Added `scripts/extended_training.py`: explicit prepare, train, resume, status, independent evaluate, aggregate, plot and historical-preservation commands. Added `scripts/test_extended_training.py`: bounded real-model state/generation tests. Added nine reviewable planned YAMLs and detailed runtime/config/cache identities under `reports/extended-training/`.

The original architecture, likelihood, backbone, BFSDC, source cohorts and hierarchy pickles are unchanged. The new driver bypasses cache regeneration and runner-side serialization. It implements atomic complete-epoch state, live epoch logs, machine-readable histories, separate dev monitoring and post-training topology evaluation. No CUDA or MPS package/path is used.

## Verified preflight

- All three condition caches exist and every archived training/dev/test HG is consistent: 120 per condition, 360 checked.
- All source ID orders and 84/12/24 splits pinned; IMDB A/B IDs/splits exactly match.
- 42 batches/epoch and 42,000 planned updates/model. All nine initial materialized parameter hashes match the respective historical run.
- Historical checkpoints contain model, Adam and scheduler state but no RNG state; fresh runs are required for a controlled full protocol.
- Scheduler preserved, not redesigned: milestone 1,000,000,000 means constant LR 0.0005 through epoch 1,000.
- Pinned historical files include serialized inputs, hierarchy caches, manifests/raw pickles, baseline configs, all nine old checkpoints/loss histories and weighted output artifacts. Final preservation verification passes.

## Final smoke evidence

Authoritative smoke run: `smoke-release-execution.log`, `smoke-release/` and `smoke-results.json`. This harness executes **25 optimizer updates total** (including one discarded partial-epoch update) in private two-batch smoke epochs. It never uses a public full-run output directory or launches 1,000-epoch training.

1. Two-epoch WS uninterrupted versus validation-enabled: model, optimizer, scheduler, global/dataset RNG states, counters and per-epoch train losses compare exactly.
2. Simulated abrupt failure after one update of epoch 2: latest remains epoch 1; replayed epoch 2 matches the uninterrupted final state and losses exactly.
3. Actual SIGINT sent during a smoke batch: handler finishes the current epoch, saves and exits; subsequent resume matches uninterrupted final state and losses exactly.
4. IMDB A and B dev losses are finite. Each is compared with a same-seed training-only smoke state; validation leaves the tested trained parameters/optimizer/scheduler/RNGs unchanged.
5. New-format checkpoints generate **3 graphs for each condition** and pass the shared topology-evaluation path. **All 9/9** smoke weighted HGs are consistent; all samples retained.
6. Primary planned-run status remains NOT STARTED after these tests.

Earlier implementation checks are preserved in separate `smoke/`, `smoke-final/` and `smoke-verified/` directories/logs. They are preparatory harness iterations, not new research runs or evaluation samples. The final release test is the operative evidence; it corrects an early harness accounting label and matches the historical iterator boundary explicitly.

## Costs and controls

Old checkpoints average about 3.4 MB. The schedule retains 21 designated states plus latest/model: approximately 1 GB for nine model sets, with at least 3 GB recommended free including generations and logs. Over 100 GiB was available at preflight; see `storage-estimate.json`. No checkpoint is automatically deleted.

Historical CPU timing suggests tens of minutes/model and several hours for all nine, but this is an extrapolation. Extra atomic-write/gradient-check/validation work can increase time. Live ETA and actual epoch timing are authoritative once the user starts. Peak memory was not profiled during preparation; avoid concurrent training and monitor macOS memory pressure.

## Limits to report with future results

Validation is a deterministic sampled native batch objective, not exhaustive held-out NLL. A/B validation HGs differ, so their losses are not identical-target measures. Generation uses common initial sampling seeds but model-dependent random consumption; it does not pair every draw across checkpoints. Test curves are exploratory and cannot select an unbiased best checkpoint. Existing size/density and weighted mass-cap failures remain part of the method. Exact smoke continuation under this CPU environment does not prove cross-platform or 1,000-epoch bitwise identity. Code/environment/cache identity changes require explicit reconciliation, not forced restoration.

See `README.md` for the complete commands and interruption policy. Preparation never automatically committed or pushed.

## Postprocessing check

`python -B -m scripts.test_extended_training_postprocessing` passed using copies/derived summaries of archived epoch-30 results in `postprocessing-fixture/`. No model forward or graph generation occurs in this test. It verified three condition records, historical-versus-fresh comparison arithmetic, the paired IMDB gap, null SD with only one seed, and seven plots. The fixture is labeled throughout and is not scanned as a planned extended run. An initial fixture attempt assumed a density field that the older WS JSON did not contain; the final harness computes density directly from the unchanged archived generated graphs instead. Primary metric values were not modified.

## Early-stopping amendment — 20 November 2026

The user explicitly revised the planned protocol: maximum 1,000, minimum 300 epochs; validation every 50; meaningful reduction at least 0.1% of the previous raw best; stop after 150 epochs without such improvement. Training loss/trend is diagnostic only. Best raw validation decreases save a best full checkpoint even if below the meaningful-improvement threshold; the patience clock then remains unchanged. New v2 checkpoints store stopping state, best state and terminal reason, and automatic termination writes `final.pt` and `completion.json` while retaining all numbered snapshots. Stopped-run resume is a no-op; old no-stopper states are not implicitly migrated.

Default evaluation discovers available comparison checkpoints plus best/final aliases, skips unavailable late epochs and deduplicates aliases by actual epoch. Aggregation handles actual observed epochs. `--all-checkpoints` optionally evaluates all available periodic snapshots.

The verified isolated controller tests passed (`early-stopping-tests.json`): minimum/patience/threshold logic, best-state preservation, explicit nonfinite failure, actual interrupt/resume equality, designated-file preservation, terminal resume no-op, and available checkpoint discovery. The final integration test performed six real-model optimizer updates with scripted validation solely to test the controller; it did not launch a full scientific run. An initial test assertion incorrectly expected a smoke-only epoch to be selected by the default comparison filter; the corrected test verifies the intended default and `--all-checkpoints` modes separately. Its earlier evidence is retained in `early-stopping-smoke/`.

The prior fixed-budget manifest/guide are retained in `protocol-history/`. Current manifest/configs describe early stopping; all nine full models remain NOT STARTED. The historical 30-epoch results and original model architecture are unchanged.
