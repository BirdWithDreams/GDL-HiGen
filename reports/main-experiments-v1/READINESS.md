# Main research v1: preparation readiness

Prepared on 2026-11-23, branch `new-datasets`.

**Ready for manual execution under the frozen protocol. No scientific runs have
been launched.** See [README.md](README.md) for the full matrix, commands,
recovery instructions, evaluation definitions and limitations.

## Verified

| Check | Result |
|---|---|
| Versioned configurations | 18, separate from all development configurations |
| Exact terminal budget / LR | 15,000 updates / constant Adam 0.0001 for every job |
| Primary / secondary checkpoints | 15,000 / 5,000 and 10,000 |
| Inference and likelihood | Corrected masked-logsumexp-v2; training-only parent GPS cumulative BN |
| Early stopping / clipping | Both disabled |
| Effective architecture, encoding and target-policy equivalence | Passed across all 18 resolved configurations, allowing training-derived input width |
| Source IDs and split counts | Six caches; each 120 source identities, disjoint 84/12/24 |
| Archived hierarchy integrity | 720/720 pass source-ID/count checks, raw-leaf topology isomorphism, partition coverage and weighted coarse/leaf consistency |
| Input integration | Two train and two validation items collated in each of six conditions; no model forward |
| IMDB A/B comparison | Same original graph hash, source/split IDs, training-only root statistics, input width, and common A validation hierarchy cache |
| Runtime identity checks | All 18 jobs match the configuration/provenance seal |
| Isolated orchestration tests | 9 passed; all scientific operations mocked |
| Shell syntax and source parsing | Passed |
| Historical-file integrity | 3,095 snapshotted files unchanged |
| Main run directory | Does not yet exist |

The nine tests cover frozen settings/seed mapping, disjoint real-real subset
counts, sample-SD and missing-run handling, fresh/resume/completed/failed training
routing, test-only terminal-checkpoint routing, continuous-RNG generation journal
resume and retention of incomplete returned outputs, shell fail-fast/continue
behavior and resume forwarding, train-only baseline fitting and reuse, and paired
IMDB saved-record differences. These use mock models/graphs/metrics/engines, not
new scientific training or evaluation. The unchanged underlying fixed-step and
numerical engines retain their previously documented validation; this preparation
does not repeat real optimizer updates.

Evidence: [tests.log](tests.log), [readiness-check.log](readiness-check.log),
[runtime-identity-check.json](runtime-identity-check.json),
[integrity.json](integrity.json), [manifest.json](manifest.json).

## Additions and scope

- `configs/main_v1/`: eighteen YAML files and explicit matrix/seed mappings.
- `scripts/main_research_v1.py`: frozen-contract and provenance checks, isolated
  main run paths, existing corrected trainer, journaled unchanged-decoder
  generation, separate validation/final-test evaluation routing.
- `scripts/run_main_v1.sh`: terminal-owned sequential batch actions, unique logs,
  failure status, explicit resume and optional continue-on-error.
- `scripts/main_calibration_v1.py`: existing train-only ER/degree-switch methods,
  shared baseline artifacts across reference routes, disjoint train-only real-real
  resamples matched to evaluation sample counts.
- `scripts/analyze_main_v1.py`: saved-record-only per-seed, mean/sample-SD,
  paired B-minus-A, calibration exports and plots; no models or evaluation calls.
- `scripts/prepare_main_v1.py`, `scripts/test_main_research_v1.py`: bounded cache,
  identity, collation and mocked orchestration checks.
- This new report directory: README, matrix CSV, sealed manifest, checks and logs.

Only new files were added. No architecture, decoder, likelihood implementation,
BN implementation, training engine, metric implementation, historical configuration,
checkpoint or result was changed. No commit or push was made. Existing unrelated
working-tree edits were preserved.

## Caveats carried into the main study

- No actual main-model initialization, optimizer update, calibration forward,
  graph generation, random-baseline generation or scientific evaluation occurred.
  Construction/forward failures specific to a new seed remain possible; they must
  be reported and diagnosed, not silently excluded or replaced.
- Prior inventories imply 2,012,845 synthetic versus 2,014,445 IMDB trainable
  parameters due to the training-max input projection; actual runs record their
  materialized inventories. Shared hidden architecture is verified here, not a
  new initialized parameter count measurement.
- CPU environment: Python 3.10.22, PyTorch 2.8.0, PyG 2.6.1, torch-scatter 2.1.2,
  NumPy 1.26.4, SciPy 1.15.3, NetworkX 3.4.2, scikit-learn 1.7.2, igraph 1.0.0.
  Optional GraphGym/lightning warning, existing multidimensional-indexing and
  meshgrid deprecation warnings remain; no setup dependency was changed.
- All test cohorts were inspected historically. Final reporting has explicit
  prior-exposure limitations; development uses validation only. Known IMDB
  cross-split structural duplicates and WS0's single topology remain unchanged.
- One source cohort per condition and three training seeds limit generality.
  RQ1 graph families vary in several properties; RQ2 changes full hierarchical
  representations and their training-derived statistics, not one isolated motif.
- Two main seed identities were used in LR development; deterministic reruns do
  not create additional independent evidence. Historical narrow-width and old
  kernel results must not be pooled with this corrected width-64 protocol.
- Known graph-size errors, finite per-community caps, underfilled edge budgets,
  weak motif fidelity and nonmonotonic generation trajectories are preserved.
  A successful training command does not imply high-quality generation.

## Rechecking readiness without running experiments

```bash
.venv/bin/python -u -B -m scripts.test_main_research_v1
.venv/bin/python -u -B -m scripts.prepare_main_v1
bash -n scripts/run_main_v1.sh
bash scripts/run_main_v1.sh status
```

Do not use `--seal` again: the seal is already created. If rechecking finds a
mismatch, inspect the cause rather than overwrite the frozen provenance.
