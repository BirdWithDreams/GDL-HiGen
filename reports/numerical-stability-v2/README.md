# Corrected width-64 engineering protocol

The finalized opt-in policy combines `masked-logsumexp-v2` with
`train_only_parent_gps_cumulative_v1`. Read [REPORT.md](REPORT.md) for evidence,
mathematics, limitations and the distinction from historical experiments.

Use **`scripts.protocol_calibrated`**, with a
`configs/protocol/width64_*_stable_calibrated_v2.yaml` configuration. The earlier
`scripts.protocol_stable` and `*_stable_v2.yaml` configurations are retained as
the ordinary-eval control. Historical scripts/configs remain unchanged.
The old `scripts.protocol_training` does not activate the opt-in correction;
do not pass new numerical-policy configs to that historical entry point.

## Commands

Run from the repository root. These tests are bounded; the numerical test suite
makes six toy optimizer updates in temporary directories, not research training:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B -m scripts.test_protocol_numerics
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B -m scripts.test_protocol_bn_calibration
```

The following commands were executed for the final 100-update smoke test:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -u -B -m scripts.protocol_calibrated train \
  --config configs/protocol/width64_ws0_stable_calibrated_v2.yaml \
  --run-dir exp/protocol-engineering/ws0-width64-stable-calibrated-v2-smoke100 \
  --interrupt-after 37

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -u -B -m scripts.protocol_calibrated train \
  --config configs/protocol/width64_ws0_stable_calibrated_v2.yaml \
  --run-dir exp/protocol-engineering/ws0-width64-stable-calibrated-v2-smoke100 \
  --resume

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -u -B -m scripts.protocol_calibrated generate-smoke \
  --config configs/protocol/width64_ws0_stable_calibrated_v2.yaml \
  --run-dir exp/protocol-engineering/ws0-width64-stable-calibrated-v2-smoke100 \
  --step 100 --count 3 --sampling-seed 501101
```

`generate-smoke` is restricted to at most three samples and automatically routes
evaluation to `validation` / `development`. It preserves weighted samples and
uses binary projection only for topology metrics. It never selects a checkpoint.
Existing generation/output directories refuse overwrite. Checkpoint files retain
training-time BN buffers; **use the calibrated entry point for inference** to
derive the recorded frozen inference buffers from training sources.

For a fresh engineering repetition, choose a new directory and omit
`--interrupt-after`. Add `caffeinate -i` before `.venv/bin/python` if desired on
macOS. An existing run must use the identical configuration and `--resume`.
Choose future budgets/LRs explicitly in a new config and directory; the pinned
100 updates / LR 0.0005 / constant schedule / no clipping are engineering
controls, not the final research budget or LR.

Additional bounded analyses executed:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -u -B -m scripts.protocol_stable \
  --config configs/protocol/width64_ws0_stable_v2.yaml \
  --run-dir exp/protocol-engineering/ws0-width64-stable-v2-smoke100
.venv/bin/python -u -B reports/numerical-stability-v2/check_bn.py
.venv/bin/python -u -B reports/numerical-stability-v2/check_normalization.py
.venv/bin/python -u -B reports/numerical-stability-v2/summarize.py
```

The analysis scripts refuse existing outputs; retain completed outputs instead
of deleting them to rerun. `check_bn.py` compares fixed checkpoints with
training-only calibration (240 forward calls, no updates).
`check_normalization.py` makes 108 forwards including training-only calibration,
verifies the historical validation target bank, and records likelihood inputs
and numerical summaries. `summarize.py` reads artifacts and creates tables/plots;
it does not run a model.

## Results and navigation

- [Loss and gradient summary](summary/results.json)
- [Validation comparison CSV](summary/validation-comparison.csv)
- [Loss plot](summary/loss-comparison.png)
- [Bitwise restoration and unchanged training trajectory](restoration.json)
- [BN controlled comparison](bn-comparison/summary.json)
- [Normalization diagnostics](normalization-check/records.json)
- [Historical integrity verification](summary/integrity.json)
- [Numerical tests](tests.log), [BN tests](bn-tests.log)

All existing architecture, source caches, BFSDC ordering, SC0 partitions,
likelihood family, mixture count, decoder and optimizer settings are retained.
The likelihood computation and inference normalization policy are explicit new
versions and must be reported in future studies. The scoped alias instrumentation
supports this CPU, single-process runner; concurrent protocols in one Python
process are not supported.
