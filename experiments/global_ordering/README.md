# Global ordering study

The fixed-hierarchy all-level cache and checks are described in `reports/2026-11-17-global-ordering-diagnostic.md`. The running community-block study supplies matched BFSDC references; wait until it completes successfully before launching this study. The launcher verifies the reference's source and checkpoint hashes, cached inputs, configurations and evaluation prerequisites. It refuses mismatches or an existing output directory.

From the repository root, check readiness without training:

```sh
MPLCONFIGDIR=/tmp/higen_mpl .venv/bin/python experiments/global_ordering/run_study.py \
  --baseline-study exp/community_block_study_20261117 \
  --output exp/global_ordering_study_20261117 --check-only
```

When ready, run the same command without `--check-only`:

```sh
MPLCONFIGDIR=/tmp/higen_mpl .venv/bin/python experiments/global_ordering/run_study.py \
  --baseline-study exp/community_block_study_20261117 \
  --output exp/global_ordering_study_20261117
```

The output must be a new directory. Training and evaluation are sequential and will take many hours. The launcher trains global seed 5678 with training seeds 1234–1236, selects checkpoints using validation and the documented matching generation seeds, saves samples and audits, and writes a dated comparison report after successful completion. The baseline study must not be modified while the comparison runs.

If interrupted, first stop the original process with Ctrl+C and then restart with:

```sh
MPLCONFIGDIR=/tmp/higen_mpl .venv/bin/python experiments/global_ordering/run_study.py \
  --baseline-study exp/community_block_study_20261117 \
  --output exp/global_ordering_study_20261117 --resume
```

Use the same output directory as the interrupted run. Completed models and evaluations are reused after verification; each unfinished model is restarted from epoch 1 with its original seed, and incomplete evaluations are repeated in new directories. Partial outputs remain untouched. Resume checks the reference, cache, source and configuration, verifies completed checkpoint hashes, records each attempt, and refuses to proceed if a recorded training or evaluation process is still active. Add `--check-only` to the resume command to check readiness without training. This workflow does not resume within an unfinished epoch or restore random-number state.
