# Within-community training augmentation study

This exploratory study compares three newly trained BFSDC controls with three augmented models on the topology-grouped ENZYMES split. It uses the existing generator and evaluator. The design, seed roles and limitations are in [the protocol](../../protocol.md#training-time-within-community-augmentation-gate-4-preparation). The input caches and audits are under `exp/augmentation_orderings_v2_20261129/`; they are excluded from Git and must be backed up separately.

From the repository root, check the full inputs, then start the long-running study when ready:

```sh
OMP_NUM_THREADS=1 .venv/bin/python -m experiments.augmentation.run_study --check-only --output exp/augmentation_study_20261129
OMP_NUM_THREADS=1 .venv/bin/python -m experiments.augmentation.run_study --output exp/augmentation_study_20261129
```

The second command trains six models for 1,000 epochs each, evaluates four candidate checkpoints with three generation seeds, and runs 13 teacher-forced test conditions per selected model. It will take many hours or longer; total time has not been measured. Run it on the same machine and environment for all arms. Do not run other ORCA evaluations concurrently: the existing ORCA wrapper shares a temporary file. For individual cells, pass `--arm control` or `--arm augmented`, optionally with `--seed 1234`, `1235`, or `1236`.

Repeat the same command after interruption to reuse verified completed outputs; unfinished training restarts from epoch 1 in a fresh directory. Partial files and logs are preserved. A study lock is held by the coordinator and inherited by its child processes. The runner refuses changed source, packages, platform, configuration, protocol, this README or audited input caches on restart. This protects matching but means deliberate environment or code changes require a new study. Input cache creation did not archive its source at creation; this limitation is recorded in the change log.

After all six cells complete, create a new results file and dated report:

```sh
OMP_NUM_THREADS=1 .venv/bin/python -m experiments.augmentation.analyze \
  --study exp/augmentation_study_20261129 \
  --output results/augmentation_study_summary.json \
  --report reports/YYYY-MM-DD-augmentation-study.md
```

The analysis requires all six complete cells and rechecks hashes, checkpoint selection, audit settings, sample files, held-out IDs and conditional-score bindings. It reports model variation separately from generation replicates and ordering variation. MMD evaluates unconditional generation quality, not input-order sensitivity; the teacher-forced score is a conditional edge-loss proxy, not full graph NLL. Review the report and failed or missing work, then update `TODO_NEXT.md` and `CHANGELOG.md`. No full end-to-end run has yet tested this orchestration.
