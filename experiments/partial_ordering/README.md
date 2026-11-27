# ENZYMES partial-ordering sensitivity

The experiment uses fixed-hierarchy all-level order at seed 5678, restricted to increasingly large subsets of each autoregressive sequence. The 0% and 100% arms use the archived BFSDC and global-order runs. Each of the three intermediate arms has three independent training seeds and three generation replicates per candidate checkpoint. See [the protocol](../../protocol.md#partial-ordering-sensitivity) and [the endpoint report](../../reports/2026-11-20-partial-ordering-endpoints.md).

## Run the intermediate arms

Run from the repository root. The cache, independent audit and diagnostics are already prepared under `exp/partial_ordering_inputs_20261120/`.

```sh
.venv/bin/python -m experiments.partial_ordering.run_study --check-only --output exp/partial_ordering_study_20261120
.venv/bin/python -m experiments.partial_ordering.run_study --output exp/partial_ordering_study_20261120
```

The second command trains and evaluates nine models sequentially. Based on the previous global runs, budget roughly 35 hours on the same CPU. Keep other repository evaluations stopped during this run because ORCA shares `utils/orca/tmp.txt`. To run a subset, add `--strength 25`, `--strength 50` or `--strength 75`, and optionally `--seed 1234`, `--seed 1235` or `--seed 1236`. Repeat the command with the same study directory after interruption to reuse verified completed models and evaluations. Unfinished training restarts from epoch 1 in a new attempt directory. If only evaluation was interrupted, a new evaluation uses the verified completed training. Each attempt retains its own logs and artifacts.

After all nine models finish, run the analysis using a new output directory and the date of analysis in the report filename.

```sh
.venv/bin/python -m experiments.partial_ordering.analyze \
  --study exp/partial_ordering_study_20261120 \
  --output results/partial_ordering_curve \
  --report reports/YYYY-MM-DD-partial-ordering-curve.md
```

The analysis writes the full paired MMD plot, per-model means, generation SDs and paired differences, and a dated Markdown report. Update section 6 in `TODO_NEXT.md` and record the completed analysis in `CHANGELOG.md`.

## Rebuild the inputs

Use a new output directory in the preparation command and pass that path as `--inputs` to the study and analysis. The study launcher requires the independent split audit and the three short diagnostic reports in that input directory.

```sh
partial_inputs=exp/partial_ordering_inputs_rebuilt
OMP_NUM_THREADS=1 .venv/bin/python -m experiments.partial_ordering.prepare --output "$partial_inputs"
OMP_NUM_THREADS=1 .venv/bin/python scripts/audit_confirmatory_orderings.py \
  --baseline data/confirmatory_split/enzyme --source data/enzyme \
  --arm "p025=$partial_inputs/p025/enzyme" \
  --arm "p050=$partial_inputs/p050/enzyme" \
  --arm "p075=$partial_inputs/p075/enzyme" \
  --output "$partial_inputs/split_audit.json"
for arm in p025 p050 p075; do
  OMP_NUM_THREADS=1 .venv/bin/python scripts/check_community_block.py \
    --block "$partial_inputs/$arm/enzyme" --config "$partial_inputs/$arm/config.yaml" \
    --output "$partial_inputs/diagnostics/$arm" || break
done
OMP_NUM_THREADS=1 .venv/bin/python -m unittest experiments.partial_ordering.test_ordering
```
