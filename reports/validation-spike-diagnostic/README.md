# Validation-spike diagnostic

Read [REPORT.md](REPORT.md) for findings, controls, limitations and commands.

- [Primary checkpoint comparison](analysis/checkpoint-comparison.md)
- [Targeted step-50 BN/numerical comparison](follow-up-step50/summary.csv)
- [Per-source, per-level component records](results/per-graph-level-components.csv)
- [Exact normalized component contributions](analysis/component-contributions.csv)
- [Numerical events](analysis/numerical-counts.csv)
- [Integrity/restoration verification](analysis/verification.json)
- [Six passing tests](test-output.log)

Scripts are isolated, process-local diagnostics. They never train or generate
graphs. Output directories refuse overwrite. Main and targeted scripts perform
108 and 42 bounded forwards, respectively; the test suite uses three additional
existing-checkpoint forwards. `analyze.py` only postprocesses saved records and
reads optimizer tensors. No historical model, loss, cache or run file is edited.

Do not treat batch-statistics counterfactuals or shadow masked-normalization
scores as historical validation scores. Neither changes the production model.
