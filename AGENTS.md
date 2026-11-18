# Paper-based experiments

Before preparing, modifying, launching, or describing an experiment intended to reproduce a paper, read the relevant sections and appendices of the paper and compare its stated experimental protocol with the actual configuration, data preprocessing, model implementation, training, sampling, and evaluation code. Do not assume the authors' default configurations match the paper. Record the source and implementation mapping for each material setting, identify unreported or ambiguous choices and any departures, and verify the effective configuration before a run. Do not call a result an exact reproduction unless the relevant settings and data have been verified; distinguish smoke tests and exploratory runs from paper-matched experiments. Preserve existing results and checkpoints when correcting configurations.

# W&B tracking

- Log real training/experiment runs to W&B. Keep smoke checks local by default, even when the environment enables online W&B. If an online logging probe is necessary, remove its temporary run after verification.
- Do not create separate W&B runs for validation, checkpoint evaluation, or retrospective analysis. Attach evaluation metrics to the corresponding training run, or save the analysis locally.

# Experiment scheduling

- Run all experiments in a comparison or requested batch under one Slurm job, including their evaluations. Use parallel workers or sequential phases within that allocation instead of separate job submissions. Keep distinct W&B training runs for the experimental conditions.

# Agent-created scripts

- Save scripts created by an agent without an explicit user request for that script under `scripts/agent/`. Organize them by purpose or experiment, and account for their location when resolving project paths and imports. User-requested scripts may be placed where the user specifies.

# Reports, audits, and documentation

- Store Markdown and HTML reports under `artifacts/reports/`, audits under `artifacts/audit/`, and documentation, plans, and protocols under `docs/`. Organize files by experiment when appropriate, and maintain links and references when relocating them. Keep `AGENTS.md` in its required instruction-discovery location.
