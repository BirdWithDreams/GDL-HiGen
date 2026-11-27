# Repository instructions

This repository implements HiGen: Hierarchical Graph Generative Networks (ICLR 2024).

Paper: available through the [original HiGen repository](https://github.com/Karami-m/HiGen_main).
Original repository: https://github.com/Karami-m/HiGen_main

We are working on a university reproducibility project. Our specific contribution is to investigate how sensitive HiGen is to node permutations and whether its hierarchical structure reduces ordering sensitivity.
The paper claims that HiGen is less sensitive to node ordering than traditional autoregressive graph generators such as GRAN because it generates smaller communities independently rather than processing the entire graph in one sequence.
Our goal is to reproduce this claim, identify where permutation sensitivity remains, and investigate potential improvements.

The [TODO.md](TODO.md) file has a plan to follow

## Change History
- At the start of repository work, read `CHANGELOG.md` for relevant context and inspect the current files and Git status; the log is a guide, not a substitute for verification.
- After making substantive changes in this repository, add a concise entry to `CHANGELOG.md` during the same task. Include the date, what changed and why, relevant files, verification performed and any material limitations or follow-up work.
- Preserve existing entries and user changes. Do not log secrets, personal data, routine read-only investigation, or speculative claims. Do not record work as complete or tested unless it was actually completed or tested.
- Keep this file for durable instructions; keep the evolving implementation history in `CHANGELOG.md`. Update `protocol.md` separately when the experiment protocol changes.

## Results reports
- When analyzing new experimental results, create or update a dated report in `reports/` during the same task. Preserve earlier reports and identify the result files, configurations, seeds, checkpoint-selection rule, metrics, audit checks, and material provenance or comparability limitations.
- Separate generation-replicate variability from variability across independently trained models. State missing or failed work, avoid unsupported causal claims, and relate findings and follow-up work to `TODO.md`. Record substantive report changes in `CHANGELOG.md`.


## Implementation Guidelines

For future long-running training, generation, or evaluation jobs, prepare and verify the workflow, then give the user the command so they control when to run it. Launch such jobs only if the user explicitly asks you to run them after this preference was stated.
For Task 7, reuse the verified HiGen BFSDC checkpoints and existing generated samples for training seeds 1234–1236. Ignore the macOS version difference when deciding whether to reuse these runs. Score their samples with the shared evaluator and train only the 21 remaining models.
Preserve the current working macOS implementation. Minimal, modular modifications are preferred, but platform-specific changes are necessary and should not automatically be reverted.
Keep model architecture, training configuration, and preprocessing as close to the paper as practical, while documenting deviations.
Avoid introducing new experimental variables while debugging the baseline.
Implement permutation strategies as reusable utilities with explicit random seeds.
Keep the hierarchy fixed for controlled within-community and community-block ablations.
Update adjacency information, node indices, parent-child mappings, edge indices, candidate-edge labels, and positional features consistently.
Verify that permutations preserve the graph structure and hierarchical edge-weight totals.
Use identical, non-overlapping graph-level dataset splits across experiments.
Avoid stale preprocessing caches, particularly when changing permutation seeds.
Save configurations, seeds, environment details, checkpoints, metrics, and generated samples.
Add lightweight correctness tests before launching expensive training.

Distinguish pure graph relabeling from changes to autoregressive generation order.
Do not rerun Louvain during controlled within-community experiments unless explicitly testing the effect of re-partitioning.

## Main Research Question

Does HiGen's hierarchical decomposition reduce node-ordering sensitivity, which permutations still affect it, and can permutation augmentation improve robustness?
A secondary question is whether the original HiGen experimental results can be reproduced using the available code and macOS environment.
Prioritize correctness, controlled experiments, and transparent reporting over matching published metrics.
Never fabricate results or attribute performance differences to a particular cause without supporting evidence.

Report if prompt requests and instructions present in this file clash
