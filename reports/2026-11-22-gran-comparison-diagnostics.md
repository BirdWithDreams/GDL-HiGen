# Matched HiGen–GRAN preparation and CPU diagnostics — 2026-11-22

The 24-run study is ready for user-controlled launch. This report covers engineering checks. Comparative model quality and the ordering-sensitivity claim await the full matched runs.

## Inputs and provenance

`exp/gran_comparison_inputs_20261122/` includes BFSDC and order seeds 6578–6580, one ordered leaf sequence per graph and a separate HiGen config per arm. All use the topology-grouped ENZYMES split (seed 1234) with 360 training, 89 validation and 113 test graphs. Every arm passed six exact cross-split candidate checks with zero topological duplicates found. Each reordered arm also passed 562 same-ID topology checks against BFSDC. Fixed-hierarchy construction checked weighted leaf and parent structure, community assignments and parent/child links while preserving the original split.

The loader verifies ordered adjacency hashes for all 562 graphs in each arm. Its actual supervised-prefix diagnostic used graph `enz398` and seed 1234. For each of the three permutation seeds, GRAN's triangular input and sampled prefix labels matched the supplied adjacency and the selected prefix positions were identical under both orders. HiGen leaf candidate labels matched the corresponding rows and columns of the shared flat adjacency. The supervised target vectors changed in both systems for all three orderings. See `exp/gran_comparison_diagnostics_20261122/targets/targets.json`.

GRAN was pinned to commit `fc9c04a3f002c55acf892f864c03c6040947bc6b`. The [study README](../experiments/gran_comparison/README.md) identifies the compatibility changes to the model and data files. The study records a source archive, cache hashes, actual loader IDs, runtime environment, checkpoint and sample hashes, and seeds.

## Bounded CPU run

Each model completed one epoch with 360 graph exposures, batch size 8 and a fixed ordering seed of 6578. Both reloaded their epoch-1 checkpoint and generated three nonempty samples using generation seed 1234. Shared simple-graph conversion and the four structural MMD metrics completed on validation and test. All four validation and test audit entries recorded zero ORCA failures. The smoke runs used macOS 27.2.1 arm64, CPU and four Torch threads. Completion receipts and logs are under `exp/gran_comparison_diagnostics_20261122/`. The diagnostic used a single checkpoint and its three generated graphs to exercise the evaluator. No independent-model or generation-replicate variation is estimable from that check.

The full-study preflight passed. The retry regression confirms that an interrupted evaluation reruns from verified training and preserves earlier attempts. The analysis regression confirms that a large improvement in MMD still counts as a large shift when measuring sensitivity.

The analysis command also passed an end-to-end check on a temporary synthetic study with all 24 completion records. It validated the artifact links and hashes, recomputed checkpoint selection, recovered the known paired effect and wrote both the JSON summary and Markdown report. These fixtures provide no evidence about either model's performance.

## Full study and limits

The primary comparison uses four validation checkpoint candidates and the same 112-sample generation budget per replicate, split and score functions for both models. It keeps each model's generation mechanism. GRAN generates a flat adjacency and samples size from the empirical training distribution. HiGen retains its hierarchical generator and documented budget and stopping limits. The experiment compares the two single-order configurations under a controlled perturbation. It does not establish a causal hierarchy effect or benchmark GRAN's multi-order objective.

No long training, full-size sampling or cross-model result analysis was launched for this report. See [the launch commands](../experiments/gran_comparison/README.md) and [section 7 of TODO_NEXT.md](../TODO_NEXT.md#7-matched-higengran-comparison).
