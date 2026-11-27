# False-connectivity generation budget diagnostic

## Scope and provenance

On 2026-11-14, inspected the saved 12 hierarchical samples in `exp/disconnected_prefix_multistep/generated.pickle` (SHA-256 `b529ba6c3fa8f3d23c4663668e4f44839548cf077ea948e548f78944629a36b8`). These came from the prior 16-step, four-training-graph CPU diagnostic, training/permutation seed 1234, using its own short-run checkpoint (`b46e35d1c51231d0ae9b1f7e056c6d735db30980667b1ea0d8b18747b3f3c489`) and `input.yaml` (`68eaf249adc68278c742a404492e7be80e2063800e15548c4425ba1913f7c84e`). See its `report.json` for graph IDs and details. It uses `is_connected_graph: false`, `dist: mix_multinomial+PartBern`, `gen_completion: NumEdges_None`, and two levels. This is an engineering diagnostic, not a validation-selected production checkpoint, MMD quality evaluation, or comparison across independent models; no checkpoint-selection rule or generation replicate variability applies. The split is the existing cache and has the previously documented topology overlap. Historical working-tree provenance is incomplete.

No model training, graph generation or MMD scoring was run for this analysis. `scripts/audit_generation_budgets.py` checks the saved weighted adjacency blocks, with the individual output temporarily at `/private/tmp/higen_budget_audit_20261114.json` (SHA-256 `43440857973fb88b1475491e17f9f561372b575ec610750e16891e047898491c`). This temporary output is not a durable artifact; regenerate it from the saved pickle using the command below with a new output path. Pickle input must be trusted.

## Findings

- The synthetic A–C–B case was rerun: a node with no preceding neighbor has cutset zero and adjusted target zero with connectivity false; with connectivity true the adjusted target is −1. This checks sample construction, not a complete probability distribution.
- All 12 saved samples report every leaf community as completed. In **132 of 132 communities**, the actual within-community edge-weight sum exceeded the corresponding diagonal of the generated parent adjacency. For example, the first community of sample 0 had parent weight 10 and child weight 11; sample 0 had parent total 22 and leaf total 37.
- All **660** unordered parent community pairs, including absent edges, had child bipartite totals equal to the corresponding parent off-diagonal weight. This is limited to the sampled cases.
- The generated parent total and leaf total also differed from the stored input leaf-budget attribute in all 12 samples; first examples `(parent, leaf, input)` were `(22, 37, 23)`, `(38, 61, 39)`, `(25, 38, 26)`. The HG object's `sum_leafedges` is recomputed from the generated leaf, so it cannot by itself verify conservation against the original input budget.

The configured `+PartBern` makes the leaf **community** generator Bernoulli (`model_higen.py:142`), while bipartite generation remains multinomial. With `NumEdges`, the Bernoulli completion condition uses a strict `>` comparison after sampling an entire candidate-edge row (`model_higen.py:813`). Consequently a completed community can exceed its parent weight, potentially by more than one. This behavior is consistent with all observed child overruns and is distinct from the false-connectivity flag itself. The generic maximum-node loop can also terminate without establishing budget equality. The original paper's intended treatment and the effect on trained-model comparisons have not been established; do not infer that MMD results are invalid solely from this diagnostic.

## Verification and open questions

`tests/test_generation_budgets.py` passed two focused synthetic checks for matching blocks, detectable within/between-community mismatches and invalid dimensions. The existing diagnostic records 16 finite losses and gradients and 12 nonempty generated graphs, but those checks do not establish pre-sanitization finiteness or all possible stopping cases. Individual completion flags in these saved graphs do not establish termination for arbitrary random draws, zero budgets, singleton cases, or the full-run checkpoints. No fresh checkpoint or seed variability was evaluated. In particular, the root-level input-versus-parent discrepancy needs a separately instrumented investigation; this report does not assert its cause.

Next, instrument a small number of generation steps with explicit parent budgets, sampled cutsets, stop reasons and node caps; separately inspect the multinomial root and Bernoulli leaf branches, including zero-weight and singleton cases. Compare representative completed BFSDC and within-community checkpoints with matched generation seeds before proposing any change. Any fix to generation changes the experimental protocol: retain old outputs, rerun both arms, and update `protocol.md`. This advances the generation correctness prerequisite in `TODO.md`; it does not implement the planned community-block ablation.

```sh
PYTHONPATH=. .venv/bin/python scripts/audit_generation_budgets.py \
  exp/disconnected_prefix_multistep/generated.pickle \
  --output /private/tmp/higen_budget_audit_new.json
```
