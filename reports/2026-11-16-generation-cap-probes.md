# Artificial leaf cap and singleton probes

## Scope and prior trace review

The previously reported traces were checked against the saved JSON files and their SHA-256 hashes in `reports/2026-11-16-generation-stopping-traces.md`: 15/15 BFSDC and 14/14 within-community leaf parts exceeded their parent budgets, all 40 unordered bipartite blocks matched, and all eight observed root totals equaled their input budgets. The separate zero-root trace also matches the earlier report. These are four generated graphs per model, not independent training replicates. The original report correctly limits claims about general behavior and MMD impact.

## New artificial probes

Extended `scripts/trace_generation_budgets.py` with diagnostic-only `--leaf-cap` and `--zero-leaf-edges` overrides. The latter temporarily replaces leaf Bernoulli draws with zero inside the predictor wrapper; the former sets the outer leaf cap. Both deliberately alter sampling and do not describe the normal generation distribution. The original model source and checkpoints were not changed.

Ran one CPU graph per model with seed 1234, leaf cap 3 and forced zero leaf edges, using training-seed-1234 BFSDC epoch 400 and permutation-5678 epoch 600, respectively. These checkpoints were originally selected by minimum mean of four validation MMDs over generation seeds 1234–1236 among epochs 400, 600, 800 and 1000. Input configurations and checkpoint hashes are recorded in the trace files. Both use the existing false-connectivity split and inherit the known topology-overlap and historical-provenance limitations. No training or MMD scoring was run.

| Model | Root budget / parent total | Leaf total | Leaf parts at outer cap | Final singleton parts |
|---|---:|---:|---:|---:|
| BFSDC | 23 / 23 | 3 | 3 incomplete of 3 | 3 |
| Within 5678 | 23 / 23 | 5 | 3 incomplete of 3 | 3 |

For all six leaf parts, two sampled steps produced no edges, and the outer loop ended while `is_completed` remained false. Subsequent isolated-node removal retained one node per part; bipartite generation then produced the reported leaf totals. A singleton here means a final leaf community after cleanup, not an independently forced singleton parent graph. The zero-budget singleton root probe in the prior report remains distinct. Stop labels are inferred from traced state; there is no explicit internal stop-reason flag.

Trace outputs are `/private/tmp/higen_cap_probe_20261116/trace.json` and `/private/tmp/higen_cap_probe_within_20261116/trace.json`. These are temporary, not durable archives; the recorded paths, seed, overrides and checkpoint paths allow rerunning, subject to historical environment limitations. The wrapper test and the two existing block-comparison tests are separate from the new end-to-end probes. The wrapper test passed after the change. No assertion establishes distributional equivalence because the intervention intentionally changes it.

This demonstrates that outer-cap exhaustion can return incomplete parts under a forced no-edge scenario; it does not estimate how often this occurs naturally. The earlier short-run root input-versus-parent discrepancy is still unresolved. Further work should inspect natural cap-hit frequency and pre/post-cleanup states across representative seeds, and isolate the earlier discrepancy before choosing a change. Any generator change requires a revised protocol and matched reevaluation; `TODO.md` community-block work remains pending.
