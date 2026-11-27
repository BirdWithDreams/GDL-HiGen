# Checkpoint generation budget and stopping traces — 2026-11-16

## Scope and provenance

Traced four fresh CPU generations from each of the completed false-connectivity BFSDC and within-community permutation-5678 models, both training seed 1234 and generation seed 1234. The selected checkpoints were BFSDC epoch 400 and within-community epoch 600, selected by minimum mean of the four validation MMDs across generation seeds 1234–1236 among epochs 400, 600, 800 and 1000. The existing evaluations and their provenance limitations are in `reports/2026-11-11-paired-ordering.md`. These are two independently trained models, one per ordering; four draws from each do not measure variability across trained models. The models use the existing split and fixed-hierarchy caches, including the known train/test topology overlap. Matched RNG seeds do not guarantee paired random choices after the generation paths diverge. No training or MMD scoring was performed.

Individual step traces, input configuration copies, checkpoint/config SHA-256 hashes and final block comparisons are in:

- `results/trace_budget_20261116_bfsdc/trace.json` (SHA-256 `1a760e21bae68d076489ca8ad45f327e587790262e110e0c09cd8f6da06c0a88`).
- `results/trace_budget_20261116_within/trace.json` (SHA-256 `f79a941c2b1471b1f9273b393f9d6b628a98a92b112cd7be1989bbf9802d9240`).
- `results/trace_budget_20261116_zero/trace.json` (SHA-256 `8cdd36d71e5540f8e1b73db82fd5b94786afeb94c6863bfa2143a8b8072275c2`), a separate artificial zero-root probe using BFSDC epoch 400 and seed 1234.

The tracing wrapper records the original generator's pre/post step weights, sampled row increments, budgets, completion flags, observed stop classification and outer cap; it does not alter the sampling implementation. It also checks final weighted adjacency blocks. It is intentionally restricted to the configured `mix_multinomial+PartBern`, `NumEdges_None`, false-connectivity path. The wrapper's stop classifications infer reasons from the recorded final state and this specific code path; they are not internal reason flags. The generated graphs themselves were not retained. A synthetic wrapper test, two block-comparison tests and Python compilation passed; this does not prove tracing is behavior-neutral for every path or establish pre-sanitization finiteness.

## Observations

| Model | Root budgets | Parent totals | Leaf totals | Leaf parts above parent budget | Unequal bipartite blocks |
|---|---|---|---|---:|---:|
| BFSDC | 23, 39, 26, 51 | 23, 39, 26, 51 | 27, 45, 30, 59 | 15/15 | 0/22 |
| Within-community | 23, 39, 26, 51 | 23, 39, 26, 51 | 26, 44, 29, 56 | 14/14 | 0/18 |

All eight root multinomial parts stopped with remaining budget zero, and assembled parent totals matched their input budgets. Every one of the 29 leaf Bernoulli parts completed after its total exceeded its parent diagonal weight. No part reached the outer cap without completion in these traces. One final row can contribute multiple edges: for example, BFSDC graph 1's first leaf part sampled three edges on its last step. The off-diagonal checks include absent parent pairs. Results confirm the mechanism on these checkpoints, but do not establish an effect size or cause for differences in the earlier MMD comparisons.

The artificial zero-budget probe produced a singleton root-level part with weight zero, then a leaf community with parent budget zero and two edges. The leaf first sampled an empty row and later stopped after sampling a row with two edges. This shows one zero-budget/singleton path, not general singleton behavior or a naturally sampled zero-budget frequency. No naturally sampled zero-budget or singleton leaf community occurred in the eight regular graphs. Isolated nodes are removed after leaf generation, so recorded final node counts can differ from step counts; the trace does not separately capture every removal or a standalone forced singleton leaf case.

Unlike the 2026-11-14 short-run diagnostic, these eight parent totals matched their original inputs. The earlier input/parent discrepancy remains unexplained; its saved traces were not available and these new observations cannot retroactively identify its cause. The earlier short-run diagnostic and the checkpoints differ in training and generation history. The Bernoulli overrun is consistent with the strict `>` condition after a whole row is sampled (`model_higen.py`), while root multinomial generation exhausts remaining weight in the observed cases. Whether strict exceedance is intended and how it affects graph quality remain open.

## Follow-up

Before the planned community-block study in `TODO.md`, investigate the original input/parent discrepancy and explicitly test forced leaf singleton and cap-exhaustion cases, including behavior when no candidate edge exists. Establish the intended budget semantics before changing generation; any change would alter the experiment protocol and requires retaining existing results, updating `protocol.md`, and rerunning both comparison arms. These small traces do not validate arbitrary-order generation or replace broader checkpoint and seed coverage.
