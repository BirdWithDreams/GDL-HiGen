# Generation stopping semantics review

## Paper and implementation

The paper describes hierarchical weights as sums of child edges and, in Algorithm 2 on page 19, describes multinomial community generation as subtracting each sampled row weight from a parent budget and stopping when the remainder is zero (`HiGen_Hierarchical_Graph.pdf`). Its model description on page 7 distinguishes the HiGen Bernoulli leaf variant from HiGen-m, which uses multinomial distributions at every level. Algorithm 2 does not specify how the Bernoulli variant resolves a sampled binary row that overshoots the remaining budget, nor how to handle a node cap before exhaustion. We cannot infer an exact Bernoulli correction from that algorithm.

The [upstream implementation](https://github.com/Karami-m/HiGen_main/blob/main/model_higen.py) uses the same strict `Adj_uper.sum() > g_aug.all_weight` stop condition for `NumEdges` as local `model_higen.py:813`. The local tracked HEAD contains that same branch. The behavior therefore predates the current local modifications; this comparison does not prove which exact code produced the paper's reported numbers.

## Targeted checks

`tests/test_bernoulli_stopping.py` invokes the actual `Edge_Link_Prediction.get_loss_gen_part` branch with controlled Bernoulli rows, mocked neural outputs and batching. Three tests passed:

- A completed existing weight of one and a zero sampled row with budget one remains incomplete at equality.
- With budget one and an existing weight of one, a two-edge sampled row is retained in full; total weight becomes three and the part completes.
- With budget zero, one previous node and a zero sampled candidate row, the part remains incomplete.

The no-candidate first-node case is skipped by the outer generator for leaf communities, so the third check does not pretend to exercise that branch. The previous `reports/2026-11-16-generation-cap-probes.md` provides an artificial no-edge cap-exhaustion integration probe; `reports/2026-11-16-normal-generation-cap-traces.md` documents three naturally observed incomplete leaf parts at cap and the inferred root cap exhaustion in old short-run samples. These checks characterize the existing behavior rather than validating a complete probability model.

## Decision and follow-up

Do not silently change the baseline. The abstract parent-weight semantics support investigating an exact-budget alternative, but a `>` to `>=` change alone cannot prevent a sampled row from overshooting. Clipping, rejecting, or conditioning a row produces different distributions; zero-budget singleton representation, isolated-node cleanup, and what to do at a node cap also require explicit choices. The available paper and upstream code do not resolve those choices for the Bernoulli variant.

Before implementing a separate candidate, specify its sampling distribution and behavior for each edge case, and test it on hand-computed small graphs. Keep current checkpoints and generation outputs; a candidate changes generation, so update `protocol.md` and evaluate both BFSDC and within-community models using matching settings and seeds. This is a planned intervention, not a correction verified by the paper. No training, generation or MMD scoring was performed during this review. The global, block and augmentation ablations in `TODO.md` remain open.
