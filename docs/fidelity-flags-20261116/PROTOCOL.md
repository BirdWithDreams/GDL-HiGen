# Fidelity-flag check, SBM, 2026-11-16

Purpose: measure whether the flagged paper-fidelity corrections (see `docs/paper-fidelity-flags.md`) change
results, and report every result under two checkpoint-selection protocols. This is a small controlled
check with one training seed, not a paper reproduction.

## Paper mapping

Source: HiGen (ICLR 2024) section 3, Algorithm 1/2, Appendix B.4, C.1, C.3, D; compared with the code in the
audit of 2026-11-16. Settings are the paper-mapped SBM configuration already used for the lookup-pair runs
(`configs/paper_candidate_SBM_higen.yaml`): Bernoulli leaf (HiGen row), width 128, 8 GPS layers, 20 mixtures,
Adam 5e-4, no weight decay, BFSDC two-level Louvain caches, masked bipartite attention, physical batch 2,
seed 1234, disjoint 128/32/40 split from `data/scaling-v1/small`. Batch 2 and the 4,800-update budget are our
choices, not paper values.

## Arms (training)

| Arm | `fix_parent_lookup` | `fix_loss_reduction` |
|---|---|---|
| `released` | off | off |
| `fixed` | on | on |

Both arms start from the same initial weights, data order and RNG stream; equality is checked at every
64-update barrier. Each arm is one W&B training run in group `sbm-fidelity-flags-seed1234-20261116`;
evaluations attach to it.

## Generation variants (same trained weights, no retraining)

| Variant | `fix_gen_prefix_block` | `leaf_stop_inclusive` | `gen_sampler` |
|---|---|---|---|
| `released` | off | off | released (argmax component, binomial mode, best-of-N multinomial) |
| `block` | on | off | released |
| `stop` | off | on | released |
| `ancestral` | off | off | ancestral (Algorithm 2 draws) |
| `all` | on | on | ancestral |

Evaluated at 1,200 / 2,400 / 3,600 / 4,800 updates: 3 sampling seeds (1234, 2345, 3456) x 40 generated
graphs, TV-kernel biased MMD (released statistic) for degree, clustering, orbit, spectral.

## Reference sets and selection protocols

- `overlap_validation`: the first 40 training graphs. This mirrors the released runner, whose validation set
  is a prefix of the training set.
- `validation`: the 32 disjoint validation graphs.
- `test`: the 40 held-out test graphs. Never used for selection.

| Protocol | Rule | Status |
|---|---|---|
| `released` | For each metric separately, the checkpoint with the lowest `overlap_validation` value; report that metric's test value there | Mirrors the released evaluator; optimistic tuning rule |
| `single` | One checkpoint for all metrics: lowest rank-sum over the four metrics on disjoint `validation`; report all its test values | Trustworthy rule |
| `final` | Last checkpoint | Reference |

With four checkpoints the `released` rule has far fewer candidates than the 500 snapshots of the released
configuration, so its optimism is understated here; the saved-output diagnostic in
`artifacts/reports/protocol-diagnostics-20261116/` covers 21-30 checkpoints.

## Limits

One training seed; three sampling seeds are not training replications. 4,800 updates is early training
(earlier runs kept improving on generation metrics well beyond it). Differences smaller than the spread
across sampling seeds should not be read as effects.
