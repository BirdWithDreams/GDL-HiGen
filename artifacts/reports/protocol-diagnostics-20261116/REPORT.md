# Saved-output diagnostics: checkpoint selection and cross-community weight

Checked 2026-11-16. Slurm job 75208 on piz (CPU only, 4 cores). It read existing generated-graph archives and
split caches; no model was loaded, nothing was trained or generated, and no W&B run was created.
Script and raw output: `scripts/agent/exp/protocol-diagnostics-20261116/` (`diagnose.py`, `summarize.py`,
`diagnostics.json`); remote copy under `exp/protocol-diagnostics-20261116/`.

All MMD values are the released TV-kernel biased statistic x1000, in the order degree / clustering / orbit /
spectral, 40 generated graphs against 40 test graphs of the disjoint 128/32/40 split.

## 1. Does the released selection rule reach the paper row?

Each checkpoint has a saved pool of 96 generated graphs. Two fixed disjoint 40-graph subsets were drawn
(seed 73651): A is used wherever a rule selects, B is an independent set for rules that do not select on it.

| Row | Degree | Clustering | Orbit | Spectral |
|---|---:|---:|---:|---:|
| Paper HiGen, SBM | 1.90 | 49.80 | 35.20 | 4.60 |
| Real-vs-real floor, mean of 200 train subsets vs test | 3.86 | 49.80 | 41.52 | 6.28 |
| Real-vs-real floor, 2.5th percentile | 1.32 | 48.79 | 29.76 | 4.86 |
| R1 (original lookup), final 96,000, set B | 3.48 | 51.72 | 40.88 | 5.99 |
| R1, single checkpoint by rank-sum on disjoint validation (86,400), set B | 4.86 | 50.77 | 57.13 | 6.39 |
| R1, released rule: per-metric minimum on overlapping validation, 21 checkpoints | 2.24 | 49.39 | 65.51 | 8.24 |
| R1, released evaluator's appended test-minimum row, 21 checkpoints | 2.24 | 49.39 | 42.45 | 7.93 |
| R1, test minimum over 420 resampled candidates | 1.67 | 49.24 | 38.44 | 5.62 |
| Corrected lookup, final 96,000, set B | 9.10 | 52.51 | 74.74 | 7.84 |
| Corrected lookup, single checkpoint (32,000), set B | 4.38 | 50.46 | 50.09 | 8.25 |
| Corrected lookup, released rule, 30 checkpoints | 4.42 | 51.60 | 56.08 | 6.54 |
| Corrected lookup, test minimum over 600 resampled candidates | 2.00 | 50.09 | 36.44 | 3.79 |

"Overlapping validation" is the first 40 training graphs, mirroring the released runner. "Resampled
candidates" are 20 random 40-subsets of each checkpoint's pool; they overlap, so they only approximate having
many independent snapshots.

Findings:

- R1's final checkpoint is at the real-vs-real floor on an independent sample. The paper row lies between the
  floor's mean and its 2.5th percentile on every metric except spectral, which is just below that percentile.
- The released per-metric rule lowers degree and clustering to about paper level, but its validation choice
  does not transfer to test for orbit and spectral.
- Paper-level orbit and spectral values appear only as test-side minima over many candidates.
- The earlier 96,000-step R1 score (3.44 / 51.67 / 50.02 / 7.48) and this set-B score differ by 9 orbit
  points with the same model, so sampling variation alone is of that size.

This supports "selection and sampling variation are large enough to cover the gap" but does not show that the
released validation rule by itself reproduces the paper row. Limits: 21-30 checkpoints rather than 500, one
training seed, our split rather than the authors'.

## 2. Where do the missing cross-community edges go?

Means per graph; generated rows use the final checkpoint's 96 graphs.

| Quantity | Train | Test | R1 | Corrected | R2 (weight decay) | R5 (1,280 graphs) |
|---|---:|---:|---:|---:|---:|---:|
| Communities | 3.51 | 3.58 | 3.67 | 3.46 | 3.27 | 3.25 |
| Coarse self weight | 480.0 | 452.0 | 494.2 | 485.0 | 500.5 | 457.9 |
| Coarse cross weight | 29.08 | 29.35 | 26.09 | 22.91 | 19.73 | 17.20 |
| Cross weight per linked pair | 6.29 | 7.10 | 5.04 | 4.51 | 4.21 | 4.14 |
| Leaf cross edges | 29.08 | 29.35 | 26.09 | 22.89 | 19.73 | 17.20 |
| Leaf within edges minus coarse self weight | 0 | 0 | +10.17 | +8.83 | +7.87 | +7.12 |
| Leaf nodes | 104.5 | 102.4 | 110.9 | 113.4 | 102.7 | 116.2 |
| Between-community density | 0.0109 | 0.0126 | 0.0070 | 0.0062 | 0.0044 | 0.0034 |

Findings:

- Leaf cross edges equal the coarse cross weight in every run, so the bipartite stage conserves its budget.
  The deficit is created at the coarse level, which assigns 10% (R1) to 41% (R5) too little cross weight.
- The Bernoulli leaf stage adds 7-10 edges per graph beyond the budget and, in three of four runs, 6-11%
  more nodes. Both lower the between-community density further.
- The regularised and larger-data runs have the larger cross-weight deficit, matching their worse degree and
  orbit scores.

The cause of the coarse deficit is not isolated here. Candidates are the argmax mixture choice, the binomial
mode, and the self-loop binomial in the level-0 heads; the fidelity-flag experiment
(`docs/fidelity-flags-20261116/PROTOCOL.md`) tests the sampler part.
