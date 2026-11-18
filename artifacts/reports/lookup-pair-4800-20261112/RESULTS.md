# Matched lookup continuation: 4,800-step results

Both runs resumed their 1,280-step checkpoints with exact model, optimizer and RNG restoration checks. All 56 continuation synchronization checks matched. Same seed1234, fixed endpoint, unchanged data/model/training settings, no checkpoint selection. The continuation used one blas2g GPU slice for both arms; initial training used blas1g.

All scores below are lower-is-better. MMD is multiplied by1,000 and averaged over seeds1234/2345/3456,32 generated graphs each.

| Metric | Original1280 | Corrected1280 | Original4800 | Corrected4800 | Corrected vs original at4800 |
|---|---:|---:|---:|---:|---:|
| Train evaluation NLL | 1.072739 | 1.051657 | 0.995491 | 0.983103 | -1.24% |
| Validation NLL | 1.067281 | 1.059303 | 1.085644 | 1.055429 | -2.78% |
| Coarse validation NLL | 0.159373 | 0.137220 | 0.151178 | 0.093057 | -38.45% |
| Leaf validation NLL | 1.975188 | 1.981386 | 2.020110 | 2.017801 | -0.11% |
| Degree MMD | 20.963086 | 11.769929 | 28.411786 | 20.339726 | -28.41% |
| Clustering MMD | 69.813679 | 69.679545 | 69.015773 | 67.848476 | -1.69% |
| Orbit MMD | 132.089364 | 112.511701 | 125.995665 | 115.975045 | -7.95% |
| Spectral MMD | 10.109394 | 9.972466 | 9.500187 | 8.705743 | -8.36% |

## Validation trajectory

| Step | Original | Corrected | Change |
|---:|---:|---:|---:|
| 1280 | 1.067281 | 1.059303 | -0.75% |
| 1920 | 1.072450 | 1.047554 | -2.32% |
| 2560 | 1.066085 | 1.050793 | -1.43% |
| 3200 | 1.067012 | 1.046870 | -1.89% |
| 3840 | 1.087228 | 1.061791 | -2.34% |
| 4480 | 1.081666 | 1.061390 | -1.87% |
| 4800 | 1.085644 | 1.055429 | -2.78% |

Corrected loss improves on23/32 validation graphs; mean paired delta-0.030216; descriptive graph-bootstrap95% interval[-0.058354,-0.010611]. This conditions on the two trained models and is not training-seed uncertainty.

## Sampling replicates

| Seed | Degree original / corrected | Clustering | Orbit | Spectral |
|---:|---:|---:|---:|---:|
| 1234 | 25.1473 / 19.0230 | 70.4491 / 66.4758 | 121.2874 / 112.8021 | 10.7781 / 9.6340 |
| 2345 | 31.5794 / 23.0867 | 68.7298 / 69.1925 | 141.1578 / 135.2783 | 8.8869 / 6.2210 |
| 3456 | 28.5086 / 18.9095 | 67.8684 / 67.8772 | 115.5418 / 99.8447 | 8.8355 / 10.2622 |

## Generated structure at 4,800 steps

| Mean statistic | Original | Corrected |
|---|---:|---:|
| nodes_mean | 113.750000 | 111.958333 |
| edges_mean | 519.708333 | 518.718750 |
| mean_degree_mean | 8.868197 | 9.084477 |
| clustering_mean | 0.330202 | 0.319876 |
| communities_mean | 3.875000 | 3.645833 |
| within_density_mean | 0.283465 | 0.273740 |
| between_density_mean | 0.004740 | 0.005552 |
| within_budget_error_mean | 11.760417 | 10.770833 |

These are generated-sample summaries, not additional quality scores. Sampling seeds are matched but stochastic generation can consume different numbers of draws as the sampled graph structures diverge.

## Interpretation

The correction consistently improves validation loss at every measured continuation checkpoint. At the fixed endpoint its coarse-level objective is 38.45% lower, while the leaf objective differs by only 0.11%. This is consistent with the faulty graph-level conditioning being concentrated in the coarse heads. Degree and orbit MMD improve for all three sampling seeds; spectral improves for two, clustering for only one. The small mean clustering gain is therefore weaker evidence than the degree/orbit gains.

Longer training is not uniformly beneficial. From 1,280 to 4,800 steps, original validation loss worsens from 1.06728 to 1.08564; corrected loss changes only modestly, from 1.05930 to 1.05543. Both training objectives fall considerably. Corrected degree MMD worsens from 11.7699 to 20.3397, and corrected orbit MMD from 112.5117 to 115.9750, even though clustering and spectral MMD improve. The widening validation advantage partly reflects deterioration of the original arm, rather than a large absolute gain by the corrected arm.

These matched interventions strengthen the evidence that the inherited batching bug harms training in this configuration. They do not show that it alone explains the poor reproduction results, or that correcting it recovers paper-level performance. The continuation suggests that further issues in generalization, objective-to-generation alignment, sampling or protocol may still matter; it does not identify which of those explanations is responsible.

## Tracking verification

- [original](https://wandb.ai/zhuraa-usi-universit-della-svizzera-italiana/higen-reproducibility/runs/8d7d589a): finished, same ID, 84 history rows, nine scalar metrics plus step, 7 nonempty evaluation files confirmed. Saved endpoint values agree with W&B.
- [corrected](https://wandb.ai/zhuraa-usi-universit-della-svizzera-italiana/higen-reproducibility/runs/b87fa696): finished, same ID, 84 history rows, nine scalar metrics plus step, 7 nonempty evaluation files confirmed. Saved endpoint values agree with W&B.

This is one matched training seed and a short continuation. It can show causal sensitivity to the lookup bug in this configuration, but cannot establish recovery of paper scores or quantify the fraction of the entire reproduction gap explained by the bug. No exact paper-reproduction claim is made.
