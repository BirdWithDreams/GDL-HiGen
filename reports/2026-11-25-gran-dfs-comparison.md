# Exploratory GRAN DFS baseline comparison — 2026-11-25

This comparison uses the seven-layer GRAN DFS baseline with the existing fixed-hierarchy permutation models and existing HiGen BFSDC baseline. This baseline substitution was proposed after the prior results were inspected. The descriptive bootstrap and 0.005 threshold below were specified for the original shared-baseline study. Interpret them as exploratory here.

| Metric | HiGen mean signed Δ | GRAN mean signed Δ | HiGen mean absolute Δ | GRAN mean absolute Δ | HiGen − GRAN absolute Δ | Descriptive 95% range |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| degree | -0.020327 | +0.002045 | 0.022130 | 0.002045 | +0.020086 | +0.001787 to +0.050025 |
| clustering | -0.008222 | +0.003076 | 0.009701 | 0.003076 | +0.006625 | -0.000742 to +0.019195 |
| orbit | -0.012382 | -0.002442 | 0.019576 | 0.002472 | +0.017104 | +0.003513 to +0.036742 |
| spectral | -0.004651 | +0.006254 | 0.007413 | 0.006254 | +0.001158 | -0.005766 to +0.008340 |

For all four metrics, the descriptive ranges cross the original 0.005 decision margin, so each is inconclusive under that rule. The average absolute change remains larger for HiGen on all four metrics. HiGen's average signed change is an MMD improvement on all four. GRAN's is an improvement for orbit and a deterioration for the other three. This is a generation-quality comparison with three trained models per arm, rather than a graph-likelihood comparison.

The prior shared-BFSDC baseline gave a descriptive orbit range of +0.005088 to +0.027812, narrowly beyond the 0.005 margin. With the DFS baseline, the range is +0.003513 to +0.036742, which crosses the margin. This difference shows that the local classification depends on the chosen GRAN baseline. It does not establish the effect of DFS generally because the baseline was chosen after the original results were observed.

## Baseline scores and variability

The table shows mean test MMD across three independently trained GRAN models. Model SD describes variation across the three model-level means. Generation SD is the average of the three within-model sample SDs across generation seeds.

| Metric | DFS mean ± model SD | DFS mean generation SD | Previous BFSDC mean ± model SD |
| --- | ---: | ---: | ---: |
| Degree | 0.003857 ± 0.000612 | 0.000902 | 0.003565 ± 0.001327 |
| Clustering | 0.022105 ± 0.000257 | 0.000391 | 0.022804 ± 0.000690 |
| Orbit | 0.007640 ± 0.001837 | 0.002424 | 0.009996 ± 0.007553 |
| Spectral | 0.007837 ± 0.001032 | 0.001150 | 0.008390 ± 0.000188 |

The three DFS models select epochs 600, 400 and 600 for training seeds 1234, 1235 and 1236. The nine reused permuted GRAN models and twelve reused HiGen models retain the independently selected checkpoints recorded in the seven-layer report. The mean differences in absolute degree change by training seed are +0.051192, +0.006343 and +0.002722. The first seed contributes most of the average degree difference. Each baseline model is reused across three ordering seeds, so the nine paired cells are not nine independent baselines.

## Inputs, selection and audit

The DFS input and graph mapping manifest is `exp/gran_dfs_inputs_20261125/dfs_manifest.json`. Model configs, checkpoints, generation outputs, results and audits are under `exp/gran_dfs_study_20261125/gran/dfs/seed_<seed>/`. The prior HiGen and permuted GRAN artifacts come from `exp/gran_comparison_study_reuse_20261122/` and `exp/gran_7layer_study_20261124/`. The JSON contains both original BFSDC and new DFS GRAN baseline records. Within the combined models object, the field named bfsdc under GRAN holds the DFS baseline for this follow-up.

Both studies use the 360/89/113 topology-grouped ENZYMES split, split seed 1234, training seeds 1234–1236 and separate generation seeds 1234–1236. The existing permutation order seeds are 6578–6580. DFS uses seven GNN layers, width 128, batch size 8 and 1,000 epochs. Each model selects one checkpoint from epochs 400, 600, 800 and 1000 by minimum mean degree, clustering, orbit and spectral validation MMD over three generation seeds. Each replicate contains 112 generated graphs. The shared evaluator uses gaussian_tv.

All three DFS models and evaluations completed. The analysis verified the archived source, input mapping and graph/split identity, 12 candidate checkpoint hashes, 36 generated-sample hashes, selected epochs and all 45 validation/test audit entries for the DFS arm. All recorded validation generations returned 112 nonempty graphs. The DFS audits record 9,261 successful ORCA calls and zero failures. Seed 1236's first training attempt was interrupted after completing epoch 106, and its second attempt restarted from epoch 1 and completed. No long training, generation or MMD rescoring was performed during this analysis.

## Scope

The three DFS models use the same topology-grouped split, generation seeds, validation checkpoint selection and common MMD evaluator as the existing seven-layer study. See `results/gran_dfs_comparison_20261125/comparison.json` for per-model scores, generation SDs, selected epochs and individual paired shifts. The permutation models keep communities contiguous, while the DFS baseline traverses the whole graph. The paper does not specify its random ordering algorithm or checkpoint rule. This is a local follow-up, with three training seeds, three permutation seeds and reused HiGen models.
