# Exploratory community-block comparison — 2026-11-19

Study `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/community_block_study_20261117` used fixed hierarchy, split seed 1234, block ordering seed 5678, false connectivity, existing NumEdges_None generator, training and generation seeds 1234–1236, and 1,000 epochs per model. Unfinished models were restarted at epoch 1 with the original seed; completed models were reused. See `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/community_block_study_20261117/resume_history/invocation_0001/state.json` and per-run source, cache and checkpoint provenance. The resume orchestration code changed; model, training and evaluation sources were checked against the original snapshots.

For each model select one checkpoint by minimum average validation MMD over degree, clustering, orbit and spectral metrics and all generation seeds, from epochs 400, 600, 800 and 1000. Metrics use gaussian_tv. Individual `results.json`, samples and `audit.json` are in the evaluation paths in the resume state. Failures and counts are recorded in those audits.

| Arm | Training seed | Selected epoch | Degree | Clustering | Orbit | Spectral |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bfsdc | 1234 | 400 | 0.081536 | 0.057371 | 0.058292 | 0.040784 |
| bfsdc | 1235 | 400 | 0.038822 | 0.033476 | 0.010040 | 0.028509 |
| bfsdc | 1236 | 1000 | 0.031853 | 0.037626 | 0.028732 | 0.029157 |
| block | 1234 | 800 | 0.035554 | 0.039020 | 0.033678 | 0.029760 |
| block | 1235 | 1000 | 0.032574 | 0.041375 | 0.041197 | 0.025355 |
| block | 1236 | 1000 | 0.079909 | 0.053570 | 0.045248 | 0.044841 |

Each row averages generation replicates for one trained model.

| Metric | BFSDC model mean ± SD | Block model mean ± SD | Paired block − BFSDC | Mean generation SD BFSDC / block |
| --- | ---: | ---: | ---: | ---: |
| degree | 0.050737 ± 0.026899 | 0.049345 ± 0.026511 | -0.001392 | 0.002561 / 0.003013 |
| clustering | 0.042825 ± 0.012768 | 0.044655 ± 0.007810 | 0.001831 | 0.001917 / 0.003864 |
| orbit | 0.032355 ± 0.024329 | 0.040041 ± 0.005871 | 0.007687 | 0.004219 / 0.006691 |
| spectral | 0.032816 ± 0.006907 | 0.033319 ± 0.010219 | 0.000502 | 0.001411 / 0.001394 |

Generation replicates are not independently trained models. Three training seeds and one ordering seed limit generalization. The generator remains exploratory, can overshoot budgets or hit caps, and its effect on metrics is unknown. The redesigned split is separate from legacy results. No GRAN comparison or causal mechanism is established. See `TODO_NEXT.md` and the split and block diagnostic reports.
