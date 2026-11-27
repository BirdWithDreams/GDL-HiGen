# Exploratory global-order comparison — 2026-11-20

BFSDC reference `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/community_block_study_20261117` and fixed-hierarchy all-level ordering seed 5678 `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/global_ordering_study_20261117` use the topology-grouped split seed 1234, false connectivity, existing exploratory NumEdges_None generator, training seeds 1234–1236, 1,000 epochs, checkpoint candidates 400/600/800/1000, and generation seeds 1234–1236. Each model uses the minimum average of four validation MMDs across generation seeds for checkpoint selection. Structural MMD uses gaussian_tv. Evaluation checks matching settings and split audit, graph counts, ORCA failures and finite scores; inspect each saved audit and sample for details.

| Arm | Training seed | Selected epoch | Degree | Clustering | Orbit | Spectral |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bfsdc | 1234 | 400 | 0.081536 | 0.057371 | 0.058292 | 0.040784 |
| bfsdc | 1235 | 400 | 0.038822 | 0.033476 | 0.010040 | 0.028509 |
| bfsdc | 1236 | 1000 | 0.031853 | 0.037626 | 0.028732 | 0.029157 |
| global | 1234 | 400 | 0.022425 | 0.035932 | 0.044688 | 0.027064 |
| global | 1235 | 400 | 0.030460 | 0.031767 | 0.016837 | 0.028505 |
| global | 1236 | 800 | 0.029240 | 0.035480 | 0.020607 | 0.026898 |

Each value averages three generation replicates from one trained model.

| Metric | BFSDC model mean ± SD | Global model mean ± SD | Mean paired global − BFSDC | Mean generation SD, BFSDC / global |
| --- | ---: | ---: | ---: | ---: |
| degree | 0.050737 ± 0.026899 | 0.027375 ± 0.004330 | -0.023362 | 0.002561 / 0.001830 |
| clustering | 0.042825 ± 0.012768 | 0.034393 ± 0.002285 | -0.008432 | 0.001917 / 0.000858 |
| orbit | 0.032355 ± 0.024329 | 0.027377 ± 0.015110 | -0.004977 | 0.004219 / 0.002904 |
| spectral | 0.032816 ± 0.006907 | 0.027489 ± 0.000884 | -0.005327 | 0.001411 / 0.002741 |

Table 12 reports HiGen random-order ENZYMES degree, clustering, orbit and spectral values 0.00331, 0.0234, 0.00206 and 0.00910. These published values are descriptive, not a matched comparison: the paper does not specify the randomization algorithm or fixed-hierarchy policy, and dataset, split, generator and checkpoint procedures are not established as identical. The local study uses one fixed permutation seed and three independently trained models; matching generation seeds does not ensure paired draws. It does not measure GRAN or establish causal mechanisms. The legacy split and prior results remain separate. See `TODO_NEXT.md` and the global-ordering diagnostic report for remaining limitations.
