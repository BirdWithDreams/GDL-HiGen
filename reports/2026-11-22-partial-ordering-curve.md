# Exploratory fixed-hierarchy partial-ordering comparison — 2026-11-22

At **32.08% realized strength** (50% nominal), all three matched training seeds had lower test MMD than their BFSDC counterparts on all four metrics. This arm had the lowest mean for each metric among the five measured arms. The mean curves were non-monotonic. At 55.40% realized strength all four means rose relative to 32.08%, then fell again at 86.34%. At the smallest nonzero strength, mean spectral MMD rose relative to BFSDC even though the other three means fell.

| Nominal strength | Degree | Clustering | Orbit | Spectral |
| ---: | ---: | ---: | ---: | ---: |
| 0% | 0.050737 | 0.042825 | 0.032355 | 0.032816 |
| 25% | 0.029497 | 0.036719 | 0.028384 | 0.036178 |
| 50% | 0.018677 | 0.030373 | 0.014726 | 0.027097 |
| 75% | 0.035987 | 0.035196 | 0.030054 | 0.032454 |
| 100% | 0.027375 | 0.034393 | 0.027377 | 0.027489 |

These absolute test MMDs average the three generation replicates within each model and then average over three trained models per arm.

## Inputs and strength

Input preparation, per-arm configs and mappings, independent topology audit and diagnostics are in `exp/partial_ordering_inputs_20261120/`. Completion receipts for the nine new models are in `exp/partial_ordering_study_20261120/`. The [paired MMD plot](../results/partial_ordering_curve_20261122/paired_mmd.png) and [machine-readable statistics](../results/partial_ordering_curve_20261122/paired_mmd.json) use the same model set.

Train, validation and test have the same 360/89/113 topology-grouped split (seed 1234). The fixed endpoint and subset priority seed is 5678. Training and generation each use seeds 1234–1236. Every model uses CPU, false connectivity, 1,000 epochs and the existing exploratory NumEdges_None generator. Each model chooses from epochs 400, 600, 800 and 1000 by minimum mean of degree, clustering, orbit and spectral validation MMD across three generation replicates. Metrics use gaussian_tv.

| Nominal | Moved leaf nodes | Moved parent blocks | Pooled realized strength | Models scored |
| ---: | ---: | ---: | ---: | ---: |
| 0% | 0/11843 | 0/1659 | 0.00% | 3 |
| 25% | 810/11843 | 8/1659 | 6.06% | 3 |
| 50% | 3950/11843 | 381/1659 | 32.08% | 3 |
| 75% | 6688/11843 | 792/1659 | 55.40% | 3 |
| 100% | 10276/11843 | 1381/1659 | 86.34% | 3 |

Realized strength pools moved local leaf positions and moved parent positions. The nominal 25% arm moved eight of 1,659 eligible training parent positions, so the low-strength result mainly reflects changes inside leaf communities. This curve follows a joint change in both orders and its horizontal axis describes the training cache. The preparation manifest records separate strengths for train, validation and test.

## Paired MMD and variability

| Nominal | Metric | Paired Δ mean ± sample SD across trained models | Mean within-model generation SD |
| ---: | --- | ---: | ---: |
| 0% | degree | +0.000000 ± 0.000000 | 0.002561 |
| 0% | clustering | +0.000000 ± 0.000000 | 0.001917 |
| 0% | orbit | +0.000000 ± 0.000000 | 0.004219 |
| 0% | spectral | +0.000000 ± 0.000000 | 0.001411 |
| 25% | degree | -0.021240 ± 0.015182 | 0.003194 |
| 25% | clustering | -0.006105 ± 0.009756 | 0.001053 |
| 25% | orbit | -0.003970 ± 0.024481 | 0.003009 |
| 25% | spectral | +0.003361 ± 0.003511 | 0.003752 |
| 50% | degree | -0.032060 ± 0.015566 | 0.001216 |
| 50% | clustering | -0.012451 ± 0.009973 | 0.001244 |
| 50% | orbit | -0.017629 ± 0.017160 | 0.004161 |
| 50% | spectral | -0.005719 ± 0.002729 | 0.001763 |
| 75% | degree | -0.014750 ± 0.024900 | 0.001710 |
| 75% | clustering | -0.007629 ± 0.009073 | 0.001294 |
| 75% | orbit | -0.002301 ± 0.002015 | 0.004431 |
| 75% | spectral | -0.000362 ± 0.008286 | 0.002010 |
| 100% | degree | -0.023362 ± 0.031092 | 0.001830 |
| 100% | clustering | -0.008432 ± 0.011267 | 0.000858 |
| 100% | orbit | -0.004977 ± 0.010558 | 0.002904 |
| 100% | spectral | -0.005327 ± 0.007355 | 0.002741 |

For each training seed, Δ subtracts the BFSDC model’s mean held-out MMD from the arm model’s mean over the same three generation seeds. Negative values favor the arm. Sample SD describes the three paired training-seed differences. Each model’s generation SD is calculated over its three generation replicates and then averaged across the models in each arm.

At 50% nominal the model-pair SD exceeded the mean within-model generation SD for every metric. The mean paired spectral change at 75% was −0.00036, while individual differences ran from −0.00532 to +0.00920. The same-macOS comparisons also show the rebound at 75%. The 50% arm beat 75% in all three training pairs for degree and clustering and in two pairs each for orbit and spectral. Against 100%, it beat all three pairs for clustering and orbit and two pairs each for degree and spectral. The mean spectral gap between the two lowest-scoring arms was only 0.00039. These are descriptive rankings for one ordering draw with three training seeds. The study does not establish an optimal strength.

## Checkpoints and audit

| Nominal | Training seed | Selected epoch | Recorded training platform | Provenance and evaluation |
| ---: | ---: | ---: | --- | --- |
| 0% | 1234 | 400 | macOS-26.6.2-arm64-arm-64bit | Training `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/community_block_study_20261117/train_bfsdc/seed_1234`, evaluation `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/community_block_study_20261117/resume_evaluations/bfsdc_1234_0001` |
| 0% | 1235 | 400 | macOS-26.6.2-arm64-arm-64bit | Training `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/community_block_study_20261117/train_bfsdc/seed_1235`, evaluation `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/community_block_study_20261117/resume_evaluations/bfsdc_1235_0001` |
| 0% | 1236 | 1000 | macOS-26.6.2-arm64-arm-64bit | Training `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/community_block_study_20261117/train_bfsdc/seed_1236`, evaluation `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/community_block_study_20261117/resume_evaluations/bfsdc_1236_0001` |
| 25% | 1234 | 600 | macOS-27.2.1-arm64-arm-64bit | Training `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/partial_ordering_study_20261120/p025/seed_1234/train_0001/seed_1234`, evaluation `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/partial_ordering_study_20261120/p025/seed_1234/eval_0001` |
| 25% | 1235 | 600 | macOS-27.2.1-arm64-arm-64bit | Training `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/partial_ordering_study_20261120/p025/seed_1235/train_0002/seed_1235`, evaluation `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/partial_ordering_study_20261120/p025/seed_1235/eval_0001` |
| 25% | 1236 | 600 | macOS-27.2.1-arm64-arm-64bit | Training `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/partial_ordering_study_20261120/p025/seed_1236/train_0001/seed_1236`, evaluation `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/partial_ordering_study_20261120/p025/seed_1236/eval_0001` |
| 50% | 1234 | 800 | macOS-27.2.1-arm64-arm-64bit | Training `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/partial_ordering_study_20261120/p050/seed_1234/train_0001/seed_1234`, evaluation `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/partial_ordering_study_20261120/p050/seed_1234/eval_0001` |
| 50% | 1235 | 600 | macOS-27.2.1-arm64-arm-64bit | Training `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/partial_ordering_study_20261120/p050/seed_1235/train_0001/seed_1235`, evaluation `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/partial_ordering_study_20261120/p050/seed_1235/eval_0001` |
| 50% | 1236 | 1000 | macOS-27.2.1-arm64-arm-64bit | Training `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/partial_ordering_study_20261120/p050/seed_1236/train_0001/seed_1236`, evaluation `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/partial_ordering_study_20261120/p050/seed_1236/eval_0001` |
| 75% | 1234 | 1000 | macOS-27.2.1-arm64-arm-64bit | Training `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/partial_ordering_study_20261120/p075/seed_1234/train_0001/seed_1234`, evaluation `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/partial_ordering_study_20261120/p075/seed_1234/eval_0001` |
| 75% | 1235 | 600 | macOS-27.2.1-arm64-arm-64bit | Training `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/partial_ordering_study_20261120/p075/seed_1235/train_0001/seed_1235`, evaluation `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/partial_ordering_study_20261120/p075/seed_1235/eval_0001` |
| 75% | 1236 | 600 | macOS-27.2.1-arm64-arm-64bit | Training `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/partial_ordering_study_20261120/p075/seed_1236/train_0001/seed_1236`, evaluation `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/partial_ordering_study_20261120/p075/seed_1236/eval_0001` |
| 100% | 1234 | 400 | macOS-27.2.1-arm64-arm-64bit | Training `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/global_ordering_study_20261117/train_global/seed_1234`, evaluation `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/global_ordering_study_20261117/eval_global_1234` |
| 100% | 1235 | 400 | macOS-27.2.1-arm64-arm-64bit | Training `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/global_ordering_study_20261117/train_global/seed_1235`, evaluation `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/global_ordering_study_20261117/eval_global_1235` |
| 100% | 1236 | 800 | macOS-27.2.1-arm64-arm-64bit | Training `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/global_ordering_study_20261117/train_global/seed_1236`, evaluation `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/global_ordering_study_20261117/eval_global_1236` |

Preparation checked weighted adjacency, community membership and hierarchy links for 562 graphs at all five strengths. The 0% and 100% reconstructions agree with the archived endpoint orders. The independent split audit found 562 same-ID isomorphism matches per intermediate arm and zero cross-split matches. Each intermediate arm passed a one-step CPU diagnostic with changed parent targets, finite loss and gradients, a reloaded checkpoint and one nonempty generated graph.

Each evaluation directory contains `results.json`, `audit.json` and saved samples. Across 15 models, the audit verified all 60 candidate checkpoint hashes, 15 source ZIPs and their member hashes, and all recorded runtime config and loader receipts. Per-model input configurations, package inventories, CPU selection and cache inventories match the declared experiment after accounting for the arm, seed and output paths. Ordered graph IDs match across arms within each training seed. The 25% seed-1235 initial attempt was interrupted during epoch 114. The second attempt restarted at epoch 1 and supplied the only checkpoint set scored for that pair. All planned models finished.

The selected epoch was independently recomputed for all models. The 225 audit entries consist of 180 validation generations and 45 test scoring passes over the selected samples. All 180 expected sample files exist. Every entry reported 112 nonempty graphs and zero ORCA failures, with 46,305 recorded ORCA successes. Test means, generation SDs and paired differences were independently recomputed from saved scores. No new models, samples or MMD scores were produced for this report. A full fixed-epoch test comparison would require scoring the saved epoch-1000 samples against test references. The archived runs already contain one matched epoch-1000 pair (seed 1236, 50% versus BFSDC), included above under the primary selection rule.

## Interpretation and limits

BFSDC was trained on macOS 26.6.2, while the four reordered arms used macOS 27.2.1. This leaves the OS version unbalanced in comparisons against BFSDC. The global endpoint evaluation is linked to its checkpoint directory by the archived commands. The BFSDC and intermediate evaluations also have evaluation-time checkpoint hash receipts.

The aggregate MMD results address the partial-permutation and degradation items in [TODO.md](../TODO.md) under the experiment in [section 6 of TODO_NEXT.md](../TODO_NEXT.md). One fixed permutation draw and three training pairs leave community-size and modularity effects untested. The existing generator can overshoot edge budgets or reach node caps, and the scoring audit does not measure those rates. Full graph NLL, claims about GRAN, and replication across independent ordering draws remain open.
