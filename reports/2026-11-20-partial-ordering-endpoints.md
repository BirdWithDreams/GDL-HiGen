# Exploratory fixed-hierarchy partial-ordering comparison

Input preparation, per-arm configs and mappings, independent topology audit and diagnostics are in `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/partial_ordering_inputs_20261120`. The paired MMD plot is `results/partial_ordering_endpoints_20261120/paired_mmd.png`.

Train, validation and test have the same 360/89/113 topology-grouped split (seed 1234). The fixed endpoint and subset priority seed is 5678. Training and generation each use seeds 1234–1236. Every model uses CPU, false connectivity, 1,000 epochs and the existing exploratory NumEdges_None generator. Each model chooses from epochs 400, 600, 800 and 1000 by minimum mean of degree, clustering, orbit and spectral validation MMD across three generation replicates. Metrics use gaussian_tv.

| Nominal | Moved leaf nodes | Moved parent blocks | Pooled realized strength | Models scored |
| ---: | ---: | ---: | ---: | ---: |
| 0% | 0/11843 | 0/1659 | 0.00% | 3 |
| 25% | 810/11843 | 8/1659 | 6.06% | 0 |
| 50% | 3950/11843 | 381/1659 | 32.08% | 0 |
| 75% | 6688/11843 | 792/1659 | 55.40% | 0 |
| 100% | 10276/11843 | 1381/1659 | 86.34% | 3 |

| Nominal | Metric | Paired Δ mean ± sample SD across trained models | Mean within-model generation SD |
| ---: | --- | ---: | ---: |
| 0% | degree | +0.000000 ± 0.000000 | 0.002561 |
| 0% | clustering | +0.000000 ± 0.000000 | 0.001917 |
| 0% | orbit | +0.000000 ± 0.000000 | 0.004219 |
| 0% | spectral | +0.000000 ± 0.000000 | 0.001411 |
| 100% | degree | -0.023362 ± 0.031092 | 0.001830 |
| 100% | clustering | -0.008432 ± 0.011267 | 0.000858 |
| 100% | orbit | -0.004977 ± 0.010558 | 0.002904 |
| 100% | spectral | -0.005327 ± 0.007355 | 0.002741 |

For each training seed, Δ subtracts the BFSDC model’s mean held-out MMD from the arm model’s mean over the same three generation seeds. Negative values favor the arm. Sample SD describes the three paired training-seed differences. Each model’s generation SD is calculated over its three generation replicates and then averaged across the models in each arm.

| Nominal | Training seed | Selected epoch | Recorded training platform | Provenance and evaluation |
| ---: | ---: | ---: | --- | --- |
| 0% | 1234 | 400 | macOS-26.6.2-arm64-arm-64bit | Training `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/community_block_study_20261117/train_bfsdc/seed_1234`, evaluation `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/community_block_study_20261117/resume_evaluations/bfsdc_1234_0001` |
| 0% | 1235 | 400 | macOS-26.6.2-arm64-arm-64bit | Training `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/community_block_study_20261117/train_bfsdc/seed_1235`, evaluation `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/community_block_study_20261117/resume_evaluations/bfsdc_1235_0001` |
| 0% | 1236 | 1000 | macOS-26.6.2-arm64-arm-64bit | Training `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/community_block_study_20261117/train_bfsdc/seed_1236`, evaluation `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/community_block_study_20261117/resume_evaluations/bfsdc_1236_0001` |
| 100% | 1234 | 400 | macOS-27.2.1-arm64-arm-64bit | Training `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/global_ordering_study_20261117/train_global/seed_1234`, evaluation `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/global_ordering_study_20261117/eval_global_1234` |
| 100% | 1235 | 400 | macOS-27.2.1-arm64-arm-64bit | Training `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/global_ordering_study_20261117/train_global/seed_1235`, evaluation `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/global_ordering_study_20261117/eval_global_1235` |
| 100% | 1236 | 800 | macOS-27.2.1-arm64-arm-64bit | Training `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/global_ordering_study_20261117/train_global/seed_1236`, evaluation `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/global_ordering_study_20261117/eval_global_1236` |

Preparation checked weighted adjacency, community membership and hierarchy links for 562 graphs at all five strengths. The 0% and 100% reconstructions agree with the archived endpoint orders. The independent split audit found 562 same-ID isomorphism matches per intermediate arm and zero cross-split matches. Each intermediate arm passed a one-step CPU diagnostic with changed parent targets, finite loss and gradients, a reloaded checkpoint and one nonempty generated graph.

Evaluation directories contain results, settings/split audits and saved samples. The checks require complete candidate epochs, matching audits, finite MMD, complete graph counts and zero recorded ORCA failures. Training source, configuration, cache, loader order and checkpoint hashes were checked against the archived records. BFSDC and the all-level endpoint were trained under different macOS versions. This is a comparability limitation.

Only the two completed reference arms are plotted. The 25%, 50% and 75% arms have no full-run results, so dose-response shape and monotonicity remain open.

At the 100% endpoint, mean MMD was lower across all four metrics. The degree change ranged from −0.05911 to −0.00261 across training seeds, with seed 1234 contributing the largest drop. Orbit MMD rose by 0.00680 for seed 1235 and fell for the other two. The BFSDC evaluation receipts match all candidate checkpoint hashes. The archived global evaluations identify their checkpoint directories in the successful commands and have no separate evaluation-time checkpoint hash receipt.

One fixed permutation draw, three training seeds and the exploratory generator limit the scope of inference. The design jointly changes leaf and parent orders. The aggregate MMD outcomes do not support effects by community size or modularity, or a comparison to GRAN. No conditional loss was used. See section 6 of TODO_NEXT.md and the original TODO.md for the remaining ablations.
