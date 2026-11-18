# HiGen SBM test evaluation for Piz job 73651

| Setting | Paper or released implementation | This comparison |
| --- | --- | --- |
| Reference graphs | Section 5 gives 200 SBM graphs. Appendix D specifies an 80/20 train/test split, giving 40 test graphs. The released SBM cache also has 40 test entries. | Use the 40 held-out graphs from the Piz BFSDC split, verified by SHA-256 against the local files. The exact Table 1 graph IDs and split seed remain unspecified. |
| Generated graphs | The released SBM YAML sets `num_test_gen: 40` and generation batch size 1. The paper gives no explicit generation count or repeat count for Table 1. | At each checkpoint, take two disjoint, uniformly permuted groups of 40 from its 96 saved single-graph generations. Use the same index groups across checkpoints and retain both scores and their mean. |
| MMD estimator | Section 5 and Appendix E specify TV. The released `compute_mmd` computes squared MMD from all within- and between-sample pairs, including the within-sample diagonals. The Gaussian uses TV distance, with bandwidths 1, 0.1, 30, and 1. | Apply the same statistic and bandwidths to degree, clustering, mean four-node orbit counts, and normalized-Laplacian spectra. Verify numerical agreement against the released distance code on a 40-vs-40 reference draw and a generated draw. |
| Features | Released evaluator uses normalized degree/clustering/spectral histograms and orbit counts averaged over nodes. Clustering uses 100 bins and spectra 200 bins. It strips self-loops for ORCA. | Use the same feature definitions. Check graph counts and graph validity before scoring. |
| Checkpoint selection | The release reports per-metric validation optima. The exact selection rule used for Table 1 remains unspecified. | Freeze latest completed, minimum validation NLL, and minimum validation MMD rank-sum checkpoints before test scoring. Include the R5 prefix in the R9 selection, following the suite protocol. Use a fixed inventory for live runs. |
| Training and generation | Section 5 and Appendices C/D/E describe two-level Louvain, modified BFS, width 128, 8 GraphGPS layers, 20 mixtures, Adam at 0.0005, and a community attention mask. Algorithm 2 describes ancestral sampling. | Score the saved outputs from the frozen Piz suite. The suite protocol and paper audit document the implementation mapping, including local splits, expanded SBM data, regularization, accumulation, and the released sampler's departures from Algorithm 2. |

Sources

- [HiGen, Section 5 and Appendices C, D and E](https://arxiv.org/html/2305.19337)
- [Released SBM configuration](https://github.com/Karami-m/HiGen_main/blob/main/configs/higen_SBM.yaml)
- [Released SBM cache](https://github.com/Karami-m/HiGen_main/blob/main/data/SBM.zip)
- [Released feature extraction](https://github.com/Karami-m/HiGen_main/blob/main/utils/eval_helper.py)
- [Released MMD implementation](https://github.com/Karami-m/HiGen_main/blob/main/utils/dist_helper.py)
- [Local suite protocol](../../SBM_SUITE_PROTOCOL.md) and [paper audit](../../../artifacts/audit/PAPER_CONFIGURATION_AUDIT.md)

The local copy of the released SBM ZIP matched the GitHub blob. After removing self-loops, topology matching confirmed that 30 of its 40 test graphs occur in our original training split, four occur in validation, and six occur in our held-out test split. The evaluation used our held-out split to avoid training overlap. It checked all 40 test files against the Piz file hashes.

The two estimator checks agreed with the released distance code to within 5.4e-15 in raw squared MMD. The snapshot contains 15 run and checkpoint-choice combinations representing 14 distinct checkpoints. The R9 minimum-validation-NLL choice falls in its R5 prefix and shares the R5 result.
