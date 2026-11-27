# Project progress

26 November 2026

## Completed work

- Got HiGen training and evaluation working on macOS and trained a BFSDC baseline on ENZYMES.
- Tested shuffling nodes within communities. On the original split, shuffled models generally achieved better graph-quality scores than the baseline. Removing known overlapping test graph shapes did not reverse the reported comparisons.
- Created a new split that keeps identical graph topologies together, and added checks for preserved graph structure, hierarchy and experiment provenance. The earlier within-community models used the original split, so they are not directly comparable with models trained on the new one.
- Tested community-block, all-level and partial shuffles on the new split. Community-block results were mixed; all-level shuffling improved average scores on all four metrics. The partial-shuffle results were non-monotonic, with the middle tested setting achieving the best average scores.
- Compared HiGen with three-layer and seven-layer GRAN using matched orders and evaluation. With seven-layer GRAN and a shared BFSDC baseline, one metric narrowly favored lower sensitivity for GRAN; the other three were inconclusive. A later exploratory GRAN comparison using a DFS baseline was inconclusive on all four.

## Interpretation and limitations

The local experiments have not reproduced the claim that HiGen is less sensitive to ordering than GRAN. HiGen's scores improved on average under the matched shuffles, but its average absolute score changes were larger than GRAN's. One weak HiGen baseline contributed substantially to some differences; its cause is unknown. Most comparisons use only three independently trained models per setting, and generation repeats do not add independent trained models.

The local data contains 562 graphs, while the paper reports 587. The exact split, random-order procedure, checkpoint selection and some generator settings are not established as identical. The fixed-hierarchy shuffles keep communities together, so they do not reproduce an unrestricted global shuffle. Earlier runs also have incomplete code provenance.

Generation diagnostics found that HiGen can exceed community edge budgets or reach generation limits; their effect on the latest results is unknown. A conditional edge-loss evaluator is available, but it is not a full graph likelihood and must evaluate graphs individually because batching changed its scores.

## Remaining work

- Investigate saved samples and generation behavior on the current split.
- Test training-time within-community augmentation against unaugmented models on unseen orders.
- Add independent training and ordering seeds where feasible, and investigate sensitivity to community size and modularity.
- Use a hierarchy-specific ablation to assess whether the hierarchy itself causes a sensitivity difference. Complete the final report and presentation.

This summary draws on the existing reports and analyses; no experiments were run or rescored for it.
