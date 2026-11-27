# Paired BFSDC and within-community ordering results

Analyzed 2026-11-11. This is a local controlled ordering comparison, not a reproduction of the paper's exact random-order experiment.

## Setup and provenance

Six 1,000-epoch CPU runs pair BFSDC with fixed-hierarchy leaf-community permutations using training seeds 1234, 1235 and 1236. The permutation seed is 5678 for all three pairs. Both orderings use `is_connected_graph: false`; within each pair, input configurations differ only in the dataset path. Across pairs the training seed and output path also differ. The recorded cache preparations and runs completed with return code zero, logs reach epoch 1000, and checkpoints exist for all four selection candidates.

Run records, configurations, logs and checkpoints are under `exp/ordering_full_seed_{1234,1235,1236}/`. Evaluation inputs, results and audits are under `results/ordering_full_seed_<training-seed>_bfsdc/` and `results/ordering_full_seed_<training-seed>_within/`. Each evaluation input matches its run configuration except for the evaluation output path.

Following `protocol.md`, each model's checkpoint was selected independently from epochs 400, 600, 800 and 1000 by the lowest mean of degree, clustering, orbit and spectral validation MMD across generation seeds 1234, 1235 and 1236. The selected checkpoint's saved graphs were scored against test graphs using the Gaussian total-variation kernel. Lower MMD is better. Test results were not used for selection.

## Selected-checkpoint test results

Each entry is the mean over three generation seeds for one trained model.

| Training seed | Ordering | Selected epoch | Degree | Clustering | Orbit | Spectral |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1234 | BFSDC | 400 | 0.03306 | 0.04346 | 0.04704 | 0.03867 |
| 1234 | Within-community | 600 | 0.03864 | 0.02998 | 0.01073 | 0.03160 |
| 1235 | BFSDC | 800 | 0.05325 | 0.04871 | 0.04687 | 0.03884 |
| 1235 | Within-community | 800 | 0.01473 | 0.02756 | 0.01179 | 0.02021 |
| 1236 | BFSDC | 600 | 0.05319 | 0.03814 | 0.02807 | 0.02867 |
| 1236 | Within-community | 800 | 0.03477 | 0.03299 | 0.03517 | 0.02732 |

After averaging generation replicates within each model, the mean ± sample standard deviation across the three training seeds is:

| Ordering | Degree | Clustering | Orbit | Spectral |
| --- | ---: | ---: | ---: | ---: |
| BFSDC | 0.04650 ± 0.01164 | 0.04343 ± 0.00529 | 0.04066 ± 0.01090 | 0.03539 ± 0.00582 |
| Within-community | 0.02938 ± 0.01283 | 0.03018 ± 0.00272 | 0.01923 ± 0.01382 | 0.02638 ± 0.00575 |

Generation variability is distinct from the training-seed variability above. The sample standard deviations across the three generation replicates for each selected model are:

| Training seed | Ordering | Degree | Clustering | Orbit | Spectral |
| --- | --- | ---: | ---: | ---: | ---: |
| 1234 | BFSDC | 0.00396 | 0.00294 | 0.00576 | 0.00401 |
| 1234 | Within-community | 0.00553 | 0.00150 | 0.00547 | 0.00418 |
| 1235 | BFSDC | 0.00440 | 0.00404 | 0.01359 | 0.00138 |
| 1235 | Within-community | 0.00028 | 0.00089 | 0.00613 | 0.00060 |
| 1236 | BFSDC | 0.00234 | 0.00427 | 0.01310 | 0.00102 |
| 1236 | Within-community | 0.00413 | 0.00272 | 0.00835 | 0.00142 |

## Paired differences and trajectories

Within-community minus BFSDC, using each model's generation mean:

| Training seed | Degree | Clustering | Orbit | Spectral |
| --- | ---: | ---: | ---: | ---: |
| 1234 | +0.00558 | −0.01348 | −0.03631 | −0.00707 |
| 1235 | −0.03852 | −0.02115 | −0.03508 | −0.01863 |
| 1236 | −0.01842 | −0.00514 | +0.00710 | −0.00135 |

Within-community has lower clustering and spectral MMD for all three pairs, though the spectral difference for 1236 is small. Degree reverses direction for 1234 and orbit for 1236. The 1235 within-community degree MMD is unusually low relative to the other two such models; no cause is established.

Mean validation-selection scores at epochs 400, 600, 800 and 1000, respectively (selected value in bold):

| Training seed | BFSDC | Within-community |
| --- | --- | --- |
| 1234 | **0.03983**, 0.04599, 0.04631, 0.05712 | 0.03553, **0.02913**, 0.03905, 0.03218 |
| 1235 | 0.04822, 0.08422, **0.04725**, 0.07076 | 0.03212, 0.03161, **0.01979**, 0.02455 |
| 1236 | 0.07118, **0.03702**, 0.05348, 0.08853 | 0.03902, 0.03353, **0.03292**, 0.04424 |

Trajectories are non-monotonic and the BFSDC scores for 1235 and 1236 fluctuate substantially. The saved `results.json` files report test scores only for the selected epoch; the fixed-epoch comparison below was calculated separately from saved graphs.

## Fixed epoch 1000 secondary comparison

The saved epoch-1000 graphs were rescored without generation. Each value is the mean across the three generation seeds. Per-seed scores and audit details are in `results/ordering_full_seed_<training-seed>_<ordering>/epoch_1000_audit.json`.

| Training seed | Ordering | Degree | Clustering | Orbit | Spectral |
| --- | --- | ---: | ---: | ---: | ---: |
| 1234 | BFSDC | 0.05683 | 0.05492 | 0.07483 | 0.04245 |
| 1234 | Within-community | 0.03579 | 0.03248 | 0.02127 | 0.03045 |
| 1235 | BFSDC | 0.08214 | 0.06373 | 0.08997 | 0.04492 |
| 1235 | Within-community | 0.01930 | 0.02973 | 0.02555 | 0.02253 |
| 1236 | BFSDC | 0.11945 | 0.06966 | 0.11983 | 0.04253 |
| 1236 | Within-community | 0.04963 | 0.03733 | 0.04924 | 0.03807 |

After averaging generation replicates within each model, mean ± sample SD across training seeds:

| Ordering | Degree | Clustering | Orbit | Spectral |
| --- | ---: | ---: | ---: | ---: |
| BFSDC | 0.08614 ± 0.03150 | 0.06277 ± 0.00742 | 0.09488 ± 0.02290 | 0.04330 ± 0.00140 |
| Within-community | 0.03491 ± 0.01518 | 0.03318 ± 0.00385 | 0.03202 ± 0.01507 | 0.03035 ± 0.00777 |

Within-community minus BFSDC is respectively −0.02104, −0.02244, −0.05356 and −0.01200 for seed 1234; −0.06284, −0.03401, −0.06442 and −0.02239 for 1235; and −0.06983, −0.03233, −0.07059 and −0.00445 for 1236 (degree, clustering, orbit, spectral). Thus all four favor within-community in all three fixed-epoch pairs, unlike the selected-checkpoint degree and orbit comparisons. BFSDC seed 1236 has notably high degree and orbit MMD at epoch 1000; the cause is unknown. These are secondary test comparisons and must not be used retrospectively to choose a checkpoint.

Generation-seed sample SDs at epoch 1000 for degree, clustering, orbit and spectral, respectively, are: BFSDC 1234: 0.00306, 0.00375, 0.00358, 0.00077; within 1234: 0.00388, 0.00210, 0.00786, 0.00018; BFSDC 1235: 0.00213, 0.00434, 0.00177, 0.00276; within 1235: 0.00045, 0.00163, 0.00529, 0.00197; BFSDC 1236: 0.00510, 0.00979, 0.01152, 0.00382; within 1236: 0.00378, 0.00245, 0.00600, 0.00451. These describe generation variability, not training uncertainty.

Each of the six new audits has three validation and three test entries, all with 112 valid nonempty records and zero ORCA failures. Settings and split match the corresponding original audits; recalculated validation scores differ from the saved values by at most 1.56e-15. The provenance and saved-record limitations below still apply.

## Audits and limitations

All six audits have identical checked evaluation settings and split fingerprints, including `is_connected_graph: false`. The split audit records 360 train, 89 validation and 113 test graph IDs with no overlap by ID. Each audit has 12 validation entries and three selected-checkpoint test entries; each records 112 valid nonempty generated graphs and zero ORCA failures. Recorded checked-source hashes match the files observed during analysis. These audits cannot independently establish checkpoint training provenance, exclude duplicate graph content under different IDs, prove graph isomorphism or establish equality of all attributes; serialized counts cannot establish individual generation attempts before serialization.

The older BFSDC baseline used `is_connected_graph: true` and is a separate reference, not a controlled ordering comparison. Its provisional seed-1234 model selected epoch 800 and had mean test MMDs 0.03088 degree, 0.04335 clustering, 0.03002 orbit and 0.03313 spectral. The supplied dataset contains 562 graphs rather than the paper's reported 600; the paper's exact split, checkpoint-selection procedure and random-order implementation are not established. This experiment permutes nodes within fixed leaf communities, retains the hierarchy, and is not established as the paper's exact procedure. Non-singleton identity draws are replaced by rotations, so the permutation distribution is not uniform over nonidentity permutations. One permutation seed and three training seeds do not establish general robustness or demonstrate that hierarchy reduces sensitivity relative to GRAN.

## Next work

The paired MMD evaluation and across-training-seed summary advance the corresponding `TODO.md` items for this specific false-connectivity experiment. Consider additional fixed permutation seeds to test sensitivity to the particular shuffle, retaining the split and hierarchy. Held-out NLL requires a verified evaluation and normalization procedure; global, community-block and partial permutations, augmentation, community-size analysis and a GRAN comparison remain open. No training or generation was performed to prepare this report.
