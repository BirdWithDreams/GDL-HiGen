# Fixed-hierarchy permutation-seed comparison

Analyzed 2026-11-13. This extends `2026-11-11-paired-ordering.md` with within-community permutation seeds 5679 and 5680; it does not reproduce the paper's exact random-order experiment.

## Setup and audit

For each permutation seed 5678, 5679 and 5680, three independently trained models use training seeds 1234, 1235 and 1236. The original false-connectivity BFSDC models are reused as paired references. New run records, input configurations and checkpoints are under `exp/within_perm_{5679,5680}/`; caches and mappings are under `exp/within_cache_perm_{5679,5680}/`. Preparation checked 562 graphs per cache, and the reported mapping comparison differed for all 562 graphs for each pair of permutation seeds. The hierarchy and split were retained. New training manifests report completion and zero return codes, logs reach epoch 1000, and all four candidate checkpoints exist. Input configurations differ from the earlier within-community run only in seed and dataset/output paths.

The new evaluation artifacts are `results/within_perm_<permutation>_seed_<training>/`; seed 5678 and BFSDC artifacts are `results/ordering_full_seed_<training>_within/` and `results/ordering_full_seed_<training>_bfsdc/`. Each model uses its own configuration, generation seeds 1234–1236, and independently selects the lowest mean of the four validation MMDs across generation seeds among epochs 400, 600, 800 and 1000. Test scores use the selected checkpoint. Metrics use `gaussian_tv`; lower is better.

All nine within-community audits match the false-connectivity BFSDC reference audit's settings and split fingerprints. Each contains 12 validation and three test entries, each reporting 112 nonempty generated graphs and zero ORCA failures; checked source hashes match current files. The split contains 360 train, 89 validation and 113 test IDs with no overlap by ID. The audit cannot independently prove checkpoint training provenance or exclude duplicated graph content across IDs; fingerprints do not establish graph isomorphism or all attributes, and saved records cannot establish individual generation attempts. Exact historical working-tree provenance is not established.

## Selected-checkpoint results

Each test value is the mean of the three generation replicates for one trained model.

| Permutation | Training seed | Epoch | Degree | Clustering | Orbit | Spectral |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5678 | 1234 | 600 | 0.03864 | 0.02998 | 0.01073 | 0.03160 |
| 5678 | 1235 | 800 | 0.01473 | 0.02756 | 0.01179 | 0.02021 |
| 5678 | 1236 | 800 | 0.03477 | 0.03299 | 0.03517 | 0.02732 |
| 5679 | 1234 | 400 | 0.02346 | 0.02874 | 0.00805 | 0.02558 |
| 5679 | 1235 | 1000 | 0.02751 | 0.03030 | 0.02718 | 0.02673 |
| 5679 | 1236 | 1000 | 0.02807 | 0.03142 | 0.02647 | 0.02180 |
| 5680 | 1234 | 1000 | 0.02268 | 0.03040 | 0.02575 | 0.02201 |
| 5680 | 1235 | 600 | 0.01733 | 0.02557 | 0.00485 | 0.01974 |
| 5680 | 1236 | 400 | 0.02715 | 0.02873 | 0.02338 | 0.02294 |

Means ± sample SD across the three training seeds, after averaging generation replicates within each model:

| Permutation | Degree | Clustering | Orbit | Spectral |
| --- | ---: | ---: | ---: | ---: |
| 5678 | 0.02938 ± 0.01283 | 0.03018 ± 0.00272 | 0.01923 ± 0.01382 | 0.02638 ± 0.00575 |
| 5679 | 0.02635 ± 0.00252 | 0.03015 ± 0.00135 | 0.02057 ± 0.01085 | 0.02470 ± 0.00258 |
| 5680 | 0.02239 ± 0.00491 | 0.02824 ± 0.00245 | 0.01799 ± 0.01145 | 0.02156 ± 0.00165 |

Generation variability is separate from those training-seed SDs. For permutation 5679, generation-replicate sample SDs in metric order degree, clustering, orbit, spectral are: training 1234 (0.00070, 0.00107, 0.00436, 0.00197), 1235 (0.00539, 0.00143, 0.00619, 0.00221), and 1236 (0.00316, 0.00198, 0.00505, 0.00257). For 5680 they are: 1234 (0.00028, 0.00051, 0.00887, 0.00345), 1235 (0.00228, 0.00042, 0.00182, 0.00209), and 1236 (0.00311, 0.00070, 0.00459, 0.00127). The 5678 generation SDs are in the earlier report.

## Paired comparisons and interpretation

Within-community minus the corresponding BFSDC training-seed mean (degree, clustering, orbit, spectral):

| Permutation | Training seed | Degree | Clustering | Orbit | Spectral |
| --- | --- | ---: | ---: | ---: | ---: |
| 5678 | 1234 | +0.00558 | −0.01349 | −0.03631 | −0.00707 |
| 5678 | 1235 | −0.03852 | −0.02115 | −0.03508 | −0.01863 |
| 5678 | 1236 | −0.01842 | −0.00514 | +0.00710 | −0.00135 |
| 5679 | 1234 | −0.00960 | −0.01472 | −0.03900 | −0.01308 |
| 5679 | 1235 | −0.02574 | −0.01841 | −0.01969 | −0.01212 |
| 5679 | 1236 | −0.02511 | −0.00672 | −0.00160 | −0.00687 |
| 5680 | 1234 | −0.01038 | −0.01306 | −0.02129 | −0.01666 |
| 5680 | 1235 | −0.03592 | −0.02313 | −0.04202 | −0.01911 |
| 5680 | 1236 | −0.02604 | −0.00940 | −0.00469 | −0.00574 |

Clustering and spectral favor within-community in all nine comparisons; degree and orbit each have one reversal, both under permutation 5678. The same three BFSDC models are reused, so these are not nine independent baseline training pairs. Means for the three permutations are broadly similar, but individual results and selected epochs vary. Notably 5680/1235 has the lowest orbit MMD (0.00485), while 5678/1236 has the highest (0.03517); neither difference establishes a cause. Validation-selection score trajectories at epochs 400, 600, 800, 1000 are: 5679/1234 (0.02333, 0.04406, 0.04258, 0.02566), 5679/1235 (0.03455, 0.03662, 0.04097, 0.02917), 5679/1236 (0.04842, 0.02841, 0.03088, 0.02737); 5680/1234 (0.03435, 0.03338, 0.02807, 0.02594), 5680/1235 (0.03153, 0.01875, 0.02847, 0.02989), and 5680/1236 (0.02628, 0.02841, 0.02877, 0.03506). They are not uniformly monotonic. The earlier report contains 5678 and BFSDC trajectories.

These results advance TODO items for within-community permutations, matched training seeds and MMD reporting. They do not establish general permutation robustness or that hierarchical decomposition reduces sensitivity relative to GRAN. The older BFSDC baseline used `is_connected_graph: true` and is not the controlled comparator. The supplied dataset has 562 graphs rather than the paper's reported 600; the exact published random-order and checkpoint-selection procedures remain unverified. Leaf-only fixed-hierarchy shuffling is not established as the paper's procedure, and identity draws for non-singleton communities are replaced by rotations.

## Epoch-1000 secondary comparison

The user rescored the six new models' saved graphs at epoch 1000. The per-model test means across generation seeds are:

| Permutation | Training seed | Degree | Clustering | Orbit | Spectral |
| --- | --- | ---: | ---: | ---: | ---: |
| 5679 | 1234 | 0.02594 | 0.02937 | 0.01850 | 0.02471 |
| 5679 | 1235 | 0.02751 | 0.03030 | 0.02718 | 0.02673 |
| 5679 | 1236 | 0.02807 | 0.03142 | 0.02647 | 0.02180 |
| 5680 | 1234 | 0.02268 | 0.03040 | 0.02575 | 0.02201 |
| 5680 | 1235 | 0.02554 | 0.03163 | 0.03996 | 0.02264 |
| 5680 | 1236 | 0.03786 | 0.03283 | 0.03171 | 0.03019 |

After averaging generation replicates within each model, mean ± sample SD across training seeds is:

| Ordering | Degree | Clustering | Orbit | Spectral |
| --- | ---: | ---: | ---: | ---: |
| BFSDC | 0.08614 ± 0.03150 | 0.06277 ± 0.00742 | 0.09488 ± 0.02290 | 0.04330 ± 0.00140 |
| 5678 | 0.03491 ± 0.01518 | 0.03318 ± 0.00385 | 0.03202 ± 0.01507 | 0.03035 ± 0.00777 |
| 5679 | 0.02718 ± 0.00111 | 0.03036 ± 0.00103 | 0.02405 ± 0.00482 | 0.02441 ± 0.00248 |
| 5680 | 0.02869 ± 0.00806 | 0.03162 ± 0.00122 | 0.03247 ± 0.00714 | 0.02495 ± 0.00456 |

All four MMDs are lower than their matched BFSDC model for each of the nine permutation/training-seed pairs. This secondary fixed-epoch pattern is more consistent than the validation-selected comparison, which has two metric reversals. It must not be used to retrospectively select checkpoints. BFSDC seed 1236 has particularly high epoch-1000 degree and orbit MMD; its contribution to the aggregate is visible, but its cause is unknown. See the earlier report for the BFSDC and 5678 per-model fixed-epoch scores.

Generation-seed sample SDs for degree, clustering, orbit and spectral, respectively: 5679/1234 (0.00582, 0.00121, 0.00261, 0.00355), 5679/1235 (0.00539, 0.00143, 0.00619, 0.00221), 5679/1236 (0.00316, 0.00198, 0.00505, 0.00257), 5680/1234 (0.00028, 0.00051, 0.00887, 0.00345), 5680/1235 (0.00449, 0.00152, 0.00762, 0.00464), 5680/1236 (0.00538, 0.00170, 0.00977, 0.00463). These are generation variability, separate from the training-seed SDs.

The six new `epoch_1000_audit.json` files in `results/within_perm_<permutation>_seed_<training>/` each contain three validation and three test entries, with 112 valid nonempty records and zero ORCA failures per entry. Their settings and split fingerprints match their original audits and their checked source hashes match current files. Recalculated validation scores match saved results within 1.56e-15; the previously selected test scores also match when epoch 1000 was selected. Saved-record and checkpoint-provenance limits above still apply.

Next, investigate held-out NLL under controlled orderings and community-block or global permutations, after correctness checks. No training, generation or metric scoring was run for this analysis.
