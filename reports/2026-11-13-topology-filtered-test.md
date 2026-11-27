# Test topology-overlap sensitivity analysis

Analyzed 2026-11-13 after the user ran the saved-sample rescoring command. This is a secondary analysis of previously selected checkpoints, not a new split, training run or checkpoint-selection procedure.

## Setup and artifacts

The original split contains 360 training, 89 validation and 113 test graph IDs. Three test graphs have topologies isomorphic to training graphs: `enz140`/`enz411`, `enz223`/`enz457`, and `enz412`/`enz406` (test/training). The rescoring excludes only test IDs `enz140`, `enz223`, `enz412`, leaving 110 reference graphs. Training and validation membership, checkpoints and saved generated graphs were retained.

Twelve model outputs are stored as `test_topology_filtered.json` in:

- `results/ordering_full_seed_<training>_bfsdc/` for BFSDC;
- `results/ordering_full_seed_<training>_within/` for permutation seed 5678;
- `results/within_perm_<permutation>_seed_<training>/` for permutation seeds 5679 and 5680.

Each ordering uses training seeds 1234, 1235, 1236. Each trained model has three generation replicates, also numbered 1234, 1235, 1236; these are separate seed roles. The same three BFSDC models are reused for every permutation comparison. Run configurations are the `input_config.yaml` files in those result directories. Both arms use false connectivity and the fixed hierarchy. Structural MMD uses `gaussian_tv`, with parameters and source hashes recorded in each output.

The checkpoint rule remains the original minimum mean of degree, clustering, orbit and spectral validation MMD, averaged across generation replicates, among epochs 400, 600, 800 and 1000. No filtered test result was used to choose a checkpoint. This analysis covers selected checkpoints only; the earlier fixed-epoch-1000 secondary comparisons were not rescored here.

## Verification

All 12 output files were checked against their original `results.json` and `audit.json`:

- Identical excluded IDs and 110 test references; identical checked evaluation settings and original split fingerprints across models.
- Unchanged selected epochs and selection description; original per-generation scores exactly match the saved original test scores.
- Generation seeds 1234–1236 present once per model; 112 returned nonempty graphs and no empty/missing leaves per replicate.
- Each replicate records 222 successful ORCA calls (110 references plus 112 generated), zero failures and finite MMD values.
- Recorded checked-source hashes match current files.

A separate inspection loaded the base cached graphs, removed the three test IDs, and confirmed counts of 360/89/110. Candidate cross-split matches were grouped by node/edge counts and Weisfeiler–Lehman hash, then checked with exact NetworkX isomorphism. No remaining cross-split topology matches were found among train, validation and filtered test graphs. This check ignores node/edge attributes, consistently with the topology-only overlap question.

The analyst did not rerun training, generation or MMD scoring. Counts and scoring success are checks of the user's recorded rescoring outputs; they do not prove individual generation attempts or historical checkpoint provenance. See the earlier [project audit](PROJECT_AUDIT.md) and [permutation report](2026-11-13-permutation-seeds.md) for those limitations.

## Aggregate results

Lower MMD is better. Values are mean ± sample SD across three independently trained models, after averaging the three generation replicates within each model. This SD describes training variability, not generation variability.

| Ordering | Degree | Clustering | Orbit | Spectral |
|---|---:|---:|---:|---:|
| BFSDC | 0.04617 ± 0.01160 | 0.04384 ± 0.00529 | 0.03986 ± 0.01081 | 0.03536 ± 0.00574 |
| Within 5678 | 0.02914 ± 0.01280 | 0.03063 ± 0.00274 | 0.01881 ± 0.01364 | 0.02647 ± 0.00575 |
| Within 5679 | 0.02611 ± 0.00252 | 0.03063 ± 0.00133 | 0.02015 ± 0.01069 | 0.02477 ± 0.00257 |
| Within 5680 | 0.02219 ± 0.00489 | 0.02865 ± 0.00247 | 0.01760 ± 0.01129 | 0.02159 ± 0.00169 |

Filtered minus original group mean:

| Ordering | Degree | Clustering | Orbit | Spectral |
|---|---:|---:|---:|---:|
| BFSDC | −0.00032748 | +0.00040627 | −0.00079609 | −0.00002933 |
| Within 5678 | −0.00023562 | +0.00045930 | −0.00042609 | +0.00009182 |
| Within 5679 | −0.00024098 | +0.00048232 | −0.00041659 | +0.00006901 |
| Within 5680 | −0.00019490 | +0.00041616 | −0.00038791 | +0.00003257 |

The maximum absolute change in any individual trained model's generation-averaged metric is 0.00086972 (BFSDC training seed 1235, orbit). The small changes have mixed signs across metrics; they do not establish that overlap uniformly improved the original scores.

## Paired comparisons

Filtered within-community minus filtered BFSDC, matched by training seed:

| Permutation | Training seed | Degree | Clustering | Orbit | Spectral |
|---|---|---:|---:|---:|---:|
| 5678 | 1234 | +0.00560 | −0.01353 | −0.03577 | −0.00677 |
| 5678 | 1235 | −0.03837 | −0.02107 | −0.03457 | −0.01855 |
| 5678 | 1236 | −0.01831 | −0.00502 | +0.00716 | −0.00136 |
| 5679 | 1234 | −0.00957 | −0.01471 | −0.03840 | −0.01279 |
| 5679 | 1235 | −0.02560 | −0.01830 | −0.01933 | −0.01211 |
| 5679 | 1236 | −0.02503 | −0.00661 | −0.00141 | −0.00687 |
| 5680 | 1234 | −0.01024 | −0.01310 | −0.02096 | −0.01647 |
| 5680 | 1235 | −0.03576 | −0.02310 | −0.04136 | −0.01914 |
| 5680 | 1236 | −0.02593 | −0.00936 | −0.00446 | −0.00572 |

None of these 36 metric differences changes sign relative to the original 113-reference evaluation. Clustering and spectral favor within-community in all nine pairs; degree and orbit each favor it in eight of nine. The two exceptions remain degree for 5678/1234 and orbit for 5678/1236. These are nine comparisons against three reused baseline models, not nine independent baseline pairs.

## Generation variability

Sample SD across the three generation replicates for each trained model, in metric order degree, clustering, orbit, spectral. These SDs must not be treated as independent-training uncertainty.

| Ordering | Training seed | Selected epoch | Generation SDs (degree, clustering, orbit, spectral) |
|---|---|---:|---|
| BFSDC | 1234 | 400 | 0.003970, 0.002917, 0.005702, 0.003971 |
| BFSDC | 1235 | 800 | 0.004398, 0.004007, 0.013471, 0.001325 |
| BFSDC | 1236 | 600 | 0.002305, 0.004261, 0.012889, 0.000991 |
| Within 5678 | 1234 | 600 | 0.005513, 0.001507, 0.005381, 0.004111 |
| Within 5678 | 1235 | 800 | 0.000270, 0.000877, 0.006008, 0.000614 |
| Within 5678 | 1236 | 800 | 0.004161, 0.002782, 0.008239, 0.001381 |
| Within 5679 | 1234 | 400 | 0.000697, 0.001057, 0.004290, 0.002075 |
| Within 5679 | 1235 | 1000 | 0.005403, 0.001463, 0.006144, 0.002248 |
| Within 5679 | 1236 | 1000 | 0.003172, 0.001979, 0.004985, 0.002650 |
| Within 5680 | 1234 | 1000 | 0.000277, 0.000470, 0.008763, 0.003501 |
| Within 5680 | 1235 | 600 | 0.002261, 0.000448, 0.001736, 0.002082 |
| Within 5680 | 1236 | 400 | 0.003057, 0.000706, 0.004500, 0.001281 |

## Interpretation and follow-up

Removing the three known overlapping test topologies does not explain away or reverse the observed within-community MMD pattern. This is evidence that the specific result is insensitive to that reference exclusion, not proof that topology overlap never matters or that the model did not memorize training graphs.

The original split manifest is unchanged. The filtered evaluation uses a different empirical test distribution (110 graphs), so report it separately alongside the original 113-reference scores. It is a post-audit sensitivity analysis, not a newly preregistered benchmark. No retraining is needed for this exclusion analysis; moving graphs between training and held-out sets in a redesigned split requires new training.

The result still concerns leaf-only permutations with a fixed hierarchy and false connectivity. It does not reproduce the exact published random-order procedure, demonstrate hierarchy's causal advantage over GRAN, or test augmentation. Historical source/checkpoint provenance, generator correctness and limited independent training replication remain limitations.

This advances the completed-MMD and paired-comparison items in `TODO.md` with an explicit overlap control. Preserve the original results. Before future confirmatory training, specify a topology-grouped split policy and verify cross-split isomorphism; keep community-block/global permutations and augmentation as separate planned interventions.
