# Fixed-hierarchy all-level ordering: matched analysis

## Findings

The fixed-hierarchy all-level ordering had lower **mean test MMD** than the matched BFSDC reference on all four metrics. This is a result for one fixed permutation seed and three independently trained models per arm, not proof of permutation robustness. Lower is better.

| Metric | BFSDC mean ± model SD | All-level mean ± model SD | Mean paired all-level − BFSDC | Mean within-model generation SD: BFSDC / all-level |
| --- | ---: | ---: | ---: | ---: |
| Degree | 0.050737 ± 0.026899 | 0.027375 ± 0.004330 | −0.023362 | 0.002561 / 0.001830 |
| Clustering | 0.042825 ± 0.012768 | 0.034393 ± 0.002285 | −0.008432 | 0.001917 / 0.000858 |
| Orbit | 0.032355 ± 0.024329 | 0.027377 ± 0.015110 | −0.004977 | 0.004219 / 0.002904 |
| Spectral | 0.032816 ± 0.006907 | 0.027489 ± 0.000884 | −0.005327 | 0.001411 / 0.002741 |

Each model's three generation replicates are averaged first; arm means and sample SDs are then computed across three independent training seeds. The final column averages each model's generation-replicate sample SD and is not a confidence interval or an across-model SD.

| Matched training seed | Degree Δ | Clustering Δ | Orbit Δ | Spectral Δ |
| ---: | ---: | ---: | ---: | ---: |
| 1234 | −0.059111 | −0.021440 | −0.013604 | −0.013720 |
| 1235 | −0.008362 | −0.001710 | +0.006797 | −0.000004 |
| 1236 | −0.002614 | −0.002145 | −0.008125 | −0.002259 |

Δ is all-level minus BFSDC, after averaging generation replicates. Degree, clustering and spectral differences are negative in all three pairs, although the spectral difference for seed 1235 is effectively zero at this precision; orbit worsened for seed 1235. The seed-1234 pair accounts for most of the average degree and clustering differences. The BFSDC seed-1234 selected model has much higher degree MMD than its two counterparts. These are descriptive observations, not a basis for excluding that model or assigning a cause. Three pairs are insufficient for a reliable population effect or significance claim. Matching seed labels does not guarantee corresponding random draws once model paths diverge.

## Other comparisons

The prior block-order study used the same topology-grouped split and the same BFSDC references, seed roles, selection and metric settings (`reports/2026-11-19-community-block-analysis.md`). Descriptively, mean all-level minus block MMD was −0.021970 degree, −0.010262 clustering, −0.012664 orbit and −0.005830 spectral. These are not independent comparisons with the BFSDC results, and the two interventions use just one fixed seed each. All-level ordering changes both parent-block and within-community order, so this comparison alone cannot attribute any difference to one component. The earlier within-community results were trained on the legacy split and are not a matched leaf-versus-block-versus-all-level comparison.

Table 12's published HiGen random-order ENZYMES MMD values are 0.00331 degree, 0.0234 clustering, 0.00206 orbit and 0.00910 spectral; the local all-level means above are higher for all four. This is a descriptive comparison only. The available paper does not establish the exact randomization, hierarchy policy, dataset/split, generator settings or checkpoint-selection procedure used for the published results. The local intervention keeps communities contiguous and fixes the hierarchy; it is not an unrestricted global shuffle or the legacy shuffle-then-repartition path. No matched GRAN model was run, so these results cannot establish that hierarchy reduces sensitivity relative to GRAN.

## Inputs, selection and checks

The study manifest is `exp/global_ordering_study_20261117/study.json`. All-level model results and audits are `exp/global_ordering_study_20261117/eval_global_<1234|1235|1236>/{results,audit}.json`; the matched BFSDC paths are in that manifest and under `exp/community_block_study_20261117/resume_evaluations/bfsdc_<1234|1235|1236>_0001/`. The automatically generated report `reports/2026-11-20-global-ordering-global_ordering_study_20261117.md` is preserved. The all-level input configuration is `data/confirmatory_global_5678/config.yaml`; per-run `input.yaml`, source snapshots, package lists and post-run checkpoint records are under `exp/global_ordering_study_20261117/train_global/seed_<seed>/`. BFSDC records are under the corresponding `train_bfsdc/seed_<seed>/` directories in the reference study.

The redesigned topology-grouped split has 360 train, 89 validation and 113 test graphs, with split seed 1234. The all-level permutation seed is 5678; independent training seeds and generation-replicate seeds are each 1234–1236 but play different roles. Each model used CPU, false connectivity, the existing `NumEdges_None` generator, and 1,000 epochs. For each model independently, select the minimum mean of degree, clustering, orbit and spectral validation MMD over all three generation seeds among epochs 400, 600, 800 and 1000. BFSDC seeds 1234–1236 selected 400, 400 and 1000; all-level selected 400, 400 and 800. Scores above use those saved samples against the test split and `gaussian_tv`. Selection is a predeclared local rule, not an established paper procedure. A fixed-epoch test comparison was not scored here.

Independently checked all six result and audit files: settings and split fingerprints match; all validation and test scores are finite; selected epochs reproduce the saved validation means; per-run configurations match after removing seed, output directory and cache path; and source-file hash records match after excluding the intentionally changed block-study orchestration script. Verified all 24 candidate checkpoint hashes against post-run records, all six source ZIPs and their recorded member hashes, all six current cache inventories, package inventories, and actual loaded IDs against the split manifest. The split audit reports zero cross-split topology matches; it ignores attributes. Independent preparation and isomorphism checks for the all-level cache are recorded in `reports/2026-11-17-global-ordering-diagnostic.md` and `results/confirmatory_global_split_audit_20261117.json`.

The 90 audit entries cover 72 validation generations (four checkpoints × three generation seeds × six models) and 18 test scorings of selected saved generations. Each reports 112 returned nonempty graphs and zero ORCA failures; 18,522 ORCA successes were recorded. All 72 generated-sample files exist. The records do not expose unrecorded individual generation attempts; scores were not independently recomputed from samples during this analysis. No training, generation, MMD scoring or checkpoint reselection using test scores was performed here.

The generator remains exploratory: leaf budgets can be overshot or caps reached, with unknown effects on MMD. One dataset, one all-level permutation seed and three independently trained models per arm limit generalization; generation replicates do not substitute for additional trained models. For `TODO.md` and `TODO_NEXT.md`, follow-up priorities are additional fixed ordering seeds and matched independent training runs, controlled partial-strength and same-split leaf-order studies, and eventually a defensible matched GRAN comparator. Full graph NLL and augmentation remain separate open tasks.
