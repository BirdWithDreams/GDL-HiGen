# Matched community-block ordering analysis

## Finding

On the redesigned topology-grouped ENZYMES split, the single fixed community-block ordering did not produce a consistent improvement or degradation over BFSDC across the three matched training seeds. Mean degree MMD was slightly lower for block ordering; mean clustering, orbit and spectral MMD were higher. These means conceal large opposing differences between matched models, especially for degree. Lower MMD is better. This is an exploratory comparison under the existing generator, not evidence that hierarchy reduces sensitivity relative to GRAN.

| Test metric | BFSDC mean ± model SD | Block mean ± model SD | Mean paired block − BFSDC | Mean within-model generation SD: BFSDC / block |
| --- | ---: | ---: | ---: | ---: |
| Degree | 0.050737 ± 0.026899 | 0.049345 ± 0.026511 | −0.001392 | 0.002561 / 0.003013 |
| Clustering | 0.042825 ± 0.012768 | 0.044655 ± 0.007810 | +0.001831 | 0.001917 / 0.003864 |
| Orbit | 0.032355 ± 0.024329 | 0.040041 ± 0.005871 | +0.007687 | 0.004219 / 0.006691 |
| Spectral | 0.032816 ± 0.006907 | 0.033319 ± 0.010219 | +0.000502 | 0.001411 / 0.001394 |

For each independently trained model, scores are first averaged over three generation seeds. The arm mean and sample SD then summarize three independent training seeds. The final column separately averages the three within-model generation sample SDs; it is not a confidence interval or an independent-model SD.

| Matched training seed | Degree Δ | Clustering Δ | Orbit Δ | Spectral Δ |
| ---: | ---: | ---: | ---: | ---: |
| 1234 | −0.045982 | −0.018351 | −0.024614 | −0.011024 |
| 1235 | −0.006248 | +0.007898 | +0.031158 | −0.003153 |
| 1236 | +0.048056 | +0.015944 | +0.016516 | +0.015684 |

Δ is block minus BFSDC after averaging each model's three generation replicates. For degree, the two largest differences have opposite signs, so the small mean difference is cancellation, not proof of insensitivity. Block ordering improved degree and spectral MMD in two of three pairs, and clustering and orbit MMD in one of three. Three pairs are too few for a reliable population effect or significance claim. Each pair uses independently trained models with matching seed labels; identical seed labels do not guarantee coupled initialization or sampling after execution paths diverge.

## Inputs and selection

The study state and run/evaluation paths are in `exp/community_block_study_20261117/resume_history/invocation_0001/state.json`. The six result and audit pairs are `exp/community_block_study_20261117/resume_evaluations/{bfsdc,block}_<1234|1235|1236>_0001/{results,audit}.json`. The launcher's initial report is `reports/2026-11-19-community-block-community_block_study_20261117-invocation_0001.md`; it is preserved. The training configurations are `configs/higen_Enz_confirmatory_bfsdc.yaml` and `configs/higen_Enz_confirmatory_block_5678.yaml`, with each run's actual `input.yaml` and provenance under the training paths recorded in the state file. Models used CPU, 1,000 epochs, false connectivity, `NumEdges_None`, and the topology-grouped split seed 1234. The fixed block permutation seed is 5678; training and generation seeds are each 1234–1236, serving different roles. The three incomplete block models were restarted from epoch 1; the three completed BFSDC models were retained.

For each model, select the checkpoint with the lowest mean of degree, clustering, orbit and spectral validation MMDs, averaged across the three generation seeds, from epochs 400, 600, 800 and 1000. BFSDC seeds 1234–1236 selected epochs 400, 400 and 1000; block seeds 1234–1236 selected 800, 1000 and 1000. Scores above use those selected epochs and the 113-graph test split. Structural MMD uses `gaussian_tv`. Checkpoint selection is a local, predeclared rule, not a verified reproduction of the paper's rule. No fixed-epoch test comparison was scored in this analysis.

## Audit and limitations

Independently checked all six saved results and audits: selected epochs agree with recomputed validation means; settings and split fingerprints agree; run configs agree after removing seed, output directory and cache path; and recorded source file hashes agree after excluding the deliberately changed study orchestrator. Verified all 24 candidate checkpoint hashes against post-run records, all six source ZIPs and their recorded member hashes, all six current cache inventories, and the actual loaded graph IDs against the split manifest. Package inventories matched and records indicate macOS arm64, Python 3.10.22 and CPU selection. The common split has 360 train, 89 validation and 113 test graphs, no shared IDs and no cross-split topology matches in the recorded audit. Topology checks ignore attributes. See `reports/2026-11-17-confirmatory-ordering-split-audit.md` and `results/confirmatory_block_split_audit_20261117.json` for independent cache and hierarchy checks.

The 90 saved audit entries cover 72 validation generations (four checkpoints × three generation seeds × six models) and 18 test scorings using selected saved generations. Each entry reports 112 returned nonempty generated graphs and zero ORCA failures; there were 18,522 recorded ORCA successes. All 72 generated-sample files exist. Saved records do not reveal unrecorded individual generation attempts, and their scores were not independently recomputed in this analysis. No training, generation or MMD scoring was run while writing this report.

The topology-grouped split differs in membership from the legacy split despite identical counts, and existing leaf-permutation models use the legacy split. Do not directly pool these results or use them as a controlled block-versus-leaf comparison. There is one block permutation seed, only three training seeds per arm, and one dataset. The existing generator can overshoot leaf budgets and hit caps; the effect on MMD and any differences here is unknown. These structural-MMD results do not establish a full graph likelihood, the paper's exact ordering protocol, or HiGen's sensitivity relative to GRAN. In `TODO.md` and `TODO_NEXT.md`, the next comparable comparison is the prepared fixed-hierarchy global-order study against these BFSDC references, followed by additional ordering seeds or a stronger replication design; community-size/modularity and augmentation analyses remain open.
