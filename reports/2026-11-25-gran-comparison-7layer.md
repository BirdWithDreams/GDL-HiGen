# Matched HiGen–GRAN ordering sensitivity, seven-layer GRAN — 2026-11-25

Overall finding for the tested settings: **mixed across metrics**.

| Metric | HiGen mean absolute MMD shift | GRAN mean absolute MMD shift | HiGen − GRAN | Descriptive 95% range | Finding |
| --- | ---: | ---: | ---: | --- | --- |
| degree | 0.022130 | 0.002450 | +0.019680 | +0.002375 to +0.047606 | inconclusive |
| clustering | 0.009701 | 0.002377 | +0.007324 | -0.000823 to +0.020574 | inconclusive |
| orbit | 0.019576 | 0.005435 | +0.014141 | +0.005088 to +0.027812 | supports lower GRAN sensitivity |
| spectral | 0.007413 | 0.005701 | +0.001712 | -0.005683 to +0.009506 | inconclusive |

In this single-order ENZYMES study, mean absolute MMD changes were larger for HiGen on all four metrics. Under the predeclared 0.005 MMD margin, the descriptive range for orbit supports a smaller absolute change for GRAN. Its lower endpoint is 0.005088, only 0.000088 above the margin. Degree, clustering and spectral remain inconclusive under that rule. These data do not support a broad claim that HiGen is less sensitive on the measured metrics and orderings.

The signed results tell a different part of the story. Averaged over the nine matched training-seed and ordering-seed cells, HiGen's MMD decreased on all four metrics. GRAN's decreased for orbit and increased for degree, clustering and spectral. A larger absolute MMD shift can reflect an improvement in the generated graph distribution. The experiment measures changes in generation quality and does not measure full graph likelihood or isolate hierarchy as a causal mechanism.

For degree, the mean paired difference in absolute change was +0.048773, +0.007323 and +0.002945 for training seeds 1234, 1235 and 1236. Seed 1234 contributes most of the overall degree difference. Each BFSDC model is reused across its three permutation comparisons, so the nine cells are not nine independent baselines.

An absolute shift measures how far MMD moved from each model’s own BFSDC baseline. A negative HiGen − GRAN difference favors lower HiGen sensitivity. Resampling the training and ordering seed labels independently preserves the pairing and reuse of each BFSDC run. The percentile range is descriptive with three seeds on each dimension. A metric supports one model if its entire range exceeds 0.005 MMD in that direction. Overall agreement requires the four metric classifications to agree.

## Absolute scores and generation variation

Rows report means over independently trained models after averaging generation replicates. Each parenthetical value is the mean within-model generation SD.

| Model | Order | Degree | Clustering | Orbit | Spectral |
| --- | --- | ---: | ---: | ---: | ---: |
| higen | bfsdc | 0.050737 (0.002561) | 0.042825 (0.001917) | 0.032355 (0.004219) | 0.032816 (0.001411) |
| higen | order_6578 | 0.027786 (0.002069) | 0.034093 (0.001728) | 0.017824 (0.003640) | 0.027557 (0.002273) |
| higen | order_6579 | 0.031121 (0.003850) | 0.034620 (0.001368) | 0.019191 (0.004549) | 0.028679 (0.002379) |
| higen | order_6580 | 0.032323 (0.003243) | 0.035096 (0.000904) | 0.022903 (0.008259) | 0.028259 (0.003627) |
| gran | bfsdc | 0.003565 (0.000739) | 0.022804 (0.001025) | 0.009996 (0.002938) | 0.008390 (0.001506) |
| gran | order_6578 | 0.006539 (0.001532) | 0.024600 (0.000875) | 0.004607 (0.001939) | 0.015224 (0.002854) |
| gran | order_6579 | 0.005014 (0.001563) | 0.025669 (0.001459) | 0.005478 (0.001084) | 0.012033 (0.001431) |
| gran | order_6580 | 0.006153 (0.001485) | 0.025275 (0.000971) | 0.005509 (0.002235) | 0.015017 (0.002712) |

## Variation across independently trained models

Each entry is the sample SD across three model-level test means. Within-model variation across generation replicates appears in the previous table.

| Model | Order | Degree | Clustering | Orbit | Spectral |
| --- | --- | ---: | ---: | ---: | ---: |
| higen | bfsdc | 0.026899 | 0.012768 | 0.024329 | 0.006907 |
| higen | order_6578 | 0.002334 | 0.001172 | 0.005488 | 0.003610 |
| higen | order_6579 | 0.008468 | 0.002620 | 0.011446 | 0.009313 |
| higen | order_6580 | 0.001834 | 0.001463 | 0.012013 | 0.002048 |
| gran | bfsdc | 0.001327 | 0.000690 | 0.007553 | 0.000188 |
| gran | order_6578 | 0.001345 | 0.000410 | 0.001627 | 0.001789 |
| gran | order_6579 | 0.001129 | 0.000190 | 0.001628 | 0.000840 |
| gran | order_6580 | 0.001158 | 0.000615 | 0.000827 | 0.003089 |

## Signed changes

Negative shifts indicate lower MMD than BFSDC. Each value averages the nine matched training-seed and ordering-seed cells.

| Metric | HiGen mean signed shift | GRAN mean signed shift |
| --- | ---: | ---: |
| degree | -0.020327 | +0.002337 |
| clustering | -0.008222 | +0.002377 |
| orbit | -0.012382 | -0.004798 |
| spectral | -0.004651 | +0.005701 |

## Three-layer and seven-layer GRAN

The two comparisons reuse the same HiGen models and scores. The GRAN values are averages of absolute changes from each depth’s own BFSDC baseline. Comparisons across depths are descriptive and do not establish that changing depth caused the differences.

| Metric | HiGen absolute shift | Three-layer GRAN absolute shift | Seven-layer GRAN absolute shift | Three-layer finding | Seven-layer finding |
| --- | ---: | ---: | ---: | --- | --- |
| degree | 0.022130 | 0.003842 | 0.002450 | inconclusive | inconclusive |
| clustering | 0.009701 | 0.004242 | 0.002377 | inconclusive | inconclusive |
| orbit | 0.019576 | 0.007522 | 0.005435 | inconclusive | supports lower GRAN sensitivity |
| spectral | 0.007413 | 0.006766 | 0.005701 | inconclusive | inconclusive |

Seven-layer GRAN has a smaller average absolute shift on all four metrics in this set of runs. The three-layer comparison was inconclusive for every metric. The seven-layer comparison crosses the predeclared margin for orbit, narrowly, and remains inconclusive for the other metrics. The fixed 0.005 margin has a large role in that classification.

## Inputs, audits and limits

Study receipts and archived source are in `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/gran_7layer_study_20261124`. The full paired matrix, signed shifts for each seed pair, selected epochs, run paths and generation SDs are in `results/gran_comparison_7layer_20261125/comparison.json`. Prepared graph inventories and split audit are in `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/gran_comparison_inputs_20261122`.

Both models used the topology-grouped 360/89/113 split (seed 1234) and matched leaf sequences. Fixed order seeds were 6578–6580. Training and generation seeds were 1234–1236. Each model had 1,000 training epochs with batch size 8 and 112 graphs per generation replicate. Candidates were epochs 400, 600, 800 and 1000. Selection minimized mean validation MMD across four metrics and three generation seeds. Scoring used the shared gaussian_tv evaluator.

New runs used `macOS-27.2.1-arm64-arm-64bit` on CPU. The three HiGen BFSDC models and samples were reused and rescored with the common evaluator. The archived training platforms are recorded per model. An OS version match was waived for reuse. All checkpoint hashes, loader IDs and file paths, validation selections, sample hashes, graph counts and ORCA audits were checked. Models retained their own generation mechanisms. GRAN samples its node count from the training distribution and retains sampled isolates during shared conversion. HiGen uses the existing exploratory NumEdges_None generator. Per-model output summaries and training times are recorded in the result file. This compares the fitted single-order systems on one dataset and a fixed-hierarchy perturbation. A hierarchy ablation would be needed to isolate a causal effect. See section 7 of TODO_NEXT.md before moving to augmentation.

Seven-layer GRAN was compared with the completed HiGen models and evaluations from `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/gran_comparison_study_reuse_20261122`. GRAN uses seven GNN layers and width 128 as reported for ENZYMES. The fixed-hierarchy ordering policy, single-order objective, dataset and selection procedure are local experimental choices.

## Verification and remaining work

The independent run checks covered 12 seven-layer GRAN and 12 reused HiGen model cells. They verified 96 candidate checkpoint hashes, 288 generated sample hashes and 360 validation/test audit entries. Each validation audit recorded 112 nonempty generated graphs. The audits recorded 74,088 successful ORCA calls and zero ORCA failures. All planned seven-layer runs produced completion receipts and no failed evaluation attempts were found. Checkpoint epochs were recomputed from the saved validation MMDs. No training, generation or MMD rescoring was performed for this analysis.

Seven-layer GRAN's mean recorded training time was 34.9 minutes per 1,000-epoch model on CPU, excluding generation and scoring. The prior three-layer GRAN runs averaged approximately 17.8 minutes. These timings describe the recorded local runs and are not a controlled hardware benchmark.

Only three training seeds and three fixed ordering seeds were evaluated. The descriptive crossed-bootstrap range reuses each BFSDC reference and is sensitive to this small sample. HiGen's BFSDC runs were trained under macOS 26.6.2 and the new runs under macOS 27.2.1. Existing generator budget and node-cap semantics remain in the HiGen results. The GRAN adaptation preserves generated isolates during shared conversion and uses one node per block, one input order per graph and the fixed-hierarchy leaf sequence. The paper's GRAN default was DFS and its random-order algorithm and hierarchy policy were not fully specified. This experiment shares seven layers and width 128 with the paper's ENZYMES GRAN, but it is a local comparison rather than an exact reproduction of Table 12.

The completed comparison addresses the GRAN and ordering-degradation items in `TODO.md` and section 7 of `TODO_NEXT.md`. Broader conclusions need more ordering and training seeds, and isolating the hierarchy's contribution requires an architecture ablation. Graph-level NLL and augmentation remain open.
