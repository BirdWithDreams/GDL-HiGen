# Matched HiGen–GRAN ordering sensitivity, three-layer GRAN — 2026-11-24

Overall finding for the tested settings: **inconclusive**.

| Metric | HiGen mean absolute MMD shift | GRAN mean absolute MMD shift | HiGen − GRAN | Descriptive 95% range | Finding |
| --- | ---: | ---: | ---: | --- | --- |
| degree | 0.022130 | 0.003842 | +0.018289 | +0.000632 to +0.045915 | inconclusive |
| clustering | 0.009701 | 0.004242 | +0.005458 | -0.002231 to +0.018150 | inconclusive |
| orbit | 0.019576 | 0.007522 | +0.012054 | -0.006837 to +0.034169 | inconclusive |
| spectral | 0.007413 | 0.006766 | +0.000647 | -0.005930 to +0.007714 | inconclusive |

For these runs, HiGen's mean absolute shift was larger than GRAN's on every metric. The signed changes show that HiGen's mean MMD fell for every metric, while GRAN's mean MMD rose for degree, clustering and spectral and fell for orbit. A larger absolute change can therefore reflect an improvement. Under the predeclared 0.005 margin, none of the descriptive ranges established a material sensitivity difference. The three-layer GRAN configuration is smaller in depth than the seven layers described for ENZYMES in the paper.

For degree, the mean HiGen-minus-GRAN absolute shift by training seed was +0.04685, +0.00738 and +0.00063 for seeds 1234, 1235 and 1236. The aggregate is strongly influenced by seed 1234. These seed-paired results should not be treated as nine independent BFSDC models because each baseline is reused across three permutations.

An absolute shift measures how far MMD moved from each model’s own BFSDC baseline. A negative HiGen − GRAN difference favors lower HiGen sensitivity. Resampling the training and ordering seed labels independently preserves the pairing and reuse of each BFSDC run. The percentile range is descriptive with three seeds on each dimension. A metric supports one model if its entire range exceeds 0.005 MMD in that direction. Overall agreement requires the four metric classifications to agree.

## Absolute scores and generation variation

Rows report means over independently trained models after averaging generation replicates. Each parenthetical value is the mean within-model generation SD.

| Model | Order | Degree | Clustering | Orbit | Spectral |
| --- | --- | ---: | ---: | ---: | ---: |
| higen | bfsdc | 0.050737 (0.002561) | 0.042825 (0.001917) | 0.032355 (0.004219) | 0.032816 (0.001411) |
| higen | order_6578 | 0.027786 (0.002069) | 0.034093 (0.001728) | 0.017824 (0.003640) | 0.027557 (0.002273) |
| higen | order_6579 | 0.031121 (0.003850) | 0.034620 (0.001368) | 0.019191 (0.004549) | 0.028679 (0.002379) |
| higen | order_6580 | 0.032323 (0.003243) | 0.035096 (0.000904) | 0.022903 (0.008259) | 0.028259 (0.003627) |
| gran | bfsdc | 0.003821 (0.000429) | 0.021422 (0.000838) | 0.013025 (0.003568) | 0.007952 (0.000540) |
| gran | order_6578 | 0.008616 (0.001473) | 0.025611 (0.000617) | 0.004638 (0.003183) | 0.015732 (0.002735) |
| gran | order_6579 | 0.007179 (0.001520) | 0.025846 (0.000581) | 0.005320 (0.002647) | 0.013672 (0.001205) |
| gran | order_6580 | 0.007194 (0.001261) | 0.025536 (0.001106) | 0.006553 (0.003747) | 0.014750 (0.002105) |

## Variation across trained models

These are sample standard deviations of the three generation-averaged model scores in each arm. They describe independently trained models and are separate from the within-model generation SDs above.

| Model | Order | Degree | Clustering | Orbit | Spectral |
| --- | --- | ---: | ---: | ---: | ---: |
| higen | bfsdc | 0.026899 | 0.012768 | 0.024329 | 0.006907 |
| higen | order_6578 | 0.002334 | 0.001172 | 0.005488 | 0.003610 |
| higen | order_6579 | 0.008468 | 0.002620 | 0.011446 | 0.009313 |
| higen | order_6580 | 0.001834 | 0.001463 | 0.012013 | 0.002048 |
| gran | bfsdc | 0.001862 | 0.000544 | 0.007034 | 0.000374 |
| gran | order_6578 | 0.003006 | 0.001134 | 0.001542 | 0.001896 |
| gran | order_6579 | 0.001182 | 0.000737 | 0.002234 | 0.001467 |
| gran | order_6580 | 0.001623 | 0.001537 | 0.000873 | 0.000886 |

## Signed changes

Negative shifts indicate lower MMD than BFSDC. Each value averages the nine matched training-seed and ordering-seed cells.

| Metric | HiGen mean signed shift | GRAN mean signed shift |
| --- | ---: | ---: |
| degree | -0.020327 | +0.003842 |
| clustering | -0.008222 | +0.004242 |
| orbit | -0.012382 | -0.007522 |
| spectral | -0.004651 | +0.006766 |

## Inputs, audits and limits

Study receipts and archived source are in `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/gran_comparison_study_reuse_20261122`. The full paired matrix, signed shifts for each seed pair, selected epochs, run paths and generation SDs are in `results/gran_comparison_3layer_20261124/comparison.json`. Prepared graph inventories and split audit are in `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/gran_comparison_inputs_20261122`.

Both models used the topology-grouped 360/89/113 split (seed 1234) and matched leaf sequences. Fixed order seeds were 6578–6580. Training and generation seeds were 1234–1236. Each model had 1,000 training epochs with batch size 8 and 112 graphs per generation replicate. Candidates were epochs 400, 600, 800 and 1000. Selection minimized mean validation MMD across four metrics and three generation seeds. Scoring used the shared gaussian_tv evaluator.

New runs used `macOS-27.2.1-arm64-arm-64bit` on CPU. The three HiGen BFSDC models and samples were reused and rescored with the common evaluator. The archived training platforms are recorded per model. An OS version match was waived for reuse. All checkpoint hashes, loader IDs and file paths, validation selections, sample hashes, graph counts and ORCA audits were checked. Models retained their own generation mechanisms. GRAN samples its node count from the training distribution and retains sampled isolates during shared conversion. HiGen uses the existing exploratory NumEdges_None generator. Per-model output summaries and training times are recorded in the result file. This compares the fitted single-order systems on one dataset and a fixed-hierarchy perturbation. A hierarchy ablation would be needed to isolate a causal effect. See section 7 of TODO_NEXT.md before moving to augmentation.

## Verification and follow-up

All 24 model cells were present. The analysis checked the archived source and 96 candidate checkpoint hashes, 288 validation sample files and 360 audit entries. The audits recorded 74,088 successful ORCA calls and zero ORCA failures. The three HiGen BFSDC models and their saved samples were reused from the earlier study and rescored under the shared conversion. Their training records identify macOS 26.6.2; new models were trained on macOS 27.2.1. Training and evaluation receipt paths, selected checkpoints, per-model generation SDs and sample hashes are retained in the result JSON and study directories.

No model was trained or sample rescored during this analysis. The bootstrap range is descriptive with only three training seeds and three ordering seeds. It is subject to the predeclared practical threshold and should not be read as proof of invariance. The intervention holds HiGen's hierarchy fixed, while GRAN receives the corresponding flat leaf sequence. It does not reproduce every detail of the paper's random-order experiment or isolate the causal effect of hierarchy. The existing HiGen generator has documented budget and cap limitations, and GRAN retains its sampled isolates under the common graph conversion.

Section 7 in `TODO_NEXT.md` addresses the original `TODO.md` items for comparison to GRAN and ordering sensitivity. The seven-layer GRAN follow-up will use the same split, ordering seeds, evaluator and saved HiGen results.
