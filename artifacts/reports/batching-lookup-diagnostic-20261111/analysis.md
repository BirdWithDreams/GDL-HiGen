# Frozen-checkpoint batching lookup diagnostic — 11 November 2026

The lookup bug measurably changes coarse predictions and teacher-forced loss in batches containing multiple source graphs. Correcting it at evaluation time does not repair the existing checkpoints: the single-source-graph validation and generation paths already select the correct parent.

Only local inference was run. Six existing checkpoint files were downloaded and verified against remote SHA-256 digests. No optimizer was created, no checkpoint was changed, no repository model file was edited, no cluster job was submitted or modified, and no W&B run or metric was written. Every model state (including buffers) and checkpoint digest was verified unchanged after measurement.

## Comparison and protocol mapping

Paper equations (5)–(6) condition the binomial and mixture heads on the parent of the generated community. The original lookup at model_higen.py:606 uses local part_id against a concatenated parent batch. Training collation offsets parent_node_id, but leaves part_id local. The isolated process-local patch instead uses parent_node_id[ptr[:-1]]. It preserves part_id and all loss normalization. Assertions check nonempty prefixes, consistent parent IDs within each prefix, and index bounds.

All six checkpoints share the same model configuration: two levels, width 128, eight GPS layers, 20 mixtures, cat72, b10_m12_s1, BiasedTransformer, 201-column input padding, [6,201] generation caps and physical batch two. R2 differs in optimizer weight decay; R5/R9/R10 use the larger training set and R10 accumulation ten. These optimizer/data choices do not change the inference architecture. The three source-file hashes recorded in every result match the previously retrieved running source snapshot.

Each checkpoint was evaluated on all 128 original training graphs (a subset of the 1,280-graph dataset for R5/R9/R10) and all 32 original validation graphs. Prefixes were constructed once, then cloned for every forward because collation and loss calculation mutate inputs. One seeded random matching was used within each split; each pair was evaluated in both orders under both lookup policies, so every graph occupied the erroneous second position once. Single-graph coarse predictions served as the partner-invariance control. Full-model single-graph validation was evaluated under both policies; four full paired forwards per policy additionally checked the leaf components.

All inference used eval mode, no gradients, float32, TF32 enabled, deterministic PyTorch operations and CUBLAS_WORKSPACE_CONFIG=:4096:8 on a local RTX 3060 Ti. This freezes numerical randomness for the A/B comparison; it is not a change to production settings. Local filename order and prefixes need not match the running monitor, and GPU/software differences can affect absolute results. These are controlled diagnostics, not a new exact reproduction or a replacement for logged scores.

## Paired-batch coarse loss

Lower is better. Values are the actual repository-normalized coarse loss averaged over both pair orders, including the unaffected first position. They are not full-model NLL or conventional per-edge log likelihood.

| Checkpoint | Step | Training: original → corrected | Change | Validation: original → corrected | Change |
|---|---:|---:|---:|---:|---:|
| R1-early | 1,280 | 0.13345 → 0.13122 | -1.67% | 0.20652 → 0.17711 | -14.24% |
| R1-final | 96,000 | 0.06167 → 0.05488 | -11.00% | 0.32560 → 0.22662 | -30.40% |
| R2-final | 96,000 | 0.04324 → 0.04322 | -0.05% | 0.05868 → 0.05841 | -0.47% |
| R5-final | 96,000 | 0.04500 → 0.04449 | -1.13% | 0.04987 → 0.04805 | -3.64% |
| R9-273600 | 273,600 | 0.04433 → 0.04374 | -1.32% | 0.04913 → 0.04779 | -2.73% |
| R10-38400 | 38,400 | 0.04081 → 0.03975 | -2.60% | 0.04859 → 0.04727 | -2.72% |

## Prediction changes in the affected second position

Validation prefixes only. Mixture TV is half the L1 distance between mixture probabilities. Expected allocation is remaining weight times the mixture-weighted binomial probability, in edge-weight units; it is not an observed change in generated edges. The released sampler selects the largest-probability mixture, so its mixture-switch rate is shown separately.

| Checkpoint | Mean mixture TV | Mixture choice changed | Mean absolute expected allocation change | 95th percentile | Mean absolute per-graph coarse NLL change | Graphs with lower NLL |
|---|---:|---:|---:|---:|---:|---:|
| R1-early | 0.0000 | 0.0% | 7.06 | 23.98 | 0.0970 | 40.6% |
| R1-final | 0.0000 | 0.0% | 5.35 | 19.59 | 0.2008 | 87.5% |
| R2-final | 0.0449 | 4.4% | 2.41 | 9.67 | 0.0009 | 62.5% |
| R5-final | 0.1124 | 21.2% | 6.67 | 19.35 | 0.0038 | 81.2% |
| R9-273600 | 0.1633 | 33.6% | 7.71 | 32.43 | 0.0027 | 87.5% |
| R10-38400 | 0.1636 | 31.9% | 9.22 | 40.02 | 0.0027 | 96.9% |

Absolute changes are included because signed averages can hide improvements and degradations on different graphs. These effects are conditional on one partner per graph; they do not average over every possible training partner. Descriptive bootstrap intervals for the signed second-position mean change are included in summary.csv. They resample whole matched pairs to retain dependence between the reciprocal observations; they do not include uncertainty over pair matching or training seeds.

Across both splits and all checkpoints, the unaffected first graph and coarse multinomial logits have exactly zero original/corrected difference. Corrected paired predictions agree with singleton predictions up to batch-shape floating-point differences (maximum binomial-logit difference 0.00164795). All reported A/B effects compare identical batch shapes, so this singleton-versus-pair rounding difference is not included in the measured lookup effect.

## Single-graph validation and generation

| Checkpoint | Full validation NLL, original | Corrected | Maximum per-graph NLL difference | Identical generated hierarchies | Largest MMD difference ×1000 |
|---|---:|---:|---:|---:|---:|
| R1-early | 1.07618971 | 1.07618971 | 0 | 8/8 | 0 |
| R1-final | 4.03805870 | 4.03805870 | 0 | 8/8 | 0 |
| R2-final | 1.33013588 | 1.33013588 | 0 | 8/8 | 0 |
| R5-final | 1.14427413 | 1.14427413 | 0 | 8/8 | 0 |
| R9-273600 | 1.87464138 | 1.87464138 | 0 | 8/8 | 0 |
| R10-38400 | 1.38653795 | 1.38653795 | 0 | 8/8 | 0 |

Generation used eight roots per checkpoint with seed 1234, comparing every node and weighted edge at both hierarchy levels. All checkpoints used the same original-128 empirical root/community-size prior. For R5/R9/R10 this differs from the production large-data prior: the generated MMD values demonstrate lookup equivalence, not production sampling quality. All four TV-kernel MMD metrics were recomputed against the same 32 validation graphs, including ORCA. Per-policy values are saved in each checkpoint JSON.

Graph_Gen_MultiLevels.generate loops over source roots individually (model_higen.py:114), even when passed multiple roots. Within a source graph, part_id and parent_node_id[ptr[:-1]] agree, including when some communities have already completed. The existing SBMEvaluator also evaluates teacher-forced losses one source graph at a time (utils/sbm_monitor.py:155–156). The lookup instrumentation records zero mismatched indices on these paths. The observed equivalence therefore has a code-level explanation and is not just a small-sample failure to detect an effect.

The nondeterministic two-graph pilot produced tiny NLL differences and different samples despite zero parent-index mismatches. Enabling deterministic operations removed those differences. Both pilot logs/results are retained; uncontrolled same-seed sample changes should not be attributed to the lookup patch.

## What this establishes

The defect is active in the training input path, and the frozen checkpoints can be sensitive to it. It introduces irrelevant partner-dependent conditioning in half of source graphs in a physical batch of two. Accumulating ten such microbatches does not fix it. The affected graph-level context drives coarse binomial/self-weight and mixture heads; multinomial allocation logits are an unchanged control. In the active leaf Bernoulli branch the incorrectly computed graph context is not consumed by its heads.

The prefix embedding, remaining budget, total budget, and per-edge parent lookup remain correct. Consequently the model retains useful and partly redundant conditioning even in the corrupted second position. This is a plausible reason sensitivity can be modest; this diagnostic does not identify which features the model learned to rely on.

The full objective averages the coarse and leaf levels, so an isolated change in the coarse loss contributes half that absolute change to the full objective on the same paired inputs. The large relative coarse percentages should not be reported as equal percentage improvements of full-model loss. Four full-model paired checks per checkpoint verify unchanged leaf losses. Indirect training effects remain possible through shared embeddings and through coarse graphs supplied to the leaf generator at sampling time.

Applying the correction only to existing-checkpoint evaluation cannot improve the reported single-graph validation curves or generated-graph MMD. Those paths already avoid the bug. The poor existing sampling scores therefore cannot be dismissed as a direct evaluation lookup artifact.

This comparison cannot measure how much the bug damaged training, or how much a clean retraining would improve final quality. Existing weights were fitted under the faulty conditioning; post-hoc correction can lower or raise teacher-forced loss. The evidence supports a real implementation defect and a material training confound, but does not establish that the paper method is intrinsically ineffective or that fixing this one bug would reproduce the paper.

![Checkpoint lookup effects](../../../exp/batching-lookup-diagnostic-20261111/lookup_effect.png)

Files: compare_lookup.py is the complete diagnostic; summary.csv contains compact measures and descriptive paired intervals; each checkpoint JSON contains graph-level records, prediction statistics, exact hashes and invariance checks; *-generated.pkl preserves both sets of generated hierarchies. comparison-optimized.log records completion. The earlier comparison.log was an interrupted local diagnostic before avoiding unnecessary leaf collation; no production process was interrupted.
