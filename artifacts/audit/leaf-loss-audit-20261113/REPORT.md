# Leaf-community loss audit and paper-protocol comparison

Checked November 13, 2026. Diagnostic jobs 74990 and 74991 completed in 2m06s and 1m05s. Only existing checkpoints and generated graphs were read. No optimizer was instantiated, no backward pass or training was performed, no model checkpoint was changed, and no W&B run was created. The frozen source manifest was verified before inference. Results are saved locally rather than as separate evaluation runs.

## Conclusion

The evidence strongly supports real conditional-prediction overfitting and excessive confidence, with an effectively collapsed mixture, rather than a newly introduced loss/evaluation arithmetic bug. Some generation statistics improve because matching coarse structural distributions is a different task from assigning probability to the exact held-out edges under teacher forcing. This diagnosis is specific to the tested checkpoints and code paths; it does not certify every part of HiGen.

## Independent numerical checks

Checkpoints 4,800, 35,200 and 96,000 were evaluated on all 32 validation graphs and a fixed 32-graph training subset. Every variant reloaded the checkpoint and constructed fresh graph batches. The baseline validation objectives reproduce the original saved results. Sampled labels, prefix sizes, part IDs, parent IDs and normalization metadata have identical hashes across checkpoints at seed 1234.

The audit recomputes each component in float64 using sum(logaddexp(0,z) - y*z), then computes the row mixture as -logsumexp(log_softmax(alpha) - component_loss). It independently groups rows by graph and community to reproduce the repository normalization. The largest graph/batch-level difference in normalized leaf loss over every tested mode is below 1.3e-6. This rules out a meaningful BCE broadcasting, masking, mixture-axis or reduction arithmetic discrepancy in these cases.

| Evaluation intervention | Leaf loss at 4,800 | Leaf loss at 96,000 |
|---|---:|---:|
| Original evaluation | 1.742049 | 7.616503 |
| Independent float64 calculation | 1.742049 | 7.616503 |
| All community prefixes | 1.735700 | 7.511374 |
| Different prefix seed | 1.734955 | 7.465094 |
| Evaluation batch size 2 | 1.742050 | 7.616506 |
| BatchNorm batch statistics; dropout disabled | 1.740995 | 7.616700 |

The BatchNorm test changes only BatchNorm module modes in a disposable in-memory model; it leaves dropout disabled and reloads all buffers for the next variant. Exhaustive prefixes and a new sampling seed retain the large increase. The same result at batch sizes one and two argues against another batching explanation in this path.

## What the saved predictions show

Across the full 128-graph training evaluation, leaf-community loss falls from 1.614639 to 0.094044. Across the 32 validation graphs it rises from 1.742049 to 7.616503. The following edge statistics are averaged per graph over the sampled candidate edges; the training diagnostics use the fixed 32-graph subset.

| Diagnostic | Validation 4,800 | Validation 96,000 | Train subset 96,000 |
|---|---:|---:|---:|
| Candidate-edge classification error (%) | 25.4970 | 33.2009 | 1.1105 |
| Wrong with >99% confidence (%) | 0.0000 | 21.2189 | 0.0358 |
| Predictions outside [0.01,0.99] (%) | 1.0984 | 72.4349 | 92.4514 |
| Brier score | 0.1790 | 0.3054 | 0.0079 |
| Raw mixture row NLL / candidate edges | 0.5374 | 2.4253 | 0.0264 |

The raw row-mixture loss per candidate increases from 0.5374 to 2.4253, so the deterioration exists before the special graph normalization. Wrong predictions become substantially more confident. For example, if a real edge exists, predicting probability 0.3 costs -log(0.3)=1.20 nats, whereas predicting 0.001 costs 6.91 nats. Both predictions can yield similar aggregate sparsity in generated graphs, but their held-out conditional losses differ greatly.

## Mixture collapse and confidence interventions

At both 4,800 and 96,000, component index 3 (zero-based, fourth of 20) has the largest gate weight for all 1,511 sampled validation prefixes and all 1,538 sampled training-subset prefixes. The mean top-two gating-logit gap on validation increases from 46.85 to 166.39. Mean gating entropy decreases from approximately 1.17e-4 to 8.55e-13 nats. Collapse therefore predates the long continuation; the continuation greatly increases confidence and memorization within the selected component.

With the 96,000-step weights held fixed:

- Dividing Bernoulli edge logits by 8 reduces validation leaf loss from 7.6165 to 2.0460 while keeping the original mixture weights. At 4,800 this intervention worsens loss from 1.7420 to 2.0810.
- Replacing the mixture weights by uniform weights reduces the late validation loss to 2.2000, but worsens the training-subset leaf loss from 0.0875 to 0.4074.
- An oracle choosing the lowest-loss component separately for each observed prefix gives normalized validation loss about 1.7963. This uses the true labels and is NOT a usable prediction rule or benchmark score. Alternative components may simply be broad, little-trained predictors.

These are post-hoc diagnostic interventions, not validated calibration choices or new generation results. They support excessive confidence and gate collapse as mechanisms, but do not establish which training change would fix generalization. Softening gates would have to be reflected in a sampler that actually samples the mixture; the current argmax gate ignores gate temperature for component selection.

## Code correctness and remaining caveats

- model_higen.py:729-756 and utils/loss.py:91-106 implement the active Bernoulli row-mixture likelihood correctly on the checked inputs. Gating logits are averaged over valid candidate edges before log-softmax.
- model_higen.py:555-591 does not report plain graph NLL: it weights by community size, number of communities and leaf-edge count, then averages sampled rows, communities and graphs. Treat the W&B loss as the repository normalized sampled objective.
- model_higen.py:589-593 uses count_nonzero(loss) as a presence mask and applies nan_to_num. The first is a genuine reduction defect when a valid loss is exactly zero: averaging [0,2] over nonzero entries produces 2 instead of 1. The second can hide nonfinite intermediates. Both patterns are present in author commit 7a3b6dc, not introduced by this continuation. In this validation audit, independently computed finite losses agree, and removing normalization epsilons changes the endpoint only from 7.616503 to 7.616515. These issues do not explain the observed explosion.
- utils/sbm_monitor.py:149-170 fixes seed and graph order but uses sampled teacher-forced prefixes, not exhaustive graph likelihood. The exhaustive-prefix check above confirms that sampling is not the cause here.
- The corrected batching lookup affects graph-level parent context; the leaf Bernoulli heads consume edge-level context, whose parent indexing was already correct. Any leaf benefit of that fix is indirect through shared training.
- Generation at model_higen.py:771 chooses argmax mixture rather than sampling its gate; NumEdges stopping and empirical root-size/edge priors additionally constrain outputs. Thus evaluated conditional likelihood and the released generation procedure are not identical probability models. MMD also ignores exact labeled adjacency and only compares chosen structural summaries.

## Comparison with the HiGen paper

Table 1 reports SBM HiGen MMD x1,000 = degree 1.90, clustering 49.80, orbit 35.20, spectral 4.60. Source: [HiGen Table 1 and Appendix D](https://arxiv.org/html/2305.19337). We compare the Bernoulli-leaf HiGen row, not HiGen-m.

The prior dashboard used 32 generated graphs versus 32 validation references. For this comparison, already generated pools of 96 graphs were rescored against the 40 held-out test graphs. Two fixed disjoint random groups of 40 were taken from each pool, using seed 73651, the same draws and TV-kernel biased squared-MMD implementation as the earlier release-protocol audit. The test-file hashes match that audit. No new graph generation was needed.

Checkpoint choice was frozen before test scoring: the fixed 4,800 baseline, the fixed 96,000 endpoint and the minimum validation-MMD rank-sum checkpoint among the 30 available baseline/continuation evaluations. The last criterion selects 44,800. This selects one model using validation; it does not combine per-metric test optima.

| Model/reference | Degree | Clustering | Orbit | Spectral |
|---|---:|---:|---:|---:|
| Paper HiGen | 1.900 | 49.800 | 35.200 | 4.600 |
| Held-out real-vs-real calibration | 3.160 | 50.167 | 42.170 | 5.922 |
| Corrected 4,800 | 17.154 | 54.670 | 104.137 | 6.120 |
| Corrected 44,800 (validation selected) | 5.443 | 52.207 | 56.630 | 5.750 |
| Corrected 96,000 | 10.400 | 52.144 | 65.043 | 7.901 |

The selected corrected checkpoint remains about 2.86x the paper degree MMD, 1.05x clustering, 1.61x orbit and 1.25x spectral. The fixed final checkpoint is worse on degree, orbit and spectrum than that selected checkpoint; clustering is virtually unchanged. At44,800, the two spectral scores are 4.453 and 7.047, illustrating substantial sampling variation. Two draws are not a training-seed confidence interval.

The earlier original R1 suite checkpoint at96,000 scored 3.438/51.672/50.023/7.481 on this same evaluation protocol. It is a useful historical reference, but not a matched causal control: the corrected experiment changed initialization/order/determinism relative to that historical suite. Its mixed ranking does not negate the earlier matched lookup intervention.

Finite-sample effects matter, especially for clustering. In biased squared MMD with a unit-diagonal kernel, the two within-sample diagonal contributions total 1/n+1/m: 62.5 in x1,000 units for32-vs32 and50.0 for40-vs40. This is not a strict lower bound because cross-similarity terms can cancel it. With small off-diagonal similarities it can dominate. The measured real-vs-real clustering score50.167 illustrates why a paper score49.8 is plausible and why the raw validation/dashboard values cannot be compared directly.

This is closer protocol matching, not exact reproduction: exact paper split IDs, checkpoint-selection rule and repeat seeds remain unknown. The released author test cache overlaps our training split, so our own held-out test graphs were used. Both graph ordering/preprocessing and training choices have previously documented departures. The user-selected1,500-epoch budget is not a verified paper training budget.

## What we can claim

The corrected implementation still has a serious generalization problem at this budget. It improves some structural MMD statistics while memorizing training prefixes and becoming overconfident on held-out edges. No newly introduced loss/evaluation bug was found that explains the explosion; the exact-zero reduction defect remains worth fixing separately and validating without changing this frozen result. The measurements do not justify saying the paper method cannot work or its numbers are impossible. They justify documenting the unreproduced gap, the inherited lookup bug, mixture collapse, sampler/likelihood differences and unresolved protocol details.

Potential next steps, not run here: validation-based early stopping, calibrated edge logits evaluated on a separate held-out split, mixture-collapse diagnostics/regularization, and matched repeated training seeds after carefully isolated fixes. Any training intervention requires a new controlled experiment.

## Evidence files

- loss-diagnostics.json: 14 checkpoint/split/mode conditions, independent loss arithmetic and per-graph predictions.
- gating-diagnostics.json: mixture-weight interventions and component counts.
- selection-before-test.json: predeclared selection and test hashes.
- paper-test-scores.json: test scores, both draws, selected steps and real calibration.
- diagnose.py and gating_probe.py: reproducible forward-only analysis; frozen source hashes verified at startup.
