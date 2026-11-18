# HiGen reproducibility and scaling assessment

Evidence snapshot: **11 November 2026, 11:55 CET**. The matched 40-vs-40 test evaluation below was frozen at 11:24 CET. This investigation performed source inspection, read-only W&B/Piz queries, cached-data collation, graph statistics, analytic likelihood calculations, and resampling of existing outputs. It launched no training and changed no production model, checkpoint, or existing run.

**Assessment.** The evidence supports a failure to reproduce the complete reported SBM metric profile, severe held-out objective deterioration, shortcomings in the evaluation protocol, and a confirmed inherited implementation bug. It does **not** support the broader claims that hierarchical graph generation cannot work, that HiGen necessarily fails on every reported dataset, or that the paper's numbers are statistically impossible or fabricated. A corrected implementation has not been tested, only one training seed is represented, and the longer scaling controls are unfinished.

The defensible research claim is:

> Under our documented disjoint SBM protocol, the released-derived implementation exhibits severe leaf-community overfitting and inconsistent agreement between its optimized objective and generated-graph statistics. Data expansion and weight decay reduce objective overfitting without consistently improving the reported generation metrics. Reproducibility is limited by a confirmed batching defect, paper/code sampling differences, overlapping released validation caches, and underspecified evaluation/model-selection choices. These findings challenge the robustness and evidential interpretation of the benchmark results, but do not establish impossibility of the method or implausibility of the published numerical values.

## Verified empirical evidence

W&B project: `zhuraa-usi-universit-della-svizzera-italiana/higen-reproducibility`; exact filter: `group=sbm-scaling-piz-1g-73651`. `wandb.Api().runs`, `scan_history`, run config/summary, and logged-artifact inventory returned exactly five runs. There are 24/24/24/38/12 evaluated checkpoints in R1/R2/R5/R9/R10, including initialization. Each common checked history value exactly matched Piz's saved history (maximum absolute difference zero). Finished runs expose history artifacts; no additional evaluation-table artifacts were found. The actual histories, rather than their artifact names, were read.

Readout keys: `train/nll`, `train/eval_nll`, `validation/nll`, `validation_audit/nll`, and `validation/mmd_{degree,clustering,4orbits,spectral}_x1000`. Local per-graph records additionally expose the component losses and generated-graph structure. The five live core source hashes match the inspected local model, data collation, training worker, step loop, and monitor.

| Run | Treatment | Evaluation step | Train objective, eval mode | Validation, 32 graphs | Audit, 512 graphs | State |
|---|---|---:|---:|---:|---:|---|
| [R1](https://wandb.ai/zhuraa-usi-universit-della-svizzera-italiana/higen-reproducibility/runs/a835d39f) | 128 train graphs, no weight decay | 96,000 | 0.211 | 3.972 | 3.992 | Finished |
| [R2](https://wandb.ai/zhuraa-usi-universit-della-svizzera-italiana/higen-reproducibility/runs/7d09a4a0) | 128 graphs, Adam weight decay 1e-4 | 96,000 | 0.678 | 1.314 | 1.337 | Finished |
| [R5](https://wandb.ai/zhuraa-usi-universit-della-svizzera-italiana/higen-reproducibility/runs/27f8f293) | 1,280 graphs, same update budget as R1 | 96,000 | 0.841 | 1.133 | 1.139 | Finished |
| [R9](https://wandb.ai/zhuraa-usi-universit-della-svizzera-italiana/higen-reproducibility/runs/82746e12) | Continue R5 toward 960,000 total updates | 273,600 | 0.591 | 1.836 | 1.802 | Running; 277,248 training updates observed |
| [R10](https://wandb.ai/zhuraa-usi-universit-della-svizzera-italiana/higen-reproducibility/runs/bfb85248) | 1,280 graphs, effective batch 20 | 38,400 | 0.624 | 1.374 | 1.396 | Running; 42,944 training updates observed |

R10 averages gradients from ten physical batches of two. Its BatchNorm statistics therefore correspond to batch two, not a physical batch of twenty. R5 and R9 are one continuous training trajectory, not independent replications. All workers use training seed 1234. Three graph-sampling seeds do not measure training-seed uncertainty. R3/R4 are not in this Piz cohort; the proposed reduced-width experiment cannot be treated as completed evidence.

**R1 has a broad generalization problem, not merely an unfortunate small validation set.** Its best validation objective is 1.066 at 1,280 updates, versus 3.972 at 96,000. Independent audit loss closely follows this: 1.057 to 3.992. At the end, median graph loss is 3.991 on validation and 3.992 on audit; the effect is not explained by a few extreme graphs. Conditional graph-bootstrap intervals for the final means are approximately [3.877,4.076] and [3.960,4.025]. These intervals condition on the trained model, fixed prefix sampler, and available graph collection; they are not training-replication intervals.

The component responsible is leaf-community prediction: final R1 train/validation/audit component losses are **0.0891 / 7.4414 / 7.5905**. The leaf-bipartite component is **0.27794 / 0.27575 / 0.27227**. The total objective averages levels, so these component values should not be interpreted as additive contributions without that factor.

**Regularization and data reduce objective overfitting, but do not produce a consistent generation improvement.** R2 reaches its best validation objective 1.004 at 9,600 updates; R5 reaches 0.980 at 28,800. R9's primary minimum remains in the R5 prefix. R10 reaches its minimum 0.984 at 4,800 updates. Equal updates are not equal graph exposures for R10; equal updates on the larger dataset are also fewer dataset epochs. The expanded training collection changes the empirical root prior as well as the examples seen by the neural decoder.

At R1, validation loss and the four validation discrepancies move in opposite directions over much of training. Across the saved nonzero checkpoints through 96,000, descriptive Spearman correlations with validation loss are -0.866 (degree), -0.802 (clustering), -0.868 (orbit), and -0.532 (spectral). These correlated time-series observations are descriptive, not independent hypothesis tests. The evidence is incompatible with using rising validation loss alone as proof that all aspects of sample quality deteriorate.

![Live metric dynamics](../../../exp/reproducibility-analysis-20261111/live_dynamics.png)

**The inter-community likelihood is approximately the uniform-allocation baseline.** For a block with M candidate edges, m observed cross-edges and counts y, uniform multinomial NLL is `m log M - log(m!) + sum log(y_e!)`. Calculating this from existing validation graphs, using simple binary edges, gives a repository-normalized mean of 0.2757513 before the implementation's tiny epsilon corrections. R1, R2, R5 and R10 final per-graph scores differ from this baseline by less than 2.7e-6. This is strong evidence that their observed likelihoods offer essentially no advantage over uniform allocation in that branch. A single likelihood value does not uniquely determine predicted probabilities, so this does not prove all logits are identical or establish a feature-collapse mechanism. Uniform cross-edge probabilities are plausible under a homogeneous SBM with known planted blocks; Louvain's recovered partitions need not share that exact conditional law. R9 at 273,600 worsens to 0.327526; one validation graph accounts for about 84% of its mean bipartite increase, while the audit set shows a smaller deterioration. These are secondary to the much larger leaf-community gap.

## Comparison with the published scores

Section 5 and Appendix D describe 200 SBM graphs and an 80/20 train/test split. The released YAML specifies 40 generations. The paper does not establish the exact Table 1 generation seeds or averaging/model-selection procedure. The existing rescore uses the released statistic with **40 generated graphs against 40 held-out test graphs**, averaging two disjoint 40-graph subsets of each checkpoint's saved 96 outputs. Estimator checks agreed with the released distance code within 5.4e-15.

All entries below are the reported squared-discrepancy statistic multiplied by 1,000. The table reports predefined latest checkpoints, not a claim that each latest checkpoint is the best validated model.

| Model/reference | Updates | Degree | Clustering | Orbit | Spectral |
|---|---:|---:|---:|---:|---:|
| Paper HiGen, SBM | — | 1.90 | 49.80 | 35.20 | 4.60 |
| Local real-vs-real, same test protocol | — | 3.16 | 50.17 | 42.17 | 5.92 |
| R1 | 96,000 | 3.44 | 51.67 | 50.02 | 7.48 |
| R2 | 96,000 | 15.26 | 54.97 | 106.38 | 8.46 |
| R5 | 96,000 | 23.66 | 56.00 | 79.51 | 10.75 |
| R9, earlier frozen test snapshot | 268,800 | 25.29 | 56.14 | 93.14 | 12.25 |
| R10 | 38,400 | 31.33 | 56.86 | 105.29 | 12.34 |

R1's validation-MMD-selected checkpoint at 86,400 scores 4.09 / 50.79 / 54.22 / 7.99. Its validation-objective-selected checkpoint at 1,280 scores 15.19 / 56.71 / 124.69 / 7.32. Thus the selection criterion substantially changes the conclusion. The released evaluator stores separate validation-optimal checkpoints for separate metrics, and also appends a test-optimum row to its output. That does not demonstrate that Table 1 was selected using test scores; it makes the missing published selection procedure consequential. Comparing separate per-metric optima to one fixed checkpoint is not equivalent.

The local test split differs from the authors' split. The prior topology audit found 30 of the authors' 40 test graphs in our regenerated training split, so blindly evaluating on their test cache would contaminate this comparison. Conversely, the current audit of released ZIP entries found **40/40 SBM validation files identical to training files**, and **112/112 Enzyme validation files identical to training files**. The released runner explicitly uses `graphs[:num_train]` and `graphs[:num_dev]`, confirming overlapping validation. Its own test files do not duplicate its own training files. The distinction matters: this is demonstrated validation contamination and model-selection uncertainty, not demonstrated leakage of the authors' test set into their training.

**The paper's numbers are not shown to be improbable.** Using 1,000 different 40-graph subsets of our 128 real training graphs against the fixed 40 test graphs gives central 95% resampling ranges of [1.05,8.51] degree, [48.71,51.16] clustering, [27.78,58.98] orbit, and [4.79,7.99] spectral, all multiplied by 1,000. The first three paper scores lie inside these empirical ranges. The spectral score is somewhat lower than this particular reference distribution, but neither this split nor this real-subset sampler is the authors' trained-model sampling distribution. These ranges are not confidence intervals for the paper, p-values for misconduct, or attainable lower bounds. They show that our previous real-vs-real point estimates cannot justify declaring smaller published scores impossible.

## Problems with interpreting the metrics

The implementation computes

`D = mean K(real,real) + mean K(gen,gen) - 2 mean K(real,gen)`

including diagonal self-comparisons. For equal sample counts n and unit kernel diagonal, the deterministic diagonal contribution is `2/n`. If similarities between distinct graphs are close to zero, the entire statistic approaches that contribution even when the graph collections are quite different. This is a direct algebraic fact independent of whether the kernel is positive semidefinite.

On our actual 40 test graphs, mean off-diagonal clustering similarity is **0.00518**, versus a diagonal of one. For R1's 96 saved generated graphs it is 0.00527, and mean generated-to-test similarity is 0.00440. The 40-vs-40 diagonal contribution is **0.05**; for 32-vs-32 it is **0.0625**. This explains much of the apparent change from validation clustering around 0.064 to test clustering around 0.052 and why published scores cluster near 0.05. It does not mean every residual difference is noise or that the kernel is entirely useless. It does mean a score numerically close to 0.05 is weak evidence of distributional fidelity by itself. The audit comparison has yet another diagonal scale because it uses 512 reference graphs; its absolute score must not be compared directly to 32- or 40-reference scores.

There is a deeper issue: the released similarity is `exp(-(||x-y||_1/2)^2/(2 sigma^2))`. This Gaussian-on-TV function is not generally positive semidefinite. [O'Bray et al., ICLR 2022, section 4.2](https://arxiv.org/pdf/2106.01098) explicitly analyze this problem. Our calculations establish it on the present data: the 40-real-graph kernel matrices have smallest eigenvalues **-0.03727** for degree, **-0.01058** for orbit, and **-0.00884** for spectral. These are not floating-point noise. Consequently, this statistic does not automatically inherit standard RKHS-MMD guarantees of nonnegativity or distribution identification. Reproducing the released statistic remains necessary for benchmark comparison, but interpreting it as a rigorous distributional distance requires care. No negative published score or negative observed model score is being alleged.

Even a valid characteristic kernel on these features identifies only the feature distributions. Degree, clustering, orbit averages and spectra discard graph information and do not jointly establish novelty, coverage, correct inter-community dependence, or absence of memorization. Separate marginal scores do not verify the joint distribution of the four summaries. The paper also reports random-GNN metrics; those have not been reproduced in this scaling suite, so the evidence does not address the entire reported evaluation.

Existing generated outputs show meaningful structural differences despite superficially similar clustering discrepancies. R1's mean within-community density is 0.284 versus 0.306 in the original training graphs. R5 and the earlier R9 checkpoint are around 0.223. All 96 final cached graphs for each of the five inspected checkpoints have nonzero within-community budget errors; average R1 overshoot is 10.17 edges per graph. These measurements use the stored hierarchy's communities, not newly inferred planted labels, and comparison with fixed SBM probabilities is therefore approximate.

## Theory: sound identities, restrictive assumptions

**The multinomial grouping and stick-breaking identities are correct under their premises.** For fixed candidate categories, fixed partition of those categories and `W ~ Multinomial(N,p)`, conditioning on group totals gives independent multinomials within those groups. Allocating group counts by binomials and then distributing within-group counts is also a valid factorization. The proofs do not establish that arbitrary nonnegative integer graph weights with a fixed total have a multinomial law. Fixed total alone is insufficient.

A counterexample makes that limitation clear. Let two groups each have total one. With probability one half both choose their first category; otherwise both choose their second category. The group totals are fixed, but the groups remain perfectly dependent. Therefore preserving edge budgets does not prove that independently generated communities or bipartites capture the data distribution. Shared latent graph type, motif preferences, geometric constraints, or coordination of connector nodes can survive conditioning on a coarse graph. The paper's Equation 2 explicitly introduces an approximation; its multinomial theorem does not remove the modeling assumption.

There is an additional conditioning issue: the elementary theorem treats the grouping as fixed. Louvain chooses groups from the same graph being modeled. Conditioning on the event that this particular partition was selected can impose constraints beyond its edge totals. The proof does not establish that those selection constraints disappear. A learned reverse model can still be useful, but this requires empirical validation, not just the multinomial identity.

**Negative multinomial correlation is not a decisive objection.** Within one component and fixed N,p,

\[
\operatorname{Cov}(W_i,W_j\mid N,p)=-Np_i p_j,\qquad i\ne j.
\]

That is a conditional statement. For a mixture with fixed N and random component probabilities P,

\[
\operatorname{Cov}(W_i,W_j)=-N\,\mathbb E[P_iP_j]+N^2\operatorname{Cov}(P_i,P_j).
\]

The second term can produce positive covariance. Variable budgets, latent parent graphs, and autoregressive prefixes introduce further variation. HiGen uses mixtures and history-dependent parameters rather than one fixed multinomial over every graph edge; its principal leaf-community model in these runs is a mixture of Bernoullis. Thus fixed-multinomial negative covariance cannot be transferred to the complete model.

Nor should we assume SBM edges must have positive conditional dependence. In the ordinary homogeneous SBM, distinct edges are independent given planted labels and connection probabilities. Conditional on a fixed number of binary edges in one homogeneous block, they are sampled without replacement and exhibit negative dependence. Positive aggregate correlations caused by varying graph sizes or densities are a different conditioning regime. A useful covariance diagnostic would align candidate variables and condition on budgets, sizes and relevant latent structure; pooling unrelated edges across differently sized graphs would not test the model restriction.

**Support mismatch is a sharper issue.** A multinomial allocates count mass with replacement and permits counts greater than one; a simple graph has binary edges. Normalized sigmoid changes probabilities, not this support. For binary edges at a fixed budget, the natural distribution has a cardinality constraint. HiGen's Bernoulli community variant avoids repeated edge counts but does not enforce the exact budget; the paper explicitly acknowledges cardinality-constrained modeling as future work. This is a real relaxation, not a proof of impossibility. It fits the observed budget overshoot.

**The hierarchical likelihood should not be overinterpreted.** Deterministic recursive coarsening justifies augmenting training graphs with their hierarchy. However, a learned reverse decoder is not explicitly constrained to generate only children whose Louvain re-coarsening equals the sampled parent. In that situation, the probability of one annotated hierarchy is not automatically the marginal probability of the final unlabeled graph; the latter involves possible hierarchies/orderings. This is an interpretation issue for exact likelihood claims, not a demonstration that hierarchical generation is invalid.

**The scalability bound is conditional.** Appendix C.2 assumes linear-cost GNN blocks, sparse graphs and sufficiently small communities. The actual SBM branch uses ordinary dense attention. Bipartite candidate-edge counts are sums of products of community sizes and may be much larger than the observed edge count. A sparse leaf graph does not by itself ensure sparse coarse graphs at every level. The claimed reduction in sequential decisions is useful, but does not establish unconditional linear runtime or memory. Increasing the number of training graphs from 128 to 1,280 tests data efficiency; it does not test scaling to the paper's largest graph sizes. Protein, Ego and point-cloud failures cannot be inferred from this SBM suite.

## Implementation findings and fidelity mapping

**Confirmed inherited batching bug.** `model_higen.py:606` indexes concatenated parent features as `parent_graph.x[g_batch.part_id]`. `utils/higen_data.py:594-596` offsets `parent_node_id` when concatenating source graphs, but leaves `part_id` local. The correct parent reference is therefore different for every source graph after the first.

A CPU-only collation of cached `sbm150` and `sbm145` demonstrates this directly. Their root features [node count, edge budget, depth] are [61,287,2] and [104,573,2]. The second graph has `part_id=0` but globally offset `parent_node_id=1`; the current graph-level context reads [61,287,2] instead of [104,573,2]. The active `cat72` path feeds it to the coarse mixture and binomial/self-weight heads (`model_higen.py:649,1394,1405`). The per-edge path uses the correctly offset identifier. The leaf Bernoulli head does not directly consume the erroneous graph-level context, so this discovery does not explain away the measured leaf generalization gap.

The defect exists in the released source history and in the frozen source running on Piz. Training uses physical batch two, while the monitor and generation process one source graph at a time. It is sufficient to prevent treating these runs as a clean falsification of a correctly implemented method. The production implementation remains unchanged.

**Frozen-checkpoint follow-up, 11 November:** A separate local comparison of six checkpoints isolated the lookup correction without retraining. Across 32 validation graphs per checkpoint, coarse paired-batch NLL decreased by 0.47–30.40% under the fixed matching; mean absolute expected-allocation changes in the affected second position ranged from 2.41 to 9.22 edge-weight units. All 192 full-model single-graph validation comparisons were exactly unchanged. All 48 paired generated hierarchies were identical, and all four recomputed MMD differences were zero. Generation used a common original-128 root prior to isolate lookup equivalence, rather than reproducing each large-data run's production prior. Thus the bug changes training-batch conditioning but is not a direct artifact in the existing single-graph evaluation path. Its lasting effect on learned weights cannot be measured by this post-hoc correction. See the [complete diagnostic report](../batching-lookup-diagnostic-20261111/analysis.md) for controls, per-graph results, limitations and reproducible code. Running jobs and W&B records were untouched.

Other confirmed mappings and limitations:

| Material choice | Paper / intended mechanism | Actual suite and implication |
|---|---|---|
| Hierarchy and ordering | Two-level Louvain, modified BFS | Regenerated BFSDC; exact author seed/partition choices not recovered |
| Capacity and optimizer | Width 128 SBM, eight GPS layers, 20 components, Adam 5e-4 | Verified active mapping; raw YAML contains fields subsequently overridden, so YAML alone is insufficient |
| Attention and encoding | Same/neighbor-community attention, eight nonzero Laplacian vectors, eight RW steps | Corrected mask and encodings in frozen suite; older attempt lacked the mask |
| Split | 80/20 with validation taken from training portion | Our disjoint 128/32/40; released caches use 160 training with overlapping 40 validation |
| Extra data | Not paper benchmark | 1,152 added training graphs plus independent 512 audit graphs; documented generator and largest-component retention |
| Input shape/caps | Not fully specified | Common input width 201, generation caps [6,201], verified W&B specification and step loop |
| Batch and numerical choices | Exact batch details not established | Physical batch two, no AMP, TF32 allowed; R10 accumulation does not reproduce batch-20 BatchNorm |
| Loss | Paper gives likelihood sums and sampled-row estimates | Edge-normalized, sampled-prefix, level-averaged objective; root-prior term absent; not exact graph NLL |
| Sampler | Algorithm 2 categorical mixture and ancestral count draws | Argmax mixture, binomial mode, best-of-50 multinomial draws |
| Leaf stopping | Budget conservation motivates hierarchy | Bernoulli `NumEdges` stops when count is strictly greater than budget; per-step Bernoulli overshoot also possible |
| Root prior | Paper pseudocode samples edge count | Joint training-statistic resampling of node count, budget and depth; legitimate empirical conditioning, but a richer prior |
| Checkpoint choice | Table 1 procedure unspecified | Primary minimum validation objective; separate rank-sum selection retained; both differ from per-metric optima |

The optimized quantity uses up to 50 sampled prefixes per source graph level, drops empty/disallowed rows, applies community-size and inverse-leaf-edge weighting, excludes zero-valued entries in some averages, and averages the hierarchical levels. Multiplying retained nonempty-row means by full community size also changes weighting relative to an exact sum including zero first rows. The deterministic evaluation protocol makes it useful for within-run comparisons, but it is not a calibrated full-graph probability or directly comparable to another model's NLL.

The monitor correctly restores model modes and RNG state; optimizer updates are not advanced by validation. Raw online `train/nll` additionally differs through fresh prefixes, dropout and BatchNorm. The comparable training column above is `train/eval_nll`. No future-target topology leakage was demonstrated in the inspected embedding paths: community features use available prefixes, and bipartite features use communities before target cross-edges are supplied. Ground-truth parent conditioning during training is legitimate teacher forcing, although generation uses predicted parents and therefore introduces exposure mismatch.

Earlier saved-checkpoint diagnostics already compared the released sampler to direct ancestral draws. On the old epoch-1000 model, ancestral sampling worsened mean validation discrepancy on all four reported statistics, with little spectral change. That rules out presenting the sampler mismatch as an established simple explanation or fix. It remains a real paper/code mismatch.

## What can be concluded and what remains open

| Claim | Assessment |
|---|---|
| The inspected implementation has a serious defect | Supported by exact collation/index evidence |
| R1 badly generalizes its leaf-community objective | Supported on both 32- and 512-graph held-out collections |
| More data or weight decay reliably improves every sample metric | Contradicted by the observed comparisons |
| More data delays/reduces objective overfitting | Supported in this seed/configuration, not yet a general law |
| Our recorded runs reproduce the complete paper SBM profile | No |
| Clustering near the paper value proves a good graph distribution | No; substantial diagonal contribution and feature limitations |
| The paper's numbers are impossible or statistically implausible | Not established; a justified probability model for that assertion is absent |
| Multinomial negative covariance proves HiGen cannot model positive dependence | Incorrect for the full conditional mixture/autoregressive model |
| HiGen cannot work at the reported dataset sizes | Not established by this confounded, single-seed SBM evidence |
| The main probability identities are algebraically invalid | No; the unsupported step is extending their premises to arbitrary graph distributions |

The most informative bounded follow-up would use an existing checkpoint to replace only the parent-context lookup at inference and inspect coarse logits/predictions under single-graph and paired-graph evaluation. Holding weights and inputs fixed, the corrected lookup should eliminate dependence on the other graph's root statistics in that path. This would quantify the verified mechanism without training. A full claim about the corrected method would eventually require controlled retraining, but none was performed or requested here. A separate saved-sample re-evaluation using valid kernels, with bandwidths chosen independently of model ranking and reference-count-matched uncertainty, could strengthen the distributional assessment without generating new graphs.

## Evidence files

- `live_wandb_snapshot.json`: exact five-run query, config, summaries, metric keys, artifact inventory, checked evaluation histories and online-training counts.
- `live_piz_snapshot.json`: scheduler state, core hashes, evaluation/training histories and selected per-graph records.
- `run_summary.csv`, `evaluation_history.json`, `live_dynamics.png/.pdf`: derived live comparison.
- `parent_context_index_diagnostic.json`: actual two-graph batching counterexample.
- `uniform_bipart_diagnostic.json`: analytic baseline comparison.
- `saved_graph_diagnostics.json`: cached graph statistics, kernel eigenvalues and conditional resampling ranges.
- `analyze_saved.py`, `summarize_live.py`, `collect_remote.py`: analysis/collection code; no training or generation entry point is invoked.
- `../piz-sbm-production/paper-protocol/`: prior frozen 40-vs-40 scoring protocol, selections, estimator verification and original generated-graph archive.

Primary references: [HiGen paper and appendices](https://arxiv.org/html/2305.19337), [released implementation](https://github.com/Karami-m/HiGen_main), [released evaluator](https://github.com/Karami-m/HiGen_main/blob/main/utils/dist_helper.py), [Gretton et al. on MMD](https://www.jmlr.org/papers/volume13/gretton12a/gretton12a.pdf), [O'Bray et al. on graph evaluation](https://arxiv.org/pdf/2106.01098), [SPECTRE's SBM generator](https://github.com/KarolisMart/SPECTRE/blob/main/data.py).
