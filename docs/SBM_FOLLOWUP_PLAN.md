# SBM follow-up: data, evaluation cost and attention mask

Date: 2026-11-08. This is a diagnostic and exploratory experiment plan, not a
claim of exact reproduction. The completed run and all its checkpoints remain
preserved. No new long training trial was launched for these checks.

## Can SBM be expanded?

Yes. The benchmark graphs are sampled from a stochastic block model, not
collected from a finite set of real objects. The official
[SPECTRE generator](https://github.com/KarolisMart/SPECTRE/blob/main/data.py#L197-L235)
uses uniform integer draws of 2-5 communities and 20-40 nodes per community,
both inclusive, with edge probabilities 0.3 within and 0.005 between
communities. This block performs no connectivity rejection. The
[HiGen paper, section 5](https://arxiv.org/html/2305.19337#S5) uses 200 such graphs.

Generate independent additional graphs from this process, rather than using
HiGen samples as new training targets. Keep the present validation/test IDs
fixed for a comparable data-size experiment, and store added training IDs,
seeds, raw graphs and preprocessing in a separate dataset directory. Apply the
same Louvain/BFSDC processing; do not replace Louvain clusters with the known
planted blocks. Local preprocessing retains the largest connected component
of disconnected inputs, so that policy also needs to stay explicit and fixed.

A larger training set is a useful test of the observed generalization gap,
but its results belong to a data-scaling experiment. More data is not a way
to claim the original 200-graph benchmark was reproduced. Because the current
test has already been examined across checkpoints, a fresh independent audit
holdout would be useful for a later final evaluation. Keep its sample-count
protocol separate: changing reference/generated counts changes biased MMD.

One possible follow-up is 128 versus 1,280 training graphs, holding architecture,
preprocessing, sampling and evaluation references fixed. At batch size 2 these
have 64 versus 640 optimizer updates per epoch. Thus 100 large-data epochs match
the update count of 1,000 small-data epochs. Report updates, graphs seen and
wall time as well as epochs; a 1,500-epoch cap alone does not bound compute
across dataset sizes. The loader currently hardcodes `sbm_200.pt`/200, and its
node-size limits must also be generalized before any expanded-data run.

## Distribution comparison

The 200 distinct cached graph IDs cover train/validation/test sizes 128/32/40.
The table contains graph-level means, not pooled node-level means.

| Statistic | Train | Validation | Test | Full collection |
| --- | ---: | ---: | ---: | ---: |
| Nodes | 104.54 | 101.34 | 102.38 | 103.60 |
| Edges | 509.08 | 479.28 | 481.38 | 498.77 |
| Mean degree | 9.570 | 9.319 | 9.195 | 9.455 |
| Mean clustering | 0.2776 | 0.2819 | 0.2743 | 0.2776 |
| Louvain communities | 3.508 | 3.531 | 3.575 | 3.525 |
| Density within Louvain communities | 0.3060 | 0.3119 | 0.3050 | 0.3067 |
| Density between Louvain communities | 0.01086 | 0.01280 | 0.01259 | 0.01152 |

These densities use the inferred Louvain partition, not the planted SBM
partition, and should not be equated directly with the generator probabilities.
The ECDF figure also includes spectral gap and triangles per node, with means,
standard deviations, medians and 10th/90th percentiles in the CSV.

Compared the observed splits with 2,000 random assignments of the same
128/32/40 sizes. Used graph-statistic two-sample KS distances and the four
production TV-kernel squared MMDs, including diagonal terms. Kernel bandwidths
and normalization match the evaluator. All four train/validation MMDs were
cross-checked against `utils.evaluate_metrics.evaluate` within 1e-12.

| Real-vs-real MMD | Train / validation | Train / test | Validation / test |
| --- | ---: | ---: | ---: |
| Degree | 0.001727 | 0.003320 | 0.001391 |
| Clustering | 0.039072 | 0.032740 | 0.054967 |
| Orbit | 0.030551 | 0.025625 | 0.040386 |
| Spectral | 0.005406 | 0.004544 | 0.007298 |

No comparison survives Holm correction within the 12 MMD tests or within the
27 scalar tests. Minimum adjusted p-values are 0.636 and 0.486 respectively.
The strongest unadjusted scalar difference is validation/test spectral gap
(p=0.018); train/test triangles per node has p=0.044. Train/test degree MMD is
at approximately the 95th percentile of random-split distances (p=0.053).
These are mild imbalances worth reporting, not convincing evidence of a large
distribution shift. Small samples still limit power to detect differences.

Whole-collection comparisons are descriptive because the collection contains
each split. They are not independent holdout tests. Their MMDs are in
`exp/sbm-split-distributions/whole_collection_mmd.csv`.

Artifacts: `exp/sbm-split-distributions/` contains the ECDF PNG/PDF, raw per-graph
statistics and IDs, summaries, all permutation comparisons and results JSON.
Source: `analyze_sbm_split_distributions.py`.

## Measured evaluation cost

The baseline timing uses the saved width-128 epoch-1000 checkpoint on the
current RTX 4070 Ti, no AMP, cached data and two CPU threads per numerical
library. It reuses one loaded model for three sampling seeds and synchronizes
CUDA around timings. Model loading/import/setup takes about 6 seconds.

| Operation | Seconds |
| --- | ---: |
| Validation objective on all 32 real graphs | 4.57 |
| Training objective reevaluation on all 128 real graphs | 16.78 |
| Generate 32 graphs, mean over three seeds | 28.68 |
| Convert graphs and compute four MMDs, per seed | 1.71 |
| Validation objective plus one 32-graph sampling replicate | 34.97 |
| Validation objective plus three replicates | 95.76 |
| Same, including comparable training-objective reevaluation | 112.54 |

Original training epochs have median 29.875 seconds and mean 30.227 seconds;
the first 1,000 averaged 31.332 seconds. Sampling dominates evaluation cost.
Using 30 seconds per training epoch, every-20-epoch evaluation adds about 6%
with one sampling seed, 16% with three, or 19% with three plus full training
objective reevaluation. These are overheads relative to training time, not
fractions of total elapsed time. Separate evaluator processes, disk I/O,
checkpoint loading and model-dependent generation length can add overhead.

The masked-model timing gives 4.50 seconds for validation objective, 16.70
seconds for comparable training objective, 27.27 seconds per 32-graph
generation, and 1.76 seconds for conversion plus MMD per seed. Totals are
33.53 seconds for one seed, 91.58 for three, or 108.28 with full training
objective reevaluation. Every-20-epoch overhead is approximately 5.6%, 15.3%
or 18.0%, respectively, relative to 30-second training epochs. These separate
timing runs do not establish a speedup from masking. Timing old weights with
a newly enabled mask does not measure the quality of a model trained from
scratch with that mask.

At this rate, 1,000 epochs plus both objective reevaluations and three-seed
MMD every 20 epochs takes roughly 9.8 hours per configuration; 1,500 takes
14.8 hours. These are estimates, excluding an initial evaluation and assuming
the same training/generation cost. Width and the learned output distribution
can change actual cost.

Sources: `benchmark_sbm_evaluation.py`, `exp/sbm-evaluation-timing-baseline.json`
and `exp/sbm-mask-checks/`.

## Attention mask implementation and experiment controls

[Appendix C.1](https://arxiv.org/html/2305.19337#A3.SS1) restricts the bipartite
Transformer to nodes in the same community or a neighboring parent community.
`utils/attention.py` implements that rule from parent edges and globally
offset parent-community IDs. It never reads target leaf-edge labels. A
shared entry point in `model_higen.py` supplies the mask for training, joint
generation and autoregressive bipartite generation. `utils/layer/gps_layer.py`
retains the original separate branches: Transformer masks padding only;
BiasedTransformer consumes the structural mask, excludes padding keys and
keeps discarded padding-query softmax rows finite. Both boolean blocking masks
and additive masks with negative infinity are supported. Parent GPS uses the
original no-bias padding fallback.

Both SBM candidate configs select `CustomGatedGCN+BiasedTransformer` and enable
`model.mask_bipart_attention: true`. Training W&B metadata records the flag and
effective layer type. Plain-Transformer historical configs without the flag
retain unmasked behavior. A requested community mask with plain Transformer
raises an error instead of being silently ignored. No parameter shape changes are
introduced. This corrects an architectural fidelity gap; it is not evidence
that the mask alone resolves the plateau. Most current coarse graphs are
nearly complete, so its restrictions are often inactive.

Six unit tests check community adjacency, padding, parent-ID offsets,
target-label independence, exact zero forbidden attention, finite gradients,
one-layer feature isolation, the common model entry point, legacy opt-out,
separate-branch behavior, boolean/additive masks, padded-query repair and the
no-bias fallback needed by parent GPS. Generation integration checks also
assert that BiasedTransformer actually receives a mask in both generation modes.
The CUDA integration check runs one complete training epoch at both widths,
then full validation, checkpoint reload and both generation paths. Smoke
losses and generated graphs are implementation checks, not benchmark results.
The first implementation's four unit tests passed locally and on the instance.
Its checks, before restoring the original branch distinction, included both full training
epochs, full validation passes and three generated graphs in each generation
mode completed without non-finite losses or gradients. Peak allocated CUDA
memory was approximately 1.18 GB at width 64 and 2.48 GB at width 128. The
masked benchmark also strictly loaded the preserved epoch-1000 checkpoint.
The isolated instance workspace is `/workspace/higen-sbm-mask-20261108`;
the supervised checks completed with `MASK_CHECKS_COMPLETE`. Raw records and
logs were copied locally to `exp/sbm-mask-checks/`.

After restoring the original branch distinction and selecting BiasedTransformer,
all six unit tests passed locally and on the GPU instance. The effective-config
preflight confirmed the same disjoint splits. Both widths again completed one
training epoch, full validation, checkpoint reload and both generation modes.
Forward hooks verified that each generation mode received nontrivial masks.
The builder exactly matched the original mask formula on all 160 train/validation
graphs in the current joint-all protocol: 1,956,698 real node-pair decisions,
zero differences. The new timing was 95.37 seconds for validation objective
plus three sampling replicates and four MMDs, or 112.93 seconds including
comparable training-objective reevaluation (about 18.8% overhead every 20 epochs
relative to 30-second training epochs). These timings have ordinary run-to-run
variation. Current records and source hashes are in `exp/sbm-biased-checks/`,
with a concise account in `exp/sbm-biased-checks/verification.md`. Previous
records and the completed run remain preserved.

The later two-epoch concurrency check verified two width-128 jobs at 34-35
seconds per epoch each, and the planned width-64 plus two width-128 jobs at
37-39 seconds each. All three also completed concurrent objective evaluation,
32-graph generation and MMD without memory errors. The sampled triple GPU
memory peak was 5.35 GiB; summed individual peak PyTorch reservations were
7.30 GiB before CUDA context overhead. Three processes are verified, not a
tested hard maximum. For 1,500 epochs per configuration and three-seed
validation every 20 epochs, plan approximately 20-24 hours to finish all
three together versus roughly 45 hours serially. This assumes each process
reuses its own GPU model for evaluation. The concurrency measurements are
short and evaluation timing was extrapolated from one sampling seed; the
historical first-1,500-epoch training time and the prior three-seed evaluation
measurements provide additional calibration. Full evidence and assumptions
are in `exp/sbm-concurrency-report/forecast.md`. These forecasts use the
existing 128 training graphs and must be revised for expanded data.

For a controlled follow-up, use:

| Trial | Width | Adam weight decay | Mask | Purpose |
| --- | ---: | ---: | --- | --- |
| New control | 128 | 0 | On | Isolate mask correction against completed run |
| Capacity | 64 | 0 | On | Compare width with masked control |
| Regularization | 128 | 1e-4 | On | Compare weight decay with masked control |

Read the setting mapping and remaining ambiguities in
`PAPER_CONFIGURATION_AUDIT.md`. Width 128 is the paper's main SBM setting;
Appendix D.1 describes reduced width 64, while its table caption says 62.
Weight decay 1e-4 is exploratory. Keep other effective settings fixed and
verify each trial's dimensions, split manifest and optimizer before execution.

Start with 1,000 epochs per configuration and a ceiling of 1,500. This is
reasonable for an early-trend/generalization comparison, not proof of final
convergence or a paper-prescribed budget. Evaluate at epoch 0 and every 20
epochs, producing 51 observations through 1,000 and 76 through 1,500. Log
ordinary training loss each epoch, plus fixed-prefix train/validation
objectives in evaluation mode and validation MMD from three fixed sampling
seeds. Preserve/restore training RNG and model mode around in-process checks,
or isolate evaluation so it cannot alter the training trajectory. Cost estimates
assume an evaluator reuses its loaded model rather than starting three new
sampling processes for every checkpoint.

Use the declared validation-only sum-of-MMD-ranks selection rule. Compare
seedwise MMD values and their variability; do not extend a run because a noisy
last point happened to improve. Extend toward 1,500 only when validation still
shows a consistent useful trend. Keep test evaluation for the selected
checkpoint in the next trials. The historical test curves remain diagnostic
evidence and should not become a checkpoint-selection rule.
