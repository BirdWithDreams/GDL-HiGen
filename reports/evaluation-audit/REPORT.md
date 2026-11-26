# Phase 1 findings: evaluation methodology audit

## Main conclusion

The archived evaluations are **internally consistent and reproducible**, but degree/clustering scores alone do not establish trustworthy overall generation quality or a cross-dataset difficulty ranking. This audit found a mathematical kernel defect, substantial size/density/motif errors hidden by marginal scores, and simple baselines competitive with HiGen on several reported statistics. Historical results are preserved; their interpretation needs these qualifications.

No models were trained, HiGen graphs regenerated, checkpoints changed, datasets regenerated, or decoder settings altered. All new code/results are isolated here. There were no missing required artifacts.

## Coverage and controls

- **24 historical final-epoch-30 runs:** WS p=0, 0.1, 1; BA; IMDB A/B/C/D, three seeds each. These are the primary common-budget comparisons.
- **91 existing extended checkpoints:** WS p=0 (37), IMDB A (28), IMDB B (26). Every saved numeric evaluation was included, without selecting attractive checkpoints. See [inventory](results-v2/inventory.json) and [all per-run metrics](results-v2/higen-per-run.csv).
- **6,900 evaluated artifact instances**, including repeated checkpoints and epoch-30 archives. These are not 6,900 independent experiments or unique graphs.
- Original 84/12/24 source-ID boundaries were preserved. Canonical source caches and all 600 source hierarchies passed topology/weight checks. IMDB variants have identical source IDs, raw signatures and split indices. Across seeds/checkpoints within a condition, the same 24 references are used; across graph families the references appropriately differ.
- Every one of the 115 original degree/clustering scores and node-count W1 values reproduced within **1e-12**. Sampling metadata shows one seed initialization and continuous RNG across each 60-output run; generation-statistic fitting IDs are training-only.
- SHA-256 verification confirmed **1,126 guarded inputs unchanged**. Ten complete baseline sets (one seed per family/method, 600 graphs) replayed exactly, including selected source IDs and switch diagnostics. See [verification](results-v2/verification.json).

## A substantive kernel problem

The research studies consistently used normalized per-graph degree/clustering histograms, Gaussian squared-TV kernel with sigma=1, 100 clustering bins, and a biased V-statistic including diagonal terms. The older `eval_helper.py` clustering function instead uses sigma=0.1 and filters empty predictions; its optional size-matching helper is also different. Those paths were not used for the archived research numbers or this audit.

**The research kernel is not positive semidefinite in general.** Four valid simple graphs give the original helper's *biased* degree “MMD²” as:

`1 + exp(-1/2) - 2 exp(-1/8) = -0.1584631455`.

The normalized degree histograms are `[1/2,1/2,0,0]`, `[0,0,1/2,1/2]`, `[1/2,0,1/2,0]`, `[0,1/2,0,1/2]`, with the first two compared against the last two. Actual graph definitions are in [kernel-counterexample.json](results-v2/kernel-counterexample.json). A valid PSD kernel's biased MMD² cannot be negative. This is not the familiar possibility of a negative **unbiased** estimator.

The issue is also present in the research data: **632 of 740** checked Gram matrices have eigenvalues below -1e-9. Two real-real biased degree scores are negative and reproduce with the original helper: WS p=0.1 resample 18, **-0.00006369**; BA training-versus-test resample 13, **-0.00010047**. The most negative matrix eigenvalue is **-0.41368**. See [kernel summary](results-v2/kernel-summary.json), [matrix diagnostics](results-v2/kernel-gram-diagnostics.csv), and [plot](results-v2/plots/kernel-definiteness.png).

We retain “MMD²” as the historical field name, but these values should be interpreted as **descriptive kernel discrepancies**, without assuming nonnegative RKHS-distance guarantees. No values were clipped and no kernel was replaced. All historical model scores happen to be positive; positivity does not repair the general kernel defect.

Even apart from definiteness, TV ignores the distance between histogram bins. The sigma-1 score has upper bound **0.78694**; the regular-ring clustering score is near that ceiling. A small shift away from a point mass at clustering 0.5 can receive a strong penalty. Neither histogram identifies topology: a 12-cycle and two disjoint 6-cycles have zero discrepancy on both histograms. Details and units are in [METHODOLOGY.md](METHODOLOGY.md).

## Calibrated primary comparison

Both random baselines use only training graphs. ER samples empirical training `(node count, density)` pairs and draws `G(n,p)`. Degree switches randomize a training exemplar with 20 attempted edge switches per edge, preserving its exact degree sequence, size and edge count. Each baseline uses **five seeds and 60 graphs per seed**. Twenty reproducible disjoint 24/60 training partitions provide real-real calibration, with another twenty comparisons against fixed held-out references per dataset.

Below are mean historical scores; each pair is **degree / clustering**. Model means use three training seeds; baseline means use five simulation seeds. Full mean ± sample SD and individual dots are in the [comparison table](results-v2/comparison.md) and [figure](results-v2/plots/calibrated-comparison.png).

| Dataset | HiGen epoch 30 | ER | Degree switches | HiGen node W1, nodes |
|---|---:|---:|---:|---:|
| WS p=0 | 0.6723 / 0.7633 | 0.4915 / 0.7160 | 0.0000 / 0.7561 | 12.00 ± 8.00 |
| WS p=0.1 | 0.2514 / 0.3149 | 0.1963 / 0.3940 | 0.0008 / 0.4717 | 3.67 ± 1.15 |
| WS p=1 | 0.0289 / 0.0268 | 0.0206 / 0.0142 | 0.0016 / 0.0060 | 2.33 ± 1.15 |
| BA | 0.0851 / 0.0611 | 0.1316 / 0.0473 | 0.0011 / 0.0062 | 3.33 ± 1.53 |
| IMDB A | 0.2457 / 0.2057 | 0.0453 / 0.3088 | 0.0123 / 0.2924 | 4.81 ± 0.74 |

Observations and supported interpretations:

- **WS p=0 remains poorly reproduced.** Real-real scores are zero because all sources are the same ring lattice, not because 120 distinct regular structures were learned. HiGen also has large size, degree and triangle errors. The finding is not explained away by empirical reference-sampling noise.
- **Low WS p=1 scores are not evidence of superior learned organization by themselves.** ER scores lower on both histograms. The degree-conditioned baseline is close to real-real degree variability by construction. All WS conditions have the same n=30 and E=60, so their ER samples are identical under matched seeds; only their evaluation references differ.
- **WS p=0.1 has a clustering advantage over these baselines in the mean**, but substantial model-seed variability remains (clustering score 0.3149 ± 0.1624). Its degree score is worse than ER's. Neither is a uniform whole-graph win.
- **BA degree fidelity beats ER in the mean**, consistent with capturing some degree heterogeneity, but does not beat the degree-conditioned control. ER has a slightly lower clustering-histogram score, whereas HiGen has a better mean-clustering W1 (**0.0962 versus 0.1372**). Different summaries can rank methods differently.
- **IMDB A's clustering-histogram score beats ER and switches**, but its degree, density and triangle fidelity do not. The switch baseline's mean-clustering W1 is **0.2776**, better than HiGen's **0.3235**, despite its worse clustering-histogram score. This is a concrete reason to report several metrics rather than one leaderboard.

ER connectivity is 63% for WS, 51.3% for BA and 99.3% for IMDB; no disconnected graphs were rejected. Switch samples happened to be connected throughout. HiGen connectivity is partly encouraged by its existing connected-generation setting, so 100% connectivity is not independent proof that global structure was learned.

## Size, density and triangle findings

Unpaired node-count W1 is reported instead of arbitrary indexed MAE. Absolute differences of mean node counts are separate fields. [Scalar table](results-v2/scalar-comparison.md) and [ECDFs](results-v2/plots/distribution-ecdfs.png) retain the distributions.

| Dataset | Real / generated mean N | Real / generated density | Real / generated triangles per graph |
|---|---:|---:|---:|
| WS p=0 | 30 / 42.00 | 0.1379 / 0.0577 | 30.00 / 2.03 |
| WS p=0.1 | 30 / 33.67 | 0.1379 / 0.0971 | 23.04 / 8.82 |
| WS p=1 | 30 / 32.33 | 0.1379 / 0.1135 | 6.25 / 6.61 |
| BA | 30 / 33.33 | 0.1287 / 0.0993 | 12.33 / 8.19 |
| IMDB A | 22.42 / 22.12 | 0.5230 / 0.2262 | 551.67 / 39.01 |

IMDB's similar mean size hides node W1 **4.81**; the mean absolute size difference averaged over models is **1.45**. Its training-real-versus-test size W1 already averages **3.43**, and the train-fitted random baselines average **3.51**. Some size discrepancy is finite-cohort/split composition, but HiGen's much larger density discrepancy (**0.2968**, versus approximately **0.061–0.062** for baselines) is not resolved by matching mean size.

Raw triangle W1 is **512.66** for IMDB A, versus **317.82** for switches and **347.56** for ER. These are size-sensitive heavy-tail diagnostics: the three highest-triangle test graphs contribute **66.3%** of test triangles, and training-real-versus-test triangle W1 already averages **248.63**. Thus the deficit is substantial descriptively, but 24 references cannot precisely characterize the population tail.

At WS epoch 300, mean generated N across seeds is **30.33**, yet average node W1 is **13.67**: opposing seed errors cancel in the mean. A seemingly correct average graph size is insufficient. All extended trajectories are shown [here](results-v2/plots/extended-trajectories.png); [size diagnostics](results-v2/plots/size-diagnostics.png) show mean error versus distribution error.

The binary projection itself explains part of the edge-budget interpretation: WS p=0 outputs retain mean weighted mass **60**, but only **47.31 positive binary edges**. IMDB A averages **78.07 weighted mass versus 49.38 binary edges**, with some weights as high as **143**. Positive-edge topology metrics deliberately discard multiplicity. This is an observed representation distinction, not a change to the decoder or proof of the mechanism causing poor triangles. See [per-sample weight diagnostics](results-v2/historical-weight-diagnostics.csv).

## Validity, diversity and structural overlap

All **6,900/6,900** evaluated leaves are nonempty, simple, undirected, loop-free, positive-integer weighted and connected. Weighted hierarchy consistency is weaker: **1,431/1,440 historical** and **5,338/5,460 extended** artifact instances pass. Every failed hierarchy remains in the denominator and every measurable leaf remains in topology metrics. Individual failures are retained in `runs.jsonl`.

Exact BLISS isomorphism finds one source topology for WS p=0; 120/120 for WS p=0.1, p=1 and BA; and **99/120 for IMDB**. IMDB has **74 distinct training topologies among 84 IDs**, **23 among 24 test IDs**, and **6/24 test graphs isomorphic to training graphs**. Identity splits are correct, but novel-structure generalization is more limited than source-ID counts imply. See [source table](results-v2/source-comparison.md).

Generated exact topology-class counts out of 60 samples, in training-seed order, are WS p=0 **44/10/47**; WS p=0.1, p=1 and BA **60/60/60**; IMDB A **55/60/56**, B **35/60/60**, C **43/60/60**, and D **50/60/52**. Per-run class sizes and labeled binary/weighted uniqueness remain in `runs.jsonl`; these counts describe diversity, not correctness or independence.

All 300 IMDB degree-switch samples were retained; **47 accepted no switches**. Mean switch acceptance is 14.1% for IMDB, versus 53.6–75.7% for synthetic families. Some dense degree sequences are rigid. The switch baseline is therefore an explicit degree-conditioned control, not a guarantee of uniform, independent or novel graphs. Its very low degree discrepancy is partly built in. High generated uniqueness is not automatically good for the one-topology WS p=0 target.

## Which earlier conclusions survive?

The descriptive WS score ordering is unchanged and is corroborated by mean-degree and mean-clustering W1: regular rings remain hardest for this configured pipeline. It is not a calibrated causal statement about hierarchy, nor proof of a universal ordering of dataset difficulty.

The **IMDB A/B clustering sensitivity survives an independent scalar check**. At epoch 30, mean-clustering W1 is **0.32351 for A versus 0.50572 for B**. Paired B−A increases are **0.37656, 0.12789, 0.04216** for seeds 51101/52202/53303. Node W1 improves under B for two of those seeds, so this clustering observation is not merely an increase in size error. It still bundles changes in hierarchy structure, membership, ordering and model-consumed tensors; triangle placement alone is not isolated. A/B/C/D historical scores all reproduce, but causal/general claims remain limited by three seeds and one source cohort.

Claims that small marginal scores imply realistic whole graphs, that WS p=1 demonstrates learned higher-order organization beyond random controls, or that correct average size implies calibrated generation are **not supported**.

## Phase 2 priorities

1. **Predefine a PSD kernel comparison** alongside the historical scores: e.g. Gaussian on Euclidean histogram distance or Laplacian on TV distance. Fix settings without looking for favorable test rankings; retain the old numbers. Add numeric-axis transport diagnostics to address bin-overlap sensitivity.
2. **Analyze conditional size/edge/motif fidelity** using saved root draws and outputs, including unspent budgets and binary-versus-weighted mass. Report transitivity/triangle closure conditioned on size and degree, with all samples retained. Stratified diagnostics must not become size-matched sample selection.
3. **Improve uncertainty and novelty controls:** a fresh, larger held-out cohort for confirmation, structural-group split as a separate experiment, and training-only switch-chain mixing diagnostics. Keep baseline and model variability distinct. Do not tune checkpoints, kernels or capacity against these already-inspected test results.

The successful main analysis took **21.13 seconds**, excluding plotting, kernel diagnostics, verification and the documented development attempts. Environment: Python 3.10.22, NumPy 1.26.4, SciPy 1.15.3, NetworkX 3.4.2, PyTorch 2.8.0, Matplotlib 3.10.9, igraph 1.0.0. [README](README.md) and [commands.json](commands.json) document execution, fixes and limitations. No existing scientific architecture or generation behavior was changed.
