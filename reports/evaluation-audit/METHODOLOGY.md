# Evaluation methodology audit

This is an evaluation-only extension. It imports no HiGen model, invokes no decoder, and never prepares/regenerates a dataset cache. Historical source graphs, hierarchies, generated weighted graphs, checkpoints, metadata and metrics are read-only. New random baseline graphs are explicitly separate artifacts.

## Inclusion and integrity

The inclusion rule was specified before computing the new comparisons: all 24 main historical final-epoch-30 runs (WS p=0/0.1/1, BA, IMDB A/B/C/D; three seeds each), and every existing numeric extended-training evaluation for WS p=0 and IMDB A/B. Smoke, replay and postprocessing-fixture outputs are excluded by explicit path selection. There is no best-test-checkpoint selection. All available checkpoints are shown in the secondary trajectories; epoch 30 is the primary common cross-dataset endpoint.

`availability.json` checks required graph, checkpoint, sampling and evaluation files before any baseline construction. The successful run records its protocol before calculation. Sources are loaded from the exact archived cache paths in `audit.py`, not from freshly resolved configuration hashes. Each canonical cohort has 120 graphs and a verified disjoint 84/12/24 source-ID split. Every one of its 120 cached hierarchies is structurally validated and its leaf is compared up to isomorphism with its original source. IMDB B/C/D must have identical raw graph signatures, source IDs and split indices to A. No largest-component filtering or node removal is applied.

Per-run checks verify held-out reference positions, original sample count, generation-statistic fitting IDs, sampling-seed metadata, continuous RNG state across all 60 outputs, and saved checkpoint hashes where the original evaluator provides them. `integrity.json` contains SHA-256 hashes of inputs actually read and an end-of-run recheck. This establishes internal consistency and that this audit changed no input; an independently signed historical archive is not available to certify authenticity before the audit.

## What the historical research MMD measures

The authoritative research implementation is `utils/structural_metrics.py`, called by `scripts/evaluate_ws.py` and `scripts/extended_training.py`. It is not interchangeable with every older metric helper in the repository.

For each graph, construct a **node-normalized histogram**:

- Degree: integer degree counts, including isolates, zero-padded to a common support. Normalization divides by that graph's node count.
- Clustering: unweighted local clustering at every node, including zero values for low-degree nodes. NumPy histogram with 100 equal bins on [0,1], including 1 in the final bin. Normalize to sum one.

Each graph receives equal weight, regardless of its number of nodes. No pooling of all nodes across graphs occurs. For histogram vectors p and q:

`TV(p,q) = 0.5 * sum(abs(p-q))`

`k(p,q) = exp(-TV(p,q)^2 / (2 * sigma^2)), sigma = 1`

With m real and n generated graphs, the historical **biased V-statistic** is:

`MMD² = sum(k(real_i,real_j))/m² + sum(k(gen_i,gen_j))/n² - 2*sum(k(real_i,gen_j))/(m*n)`.

Diagonal self-similarities are included. The audit independently computes this formula from cached features and checks every archived degree/clustering result to absolute tolerance 1e-12. Smoke fixtures also compare directly with the original helper. An additional unbiased U-statistic removes same-set diagonals; it is diagnostic only, can be negative, and never replaces historical numbers.

Finite-sample bias depends on sample counts and within-distribution variability. The 24/60 count convention is consistent across historical conditions, but that does not give equal statistical uncertainty across distributions. Repeated graphs do not create new structural information.

**Important kernel audit finding:** the squared-TV Gaussian kernel is not positive semidefinite in general. Its historical name “MMD²” is retained for reproducibility, but it is not guaranteed to be a nonnegative squared RKHS distance. Four realizable degree histograms give a biased score of `1+exp(-1/2)-2*exp(-1/8) = -0.1584631455`; `kernel-counterexample.json` contains the actual simple graphs. This is distinct from the ordinary possibility of negative *unbiased* MMD estimates. `kernel_audit.py` also reproduces negative biased scores in two real-real comparisons with the original helper and diagnoses 632 indefinite Gram matrices out of 740 checked, using an eigenvalue tolerance of -1e-9. No score is clipped or replaced. Positive historical scores remain descriptive kernel discrepancies; generic MMD-distance guarantees and significance interpretations cannot be assumed. A positive-semidefinite alternative must be predefined and reported alongside, not overwrite, historical settings in Phase 2.

Because TV is in [0,1], the sigma-1 MMD² ceiling is `2*(1-exp(-1/2)) = 0.7869386806`. Values near this ceiling have limited resolution. TV measures histogram-bin overlap, not movement along the degree/clustering axis: disjoint adjacent point-mass bins are as far apart as disjoint distant bins. In particular, a ring lattice has a point mass at clustering 0.5; a small coefficient shift across its bin boundary can be penalized strongly. This is not a numerical bug, but matters when interpreting its high discrepancy.

These MMDs compare **distributions of per-graph marginal histograms**. They do not identify graph topology, node count, component structure, community arrangement, triangle locations or the joint relationship between degree and clustering. A 12-cycle and two disjoint 6-cycles have zero degree and clustering MMD² despite different connectivity. The kernels are invariant to node relabeling; that does not establish permutation invariance of training or generation.

### Older helpers are different

`utils/eval_helper.py:clustering_stats` uses Gaussian-TV **sigma=0.1**, while the research helper uses sigma=1 for both metrics. Older helpers remove empty predictions; `clean_graphs` can select/reuse predictions by nearest size. None of these paths is called by this audit. `utils/dist_helper.py:gaussian_tv` also contains deprecated `np.float`, which is incompatible with the current NumPy. No historical helper is repaired or silently substituted here. The original helper filenames alone are insufficient provenance for a metric.

## Binary topology and failures

As in the research evaluations, copy all nodes and retain edges with strictly positive original `edge_weight` (falling back to `weight`, then 1). Topology metrics ignore magnitudes. Weighted originals are preserved. No size matching, isolate deletion, graph replacement, connectivity repair or valid-only selection occurs.

Basic validity records nonempty/simple/undirected/loop-free structure and finite positive integer original weights. Weighted hierarchy validation additionally checks two levels, child-node partition, parent attributes and exact aggregation of leaf-edge weights into coarse edges, including coarse self-loops. A hierarchy failure does not remove a graph with a measurable leaf topology. Every failed sample stays in the validity denominator. If a sample has undefined topology metrics, the entire set's affected metrics are marked unavailable rather than computing an unreported subset.

Binary validity, weighted hierarchy consistency and connectivity are separate outcomes. A plausible binary graph can have inconsistent hierarchical weights. A disconnected ER/switch baseline is retained and is not a failed simulation.

## Scalar metrics and units

For each graph calculate node count, simple-graph density `2E/[N(N-1)]`, mean degree `2E/N`, mean local clustering, total triangles (sum of node triangle counts divided by three), and connectivity/components. Means and standard deviations within a graph set are descriptive population summaries. Scalar distribution discrepancies use empirical **1-Wasserstein distance** with equal weight per graph.

| Distance | Unit | Size dependence |
|---|---|---|
| Node-count W1 | nodes | Directly measures size error |
| Density W1 | edge fraction | Coupled to size and degree |
| Mean-degree W1 | neighbors per node | Depends on size and wiring |
| Mean-clustering W1 | coefficient in [0,1] | Dimensionless, still affected by size/density |
| Triangle-count W1 | triangles per graph | Strongly size- and density-dependent |

Node-count W1 is the minimum expected absolute size difference under an optimal distributional coupling. It is **not** MAE from pairing unrelated sample indices. `nodes_abs_mean_difference` is reported separately; it can be zero while the size distributions disagree. No arbitrary generated-versus-real indexed MAE is computed. Similarly, each other scalar has both W1 and absolute mean difference. Graphwise means are averaged equally; mean density is not computed from mean graph size and mean degree.

Exact unweighted isomorphism classes measure structural uniqueness. The final pipeline uses BLISS canonical labeling through the already-installed python-igraph; equal canonical edge lists establish isomorphism, rather than a WL-hash heuristic. Relabeling-invariance and nonisomorphic fixtures are tested. Cached source-leaf preservation is additionally checked with NetworkX VF2++. Labeled binary and labeled weighted uniqueness are separate diagnostics. The inverse Simpson topology count describes class concentration and **is not an inferential effective sample size**. A high uniqueness fraction is not automatically desirable: WS p=0 genuinely has one topology. Generated graphs across checkpoints of the same trained model are correlated observations, not independent training replicates.

## Calibration baselines

All methods use the same metrics, projection, and 24-real/60-comparison count convention as HiGen. Baseline tuning against the test set is prohibited.

1. **Disjoint real-versus-real:** 20 reproducible permutations of the 84 training positions, split into 24 reference and 60 comparison graphs without replacement. Seed is `91000 + 100*dataset_index + resample_index`. This gives a finite-cohort variability calibration, not 20 independent datasets or a confidence interval for the population. For WS p=0 it is identically zero because all topologies are identical.
2. **Training-real versus fixed test:** the same 60 training graphs against the fixed 24 held-out graphs, for each resample. This exposes finite split/composition differences. Test graphs are used only as evaluation references, not for fitting. Repeated tests share references and training sources.
3. **ER, training-joint conditioned:** for each baseline sample, choose one of 84 training graphs uniformly with replacement. Use its node count N and density p, then draw a new `G(N,p)`. This preserves the empirical association between size and density in the fitting distribution, not exact edge count or degree sequence. No rejection for disconnected outputs. Five baseline seeds: 81001, 82002, 83003, 84004, 85005.
4. **Training-degree-conditioned switches:** use the same selected training sources as ER. Apply a fixed-attempt symmetric double-edge switch chain: 20 attempts per source edge; each attempt selects two distinct edges, randomizes orientations, and rejects repeated endpoints or existing proposed edges. Every accepted switch preserves the labeled degree sequence, N, E and simplicity. Connectivity is not constrained. Each sample has a private deterministic RNG. Preserve zero-switch samples, including complete graphs, and record acceptance counts and changed-edge fraction. No mixing/uniformity guarantee is claimed. These are randomized training exemplars, not an independently learned degree model.

The root-selection RNG is `random.Random(baseline_seed)`. Sample i uses graph seed `baseline_seed*1000+i`; switching uses that seed plus 1000000000. Baseline source IDs, graph parameters and switching diagnostics are saved. Exact degree fidelity is a construction advantage of the switch baseline, so beating HiGen on degree MMD alone is not evidence of a superior learned generator. Rigid IMDB degree sequences can preserve much of the source topology, limiting the baseline's novelty.

## Comparison and uncertainty

Primary tables show epoch-30 HiGen means ± **sample SD across three trained models**, baseline means ± sample SD across five simulation seeds, and resampling spread across 20 overlapping real-real resamples. These spreads have different meanings and are not directly interchangeable uncertainty estimates. No population p-values or definitive cross-family leaderboard is claimed. Five families differ in size, density, heterogeneity, graph count per structural class, and task difficulty. Their raw MMD magnitudes do not directly measure a common amount of generative difficulty.

Held-out results have previously been inspected, so all findings are exploratory. No test-derived parameter/checkpoint choice is made. Missing artifacts would be recorded before stopping; none may be reconstructed with invented HiGen samples. Future confirmatory claims need a fresh cohort/test protocol. Hyperparameter/kernel sensitivity, matched-size diagnostic interventions and conditional motif errors belong in a separately specified Phase 2.

## Outputs

See `README.md` for commands and `REPORT.md` for observed findings. Successful-run `sources.json` records exact identities and structural overlap; `runs.jsonl` preserves each of 115 model-checkpoint analyses, including per-sample hierarchy failures. CSVs contain per-run metrics, per-baseline-seed metrics, real-real resamples and aggregates. Baseline weighted-free graphs and metadata are retained under `baselines/`. `kernel-gram-diagnostics.csv` and `kernel-summary.json` record definiteness checks separately. No checkpoint or historical result is written.
