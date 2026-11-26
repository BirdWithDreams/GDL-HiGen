# Final scientific report: graph structure and hierarchical representation in HiGen

**Analysis date:** 2026-11-24. **Protocol:** corrected width-64 main research v1.
**Primary endpoint:** 15,000 optimizer updates; 5,000/10,000 are predefined secondary
validation diagnostics. This report uses existing artifacts only. No model training,
new graph generation, metric re-evaluation or hyperparameter selection was performed.

## Abstract

We studied structure-dependent graph generation and sensitivity to hierarchical
preprocessing using a fixed, capacity-controlled HiGen implementation. Eighteen
models used Adam at constant learning rate 0.0001 for exactly 15,000 updates:
three training seeds for each of four synthetic conditions, plus three matched
seeds for two IMDB-BINARY hierarchy variants. Each model supplied 60 saved samples
at three predefined checkpoints. All 3,240 outputs were retained. Artifact audits
verified checkpoint, sample-journal, RNG, reference and metric provenance.

Across synthetic conditions, the fully rewired Watts–Strogatz graphs had the lowest
degree/clustering discrepancies and the ring lattice the highest. This ranking did
not establish faithful generation: simple training-fitted baselines outperformed
the fully rewired models, and near-correct node counts on partially rewired graphs
coexisted with low structural diversity. On IMDB, offset 7001 reduced final clustering
MMD² relative to offset 2718 in all three matched seeds, with highly variable effect
sizes. All samples were connected and basic-valid, but 45/3,240 failed weighted
hierarchy consistency; all 45 had requested-root mass shortfalls. These results
support structure- and representation-dependent behavior in this specific protocol,
not a universal limitation or a uniquely identified motif-generation mechanism.

## 1. Motivation and research questions

A graph generator may reproduce a degree histogram while missing triangles,
community organization, graph size or diversity. Hierarchical generators add another
question: the same source topology can induce different training representations
when its community partition changes. We therefore separate the difficulty of
reproducing different graph families from sensitivity to alternative decompositions
of the same graphs.

**RQ1:** How does graph structural variation affect HiGen's ability to generate
realistic graphs? We compare WS p=0, 0.1, 1 and BA at a fixed common protocol.

**RQ2:** How sensitive is HiGen to stochastic hierarchical decomposition, relative
to training randomness? We compare two archived IMDB decompositions within three
matched training seeds. Matching controls initialization and source order; it does
not remove stochastic trajectory interactions or separately estimate sampling variance.

The development phase selected a common protocol using validation references,
not a new test-based search. The present analysis does not change that protocol or
choose favorable checkpoints. The source cohorts were inspected in earlier research;
final held-out results are frozen-protocol reporting on previously exposed identities,
not a pristine prospective confirmatory test [1–4].

## 2. HiGen background and hierarchy interpretation

HiGen generates graphs hierarchically: a coarse weighted graph describes communities
and allocated edge mass, then internal community graphs and between-community
bipartite graphs are generated conditionally. Here SC0 produces two actual graph
levels, followed by the existing BFSDC node-ordering policy and one canonical order.
The decoder and its mode-based allocations are unchanged.

A coarse self-loop represents an internal-community edge budget; a coarse edge
represents between-community mass. An edge of weight three can satisfy three units
of mass while contributing only one edge to an unweighted topology. Consequently,
correct mass does not imply correct degree, density, triangles or node counts.
Requested root node count is not enforced as the final total number of leaf nodes.

The historical hierarchy analysis found 14/84 IMDB training source pairs with
nonisomorphic weighted coarse graphs under offsets 2718 and 7001. The remaining
70 had equal measured edge/triangle allocations but were not necessarily identical
model inputs: a separate tensor audit found 26 exact numeric representations,
43 reordered arrays with equal canonical edge/target mappings and one different
labeled between-community mapping. These are archived findings, not new experiments
here [5–7]. They prevent interpreting the present A/B contrast as triangle placement
alone or as an isolated permutation experiment.

## 3. Experimental methodology

### 3.1 Cohorts, seeds and decompositions

Each unique source cohort has 120 graph identities. The archived split is
`RandomState(2026).permutation(120)` sliced into **84 train / 12 validation / 24 test**.
Root statistics, hierarchy/node limits, sparsity and BN calibration use training
hierarchies only. No cohort was regenerated, filtered, resampled or relabeled by
this analysis. Synthetic generator seeds are base+index, index 0…119.

| Condition | Source definition/selection seed | SC0 offset | Training seeds | Sampling seeds |
|---|---|---|---|---|
| WS p=0 | n=30, k=4; 141000 | 2718 | 1101 / 2202 / 3303 | 501101 / 502202 / 503303 |
| WS p=0.1 | n=30, k=4; 142000 | 2718 | 11101 / 12202 / 13303 | 511101 / 512202 / 513303 |
| WS p=1 | n=30, k=4; 143000 | 2718 | 21101 / 22202 / 23303 | 521101 / 522202 / 523303 |
| BA | n=30, m=2; 241000 | 2718 | 41101 / 42202 / 43303 | 541101 / 542202 / 543303 |
| IMDB A | Same 120 archived TU IDs; selection 341000 | 2718 | 51101 / 52202 / 53303 | 551101 / 552202 / 553303 |
| IMDB B | Identical original graphs and split to A | 7001 | 51101 / 52202 / 53303 | 551101 / 552202 / 553303 |

WS p=0 is one ring-lattice isomorphism class despite 120 distinct source IDs and
RNG calls. It is an exact-structure stress test; there is no unseen p=0 structural
class in the held-out set. Other synthetic conditions have varied source topology.
BA uses NetworkX's default star(m+1) initial graph and has **56 edges**, versus
WS's **60**. IMDB uses structure only from TU Dortmund IMDB-BINARY; classification
labels and artificial features are not used. Archived provenance/usage notes,
selection details, connectivity and isomorphic duplicates are documented in [3].
Six historical IMDB test sources match training structures by isomorphism despite
identity-disjoint splits. No largest-connected-component transformation is applied.

IMDB A/B use different training hierarchy caches but **the same A validation cache**
and the same original evaluation graph IDs. Both raw-graph hashes and all root
request lists match within every paired seed. The audit also confirms exact equal
initial materialized parameter hashes and all 15,000 source-index batches within
each pair. Equal target/sampling seeds do not guarantee identical random targets
or graph-index pairing after representation-dependent operations consume RNG.

For context, held-out graph-level properties are:

| Condition | Nodes | Edges | Density | Mean degree | Clustering | Triangles | SC0 modularity |
|---|---|---|---|---|---|---|---|
| WS p=0 | 30.00 | 60.00 | 0.1379 | 4.000 | 0.5000 | 30.00 | 0.5500 |
| WS p=0.1 | 30.00 | 60.00 | 0.1379 | 4.000 | 0.3905 | 23.04 | 0.5310 |
| WS p=1 | 30.00 | 60.00 | 0.1379 | 4.000 | 0.0927 | 6.25 | 0.3720 |
| BA | 30.00 | 56.00 | 0.1287 | 3.733 | 0.2531 | 12.33 | 0.3367 |
| IMDB A | 22.42 | 124.38 | 0.5230 | 9.786 | 0.9450 | 551.67 | 0.2637 |
| IMDB B | 22.42 | 124.38 | 0.5230 | 9.786 | 0.9450 | 551.67 | 0.2621 |

A/B topology columns are identical; modularity describes their different archived
partitions. These test descriptions are post-freeze interpretation, not fitting
inputs. Source-level records, including community sizes, are in `source_graphs.csv`.
Modularity is descriptive and is not treated as a hierarchy-quality ground truth.

### 3.2 Frozen model and training protocol

- Width 64 for embedding, community and GraphGPS hidden representations; community
  GNN depth 2, one propagation per layer; eight GPS layers, four-head standard
  Transformer attention, six mix-multinomial components.
- Existing SignNet/RWSE/Cycles encodings; GPS dropout 0, attention dropout 0.5;
  existing normalization, likelihood family, decoder, BFSDC and SC0 settings.
- Adam, constant LR **0.0001**, weight decay 0, batch 2, single-process CPU,
  no AMP, no gradient clipping. Exactly **15,000 updates/model**, equivalent to
  357 complete 42-update epochs plus six batches. Total **270,000** updates.
- Fixed-target validation every 250 updates. No early stopping and no structural
  checkpoint selection. Primary 15k; secondary 5k/10k used only as trajectories.
- `masked-logsumexp-v2` removes padding from valid-support normalization and fails
  explicitly on invalid/nonfinite likelihood inputs. Existing hierarchical loss
  averaging remains unchanged; the reported objective is not newly asserted to
  be an exact normalized joint graph likelihood.
- `train_only_parent_gps_cumulative_v1` recalibrates only parent GPS BN buffers on a
  disposable inference copy: all 84 train hierarchies, canonical order, batch 2,
  seed 9100001, one pass/42 batches, dropout off. Validation/test data never fit BN.
  The statistics are equal-batch cumulative estimates, not exact pooled population
  moments; variable graph sizes remain a limitation [2].

Checkpoint inventories confirm **2,012,845 initialized trainable parameters** for
synthetic conditions and **2,014,445** for IMDB. The 1,600 difference comes from
training-max adjacency input width 30 versus 55. Counts include unused initialized
branches and exclude unused lazy tensors; they are not counts of all potentially
materializable branches. Width/architecture controls match; absolute counts across
families are not identical.

This is a capacity-controlled research model, not a direct reproduction of all
published benchmark architectures. The released ENZYMES YAML declares width128,
three community layers, 20 components and BiasedTransformer; Ego declares width64,
seven community layers, 20 components and BiasedTransformer. These are source YAML
comparisons, not newly materialized benchmark parameter counts [8]. There is no
single defensible 'times smaller than published HiGen' ratio here. Capacity is a
plausible contributor, not an experimentally isolated cause of a failure.

### 3.3 Evaluation definitions and uncertainty

Original weighted outputs are preserved. Unweighted topology uses a separate
binary projection retaining every node and every positive-weight edge. Basic
validity checks nonempty simple undirected topology and finite positive integer
weights; connectivity and weighted hierarchy consistency are separate.

Degree histograms count integer node degrees, pad to common support and normalize
within each graph. Clustering histograms use 100 bins on [0,1] and normalize within
each graph. Thus each graph contributes a probability vector p, independent of its
number of nodes. The kernel and estimator are

`TV(p,q) = 0.5 ||p-q||_1`, `k(p,q) = exp(-TV(p,q)/1)`,

`MMD² = mean(k(real,real)) + mean(k(gen,gen)) - 2 mean(k(real,gen))`.

This is the PSD Laplacian-L1 kernel and the **biased V-statistic**, including diagonal
terms. Bandwidth is fixed at 1 for every condition/checkpoint; there is no tuning.
It measures differences between distributions of per-graph histograms, not graph
isomorphism, node correspondences, joint structure or exact motif arrangements.
Values above 1 are possible. Historical squared-TV Gaussian results remain separately
named and must not be compared on the same numerical scale [9].

For unpaired graph samples, node error is empirical **1-Wasserstein distance** in
nodes, not indexed MAE. Absolute mean-size difference is separate. Density W1 uses
edge-fraction units; mean degree uses neighbors/node; clustering is dimensionless;
triangle W1 uses triangles/graph. Triangles, density and degree are size-dependent.
Diversity is exact unweighted topology class count among 60 samples using existing
BLISS canonical labeling; high uniqueness alone is not fidelity.

Tables use mean ± **sample SD (ddof=1) over three run-level statistics**. These SDs
are not confidence intervals, pooled-graph SDs or uncertainty over source cohorts.
IMDB deltas are B−A within matched training seeds; generated graph indices are not
paired observations. One sampling seed per trained model means training and
sampling variability cannot be separately estimated.

### 3.4 Calibration baselines

Existing saved baselines use three seeds 81001/82002/83003, 60 graphs per method:
ER samples the training empirical joint node-count/density distribution, while
fixed-attempt degree switches start from a training graph and preserve its degree
sequence using 20E attempts. No connectivity rejection, uniform-mixing assumption,
failed-sample replacement or test fitting is used. Artifacts are shared between
validation/final scoring; IMDB A/B share one baseline cohort.

Real-real calibration uses seeds 91001/92002/93003 and disjoint **training-only**
subsets: 12 versus 60 for development, 24 versus 60 for final sample-count calibration.
Repeated subsets overlap across seeds. It estimates empirical variation on that
fixed training cohort; it is not a test-versus-test comparison, a universal noise
floor, or a confidence interval for model error. IMDB train/test distribution
variation can contribute to differences relative to these calibration values.

## 4. Completeness, execution problems and provenance

All **18/18 runs**, 54 designated checkpoints, **54 generation sets / 3,240 outputs**,
54 validation evaluations and 18 terminal test evaluations are complete. The audit
also verifies **1,800 baseline graphs**, 60 baseline evaluation records and 30
real-real comparisons. All 14,055 recorded checks passed: sealed configuration,
source/cache hashes, training identities, optimizer/scheduler step metadata, sample
journal/export equivalence, continuous RNG hashes, BN fitting membership, metric
contract, reference routing and retained sample counts. Current model-state tensors
in all designated checkpoints are finite. Additional inspection of all 54 saved Adam states finds finite tensors, fixed learning rate and consistent initialized parameter counts; see `checkpoint_diagnostics.csv`. Audit output: `verification.json` and
`input-sha256.json`. These checks authenticate available records; they do not prove
that no undocumented external inspection or operation ever occurred.

Two execution problems are explicitly preserved:

1. **Training interruption:** IMDB B seed 52202 was interrupted after update3113.
   Writing terminal progress caused `BrokenPipeError` after a durable interrupted
   checkpoint. The archived failure file remains. The run resumed and now has a
   complete, gap-free 15,000-row history and final state. There is no recorded
   nonfinite training/validation loss associated with that interruption.
2. **Post-training generation wrapper defect:** the journal stored root statistics
   as Python integers, but the unchanged root constructor called `.long()` on edge
   mass. The first WS0/1101/5k attempt failed **before sample1 / decoder invocation**.
   Its original failure reported zero committed samples. The guarded compatibility
   wrapper restores edge mass to a scalar `torch.long` at that boundary, leaving
   model, decoder, root values, training configuration and frozen identities intact.
   The archived failure and recovery record match their hashes, and the saved
   root/RNG journal is unchanged. All 18 generation compatibility sidecars match the
   same adapter/source hashes. Two archived real-constructor regression tests show
   attribute/dtype equality with the original tensor-input constructor, no RNG
   consumption, and exception-safe restoration. Current exported samples match
   their per-sample journals. The earlier missing completion-marker evaluation
   error was downstream of incomplete generation, not a separate metric failure.

Therefore the demonstrated correction repaired an orchestration type defect before
any scientific output draw; available provenance supports no resampling or changed
scientific decoder for that recovery. It does **not** establish that a hypothetical
buggy run would have produced identical graphs—the buggy call produced none.
The correction's full record is [root-type recovery](../root-type-recovery/REPORT.md).
No invalid returned sample was repaired or excluded. Completeness is verified;
independent repeats of generation seeds and external population validity remain
unmeasured, not silently assumed.

## 5. RQ1: structure-dependent generation fidelity

### 5.1 Primary held-out results at 15,000 updates

| Condition | Degree PSD MMD² ↓ | Clustering PSD MMD² ↓ | Node W1 (nodes) ↓ | Generated nodes | Generated mean degree |
|---|---|---|---|---|---|
| WS p=0 | 1.1098 ± 0.0534 | 1.1658 ± 0.1240 | 16.00 ± 6.93 | 42.00 ± 13.86 | 2.472 ± 0.183 |
| WS p=0.1 | 0.5205 ± 0.1198 | 0.4309 ± 0.0957 | 0.67 ± 1.15 | 30.67 ± 1.15 | 3.286 ± 0.164 |
| WS p=1 | 0.2149 ± 0.0428 | 0.1237 ± 0.0486 | 4.33 ± 0.58 | 34.33 ± 0.58 | 3.125 ± 0.076 |
| BA | 0.3314 ± 0.1680 | 0.3153 ± 0.0066 | 3.33 ± 1.15 | 33.33 ± 1.15 | 2.935 ± 0.115 |
| IMDB A | 0.3222 ± 0.2059 | 0.5794 ± 0.1678 | 14.22 ± 10.16 | 34.18 ± 14.09 | 4.207 ± 2.260 |
| IMDB B | 0.1204 ± 0.0467 | 0.3963 ± 0.0298 | 5.96 ± 3.42 | 23.89 ± 7.33 | 6.096 ± 1.276 |

![Figure 1. Primary synthetic MMD²: bars/sample-SD and individual run dots. Baseline symbols are means across baseline RNG seeds, not trained-model replicates.](figures/01-rq1-mmd-baselines.png)

*Figure 1. Primary synthetic MMD²: bars/sample-SD and individual run dots. Baseline symbols are means across baseline RNG seeds, not trained-model replicates.* [Vector PDF](figures/01-rq1-mmd-baselines.pdf).

Among the synthetic models, WS p=1 has the lowest degree and clustering MMD² means,
followed by BA, WS p=0.1 and WS p=0. Individual clustering run ranges are: WS1 0.0840–0.1778, BA 0.3108–0.3229, WS0.1
0.3215–0.4992, WS0 1.0265–1.2642 have a small BA/WS0.1 overlap. Thus the mean
clustering ranking is clear but not strictly separated across every individual
run. Degree results overlap more: BA seed 42202 has degree MMD² 0.5246 and WS0.1
seed 11101 has 0.4039. These independent cross-condition seeds are not matched pairs.

The correct robust statement is **ring-lattice reproduction is consistently poor
and fully rewired WS is better within this model protocol**. A universal strict
per-seed ordering of all graph families is not demonstrated. The source families
change multiple properties together; this is not a causal modularity or hub effect.


![Figure 2. Scalar topology and diversity at 15k. Red marks show held-out reference means; error bars are between-model sample SD. Topology classes count is descriptive, not an accuracy score.](figures/02-rq1-structural-fidelity.png)

*Figure 2. Scalar topology and diversity at 15k. Red marks show held-out reference means; error bars are between-model sample SD. Topology classes count is descriptive, not an accuracy score.* [Vector PDF](figures/02-rq1-structural-fidelity.pdf).

### 5.2 What is captured and what fails

**WS p=0:** all three models miss 30 nodes. Seed1101 generates 30 graphs with 18 nodes
and 30 with 34, giving a misleading mean of 26; seeds2202/3303 each produce 60 graphs
with 50 nodes. Node W1 is 8/20/20. Real communities are five groups of six nodes;
generated community mean sizes are 5.2/10/10, with seed 1101's pooled mean also hiding
small/large community modes. Mean local clustering is 0.0514 versus 0.5 and mean
triangles 2.38 versus 30. All 180 terminal hierarchies are weight-consistent and
preserve mass60. The failure is therefore not explained by an empty graph or lost
mass alone. Reallocation to weighted edges and incorrect community sizes coexist.

**WS p=0.1:** seeds11101/12202 generate 30 nodes and seed 13303 generates32, giving
node W1 0/0/2. Yet degree MMD² remains 0.5205 ±0.1198 and mean degree is below four.
Most strikingly, the 60 outputs contain **3/6/14 exact topology classes**, versus a
structurally varied source cohort. Near-correct size and clustering mean do not
imply recovered source diversity. All outputs retain mass60, but mean binary edges
are about50.35 instead of 60; multiple units of mass share individual edges.

**WS p=1:** its MMDs are lowest among these synthetic HiGen runs, and all three sets
have 60 distinct topology classes. It still generates 34/35/34 nodes, mean degree
below four and mean local clustering 0.0513 versus real 0.0927. Simpler random graph
baselines perform better on both primary MMDs. It is the relative best condition,
not a demonstration of accurate graph generation.

**BA:** generated node counts are 34/32/34. Mean local clustering 0.0921 is well below
real 0.2531, and triangles 3.99 versus 12.33. Degree MMD² has substantial run variation
(0.2503/0.5246/0.2194); topology classes are60/17/56. These results document deficits
in the hub-dominated source family but do not isolate failure to represent hubs:
size, mean degree, motif structure and source distribution differ simultaneously.

### 5.3 Calibrated comparisons

| Cohort | Comparator | Degree MMD² | Clustering MMD² | Node W1 |
|---|---|---|---|---|
| WS p=0 | ER | 0.8430 ± 0.0153 | 0.9706 ± 0.0070 | 0.0000 ± 0.0000 |
| WS p=0 | Degree switches | 0.0000 ± 0.0000 | 1.0917 ± 0.0149 | 0.0000 ± 0.0000 |
| WS p=0 | Train-only real/real | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| WS p=0.1 | ER | 0.4468 ± 0.0099 | 0.5390 ± 0.0156 | 0.0000 ± 0.0000 |
| WS p=0.1 | Degree switches | 0.0099 ± 0.0057 | 0.6748 ± 0.0124 | 0.0000 ± 0.0000 |
| WS p=0.1 | Train-only real/real | 0.0088 ± 0.0052 | 0.0130 ± 0.0009 | 0.0000 ± 0.0000 |
| WS p=1 | ER | 0.0720 ± 0.0050 | 0.0485 ± 0.0140 | 0.0000 ± 0.0000 |
| WS p=1 | Degree switches | 0.0109 ± 0.0014 | 0.0258 ± 0.0037 | 0.0000 ± 0.0000 |
| WS p=1 | Train-only real/real | 0.0092 ± 0.0029 | 0.0117 ± 0.0028 | 0.0000 ± 0.0000 |
| BA | ER | 0.2700 ± 0.0090 | 0.1037 ± 0.0072 | 0.0000 ± 0.0000 |
| BA | Degree switches | 0.0103 ± 0.0018 | 0.0211 ± 0.0016 | 0.0000 ± 0.0000 |
| BA | Train-only real/real | 0.0118 ± 0.0036 | 0.0120 ± 0.0007 | 0.0000 ± 0.0000 |
| IMDB shared | ER | 0.0760 ± 0.0128 | 0.3717 ± 0.0187 | 3.7778 ± 0.6464 |
| IMDB shared | Degree switches | 0.0296 ± 0.0055 | 0.3607 ± 0.0241 | 3.7778 ± 0.6464 |
| IMDB shared | Train-only real/real | 0.0304 ± 0.0078 | 0.0099 ± 0.0006 | 1.9667 ± 0.6139 |

WS0 HiGen is worse than ER on both MMD means; degree switches exactly match its
degree distribution but destroy much clustering. WS0.1 HiGen improves mean clustering
MMD over ER (0.4309 versus 0.5390) and degree switches (0.6748), but has worse degree
MMD than ER and much worse than degree switches. WS1 and BA HiGen are worse than both
simple baselines on both primary MMD means. Degree-preserving baselines have a
built-in advantage on degree; their low clustering discrepancy on WS1/BA additionally
shows these metrics alone are weak certificates of learned higher-order structure.
No model is claimed to beat the entire baseline suite.

### 5.4 Secondary trajectories

| Condition | Updates | Validation degree MMD² | Validation clustering MMD² | Validation node W1 |
|---|---|---|---|---|
| WS p=0 | 5000 | 1.1189 ± 0.1786 | 1.1798 ± 0.1463 | 18.80 ± 2.08 |
| WS p=0 | 10000 | 1.1304 ± 0.0621 | 1.2229 ± 0.0380 | 18.88 ± 1.93 |
| WS p=0 | 15000 | 1.1098 ± 0.0534 | 1.1658 ± 0.1240 | 16.00 ± 6.93 |
| WS p=0.1 | 5000 | 0.5324 ± 0.1253 | 0.4061 ± 0.0906 | 2.33 ± 1.15 |
| WS p=0.1 | 10000 | 0.7154 ± 0.1275 | 0.6365 ± 0.0476 | 2.33 ± 1.15 |
| WS p=0.1 | 15000 | 0.5567 ± 0.1158 | 0.4758 ± 0.0995 | 0.67 ± 1.15 |
| WS p=1 | 5000 | 0.3494 ± 0.0670 | 0.2844 ± 0.0782 | 4.33 ± 0.58 |
| WS p=1 | 10000 | 0.2929 ± 0.0133 | 0.2364 ± 0.1067 | 2.84 ± 0.77 |
| WS p=1 | 15000 | 0.2310 ± 0.0476 | 0.2464 ± 0.0550 | 4.33 ± 0.58 |
| BA | 5000 | 0.3174 ± 0.0594 | 0.3317 ± 0.1210 | 3.00 ± 1.00 |
| BA | 10000 | 0.3884 ± 0.0836 | 0.4002 ± 0.1612 | 3.00 ± 0.00 |
| BA | 15000 | 0.3589 ± 0.1742 | 0.3543 ± 0.0091 | 3.33 ± 1.15 |
| IMDB A | 5000 | 0.2995 ± 0.1513 | 0.6019 ± 0.1217 | 6.49 ± 2.75 |
| IMDB A | 10000 | 0.2139 ± 0.1335 | 0.5278 ± 0.1133 | 7.10 ± 7.69 |
| IMDB A | 15000 | 0.3296 ± 0.2002 | 0.6368 ± 0.1646 | 15.04 ± 11.36 |
| IMDB B | 5000 | 0.2540 ± 0.0822 | 0.4332 ± 0.0699 | 6.54 ± 2.04 |
| IMDB B | 10000 | 0.1833 ± 0.1397 | 0.5278 ± 0.0969 | 10.19 ± 11.04 |
| IMDB B | 15000 | 0.1311 ± 0.0447 | 0.4593 ± 0.0316 | 5.89 ± 4.86 |
![Figure 3. Predefined secondary validation trajectories, with seed-level points and between-run SD. Final test scores are not substituted for earlier validation points.](figures/05-quality-trajectories.png)

*Figure 3. Predefined secondary validation trajectories, with seed-level points and between-run SD. Final test scores are not substituted for earlier validation points.* [Vector PDF](figures/05-quality-trajectories.pdf).

WS0 remains poor at all three checkpoints. WS0.1 worsens at 10k and partly recovers;
BA similarly shows no uniform fidelity improvement. WS1 degree MMD improves with
more updates, while its node W1 worsens from 10k to 15k and clustering is nonmonotonic.
Thus common fixed training exposure is controlled, but generation convergence is
not established. The report retains15k rather than retrospectively selecting5k/10k.

## 6. RQ2: matched IMDB hierarchy sensitivity

### 6.1 Primary paired results

| Training seed | Clust A | Clust B | Δ B−A | Degree A | Degree B | Δ B−A | Node W1 A | Node W1 B |
|---|---|---|---|---|---|---|---|---|
| 51101 | 0.7056 | 0.3836 | -0.3220 | 0.4485 | 0.1740 | -0.2745 | 15.02 | 9.90 |
| 52202 | 0.3889 | 0.3750 | -0.0139 | 0.0846 | 0.0990 | 0.0144 | 3.68 | 3.72 |
| 53303 | 0.6436 | 0.4304 | -0.2133 | 0.4334 | 0.0882 | -0.3452 | 23.95 | 4.27 |

Clustering MMD² falls from **0.5794 ±0.1678 (A)** to **0.3963 ±0.0298 (B)**.
Paired B−A changes are **−0.32195, −0.01391, −0.21330**, mean **−0.18305 ±0.15623**.
The direction is consistent across all three final matched seeds; magnitude is
not. Seed52202 is a near-null contrast compared with the other two. Degree improves
in two seeds and worsens slightly in 52202; paired mean **−0.20176 ±0.19053**.
Node W1 changes average **−8.2556 ±10.2262 nodes**, again dominated by two seeds.


![Figure 4. Primary matched A/B results. Lines pair trained models by seed; y-axis scales differ and no graph-index pairing is implied.](figures/03-rq2-paired-results.png)

*Figure 4. Primary matched A/B results. Lines pair trained models by seed; y-axis scales differ and no graph-index pairing is implied.* [Vector PDF](figures/03-rq2-paired-results.pdf).

B raises generated mean local clustering from **0.4162 ±0.2733** to
**0.6731 ±0.0959**, closer to real **0.9450**. Mean density rises from 0.2120 to 0.3504
(real 0.5230), while triangle means rise47.33→88.61 (real 551.67). These are improvements
in some structural diagnostics, but substantial motif deficits remain. Seed52202
actually decreases triangles102.97→100.57 and density0.4445→0.4338, so the aggregate
improvement does not describe every secondary metric in every seed.

Primary weighted validity is173/180 (A) versus 174/180 (B), only one graph apart.
This is much smaller than the MMD gap and does not justify saying B solves hierarchy
completion. Both remain below the degree-switch baseline's degree fidelity; B's
clustering MMD0.3963 is also slightly above ER0.3717 and degree switches0.3607 on this
particular final reference set. Baseline RNG SD is not uncertainty over model seeds.

### 6.2 Trajectory dependence and teacher-forced loss


![Figure 5. B−A validation discrepancies across checkpoints, shown separately for each matched training seed. Negative is better for B.](figures/04-rq2-delta-trajectories.png)

*Figure 5. B−A validation discrepancies across checkpoints, shown separately for each matched training seed. Negative is better for B.* [Vector PDF](figures/04-rq2-delta-trajectories.pdf).

B's mean validation clustering discrepancy is lower at 5k, essentially equal at 10k,
and lower at 15k. For seed 53303, the clustering delta is negative at 5k, positive at 10k
(+0.0221), then negative at 15k. Therefore the terminal direction is consistent but
not invariant throughout training. A hierarchy effect can interact with the
optimization trajectory without requiring changed source graphs.

At15k **A has lower calibrated validation loss in all three pairs**:
0.8010/0.8487, 0.8131/0.8304, 0.8105/0.8169 for A/B respectively. B nevertheless has
lower final generated clustering MMD² in all pairs. The common A validation
representation is one reason teacher-forced loss is not representation-neutral.
The objectives also condition on real prefixes and budgets; free-running generation
compounds its own size and edge decisions. BN modes differ between training and
inference. These mechanisms explain why disagreement is possible, not which one
caused the measured difference.

### 6.3 Relation to the historical sensitivity result

Historically, A/B mean clustering discrepancies were0.20566/0.37911 and B was worse
in all three pairs. **The present corrected main result reverses that direction.**
The old numbers used the historical kernel and a narrow model/training protocol;
width, numerical likelihood, BN inference, LR/budget and generation seeds now differ.
We do not compare raw MMD magnitudes across those studies or attribute the reversal
to any one changed element. The stable interpretation is local hierarchy sensitivity,
with preferred offset depending on protocol/trajectory; neither offset is universally
superior. The previous 14/70 allocation split is a mechanism hypothesis, not an
attribution of the current gap to those14 graphs.

## 7. Structural failure analysis


![Figure 6. Empirical node and pooled community-size CDFs, separated by training seed. Community units are not independent trained-model replicates. Black test-partition curves are descriptive; raw test topology is identical for IMDB A/B.](figures/06-size-distributions.png)

*Figure 6. Empirical node and pooled community-size CDFs, separated by training seed. Community units are not independent trained-model replicates. Black test-partition curves are descriptive; raw test topology is identical for IMDB A/B.* [Vector PDF](figures/06-size-distributions.pdf).

![Figure 7. Terminal weighted validity, requested-root mass shortfalls and binary-versus-weighted edges. All basic-validity/connectivity counts are60/60 per run.](figures/07-validity-budget-weights.png)

*Figure 7. Terminal weighted validity, requested-root mass shortfalls and binary-versus-weighted edges. All basic-validity/connectivity counts are60/60 per run.* [Vector PDF](figures/07-validity-budget-weights.pdf).

**Size reconstruction:** no WS0 output has30 nodes. WS0.1 can match30 but collapse to
few topologies. WS1 and BA expand source size, while IMDB has a heavy generated tail:
maximum185 nodes for A and126 for B. This does not contradict the **56-node bound**:
that is a per-community loop limit, not a total graph cap. Multiple communities can
produce larger leaves. Observed wrong size is retained, never forced or corrected.

**Mass versus binary topology:** all synthetic terminal outputs preserve their
requested weighted mass (WS60, BA56), while typical binary edge counts and mean
degree are lower. This directly establishes that weight preservation does not imply
unweighted fidelity. IMDB sampled root mass averages83.71 across the matched seed
sets, compared with test edge mean124.38; root requests fit the training empirical
joint distribution, and only 60 samples per seed need not match the test tail.
Part of the raw triangle discrepancy can therefore reflect size/density and root
sampling differences, as well as failures within generated communities.

**Incomplete hierarchies:** all 3,240 outputs are connected/basic-valid, but3195 pass
weighted hierarchy validation. Every one of the45 failures has nonzero requested-
root-to-leaf mass deficit; none is excluded from MMDs or scalar summaries. All failures
occur on IMDB. At15k, A has7 invalid graphs with total root deficit1756; B has6 with
deficit1245. A's summed internal-community deficit is1738, distinct from the larger
1756 root deficit; B's internal/root totals both 1245. These different budget scopes
must not be conflated.

Eight underfilled A communities and six underfilled B communities at 15k have exactly
56 nodes and positive parent-internal budget deficits. The source code's finite
per-community loop supports the cap/underfill interpretation, but most saved
completion traces cover only level0; per-leaf decoder completion flags are absent.
`remaining_weight=-1` entries in those coarse traces are not used as measured leaf
mass deficits. Our quantitative claims use preserved graph budgets and actual
community sizes, not an invented complete event trace.

The primary shortfall is concentrated in a few difficult conditioning requests:
the three largest deficits (653,406,371 units) account for47.7% of the3001 total lost
units across13 invalid outputs. Their requests have55/55/30 nodes and785/785/435
edge-mass units respectively. The six primary B failure indices are also failures
under A for the same seed/root request; A has one additional failing request.
This supports root-budget difficulty as a shared context, but the decomposition
and stochastic decisions determine how much mass is lost. It is not proof of a
unique decoding mechanism, nor a reason to remove rare requests.

The number of invalid IMDB graphs changes nonmonotonically with training:
A4→12→7; B11→5→6 at 5k/10k/15k. Numerical stability has not eliminated structural
completion failures. Whether different training, capacity, calibration or decoder
allocation would prevent them is untested.


![Figure 8. Existing real/generated graph illustrations. Deterministic selection uses the first training seed and nearest-median node count, first tie; these are not best-quality samples. Layout seed 2026 changes coordinates only; original weighted samples are untouched.](figures/08-saved-graph-examples.png)

*Figure 8. Existing real/generated graph illustrations. Deterministic selection uses the first training seed and nearest-median node count, first tie; these are not best-quality samples. Layout seed 2026 changes coordinates only; original weighted samples are untouched.* [Vector PDF](figures/08-saved-graph-examples.pdf).

## 8. Training dynamics, numerical behavior and computation

| Run | First train loss | Final train loss | Final calibrated val | Grad median | P95 | P99 | Maximum | >100 |
|---|---|---|---|---|---|---|---|---|
| ws0-seed1101 | 1.991 | 0.705 | 0.606 | 0.105 | 0.529 | 1.621 | 21.04 | 0 |
| ws0-seed2202 | 1.977 | 0.755 | 0.606 | 0.103 | 0.510 | 1.859 | 45.81 | 0 |
| ws0-seed3303 | 1.912 | 0.657 | 0.607 | 0.106 | 0.699 | 2.117 | 50.11 | 0 |
| ws01-seed11101 | 2.033 | 0.540 | 1.135 | 2.385 | 4.450 | 6.562 | 23.33 | 0 |
| ws01-seed12202 | 1.939 | 0.639 | 1.124 | 2.286 | 4.312 | 6.689 | 28.88 | 0 |
| ws01-seed13303 | 2.135 | 0.642 | 1.194 | 2.627 | 5.149 | 7.349 | 19.41 | 0 |
| ws1-seed21101 | 2.803 | 1.120 | 1.573 | 3.030 | 4.993 | 7.694 | 111.93 | 1 |
| ws1-seed22202 | 2.620 | 0.883 | 1.680 | 3.375 | 5.639 | 8.199 | 19.90 | 0 |
| ws1-seed23303 | 2.350 | 1.137 | 1.535 | 3.136 | 4.882 | 6.560 | 297.80 | 5 |
| ba-seed41101 | 2.177 | 0.950 | 1.897 | 3.278 | 5.301 | 7.326 | 77.48 | 0 |
| ba-seed42202 | 3.425 | 0.832 | 1.837 | 3.090 | 4.857 | 6.137 | 31.11 | 0 |
| ba-seed43303 | 2.758 | 0.647 | 2.059 | 3.358 | 6.148 | 11.146 | 69.51 | 0 |
| imdb-a-seed51101 | 3.164 | 1.259 | 0.801 | 2.113 | 8.747 | 24.211 | 339.87 | 15 |
| imdb-b-seed51101 | 3.164 | 1.248 | 0.849 | 2.237 | 9.618 | 27.635 | 4026.77 | 14 |
| imdb-a-seed52202 | 3.059 | 0.813 | 0.813 | 2.221 | 10.977 | 32.114 | 1040.71 | 33 |
| imdb-b-seed52202 | 3.059 | 0.772 | 0.830 | 1.948 | 7.948 | 23.741 | 308.82 | 14 |
| imdb-a-seed53303 | 1.798 | 0.476 | 0.811 | 2.129 | 8.896 | 25.031 | 801.98 | 20 |
| imdb-b-seed53303 | 1.798 | 1.148 | 0.817 | 2.207 | 8.285 | 21.601 | 211.05 | 11 |
![Figure 9. All updates summarized by250-update rolling training means and every fixed validation check. Curves are per training seed, not confidence bands.](figures/09-learning-trajectories.png)

*Figure 9. All updates summarized by250-update rolling training means and every fixed validation check. Curves are per training seed, not confidence bands.* [Vector PDF](figures/09-learning-trajectories.pdf).

![Figure 10. Pre-clipping gradient diagnostics over correlated updates. Three markers per condition summarize separate runs; gradient percentiles are not independent-sample uncertainty.](figures/10-gradient-stability.png)

*Figure 10. Pre-clipping gradient diagnostics over correlated updates. Three markers per condition summarize separate runs; gradient percentiles are not independent-sample uncertainty.* [Vector PDF](figures/10-gradient-stability.pdf).

All saved training/validation losses and checked model-state tensors are finite;
there are zero recorded nonfinite likelihood results in completed numerical
records or generation metadata. There are **113 updates with gradient norm>100**
and **two>1000**, with the largest norm **4026.77** for IMDB B seed 51101. No clipping
is applied. These are occasional large finite gradients, not evidence of numerical
failure or proof that all intermediate values were benign. Component-resolved
historical gradients are not logged for every main update.

Training loss generally decreases, while calibrated validation rises for WS0.1,
WS1 and BA. WS0's late train/validation objectives settle near0.637/0.607, despite
poor generated topology. IMDB A's validation improves late even when structural
quality worsens in two seeds. Teacher-forced targets and free-running errors differ;
a smooth curve or a better checkpoint objective does not establish generation
convergence. No early-stopping claim is made.

Summed logged update-plus-validation intervals are **6.47 hours** over all 270,000
updates. Saved generation-function intervals total **272.27 seconds (4.54 minutes)**
over54 sets; these include their measured loading/calibration/generation sections
but exclude some post-export provenance/evaluation work and process startup.
Serialization, repeated history writes, scheduling, interruption downtime and
terminal pipeline overhead are not a complete end-to-end wall-clock benchmark.
The numerical sidecar for resumed IMDB B seed 52202 contains48 validation records
for its resumed segment, versus 60 for each uninterrupted run. Its history CSV still
contains all 60 finite checks; the first3113-update segment's detailed in-memory
nonfinite counter/BN sidecar was not durably exported before the logging exception.
We do not invent those missing instrument records. No reliable full evaluation-process timing is recorded. Per-run values are exported
in `training_runs.csv` and `generation_runs.csv`; these are observed CPU timings,
not forecasts of scalability.

## 9. Interpretation: evidence, mechanisms and open questions

| Claim | Evidence and consistency | Status / alternative explanation |
|---|---|---|
| Graph organization matters within this protocol | WS0 highest and WS1 lowest synthetic MMD means; seed ranges and size/triangle diagnostics agree on this contrast | Supported association; rewiring jointly changes several properties, not causal proof of modularity |
| Correct graph size or weighted mass certifies fidelity | WS0.1 often has30 nodes but3/6/14 topology classes; all synthetic mass preserved despite degree/motif errors | Refuted as a sufficient diagnostic in these saved outputs |
| Hierarchy choice affects final IMDB clustering | All paired B−A clustering deltas negative, but one near-null; initial weights and batch source order matched | Supported local pipeline sensitivity; includes membership/order, calibration and stochastic interactions |
| Offset7001 is universally better | Historical direction reverses and intermediate seed 53303 changes sign | Not established |
| Triangle placement causes the final A/B gap | Archived14 nonisomorphic training pairs; final differences in motifs/size/budgets | Plausible mechanism only; no isolated triangle intervention or current per-source attribution |
| Finite caps explain all poor graph generation | Cap-sized underfilled IMDB communities observed; synthetic weight-consistent failures persist without cap shortfall | Cap/completion contributes to a subset; cannot explain all fidelity deficits |
| Reduced capacity is the cause | Research model differs from released benchmark settings; no capacity intervention here | Unresolved; decoder policy, objective/calibration and data limits are alternatives |
**Explicit answer to RQ1:** structural variation is associated with substantial
fidelity differences in this fixed protocol. Ring-lattice recovery is consistently
poor; fully rewired WS has lower histogram discrepancies but remains inferior to
simple calibrated baselines. Size, mass, diversity and motifs expose different
failures, so MMD rankings must be interpreted jointly with these diagnostics.

**Explicit answer to RQ2:** changing only the archived hierarchy representation
and its derived training/inference statistics produces appreciable final paired
clustering differences on this fixed IMDB cohort, beyond identical initialization
and source order. Direction is consistent in the three final pairs, magnitude and
intermediate behavior depend on training seed. We cannot uniquely separate
hierarchical structure, numerical input order, BN-derived statistics and stochastic
generation contributions. Three matched pairs are descriptive evidence, not a
population significance claim.

## 10. Limitations and threats to validity

1. **Previously inspected held-out cohorts.** Source-ID test partitions were not
   used to fit model/root/baseline statistics in the frozen main pipeline, but
   earlier exploratory research inspected their outcomes. The final test is not
   pristine. Two main seed identities also participated in development selection;
   their main reruns are not additional independent evidence.
2. **Small fixed cohorts and dependence.** One120-graph cohort/condition; three
   trained models and60 samples/model; shared24 test graphs. Run SD describes
   train/sampling-seed variation conditional on that cohort. WS0 is a single
   isomorphism class; IMDB has cross-split structural duplicates.
3. **Single sampling realization per model.** Common A/B root requests and seeds
   do not ensure paired sample indices or independently estimate sampling variance.
   Full stochastic target paths can differ after hierarchy-dependent RNG use.
4. **Multiple properties change.** WS rewiring changes clustering, degree dispersion
   and community structure together. BA also changes edge count and attachment
   process; IMDB differs strongly in size and density. Dataset differences are not
   isolated causes. No correlation across six conditions is treated as causality.
5. **Capacity and implementation scope.** Width64/two community layers/six mixtures
   differs from benchmark-oriented settings; input projection adds1600 IMDB
   parameters. Fixed15k exposure is not proof of sufficient optimization for every
   family. The corrected likelihood and BN policy also differ from historical work.
6. **Metric limitations.** Histograms lose joint/topological information. MMD is a
   biased finite-sample statistic, W1 depends on units, and triangle counts are
   size/density-sensitive. Train-only real-real calibration is not a held-out noise
   floor. Degree-switch baselines intentionally preserve train degree information.
7. **Incomplete causal trace.** Saved leaf completion flags and per-component
   gradients are incomplete. Observed cap-sized shortfalls support a bounded
   interpretation but cannot identify all decoder decisions or a unique mechanism.
8. **Inference normalization.** Training-only equal-batch BN calibration avoids
   leakage but does not compute exact population moments for variable-size graphs.
   Hierarchy changes can affect its fitted buffers even under an identical policy.
9. **Primary/secondary distinction.** Earlier validation checkpoints illuminate
   nonmonotonic behavior; choosing them retrospectively as final results would
   bias the comparison. No test-based protocol revisions are made here.

## 11. Conclusions and project readiness

The strongest defensible findings are: (i) the ring-lattice stress test remains
poorly reproduced; (ii) apparently good node counts or conserved weighted budgets
can coexist with missing motifs and collapsed structural diversity; (iii) IMDB
hierarchy representation changes affect final clustering fidelity in matched models,
with variable magnitude and a protocol-dependent preferred offset; and (iv) simple
train-only baselines substantially constrain claims of learned structural quality.

The project is **ready for final formatting and presentation**, provided these
qualified results, invalid outputs and prior-exposure limitations remain visible.
No critical integrity defect blocks interpretation after the documented constructor
repair. Another tuning campaign is not required to finish this study. If future
work is undertaken, its purpose should be mechanism identification—separating
sampling/calibration/order effects, cap policy or capacity under a predeclared
control—not selecting a better-looking result from this test set. Those are open
questions, not new experiments launched or needed for the present conclusions.

## 12. Reproducibility, evidence navigation and references

The executable analysis is `analyze.py`; figures use `figures.py`; this prose/table
builder is `report.py`. Exact commands and integrity scope are in
[REPRODUCIBILITY.md](REPRODUCIBILITY.md). Every figure is available as PNG and vector
PDF. All primary seed results are in `primary_per_seed.csv`; full secondary results,
paired differences, source/community records, scalar arrays, training phases,
baseline seeds and verification details are exported alongside them. No historical
file, graph, checkpoint, frozen configuration or metric implementation was modified.

[1] [Frozen main matrix/methodology](../README.md), [readiness](../READINESS.md),
[manifest](../manifest.json), [final LR/budget decision](../../final-lr-comparison/final-decision/REPORT.md).

[2] [Numerical correction and train-only BN policy](../../numerical-stability-v2/REPORT.md).

[3] [WS source/seed report](../../ws-multiseed-2026-11-13/REPORT.md),
[BA report](../../ba-multiseed-2026-11-13/REPORT.md),
[IMDB provenance/usage and duplicate audit](../../imdb-binary/REPORT.md).

[4] [Development Phase B](../../development-phase-b/analysis-01/REPORT.md).

[5] [Hierarchy statistics](../../hierarchy-analysis/REPORT.md),
[WS symmetry](../../hierarchy-sensitivity/REPORT.md),
[IMDB A/B sensitivity](../../imdb-hierarchy-sensitivity/REPORT.md).

[6] [Edge/triangle mechanism study](../../imdb-hierarchy-mechanism/REPORT.md),
[A/B/C/D hierarchy swaps](../../imdb-hierarchy-swap/REPORT.md).

[7] [Training-tensor audit](../../imdb-tensor-audit/REPORT.md).

[8] [Research engineering architecture](../../protocol-engineering/README.md);
[released ENZYMES YAML](../../../configs/higen_Enz.yaml),
[Ego YAML](../../../configs/higen_Ego2.yaml),
[SBM YAML](../../../configs/higen_SBM.yaml). These local benchmark configuration
sources are distinct from a new audit of the publication's complete empirical setup.
HiGen is the ICLR2024 hierarchical graph-generation method; our results are a
controlled downstream investigation, not a reproduction claim for all paper tables.

[9] [Existing evaluation methodology audit](../../evaluation-audit/METHODOLOGY.md),
[current PSD metric implementation](../../../scripts/protocol_metrics.py),
[binary/weighted checks](../../../utils/structural_metrics.py).

### Appendix A. Complete primary per-seed results

| Condition | Train seed | Degree MMD² | Clust MMD² | Node W1 | Mean nodes | Mean clustering | Density | Valid HG /60 | Topology classes |
|---|---|---|---|---|---|---|---|---|---|
| WS p=0 | 1101 | 1.0511 | 1.0265 | 8.00 | 26.00 | 0.1487 | 0.1224 | 60 | 19 |
| WS p=0 | 2202 | 1.1231 | 1.2066 | 20.00 | 50.00 | 0.0053 | 0.0477 | 60 | 58 |
| WS p=0 | 3303 | 1.1553 | 1.2642 | 20.00 | 50.00 | 0.0000 | 0.0490 | 60 | 54 |
| WS p=0.1 | 11101 | 0.4039 | 0.3215 | 0.00 | 30.00 | 0.3352 | 0.1198 | 60 | 3 |
| WS p=0.1 | 12202 | 0.5143 | 0.4720 | 0.00 | 30.00 | 0.3874 | 0.1107 | 60 | 6 |
| WS p=0.1 | 13303 | 0.6432 | 0.4992 | 2.00 | 32.00 | 0.3114 | 0.1024 | 60 | 14 |
| WS p=1 | 21101 | 0.2211 | 0.0840 | 4.00 | 34.00 | 0.0578 | 0.0951 | 60 | 60 |
| WS p=1 | 22202 | 0.2543 | 0.1778 | 5.00 | 35.00 | 0.0378 | 0.0895 | 60 | 60 |
| WS p=1 | 23303 | 0.1694 | 0.1092 | 4.00 | 34.00 | 0.0583 | 0.0968 | 60 | 60 |
| BA | 41101 | 0.2503 | 0.3122 | 4.00 | 34.00 | 0.1356 | 0.0930 | 60 | 60 |
| BA | 42202 | 0.5246 | 0.3229 | 2.00 | 32.00 | 0.0686 | 0.0923 | 60 | 17 |
| BA | 43303 | 0.2194 | 0.3108 | 4.00 | 34.00 | 0.0720 | 0.0871 | 60 | 56 |
| IMDB A | 51101 | 0.4485 | 0.7056 | 15.02 | 37.43 | 0.2345 | 0.0907 | 55 | 58 |
| IMDB B | 51101 | 0.1740 | 0.3836 | 9.90 | 32.32 | 0.5707 | 0.2125 | 56 | 56 |
| IMDB A | 52202 | 0.0846 | 0.3889 | 3.68 | 18.75 | 0.7305 | 0.4445 | 59 | 60 |
| IMDB B | 52202 | 0.0990 | 0.3750 | 3.72 | 18.93 | 0.7608 | 0.4338 | 59 | 60 |
| IMDB A | 53303 | 0.4334 | 0.6436 | 23.95 | 46.37 | 0.2836 | 0.1010 | 59 | 52 |
| IMDB B | 53303 | 0.0882 | 0.4304 | 4.27 | 20.43 | 0.6879 | 0.4048 | 59 | 60 |

### Appendix B. Additional terminal structural summaries

| Condition | Mean clustering | Mean triangles | Mean density | Binary edges | Weighted mass | Root deficit /graph | Topology classes /60 |
|---|---|---|---|---|---|---|---|
| WS p=0 | 0.0514 ± 0.0844 | 2.38 ± 3.03 | 0.0730 ± 0.0428 | 50.80 ± 14.57 | 60.00 ± 0.00 | 0.00 ± 0.00 | 43.67 ± 21.46 |
| WS p=0.1 | 0.3447 ± 0.0389 | 13.46 ± 2.91 | 0.1110 ± 0.0087 | 50.35 ± 2.01 | 60.00 ± 0.00 | 0.00 ± 0.00 | 7.67 ± 5.69 |
| WS p=1 | 0.0513 ± 0.0117 | 3.93 ± 1.08 | 0.0938 ± 0.0038 | 53.64 ± 0.56 | 60.00 ± 0.00 | 0.00 ± 0.00 | 60.00 ± 0.00 |
| BA | 0.0921 ± 0.0377 | 3.99 ± 0.94 | 0.0908 ± 0.0032 | 48.94 ± 3.18 | 56.00 ± 0.00 | 0.00 ± 0.00 | 44.33 ± 23.76 |
| IMDB A | 0.4162 ± 0.2733 | 47.33 ± 48.42 | 0.2120 ± 0.2013 | 61.22 ± 6.51 | 73.95 ± 9.49 | 9.76 ± 9.71 | 56.67 ± 4.16 |
| IMDB B | 0.6731 ± 0.0959 | 88.61 ± 31.37 | 0.3504 ± 0.1203 | 69.14 ± 5.43 | 76.79 ± 6.01 | 6.92 ± 2.51 | 58.67 ± 2.31 |


### Appendix C. Distribution-level scalar discrepancies

| Condition | Density W1 (edge fraction) | Triangle W1 (triangles/graph) | Mean-degree W1 (neighbors/node) | Mean-clustering W1 |
|---|---|---|---|---|
| WS p=0 | 0.0756 ± 0.0243 | 27.62 ± 3.03 | 1.528 ± 0.183 | 0.4486 ± 0.0844 |
| WS p=0.1 | 0.0270 ± 0.0087 | 9.59 ± 2.91 | 0.714 ± 0.164 | 0.0566 ± 0.0230 |
| WS p=1 | 0.0441 ± 0.0038 | 2.34 ± 1.05 | 0.875 ± 0.076 | 0.0414 ± 0.0117 |
| BA | 0.0379 ± 0.0032 | 8.34 ± 0.94 | 0.798 ± 0.115 | 0.1617 ± 0.0366 |
| IMDB A | 0.3152 ± 0.1941 | 504.33 ± 48.42 | 5.578 ± 2.260 | 0.5288 ± 0.2733 |
| IMDB B | 0.1733 ± 0.1196 | 463.06 ± 31.37 | 3.690 ± 1.276 | 0.2719 ± 0.0959 |
![Figure 11. Complete empirical density, clustering and triangle distributions at 15k, by training seed versus the real held-out set. Triangle axes use symlog scaling; no sample is size-matched or removed.](figures/11-scalar-distributions.png)

*Figure 11. Complete empirical density, clustering and triangle distributions at 15k, by training seed versus the real held-out set. Triangle axes use symlog scaling; no sample is size-matched or removed.* [Vector PDF](figures/11-scalar-distributions.pdf).

The scalar W1 values compare whole unpaired empirical distributions, not just their means. In particular, heavy IMDB triangle tails are visible rather than replaced by an average. Correct node mean can coexist with a bimodal size distribution, as WS0 seed 1101 demonstrates.

For the fixed IMDB contrast, the mean clustering delta magnitude0.183 is comparable to the A between-run SD0.168 and exceeds the B SD0.030, while paired-delta SD0.156 shows strong seed interaction. These are descriptive comparisons, not independently estimated variance components over a population of SC0 seeds. Only two fixed offsets and one sampling realization/model were observed.
