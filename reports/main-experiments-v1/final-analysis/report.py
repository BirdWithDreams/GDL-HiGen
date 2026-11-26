"""Build report prose/tables from verified saved-record analysis; no experiments."""
import json,csv,statistics
from pathlib import Path
import numpy as np
O=Path(__file__).resolve().parent;D=json.loads((O/'analysis-data.json').read_text());V=json.loads((O/'verification.json').read_text());R=D['records']
CS=['ws0','ws01','ws1','ba','imdb-a','imdb-b'];N={'ws0':'WS p=0','ws01':'WS p=0.1','ws1':'WS p=1','ba':'BA','imdb-a':'IMDB A','imdb-b':'IMDB B'}
def a(c,k,split='test',step=15000):return next(r for r in R['aggregate'] if (r['condition'],r['metric'],r['split'],r['step'])==(c,k,split,step))
def fmt(x,d=4):return 'unavailable' if x is None else f'{x:.{d}f}'
def pm(c,k,d=4,split='test',step=15000):
 r=a(c,k,split,step);return fmt(r['mean'],d)+' ± '+fmt(r['sample_sd'],d)
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(map(str,r))+' |' for r in rows])
def fig(name,caption):return f'\n![{caption}](figures/{name}.png)\n\n*{caption}* [Vector PDF](figures/{name}.pdf).\n'
def primary_rows():return [r for r in R['rows'] if r['split']=='test']
primary=table(['Condition','Degree PSD MMD² ↓','Clustering PSD MMD² ↓','Node W1 (nodes) ↓','Generated nodes','Generated mean degree'],[[N[c],pm(c,'psd_mmd2_degree'),pm(c,'psd_mmd2_clustering'),pm(c,'nodes_wasserstein_1',2),pm(c,'nodes_generated_mean',2),pm(c,'mean_degree_generated_mean',3)] for c in CS])
text='''# Final scientific report: graph structure and hierarchical representation in HiGen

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

'''
text+=table(['Condition','Source definition/selection seed','SC0 offset','Training seeds','Sampling seeds'],[
['WS p=0','n=30, k=4; 141000','2718','1101 / 2202 / 3303','501101 / 502202 / 503303'],['WS p=0.1','n=30, k=4; 142000','2718','11101 / 12202 / 13303','511101 / 512202 / 513303'],['WS p=1','n=30, k=4; 143000','2718','21101 / 22202 / 23303','521101 / 522202 / 523303'],['BA','n=30, m=2; 241000','2718','41101 / 42202 / 43303','541101 / 542202 / 543303'],['IMDB A','Same 120 archived TU IDs; selection 341000','2718','51101 / 52202 / 53303','551101 / 552202 / 553303'],['IMDB B','Identical original graphs and split to A','7001','51101 / 52202 / 53303','551101 / 552202 / 553303']])
text+='''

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

'''
source_table=[]
for c in CS:
 rs=[r for r in D['source'] if r['condition']==c and r['split']=='test']
 source_table.append([N[c],fmt(np.mean([r['nodes'] for r in rs]),2),fmt(np.mean([r['edges'] for r in rs]),2),fmt(np.mean([r['density'] for r in rs])),fmt(np.mean([r['mean_degree'] for r in rs]),3),fmt(np.mean([r['mean_clustering'] for r in rs])),fmt(np.mean([r['triangles'] for r in rs]),2),fmt(np.mean([r['modularity'] for r in rs]))])
text+=table(['Condition','Nodes','Edges','Density','Mean degree','Clustering','Triangles','SC0 modularity'],source_table)
text+='''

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
in all designated checkpoints are finite. Additional inspection of all54 saved Adam states finds finite tensors, fixed learning rate and consistent initialized parameter counts; see `checkpoint_diagnostics.csv`. Audit output: `verification.json` and
`input-sha256.json`. These checks authenticate available records; they do not prove
that no undocumented external inspection or operation ever occurred.

Two execution problems are explicitly preserved:

1. **Training interruption:** IMDB B seed52202 was interrupted after update3113.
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

'''+primary+'\n'
text+=fig('01-rq1-mmd-baselines','Figure 1. Primary synthetic MMD²: bars/sample-SD and individual run dots. Baseline symbols are means across baseline RNG seeds, not trained-model replicates.')
text+='''
Among the synthetic models, WS p=1 has the lowest degree and clustering MMD² means,
followed by BA, WS p=0.1 and WS p=0. This ordering holds **for all clustering run
values across successive groups**: WS1 0.0840–0.1778, BA 0.3108–0.3229, WS0.1
0.3215–0.4992, WS0 1.0265–1.2642 have a small BA/WS0.1 overlap. Thus the mean
clustering ranking is clear but not strictly separated across every individual
run. Degree results overlap more: BA seed42202 has degree MMD² 0.5246 and WS0.1
seed11101 has 0.4039. These independent cross-condition seeds are not matched pairs.

The correct robust statement is **ring-lattice reproduction is consistently poor
and fully rewired WS is better within this model protocol**. A universal strict
per-seed ordering of all graph families is not demonstrated. The source families
change multiple properties together; this is not a causal modularity or hub effect.

'''
# Correct the preceding deliberately explicit ordering sentence to avoid a logical contradiction.
text=text.replace('This ordering holds **for all clustering run\nvalues across successive groups**:', 'Individual clustering run ranges are:')
text+=fig('02-rq1-structural-fidelity','Figure 2. Scalar topology and diversity at 15k. Red marks show held-out reference means; error bars are between-model sample SD. Topology classes count is descriptive, not an accuracy score.')
text+='''
### 5.2 What is captured and what fails

**WS p=0:** all three models miss 30 nodes. Seed1101 generates 30 graphs with 18 nodes
and 30 with 34, giving a misleading mean of 26; seeds2202/3303 each produce 60 graphs
with 50 nodes. Node W1 is 8/20/20. Real communities are five groups of six nodes;
generated community mean sizes are 5.2/10/10, with seed1101's pooled mean also hiding
small/large community modes. Mean local clustering is 0.0514 versus 0.5 and mean
triangles 2.38 versus 30. All 180 terminal hierarchies are weight-consistent and
preserve mass60. The failure is therefore not explained by an empty graph or lost
mass alone. Reallocation to weighted edges and incorrect community sizes coexist.

**WS p=0.1:** seeds11101/12202 generate 30 nodes and seed13303 generates32, giving
node W1 0/0/2. Yet degree MMD² remains 0.5205 ±0.1198 and mean degree is below four.
Most strikingly, the 60 outputs contain **3/6/14 exact topology classes**, versus a
structurally varied source cohort. Near-correct size and clustering mean do not
imply recovered source diversity. All outputs retain mass60, but mean binary edges
are about50.35 instead of60; multiple units of mass share individual edges.

**WS p=1:** its MMDs are lowest among these synthetic HiGen runs, and all three sets
have 60 distinct topology classes. It still generates 34/35/34 nodes, mean degree
below four and mean local clustering 0.0513 versus real0.0927. Simpler random graph
baselines perform better on both primary MMDs. It is the relative best condition,
not a demonstration of accurate graph generation.

**BA:** generated node counts are 34/32/34. Mean local clustering 0.0921 is well below
real0.2531, and triangles 3.99 versus12.33. Degree MMD² has substantial run variation
(0.2503/0.5246/0.2194); topology classes are60/17/56. These results document deficits
in the hub-dominated source family but do not isolate failure to represent hubs:
size, mean degree, motif structure and source distribution differ simultaneously.

### 5.3 Calibrated comparisons

'''
base_table=[]
for c in ['ws0','ws01','ws1','ba','imdb']:
 for method,label in [('er_train_joint','ER'),('degree_switch_train','Degree switches'),('real_real','Train-only real/real')]:
  vals=[]
  for k in ['psd_mmd2_degree','psd_mmd2_clustering','nodes_wasserstein_1']:
   r=next(x for x in R['calibration_aggregate'] if (x['cohort'],x['method'],x['split'],x['metric'])==(c,method,'test',k));vals.append(fmt(r['mean'])+' ± '+fmt(r['sample_sd']))
  base_table.append([N.get(c,'IMDB shared'),label,*vals])
text+=table(['Cohort','Comparator','Degree MMD²','Clustering MMD²','Node W1'],base_table)
text+='''

WS0 HiGen is worse than ER on both MMD means; degree switches exactly match its
degree distribution but destroy much clustering. WS0.1 HiGen improves mean clustering
MMD over ER (0.4309 versus0.5390) and degree switches (0.6748), but has worse degree
MMD than ER and much worse than degree switches. WS1 and BA HiGen are worse than both
simple baselines on both primary MMD means. Degree-preserving baselines have a
built-in advantage on degree; their low clustering discrepancy on WS1/BA additionally
shows these metrics alone are weak certificates of learned higher-order structure.
No model is claimed to beat the entire baseline suite.

### 5.4 Secondary trajectories

'''
trajectory=[]
for c in CS:
 for step in [5000,10000,15000]:trajectory.append([N[c],step,pm(c,'psd_mmd2_degree',4,'validation',step),pm(c,'psd_mmd2_clustering',4,'validation',step),pm(c,'nodes_wasserstein_1',2,'validation',step)])
text+=table(['Condition','Updates','Validation degree MMD²','Validation clustering MMD²','Validation node W1'],trajectory)
text+=fig('05-quality-trajectories','Figure 3. Predefined secondary validation trajectories, with seed-level points and between-run SD. Final test scores are not substituted for earlier validation points.')
text+='''
WS0 remains poor at all three checkpoints. WS0.1 worsens at10k and partly recovers;
BA similarly shows no uniform fidelity improvement. WS1 degree MMD improves with
more updates, while its node W1 worsens from10k to15k and clustering is nonmonotonic.
Thus common fixed training exposure is controlled, but generation convergence is
not established. The report retains15k rather than retrospectively selecting5k/10k.

## 6. RQ2: matched IMDB hierarchy sensitivity

### 6.1 Primary paired results

'''
pair_table=[]
for seed in [51101,52202,53303]:
 aa=next(r for r in primary_rows() if r['condition']=='imdb-a' and r['seed']==seed);bb=next(r for r in primary_rows() if r['condition']=='imdb-b' and r['seed']==seed)
 pair_table.append([seed,fmt(aa['psd_mmd2_clustering']),fmt(bb['psd_mmd2_clustering']),fmt(bb['psd_mmd2_clustering']-aa['psd_mmd2_clustering']),fmt(aa['psd_mmd2_degree']),fmt(bb['psd_mmd2_degree']),fmt(bb['psd_mmd2_degree']-aa['psd_mmd2_degree']),fmt(aa['nodes_wasserstein_1'],2),fmt(bb['nodes_wasserstein_1'],2)])
text+=table(['Training seed','Clust A','Clust B','Δ B−A','Degree A','Degree B','Δ B−A','Node W1 A','Node W1 B'],pair_table)
text+='''

Clustering MMD² falls from **0.5794 ±0.1678 (A)** to **0.3963 ±0.0298 (B)**.
Paired B−A changes are **−0.32195, −0.01391, −0.21330**, mean **−0.18305 ±0.15623**.
The direction is consistent across all three final matched seeds; magnitude is
not. Seed52202 is a near-null contrast compared with the other two. Degree improves
in two seeds and worsens slightly in52202; paired mean **−0.20176 ±0.19053**.
Node W1 changes average **−8.2556 ±10.2262 nodes**, again dominated by two seeds.

'''+fig('03-rq2-paired-results','Figure 4. Primary matched A/B results. Lines pair trained models by seed; y-axis scales differ and no graph-index pairing is implied.')
text+='''
B raises generated mean local clustering from **0.4162 ±0.2733** to
**0.6731 ±0.0959**, closer to real **0.9450**. Mean density rises from0.2120 to0.3504
(real0.5230), while triangle means rise47.33→88.61 (real551.67). These are improvements
in some structural diagnostics, but substantial motif deficits remain. Seed52202
actually decreases triangles102.97→100.57 and density0.4445→0.4338, so the aggregate
improvement does not describe every secondary metric in every seed.

Primary weighted validity is173/180 (A) versus174/180 (B), only one graph apart.
This is much smaller than the MMD gap and does not justify saying B solves hierarchy
completion. Both remain below the degree-switch baseline's degree fidelity; B's
clustering MMD0.3963 is also slightly above ER0.3717 and degree switches0.3607 on this
particular final reference set. Baseline RNG SD is not uncertainty over model seeds.

### 6.2 Trajectory dependence and teacher-forced loss

'''+fig('04-rq2-delta-trajectories','Figure 5. B−A validation discrepancies across checkpoints, shown separately for each matched training seed. Negative is better for B.')+'''
B's mean validation clustering discrepancy is lower at5k, essentially equal at10k,
and lower at15k. For seed53303, the clustering delta is negative at5k, positive at10k
(+0.0221), then negative at15k. Therefore the terminal direction is consistent but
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

'''+fig('06-size-distributions','Figure 6. Empirical node and pooled community-size CDFs, separated by training seed. Community units are not independent trained-model replicates. Black test-partition curves are descriptive; raw test topology is identical for IMDB A/B.')+fig('07-validity-budget-weights','Figure 7. Terminal weighted validity, requested-root mass shortfalls and binary-versus-weighted edges. All basic-validity/connectivity counts are60/60 per run.')+'''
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
joint distribution, and only60 samples per seed need not match the test tail.
Part of the raw triangle discrepancy can therefore reflect size/density and root
sampling differences, as well as failures within generated communities.

**Incomplete hierarchies:** all3,240 outputs are connected/basic-valid, but3195 pass
weighted hierarchy validation. Every one of the45 failures has nonzero requested-
root-to-leaf mass deficit; none is excluded from MMDs or scalar summaries. All failures
occur on IMDB. At15k, A has7 invalid graphs with total root deficit1756; B has6 with
deficit1245. A's summed internal-community deficit is1738, distinct from the larger
1756 root deficit; B's internal/root totals both1245. These different budget scopes
must not be conflated.

Eight underfilled A communities and six underfilled B communities at15k have exactly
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
A4→12→7; B11→5→6 at5k/10k/15k. Numerical stability has not eliminated structural
completion failures. Whether different training, capacity, calibration or decoder
allocation would prevent them is untested.

'''+fig('08-saved-graph-examples','Figure 8. Existing real/generated graph illustrations. Deterministic selection uses the first training seed and nearest-median node count, first tie; these are not best-quality samples. Layout seed2026 changes coordinates only; original weighted samples are untouched.')+'''
## 8. Training dynamics, numerical behavior and computation

'''
train_table=[]
for r in D['training']:train_table.append([r['job'],fmt(r['initial_loss'],3),fmt(r['final_loss'],3),fmt(r['final_validation'],3),fmt(r['grad_median'],3),fmt(r['grad_p95'],3),fmt(r['grad_p99'],3),fmt(r['grad_max'],2),r['gradient_gt_100']])
text+=table(['Run','First train loss','Final train loss','Final calibrated val','Grad median','P95','P99','Maximum','>100'],train_table)
text+=fig('09-learning-trajectories','Figure 9. All updates summarized by250-update rolling training means and every fixed validation check. Curves are per training seed, not confidence bands.')+fig('10-gradient-stability','Figure 10. Pre-clipping gradient diagnostics over correlated updates. Three markers per condition summarize separate runs; gradient percentiles are not independent-sample uncertainty.')
text+='''
All saved training/validation losses and checked model-state tensors are finite;
there are zero recorded nonfinite likelihood results in completed numerical
records or generation metadata. There are **113 updates with gradient norm>100**
and **two>1000**, with the largest norm **4026.77** for IMDB B seed51101. No clipping
is applied. These are occasional large finite gradients, not evidence of numerical
failure or proof that all intermediate values were benign. Component-resolved
historical gradients are not logged for every main update.

Training loss generally decreases, while calibrated validation rises for WS0.1,
WS1 and BA. WS0's late train/validation objectives settle near0.637/0.607, despite
poor generated topology. IMDB A's validation improves late even when structural
quality worsens in two seeds. Teacher-forced targets and free-running errors differ;
a smooth curve or a better checkpoint objective does not establish generation
convergence. No early-stopping claim is made.

Summed logged update-plus-validation intervals are **6.47 hours** over all270,000
updates. Saved generation-function intervals total **272.27 seconds (4.54 minutes)**
over54 sets; these include their measured loading/calibration/generation sections
but exclude some post-export provenance/evaluation work and process startup.
Serialization, repeated history writes, scheduling, interruption downtime and
terminal pipeline overhead are not a complete end-to-end wall-clock benchmark.
The numerical sidecar for resumed IMDB B seed52202 contains48 validation records
for its resumed segment, versus60 for each uninterrupted run. Its history CSV still
contains all60 finite checks; the first3113-update segment's detailed in-memory
nonfinite counter/BN sidecar was not durably exported before the logging exception.
We do not invent those missing instrument records. No reliable full evaluation-process timing is recorded. Per-run values are exported
in `training_runs.csv` and `generation_runs.csv`; these are observed CPU timings,
not forecasts of scalability.

## 9. Interpretation: evidence, mechanisms and open questions

'''
text+=table(['Claim','Evidence and consistency','Status / alternative explanation'],[
['Graph organization matters within this protocol','WS0 highest and WS1 lowest synthetic MMD means; seed ranges and size/triangle diagnostics agree on this contrast','Supported association; rewiring jointly changes several properties, not causal proof of modularity'],['Correct graph size or weighted mass certifies fidelity','WS0.1 often has30 nodes but3/6/14 topology classes; all synthetic mass preserved despite degree/motif errors','Refuted as a sufficient diagnostic in these saved outputs'],['Hierarchy choice affects final IMDB clustering','All paired B−A clustering deltas negative, but one near-null; initial weights and batch source order matched','Supported local pipeline sensitivity; includes membership/order, calibration and stochastic interactions'],['Offset7001 is universally better','Historical direction reverses and intermediate seed53303 changes sign','Not established'],['Triangle placement causes the final A/B gap','Archived14 nonisomorphic training pairs; final differences in motifs/size/budgets','Plausible mechanism only; no isolated triangle intervention or current per-source attribution'],['Finite caps explain all poor graph generation','Cap-sized underfilled IMDB communities observed; synthetic weight-consistent failures persist without cap shortfall','Cap/completion contributes to a subset; cannot explain all fidelity deficits'],['Reduced capacity is the cause','Research model differs from released benchmark settings; no capacity intervention here','Unresolved; decoder policy, objective/calibration and data limits are alternatives']])
text+='''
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

'''
text+=table(['Condition','Train seed','Degree MMD²','Clust MMD²','Node W1','Mean nodes','Mean clustering','Density','Valid HG /60','Topology classes'],[[N[r['condition']],r['seed'],fmt(r['psd_mmd2_degree']),fmt(r['psd_mmd2_clustering']),fmt(r['nodes_wasserstein_1'],2),fmt(r['nodes_generated_mean'],2),fmt(r['mean_clustering_generated_mean']),fmt(r['density_generated_mean']),r['hierarchy_valid_count'],r['exact_topology_classes']] for r in primary_rows()])
text+='''

### Appendix B. Additional terminal structural summaries

'''+table(['Condition','Mean clustering','Mean triangles','Mean density','Binary edges','Weighted mass','Root deficit /graph','Topology classes /60'],[[N[c],pm(c,'mean_clustering_generated_mean'),pm(c,'triangles_generated_mean',2),pm(c,'density_generated_mean'),pm(c,'binary_edges_mean',2),pm(c,'weighted_mass_mean',2),pm(c,'root_budget_deficit_mean',2),pm(c,'exact_topology_classes',2)] for c in CS])+'\n'
text+='\n\n### Appendix C. Distribution-level scalar discrepancies\n\n'
text+=table(['Condition','Density W1 (edge fraction)','Triangle W1 (triangles/graph)','Mean-degree W1 (neighbors/node)','Mean-clustering W1'],[[N[c],pm(c,'density_wasserstein_1'),pm(c,'triangles_wasserstein_1',2),pm(c,'mean_degree_wasserstein_1',3),pm(c,'mean_clustering_wasserstein_1')] for c in CS])
text+=fig('11-scalar-distributions','Figure 11. Complete empirical density, clustering and triangle distributions at15k, by training seed versus the real held-out set. Triangle axes use symlog scaling; no sample is size-matched or removed.')
text+='\nThe scalar W1 values compare whole unpaired empirical distributions, not just their means. In particular, heavy IMDB triangle tails are visible rather than replaced by an average. Correct node mean can coexist with a bimodal size distribution, as WS0 seed1101 demonstrates.\n'
text+='\nFor the fixed IMDB contrast, the mean clustering delta magnitude0.183 is comparable to the A between-run SD0.168 and exceeds the B SD0.030, while paired-delta SD0.156 shows strong seed interaction. These are descriptive comparisons, not independently estimated variance components over a population of SC0 seeds. Only two fixed offsets and one sampling realization/model were observed.\n'
import re
text=re.sub(r'(?<![A-Za-z0-9_/-])(all|All|real|versus|seed|from|at|of|both|in|to|than|below|above|with|only|among)(?=\d)',r'\1 ',text)
(O/'FINAL_REPORT.md').write_text(text)
# Compact executive and presentation summaries use the same exact tables.
executive='''# Executive summary

**Scope:** 18 trained models; 15,000 updates each; 54 checkpoint generation sets,
3,240 retained samples; primary held-out reporting at15k. Corrected width64 HiGen,
constant Adam0.0001, stable masked likelihood, training-only calibrated BN, no clipping.
All14,055 verification checks passed. This analysis launched no new experiments.

'''+primary+'''

**RQ1:** the ring-lattice stress test is consistently hardest and fully rewired WS
has the lowest synthetic MMDs. This is a relative ranking: WS1 and BA still lose to
both simple training-only baselines on both primary MMD means. WS0.1 often has the
right30 nodes but only3/6/14 topology classes among60 outputs. Correct size or
conserved mass alone does not establish fidelity.

**RQ2:** IMDB B has lower final clustering MMD in all three matched seeds:
B−A = −0.32195, −0.01391, −0.21330; mean −0.18305 ±0.15623. Initial weights, source
order, source IDs and root requests match. Effect magnitude and intermediate
trajectories vary; this local pipeline comparison does not isolate triangle
placement, ordering, BN calibration or sampling effects. The historical direction
was opposite under a different protocol/kernel, so neither offset is universally best.

**Structural validity:** all3,240 outputs are basic-valid and connected;3195 pass
weighted hierarchy checks. All45 failures occur on IMDB and have root mass shortfalls.
At the primary checkpoint, A/B have7/6 invalid graphs out of180 each. All remain in
reported metrics. Most saved completion traces do not expose leaf completion flags.

**Execution correction:** the first generation attempt failed before decoder/sample1
because journal integers reached a tensor-only root constructor. The isolated
adapter restores the input type; preserved failure/root/RNG hashes and two archived
constructor tests support no changed decoder or replaced draw. All trained identities
and export/journal chains verify. One training logging interruption was resumed.

**Limitations:** three seeds, one cohort/condition, one sampling seed/model, previously
inspected test cohorts, IMDB structural duplicates, degenerate WS0, size-dependent
metrics and reduced/different benchmark capacity. No claims of population significance,
causal motifs, convergence or universal HiGen limitations are warranted.

**Readiness:** ready for final formatting and presentation. No further tuning is
needed to report the completed study. See `FINAL_REPORT.md`, the CSVs and figure PDFs.
'''
executive=re.sub(r'(?<![A-Za-z0-9_/-])(all|All|real|versus|seed|from|at|of|both|in|to|than|below|above|with|only|among)(?=\d)',r'\1 ',executive)
(O/'EXECUTIVE_SUMMARY.md').write_text(executive)
presentation='''# Presentation-oriented research synthesis

## Motivation and method (slides1–2)

**Question:** does graph organization change hierarchical graph-generation fidelity,
and does decomposing the same topology differently change the result?

Show four synthetic conditions plus paired IMDB hierarchies. All use120 source IDs,
84/12/24 splits, width64,15k fixed updates, three training seeds,60 saved samples per
checkpoint. Explain binary topology versus weighted edge budgets. Primary15k is fixed;
5k/10k are secondary validation trajectories. Tests were historically exposed.

## Five strongest findings (slides3–6)

1. **Relative fidelity depends on structure.** WS0 degree/clustering MMD²
   1.1098/1.1658 versus WS1 0.2149/0.1237. Show `01-rq1-mmd-baselines.pdf` and
   explicitly keep the simple baselines visible: a relative win is not absolute fidelity.
2. **Size is not enough.** WS0.1 node W1 is0.67 ±1.15, but only3/6/14 topology
   classes appear among60 outputs per seed. Show `02-rq1-structural-fidelity.pdf`.
3. **Hierarchy changes matter locally, with unequal seed effects.** IMDB clustering
   A0.5794 ±0.1678 versus B0.3963 ±0.0298; paired changes −0.322/−0.014/−0.213.
   Show `03-rq2-paired-results.pdf`; do not present only aggregate bars.
4. **Connected and weight-consistent are different.** All3,240 connected/basic-valid;
   45 weighted failures retained. Synthetic mass can be exact while triangles and
   node counts are wrong. Show `07-validity-budget-weights.pdf`.
5. **Training objective is not free-running fidelity.** A has lower final calibrated
   validation loss in all IMDB pairs, while B has better final clustering MMD.
   Show selected panels of `09-learning-trajectories.pdf` alongside the paired plot.

## Interpretation and qualifications (slide7)

Supported: local structure- and representation-dependent behavior in this frozen
pipeline. Not established: one causal triangle mechanism, an ordering effect alone,
a universally better SC0 offset, or an intrinsic limitation of all HiGen variants.
Three seeds/one cohort and one generation realization per model limit uncertainty.
WS0 is one topology class; IMDB has source-structure duplicates across splits.
Historical narrow-width/squared-TV results cannot be numerically pooled with PSD
main results; the preferred A/B direction reverses across protocols.

## Suggested visual sequence

- Primary: figures01,02,03,07.
- Mechanism illustration: figure08 saved examples (median-size selection, not best cases).
- Backup: figure04 seed-specific sign changes; figure06 size/community CDFs;
  figure09 learning curves; figure10 finite gradient tails.
- Keep units explicit: SD over three runs, distributions over generated graphs,
  matched model deltas for A/B. Community counts are not model replicates.

## Execution footnote

A pre-sample root-constructor type bug was corrected with a separately recorded
adapter; checkpoints/decoder were unchanged and no generated sample was replaced.
Its provenance and the resumed logging interruption are documented, not hidden.
The completed project is ready to present; no additional campaign is required.
'''
presentation=re.sub(r'(?<![A-Za-z0-9_/-])(all|All|real|versus|seed|from|at|of|both|in|to|than|below|above|with|only|among)(?=\d)',r'\1 ',presentation)
(O/'PRESENTATION_SUMMARY.md').write_text(presentation)
print('Wrote FINAL_REPORT.md, EXECUTIVE_SUMMARY.md, PRESENTATION_SUMMARY.md')
