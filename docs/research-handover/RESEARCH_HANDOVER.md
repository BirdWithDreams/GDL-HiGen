# HiGen research handover: datasets, decomposition and generation fidelity

**Prepared:** 2026-11-26. **Scope:** Fatih's dataset and hierarchical-representation
research contribution to the Graph Deep Learning (GDL) team project.
**Canonical completed study:** corrected width-64 main research v1.
**Status:** scientific experiments complete; documentation/review stage only.

This is a technical reference and handover, not the final short team submission.
Read [the quick-start](README.md) for navigation, [reproduction](REPRODUCTION_GUIDE.md)
for practical commands, and [GPU recommendations](GPU_EXPERIMENTS.md) for proposals.
No training, generation, coarsening or new scientific evaluation was run to prepare
this document. Existing results, source and historical reports are read only.

## A. Executive summary and contribution boundaries

My original responsibility was to integrate new graph datasets and evaluate HiGen,
while teammates handled permutation ablations and backbone changes. The project
progressed from getting an Apple Silicon CPU pipeline working to examining why
hierarchical representations and free-running generation can disagree with scalar
training objectives. It did not begin as a capacity or decoder redesign study.

**Research question 1 (RQ1):** How does graph structural variation affect generation fidelity?
**Research question 2 (RQ2):** How sensitive is the pipeline to stochastic hierarchical preprocessing,
relative to variation across matched training seeds?

The completed main study contains **18 models × 15,000 updates = 270,000 updates**,
54 saved checkpoint-generation sets, **3,240 retained HiGen graphs**, three seeds per
condition, 1,800 train-fitted baseline graphs and 30 real-real calibrations. Its
primary endpoint is 15k; earlier checkpoints are diagnostic, not selectable winners.
The research added WS/BA/IMDB infrastructure, trustworthy split/cache/provenance
controls, full-state resumable training and diagnostics, a masked-normalization
correction, a versioned training-only inference normalization policy, and positive-semidefinite (PSD) kernel maximum mean discrepancy (MMD)
structural comparisons. Historical methods and negative outcomes remain archived.

The strongest findings are that ring-lattice recovery remains poor; good node counts
or weighted budgets can conceal missing motifs and low diversity; and changing
IMDB hierarchy representation changes final clustering fidelity with variable
seed-dependent effect. IMDB B improves final clustering in all three main matched
pairs, reversing the older narrow-model result. The reversal is not attributable
to one changed protocol component. Simple train-only baselines substantially
qualify claims about the relative best-performing synthetic condition.

All outputs are connected/basic-valid, but **45/3,240** fail weighted hierarchy checks
and remain included. No universal failure of HiGen, causal triangle explanation,
optimality, convergence or statistical generality from three seeds is claimed.
The study is ready to integrate into a team report and presentation.

### Ownership and provenance: what can actually be attributed

| Layer | Evidence and attribution | Boundary |
|---|---|---|
| Original HiGen | Upstream Karami-m commits through `7a3b6dc`; original model/runner, hierarchy/coarsening, GraphGPS-derived code, likelihood and decoder framework | Existing algorithms are not my inventions |
| Existing teammate setup | Commit `464a34600b12fd1bfd87f9ebcfdeb7d99d9d6c83`, authored by Andrii Zhuravlov: Windows CUDA environment, smoke config and compatibility edits | Do not attribute that committed contribution to Fatih |
| Individual research | This handover's datasets, analyses, corrected opt-in protocol, reports and terminal-run matrix, supported by task-specific changelogs and artifacts | These changes are largely uncommitted; Git alone does not establish line-by-line authorship |
| Shared model files | Original implementation plus prior teammate changes and documented local smoke/trace fixes | A modified file is not wholly authored by one contributor |
| Teammate permutation/backbone studies | User-declared team responsibilities; no completed study for those teammates was established from the inspected local branches/artifacts | Do not invent their results or imply those contributions are absent elsewhere |
| Proposals | Conditional WS coarsening retraining, 30k main budget, GPU migration, higher capacity and alternative decoding/completion | Separate from executed work; some plans were deliberately not run |

Current branch `new-datasets` and its local tracking branch point to `464a346`.
The working tree contains extensive pre-existing modifications and untracked
research files. **A fresh clone at that revision does not contain this completed
research package.** A reviewed source overlay or an explicitly approved later
commit is needed. No commit or push is made by this handover task. See
[artifact manifest](ARTIFACT_MANIFEST.md) for transfer boundaries and sizes.

An important historical-navigation warning: `EXPERIMENT_LOG.md` still describes
width16 and the old kernel as its baseline, and some preparation READMEs say
“not launched.” Those statements describe their stage/date. Later completion
records and final-analysis reports supersede them as execution status, without
rewriting the historical documents.

## B. HiGen background, representation and terminology

![Representation and generation pipeline](figures/hierarchy-pipeline.svg)

### B.1 Hierarchical graphs and budgets

A graph has nodes and edges; here a source graph is a simple undirected unweighted
NetworkX graph. A hierarchical graph (HG) adds a community partition and a coarser
weighted graph. A coarse node represents a whole community. Its diagonal/self-loop
weight records edges inside that community; an off-diagonal edge records mass
between two communities. A coarse self-loop is an accounting device, not permission
for a forbidden leaf self-loop. Coarse `child_nodes` map back to leaf vertices.

If S is a community membership matrix and A is an undirected adjacency matrix,
`S A Sᵀ` double-counts internal edges on its diagonal; the coarsener halves that
diagonal. Off-diagonal weights count cross-community edges. The resulting budget
can later be allocated among integer-weight edges during generation. An HG is
checked by aggregating its generated leaf weights back into those coarse budgets.

**Concrete triangle example:** the unchanged triangle a–b–c–a has three edges and
one triangle. Partition `{a,b,c}` puts all three edges and that triangle inside one
community. Partition `{a,b}|{c}` gives one internal edge and two between-community
edges; the same triangle now spans two communities. The topology did not change,
but different HiGen internal/bipartite mechanisms receive different targets. This
makes a mechanism plausible; it does not establish that triangle placement alone
caused an observed generation difference.

### B.2 Spectral coarsening (SC0), offset, modularity and ARI

SC0 is the repository's spectral-clustering coarsening variant. For ordinary graphs,
`apply_coarsening_spectral` searches cluster counts from
`max(2, int(0.7√n))` to `min(n, int(1.3√n))`; for n=30 this is K=3…7. It uses a
precomputed adjacency affinity, **1,000 spectral-clustering initializations**, and
retains the partition with highest observed modularity. Seeds make stochastic
preprocessing reproducible. This is the original search policy, not a newly chosen
community algorithm. Modularity Q compares within-community edges against a
configuration-model expectation; a high Q is descriptive, not proof of useful
hierarchy or generative quality.

A **coarsening offset** enters each source's clustering seed (offset+sample identity;
TU source ID for IMDB). A **training seed** controls initialization and optimization
randomness through random number generators (RNGs). A **sampling seed** controls generation. They are different interventions.
Re-running training with a new seed does not create a new source cohort; re-running
SC0 with a different offset can change representation while preserving topology.

Adjusted Rand Index (ARI) compares two assignments on the same nodes, adjusting
pairwise cluster agreement for chance. ARI=1 is identical partition membership up
to community-label names; near0 is chance-level agreement; negative values are
possible. Low ARI does not imply non-equivalent intrinsic hierarchy: rotating the
same regular partition around a symmetric ring changes which labeled nodes share
a community but can produce the same structure under a ring automorphism.

A **weighted coarse-graph isomorphism** is a relabeling of coarse nodes preserving
adjacency and weights, including internal-budget self-loops. It is more informative
than comparing community label numbers, but does not establish identical leaf
memberships, ordered candidate arrays, positional encodings or model-input tensors.

### B.3 BFSDC ordering and model-consumed tensors

BFSDC means modified **breadth-first search with descending cutset weight** in this
implementation—not degree centrality. `bfs_modified_visit` uses `(-w,-w_self,deg0)`
as its ordering key. Community blocks are made contiguous and child/parent node
indices updated. Its sibling BFSAC uses ascending cutset weight. The baseline here
uses BFSDC and one canonical ordering; we did not run a permutation ablation.

NetworkX/HG objects are not directly the network input. `HigenData.__getitem__`
loads a hierarchy, derives structural features, samples autoregressive part-prefix
steps and constructs bipartite candidates. `collate_fn` assigns batch offsets,
parent links, candidate edge indices, targets and grouping counts. These numeric
arrays are the **model-consumed tensors**. Equivalent weighted coarse graphs can
therefore differ at the actual forward-input boundary. The historical tensor audit
measured this distinction; it did not prove a pure ordering effect on an exact
mathematical model.

### B.4 Networks, encodings and likelihood

GraphGPS combines local graph message passing (CustomGatedGCN in these GPS paths)
with global Transformer attention. The model also has augmented-community graph neural network (GNN)
modules and separate internal/between-community predictors. A global hidden width
is not the entire architecture: community depth, GPS depth, heads, mixture count,
input projection and context branches also matter.

SignNet handles the sign ambiguity of Laplacian eigenvectors; random-walk structural
encoding (RWSE) and cycle encodings provide other graph-derived descriptors. They
are existing model encodings. “Structure only” for IMDB means no classification
labels or artificial external node features, not removing HiGen's native structural
features. BatchNorm (BN) uses activation statistics; its inference policy matters.

For valid candidate positions V, logits z define
`p_j = exp(z_j)/sum_{i∈V} exp(z_i)`. Given total edge count/mass N, a multinomial
allocates integer counts y with sum N. Its negative log-likelihood (NLL) is the training loss contribution; its log probability includes the factorial
coefficient `N! / product(y_j!)`. A mixture models several such allocations and
combines their likelihoods with learned mixture weights. HiGen also uses binomial
cut/self-budget terms and hierarchical averaging. The corrected calculation
preserves this intended likelihood; the complete weighted training objective is
not newly claimed to be an exact normalized joint likelihood of an unlabeled graph.

### B.5 Generation, “mode” and stopping

The frozen decoder first samples training-fitted root statistics, then expands
communities autoregressively, followed by between-community edges. It uses mixture
argmax, binomial mode and an approximate multinomial mode. **Important source detail:**
`utils/loss.py::multinomial_sampler(mode=True)` samples50 candidates (10×5) and picks
the one with highest log probability. Its `mode=False` path still picks the best of
five candidates. Thus neither path is an ordinary single ancestral multinomial
draw; “mode” does not mean the whole generation pipeline is deterministic.

Mass-based completion, configured connectedness and a finite per-community node
loop influence termination. The source-derived limit is31 for synthetic conditions
and56 for IMDB; it is not a global final-node-count constraint. A graph can have185
nodes by combining multiple communities without violating a56-node community cap.
Root node count is soft conditioning, not an enforced sum across child sizes.

Source references: [coarsener](../../utils/dataset/graph_corsening.py),
[ordering](../../utils/dataset/graph_reorder.py),
[HG/PMF representation](../../utils/graph_helper.py),
[input assembly](../../utils/higen_data.py),
[model](../../model_higen.py), [GNN components](../../utils/gnn_model.py),
[legacy likelihood/samplers](../../utils/loss.py).

## C. Dataset integration and seed identities

### C.1 Why these graph families

WS keeps n=30, k=4 and60 edges while changing rewiring p=0/0.1/1: regular lattice,
partially rewired organization, and fully rewired topology. Several structural
properties change together; p is not a pure “hierarchy quality” knob. BA n=30,m=2
adds preferential attachment and hubs, but its56 edges and attachment distribution
also differ. IMDB introduces real-world, variable-sized, dense ego-like graph
structure. It is not a controlled real-versus-synthetic causal contrast.

All current source cohorts contain120 graph identities with deterministic84/12/24
splits (`RandomState(2026).permutation(120)` contiguous slices). Early integration
cohorts had30 graphs and24/3/3 splits; do not mix their files with the final cohorts.
No disconnected sample was silently replaced; all selected sources happened to be
connected. Integer relabeling preserves undirected topology. No LCC extraction or
structure deduplication changes the requested distributions.

### C.2 Source definitions, caching and adapters

| Condition | Source seed/selection | Main cache (relative to repository root) |
|---|---|---|
| WS p=0 | 141000+index, index0…119 | `data/ws/ws120_n30_k4_p000/e60ed6fa4d05819b` |
| WS p=0.1 | 142000+index | `data/ws/ws120_n30_k4_p010/7ce784da8f42f988` |
| WS p=1 | 143000+index | `data/ws/ws120_n30_k4_p100/ee84fa57670cc469` |
| BA | 241000+index; NetworkX default initial star(m+1) | `data/ba/ba120_n30_m2/3124433ea041b3e0` |
| IMDB A | TU selection341000; archived original source IDs | `data/imdb/cache/imdb_binary120/156e72e4b6362d89` |
| IMDB B | Same selected source IDs and splits | `data/imdb/cache/imdb_binary120/ef7be498dd55f128` |

The WS and BA adapters make exactly one NetworkX call per source seed. The IMDB
adapter uses the original uncleaned TU Dortmund IMDB-BINARY via PyG TUDataset2.6.1,
copying only node count and undirected topology. The catalog has1,000 graphs,
n=12…136; the120 cohort has n=12…60 and99 exact topology classes. Six test identities
match training topology. The training maximum55 determines IMDB adjacency input
width, not the held-out maximum60. Source labels are not training targets.

The archived TU files/listing did not supply a dataset-specific explicit usage
license. Public download is not permission for arbitrary redistribution. This
status remains unresolved; confirm terms before transferring raw or derived IMDB
graphs. Do not assign the repository's software license to the dataset.

Cache fingerprints include source parameters/IDs, source hashes, dependency
versions, split/coarsening seeds, level/order settings and preprocessing code.
Raw sources, manifest and per-source hierarchies are preserved. Per-run training
items are lists containing one BFSDC HG under
`<cache>/<name>/model_higen_<split>_BFSDC_precompute/<split>_<rank>.p`.
The current runner pins these files rather than invoking a dataset regeneration
path. PMF means probability mass function; its root/size/degree statistics fit only
training hierarchies. A/B also use the same A validation hierarchy cache.

Implementations: [WS](../../utils/dataset/watts_strogatz.py),
[BA](../../utils/dataset/barabasi_albert.py),
[IMDB](../../utils/dataset/imdb_binary.py),
[shared synthetic cache](../../utils/dataset/synthetic_cache.py),
[loader dispatch](../../utils/dataset/dataset_preprocessing.py).
Exact preparation interfaces are in [reproduction](REPRODUCTION_GUIDE.md); invoking
those interfaces can create data, so they were not run for this handover.

### C.3 Training/sampling seed map and all18 main identities

| RQ | Job | Training seed | Sampling seed | Run directory |
|---|---|---|---|---|
| RQ1 | ws0-seed1101 | 1101 | 501101 | exp/main-research-v1/ws0/seed1101 |
| RQ1 | ws0-seed2202 | 2202 | 502202 | exp/main-research-v1/ws0/seed2202 |
| RQ1 | ws0-seed3303 | 3303 | 503303 | exp/main-research-v1/ws0/seed3303 |
| RQ1 | ws01-seed11101 | 11101 | 511101 | exp/main-research-v1/ws01/seed11101 |
| RQ1 | ws01-seed12202 | 12202 | 512202 | exp/main-research-v1/ws01/seed12202 |
| RQ1 | ws01-seed13303 | 13303 | 513303 | exp/main-research-v1/ws01/seed13303 |
| RQ1 | ws1-seed21101 | 21101 | 521101 | exp/main-research-v1/ws1/seed21101 |
| RQ1 | ws1-seed22202 | 22202 | 522202 | exp/main-research-v1/ws1/seed22202 |
| RQ1 | ws1-seed23303 | 23303 | 523303 | exp/main-research-v1/ws1/seed23303 |
| RQ1 | ba-seed41101 | 41101 | 541101 | exp/main-research-v1/ba/seed41101 |
| RQ1 | ba-seed42202 | 42202 | 542202 | exp/main-research-v1/ba/seed42202 |
| RQ1 | ba-seed43303 | 43303 | 543303 | exp/main-research-v1/ba/seed43303 |
| RQ2 | imdb-a-seed51101 | 51101 | 551101 | exp/main-research-v1/imdb-a/seed51101 |
| RQ2 | imdb-b-seed51101 | 51101 | 551101 | exp/main-research-v1/imdb-b/seed51101 |
| RQ2 | imdb-a-seed52202 | 52202 | 552202 | exp/main-research-v1/imdb-a/seed52202 |
| RQ2 | imdb-b-seed52202 | 52202 | 552202 | exp/main-research-v1/imdb-b/seed52202 |
| RQ2 | imdb-a-seed53303 | 53303 | 553303 | exp/main-research-v1/imdb-a/seed53303 |
| RQ2 | imdb-b-seed53303 | 53303 | 553303 | exp/main-research-v1/imdb-b/seed53303 |

Within each condition, all three seeds share one cohort/split/cache. IMDB A/B share training/sampling seed identities. The full configuration and path/hash seal is [reports/main-experiments-v1/manifest.json](../../reports/main-experiments-v1/manifest.json). Synthetic dataset seeds are independent across conditions; do not pair their run numbers as matched experimental seeds.

## D. Complete research chronology

The order below follows the research dependency chain. Dates come from archived reports where supplied, not inferred timestamps. A preparation document is a historical design record, not proof its experiment never subsequently ran. Each stage records question, design, implementation, observation, lesson, next decision and limitation.

### 1. Native CPU smoke (2026-11-13)

**Question:** Could the existing example execute on Apple Silicon?

**Design:** Three handcrafted HGs, two optimizer steps/one epoch, three generated graphs; no real SC0 and no held-out reference.

**Implementation:** CPU dependencies; completion-string default, zero-budget singleton handling and visualization compatibility fixes.

**Observed result:** Mean logged NLL1.4041; three generated HGs pass structural checks, with nonunit weights.

**Lesson:** An execution/validity check is not a dataset-quality result.

**Next decision:** Build a true raw-dataset-to-SC0 path.

**Limit:** The handcrafted loader bypasses coarsening. The singleton fix changes affected outputs and must not be hidden as cosmetic.

**Evidence:** [reports/macos-smoke-2026-11-13/REPORT.md](../../reports/macos-smoke-2026-11-13/REPORT.md).

### 2. WS integration

**Question:** Can a configurable synthetic family traverse real preprocessing and generation?

**Design:** n30,k4,p0/.1/1;30 sources per condition,24/3/3 splits; only p.1 trained one epoch/12 steps.

**Implementation:** Seeded WS adapter, namespaced hierarchy caches, disjoint splits and binary topology checks.

**Observed result:** Three p.1 samples have22 nodes; degree/clustering MMD²0.25244/0.41429.

**Lesson:** Root node statistics do not force reconstructed leaf size.

**Next decision:** Run a matched modest budget across allp settings.

**Limit:** One epoch and three test references only validate the interface.

**Evidence:** [reports/ws-integration-2026-11-13/REPORT.md](../../reports/ws-integration-2026-11-13/REPORT.md).

### 3. Preliminary WS comparison

**Question:** Does structure change apparent fidelity under a common small budget?

**Design:** 30 sources/condition;20 epochs,240 updates;one training seed;30 samples/model.

**Implementation:** Controlled protocol/runner and source/statistical reporting.

**Observed result:** Degree/clustering: p0 .77041/.78694; p.1 .36334/.39640; p1 .04609/.06904. Sizes52/39/34.

**Lesson:** A strong structural ranking appears, with simultaneous size mismatch.

**Next decision:** Increase sources and independent model seeds.

**Limit:** Tiny reference sets and one seed do not establish a general ranking.

**Evidence:** [reports/ws-preliminary-2026-11-13/REPORT.md](../../reports/ws-preliminary-2026-11-13/REPORT.md).

### 4. WS multi-seed validation

**Question:** Does the preliminary ordering survive seed variation?

**Design:** 120 sources/condition,84/12/24;30 epochs/1260 updates;three seeds;60 samples/model.

**Implementation:** Deterministic cohort/cache contracts, per-run seed and optimizer-step reporting.

**Observed result:** Historical degree means .67228/.25145/.02886; clustering .76335/.31488/.02676 for p0/.1/1; all540 outputs valid.

**Lesson:** The ring lattice is consistently difficult in this narrow protocol; p0 is one topology class.

**Next decision:** Add a hub-dominated family.

**Limit:** Historical width16/kernel and shared-cohort uncertainty; not comparable numerically with final PSD scores.

**Evidence:** [reports/ws-multiseed-2026-11-13/REPORT.md](../../reports/ws-multiseed-2026-11-13/REPORT.md).

### 5. BA integration and multi-seed study

**Question:** What happens on preferential-attachment graphs?

**Design:** n30,m2;120 sources;three matched-budget independent seeds;60 outputs each.

**Implementation:** BA adapter, shared cache path, hub/degree-tail summaries and integration gate.

**Observed result:** Degree .08513±.04535; clustering .06115±.01325; generated meanN33.33; all180 valid.

**Lesson:** Performance lies between fully and partly rewired WS, but BA has56 rather than60 edges.

**Next decision:** Study variable-sized real-world topology.

**Limit:** Not an isolated causal intervention on hubs; source families differ in several properties.

**Evidence:** [reports/ba-multiseed-2026-11-13/REPORT.md](../../reports/ba-multiseed-2026-11-13/REPORT.md).

### 6. Initial IMDB-BINARY

**Question:** Can the same pipeline handle dense, variable-sized real-world graphs?

**Design:** 120 uniformly selected identities from1000;84/12/24;three seeds,1260 updates,60 samples/model.

**Implementation:** Structure-only TU loader, catalog/duplicate/license audit, training-only input width55 and unchanged source topology.

**Observed result:** Historical degree .24574±.07480; clustering .20566±.04947;178/180 weighted-valid; all connected.

**Lesson:** Binary connectedness does not imply hierarchy completion; dense requests can underfill.

**Next decision:** Inspect the already-created hierarchical partitions.

**Limit:** Unresolved data redistribution terms and structural duplicates across identity-disjoint splits.

**Evidence:** [reports/imdb-binary/REPORT.md](../../reports/imdb-binary/REPORT.md).

### 7. Cached hierarchy statistics

**Question:** Could partition characteristics explain dataset differences?

**Design:** All84 training HGs for each of five conditions;pilot3 source graphs and2 SC0 seeds/condition.

**Implementation:** Assignment/edge aggregation verification; modularity, size, within/between share and ARI.

**Observed result:** WS0 Q.550, ARI.356; IMDB Q.255, ARI.411; other pilot ARIs1.0.

**Lesson:** High modularity is not a fidelity certificate; stability warrants a structural equivalence check.

**Next decision:** Test ambiguous ring partitions before retraining.

**Limit:** Pilot ARI is exploratory and sample sizes/densities vary; no causal correlation claim.

**Evidence:** [reports/hierarchy-analysis/REPORT.md](../../reports/hierarchy-analysis/REPORT.md).

### 8. WS ring symmetry: conditional training skipped

**Question:** Does low ARI mean genuinely different decompositions?

**Design:** Training IDs53/42/16, seeds7001–7006, original K3…7 and1000 initializations.

**Implementation:** Rotation/reflection and weighted coarse-isomorphism checks.

**Observed result:** All45 within-source seed pairs structurally equivalent; five communities of six; internal/cross edges45/15,Q.55.

**Lesson:** Node assignments can change under symmetry without changing intrinsic hierarchy.

**Next decision:** Skip redundant WS retraining and examine IMDB.

**Limit:** This seed screen does not prove every possible partition is equivalent.

**Evidence:** [reports/hierarchy-sensitivity/REPORT.md](../../reports/hierarchy-sensitivity/REPORT.md).

### 9. IMDB SC0 sensitivity

**Question:** Can offset variation change intrinsic hierarchy and fidelity on fixed graphs?

**Design:** Training-only12-graph screen with2718/7001/7002;full A/B compare;three matched seeds at30 epochs.

**Implementation:** Alternative seed-specific caches and paired invariants; no test-driven offset selection.

**Observed result:** 14/84 training pairs nonisomorphic; B clustering .37911±.12186 vs A .20566±.04947, worse in all pairs.

**Lesson:** A local representation sensitivity exists in the historical protocol.

**Next decision:** Measure where edge mass and triangles move.

**Limit:** A/B can differ in memberships/order beyond coarse isomorphism; not a unique mechanism.

**Evidence:** [reports/imdb-hierarchy-sensitivity/REPORT.md](../../reports/imdb-hierarchy-sensitivity/REPORT.md).

### 10. Edge/triangle mechanism audit

**Question:** What source hierarchy information changed?

**Design:** Paired84 source graphs and existing outputs, no retraining.

**Implementation:** Triangle partition categories, exact topology/total-triangle invariance and group comparison.

**Observed result:** The14 nonisomorphic group contains measured allocation changes; B shifts mean1.18 edges and13.75 triangles/source from internal toward cross-community placement.

**Lesson:** Source topology is invariant while targets change; observed allocations motivate a controlled group swap.

**Next decision:** Build C/D using existing complete hierarchy objects.

**Limit:** The generated triangle/clustering changes are not proof that source triangle placement caused them.

**Evidence:** [reports/imdb-hierarchy-mechanism/REPORT.md](../../reports/imdb-hierarchy-mechanism/REPORT.md).

### 11. A/B/C/D hybrid swaps

**Question:** Which group of hierarchy changes matters?

**Design:** C swaps14 structurally changed sources; D swaps other70;three seeds;only C/D retrained,30 epochs/1260 steps.

**Implementation:** Source-preserving mixed caches and source-origin verification.

**Observed result:** Historical clustering A .20566, B .37911, C .37722, D .31194; interaction mean−.10439.

**Lesson:** The14 group has larger mean effect, but70 group also matters; effects need not add.

**Next decision:** Check actual tensors and per-seed variability.

**Limit:** These are bundled HG interventions, not independent triangle or order manipulations.

**Evidence:** [reports/imdb-hierarchy-swap/REPORT.md](../../reports/imdb-hierarchy-swap/REPORT.md).

![Historical hybrid swap design](figures/hierarchy-swaps.svg)

The orange/blue cells select complete archived HG objects for the same source IDs. This intervention bundles structural, membership and representation changes; it does not isolate triangles independently.


Historical Gaussian-TV clustering scores: the close C/B means hide opposite per-seed deviations. This is separate from the final corrected PSD study.

| Historical training seed | A | B | C | D | C−B | B−C−D+A |
|---|---|---|---|---|---|---|
| 51101 | 0.18146 | 0.44350 | 0.37062 | 0.25395 | -0.07289 | +0.00040 |
| 52202 | 0.26257 | 0.45526 | 0.49838 | 0.40503 | +0.04312 | -0.18558 |
| 53303 | 0.17296 | 0.23856 | 0.26266 | 0.27685 | +0.02410 | -0.12800 |

C is lower than B for51101 (−0.07289) and higher for52202 (+0.04312) and53303 (+0.02410): the close means partly reflect cancellation. The70-source swap also affects results. Group sensitivity is supported; C is not an exact reproduction of B, and interaction is descriptive on this metric scale.

### 12. Tensor/ordering audit (2026-11-14)

**Question:** Why can coarse-isomorphic swaps matter?

**Design:** Controlled item/collation comparison of70 sources underthree reset states, no model retraining.

**Implementation:** NaN-aware exact numeric comparison and canonical edge/target-map checks.

**Observed result:** 26 equal;43 reordered-equivalent arrays;one changed labeled cross-community map (TU968). Initial A/B/C/D weight hashes match within seeds.

**Lesson:** Coarse isomorphism does not guarantee equal model inputs.

**Next decision:** Retain scoped representation claim; investigate optimization/capacity and metrics before larger claims.

**Limit:** No pure forward permutation-invariance test; historical full batch trajectories not recorded.

**Evidence:** [reports/imdb-tensor-audit/REPORT.md](../../reports/imdb-tensor-audit/REPORT.md).

### 13. Historical extended training (prepared then actually completed)

**Question:** Were30 epochs simply insufficient?

**Design:** Nine narrow-model WS0/IMDB A/B runs, max1000 epochs;then revised min300/patience150,0.1% relative validation improvement.

**Implementation:** Full state/resume, validation every50 epochs, periodic/best/final checkpoints and discovery of available evaluations.

**Observed result:** Completion epochs WS650/500/550; A450/350/450; B500/300/350.91 evaluated checkpoints are cataloged by the later audit.

**Lesson:** Longer teacher-forced training need not recover size or motifs; apparent MMD improvements can accompany wrongN10.

**Next decision:** Audit capacity and the evaluation methodology rather than blindly extend.

**Limit:** Early stopping is an explicit historical policy, not convergence. The original preparation files are stale status records.

**Evidence:** [reports/extended-training/README.md](../../reports/extended-training/README.md).

### 14. Evaluation methodology audit

**Question:** Are marginal scores and calibrations trustworthy?

**Design:** 24 historical epoch30 runs and91 extended checkpoint artifacts; no new HiGen generation.

**Implementation:** Unpaired scalar W1, distributions, simple train-only generators, real-real calibration and kernel audit.

**Observed result:** Marginal scores hide size/density/motif errors; squared-TV Gaussian is not guaranteed PSD. Baselines can be competitive.

**Lesson:** Keep historical scores intact but use a predefined PSD kernel prospectively.

**Next decision:** Build explicit capacity-controlled/fixed-step infrastructure.

**Limit:** Kernel change changes score scale; real-real train subsets are not a universal held-out noise floor.

**Evidence:** [reports/evaluation-audit/REPORT.md](../../reports/evaluation-audit/REPORT.md).

### 15. Width64 engineering and100-update smoke

**Question:** Can a larger controlled model train/resume at exact optimizer steps?

**Design:** Widths64,community depth2,GPS8,heads4,mixtures6;fixed-step stopping and bounded tests.

**Implementation:** Explicit resolved config, train-only shape materialization, separate RNG streams, durable sampler state and provenance.

**Observed result:** Training loss falls about1.99→.80, but validation1.688/49.080/46.601/31.377 at25/50/75/100; gradient spikes236.47/23.72.

**Lesson:** Successful execution does not imply reliable validation loss.

**Next decision:** Pause LR selection for bounded numerical diagnosis.

**Limit:** Width16 comparisons are historical; this is a new defined trajectory.

**Evidence:** [reports/protocol-engineering/README.md](../../reports/protocol-engineering/README.md).

### 16. Validation-spike diagnostic

**Question:** Which operations explain extreme validation?

**Design:** Saved25/50/75/100 checkpoints;identical cloned validation targets;108 primary and42 follow-up forwards;no updates.

**Implementation:** Per-component/logit/mask/BN instrumentation with restoration.

**Observed result:** Parent GPS BN chain is a sufficient intervention site; SignNet-only is insufficient. Padded logits corrupt legacy normalization; FP64 alone is insufficient.

**Lesson:** Two distinct issues need scoped, versioned treatment.

**Next decision:** Implement stable masked normalization and justify inference-only training calibration.

**Limit:** Batch-stat counterfactuals are diagnostic, not a final validation policy; they do not uniquely locate the origin of running-stat mismatch.

**Evidence:** [reports/validation-spike-diagnostic/REPORT.md](../../reports/validation-spike-diagnostic/REPORT.md).

### 17. Numerical stability v2 and BN policy

**Question:** Can corrections preserve intended likelihood and avoid validation leakage?

**Design:** Two new100-update controls;train-only BN comparison;bounded generation/interface checks.

**Implementation:** masked-logsumexp-v2 plus disposable parent-GPS cumulative BN; analytical,70-digit and gradient/restoration tests.

**Observed result:** At corrected step50 ordinary/calibrated validation9.084/1.048;step10017.941/.760. Interrupted/restored training states match; generation remains structurally poor.

**Lesson:** Algebraic likelihood fix and predictive inference-policy change must be disclosed separately.

**Next decision:** Proceed to a small development LR pilot.

**Limit:** BN equal-batch moments are not exact population moments, especially with variable sizes; stability is not fidelity.

**Evidence:** [reports/numerical-stability-v2/REPORT.md](../../reports/numerical-stability-v2/REPORT.md).

### 18. LR Phase A

**Question:** Constant .0005 or250-update warmup/cosine?

**Design:** WS0 seed1101,5000 updates each;cosine horizon30000;60 samples at1k/2.5k/5k,validation only.

**Implementation:** Separate schedule-horizon contract, deterministic generation and saved-record comparison.

**Observed result:** B has lower MMD at5k;A better objective/fewer large spikes;A makesN50, B mixesN10/N50. Evidence is mixed.

**Lesson:** Do not declare A the generation winner; cosine barely decayed by5k.

**Next decision:** Use simpler A provisionally and continue a representative Phase B.

**Limit:** One seed, degenerate source, mixed diagnostics; no broad schedule superiority.

**Evidence:** [reports/lr-pilot-phase-a/analysis-01/REPORT.md](../../reports/lr-pilot-phase-a/analysis-01/REPORT.md).

### 19. Phase B and size/bound review

**Question:** Does constant .0005 improve by15k and work on IMDB?

**Design:** WS A continues preserved5k→15k;IMDB A starts fresh0→15k.60 samples at5/10/15k.

**Implementation:** State-preserving continuation, shared calibration rule and community/budget records.

**Observed result:** Severe late gradients and worsening IMDB size/validity;WS remains in the wrong50-node regime; PhaseA B had earlier shown10/50 regimes. Finite56 limit is a configured per-community bound, not a reconstruction-count bug.

**Lesson:** Neither a flat loss nor extra steps justifies an untested30k budget.

**Next decision:** Prepare a final matched lower-LR comparison, without decoder changes.

**Limit:** Different training lengths are staged totals, not an unfair IMDB warm start; cause of learned allocation not proven.

**Evidence:** [reports/development-phase-b/analysis-01/REPORT.md](../../reports/development-phase-b/analysis-01/REPORT.md).

### 20. Final lower-LR comparison and freeze

**Question:** Does .0001 improve stability and overall development fidelity?

**Design:** Fresh15k WS0/IMDB A at .0001 versus existing .0005 baselines;matched initialization/source order;12 evaluations,720 outputs.

**Implementation:** No architecture/decoder/clipping changes; saved-record final decision.

**Observed result:** WS gradient maximum284420→21.04;IMDB57665→339.87. Some final MMD/size improvements but motif/completion limitations remain.

**Lesson:** Choose common .0001/15k as directly studied bounded exposure, not optimum/convergence.

**Next decision:** Freeze and launch all18 main runs.

**Limit:** One model seed per development dataset;15k is not best for every metric,30k was never established beneficial.

**Evidence:** [reports/final-lr-comparison/final-decision/REPORT.md](../../reports/final-lr-comparison/final-decision/REPORT.md).

### 21. Final main experiments and execution recovery

**Question:** Do the dataset/hierarchy effects survive the corrected frozen protocol?

**Design:** 18 fresh runs at15k;54 generation sets×60;validation trajectories and terminal test reporting;three baseline seeds.

**Implementation:** Frozen manifests, sequential batch scripts, full RNG journals and guarded root-type compatibility adapter.

**Observed result:** All18 complete,3195/3240 weighted-valid. Final IMDB B clustering improves in all three pairs, with variable magnitude; root type error occurred before first draw.

**Lesson:** Evidence is protocol-dependent; preserve failures and report multiple structural diagnostics.

**Next decision:** Close experiments and prepare this handover, not another search.

**Limit:** Prior test exposure,one cohort/one sampling realization per model and few model seeds remain.

**Evidence:** [reports/main-experiments-v1/final-analysis/FINAL_REPORT.md](../../reports/main-experiments-v1/final-analysis/FINAL_REPORT.md).

### D.22 Historical execution receipts and plans not executed

| Condition | Seed directory | Stop epoch | Updates | Reason |
|---|---|---|---|---|
| imdb-a | seed51101 | 450 | 18900 | validation_stagnation_150_epochs |
| imdb-a | seed52202 | 350 | 14700 | validation_stagnation_150_epochs |
| imdb-a | seed53303 | 450 | 18900 | validation_stagnation_150_epochs |
| imdb-b | seed51101 | 500 | 21000 | validation_stagnation_150_epochs |
| imdb-b | seed52202 | 300 | 12600 | validation_stagnation_150_epochs |
| imdb-b | seed53303 | 350 | 14700 | validation_stagnation_150_epochs |
| ws0 | seed1101 | 650 | 27300 | validation_stagnation_150_epochs |
| ws0 | seed2202 | 500 | 21000 | validation_stagnation_150_epochs |
| ws0 | seed3303 | 550 | 23100 | validation_stagnation_150_epochs |

These nine receipt files supersede the earlier “unstarted” statements. The historical fixed1000-epoch ceiling was not reached by these runs. Early stopping reflected the defined validation rule, not convergence. The unexecuted WS symmetry retraining, provisional30k main budget, full cosine horizon, GPU migration and width128/decoder/cap interventions are proposals or abandoned defaults—not completed evidence. A report named “prepared” may have later executed descendants; follow identity and completion receipts, not filenames alone.

## E. Engineering contributions: what changed, and what did not

This chapter documents already completed changes. It does not authorize changes to
those files during handover. Test counts/results below are archived evidence, not
a new execution of training or diagnostics. Most source changes remain uncommitted.

| Contribution / classification | Before and motivation | Implementation and scope | Scientific consequence / verification |
|---|---|---|---|
| Native macOS environment — environment | Existing team environment targets Windows CUDA | Separate `requirements-macos-smoke.txt`; build CPU scatter2.1.2; bypass uv CUDA sources | Library/platform difference disclosed; smoke succeeds. Existing team lockfile preserved |
| Smoke generation fixes — implementation bugs | Missing completion string raised TypeError; zero-budget connected parts could add hypothetical/self-loop edges | Scoped changes in `model_higen.py`, plus safe temporary-attribute cleanup | Affected generated outputs change to honor configured constraints; not merely visualization. Three independent HG checks pass |
| Visualization compatibility — environment/interface | Unsupported NetworkX draw keywords caused post-generation crash | `utils/vis_helper.py` drops invalid font-size arguments | No model or graph change |
| Dataset adapters — infrastructure | No configurable WS/BA/IMDB integration | New source generators/structure-only adapter, dispatch and cache manifests | No filtering or LCC extraction. Source leaves checked isomorphic, IDs retained |
| Disjoint splits — correctness/control | Earlier split path could overlap | Explicit seeded partition slices with train/dev/test offsets | Prevent leakage; historical affected preliminary paths not silently reinterpreted |
| Seeded SC0 and mixed caches — intervention support | Stochastic coarsening was not explicitly isolated | Preserve original search, pass source-specific seeds, hash source/config; C/D route existing HG objects | Does change representations as intended. Cache origin/split/edge consistency checks documented |
| Structural evaluation — evaluation policy | Marginal kernel and scalar summaries could conceal failures | Positive-weight binary projection on copies; graphwise histograms, exact topology classes, W1 and weighted consistency | Original weighted artifacts preserved. Invalid outputs retained; no arbitrary indexed node MAE |
| PSD MMD — prospective metric change | Gaussian of squared TV not guaranteed PSD | `protocol_metrics.py`: exp(−TV/τ), τ=1, biased V-statistic,100 clustering bins | New scale; cannot pool old MMD results. Kernel/consistency tests archived; no changed historic numbers |
| Fixed-step training — infrastructure/protocol | Epoch-centric budgets and partial state complicated exact resume | `protocol_training.py::train_fixed`, durable `BatchStream`, full-state snapshots and separate RNGs | Exact step stop even mid-epoch; explicit controls; tested toy/CPU restoration. Old checkpoints lacking state are not exact-resume sources |
| Stable likelihood — numerical implementation correction | Padding could affect normalization; floors/sanitization concealed intended support behavior | `protocol_numerics.py::masked_multinomial` plus opt-in scoped function alias | Invalid padded logits never affect valid support.70-digit/analytic/gradient tests; original `utils/loss.py` unchanged outside context |
| BN inference — explicit evaluation policy | Stored parent GPS BN estimates gave extreme validation activations/loss | `protocol_bn_calibration.py::calibrated_copy`: disposable copy, only selected parent GPS layers, train bank, cumulative buffers | Changes predictions relative to stored-stat inference. No val/test fitting, dropout remains off, weights/optimizer/original BN preserved. Restoration verified |
| Numerical diagnostics — observation | Scalar loss did not locate spikes or hidden nonfinite values | Scoped diagnostic hooks and pre-sanitization checks; captured masks, components and BN statistics | Diagnostic counterfactuals not replacement scientific results; no unique original cause claimed |
| Generation journals — infrastructure | Crashes could lose successful samples or reset RNG | `main_research_v1.py`: saved roots/start RNG, atomic per-sample graph+RNG records, continuous-stream resume | Invalid returned graphs remain draws; failed draws are not silently replaced. Export/provenance hashes bind54 sets |
| Root mass adapter — interface bug fix | Journal integer root mass reached tensor-only `.long()` constructor | New `main_generation_compat_v1.py`, scoped tensor conversion; original frozen runner/identity unchanged | Failure occurred before sample1; preserved root/RNG/failure hashes and two real-constructor tests support no changed sampling values or decoder |

### E.1 Stable normalization precisely

For valid positions V, `log p_j = z_j − logsumexp(z_i : i∈V)` and
`NLL = −sum(y_j log p_j) − lgamma(N+1) + sum(lgamma(y_j+1))`.
For finite valid logits, the logit gradient is `N p_j − y_j`, and zero on padding.
Padding is removed before nonlinear operations; no EPS floor is used in this
normalization. Empty support with N=0 has NLL0; positive impossible counts yield
+infinity in the mathematical function and an explicit failure at the active model
boundary. Valid NaN/+Inf or malformed counts raise; arbitrary padded values are
ignored. This preserves intended support/gradients, not every defective historical
floating-point output. Existing hierarchical averaging remains unchanged.

### E.2 BN policy precisely

Only `_BatchNorm` modules whose names contain `gnn_parent_mdl` and
`.GNN_model.layers.` are recalibrated. The copy is globally eval, then those BN
modules alone use batch statistics during one train-only canonical pass. Their
buffers reset; momentum=None gives cumulative equal-batch updates. The copy returns
to ordinary eval with frozen calibrated buffers. SignNet encoder BN, unrelated BN,
affine weights and dropout settings are not broadly changed. Target seed9100001,
batch2,42 batches and selected module counts are recorded. Validation data never
fit statistics. Equal-batch variance estimates are not pooled population moments;
variable graph sizes remain a limitation.

### E.3 Resume and provenance precisely

Checkpoints record model, Adam moments, schedule, global Python/NumPy/Torch CPU RNG,
dataset-local target RNG, sampler permutation/generator/cursor and exact step/history.
Graceful SIGINT/SIGTERM requests a boundary checkpoint; abrupt termination replays
from the last durable checkpoint, not the last printed line. Recovery may roll back
uncommitted CSV tails. Latest refreshes every250 updates; numbered5k/10k/15k snapshots
are preserved along with final/latest aliases. Main mode disables validation-based
early stopping. Failures are explicit and block silent retry.

A separate process-local context opts into corrected functions; it is not safe for
concurrent different protocols inside one process. The supported execution was
sequential, CPU, zero workers. Absolute cache paths and environment/code hashes enter
identities. Moving files is not identity-neutral: a fresh machine requires a reviewed
relocation/migration design, not replacing hashes to make assertions pass.

### E.4 Evidence and source index

- [Dataset integration tests](../../scripts/test_ws_integration.py),
  [BA tests](../../scripts/test_ba_integration.py),
  [IMDB tests](../../scripts/test_imdb_integration.py).
- [Fixed-step runner](../../scripts/protocol_training.py),
  [protocol tests](../../scripts/test_protocol_infrastructure.py),
  [numerical correction/tests](../../scripts/protocol_numerics.py),
  [numerical tests](../../scripts/test_protocol_numerics.py).
- [BN implementation](../../scripts/protocol_bn_calibration.py),
  [BN tests](../../scripts/test_protocol_bn_calibration.py),
  [corrected runner](../../scripts/protocol_calibrated.py).
- [Current orchestration](../../scripts/main_research_v1.py),
  [compatibility wrapper](../../scripts/main_generation_compat_v1.py),
  [root constructor tests](../../scripts/test_main_generation_compat_v1.py),
  [orchestration tests](../../scripts/test_main_research_v1.py).
- [Current metrics](../../scripts/protocol_metrics.py),
  [weighted validator](../../utils/structural_metrics.py),
  [numerical/BN report](../../reports/numerical-stability-v2/REPORT.md),
  [root-type recovery record](../../reports/main-experiments-v1/root-type-recovery/REPORT.md).

## F. Final experimental protocol and rationale

The common LR0.0001 was selected after the directly matched lower-LR pilot reduced
large finite gradient tails relative to0.0005. It did not uniformly improve every
structural diagnostic. Fifteen thousand updates was the largest directly examined
lower-LR exposure, while30k had no demonstrated structural benefit. These are
pragmatic controls, not convergence or optimality proofs. The main protocol did not
retrospectively choose the best checkpoint for each condition.

The following detailed methods/results are carried forward from the verified
final-analysis report, with portable links and copied figures. Their original
CSV/JSON evidence remains in the source directory, not edited or superseded here.

### F.1 Frozen model and training protocol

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

### F.2 Evaluation definitions and uncertainty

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

### F.3 Calibration baselines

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


## G. Final results and scientific interpretation

Canonical source: [verified full final report](../../reports/main-experiments-v1/final-analysis/FINAL_REPORT.md). Bare CSV filenames in the reused result narrative below refer to that original final-analysis directory. The underlying values are preserved; final PSD and historical Gaussian-TV scores are never pooled.

### G.1 RQ1: structure-dependent generation fidelity

#### G.1.1 Primary held-out results at 15,000 updates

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

#### G.1.2 What is captured and what fails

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

#### G.1.3 Calibrated comparisons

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

#### G.1.4 Secondary trajectories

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

### G.2 RQ2: matched IMDB hierarchy sensitivity

#### G.2.1 Primary paired results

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

#### G.2.2 Trajectory dependence and teacher-forced loss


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

#### G.2.3 Relation to the historical sensitivity result

Historically, A/B mean clustering discrepancies were0.20566/0.37911 and B was worse
in all three pairs. **The present corrected main result reverses that direction.**
The old numbers used the historical kernel and a narrow model/training protocol;
width, numerical likelihood, BN inference, LR/budget and generation seeds now differ.
We do not compare raw MMD magnitudes across those studies or attribute the reversal
to any one changed element. The stable interpretation is local hierarchy sensitivity,
with preferred offset depending on protocol/trajectory; neither offset is universally
superior. The previous 14/70 allocation split is a mechanism hypothesis, not an
attribution of the current gap to those14 graphs.


## H. Structural failure mechanisms and intuitive examples

### H.1 A fixed mass can describe2,6 or10 nodes

Consider internal edge mass9. Two nodes with one edge of weight9 have mass9 and binary mean degree1. A six-node unweighted community with9 edges also has mass9 and mean degree3. A ten-node tree with9 unit edges again has mass9, with mean degree1.8. These are concrete accounting examples, not claims that a specific hidden logit caused an observed sample. In the source ring partition, each six-node block has9 internal edges; five such blocks give45 internal units plus15 cross-community units. Five generated two-node communities give10 leaves, and five ten-node communities give50. The source has30. The decoder can satisfy weighted budgets across these very different node/edge organizations.

The identity `mean degree = 2 E_binary / N` explains why weight conservation alone does not preserve degree. Keeping mass60 while spreading roughly60 binary edges across50 nodes gives mean degree about2.4 rather than4. Combining or collapsing mass into weighted edges changes E_binary too. A meanN26 may even hide a18/34 mixture. The observed2/6/10 regimes are examples of learned/reconstructed organization, not a hard configuration permitting only these three sizes. Thirty-node graphs remain representable; we did not force or repair generated sizes.

### H.2 Observed structural failure analysis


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


## I. Training, limitations and conclusions

### I.1 Training dynamics, numerical behavior and computation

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

### I.2 Interpretation: evidence, mechanisms and open questions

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

### I.3 Limitations and threats to validity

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

### I.4 Conclusions and project readiness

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


## J. Evidence navigation and complete numerical appendices

For executable paths, portable analysis limitations and transfer tiers, see [reproduction](REPRODUCTION_GUIDE.md), [repository map](REPOSITORY_MAP.md) and [artifact manifest](ARTIFACT_MANIFEST.md). The current-source status and attribution records are evidence of what is present, not a commit of this research. Proposed GPU work is in [GPU_EXPERIMENTS.md](GPU_EXPERIMENTS.md) and has not been implemented.

[1] [Frozen main matrix/methodology](../../reports/main-experiments-v1/README.md), [readiness](../../reports/main-experiments-v1/READINESS.md),
[manifest](../../reports/main-experiments-v1/manifest.json), [final LR/budget decision](../../reports/final-lr-comparison/final-decision/REPORT.md).

[2] [Numerical correction and train-only BN policy](../../reports/numerical-stability-v2/REPORT.md).

[3] [WS source/seed report](../../reports/ws-multiseed-2026-11-13/REPORT.md),
[BA report](../../reports/ba-multiseed-2026-11-13/REPORT.md),
[IMDB provenance/usage and duplicate audit](../../reports/imdb-binary/REPORT.md).

[4] [Development Phase B](../../reports/development-phase-b/analysis-01/REPORT.md).

[5] [Hierarchy statistics](../../reports/hierarchy-analysis/REPORT.md),
[WS symmetry](../../reports/hierarchy-sensitivity/REPORT.md),
[IMDB A/B sensitivity](../../reports/imdb-hierarchy-sensitivity/REPORT.md).

[6] [Edge/triangle mechanism study](../../reports/imdb-hierarchy-mechanism/REPORT.md),
[A/B/C/D hierarchy swaps](../../reports/imdb-hierarchy-swap/REPORT.md).

[7] [Training-tensor audit](../../reports/imdb-tensor-audit/REPORT.md).

[8] [Research engineering architecture](../../reports/protocol-engineering/README.md);
[released ENZYMES YAML](../../configs/higen_Enz.yaml),
[Ego YAML](../../configs/higen_Ego2.yaml),
[SBM YAML](../../configs/higen_SBM.yaml). These local benchmark configuration
sources are distinct from a new audit of the publication's complete empirical setup.
HiGen is the ICLR2024 hierarchical graph-generation method; our results are a
controlled downstream investigation, not a reproduction claim for all paper tables.

[9] [Existing evaluation methodology audit](../../reports/evaluation-audit/METHODOLOGY.md),
[current PSD metric implementation](../../scripts/protocol_metrics.py),
[binary/weighted checks](../../utils/structural_metrics.py).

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


## K. Quick glossary and review checklist

| Term | Meaning in this project |
|---|---|
| CPU / GPU | Central processing unit / graphics processing unit; only CPU main research is verified |
| HiGen / HG | Hierarchical graph generator / hierarchical graph representation |
| SC0 / coarsening offset | Existing spectral-clustering search variant / base for per-source clustering RNG |
| GNN / GraphGPS | Graph neural network / local-message-passing plus global-attention architecture |
| SignNet / RWSE | Sign-aware Laplacian feature encoder / random-walk structural encoding |
| BFSDC | Modified breadth-first search with descending cutset weight in this source |
| BN | Batch normalization; selected inference buffers recalibrated from training only |
| RNG | Random number generator; training, targets, order and generation have distinct states |
| NLL / MMD² / PSD | Negative log-likelihood / squared maximum mean discrepancy / positive-semidefinite kernel |
| W1 | Empirical1-Wasserstein distance between unpaired scalar distributions, in the scalar's units |
| ARI / modularity | Adjusted Rand Index for assignment agreement / descriptive partition edge-density statistic |
| Budget / binary projection | Allocated weighted edge mass / copy retaining positive edges as unit unweighted adjacency |
| Model-consumed tensors | Actual numeric feature, index, target and grouping arrays supplied to the forward boundary |
| Training seed / sampling seed | Initialization/optimization randomness / generation randomness; not independent replicate counts for communities |

Review in this order: distinguish historical from corrected metrics; inspect every seed; check size/diversity and weighted failures; read paired controls; acknowledge test exposure; agree source ownership and transfer before proposing any new implementation.
