# HiGen: what the paper describes, what the code does, and what was fixed

Status as of 2026-11-18. This document is meant to be read on its own. It assumes general knowledge of
neural-network training (losses, checkpoints, train/validation/test splits, sampling from a model) but no
background in graph neural networks, and it does not require reading the paper or the code.

---

## 1. Background in five minutes

### 1.1 What a graph generator is

A *graph* is a set of nodes (dots) connected by edges (lines). A molecule, a protein, or a social network
can all be described this way. A *graph generator* is a model trained on a collection of example graphs
that learns to produce new, synthetic graphs that "look like" the examples: similar sizes, similar
patterns of connections, similar local shapes.

Graphs are harder to generate than images because there is no fixed grid. A model has to decide how many
nodes to create, and which pairs of nodes are connected. Most generators do this step by step, adding one
node (and its connections) at a time, like a language model adds one word at a time. This is called
*autoregressive* generation.

### 1.2 The idea of HiGen

Many real graphs are made of *communities*: groups of nodes that are densely connected inside, with only a
few edges between groups. HiGen ("Hierarchical Graph Generative Networks", ICLR 2024) exploits this by
generating the graph coarse-to-fine:

1. **Coarse graph.** First it generates a small graph in which each node stands for a whole community.
   Each coarse node carries a number: how many edges exist *inside* that community. Each coarse edge
   carries a number: how many edges run *between* those two communities. These integer counts are the
   edge "weights".
2. **Communities.** Then it expands every coarse node into an actual group of nodes and edges, all
   communities in parallel. Each community must use exactly the number of edges its coarse node promised.
3. **Cross edges.** Finally it decides which specific nodes of two neighbouring communities are connected,
   again using exactly the number of cross edges the coarse edge promised.

The step "turn a coarse graph into a detailed graph" can be repeated for more than two levels, but all
experiments discussed here use two levels (one coarse graph, one detailed graph).

The training data has to be split into communities before training. The paper does this with the
**Louvain** algorithm, a standard method that groups nodes so that most edges fall inside groups.

### 1.3 How the model decides edge counts

Whenever HiGen adds a node, it must split an available budget of edges between the possible new
connections. It does this in two steps, which the paper proves is mathematically equivalent to doing it in
one:

- first, a *binomial* draw: "how many of the remaining budget go to this new node at all?";
- then, a *multinomial* draw: "how are those edges spread over the candidate neighbours?".

Both distributions are wrapped in a *mixture* of 20 components: the network outputs 20 alternative
proposals plus a probability for each, and generation should pick one proposal at random according to
those probabilities. This is a standard way to let a model express several plausible outcomes.

Two variants exist. In **HiGen** the lowest (detailed) level uses a simple yes/no decision per candidate
edge (a *Bernoulli* distribution). In **HiGen-m** the lowest level also uses the multinomial.

The neural networks that compute these probabilities are graph neural networks (GNNs): networks that
compute a vector for every node by repeatedly mixing information from its neighbours. For this document it
is enough to know they turn "the graph built so far" into probabilities for the next step. HiGen uses one
GNN design (GraphGPS, which combines neighbour mixing with transformer-style attention) for the coarse level
and for cross edges, and another (GRAN-style attention) inside communities.

### 1.4 How results are measured

Generated graphs are compared with held-out real graphs using **MMD** (maximum mean discrepancy) on four
graph statistics:

| Statistic | What it captures |
|---|---|
| Degree | how many neighbours nodes have |
| Clustering | how often two neighbours of a node are also neighbours of each other (triangles) |
| Orbit | counts of small 4-node patterns around each node |
| Spectral | a summary of the graph's global shape (eigenvalues of its Laplacian matrix) |

MMD is a distance between two sets of graphs: **0 means indistinguishable, lower is better.** All numbers
in this document are MMD x 1000, written in the order degree / clustering / orbit / spectral.

An important reference point is the **real-vs-real floor**: the MMD between two different samples of *real*
graphs. A perfect generator cannot do systematically better than this, because it would then be "closer to
the test set than other real graphs are". With only 40 test graphs, this floor is noisy.

The dataset used for most checks here is **SBM** (stochastic block model): 200 synthetic graphs with 2-5
clear communities each, about 100 nodes per graph. The paper reports HiGen on SBM as
**1.90 / 49.80 / 35.20 / 4.60**.

---

## 2. How the comparison was done

The paper's text, equations, algorithms and appendices were compared line by line with the released code,
and several claims were checked numerically:

- the probability formulas were compared with a reference library implementation;
- the binomial-then-multinomial split was checked to give the same probability as the one-step formula;
- the shipped training data was checked for internal consistency (coarse counts equal detailed counts);
- a small trained model was used to generate graphs and inspect them.

Every finding below is labelled with a status:

| Status | Meaning |
|---|---|
| **Correct** | Code matches the paper. |
| **Fixed, option** | A correction exists in the code, but is off by default so the original behaviour can still be reproduced. |
| **Fixed, config** | Corrected by using different settings, without changing code logic. |
| **Added** | Missing from the released code and implemented in this repository. |
| **Not fixed** | Known difference, still present. |
| **Cannot fix** | Depends on information or data that is not available. |

---

## 3. What the code implements correctly

| Paper claim | Verdict and evidence |
|---|---|
| The probability formulas for the binomial, multinomial, and the "normalised sigmoid" multinomial used by HiGen-m | **Correct.** Match a reference implementation to about 1e-5. |
| The binomial-then-multinomial split of an edge budget (the paper's main theorem) | **Correct.** Numerically equal to the one-step multinomial probability. |
| Mixture of 20 components, combined in a numerically stable way | **Correct.** |
| Trick to keep generated graphs connected (reserve one edge so no new node is left isolated) | **Correct.** All inspected generated graphs were connected. |
| Coarse graph consistent with detailed graph: community self-count = edges inside, coarse edge = edges between, totals equal | **Correct.** Holds for all 200 SBM and all 562 Enzyme graphs shipped. |
| Dataset statistics in the paper (communities per graph, how "community-like" the graphs are) | **Correct** within rounding: SBM 3.53 communities (paper 3.4), Enzyme 4.62 (paper 4.62). |
| How each new edge is described to the network, and how coarse-level information is passed down to communities | **Correct.** |
| Choice of GNN types (GraphGPS and GRAN-style attention) | **Correct.** |
| Attention in the cross-edge GNN restricted to the same or neighbouring communities | **Correct** in this repository. The original release applied it only in training, not when generating; the version here applies it in both. |
| Cross-edge generation uses exactly the promised number of cross edges | **Correct.** Exact in every inspected sample. |
| Training loss estimated from a random subset of generation steps, scaled up | **Correct** in form. The code additionally divides each graph's loss by its edge count and averages over levels, which changes how much each graph and level weighs in the total, but not what is being modelled. |
| Node ordering by breadth-first search, the sequential HiGen-s variant, the MMD metrics | **Correct** as far as reading the code shows (not run). |

**Bottom line:** the probabilistic model and the training objective described in the paper are implemented
faithfully. The problems are in how graphs are *generated* after training, in some data and configuration
details, and in how the reported numbers are *selected*.

---

## 4. Where the code differs from the paper

### 4.1 Generation takes the most likely values instead of sampling

**What the paper says.** Generation draws every random choice from the model: which of the 20 mixture
proposals to use, how many edges go to the new node, and how they are spread.

**What the code does.** With the shipped settings it picks the *most probable* option almost everywhere:
always the mixture proposal with the highest weight, the most likely edge count (the mode) instead of a
random one, and the best of 50 random spreads instead of one random spread. Two generations with the same
edge budget therefore produce nearly identical graphs (218 vs 219 edges in one test). Diversity is reduced.

**Status: Fixed, option** (`gen_sampler: ancestral`). Effect: see section 6.

### 4.2 Detailed communities can overshoot their edge budget

**What the paper says.** Each community uses exactly the number of edges its coarse node promised.

**What the code does.**
- In HiGen (yes/no edges at the bottom level), a community keeps adding nodes until it has used *more* than
  its budget, instead of stopping when the budget is *reached*. Generated graphs had 7-12 extra edges inside
  communities per graph, and 6-11% more nodes than real graphs.
  **Status: Fixed, option** (`leaf_stop_inclusive`).
- In HiGen-m (multinomial at the bottom level), one connection can receive many units of the budget, i.e.
  an edge "weight" of 141 where a real graph can only have 0 or 1. **Status: Not fixed.**
- Communities are cut off at the largest node count seen in training, and any unused budget is silently
  dropped. **Status: Not fixed.**

### 4.3 A mismatch between training and generation for the second node of each community

**What happens.** When a community is generated, the code builds a small matrix describing "the community
so far". For an empty community (before the second node is added) this matrix has the wrong shape (2x1
instead of 2x2), so the model sees a slightly different input at generation time than it saw in training.
This is a genuine bug with a small effect.

**Status: Fixed, option** (`fix_gen_prefix_block`).

### 4.4 Training reads the wrong coarse information when several graphs are in one batch

**What happens.** During training, several graphs are processed together in a batch. When looking up the
coarse-level information for a community, the code uses an index that is only valid for the *first* graph
in the batch. Every other graph in the batch reads the coarse information of some other graph. With batch
size 1 the bug is invisible; with larger batches the model trains on partly mismatched inputs.

This bug was found by the repository owner during reproduction, after the first audit had missed it.

**Status: Fixed, option** (`fix_parent_lookup`).

### 4.5 Small bookkeeping error in the training loss

**What happens.** When averaging the loss over samples, the code decides which samples are "present" by
checking whether their loss is non-zero. A valid sample whose loss happens to be exactly 0 is therefore
dropped from the average, and any invalid value (NaN) is silently replaced by 0 instead of being reported.

**Status: Fixed, option** (`fix_loss_reduction`). Found while implementing the other fixes.

### 4.6 Data split and validation set

**What the paper says.** A random 80/20 train/test split, with 20% of the training part used for
validation.

**What the code does.**
- The split is the first 80% of the files in their stored order, not a random split.
- The validation set is the first 20% *of the training set*: the model is validated on graphs it trains on.
  Such a validation set cannot detect overfitting; a model that memorises training graphs looks best on it.

**Status: Fixed, config** (`shuffle_before_split`, `holdout_validation`). The experiments here use a
shuffled, disjoint split of 128 train / 32 validation / 40 test graphs. This is necessarily a different
split from the authors' one, so exact numbers are not comparable.

### 4.7 Choosing the checkpoint separately for each metric

**What the code does.** The released settings save around 500 checkpoints during training. After training,
for *each of the four metrics separately*, the code picks the checkpoint with the best validation score.
A reported row can therefore combine four different models: degree from one checkpoint, orbit from
another, and so on. No single model has that combined performance. The code also computes and stores the
best score per metric *on the test set*, which makes selecting on the test set a one-line step (there is no
evidence that this row was reported).

The paper does not say which checkpoint its numbers come from.

**Why this matters.** Picking the minimum over hundreds of noisy measurements gives an optimistically low
number even when nothing has improved, the same way picking the best of 500 random seeds does. Together
with a validation set that overlaps training (4.6), this is a tuning procedure, not an independent
validation.

**Status: Fixed, option.** The evaluation now reports three protocols side by side:

| Protocol | Rule | Trustworthy? |
|---|---|---|
| `released` | Per-metric best checkpoint on validation (the original rule) | No: optimistic |
| `single` | One checkpoint for all metrics, chosen on a disjoint validation set by the best sum of per-metric ranks | Yes |
| `final` | The last checkpoint | Yes, but not tuned |

### 4.8 The shipped SBM settings are not the paper's settings

**What the code does.** The configuration file shipped for SBM uses depth-first instead of breadth-first
node ordering, plain attention without the community restriction, a network width of 64 instead of 128,
a softmax output instead of the normalised sigmoid for HiGen-m, and learning rate 4e-4 instead of 5e-4.

**Status: Fixed, config.** Separate "paper candidate" configurations for SBM, Enzyme, Protein and Ego use
the paper's values where the paper states them.

### 4.9 Parts of the paper's experiments are missing from the released code

| Missing piece | Status |
|---|---|
| Louvain community detection (the release only has spectral clustering) | **Added.** Reproduces the authors' shipped communities for most graphs (median agreement perfect), but not all; the authors' random seed and exact settings are unknown. |
| Hierarchies with more than two levels (needed for the three-level HiGen-s experiment) | **Not fixed.** The code raises an error. |
| Point-cloud dataset and its configuration | **Not fixed.** |
| Fréchet distance metric used in the Ego table | **Not fixed.** |

### 4.10 Undocumented additions in the code

These are present in the code but not described in the paper. They are not necessarily wrong; they are
just not part of the published method. **Status: Not changed** (kept to stay comparable with the release).

- an extra binomial at the coarse level that splits a community's internal edge count;
- the first coarse node is conditioned on the number of detailed nodes as well as the number of edges;
- a learned "temperature" that sharpens or flattens the multinomial probabilities;
- extra input features that count cycles in the graph;
- the small networks that output the binomial and mixture parameters have 3 hidden layers, not 2;
- the release used the trivial (zero) eigenvector in the spectral input features, which the paper excludes.
  **This one was corrected** in this repository (**Fixed, config**: the paper-candidate configurations
  exclude it).

### 4.11 Data differences

| Item | Paper | Shipped data | Status |
|---|---|---|---|
| Number of Enzyme graphs | 587 | 562 | **Cannot fix** (no other copy available) |
| Largest SBM graph | 180 nodes | 187 nodes | **Cannot fix** |

---

## 5. What could not be verified

- **Any number in the paper's result tables.** No trained checkpoints from the authors exist, and the
  numbers depend on the checkpoint selection described in 4.7.
- **How the authors ran Louvain** (random seed, which level of its output was used). Only the resulting
  communities are shipped.
- **The authors' exact split.** Only the file order is known.
- **Claims about sampling time and number of parameters.**
- **The Protein and Ego data** were not inspected in the first audit.

---

## 6. Did the fixes change the results?

### 6.1 Experiment design

One SBM model configuration (the paper candidate, HiGen with yes/no bottom level) was trained twice from
identical starting weights and identical data order, for 4,800 updates:

- **released training**: original code;
- **fixed training**: with the batch lookup fix (4.4) and the loss bookkeeping fix (4.5).

It was checked during training that both runs saw exactly the same data. Each trained model was then used to
generate graphs in five ways: original generation, each of the three generation fixes alone (4.1, 4.2,
4.3), and all three together. Every result is the mean of 3 sampling seeds x 40 generated graphs, scored
against the 40 test graphs.

4,800 updates is early in training (good runs need about 96,000), so this shows the *direction* of each
fix, not final quality. It is a single training seed.

### 6.2 Results

Test MMD x1000, degree / clustering / orbit / spectral, lower is better:

| Training | Generation | `single` protocol | `final` protocol |
|---|---|---|---|
| released | released | 15.28 / 55.73 / 105.57 / 6.94 | 18.65 / 56.44 / 119.84 / 8.11 |
| released | all generation fixes | 14.97 / 55.77 / 95.45 / 6.49 | 14.97 / 55.77 / 95.45 / 6.49 |
| fixed | released | 12.01 / 53.91 / 90.96 / 7.96 | 17.71 / 56.38 / 110.25 / 6.04 |
| fixed | all generation fixes | **8.65 / 54.41 / 87.25 / 6.89** | **12.57 / 55.35 / 95.61 / 6.11** |
| Paper | | 1.90 / 49.80 / 35.20 / 4.60 | |

What this shows:

- **All fixes together help, modestly.** Degree improves by about 33-43% and orbit by about 17-20%.
  Clustering and spectral change by less than the run-to-run noise.
- **Per fix:**
  - the budget-stop fix (4.2) cuts overshoot from about 12 to 8 extra edges per graph;
  - true random sampling (4.1) improves orbit but not degree;
  - the second-node fix (4.3) improves degree in both training arms;
  - the training fixes (4.4, 4.5) lower the held-out loss of the coarse level (0.163 to 0.128 at the end).
  Many single-fix differences are within one or two standard deviations of the sampling noise.
- **Nothing gets close to the paper's numbers at this budget.**
- **One structural problem is not fixed by anything:** generated graphs have about half as many edges
  *between* communities as real graphs (density 0.004-0.006 vs 0.011). The missing edges are already
  missing in the coarse graph; the later stages faithfully use whatever cross-edge budget the coarse
  graph gives them. The cause is not yet isolated.

### 6.3 Longer training with the batch lookup fix

Earlier, a model was trained for 96,000 updates with the original code (run "R1") and once with only the
batch lookup fix (4.4). Scored on an independent sample of generated graphs:

| Run | `final` (96,000 updates) | `single` |
|---|---|---|
| Original code (R1) | 3.48 / 51.72 / 40.88 / 5.99 | 4.86 / 50.77 / 57.13 / 6.39 |
| With batch lookup fix | 9.10 / 52.51 / 74.74 / 7.84 | 4.38 / 50.46 / 50.09 / 8.25 |

Correcting the bug did **not** make the long run better at its final checkpoint; under the single-checkpoint
protocol the two are similar. The corrected run strongly overfits: its held-out loss rose about 4x between
4,800 and 96,000 updates, almost entirely in the bottom-level community model, while generation metrics
kept improving. Earlier runs with the original code showed the same pattern (held-out loss up, generation
metrics better). This suggests that good scores on SBM come partly from memorising
training communities. These are one seed each, so the comparison is indicative only.

---

## 7. Is the paper's evaluation trustworthy?

The key comparison, on the same SBM model (R1, 96,000 updates) and the same split:

| How the number is chosen | Degree | Clustering | Orbit | Spectral |
|---|---:|---:|---:|---:|
| Paper | 1.90 | 49.80 | 35.20 | 4.60 |
| Real-vs-real floor, average | 3.86 | 49.80 | 41.52 | 6.28 |
| Real-vs-real floor, lucky 2.5% of draws | 1.32 | 48.79 | 29.76 | 4.86 |
| Final checkpoint, independent sample | 3.48 | 51.72 | 40.88 | 5.99 |
| One checkpoint chosen on a disjoint validation set | 4.86 | 50.77 | 57.13 | 6.39 |
| Original rule (best checkpoint per metric, validation overlapping training) | 2.24 | 49.39 | 65.51 | 8.24 |
| Best per metric on the *test* set among 420 candidates (cheating, for scale only) | 1.67 | 49.24 | 38.44 | 5.62 |

How to read this:

1. **Our model's final checkpoint is already at the real-vs-real floor.** It is about as close to the test
   graphs as other real graphs are.
2. **The paper's row is below the average floor on three of four metrics.** A generator cannot be
   systematically closer to the test set than real graphs are, so such values can only come from favourable
   random draws or from selection.
3. **The noise is large.** The same model on the same split moves degree between about 1.7 and 5+ depending
   on which checkpoint and which 40 generated graphs are scored, and orbit by about 9 points between two
   samples of the same checkpoint. Many differences between methods in the paper's tables are smaller
   than this.
4. **The original per-metric rule only partly explains the gap.** It brings degree and clustering to
   paper level, but not orbit and spectral; those reach paper level only when selecting on the test set.
   This was measured with 21 checkpoints rather than the release's 500, so the rule's optimism is
   understated here.

**Assessment.** The metrics are computed correctly, and the paper's numbers are probably genuine outputs
of the code. But the validation procedure is a tuning procedure, not an independent check: the validation
set overlaps the training set, each metric gets its own best checkpoint, there are no repeated runs or
error bars, and 40 test graphs are too few to separate methods that are all near the real-vs-real floor.
There is no evidence that the test set was used for selection, and the overlapping validation set is
inherited from earlier work in this field. A fair protocol uses a disjoint validation set, one checkpoint
for all metrics, several training and sampling seeds with intervals, and reports the real-vs-real floor
next to the results.

---

## 8. Summary table

| # | Issue | Effect | Status |
|---|---|---|---|
| 4.1 | Generation uses most likely values, not random sampling | Less diverse graphs | Fixed, option |
| 4.2a | HiGen communities overshoot their edge budget | Extra edges and nodes | Fixed, option |
| 4.2b | HiGen-m bottom level can put many units on one edge | Invalid edge weights | Not fixed |
| 4.2c | Communities cut at training max size, leftover budget dropped | Missing edges in large communities | Not fixed |
| 4.3 | Wrong input shape for second node of each community | Small train/generate mismatch | Fixed, option |
| 4.4 | Wrong coarse information for all but the first graph in a batch | Partly mismatched training inputs | Fixed, option |
| 4.5 | Zero losses dropped from averages, NaNs hidden | Slightly wrong averages; hidden errors | Fixed, option |
| 4.6 | Unshuffled split, validation inside training set | Validation cannot detect overfitting | Fixed, config |
| 4.7 | Best checkpoint chosen per metric | Optimistic reported numbers | Fixed, option (all three protocols reported) |
| 4.8 | Shipped SBM settings differ from the paper | Not the paper's model | Fixed, config |
| 4.9 | Louvain missing | Different communities | Added (not identical to authors') |
| 4.9 | More than two levels, point cloud, Fréchet metric missing | Some experiments cannot be run | Not fixed |
| 4.10 | Undocumented model extras | Model is not exactly the published one | Not changed (zero eigenvector: fixed, config) |
| 4.11 | Fewer Enzyme graphs, larger SBM graphs than reported | Different data | Cannot fix |
| 6.2 | Too few edges between communities | Worse degree and orbit scores | Open, cause not isolated |

### What "fixed, option" means in practice

All five code fixes are switches in the model configuration, **off by default**, so the original behaviour
is reproduced unless they are turned on. As of 2026-11-18:

- they have been turned on together only in the 4,800-update comparison in section 6;
- the batch lookup fix (4.4) is also on in the 96,000-update corrected run (6.3) and in the backbone
  comparison experiment;
- they are **not** turned on in the paper-candidate configurations;
- the code changes are not yet committed to version control.

For reference, the switch names are `gen_sampler: ancestral` (4.1), `leaf_stop_inclusive: true` (4.2a),
`fix_gen_prefix_block: true` (4.3), `fix_parent_lookup: true` (4.4) and `fix_loss_reduction: true` (4.5),
under the `model` section of a configuration file; the split settings are `shuffle_before_split: true` and
`holdout_validation: true` under `dataset`.
