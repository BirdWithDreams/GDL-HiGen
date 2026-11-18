# Selected SBM data-scaling and regularization suite

Date: 2026-11-08. These are controlled exploratory experiments, not exact paper
reproductions. The user selected R1-R5, R9 and R10 and explicitly set S to
1,500 original-data epochs. Batch size B is 2, so S = 96,000 optimizer updates.

| Run | Train graphs | Width | Adam weight decay | Effective batch | Updates | Dataset epochs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R1 | 128 | 128 | 0 | 2 | 96,000 | 1,500 |
| R2 | 128 | 128 | 1e-4 | 2 | 96,000 | 1,500 |
| R3 | 128 | 64 | 0 | 2 | 96,000 | 1,500 |
| R4 | 128 | 64 | 1e-4 | 2 | 96,000 | 1,500 |
| R5 | 1,280 | 128 | 0 | 2 | 96,000 | 150 |
| R9 | 1,280 | 128 | 0 | 2 | 960,000 total | 1,500 |
| R10 | 1,280 | 128 | 0 | 20 | 96,000 | 1,500 |

R5 is the first S updates of R9. A single worker continues model, optimizer,
source-graph order, prefix sampler and RNG state without a process restart.
R5 and R9 have distinct linked W&B runs. The learning rate remains 5e-4 over
the entire trajectory. All other runs start fresh at the matched seed 1234.

Physical batch 20 was tested at width 128, no AMP, on 20 large original
training graphs. It ran out of memory during forward with approximately
11.4 GiB in use. R10 therefore accumulates the mean gradients from ten physical
microbatches of two graphs, then calls Adam once. BatchNorm still sees physical
batch 2. This is an accumulation control with effective update batch 20, and
does not reproduce true batch-20 BatchNorm statistics. The other runs use one
microbatch per optimizer update.

## Fixed implementation and data

Read HiGen section 5 and Appendices C.1/D before preparing this suite. The
source-to-implementation mapping and unresolved paper choices remain in
PAPER_CONFIGURATION_AUDIT.md. Main SBM width 128, eight GPS layers, 20 mixtures,
Adam 5e-4, nonzero Laplacian encodings and eight-step RWSE follow that mapping.
Width 64 follows Appendix D.1 (its table caption inconsistently says 62).
Weight decay, step budgets, split identities, monitoring, data expansion and
batch accumulation are explicit exploratory choices.

Retain the original separate Transformer/BiasedTransformer branches, use
BiasedTransformer and the verified same/neighbor-community mask in both
training and generation. Keep the released sampling law and leaf edge-budget
stopping behavior unchanged throughout this suite, so fixes to those mechanisms
cannot confound data and regularization comparisons. Use full precision and
the same numerical attention backend as the successful checks.
The online smoke check exposed an edgeless-community RWSE bug: its empty
transition matrix inherited integer edge-index dtype and failed CUDA matrix
multiplication. Use a floating-point zero transition matrix in the frozen suite
version; CPU/CUDA regression tests cover it. This changes a crashing code path,
not the random-walk probabilities of existing nonempty graphs.

Copy the existing 128/32/40 split caches byte-for-byte into a separate dataset
root. The larger training set contains those 128 graphs plus 1,152 independent
SBM graphs. Add an independent 512-graph validation audit collection. The
generator draws 2-5 communities, 20-40 nodes per community, p_in=0.3 and
p_out=0.005, as in the official SPECTRE implementation. Use the same two-level
Louvain seed 1234 and BFSDC preprocessing, retaining the largest component for
disconnected raw graphs. Keep planted block labels out of the model inputs.
Record raw graphs, seeds, raw/retained sizes, hashes and library versions.
Preparation produced all 1,664 additional graphs. Largest-component retention
affected 26 raw graphs, and that preprocessing is recorded per graph.

Use common adjacency-feature input padding of 201 columns and common generation
caps [6,201] for every configuration, covering the generator's 200-node bound.
The previous run used 188-column input padding; this is an explicit common
suite setting and changes its initialization/parameter shape slightly.
It prevents expanded-data runs from silently changing model input shapes
relative to the new R1 baseline. Original hierarchies and results are preserved.

## Monitoring and selection

Use optimizer_step as the default W&B x-axis. Also record baseline_epoch
(updates/64), actual dataset epoch, source-graph exposures, microsteps,
sampled community-prefix count and bipartite-graph count. Log actual training
loss/components every 64 updates. R10's exposure counters include all ten
microbatches.

Follow the pasted suite's step-based validation cadence S/20 = 4,800 updates,
with extra early checks at updates 0,64,320,1280. This supersedes the earlier
epoch-based 20-epoch proposal and remains identical across dataset/batch sizes.
Evaluate the final update and R5/R9 boundary as well.

Every check records graph-level repository-normalized objectives on the full
training set, original validation set and 512-graph audit set, with separate
leaf-community/inter-community components, quantiles and bootstrap summaries.
train/nll remains the actual training-mode objective; train/eval_nll is its
comparable evaluation-mode graph summary. Validation nll is the mean of the
unchanged normalized per-source-graph objective, not an unnormalized full-graph
log likelihood. Fixed prefix sampling and restored train/eval modes plus RNG
state prevent monitoring from altering the ongoing training trajectory.

Generate 32 graphs for each of seeds 1234,2345,3456. Reuse the same generated
graphs for training and validation MMD comparisons. Log raw TV-kernel squared
MMD and explicit *_x1000 aliases for every degree, clustering, orbit and spectral
metric, plus variation across sampling seeds. The fast cached-kernel evaluator
must match the production evaluator. Keep its bandwidths, normalization and
diagonal-inclusive estimator unchanged.
Graph bootstraps share reference-graph resampling across the three sampling
seeds, because their held-out reference collection is shared; generated-graph
resampling remains independent. These intervals describe graph/sampling
uncertainty conditional on one trained model, not training-seed uncertainty.

train MMD uses the full actual training set. train_reference_128 uses the fixed
original 128 training graphs for comparisons with identical reference counts
across runs. Original validation and audit validation use 32 and 512 reference
graphs respectively; absolute MMD levels across these namespaces have different
finite-sample biases. Log matching real-vs-real calibration from fixed original
training subsets, and graph-bootstrap uncertainty for original validation MMD.
Retain generated node/edge counts, within/between density and edge-budget drift.

Select the primary checkpoint by minimum original-validation normalized NLL.
Also preserve the validation sum-of-MMD-ranks selection for comparison with
the earlier run. R9 may select a checkpoint from its R5 prefix. Retain snapshots,
per-graph losses and generated graphs across the whole trajectory. Score the
original test split only after final selection; its historical inspection is
already documented and it is not newly claimed to be untouched.

## Execution

Use one frozen source bundle and data manifest. Run bounded CPU/unit and real
GPU smoke checks locally before long jobs. Future online logging probes, if
needed, must have their temporary W&B runs removed after verification. Keep
standalone evaluation analyses local; log validation inside the training run.
Check accumulation scaling,
RNG/model-mode preservation, exact checkpoint continuation, MMD equivalence,
and online train/validation/scaled-MMD history.

Queue at most three worker processes, each reusing its resident model for
training and evaluation. Start R1, R5/R9 and R10 so the two long controls begin
early, then use freed slots for R2-R4. R9 and R10 each process ten times the
baseline graph exposures; the full selected suite takes substantially longer
than the earlier estimate for three 1,500-epoch small-data runs.
