# HiGen paper configuration audit

Source: `C:/Users/Andrii/Downloads/7566_HiGen_Hierarchical_Graph_.pdf`,
section 5, Appendix D, and Appendix E. This is an audit against what the
paper states, not proof that the resulting configurations reproduce the
authors' unpublished exact runs.

## Paper settings and implementation mapping

| Setting | Paper | Candidate configuration / implementation | Status |
| --- | --- | --- | --- |
| Hierarchy and clustering | Two levels; Louvain | `num_levels: 2`, `coarsening_alg: Louvain` | Local implementation uses the final python-louvain partition and a configurable deterministic seed. Structural checks pass against 20 cached Enzyme and 20 cached SBM graphs. Exact author seed, library version and retained dendrogram level remain unknown; some partitions differ. |
| Node ordering | BFS queue sorted by cutset plus self-edge (Appendix E) | `BFSDC` in both model and dataset | Candidate mapping; paper does not specify ascending versus descending. Author SBM archive contains only DFS, so it cannot be reused as paper BFS. |
| Split | Random 80/20 train/test, 20% of training for validation | Seeded shuffle, 16% of all graphs held out from the 80% pool for validation | Reasonable interpretation; paper does not explicitly resolve whether validation overlaps optimizer training or give its seed/split IDs. Author caches do overlap. |
| Optimizer | Adam, learning rate 0.0005, default betas and epsilon | `optimizer: Adam`, `lr: 0.0005`; PyTorch defaults | Matched. Empty decay milestones assume a constant rate; the paper does not specify the schedule. |
| GPS backbone | Eight GraphGPS layers, original Transformer, and attention restricted to the same or neighboring communities for bipartite generation (Appendix C.1) | `layers_gps: 8`, `CustomGatedGCN+BiasedTransformer`; both SBM candidates set `model.mask_bipart_attention: true` | The completed fresh run used plain Transformer without the community mask. The original separate Transformer/BiasedTransformer branches are retained. The latter consumes the mask from known parent edges and community IDs in training and both generation paths, excludes padding keys and keeps padded-query softmax finite. Parent GPS uses the original no-bias fallback. Other dataset candidates have not been changed. |
| Per-level parameters | Each hierarchical level has its own GNN/output model | `context_parent: GPSModel_indv`; augmented and output modules instantiate per level | Mapped from construction code; verify parameter identities in a model-level check before full execution. |
| Width | Main benchmark: Enzyme/SBM 128, Protein/Ego 64 | `hidden_dim`, `embedding_dim`, `hidden_dim_gps` all set to those widths | Candidate mapping; paper does not separately specify all three code dimensions. Its reduced-model experiment uses different dimensions. |
| Input encodings | First eight nonzero Laplacian eigenvectors; random-walk diagonal through eight steps | SignNet/RWSE, `max_freqs: 8`, `exclude_zero: true`, `range(1,9)` | Nonzero selection and padding corrected locally; exact encoder/normalization correspondence remains unverified. |
| Edge output | HiGen: Bernoulli community edges at leaf; HiGen-m: multinomial with normalized sigmoid at leaf, softmax higher up | `mix_multinomial+PartBern` or `mix_multinomial` with `LP_model: b10_m142_s1` | Mapped to code; normalized-sigmoid mixture loss broadcast fixed and smoke-tested. |
| Mixture count | 20 | `num_mix_component: 20` | Matched |
| Sampling law | Algorithm 2 samples the mixture index, binomial count and multinomial allocations | `model_higen.py` selects the highest-weight component. `gen_completion: NumEdges` defaults to modal binomial draws and the most probable of 50 multinomial draws. | Departure inherited from the released implementation. An isolated checkpoint-1000 ablation using direct ancestral draws worsened three-seed mean validation MMD on all four metrics, with negligible spectral change. This mismatch alone has not explained the benchmark gap. |
| Epochs, sampling and selection | Exact epoch count, sample seeds and checkpoint-selection rule not stated clearly | Existing author config epochs and sample counts retained; snapshots every 100 | Assumptions; do not claim exact match. Snapshots are less frequent to reduce disk use. |
| Structural metrics | Enzyme Gaussian EMD; SBM/Protein TV as described in main text; Ego Appendix Table 10 uses Gaussian EMD | Select explicit `emd_*` or `mmd_*` evaluation names | Enzyme and SBM structural paths checked on smoke samples. Ego Fréchet and point-cloud setup remain unverified. |

## Historical exploratory jobs

The existing Enzyme HiGen/HiGen-m and SBM HiGen/HiGen-m results and running
jobs are exploratory. In particular, the existing SBM jobs use DFS, width 64
(GPS hidden width 16), learning rate 0.0004, and for HiGen-m softmax; the
fresh Enzyme HiGen-m job fixes the output activation and rate but still uses
the author's biased Transformer, existing overlapping validation cache, and
zero-inclusive eigenvectors. Their checkpoints cannot be converted into
paper-aligned training by changing a configuration after training starts.
These were authorized exploratory runs on the previous instance; this paragraph
does not establish their current status.

## Candidates and prerequisites

The eight `configs/paper_candidate_{enzyme,SBM,DD2,Ego2}_{higen,higen_m}.yaml`
files live in separate output and data directories. They are **not yet approved
as exact reproductions**. The paper does not resolve all settings, and the
dataset preparation, full-scale resource use and evaluation must be verified.
Do not launch these configs until their own split caches exist under
`data/paper_candidates/`; loading a missing cache now fails explicitly.

SBM needs newly computed BFSDC hierarchies; its author's archive contains DFS
only. The local Louvain implementation can now construct two-level graphs;
the seed and final-partition choice are explicit assumptions. An isolated
200-graph SBM preparation produced 128/32/40 disjoint train/dev/test graphs.
This is not the authors' original split. Preparation must use trusted source files staged under the isolated data
root. A preparation-only entry point, `--prepare_data`, requires a dedicated
config with `dataset.is_overwrite_precompute: true`; the candidate training
config keeps this false so testing does not rewrite splits. Creating these
splits uses a seeded random permutation and non-overlapping validation.
The Ego source loader requires the original CiteSeer files and has not yet been
verified under the current NetworkX version. The point-cloud experiment lacks
a verified dataset and HiGen-s setup. None of these blockers is resolved by
the eight candidate files.

For shorter debugging runs, eight separate `configs/debug_paper_*.yaml`
configurations use 200 epochs and save at epochs 50, 100, 150 and 200.
Once the corresponding paper-candidate caches and data are validated,
`python run_debug_experiment.py configs/debug_paper_enzyme_higen_m.yaml`
trains and evaluates those four checkpoints in a separate `exp/debug` directory.
The launcher refuses missing split caches and existing run directories. These
are diagnostic runs, not paper results. Its current evaluator reports both
validation and test metrics at every checkpoint; do not use test scores for
checkpoint selection. Ego's Fréchet metric and full-paper comparison remain
outside this launcher. Full-size Protein and Ego memory use is not verified.

The raw local Enzyme set contains 562 graphs versus the paper's stated 587;
the raw SBM maximum is 187 nodes versus its table's 180. The user has allowed
these discrepancies for exploratory work, but exact provenance and the paper's
original split remain unverified. Python/PyTorch/OS versions also differ from
the paper's setup, and checkpoint resume does not restore RNG state.

## Checks performed

- A controlled eigendecomposition check verified nonzero selection and NaN
  padding for connected, disconnected, and singleton spectra.
- A tiny Enzyme HiGen-m candidate run completed one training epoch, reloaded
  its checkpoint, and generated samples with the corrected activation,
  Transformer, per-level parent models and spectral setting.
- A separate synthetic preparation-only run produced disjoint 1/1/1 splits
  and did not train. Full dataset preparation for other datasets and full-run
  validation remain.
- `python validate_louvain.py` checked all coarse edge weights and node-to-
  community mappings for 20 author-cached and 20 regenerated hierarchies per
  dataset for Enzyme and SBM. Median adjusted Rand index was 1.0 for both;
  minima were 0.572 and 0.338, respectively. Exact partitions therefore are
  not guaranteed. The full SBM raw dataset was subsequently preprocessed with
  BFSDC into disjoint 128/32/40 splits without modifying author caches.
- A tiny run using the regenerated SBM split completed one training epoch,
  checkpoint reload, and graph generation. The normalized-sigmoid sampler was
  stabilized against underflow encountered during this test.

## Attempt 1 follow-up

The local regenerated SBM caches were calibrated using three random, distinct
40-graph training subsets against the same 40 test graphs. Seeded selection
used numeric cache indices and NumPy seeds 1234, 2345 and 3456. The TV-MMD
ranges were 0.00367–0.00647 for degree, 0.04953–0.05021 for clustering,
0.02976–0.04019 for orbit, and 0.00626–0.00914 for spectral. These ranges
describe the local split and evaluator at this sample count. They are not
confidence intervals or a universal lower bound.

The local evaluator follows the GRAN TV kernel and includes diagonal terms in
the squared MMD estimate. Degree, clustering, orbit and spectral bandwidths
are 1, 0.1, 30 and 1 respectively. Both evaluators use node orbits through
size four and normalize orbit counts by graph size. The local evaluator strips
self-loops for orbit computation and surfaces ORCA failures. See the [GRAN
evaluator](https://github.com/lrjconan/GRAN/blob/master/utils/eval_helper.py).

The current root sampler draws joint statistics from training graphs. The
root node features include leaf node count, edge budget and hierarchy depth.
The community link predictor reads the parent representation. The paper's
Algorithm 2 specifies an empirical draw of the edge budget and does not
describe this joint conditioning. Keep the released sampler for continuity,
document the difference, and isolate any later sampling ablation.

For the next SBM HiGen training candidate, use the regenerated 128/32/40
protocol and batch size 2. The existing test split was inspected during
Attempt 1. Use uninterrupted training, 5,000 epochs as the repository budget,
and a checkpoint every 250 epochs. Rank checkpoints separately by each of the
four validation MMDs, select the lowest sum of ranks, and break ties toward
the earliest epoch. Use the same sampling seeds for all validation checkpoints
and only score the test split for the selected checkpoint. A fresh external
holdout would be needed for a confirmatory comparison independent of the
previously inspected corpus.

The fresh run on the replacement Vast instance proceeds with the available
real-vs-real calibration. The Attempt 1 checkpoints remain on the unreachable
instance, so the planned resampling is pending. The fresh launcher averages
each metric over sampling seeds 1234, 2345 and 3456, generating 32 graphs per
validation replicate and 40 per test replicate. It persists the validation
selection before opening the test reference for scoring.

The November 8 plateau investigation reevaluated normalized training objectives
on real training and validation graph prefixes at epochs 250, 1000, 2000 and
5000. It found a growing generalization gap concentrated in the leaf-community
Bernoulli model. The attention-mask requirement above corrects the earlier
audit's incomplete treatment of Transformer versus BiasedTransformer as a
model-type choice. Here both branches use the same MultiheadAttention module.
See `exp/plateau-investigation` and `investigate_sbm_plateau.py` for the measured
losses, saved-graph statistics and isolated sampling diagnostics. These checks
used existing checkpoints and did not retrain or overwrite them.

## November 8 follow-up protocol

The fresh 5,000-epoch SBM run is complete. Its old configuration and snapshots
are preserved. New configs explicitly select BiasedTransformer and enable
the community attention mask. Plain Transformer retains its original
padding-only branch. Enabling the community-mask flag with plain Transformer
now raises an error, preventing a silently ineffective configuration.
The correction changes no parameter shapes, so old checkpoints can be loaded
for timing and diagnostics, but inference with a new mask is not equivalent to
training with that mask from the start.

Both code names instantiate ordinary PyTorch MultiheadAttention; selecting
BiasedTransformer here enables a supplied structural mask without introducing
a learned Graphormer bias module. The shared mask builder was compared with
the original training-mask construction on all 128 training and 32 validation
graphs in the current `to_joint_aug_bp: all` protocol. It made the same decision
for every real query/key pair (1,956,698 pairs checked); padding is handled
separately. Results are in `exp/sbm-biased-checks/legacy_mask_comparison.json`.
The restored-branch version passed six unit tests locally and on the instance,
the effective-config/split preflight, and one-epoch CUDA training, checkpoint
reload, full validation and both generation paths at widths 64 and 128.
Generation hooks observed nontrivial masks in both modes. Timing diagnostics
strictly loaded the old epoch-1000 checkpoint. Full records and source hashes
are in `exp/sbm-biased-checks/verification.md`; these remain smoke checks,
not new benchmark results or long training trials.

Read section 5 and Appendices C.1, D and D.1 again before this follow-up.
The paper specifies the mask and main width 128. Appendix D.1 describes width
64, whereas its Table 6 caption says 62. Use 64 and record the inconsistency.
Weight decay 1e-4, a 1,000-epoch pilot with a 1,500-epoch ceiling, fixed sampling
seeds and evaluation every 20 epochs are exploratory choices, not paper settings.
Keep Adam 5e-4, batch size 2, no AMP, the same 128/32/40 disjoint caches,
BFSDC, two-level Louvain, encodings, output distribution and released sampler.
Keep validation-only checkpoint selection by the declared sum of MMD ranks.

With masking enabled, width 128 / weight decay 0 needs a new control run before
attributing differences to width 64 or weight decay 1e-4. The completed unmasked
run remains a useful reference but changes two factors relative to those trials.
These long trials have not been launched while the requested pre-run questions
are being resolved. Short integration checks are labeled smoke tests.

The split-distribution comparison and evaluation timings are recorded in
`SBM_FOLLOWUP_PLAN.md` and `exp/sbm-split-distributions/`. Whole-collection
comparisons are descriptive because each split is part of the collection.

The [SPECTRE generator](https://github.com/KarolisMart/SPECTRE/blob/main/data.py#L197-L235)
samples 2-5 communities and 20-40 nodes per community (inclusive integer
uniform draws), with within/between edge probabilities 0.3/0.005. It uses
NetworkX stochastic_block_model without connectivity rejection in that block.
Larger independent collections are possible, but are data-scaling experiments
rather than the paper's 200-graph benchmark. Preserve current validation/test
IDs, generate new training graphs with separate seeds, and apply the same
Louvain/BFSDC preprocessing rather than substituting planted community labels.
Compare optimizer updates and wall time as well as epochs when data size changes.

## Selected data-scaling suite, November 8

The user subsequently selected R1-R5, R9 and R10 and confirmed S as 1,500
original-data epochs at batch 2, or 96,000 optimizer updates. The fixed protocol,
complete setting mapping, monitoring definitions and explicit departures are
in `SBM_SUITE_PROTOCOL.md`. R5 is the first S updates of the continuous R9
trajectory; R10 uses ten microbatches of two per update after physical batch 20
failed forward on this 12 GiB instance. Its BatchNorm remains at physical batch 2.

Original cache files are copied byte-for-byte into nested 128/1,280 training
collections with unchanged 32/40 holdouts and a new independent 512-graph
validation audit collection. Common input padding 201 and generation caps
[6,201] avoid dataset-dependent architecture shapes within the suite. This
slightly changes the 188-column initialization of the older completed run;
the newly trained R1 is the appropriate suite control. The new step-based
trainer uses a dedicated reproducible source-graph permutation stream, records
actual graph/component exposures and preserves optimizer, data sampler and
Python/NumPy/Torch/CUDA RNG states in checkpoints.

The suite retains the released sampling/stopping behavior and corrected
BiasedTransformer masking. The only additional encoding fix changes an
edgeless random-walk matrix from integer to floating-point zero, preventing a
CUDA exception. All trials share the same frozen corrected source. Evaluation
uses original normalized objectives per graph; it does not relabel them as
unnormalized graph log likelihood. Test scores are deferred until validation
selection. Larger-data, regularization, accumulation and budget controls remain
exploratory and must not be presented as the paper's 200-graph result.
