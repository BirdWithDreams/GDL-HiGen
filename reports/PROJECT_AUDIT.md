# HiGen Project Status Audit

Audit date: 2026-11-13.

This document preserves the findings returned in the project audit chat. It is a snapshot of the evidence inspected during that audit, not a continuously updated statement of repository status. Later implementation work, including the conditional evaluator now mentioned in `CHANGELOG.md`, was not reassessed when saving this document.

## A. Overall Project Status

**AT RISK — substantial experimental progress, but important validity controls remain unresolved.**

The project remains aligned with its research question. It has completed a meaningful local comparison: three BFSDC models versus nine fixed-hierarchy within-community models. However, it cannot yet establish that hierarchy reduces ordering sensitivity relative to GRAN, reproduce Table 12, or demonstrate augmentation benefits.

**The most important new finding is topology overlap across training and test sets:** three test graphs are isomorphic to training graphs, despite distinct graph IDs.

The investigation was read-only. Nine lightweight tests were run; saved artifacts, code paths and cached graph structure were inspected. No training, sample generation, or MMD rescoring was performed. The original audit instruction to remain read-only took precedence over `AGENTS.md`'s requirement to save result analyses. This document and its changelog entry were subsequently authorized by the user's request to save the findings.

## B. Experiment Progress Matrix

“Results verified” distinguishes artifact checks from complete scientific validation.

| Experiment | Implementation | Execution | Results verified | Issues |
|---|---|---|---|---|
| BFSDC baseline | Complete | Complete | Partial | Three matched false-connectivity runs; separate older true-connectivity references. Topology overlap and historical provenance limitations. |
| Global random ordering | Partial | Unverified | Unverified | Legacy `rand` preprocessing exists; no verified experiment. Louvain reconstruction unavailable through the current coarsener. |
| Within-community permutation | Complete, for current two-slot hierarchy | Complete | Partial | Nine full runs: three permutation seeds × three training seeds. Structural checks pass; broader generation correctness remains unverified. |
| Community-block permutation | Missing | Missing | Missing | No dedicated intervention and verified experiment found. |
| Partial permutation | Missing | Missing | Missing | No controlled fraction-based implementation found. |
| Permutation augmentation | Missing | Missing | Missing | Random prefix sampling in the loader does **not** resample node orderings. |

Evidence:

- Training manifests, configurations, logs and checkpoints exist under `exp/`, including `ordering_full_seed_{1234,1235,1236}` and `within_perm_{5679,5680}`.
- All 12 matched full-run logs reach epoch 1000; all four selection checkpoints exist.
- [Paired results](2026-11-11-paired-ordering.md) and [additional permutation results](2026-11-13-permutation-seeds.md) agree with the saved result JSONs inspected.
- The incomplete global path is in `utils/dataset/dataset_preprocessing.py:524`; fixed-hierarchy implementation is in `utils/within_community.py:11`.

## C. Reproducibility Assessment

| Aspect | Published setup | Available implementation and actual local experiments |
|---|---|---|
| Dataset | Reported ENZYMES benchmark | Supplied raw pickle already contains **562 graphs**, with 10–125 nodes. All 562 are retained in the local split. Local filtering does not explain the missing 38. |
| Split | Random 80/20; validation takes 20% of training portion | Local manifest contains **360/89/113** train/validation/test IDs. IDs are disjoint, but three train/test topology duplicates exist. |
| Learning rate | Adam, `0.0005` | Original local configuration specifies `0.0001`; completed matched runs and their saved effective configurations specify **`0.0005`**. |
| Architecture | Two levels; eight GraphGPS layers; ENZYMES hidden dimension 128; 20 mixtures | These principal settings are retained. Exact numerical equivalence across dependency versions is unverified. |
| Ordering | BFS-based default; random comparison | Local completed ablation permutes **leaf-community nodes only**, retaining parent ordering and hierarchy. |
| Connectivity | Connected-generation treatment described | Older baseline uses `true`; matched ordering experiments use **`false` for both arms**. |
| Metrics | Table 12 specifies total-variation structural MMD | Local evaluator explicitly uses **`gaussian_tv`**. There is no evidence that an EMD kernel caused this comparison's mismatch. |
| Checkpoint selection | Exact published procedure unresolved | Local rule selects one checkpoint from 400/600/800/1000 using mean validation MMD across four metrics and three generation seeds. |

The paper explicitly reports training ENZYMES on an **M2 MacBook Air**. Calling macOS itself the cause of poor reproduction is unsupported. See [the published paper, Appendix D and E.2](https://proceedings.iclr.cc/paper_files/paper/2024/file/a4b6ad6b48850c0c331d1259fc66a69c-Paper-Conference.pdf), also available locally as `HiGen_Hierarchical_Graph.pdf`.

**macOS changes:** The reviewed modifications preserve the intended sum reductions in GatedGCN and SignNet, correct device handling, and restrict CUDA operations appropriately. No demonstrated mathematical regression was found in those changes. Preserve them; CPU/MPS/CUDA numerical equivalence has not been established. Evidence: `utils/layer/gatedgcn_layer.py:225`, `utils/encoder/signnet_pos_encoder.py:149`, and the working-tree Git diff inspected during the audit.

**Upstream limitations:** The available coarsener supports spectral clustering and raises for Louvain (`utils/dataset/graph_corsening.py:25`). This agrees with the [upstream README](https://github.com/Karami-m/HiGen_main), which documents spectral preprocessing. Existing Louvain caches therefore remain essential artifacts; a configuration naming Louvain does not prove they can be recreated.

## D. Critical Problems

### P1 — High: train/test topology overlap is confirmed

These pairs were checked in both the raw dataset and the actual experiment caches:

| Test ID | Training ID | Nodes | Edges |
|---|---|---:|---:|
| `enz140` | `enz411` | 42 | 82 |
| `enz223` | `enz457` | 45 | 95 |
| `enz412` | `enz406` | 10 | 18 |

Each pair passes exact NetworkX graph-isomorphism checking.

**Evidence:** `data/paper_split/enzyme/split_manifest.json`; cached files under `model_higen_test_BFSDC_precompute/` and `model_higen_train_BFSDC_precompute/`, respectively: `test_5.p`/`train_324.p`, `test_0.p`/`train_223.p`, and `test_42.p`/`train_334.p`. `scripts/evaluation_audit.py:12` checks ID overlap but does not reject cross-split isomorphic content.

**Scientific impact:** Test topology is not wholly unseen. This limits generalization claims; it does not establish the size or direction of metric bias, nor automatically erase comparisons sharing that split.

**Action:** Preserve existing results as a legacy split. First report a sensitivity analysis excluding these test graphs from reference scoring. For future confirmatory training, group isomorphic topologies before splitting.

### P1 — High: arbitrary-order generation correctness remains incomplete

The connected-prefix constraint reserves an edge to preceding nodes. Arbitrary permutations introduce valid zero-prefix targets that the enabled constraint excludes. Disabling it consistently in both experimental arms is a sensible control, but changes model support.

**Evidence:** Target construction in `utils/higen_data.py:92`, loader filtering at `utils/higen_data.py:495`, and generation updates at `model_higen.py:909`.

The saved `exp/disconnected_prefix_multistep/report.json` passed finite loss/gradient checks and generated 12 nonempty graphs. That establishes useful execution coverage, not exhaustive probability or termination correctness.

**Action:** Check zero-prefix, singleton, zero-budget and bipartite cases through labels, raw probabilities, gradients, stopping and hierarchical weight conservation. Do not silently repair the model while preserving old experimental labels.

### P1 — High: exact historical provenance is incomplete

The working tree contains substantial modified and untracked implementation, experiment and documentation files. Git HEAD alone cannot reproduce the runs.

**Evidence:** Git status at audit time and `protocol.md:73`. Evaluation source hashes at `scripts/evaluation_audit.py:59` omit important files such as `model_higen.py`, `utils/higen_data.py` and permutation utilities.

**Scientific impact:** Matching current audit hashes cannot prove the exact training implementation, cache or checkpoint lineage.

**Action:** Archive full relevant source, effective configuration, environment, ordered input IDs, cache hashes and checkpoint hashes before additional runs. Mark unrecoverable historical details explicitly.

### P1 — High for likelihood claims: current loss is not verified graph NLL

The model averages sampled and normalized contributions, excludes exactly zero values from some denominators, and applies `nan_to_num`.

**Evidence:** `Edge_Link_Prediction.get_nll_avg_level` at `model_higen.py:519`. The loader still caps sampled prefixes independently of the `is_sample_subgraph` flag at `utils/higen_data.py:456`.

The raw-term capture at `scripts/heldout_raw_terms.py:9` is integrated into the diagnostic. Its two-graph output exists at `/private/tmp/higen_heldout_raw_20261113.json`, and its checkpoint hash matches. It remains a conditional diagnostic. Temporary files are not durable experiment archives. See [the diagnostic report](2026-11-13-heldout-loss-diagnostic.md).

**Action:** Define the estimand, enumerate required factors, verify hand calculations and batching, and distinguish conditional loss from full graph likelihood. This need not block valid MMD work.

### P2 — Medium: preprocessing and randomness remain fragile outside the controlled cache workflow

- Cache names omit permutation seed and preprocessing version.
- The main entry point seeds NumPy and PyTorch, but not Python `random`.
- The legacy random path uses Python `random.shuffle`.
- Cache file loading uses unsorted `glob`.

**Evidence:** `utils/graph_helper.py:579`, `main.py:40`, and `utils/dataset/dataset_preprocessing.py:525`.

Current compared cache filename orders matched in the audit checks, so no demonstrated ordering confound was found there.

**Action:** Seed all relevant generators, record ordered IDs and identify caches by intervention and content. Avoid the original preprocessing split branch: `higen_runner.py:102` makes validation a subset of training.

### P2 — Medium: permutation distribution and inference scope need explicit limits

Identity permutations are replaced with rotations, biasing the distribution. Only leaf ordering changes; hierarchy and parent ordering remain fixed.

**Evidence:** `utils/within_community.py:29`.

**Action:** Describe this intervention precisely. A future uniform-permutation variant should be a separately identified experiment.

**P0 conclusion boundary:** Claiming “hierarchy causes lower ordering sensitivity than GRAN” or “augmentation improves robustness” would currently be unsupported. No matched GRAN or augmentation experiment was found. This is a limit on conclusions, not a demonstrated P0 implementation failure.

## E. What Is Already Working

- **Permutation integrity:** All **1,686 cached graphs** across permutation seeds 5678–5680 passed weighted-adjacency, parent-adjacency and hierarchy-total checks. Parent-child links checked were consistent. Each seed pair has different mappings for all 562 graphs.
- **Actual autoregressive intervention:** Remapped partition adjacency feeds prefix construction and candidate labels; this changes training order, rather than merely renaming completed output graphs. Structural features are recomputed along the loader paths.
- **Execution evidence:** Twelve matched full runs have completion records, logs and candidate checkpoints.
- **Evaluation controls:** All twelve main audits match settings and split fingerprints; stored validation values reproduce the declared checkpoint choices. **36 selected-checkpoint sample files containing 4,032 nonempty graphs** were inspected. Saved audits report zero ORCA failures. Twelve fixed-epoch audits also passed settings, split, count and recorded ORCA checks. MMD values were not independently rescored during this audit.
- **Tests:** Nine existing tests passed, covering permutation links, audit behavior, coverage checks and raw-term capture.
- **Reporting:** Training-model variation and generation-replicate variation are correctly separated.

The verified saved selected-checkpoint means are:

| Ordering | Degree | Clustering | Orbit | Spectral |
|---|---:|---:|---:|---:|
| BFSDC | 0.04650 | 0.04343 | 0.04066 | 0.03539 |
| Within, 5678 | 0.02938 | 0.03018 | 0.01923 | 0.02638 |
| Within, 5679 | 0.02635 | 0.03015 | 0.02057 | 0.02470 |
| Within, 5680 | 0.02239 | 0.02824 | 0.01799 | 0.02156 |

These average generation replicates within models, then three training seeds. The same three BFSDC models are reused.

**Result provenance:** BFSDC and permutation-5678 results are in `results/ordering_full_seed_<training>_{bfsdc,within}/`; permutation-5679/5680 results are in `results/within_perm_<permutation>_seed_<training>/`. Each contains `input_config.yaml`, `results.json`, `audit.json`, saved generated graphs and `epoch_1000_audit.json`. Training seeds are 1234–1236; generation seeds are independently 1234–1236. Each model selects the minimum validation mean across degree, clustering, orbit and spectral MMD over epochs 400, 600, 800 and 1000. All use `gaussian_tv`; 112 generated graphs are requested per replicate. The paired runs use false connectivity and identical split fingerprints. See the two result reports linked in section B for per-model values, variability and selected epochs.

The older baseline in `results/enzyme_paper_completed/results.json` selected epoch 800 and has degree and orbit MMDs approximately **13× and 20×** the published HiGen reference values. That quantifies a descriptive mismatch; dataset and procedural differences prevent attributing it to one cause.

Validation trajectories fluctuate and fixed-epoch BFSDC scores worsen in several cases. This warrants investigation, but does not establish overfitting or numerical instability.

## F. Next Actions

Necessary work, ordered by scientific importance:

- [ ] **Resolve topology overlap.** Extend `scripts/evaluation_audit.py` and split preparation with isomorphism groups; rescore legacy samples against a test reference excluding overlapping topologies. Acceptance: explicit overlap inventory and paired sensitivity results.
- [ ] **Freeze provenance before more training.** Apply `protocol.md`'s source/environment/cache archive requirements in the training and evaluation launchers. Acceptance: another developer can identify every input and implementation from the run record.
- [ ] **Complete arbitrary-order correctness checks.** Cover both levels and bipartites in `utils/higen_data.py`, `model_higen.py` and the disconnected-prefix diagnostic, including zero-prefix and zero-budget cases. Acceptance: correct labels, finite raw terms/gradients, valid stopping and preserved weights.
- [ ] **Consolidate the current result.** Report all three permutation seeds, reused baseline dependence, training variability, generation variability and split limitations. Keep epoch-1000 analysis secondary; update `TODO.md` consistently.
- [ ] **Run the next distinct intervention: fixed-hierarchy community-block ordering.** Preserve internal leaf order and consistently remap parents, children and bipartites. Acceptance: structural tests and a small execution diagnostic before matched training.
- [ ] **Resolve the global-order definition before implementation.** Separate all-level fixed-hierarchy ordering from input shuffling followed by repartitioning in preprocessing and experiment documentation.
- [ ] **Add partial permutations and augmentation after those controls pass.** Record fraction/schedule and independent seeds; evaluate augmentation on predefined unseen orderings.

Optional or deferrable:

- Full graph-NLL reconstruction, unless likelihood is a required deliverable.
- More seeds of the same completed leaf-only intervention.
- Additional hardware benchmarking, architectural changes or broader metrics before the existing controls are resolved.

## G. Research Readiness

1. **Is the baseline reliable enough to proceed?** For targeted engineering and exploratory comparisons, yes. For unrestricted confirmatory ablations, resolve topology overlap, provenance and arbitrary-order checks first. Matching published scores exactly is not a prerequisite.
2. **Can current experiments support valid comparisons?** They support a qualified finding: **under this fixed hierarchy, dataset, false-connectivity setting and evaluator, within-community training orders usually improve structural MMD relative to BFSDC.** They do not establish general permutation robustness or a causal benefit of hierarchy.
3. **Minimum work before additional experiments?** Freeze provenance, decide the duplicate-topology policy, and finish the focused correctness checks. Preserve existing runs.
4. **Most valuable next experiment?** Immediately: the duplicate-excluded saved-sample sensitivity analysis. Next training intervention: community-block ordering, which tests a currently unexamined part of the hierarchy.
5. **Is the project drifting?** **No fundamental drift.** Reproducibility work has enabled real ablations. The main risk is spending further effort on likelihood reconstruction or repeated leaf-only runs while community-level ordering, global ordering and augmentation remain unanswered.
