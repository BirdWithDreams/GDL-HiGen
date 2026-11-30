# HiGen permutation-sensitivity project TODO

Updated 2026-11-22. This is a separate follow-up plan alongside the original `TODO.md`. Main question: **does HiGen's hierarchy reduce sensitivity to autoregressive node order, which orderings still matter, and can permutation augmentation improve robustness?** Reproducing the paper's ENZYMES numbers is secondary. Preserve old runs as a legacy local comparison. A fixed-hierarchy leaf permutation is not the paper's global-random experiment.

## Established starting point

- [x] Complete a provisional BFSDC baseline and three matched false-connectivity BFSDC training runs (seeds 1234–1236).
- [x] Build structurally checked fixed-hierarchy within-community caches (permutation seeds 5678–5680), train each with three seeds, and evaluate degree, clustering, orbit and spectral MMD. See `reports/2026-11-11-paired-ordering.md` and `reports/2026-11-13-permutation-seeds.md`.
- [x] Rescore selected-checkpoint samples after excluding three train/test topology matches. No paired metric direction reversed; this 110-reference analysis is not a new split (`reports/2026-11-13-topology-filtered-test.md`).
- [x] Characterize current Bernoulli leaf-generator equality, overshoot and cap behavior without changing it (`reports/2026-11-16-normal-generation-cap-traces.md`, `reports/2026-11-16-stopping-semantics-review.md`).
- [x] Build a single-graph conditional edge-loss evaluator. It is not full graph NLL and failed graph-pair batch-invariance checks (`reports/2026-11-13-conditional-evaluator.md`).

## Gate 1 — Make new comparisons reproducible and interpretable

### 1. Resolve generation semantics

- [x] Write a decision record comparing the current upstream-compatible Bernoulli behavior with a separately named exact-budget candidate. Specify the candidate's row-sampling rule and equality, zero-budget, first-node/no-candidate, singleton, node-cap and isolated-node behavior. State its intended parent/child weight invariant. A simple `>` to `>=` change does not prevent row overshoot. Inputs: `model_higen.py`, `tests/test_bernoulli_stopping.py`, and the November 16 stopping reports. See `reports/2026-11-17-exact-budget-candidate-decision.md`; production integration remains open.
- [x] Add hand-computed small-graph tests for candidate probabilities, stopping states and budget totals. Trace small generations against the unchanged generator. Acceptance: specified edge cases pass and distribution changes are visible in the trace; do not claim equivalence without evidence. The standalone synthetic prototype and controlled predictor-branch comparison are recorded in `reports/2026-11-17-bernoulli-row-budget-diagnostic.md`; integration and full checkpoint traces remain open.
- [x] Choose the generator protocol for the next study. An existing-generator study must be labeled exploratory. If adopting the candidate, preserve old outputs, update `protocol.md`, and reevaluate matched BFSDC and within-community checkpoints with identical settings, selection rule and generation seeds. Retrain both arms if training targets or the objective change. Acceptance: no table silently mixes protocols. The existing generator is selected for an exploratory study; the choice and comparison rules are recorded in `protocol.md`. Remaining Gate 1 requirements still precede full training.

### 2. Freeze provenance for future runs

- [x] Add a reusable run-record step to `scripts/train_ordering_pilot.py`, `scripts/train_seeds.py`, `scripts/evaluate_checkpoints.py`, or a shared helper. Archive relevant tracked **and untracked** source, effective configuration, Git HEAD/dirty status, package versions, platform/device, commands, seed roles, split manifest, ordered graph IDs, cache hashes and checkpoint hashes. Exclude unrelated private files; never overwrite an existing run directory. Implemented for `scripts/train_seeds.py` using `scripts/run_record.py`; post-run records capture the actual loader order and checkpoints. Other launchers are not yet integrated, and runner-derived configuration statistics remain outside the saved runtime configuration.
- [x] Verify on a cheap prepare-only or smoke run: independently recompute hashes, identify the exact source and cache, and confirm a changed cache or permutation seed gets a distinct identity. Historical runs retain their documented provenance limits. Four prepare-only records and independent checks are documented in `reports/2026-11-17-provenance-prepare-verification.md`; seed metadata is user-declared and post-run capture remains unverified on a real runner.

### 3. Define the confirmatory dataset policy

- [x] Extend `scripts/prepare_enzyme_split.py` and `scripts/evaluation_audit.py` to group topologically isomorphic graphs before a new train/validation/test split. Record the grouping rule, split seed, IDs and exact cross-split isomorphism check. Decide and report whether attributes define duplicate content. Seed-1234 `data/confirmatory_split/enzyme/` groups leaf topologies without attributes; the recorded policy and creation checks are in `reports/2026-11-17-topology-grouped-split.md`. Independent verification of copied caches and ordering arms remains next.
- [x] Verify zero cross-split matches and identical split membership for every ordering arm. Preserve the 360/89/113 legacy split and its results separately. Models on a redesigned split require retraining; saved-sample rescoring is not a substitute. Verified the currently implemented BFSDC and within-community seeds 5678–5680; see `reports/2026-11-17-confirmatory-ordering-split-audit.md`. Future block, global, partial and augmentation arms require the same checks before use.

**Gate 1 exit:** a written generator protocol, reproducible run identity, declared legacy versus confirmatory split policy, and lightweight correctness tests. Small diagnostics may proceed before the gate; defer new full training until it passes.

## Gate 2 — Locate sensitivity within the hierarchy

### 4. Community-block ordering: next distinct intervention

- [x] Specify a seeded **fixed-hierarchy** permutation of community order that preserves internal leaf order, graph topology and community assignment. Record old-to-new parent and leaf mappings and where each fixed permutation seed applies. Do not rerun Louvain. See `reports/2026-11-17-community-block-diagnostic.md`.
- [x] Implement a separate cache utility, reusing `utils/within_community.py` checks where useful. Remap parent adjacency/weights, leaf block offsets, parent-child references, bipartite endpoints and edge indices. Rebuild candidate labels and positional/structural features through the normal loader; reject unhandled attributes and stale caches.
- [x] Test small graphs for isomorphism, membership, unchanged internal order, parent-child links, weighted block totals, deterministic distinct seeds and a changed autoregressive prefix/target. Pure relabeling of finished graphs does not pass.
- [x] Run a short load/forward/generation diagnostic. Then train and evaluate matched BFSDC and block-order models under the declared split and generator protocol, with the same training seeds, checkpoint candidates, validation selection, generation seeds and `gaussian_tv` settings. Save samples and failure counts. The resumed study completed; see `reports/2026-11-19-community-block-analysis.md` for paired results, checks and limitations. Additional ordering seeds and other interventions remain open.

### 5. Global random ordering: define before implementing

- [x] Define **fixed-hierarchy all-level ordering** separately from **shuffle input then repartition** (the legacy `rand` path). State which best approximates Appendix E.2 and what the available paper/code cannot establish. Do not use one as evidence for the other. See `reports/2026-11-17-global-ordering-diagnostic.md`.
- [x] For the chosen primary intervention, specify seed handling, cache identity and whether Louvain is rerun. Audit isomorphism, membership where fixed, mappings, hierarchy totals and changed autoregressive targets. Seed Python `random` if using the legacy shuffle path. Fixed-hierarchy seed 5678 is implemented and audited; the legacy path was not used.
- [x] Pass lightweight tests and a short execution diagnostic before matched training and evaluation. Compare with BFSDC under the same protocol; describe differences from Table 12 without assigning an unsupported cause. The seed-5678 study completed; see `reports/2026-11-20-global-ordering-analysis.md` for matched results, checks and paper-comparison limits. Additional ordering seeds and other interventions remain open.

### 6. Partial permutations: sensitivity curve

- [x] Define 0%, 25%, 50%, 75% and 100% as nested subsets of eligible parent block and within-community leaf positions ranked by a fixed seed. Record the realized fractions separately by level and split. See [the protocol](protocol.md#partial-ordering-sensitivity).
- [x] Verify both endpoints, seed repeatability, realized strength, graph/hierarchy invariants and changed autoregressive targets. The three intermediate caches have matching splits and passed independent topology audits and short CPU diagnostics.
- [x] Train and evaluate nine matched intermediate models under the existing exploratory protocol. The nine evaluations passed their recorded audits and were compared with the six verified endpoint models.
- [x] Plot the five-point paired MMD curve against realized strength and report generation and independent-training variability. See the [2026-11-22 report](reports/2026-11-22-partial-ordering-curve.md). Community-size and modularity analysis awaits sufficient replication.

**Gate 2 exit:** BFSDC, leaf, block, global and partial results have explicit interventions and comparable audits.

## Gate 3 — Test the ordering-sensitivity claim against GRAN

### 7. Matched HiGen–GRAN comparison

- [x] Pin the authors' [GRAN implementation](https://github.com/lrjconan/GRAN), document compatibility changes and prepare shared topology-grouped ENZYMES inputs. Both models use one fixed order per graph. GRAN consumes the exact flat leaf sequence from the HiGen cache. HiGen's hierarchy stays fixed. Prepared BFSDC and permutation seeds 6578–6580 with matched training seeds 1234–1236.
- [x] Verify shared split membership, graph identity, ordered adjacency and changed targets through both loaders. Both models passed short training, checkpoint reload, generation and shared MMD scoring diagnostics. The full-study preflight passed with frozen configurations, matching budgets and the common evaluation policy. See the [diagnostic report](reports/2026-11-22-gran-comparison-diagnostics.md).
- [x] Complete the 21 new training runs and score the three archived HiGen BFSDC runs. The three-layer GRAN comparison is documented in [the results report](reports/2026-11-24-gran-comparison-3layer.md).
- [x] Compare each model's **absolute paired change** in degree, clustering, orbit and spectral test MMD from its own BFSDC baseline. Also report signed changes and absolute MMD so an ordering-related improvement remains visible. Pair the HiGen–GRAN sensitivity differences by training and permutation seed. Predeclare how large a difference matters and how uncertainty will be assessed before test scoring. Classify the evidence as supporting, mixed, inconclusive or opposite, with metric-specific results and generation variability reported separately.
- [x] Complete the [seven-layer GRAN follow-up](experiments/gran_7layer/README.md) using the saved HiGen evaluations and compare it with the three-layer result. See the [2026-11-25 report](reports/2026-11-25-gran-comparison-7layer.md).
- [x] Report the conclusion for the tested single-order HiGen and GRAN configurations. Treat GRAN's [published multi-order training](https://arxiv.org/abs/1910.00760) as a separate comparison if tested. Record differences in model mechanisms, generator behavior and compute so the results can support a model-level comparison with a clear scope.

**Gate 3 exit:** both models have completed the same audited ordering intervention and the dated report states which aspects of the claim the evidence supports. Complete this comparison before moving to augmentation.

- [x] Train and evaluate three seven-layer GRAN DFS baseline models and compare them with the existing fixed-hierarchy orderings. See `reports/2026-11-25-gran-dfs-comparison.md`. The comparison is exploratory because the baseline change followed inspection of the previous results.

The paper-comparison investigation and the ordering, baseline and generator differences are documented in `reports/2026-11-25-ordering-claim-discrepancy.md`. Its follow-up checks remain open and are complementary to the augmentation work below.

## Gate 4 — Test augmentation on unseen orderings

- Completed the matched study and audited its results in `reports/2026-11-30-augmentation-study.md`. Full inputs, run records and samples remain under `exp/` and require separate retention. Three trained seeds per arm, three ordering draws, the conditional-loss proxy and the exploratory generator limit interpretation.
- [x] Define within-community training-time resampling with independent augmentation seeds and a per-epoch/per-graph schedule. Keep hierarchy and graph-level split fixed; verify new orderings reach candidate labels and features, not just completed outputs.
- [x] Predeclare held-out **ordering** seeds and strengths, separate from augmentation draws. Match training budget, architecture, split, checkpoint rule and evaluation settings between augmented and unaugmented models. Distinguish training, generation and ordering seeds.
- [x] Evaluate clean BFSDC and unseen within-community, block and global/partial orders where meaningful. Report paired structural MMD, robustness/clean-order tradeoff, failures, and uncertainty across independently trained models. Treat conditional edge loss as a separate estimand. MMD compares unconditional generation between arms; input-order sensitivity is assessed separately by teacher-forced conditional loss, since unconditional generation has no evaluation input ordering.

## Reporting and optional work

- [ ] For each new result, add a dated `reports/` entry with result files, configurations, seed roles, checkpoint selection, metrics, audit checks, generation variability, independent-model variability and comparability limits. Update `CHANGELOG.md`; update `protocol.md` when the protocol changes.
- [x] Prepare the final report and presentation. The [report](output/pdf/higen-final-report.pdf) covers the reproduction gap, ordering interventions, matched GRAN comparison, augmentation and limits. The [presentation](output/presentation/higen-final-presentation.pptx) includes editable charts and tables for the matched MMD comparisons and partial-strength curve.
- [ ] **Optional unless required for the deliverable:** formulate full graph NLL including root/count/stopping probabilities, output transformations and the directed joint mixture. Resolve batching or retain single-graph scoring. Until then, use the conditional evaluator only under its stated interpretation.
