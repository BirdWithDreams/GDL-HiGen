TODO — HiGen Permutation Ablations
1. Setup & Baseline
- [x] Clone the HiGen repository and install dependencies.
- [x] Run a provisional baseline on the Enzyme dataset using default BFSDC ordering (one training seed; see protocol.md).
- [ ] Reproduce the paper's random-ordering experiment (Appendix E.2, Table 12).
- [ ] Compare Degree, Clustering, Orbit, and Spectral MMD against published results.
2. Implement Permutation Ablations
- [ ] Global random: Randomly shuffle all nodes.
- [x] Within-community: Shuffle nodes within each leaf community while keeping the hierarchy fixed; seeded caches and checks are implemented (`utils/within_community.py`, `scripts/prepare_within_community.py`). This is not established as the paper's exact random-order procedure.
- [x] Community-block: Shuffle community ordering while preserving internal node ordering. Completed on the topology-grouped split; see `reports/2026-11-19-community-block-analysis.md`.
- [x] Partial permutation: Evaluate 0%, 25%, 50%, 75% and 100% nested fixed-hierarchy orderings. Realized fractions differ from nominal fractions; see `reports/2026-11-22-partial-ordering-curve.md`.
- [ ] Ensure permutations preserve graph structure, community membership, and parent-child mappings.
  - Within-community caches have structural, membership and hierarchy checks; extend and verify these checks for each other ablation.
3. Training & Experiments
- [x] Train additional baseline HiGen runs with default ordering for independent training seeds. The paired false-connectivity BFSDC runs use seeds 1234–1236; older true-connectivity runs are a separate reference.
- [ ] Train HiGen with global random ordering.
- [x] Train HiGen with fixed within-community orderings: permutation seeds 5678–5680, each with training seeds 1234–1236 and false connectivity.
- [x] Extension: Train with newly sampled within-community permutations during training (data augmentation). Three matched augmented and control models on the topology-grouped split are analyzed in `reports/2026-11-30-augmentation-study.md`; ordering sensitivity is measured with a conditional-loss proxy, not full graph NLL.
- [ ] Use the same train/validation/test split and ideally 3 training seeds per configuration.
  - Completed for the paired false-connectivity BFSDC and the three within-community permutations; apply the same controls to future configurations.
- [ ] Evaluate community-block and partial permutations using existing checkpoints where possible.
4. Evaluation & Analysis
- [x] Calculate degree, clustering, orbit and spectral MMD for the completed BFSDC and within-community models, using validation-selected checkpoints and epoch-1000 secondary comparisons. Extend evaluation to future ablations.
- [ ] Measure held-out negative log-likelihood (NLL) across different permutations.
  - [x] Complete a separate conditional edge-loss evaluator, with explicit aggregation, finite probability-helper checks and full validation runs on BFSDC and permutation-5678 caches for one fixed checkpoint. Six focused tests pass. Batch invariance failed, so canonical scores use single-graph evaluation; see `reports/2026-11-13-conditional-evaluator.md`.
  - Full graph NLL remains open: root/count/stopping probabilities, generator output transformations and directed joint-mixture likelihood need a justified complete formulation. Do not relabel conditional edge loss as graph NLL.
  - Traced the training objective and generation conditioning; a standalone validation diagnostic captures pre-normalization component terms and has four focused tests. The existing normalized objective is not verified graph NLL. Establish the complete probability factorization, upstream finiteness, coverage and normalization, and batch invariance before comparing held-out orderings (`ordering_nll_investigation.md`, `reports/2026-11-13-heldout-loss-diagnostic.md`).
- [ ] Compare performance degradation relative to default ordering.
  - Completed paired MMD comparisons for the fixed leaf-community permutations. Within-community scores did not uniformly degrade.
  - Block, fixed-hierarchy all-level, partial and matched GRAN MMD comparisons are now reported in `reports/2026-11-25-ordering-claim-discrepancy.md`. A complete held-out loss comparison remains open.
- [ ] Analyze sensitivity to community size and modularity.
- [ ] Report mean ± standard deviation across seeds.
  - Reported for the completed paired experiments, separating generation replicates from independent training seeds; extend to future configurations.
5. Results & Visualization
- [ ] Bar chart: Baseline vs. random ordering (HiGen; GRAN if feasible).
- [ ] Line chart: NLL sensitivity vs. permutation strength.
- [ ] Comparison: Global vs. within-community vs. community-block permutations.
- [ ] Compare findings against the paper's claim that HiGen is less ordering-sensitive.
6. Report & Presentation
- [x] Explain why node ordering matters for autoregressive graph generators.
- [x] Describe permutation types and controlled experimental setup.
- [x] Present reproduction results and new ablations.
- [x] Discuss where HiGen remains sensitive and how augmentation changed the measured results.
- [x] Summarize limitations and future improvements in the [final report](output/pdf/higen-final-report.pdf) and [presentation](output/presentation/higen-final-presentation.pptx).
