# Change log

## 2026-12-08 — Completeness pass on the ordering section of the group report

- Checked Extension II of `final-report/gdl_report.tex` against every dated ordering report (11 November to 30 November) and the three-page contribution. Added findings the reports support that the section had left out: the block shuffle raised mean clustering, orbit and spectral MMD; the leaf-only results used the legacy split; all 36 comparisons held at epoch 1,000; every paired fit improved at the 32.1% partial strength; the three-layer GRAN comparison was inconclusive; GRAN's absolute MMDs were much lower than HiGen's (BFSDC degree 0.0036 versus 0.0507), with the weak HiGen seed-1234 fit quantified; augmentation's paired MMD changes and its all-level conditional-loss shift (679.81 to 27.01); counts of leaf-budget overruns and disconnected samples, plus the difference in isolate handling between the two generators; non-uniform rotation draws; and the gap to Table 12. The DFS result now says "inconclusive on every metric", replacing the ambiguous "crossed the margin". The abstract now says the claimed lower ordering sensitivity was not reproduced.
- Compressed the section's wording and set the partial-shuffle figure to 90% column width, so the report keeps all 17 references within eight pages. Rebuilt and visually inspected pages 6–8 of `final-report/gdl_report.pdf`. No experiments were run.
- Corrected the compute sentence in Sec. 4.3 (Experimental Setup and Computational Requirements). It previously credited both CPU suites with about 120 CPU-hours. It now reports that `permutation-ablations` trained 76 models (49 HiGen, 27 GRAN) in about 205 hours of per-run training time, and that `new-datasets` trained 18 models in about 120 CPU-hours. The 205-hour figure sums 40 completed 1,000-epoch HiGen runs (162 h, first-to-last timestamps in their `log_exp_*.txt` files under `exp/`), 9 GRAN-study HiGen fits (31.0 h) and 27 GRAN fits (12.3 h) from `elapsed_training_seconds` in the study `training.json` files. It excludes sampling, scoring, smoke runs and interrupted attempts. Runs sometimes overlapped, so this is summed per-run wall-clock time, not machine time. Per the user, the 120-hour figure belongs to `new-datasets`; it was not checked on this branch. The report still fits eight pages.

## 2026-12-08 — Eight-page group report

- Tightened title, float and bibliography spacing in `final-report/gdl_report.tex` to include the references within eight pages. Preserved the GDL page geometry, body text size, report content and bibliography.
- Rebuilt `final-report/gdl_report.pdf`, inspected all eight pages and verified that page 8 contains all 17 references. The existing audit-table width warning remains. No experiments were run.

## 2026-12-08 — Ordering contribution in the group report

- Rewrote Extension II in `final-report/gdl_report.tex` and aligned the ordering-related abstract, introduction, dataset description and conclusion. Kept the partial-shuffle figure, condensed the matched GRAN table, added the augmentation results and qualified the conclusions by the seed counts, decoding protocol and baseline choice.
- Cross-checked the table, partial-shuffle values, orbit bootstrap interval and augmentation results against the saved summaries. Rebuilt and inspected `final-report/gdl_report.pdf`: the main text ends on page 8 and references continue onto page 9, as in the supplied draft. No experiments were run.

## 2026-12-08 — Three-page contribution to the course report

- Wrote the ENZYMES ordering contribution in the supplied GDL LaTeX layout. Added `report/higen-ordering-contribution.tex` and `output/pdf/higen-ordering-contribution.pdf` alongside the earlier full synthesis. The contribution covers the reproduction gap, fixed and partial shuffles, matched GRAN comparisons, training-time augmentation and generation diagnostics.
- Reviewed all dated reports and the project audit. Checked the paper's dataset count and Table 12 against the published version, and checked both figures and both tables against the saved result files. Compiled and visually inspected all three A4 pages, including references. This synthesis uses existing experiments, with their recorded provenance and comparability limits. No training, generation or rescoring ran.
- Copyedited the three-page contribution to remove repeated terms and explanations, including the split audit and the definition of the sensitivity measure. Rebuilt the PDF, visually checked all three pages, and verified both figures and both numerical tables against the saved results.

## 2026-11-30 — Augmentation evidence retention

- Copied the six augmentation models' score files, evaluation audits, compressed sample batches and training source archives into `results/augmentation_evidence_20261130/` for Git retention. Verified SHA-256 hashes for all 90 copies and recorded them in `manifest.json`. Full run directories, checkpoints and caches still require separate backup. No training or scoring ran.

## 2026-11-30 — Final report and presentation

- Produced an eight-page PDF synthesis and a nine-slide PowerPoint with editable tables and charts under `output/`. They cover the reproduction gap, fixed and partial shuffles, matched GRAN comparisons, augmentation, generator diagnostics, audit limits and remaining research. Updated `TODO.md` and `TODO_NEXT.md` to record delivery.
- Checked key values against the dated analyses and the local copy of the paper, rendered the report and final slides, and verified PowerPoint package layout, re-import and five embedded chart workbooks. No models were trained or rescored for this synthesis. The PPTX was not opened in Microsoft PowerPoint.

## 2026-11-30 — Training-time augmentation results

- Analyzed six completed, independently trained augmentation-study models on the topology-grouped split. Added `reports/2026-11-30-augmentation-study.md` and `results/augmentation_study_summary_20261130.json`; updated Gate 4 in `TODO_NEXT.md` and the augmentation item in `TODO.md`. Augmented models had lower average unconditional test MMD on all four metrics, and smaller within-community conditional-loss shifts; block-order conditional shifts remained. Conditional edge loss is a proxy rather than graph NLL, and MMD is not conditioned on an input ordering.
- Verified six source/environment and runtime records, 24 candidate-checkpoint hashes, 72 generated batches, validation selection, 90 evaluation audit entries, 78 conditional outputs and their 8,814 graph records; checked raw-term finiteness, prefix coverage and recorded batch checks. All recorded generated batches were nonempty and ORCA recorded zero failures. A second analysis exactly reproduced the saved summary, seven workflow/analysis tests passed, and `git diff --check` passed. No new training, generation or MMD rescoring ran. Three training seeds, three ordering seeds, known conditional batch dependence, non-archived preparation source and exploratory generator behavior limit interpretation; full artifacts under `exp/` require separate backup.

## 2026-11-29 — Augmentation generation smoke

- Extended `scripts/check_training_augmentation.py` to generate a graph from the reloaded checkpoint after a single augmented CPU training step; the diagnostic produced one nonempty 19-node graph with finite edge weights. This is a functional smoke check, not a model-quality evaluation. Included `protocol.md` and the augmentation README in the study's frozen source archive so later invocations can verify the documented design.
- No full training, generation study or MMD scoring was run; the end-to-end six-model workflow and scientific results remain pending.

## 2026-11-29 — Augmentation orchestration fixture checks

- Added synthetic six-cell coordinator and analysis collection tests in `experiments/augmentation/test_run_study.py` and `test_analyze.py`. They check both arms and all training seeds, resuming an existing fixture, all 13 held-out conditions and rejection of an incomplete condition.
- Seven focused orchestration and analysis tests, compilation and whitespace checks passed. Fixtures mock training and scoring; they do not demonstrate real end-to-end execution or provide experimental results. The expected study output directory was absent when checked, and the system process listing was unavailable.

## 2026-11-29 — Matched augmentation study workflow

- Added a user-controlled six-model study runner and post-run analysis under `experiments/augmentation/`, with frozen input/source/environment identity, CPU lock inheritance, separate attempts, checkpoint-bound MMD and held-out conditional-loss outputs, and paired model-level summaries. Documented commands, seed roles and the unconditional MMD limitation in `experiments/augmentation/README.md`, `protocol.md` and `TODO_NEXT.md`.
- Input preflight passed; focused tests exercised ordering, training provenance and tamper detection, conditional restart, paired summaries and report generation. Single-test-graph conditional diagnostics passed with a previously trained checkpoint on clean and within-community caches. No full study, full held-out evaluation or real end-to-end restart was run; runtime and model findings remain unknown. Input preparation itself was not source-archived at creation.

## 2026-11-29 — Augmentation held-out orderings

- Added held-out cache preparation, loader target checks and hash-bound input preflight under `experiments/augmentation/`. Prepared within-community, block, 50% partial and all-level orders for seeds 7678–7680, while copying the training cache unchanged. Saved the compact movement and audit-hash summary in `results/augmentation_ordering_preflight_20261129.json`; full inputs and audits are in `exp/augmentation_orderings_v2_20261129/` and require separate retention.
- Independently checked 6,744 same-ID graph isomorphisms across twelve arms, identical split memberships and zero cross-split topology matches. Each arm showed a changed dev loader label and input feature in the sampled check, and the preflight verified all cache and audit hashes. Three focused ordering/loader tests passed. This is input preparation, not a model result; full training, study orchestration and evaluation remain pending. The cache manifests record hashes and mappings but do not archive the preparation source at creation.

## 2026-11-29 — Training-time augmentation preparation

- Added an opt-in, graph-ID-keyed within-community permutation for each training epoch, with independently recorded augmentation seeds in `scripts/train_seeds.py`. The normal loader rebuilds examples after remapping; evaluation tags and cached files remain unchanged. Added a preliminary matched-arm and held-out-order plan in `protocol.md` and updated Gate 4 status in `TODO_NEXT.md`.
- Four focused loader, permutation and provenance tests passed; a real-cache comparison checked candidate labels and edge features, and a CPU forward/backward/checkpoint diagnostic and two-epoch one-graph training-loop smoke passed. Three prepare-only configurations and seed records were checked. Full training, held-out cache construction and auditing, end-to-end orchestration and evaluation remain open. The held-out teacher-forced loss is a proxy, while unconditional MMD cannot be conditioned on a held-out input order.

## 2026-11-27 — Repository artifact retention

- Defined a Git retention policy in `README.md`: retain compact results, samples and provenance; exclude new data, full experiment runs, the paper and local machine outputs. Updated `.gitignore` and the paper reference in `AGENTS.md`. Existing tracked data remains tracked, and excluded research artifacts must be backed up separately; no external backup was verified.
- Reviewed working-tree inventory and Git staging. No experiments, generation or scoring were run. Checkpoints and data outside Git remain necessary for full reproduction.

## 2026-11-26 — Project overview

- Added and streamlined `reports/2026-11-26-project-overview.md` for teammates, summarizing completed work, results, limitations and next steps without links. Reviewed the current Git status and relevant reports; no experiments or rescoring were performed. Findings retain the source studies' small-sample and comparability limitations.

This log records substantive repository changes for continuity across chats. Earlier history may be incomplete; check Git and the referenced files for the current state.

## 2026-11-20 — Global ordering results analysis

- Analyzed the completed fixed-hierarchy all-level ordering study against the matched BFSDC reference; added `reports/2026-11-20-global-ordering-analysis.md` and updated `TODO_NEXT.md`. Reported paired differences, separate training and generation variability, the contextual Table 12 comparison and limitations.
- Recomputed saved validation selections and summaries; checked 24 checkpoint hashes, six source ZIPs and cache inventories, package inventories, loaded split IDs, 72 saved-sample paths and 90 audit entries. No training, generation or MMD rescoring was run. One ordering seed, three training seeds and exploratory generator semantics limit conclusions; legacy leaf-order results use a different split.

## 2026-11-19 — Global-study restart support

- Added `--resume` to `experiments/global_ordering/run_study.py` and a restart coordinator in `experiments/global_ordering/resume_study.py`. It reuses verified completed models and evaluations, restarts unfinished models from epoch 1 in new directories, preserves partial outputs and records restart provenance. Updated the global study README and protocol with user-controlled commands and limits.
- Synthetic tests cover restarting only an unfinished seed, preserving partial files, rejecting changed configs and mismatched evaluation checkpoints/audits, and the existing block-study restart checks. A resume `--check-only` run against the real completed BFSDC reference and global cache passed using a temporary synthetic interrupted-study record. No long training or evaluation was started; real end-to-end global restart remains unverified.

## 2026-11-19 — Matched community-block results analysis

- Analyzed the six completed topology-grouped BFSDC and block-order evaluations and added `reports/2026-11-19-community-block-analysis.md`; updated `TODO_NEXT.md`. The report separates paired training-seed differences from generation variability and records selection, inputs, audits and comparability limits.
- Recomputed checkpoint selection and summary differences; checked 24 checkpoint hashes, source archives and cache inventories, loaded split IDs, 72 sample-file paths and 90 audit entries. No training, generation or MMD rescoring was run. One ordering seed, three training seeds and exploratory generator semantics limit conclusions; the redesigned split is not directly comparable with legacy leaf-order models.

## 2026-11-18 — Project progress summary

- Added `reports/2026-11-18-project-progress.md` to summarize completed work, findings and open items in the original and follow-up TODOs. Cross-checked the summary against existing reports, the TODOs and the saved block-study manifest. No experiments were run or rescored.

## 2026-11-18 — Restart interrupted block studies

- Added `--resume` to `scripts/run_community_block_study.py` and a separate restart coordinator in `experiments/community_block_resume.py`. It reuses verified completed models and evaluations, restarts unfinished models at epoch 1 in new directories with their original seeds, preserves partial artifacts, records attempts and checks source, environment, cache and checkpoint provenance. Updated `experiments/global_ordering/run_study.py` to use completed restarted-study references while explicitly allowing the changed orchestration script; documented the workflow in `README.md` and `protocol.md`.
- Synthetic tests cover active-process refusal, restarting only unfinished training, preserving partial files, evaluation completeness and reference paths. Real existing run records were checked read-only: all three BFSDC models had verified completed checkpoints and all three block models were unfinished at that time. The active study was not stopped or restarted; end-to-end execution of the new restart workflow on real training and evaluation remains unverified.

## 2026-11-17 — Fixed-hierarchy global ordering preparation

- Defined fixed-hierarchy all-level ordering separately from the legacy input-shuffle/repartition path; implemented the composition, mapping and source-hashed cache preparation under `experiments/global_ordering/`. Prepared seed-5678 `data/confirmatory_global_5678/`, documented the policy and paper limitations in `protocol.md` and `reports/2026-11-17-global-ordering-diagnostic.md`, and updated `TODO_NEXT.md`. Added a user-controlled matched-study launcher and instructions in `experiments/global_ordering/README.md`; active block-study source and configurations were not changed.
- Three synthetic permutation tests and one launcher preflight test passed; all 562 cache mappings passed weighted hierarchy/membership checks. An independent split audit found identical membership, 562 same-ID topology matches and no cross-split matches; a short normal-loader/forward/backward/checkpoint/generation diagnostic passed. The active BFSDC run's source hashes still matched its archived snapshot. No global full training or MMD scoring was run; the launcher correctly rejected the still-running reference study. Full matched results and the Table 12 comparison remain open.

## 2026-11-17 — Matched block study interrupted

- Stopped the matched study at the user's request; the first BFSDC run had completed 22 epochs and recorded `KeyboardInterrupt`. Corrected the interrupted statuses in its study and run manifests; partial artifacts remain in `exp/community_block_study_20261117/`. No matched evaluation or full-run results were produced.
- Recorded the user's preference in `AGENTS.md`: for future long-running jobs, prepare the workflow and provide the command so the user controls execution, unless they explicitly request launching it. No tests were run for this documentation and status update.

## 2026-11-17 — Matched block study started

- Started the sequential exploratory BFSDC versus block-order study using `scripts/run_community_block_study.py` and output `exp/community_block_study_20261117/`. Three training seeds per arm, 1,000 epochs, four checkpoint candidates and three generation seeds are predeclared in `protocol.md`. Initial BFSDC training progressed with finite logged losses; the study is still running and no full-run metrics or conclusions are available yet.

## 2026-11-17 — Community-block ordering and diagnostics

- Added the fixed-hierarchy block permutation (`utils/community_block.py`), cache preparation, small-graph tests, normal-loader/forward/generation diagnostic and a sequential matched-study launcher under `scripts/`. Prepared the permutation-5678 cache and matching false-connectivity study configurations, recorded block mappings and source hashes, and documented the intervention in `protocol.md`, `TODO_NEXT.md` and `reports/2026-11-17-community-block-diagnostic.md`.
- Three synthetic block tests and the existing within-community regression passed; all 562 cached graphs passed structural checks and the independent split audit. A one-step loader/forward/backward/checkpoint/generation diagnostic and a one-epoch CPU training smoke passed; independently recomputed smoke checkpoint, runtime config and loader-order hashes matched. The diagnostic is not a quality evaluation. Full 1,000-epoch paired training and MMD evaluation remain pending; historical provenance and generator limitations persist.

## 2026-11-17 — Confirmatory ordering-cache split audit

- Prepared separate seed-5678–5680 within-community caches from the topology-grouped split and set their generated configurations to false connectivity. Added `scripts/audit_confirmatory_orderings.py`, an independent degree-sequence and exact-isomorphism audit, and saved the result in `results/confirmatory_ordering_split_audit_20261117.json`; documented methods and scope in `reports/2026-11-17-confirmatory-ordering-split-audit.md`, `protocol.md` and `TODO_NEXT.md`.
- BFSDC and all three implemented arms had matching 360/89/113 membership, zero cross-split matches among six exact candidate checks each, and 562 matching same-ID topologies per permuted arm; 562 BFSDC files matched their source hashes. Ten focused tests and compilation passed; the legacy manifest hash remained unchanged. No training, generation or scoring ran. Future ordering arms and post-run provenance capture remain to be checked.

## 2026-11-17 — Topology-grouped split policy

- Added opt-in exact-isomorphism grouping and seeded whole-group assignment to `scripts/prepare_enzyme_split.py`, plus cross-split topology auditing in `scripts/evaluation_audit.py`. The policy ignores graph attributes when grouping. Created the separate seed-1234 `data/confirmatory_split/enzyme/` cache and manifest; documented the split and legacy separation in `protocol.md`, `README.md`, `TODO_NEXT.md` and `reports/2026-11-17-topology-grouped-split.md`.
- Seven focused audit tests and compilation passed. Creation recorded 557 groups, counts 360/89/113 and no cross-split candidates or matches; a legacy-mode re-creation matched the existing ordered memberships. No training, generation or metric scoring ran. Independent checks on the copied caches and each future ordering arm remain open, as do historical provenance limitations.

## 2026-11-17 — Prepare-only provenance verification

- Independently verified four `train_seeds.py --prepare-only` records, including all archived source members, all cache files, configuration, split manifest and Git HEAD. A deliberately changed cache produced a different inventory hash; unchanged cache with declared permutation seeds 5678 and 5679 produced distinct seed metadata. Saved records and checks under `results/provenance_verify_20261117/` and documented scope in `reports/2026-11-17-provenance-prepare-verification.md`; updated `TODO_NEXT.md` and `protocol.md`.
- Confirmed existing-output refusal. No training, checkpoint generation or scoring ran; the changed cache was a temporary hashing-only copy. Declared seed metadata does not establish cache provenance, and real-run post-run capture remains unverified. Historical provenance limitations remain.

## 2026-11-17 — Seed-run provenance records

- Added reusable scoped input and post-run records in `scripts/run_record.py`, integrated them into `scripts/train_seeds.py`, and added opt-in runtime configuration and actual loader-order capture in `main.py` and `higen_runner.py`. Records include allowlisted tracked/untracked source, Git state, environment, cache and split hashes, seed roles, command, loaded IDs, device and checkpoint hashes. The launcher now refuses existing output directories; updated `README.md`, `protocol.md` and `TODO_NEXT.md`.
- A focused synthetic record test and Python compilation passed; one real-cache `--prepare-only` invocation created an input snapshot under `/private/tmp/higen_provenance_prepare_20261117`. No training or evaluation ran. Post-run integration has not been exercised with a real runner, runtime config excludes runner-derived statistics, and cache stability during execution is not guaranteed. Independent hash/identity verification and other launcher integrations remain open.

## 2026-11-17 — Exploratory generator protocol decision

- Selected the existing false-connectivity `NumEdges_None` generator for the next exploratory ordering study; documented its budget limitations, comparison and labeling requirements, and conditions for any later candidate adoption in `protocol.md`. Marked the decision in `TODO_NEXT.md` while retaining the remaining Gate 1 prerequisites.
- Reviewed the existing protocol, candidate diagnostic and prior checkpoint traces for consistency. This documentation decision changes no generator code or historical result; no tests, training, generation or scoring were run. Provenance and split gates remain open.

## 2026-11-17 — Conditional Bernoulli prototype and diagnostic

- Added the standalone log-space conditional row sampler and synthetic budget/cleanup prototype (`utils/bernoulli_row_budget.py`), focused tests, and a controlled comparison with the unchanged prediction branch (`scripts/compare_bernoulli_row_budget.py`). Saved the trace and interpretation in `results/bernoulli_row_budget_20261117/trace.json` and `reports/2026-11-17-bernoulli-row-budget-diagnostic.md`; updated `TODO_NEXT.md`.
- Nine focused tests and compilation passed. The trace shows the candidate's conditioned row distribution and equality stop differ from existing behavior. No production generator integration, checkpoint generation, training or MMD scoring was performed; real hierarchy mappings, full generation traces and protocol selection remain open.

## 2026-11-17 — Exact-budget candidate design

- Specified a separately named conditional Bernoulli row candidate, edge cases, failure handling and parent/child invariant in `reports/2026-11-17-exact-budget-candidate-decision.md`; marked the decision-record item in `TODO_NEXT.md` complete. This makes the prospective distribution change explicit while preserving the existing generator and protocol.
- Reviewed the current generation branch, characterization tests, protocol and November 16 stopping and cap reports. No code, training, generation, MMD scoring or tests were run; candidate implementation, probability tests, traces and protocol selection remain open.

## 2026-11-17 — Prioritized permutation research plan

- Created `TODO_NEXT.md` as a separate follow-up plan around the ordering-sensitivity question: generation semantics, provenance and split gates; then community-block, global and partial ablations; then permutation augmentation and reporting. Incorporated the November 13 audit and later topology, conditional-loss and generation-stopping reports so completed work stays visible and remaining experiments have acceptance checks. Restored the original `TODO.md` after the user clarified that it should be preserved.
- Reviewed current Git status, `AGENTS.md`, `CHANGELOG.md`, `protocol.md`, the prior TODO and cited reports. This was a planning/documentation change only; no code, experiment protocol, tests, training or evaluation changed. The generator decision and all new ablations remain open.

## 2026-11-16 — Bernoulli stopping semantics review

- Compared the paper's multinomial stopping algorithm with the available upstream and local Bernoulli generation path; recorded the ambiguity and intervention tradeoffs in `reports/2026-11-16-stopping-semantics-review.md`. Added direct controlled-row characterization tests in `tests/test_bernoulli_stopping.py`.
- Three tests passed for equality, full-row overshoot and a zero-budget zero row; earlier integration traces cover cap exhaustion. No model behavior, protocol, training, generation or MMD scoring changed. A principled exact-budget Bernoulli sampling rule and its evaluation remain open.

## 2026-11-16 — Normal generation cap traces

- Traced normal CPU generation for selected BFSDC and within-community training-seed-1234 checkpoints across generation seeds 1234–1236, eight graphs per seed and arm. Saved six trace directories under `results/normal_trace_20261116_*` and documented results and provenance in `reports/2026-11-16-normal-generation-cap-traces.md`.
- Three within-community parts across two graphs reached the leaf outer cap incomplete; all 48 root totals and 338 bipartite blocks matched their budgets. Reinspection of 12 old short-run samples found every root incomplete at 11 nodes with one unit remaining, consistent with the current root cap; the historical cap was not recorded. No training or MMD scoring was run. These one-model-per-arm traces cannot establish ordering effects or general cap-hit rates.

## 2026-11-16 — Artificial leaf-cap probes

- Reviewed the prior checkpoint trace artifacts and extended `scripts/trace_generation_budgets.py` with explicit artificial leaf-cap and zero-edge overrides. Recorded two one-graph checkpoint probes in `reports/2026-11-16-generation-cap-probes.md`.
- With leaf cap three and forced zero leaf edges, all three parts per model reached the outer cap incomplete and became singleton parts after isolated-node cleanup. The existing wrapper test passed; no training or MMD scoring was run. The artificial probes do not measure natural cap-hit rates, and the earlier root discrepancy remains unexplained.

## 2026-11-16 — Checkpoint stopping and budget traces

- Added a separate generation tracing wrapper and focused wrapper test (`scripts/trace_generation_budgets.py`, `tests/test_trace_generation_budgets.py`). Traced four draws each from selected BFSDC and within-community checkpoints and one artificially zero-budget root; recorded artifacts, checkpoint selection, checks and limitations in `reports/2026-11-16-generation-stopping-traces.md`.
- All 29 regular sampled leaf parts exceeded parent budgets; all 40 bipartite blocks matched, and all eight root budgets matched parent totals. The forced zero-budget singleton root produced a two-edge leaf. Three focused tests and compilation passed; no training or MMD scoring was run. Earlier root discrepancy, forced leaf singleton and cap-exhaustion behavior remain open.

## 2026-11-14 — False-connectivity generation budget checks

- Added `scripts/audit_generation_budgets.py` and focused synthetic tests to compare generated hierarchical community and bipartite weights. Rechecked the synthetic zero-prefix target and inspected 12 existing short-run diagnostic samples; documented results and provenance in `reports/2026-11-14-generation-budget-diagnostic.md`.
- Two tests passed. All 132 sampled communities exceeded parent diagonal weights; all 660 sampled unordered bipartite totals matched. The configured Bernoulli leaf path stops on a strict budget exceedance; root/input discrepancies and arbitrary-order behavior need further investigation. No training, generation, MMD scoring, or model changes were performed.

## 2026-11-13 — Topology-filtered test sensitivity analysis

- Analyzed the user's 12 `test_topology_filtered.json` outputs excluding three known train/test topology matches, retaining validation-selected checkpoints and saved samples. Recorded aggregate scores, paired differences and separate training/generation variability in `reports/2026-11-13-topology-filtered-test.md`.
- Checked settings, original split fingerprints, source hashes, selected epochs, original scores, finite metrics and recorded counts/ORCA successes across 36 generation replicates. No paired metric direction reversed; the largest model-mean MMD change was 0.00086972. No training, generation or MMD rescoring was run during analysis; this is a secondary 110-reference sensitivity analysis, not a replacement split or resolution of historical provenance limits.
- Inspected the base cached graphs after exclusion: 360/89/110 train/validation/test graphs and no remaining cross-split topology matches, using hash candidates followed by exact isomorphism checks.

## 2026-11-13 — Saved project audit

- Saved the previously delivered independent audit in `reports/PROJECT_AUDIT.md`, including experiment status, confirmed train/test topology overlap, provenance and correctness limitations, and prioritized next actions. Marked it as an audit snapshot rather than a reassessment of subsequent conditional-evaluator work.
- The original audit ran nine lightweight tests and checked saved run artifacts, generated-record counts and permutation-cache structure; no training, generation or MMD rescoring was performed. Saving the report introduced no code or configuration changes.

## 2026-11-13 — End-to-end conditional loss evaluator

- Added `scripts/evaluate_conditional_loss.py`, finite probability-helper checks and explicit zero-preserving aggregation; documented the estimand and usage in `protocol.md`, updated `TODO.md`, and recorded validation findings in `reports/2026-11-13-conditional-evaluator.md`. Original model and loader source were unchanged.
- Six focused tests and compilation passed. Scored all 89 validation graphs twice individually in BFSDC and permutation-5678 order using one fixed checkpoint; repeat checks passed, but all 44 pair batching checks failed for each ordering. Canonical scores therefore use single-graph forwards. No training, generation or test scoring was run. This completes the conditional loss evaluator, not full graph NLL; probability-model and provenance limitations remain documented.

## 2026-11-13 — Held-out raw-term investigation

- Added a separate, temporary in-memory wrapper to capture pre-normalization part and bipartite NLL terms in the validation diagnostic; documented root sampling and generation-path limitations in `ordering_nll_investigation.md` and the diagnostic report, and updated `TODO.md`.
- Four focused tests passed, including hand-computed mixture and multinomial cases; a two-graph CPU validation diagnostic produced finite, exactly repeated captured terms. No original model or loader code was changed, and no training, generation or test scoring was run. Full graph likelihood, upstream finiteness and batch invariance remain unverified.

## 2026-11-13 — TODO progress update

- Updated `TODO.md` to reflect completed within-community cache, training and MMD analyses, and to distinguish the held-out loss diagnostic from a verified NLL evaluation. Kept other ablations and broader reporting tasks open.
- Cross-checked the update against the saved reports and prior change log; no experiments or tests were run for this documentation update.

## 2026-11-13 — Standalone held-out loss diagnostic

- Added `scripts/check_heldout_loss.py` and focused coverage tests without changing the original model or loader. The diagnostic audits the split, loads a checkpoint, enumerates retained prefixes and repeats evaluation-mode validation forwards. Recorded the limited findings in `reports/2026-11-13-heldout-loss-diagnostic.md`.
- Two unit tests passed and a two-graph CPU validation diagnostic completed with repeatable finite returned losses; leaf first-node positions were omitted as empty-candidate cases. No training, generation or test scoring was performed. This is the existing normalized objective, not a verified graph NLL; intermediate finiteness, complete factorization and batching remain open.

## 2026-11-13 — Held-out loss feasibility investigation

- Traced sampling, normalization and aggregation for the training loss and documented requirements for a verified held-out evaluator in `ordering_nll_investigation.md`.
- Ran a focused synthetic CPU normalization check: a zero part contribution was excluded from the nonzero-count denominator. No held-out model evaluation, training or generation was performed; the current scalar is not established as graph NLL and end-to-end evaluation remains unverified.

## 2026-11-13 — Additional permutation fixed-epoch analysis

- Added the user-run epoch-1000 results for permutation seeds 5679 and 5680 to `reports/2026-11-13-permutation-seeds.md`, with paired BFSDC interpretation and separate generation/training variability.
- Checked six saved-graph audits: matching original settings and split fingerprints, 112 nonempty graphs per entry, zero ORCA failures, matching checked-source hashes and recalculated scores within 1.56e-15. No training, generation or metric scoring was run during this analysis; provenance and limited-seed caveats remain.

## 2026-11-13 — Additional permutation-seed analysis

- Recorded the user-run evaluations for permutation seeds 5679 and 5680 alongside 5678, including matched BFSDC differences, checkpoint trajectories, variability and limitations in `reports/2026-11-13-permutation-seeds.md`.
- Verified all nine within-community results and audits against the false-connectivity reference: matching settings and split fingerprints, 112 nonempty generated records per entry, zero ORCA failures and matching checked-source hashes. New fixed-epoch test comparisons remain to be scored; no training, generation or metric scoring was run during analysis.

## 2026-11-11 — Fixed-epoch results analysis

- Added the epoch-1000 secondary comparison, paired differences, generation and training variability, and audit findings to `reports/2026-11-11-paired-ordering.md`.
- Checked all six user-run saved-graph audits: matching settings and splits, 112 nonempty graphs per entry, no ORCA failures, and validation score differences at most 1.56e-15. No training, generation or metric scoring was run in this analysis; the one-permutation-seed limitation remains.

## 2026-11-11 — Fixed-epoch saved-graph evaluation

- Extended `scripts/audit_saved_evaluation.py` to score a specified saved epoch, compare settings and split against its original audit, reject invalid counts and scores, and check recalculated validation scores. Documented sequential epoch-1000 commands in `README.md` so ORCA's shared temporary file is not used concurrently.
- Checked the command-line interface and Python compilation, and confirmed all 18 expected epoch-1000 sample files exist. Did not run metric scoring, training or generation; the new scoring path remains unverified on the saved samples.

## 2026-11-11 — Paired full-run results report

- Recorded the six completed false-connectivity ordering evaluations, paired comparisons, validation trajectories, audit checks and limitations in `reports/2026-11-11-paired-ordering.md`; added an instruction to document future result analyses in `AGENTS.md`.
- Verified the report against the saved results, audits and input configurations. No training or generation was run. Fixed-epoch test scores and additional permutation seeds remain follow-up work.

## 2026-11-09 — Paired pilot evaluation preparation

- Added `is_connected_graph` to evaluation audit settings so comparisons reject the older true-flag baseline and other mismatched connectivity settings. Documented sequential epoch-50 pilot commands with each run's own configuration and cache in `README.md` and `protocol.md`; existing audits require refresh for strict comparisons (`scripts/evaluation_audit.py`, `tests/test_evaluation_audit.py`).
- Verified the four focused audit tests pass, the pilot input configurations differ only in dataset path, and the split manifests are byte-identical. No training or generation was run; checkpoint provenance, loaded split fingerprints and pilot metrics remain to be checked during evaluation. This short single-training-seed pilot does not establish arbitrary-order generation correctness or reproduce the paper's random-order procedure.

## 2026-11-09 — Paired training checkpoint schedule

- Updated `scripts/train_ordering_pilot.py` so future 1,000-epoch runs save every 200 epochs, covering the existing validation-selection candidates; other durations also save the final epoch. Documented the schedule in `README.md` and `protocol.md`.
- The user's 50-epoch pilot was already running and was not changed. Per prior user instruction no tests, training or generation were run; the updated schedule is unverified in execution.

## 2026-11-09 — Paired ordering pilot launcher

- Added `scripts/train_ordering_pilot.py` to prepare a fixed-hierarchy cache and train matched BFSDC and within-community pilots sequentially, both with connected-prefix enforcement disabled. Documented its defaults, artifacts and pilot limitations in `README.md` and `protocol.md`.
- Per the user's earlier request, no launcher, tests, training or generation were run in this task. The new launcher is unverified; the prior user-run 16-step diagnostic passed but does not establish full-run stability or arbitrary-order generation correctness.

## 2026-11-09 — Multi-step disconnected-prefix diagnostic

- Extended `scripts/check_disconnected_prefix.py` and README usage to train for 16 steps across four separate reordered graphs by default, record each loss and gradient check, reload a checkpoint, and generate 12 samples. This follows the user-run single-step diagnostic, which passed including metrics.
- Per user request, the extended diagnostic was not run. Its implementation and multi-step behavior remain unverified; finite losses alone cannot establish full model correctness or stable full training.

## 2026-11-09 — Diagnostic metric compatibility

- The user-run disconnected-prefix diagnostic reached a finite loss and gradients, checkpoint reload, and four nonempty generated graphs, then failed in the degree metric because NumPy no longer exposes `np.float`. Added the same compatibility alias used by `scripts/evaluate_checkpoints.py` to `scripts/check_disconnected_prefix.py`.
- The user-run report is `exp/disconnected_prefix_check/report.json`. Per the user's request, the diagnostic was not rerun; metrics and the overall diagnostic remain unverified.

## 2026-11-09 — Disconnected-prefix diagnostic

- Added `scripts/check_disconnected_prefix.py` and README instructions for a separate CPU diagnostic of disabled connected-prefix handling, including a synthetic case, cached reordered graph, loss/gradients, checkpoint reload, generation and small-sample metrics.
- Per user request, no tests, training, generation or other execution of the diagnostic was performed. The diagnostic and the disabled setting remain unverified; results must not be treated as evidence until run and reviewed.

## 2026-11-09 — Random ordering and connectivity investigation

- Documented the paper's stated random-ordering experiment, the available code path and its limitations, and the connected-prefix constraint in `ordering_investigation.md`. The original random path shuffles before hierarchy construction, does not seed Python random in the main entry point, and current coarsening code does not support Louvain reconstruction.
- Traced training targets, filtering and multinomial generation; a three-node synthetic sample confirmed the negative adjusted target with connectivity enabled and zero target with it disabled. This does not verify full loss or generation under the disabled setting. No training experiments or model changes were made.

## 2026-11-09 — BFSDC training-seed evaluations

- Evaluated completed training seeds 1235 and 1236 at epochs 400, 600, 800 and 1000, with generation seeds 1234–1236, using the existing validation selection rule and baseline audit comparison. Saved per-run generated samples, metrics and audits in `results/bfsdc_seed_1235` and `results/bfsdc_seed_1236`.
- Selected epochs were 1000 and 400 respectively. Mean test MMDs (degree, clustering, orbit, spectral) were 0.03908, 0.04741, 0.05437, 0.03369 for seed 1235 and 0.08987, 0.08177, 0.10662, 0.03758 for seed 1236. All checks passed, with no empty generated graphs or ORCA failures in the audits. Evaluations used separate ORCA temporary directories to avoid collisions.
- The two input configurations differ from the base only in training seed and output path. The earlier seed-1234 result remains provisional because its historical training tree was not archived; the paper's exact settings remain unavailable. Training-seed comparisons do not establish an ordering effect.

## 2026-11-08 — Existing training output prompt

- Updated `scripts/train_seeds.py` to ask before deleting an existing output directory and documented that confirmation replaces all its contents. Declining or unavailable input preserves it (`README.md`).
- Verified declining preserves an existing test directory, confirming replaces it, and missing input cancels; no training runs were started.

## 2026-11-08 — Fixed-hierarchy within-community cache

- Added seeded leaf-community permutation, a separate cache builder with mappings and per-graph structural checks, and usage notes (`utils/within_community.py`, `scripts/prepare_within_community.py`, `tests/test_within_community.py`, `README.md`). Communities and parent graph remain fixed; a nonidentity rotation replaces identity draws.
- Checked all 562 graphs for weighted adjacency, membership and hierarchy totals; focused link/repeatability tests and a one-epoch CPU training smoke run passed. For permutation seed 5678, 1,275 of 9,922 noninitial training nodes have no preceding neighbor versus zero under BFSDC. Existing connected-graph training skips such samples, so this cache is not yet evidence of a controlled ordering comparison; investigate before full experiments.

## 2026-11-08 — Multi-seed training launcher

- Added `scripts/train_seeds.py` and README usage to prepare independent per-seed configurations and output directories, run training sequentially, and record commands and status without overwriting prior runs. The fixed cached split is reused.
- Verified three-run configuration preparation and a one-epoch CPU training run. The controlled within-community permutation workflow is still unfinished; linked partition and bipartite structures need coordinated reconstruction and correctness tests before experiments.

## 2026-11-08 — Generation seed investigation

- Traced the normal evaluation path and updated `protocol.md`: the dataset's separate random state is used in training, while generation samples root statistics with NumPy and edges with PyTorch.
- Ran a focused CPU check using epoch 800 and four generated graphs: two seed-1234 runs with different Python random seeds had matching leaf-node and edge records; seed 1235 differed. This does not establish determinism for all paths or environments. No model or evaluation code was changed.

## 2026-11-08 — Dataset and baseline clarifications

- Recorded the project clarification that the 562-graph dataset came with the original code and differs from the paper's reported dataset; documented unavailable paper settings and the local comparison approach (`protocol.md`, `README.md`). Updated `TODO.md` to reflect the completed single-seed BFSDC run and remaining independent runs.
- Reviewed the evaluation script and random-state initialization, correcting the protocol's description of the runner's disabled shuffle branch. The full generation random-state path remains to be audited; no experiments were run.

## 2026-11-06 — Apple Silicon training and benchmarks

- Adapted device handling for MPS, replaced direct `torch-scatter` calls on the training path with PyG scatter, and added Mac dependencies and an MPS smoke configuration (`higen_runner.py`, `utils/arg_helper.py`, `utils/encoder/signnet_pos_encoder.py`, `utils/layer/gatedgcn_layer.py`, `requirements-macos.txt`, `configs/higen_smoke_mps.yaml`). Documented setup in `README.md`.
- Verified one-epoch synthetic training and checkpoint saving on MPS and CPU; later installed the Mac dependencies in the existing `.venv` and verified training imports. Checkpoint reload, generation and CUDA regression were not verified in this chat.
- Added `scripts/benchmark_devices.py` to compare synchronized CPU and MPS training steps. Three short ENZYMES benchmark repeats gave median mean step times of 0.358 s on CPU and 0.429 s on MPS. Later partial training logs showed about 19.8 s per CPU epoch versus 120.9 s per MPS epoch over epochs 2–6; the runs shared an output directory and are not a controlled full-run comparison.
- Assessed the ENZYMES ordering study against the paper and repository. Fixed random-ordering ablations, held-out NLL evaluation and full paper reproduction were not implemented or verified in this chat.

## 2026-11-08 — Repository continuity instructions

- Added `AGENTS.md` and this log to make substantive changes and their verification easier to trace across chats. No code was changed for this entry.


## 2026-11-08 — Checkpoint-selection evidence

- Reviewed the paper's available text and the original evaluation code for checkpoint selection. Updated `protocol.md` to distinguish the local single-checkpoint rule from the original wrapper's per-metric validation selection and test-minimum summaries; the paper's actual selection procedure remains unverified. The original ENZYMES configuration names epoch 1000, which does not establish the published procedure.
- Verification was a read-only review of the PDF text, configuration, training loop and evaluation code. No experiments were run.

## 2026-11-08 — ENZYMES reproduction setup and run

- Added a separate paper-oriented configuration, seeded disjoint split preparation, checkpoint evaluation workflow and usage instructions (`configs/higen_Enz_paper.yaml`, `scripts/prepare_enzyme_split.py`, `scripts/evaluate_checkpoints.py`, `README.md`). The goal was to improve comparison with the paper while preserving the earlier run.
- Verified split IDs were disjoint (360 train, 89 validation, 113 test) and ran a one-checkpoint workflow check. The supplied ENZYMES file contained 562 graphs; the reason for the difference from 600 was not established.
- The new run completed 1,000 epochs with final training loss 0.19223. Among epochs 400, 600, 800 and 1,000, evaluation over three generation seeds selected epoch 800 on validation; test MMD averages were 0.03088 degree, 0.04335 clustering, 0.03002 orbit and 0.03313 spectral (`results/enzyme_paper_completed/results.json`).
- The paper's exact split and generation settings were not verified; the explicit `NumEdges_None` setting was used to enable generation. The selection rule is a local comparison procedure, not a confirmed reproduction of the author's procedure.

## 2026-11-08 — Experiment protocol and evaluation audit

- Documented the provisional ENZYMES baseline, split, checkpoint selection, evaluation settings and reproducibility limitations in `protocol.md`.
- Added local checkpoint evaluation and audit scripts under `scripts/`. They use the repository's structural MMD functions, check loaded split IDs and generation counts, record metric settings and ORCA failures, and can compare an evaluation with a prior audit.
- Audited the selected epoch 800 baseline in `results/enzyme_paper_completed_audit.json`: each of three saved generation seeds contained 112 nonempty graphs; no ORCA failures were observed, and recalculated validation and test scores matched the recorded values within floating-point precision. A fresh seed-1234 evaluation and three focused audit tests passed.
- Limitations: split checks do not establish which data an existing checkpoint trained on, or exclude duplicate content under different IDs. The local checkpoint-selection rule is not established as the paper's original procedure. Review `protocol.md` and the current implementation before comparing future ablations.

## 2026-11-19 — Resumed community-block study

- Completed matched BFSDC and block comparisons using completed models and restarted unfinished models; report: `reports/2026-11-19-community-block-community_block_study_20261117-invocation_0001.md`. Source, cache, checkpoint and evaluation audits are in `/Users/mike/Documents/USI/3rd_semester/GDL/GDL-HiGen/exp/community_block_study_20261117/resume_history/invocation_0001/state.json` and the recorded run directories. One ordering seed and exploratory generator limitations remain.

## 2026-11-20 — Global-order matched study

- Completed and evaluated three fixed-hierarchy global-order models against matched BFSDC references; see `reports/2026-11-20-global-ordering-global_ordering_study_20261117.md` and per-run audits. Generation and independent-model variability are reported separately; one permutation seed and exploratory generator limitations remain.

## 2026-11-20 — Partial-ordering sensitivity preparation and endpoint analysis

- Defined nested 0%, 25%, 50%, 75% and 100% fixed-hierarchy all-level permutations. Built the three intermediate caches and added the preflight, per-model restart launcher and paired MMD plotting workflow in `experiments/partial_ordering/`. Updated `protocol.md` and section 6 of `TODO_NEXT.md`.
- Verified both archived endpoint orders and graph/hierarchy invariants for 562 graphs at each strength. A second preparation reproduced the intermediate permutation manifests byte-for-byte. Independent audits found matching 360/89/113 split IDs, 562 same-ID topology matches per arm and zero cross-split matches. Each intermediate cache passed a short CPU loader, forward/backward, checkpoint reload and generation diagnostic. Nine prepare-only records, study preflight, three focused tests, three global-order regression tests and 32 repository tests passed.
- Plotted the completed endpoints from six archived evaluations in `results/partial_ordering_endpoints_20261120/` and documented paired model and generation variation in `reports/2026-11-20-partial-ordering-endpoints.md`. The archived arms used different macOS versions. Intermediate full training, MMD evaluation and the five-point curve are pending user-controlled launch. The full-run launcher and plotting workflow were checked with preflight and plotting fixtures, with no new full study or MMD rescoring.

## 2026-11-22 — Completed partial-ordering sensitivity analysis

- Audited the nine user-run intermediate models and six archived endpoints. Added `reports/2026-11-22-partial-ordering-curve.md` and the paired plot and statistics under `results/partial_ordering_curve_20261122/`. Updated section 6 of `TODO_NEXT.md`. The 50% nominal arm (32.08% moved) had the lowest mean test MMD for all four metrics, with gains across all three matched training seeds. The observed curves were non-monotonic.
- Checked 60 checkpoint hashes, 15 source archives with runtime configuration and loader receipts, 180 saved-sample paths and 225 audit entries. Recomputed selected epochs and paired statistics from stored scores and inspected the rendered plot. The 25% seed-1235 interruption was recovered by a fresh attempt. No new training, generation or MMD rescoring was run. One ordering draw, three training seeds, the exploratory generator and different macOS versions for BFSDC and the reordered arms limit interpretation.

## 2026-11-22 — Matched GRAN comparison plan

- Added a HiGen–GRAN comparison gate before augmentation in `TODO_NEXT.md` and documented the planned controls and estimand in `protocol.md`. The plan shares effective node sequences, split and scoring across models and tests the size of matched MMD shifts from each model's BFSDC reference across training and permutation seeds.
- Checked the plan against the archived ENZYMES protocol and the authors' GRAN paper and implementation page. Documentation only. GRAN loader integration, smoke tests, training and evaluation remain pending.

## 2026-11-22 — Matched GRAN workflow and CPU diagnostics

- Pinned the authors' GRAN code at `fc9c04a3f002c55acf892f864c03c6040947bc6b` with the original license and added an isolated CPU adapter, shared ENZYMES inputs, evaluation, retry launcher and paired analysis under `experiments/gran_comparison/`. Fixed ordering seeds, evaluation rules and the sensitivity decision threshold in `protocol.md`.
- Prepared BFSDC and ordering seeds 6578–6580. Verified 562 graph IDs and leaf adjacencies per arm, matching split IDs, no cross-split isomorphs and changed supervised targets in both loaders for each perturbation. Each model completed a one-epoch, checkpoint-reload, three-sample CPU diagnostic with validation/test scoring and zero ORCA failures. Two focused regression tests, three global-order regression tests and 24-model preflight passed. See `reports/2026-11-22-gran-comparison-diagnostics.md` and the updated section 7 of `TODO_NEXT.md`. The full user-controlled study and its results analysis remain pending.

## 2026-11-22 — Full-matrix GRAN analysis check

- Verified the analysis CLI and report generation against a temporary 24-model fixture with known effects, synthetic training and evaluation receipts, and the prepared split and order manifests. Updated `reports/2026-11-22-gran-comparison-diagnostics.md`. The full user-controlled study directory has not been created, so comparative results remain pending.

## 2026-11-22 — Reuse HiGen BFSDC in the matched GRAN study

- Updated Task 7 instructions and the launcher to reuse the three verified HiGen BFSDC models and all 36 archived generation batches. The platform difference is recorded and does not gate archive reuse. Shared conversion and scoring still apply to the saved generations. The other 21 models train as planned.
- Verified the 12 candidate checkpoint hashes against the original training and evaluation bindings, froze the 36 sample hashes, and scored one real archived batch of 112 graphs through the shared evaluator without generation. Rebuilt the short smoke artifacts and ran the restart and reuse regression tests. The new output directory preserves the interrupted earlier attempt. No long job was launched.

## 2026-11-24 — Three-layer GRAN results and seven-layer follow-up

- Analyzed all 24 matched HiGen and three-layer GRAN cells in `reports/2026-11-24-gran-comparison-3layer.md` and `results/gran_comparison_3layer_20261124/`. Absolute MMD shifts were larger on average for HiGen across all metrics, while the predeclared descriptive-bootstrap rule was inconclusive for each metric. Signed shifts and model-versus-generation variation are reported separately.
- Verified the frozen source archive, 96 candidate checkpoints, 288 sample files and 360 evaluation audit rows with zero ORCA failures. Reused HiGen BFSDC models and samples as recorded. No full training, generation or rescoring was started in this task.
- Prepared a separate seven-layer, width-128 GRAN workflow under `experiments/gran_7layer/`, preserving the completed three-layer study. One-epoch CPU training, checkpoint reload, three-sample validation/test scoring and preflight passed. Updated `protocol.md` and `TODO_NEXT.md`. Twelve full GRAN runs and their comparison with existing HiGen evaluations remain user-controlled. The paper's full ordering procedure and other settings are not established as identical.

## 2026-11-25 — Seven-layer GRAN comparison analysis

- Analyzed 12 completed seven-layer GRAN models against the 12 saved HiGen evaluations, and compared their mean MMD shifts with the earlier three-layer GRAN results. Added `reports/2026-11-25-gran-comparison-7layer.md` and `results/gran_comparison_7layer_20261125/comparison.json`, and updated section 7 of `TODO_NEXT.md`. Under the predeclared rule, orbit favored lower GRAN sensitivity by a narrow margin, while degree, clustering and spectral remained inconclusive. Signed changes, independently trained model variability and generation variability are reported separately.
- Verified the source archives, 96 candidate checkpoint hashes, 288 sample hashes, validation selection and 360 evaluation audit entries, with zero recorded ORCA failures. Recomputed paired differences and checked that both depth comparisons use identical HiGen records. No training, generation or MMD rescoring ran. Three seeds in each dimension, generator differences, the reused HiGen baseline and differences from the paper's ordering procedure limit inference.

## 2026-11-25 — Ordering-claim discrepancy investigation

- Added `reports/2026-11-25-ordering-claim-discrepancy.md`, `results/ordering_discrepancy_20261125.json` and a reproducible read-only calculation in `experiments/analyze_ordering_discrepancy.py`. Investigated signed versus absolute MMD changes, dependence on training seed, node orders, connectivity, graph sizes, generator cleanup, data, selection and ambiguities in the paper. Updated current progress in `TODO.md` and linked the investigation from `TODO_NEXT.md`.
- Recomputed graph-level summaries on 8,064 saved selected-checkpoint graphs across 24 trained models and three generation seeds each, plus zero-earlier-neighbor counts on all 360 training graphs for four orderings. Visually checked Tables 9 and 12 in the paper and independently verified paired statistics. No training, generation or MMD rescoring was run. Observed differences do not establish causes; prior generation-budget traces used other checkpoints and the legacy split.

## 2026-11-25 — GRAN DFS baseline preparation

- Added a separate DFS baseline and user-controlled launcher under `experiments/gran_dfs/`, with post-run comparison in `experiments/analyze_gran_dfs.py`. It reuses the same split, seven-layer architecture and existing GRAN/HiGen results, with three independent DFS training seeds. Updated `protocol.md` and `TODO_NEXT.md` to label the follow-up exploratory.
- Verified weighted graph adjacency and membership for all 562 inputs, checked each DFS traversal against the vendored author loader's degree-rooted DFS, and confirmed changed ordered adjacency on 560 graphs. A one-epoch CPU training, target, checkpoint reload, generation and MMD smoke passed. Full-study preflight verified the prior source, checkpoints and evaluations. Three full training/evaluation runs and the resulting comparison remain user-controlled. The existing permuted orders are not established as the paper's random ordering.

## 2026-11-25 — GRAN DFS baseline analysis

- Analyzed the three completed seven-layer GRAN DFS models against the existing fixed-hierarchy ordering runs and HiGen references. Added `reports/2026-11-25-gran-dfs-comparison.md` and `results/gran_dfs_comparison_20261125/comparison.json`, and marked the DFS follow-up complete in `TODO_NEXT.md`. Under the original 0.005 threshold, all four metrics are inconclusive with the DFS baseline. This baseline change was chosen after reviewing earlier results and is exploratory.
- Verified 12 checkpoint hashes, 36 generated sample hashes, validation checkpoint selection and 45 DFS audit entries with zero ORCA failures. Seed 1236 restarted after an interrupted attempt. Corrected the analysis script's baseline-record alias and verified the JSON retains distinct DFS and prior BFSDC records. No training, generation or MMD rescoring ran during this analysis; the existing permuted orders do not establish the paper's random-order procedure.
