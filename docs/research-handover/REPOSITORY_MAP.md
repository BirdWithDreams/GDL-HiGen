# Repository map and canonical entry points

Organization here means **navigation**, not physical restructuring. No original
source, directory or historical file is moved, renamed or deleted. Paths below
are repository-relative; links resolve from this handover directory.

## Status labels

- **Current/canonical:** the completed corrected main protocol/results.
- **Historical/exploratory:** earlier executed/prepared protocols, not interchangeable
  with the current method.
- **Supporting diagnostic:** tests/audits/verification evidence, not a new headline result.
- **Generated artifact:** data, learned states, samples or derived reports/tables.
- **Proposed future work:** documentation only; no corresponding implementation implied.

## Original and shared implementation

| Path | Role / provenance boundary | Status |
|---|---|---|
| [model_higen.py](../../model_higen.py) | Original multilevel model/internal/bipartite predictors, plus documented local smoke/trace fixes | Shared implementation used by current and historic paths |
| [higen_runner.py](../../higen_runner.py), [main.py](../../main.py) | Original epoch-oriented execution with local dataset/compatibility additions | Historical entry point; does not implicitly activate corrected main context |
| [utils/gnn_model.py](../../utils/gnn_model.py), [utils/nn.py](../../utils/nn.py) | Existing GNN/embedding/network building blocks | Shared model implementation |
| [utils/encoder/](../../utils/encoder/) | Existing SignNet/RWSE/cycle encodings | Shared structural features |
| [utils/graph_helper.py](../../utils/graph_helper.py) | HG/Data2/partition representation, root constructor and training-statistic PMFs | Shared implementation |
| [utils/higen_data.py](../../utils/higen_data.py) | Autoregressive target assembly, PE features, PyG collation/device transfer | Shared implementation |
| [utils/loss.py](../../utils/loss.py) | Legacy NLLs and mode/best-of-many samplers | Historical likelihood default and unchanged current decoder sampling source |
| [utils/dataset/graph_corsening.py](../../utils/dataset/graph_corsening.py) | Original spelling retained; seeded SC0 cluster search/weighted contraction | Current shared hierarchy construction |
| [utils/dataset/graph_reorder.py](../../utils/dataset/graph_reorder.py) | BFSDC and other ordering policies | Shared baseline ordering; not a teammate ablation result |

## Dataset contributions and configurations

| Path | Role | Status |
|---|---|---|
| [watts_strogatz.py](../../utils/dataset/watts_strogatz.py) | WS generation, splits, fingerprints and hierarchical loading | Current source adapter; old cohorts also retained |
| [barabasi_albert.py](../../utils/dataset/barabasi_albert.py) | BA generator/loader | Current source adapter |
| [imdb_binary.py](../../utils/dataset/imdb_binary.py) | Original TU structure-only selection/loading and hierarchy variant routing | Current source adapter |
| [synthetic_cache.py](../../utils/dataset/synthetic_cache.py) | Shared configuration/source-version cache policy | Current infrastructure |
| [dataset_preprocessing.py](../../utils/dataset/dataset_preprocessing.py) | Loader dispatch, NetworkX/HG preprocessing | Shared with documented research changes |
| [configs/main_v1/](../../configs/main_v1/) | Exact18 final configs and matrix | Current/canonical |
| [configs/protocol/](../../configs/protocol/) | Width64 engineering, numerical controls, LR PhaseA/B/final-LR configs | Historical/supporting development; not one interchangeable protocol |
| [configs/ws_multiseed/](../../configs/ws_multiseed/), [ba_multiseed/](../../configs/ba_multiseed/), [imdb_binary/](../../configs/imdb_binary/) | Historical width16 source/model configs; current wrappers reuse their baseline fields | Historical and source-policy dependencies |
| [configs/imdb_hierarchy_sensitivity/](../../configs/imdb_hierarchy_sensitivity/) | Offset7001 and C/D hybrid configurations | Historical interventions; B source cache reused by current protocol |
| [configs/ws_preliminary/](../../configs/ws_preliminary/), `configs/higen_ws_*.yaml` | Early30-source runs | Historical |
| [configs/higen_smoke.yaml](../../configs/higen_smoke.yaml) | Teammate's handcrafted smoke config | Supporting diagnostic; not SC0 data preparation |
| [higen_Enz.yaml](../../configs/higen_Enz.yaml), [higen_SBM.yaml](../../configs/higen_SBM.yaml), [higen_Ego2.yaml](../../configs/higen_Ego2.yaml) | Released benchmark configuration references | Original model-setting context, not this study's scientific configs |

## Current runners, numerical and evaluation tools

| Path | Purpose | Status |
|---|---|---|
| [run_main_v1.sh](../../scripts/run_main_v1.sh) | Sequential training/cohort calibration, logs, fail-fast and resume | Current/canonical for training/calibration |
| [main_research_v1.py](../../scripts/main_research_v1.py) | Frozen contract, full-state train orchestration, journaled generation/evaluation | Current core; direct generation has archived root integer boundary defect |
| [run_main_generation_compat_v1.sh](../../scripts/run_main_generation_compat_v1.sh) | Corrected generation/output evaluation batch wrapper | Current/canonical generation/evaluation entry |
| [main_generation_compat_v1.py](../../scripts/main_generation_compat_v1.py) | Scoped integer→tensor root mass adapter; guarded historical recovery | Current compatibility layer; no new scientific decoder |
| [protocol_training.py](../../scripts/protocol_training.py) | CPU fixed-step engine, resolver, sampler and checkpoint identity | Current supporting core, explicit width64/CPU |
| [protocol_numerics.py](../../scripts/protocol_numerics.py) | Opt-in stable masked likelihood/fail-fast boundary | Current numerical correction |
| [protocol_bn_calibration.py](../../scripts/protocol_bn_calibration.py), [protocol_calibrated.py](../../scripts/protocol_calibrated.py) | Train-only inference BN and corrected training wrapper | Current policy |
| [protocol_metrics.py](../../scripts/protocol_metrics.py) | PSD MMD/W1/basic and weighted validity/diversity, train-only baselines | Current evaluation definitions |
| [main_calibration_v1.py](../../scripts/main_calibration_v1.py) | Shared baseline artifacts and real-real sample routing | Current calibration orchestration |
| [phase_b_records.py](../../scripts/phase_b_records.py) | Community-size/budget records on saved graphs | Supporting observation reused by main |
| [analyze_main_v1.py](../../scripts/analyze_main_v1.py) | Saved-record means/SD and paired changes; no models | Current summary tool |
| [structural_metrics.py](../../utils/structural_metrics.py), [graph_diversity.py](../../utils/graph_diversity.py), [hub_metrics.py](../../utils/hub_metrics.py) | Binary projection, hierarchy consistency and descriptive topology/hub checks | Current/supporting; old histogram kernel also preserved |

## Historical execution and diagnostics

- [prepare_ws.py](../../scripts/prepare_ws.py), [prepare_ws_multiseed.py](../../scripts/prepare_ws_multiseed.py),
  [prepare_ba.py](../../scripts/prepare_ba.py), [prepare_imdb.py](../../scripts/prepare_imdb.py):
  cache/preprocessing writers. They are not harmless report readers.
- `run_ws_preliminary.py`, `run_ws_multiseed.py`, `run_ba_multiseed.py`,
  `run_imdb_multiseed.py`, `run_imdb_hierarchy_sensitivity.py`,
  `run_imdb_hierarchy_swap.py` under [scripts/](../../scripts/): historical science
  runners. Do not rerun them over archived outputs to “refresh” documentation.
- [extended_training.py](../../scripts/extended_training.py): completed historical
  narrow-model convergence/early-stopping study. Its outputs are under reports,
  not just exp. Its mode/validation/kernel differ from current main.
- [lr_pilot_phase_a.py](../../scripts/lr_pilot_phase_a.py),
  [development_phase_b.py](../../scripts/development_phase_b.py),
  [final_lr_comparison.py](../../scripts/final_lr_comparison.py): completed pilot
  orchestration and schedule-lineage contracts. PhaseA's horizon helper is still
  imported by the current runner, so “historical” does not mean safe to delete.
- [protocol_stable.py](../../scripts/protocol_stable.py): corrected-likelihood,
  stored-BN control; supporting evidence, not the final inference policy.
- Analysis/report tools named `analyze_*`, `report_*`, `summarize_*`, `verify_*`
  may be read-only with respect to graphs but write their own historical report
  directory; inspect each interface before reuse. Names alone do not guarantee safety.

## Tests: inspect scope before running

Tests are preserved under [scripts/](../../scripts/), including
`test_protocol_infrastructure.py`, `test_protocol_numerics.py`,
`test_protocol_bn_calibration.py`, `test_main_research_v1.py`,
`test_main_generation_compat_v1.py`, dataset integration tests and pilot tests.
Archived logs document what passed. Some integration tests run real bounded
optimizer updates or checkpoint forwards; **no suite was executed for this
strict documentation task**. Do not describe all tests as metadata-only.

## Reports in evidence order

1. [macOS smoke](../../reports/macos-smoke-2026-11-13/REPORT.md).
2. [WS integration](../../reports/ws-integration-2026-11-13/REPORT.md),
   [preliminary](../../reports/ws-preliminary-2026-11-13/REPORT.md),
   [multi-seed](../../reports/ws-multiseed-2026-11-13/REPORT.md).
3. [BA](../../reports/ba-multiseed-2026-11-13/REPORT.md),
   [IMDB](../../reports/imdb-binary/REPORT.md).
4. [hierarchy statistics](../../reports/hierarchy-analysis/REPORT.md),
   [ring symmetry](../../reports/hierarchy-sensitivity/REPORT.md),
   [IMDB offsets](../../reports/imdb-hierarchy-sensitivity/REPORT.md).
5. [triangle mechanisms](../../reports/imdb-hierarchy-mechanism/REPORT.md),
   [C/D swaps](../../reports/imdb-hierarchy-swap/REPORT.md),
   [tensor audit](../../reports/imdb-tensor-audit/REPORT.md).
6. [extended study](../../reports/extended-training/README.md), its completion JSON,
   `aggregate.json`, `per-seed.csv` and available-checkpoint manifests.
7. [evaluation audit](../../reports/evaluation-audit/REPORT.md),
   [protocol engineering](../../reports/protocol-engineering/README.md),
   [validation diagnosis](../../reports/validation-spike-diagnostic/REPORT.md),
   [numerical correction](../../reports/numerical-stability-v2/REPORT.md).
8. [PhaseA](../../reports/lr-pilot-phase-a/analysis-01/REPORT.md),
   [PhaseB](../../reports/development-phase-b/analysis-01/REPORT.md),
   [final LR decision](../../reports/final-lr-comparison/final-decision/REPORT.md).
9. [main protocol](../../reports/main-experiments-v1/README.md),
   [root type recovery](../../reports/main-experiments-v1/root-type-recovery/REPORT.md),
   [canonical final analysis](../../reports/main-experiments-v1/final-analysis/FINAL_REPORT.md).

The older [LaTeX personal reference](../../reports/final-research-report/README.md)
consolidates historical research before the final corrected main stage. It is
valuable context, not a substitute for current final-analysis results. Likewise
`EXPERIMENT_LOG.md` is a dated chronology, not a live declaration that its first
width16/kernel section is the current baseline.

## Navigation improvements and optional migration plan

No files are classified “delete now.” Overlapping old controls, multiple report
summaries, preliminary configs and analysis-01 versus final-analysis are discoverability
issues, but they preserve decisions and provenance. Mark them historical or canonical
in navigation rather than moving them. Root README gains only a clearly bounded
handover entry; original/team documentation remains.

If a team later wants physical restructuring: first freeze/hash a complete archive;
map import dependencies and all identity/code/cache/manifest paths; design a new
content-based relative path schema and versioned loader with explicit old→new
mapping; test read-only artifact equivalence and resume in separate scratch copies;
then decide a migration/release in review. Symlinks, moving folders or rewriting
JSON paths alone do not establish identity equivalence. This is a proposal only;
implementation, committed restructuring and scientific reruns need team agreement.
