# Artifact and transfer manifest

Snapshot date2026-11-26. Counts/sizes are filesystem bytes at documentation start,
not compressed-archive estimates. Full per-prefix counts are in
[artifact-inventory.json](artifact-inventory.json); source hashes/status in
[source-file-manifest.json](source-file-manifest.json); pre-existing file hashes in
[preservation-before.json](preservation-before.json). No file is moved by this manifest.

## Tracked, untracked and ignored are different

- HEAD `464a34600b12fd1bfd87f9ebcfdeb7d99d9d6c83` supplies the original/shared
  repository and Andrii's committed environment/smoke changes.
- Modified tracked files existed before this handover: `.gitignore`, `README.md`,
  `higen_runner.py`, `main.py`, `model_higen.py`,
  `utils/dataset/dataset_preprocessing.py`, `utils/dataset/graph_corsening.py`,
  `utils/vis_helper.py`. They require a reviewed source overlay/patch; HEAD alone
  is not the research implementation.
- Research `scripts/`, new config groups, adapters, `EXPERIMENT_LOG.md`, requirements
  and `reports/` are largely untracked. A patch alone omits them. Git-untracked
  does not mean scientifically optional or safe to delete.
- `exp/` and custom `data/ws/`, `data/ba/`, `data/imdb/` are ignored. A Git clone
  does not transfer checkpoints, samples or custom source/hierarchy caches.
- `reports/` contains actual extended-training checkpoints/samples, not only text.
  Review sizes and license restrictions before deciding a release; do not blindly
  add every report artifact to Git. No commit/push is authorized by this task.

## Transfer tiers

| Tier | Include | Purpose / caveat |
|---|---|---|
| T0 — read/review | Entire `docs/research-handover/` including figures/HTML | Self-contained narrative, tables and copied figures; source links need the repository/report tier |
| T1 — source and scholarly evidence | Reviewed current source overlay, configs, requirement pins, `EXPERIMENT_LOG.md`, relevant historical/final reports | Necessary beyond HEAD. Select report files if excluding binary training artifacts; retain full file inventory and documented omissions |
| T2 — saved metric reproduction | Main matrix,18 run identity/completion/history files,54 sampling/community/completion/provenance files,72 metrics, shared calibration result records | Re-summarize without neural forwards/training. Metrics alone do not independently prove graph/checkpoint integrity |
| T3 — full main integrity/generation reuse | Entire `exp/main-research-v1/` plus six pinned source/hierarchy caches and original source overlay/reports | Verifies54 checkpoints/3240 journals/weighted exports/BN state. Paths/environment still require relocation engineering before resuming models |
| T4 — complete historical archive | Historical `exp/`, data caches, extended-training run directories and diagnostics | Required for every historical hypothesis/trajectory audit; keep identities and relative names intact |

IMDB raw and derived-graph terms are unresolved in the source audit. Obtain an
appropriate permitted transfer route; do not assume raw graph redistribution is
covered by the code license. Original provenance embeds the old workspace path.
Retain its original bytes; do not “sanitize” a frozen identity in place to hide
those paths. New portable instructions use only relative paths/placeholders.

## Main source/hierarchy caches

| Cohort | Cache ID | SC0 offset | Path | Count/splits |
|---|---|---|---|---|
| ws120_n30_k4_p000 | e60ed6fa4d05819b | 2718 | data/ws/ws120_n30_k4_p000/e60ed6fa4d05819b | 120;84/12/24 |
| ws120_n30_k4_p010 | 7ce784da8f42f988 | 2718 | data/ws/ws120_n30_k4_p010/7ce784da8f42f988 | 120;84/12/24 |
| ws120_n30_k4_p100 | ee84fa57670cc469 | 2718 | data/ws/ws120_n30_k4_p100/ee84fa57670cc469 | 120;84/12/24 |
| ba120_n30_m2 | 3124433ea041b3e0 | 2718 | data/ba/ba120_n30_m2/3124433ea041b3e0 | 120;84/12/24 |
| imdb_binary120 | 156e72e4b6362d89 | 2718 | data/imdb/cache/imdb_binary120/156e72e4b6362d89 | 120;84/12/24 |
| imdb_binary120 | ef7be498dd55f128 | 7001 | data/imdb/cache/imdb_binary120/ef7be498dd55f128 | 120;84/12/24 |

Each contains raw graphs, a manifest, source properties and archived per-source HGs.
The model-specific split subdirectories contain one BFSDC ordering per item.
All18 model seeds within their condition share the same pinned cache. IMDB B uses
A's separate validation cache; shared topology references must not be replaced.

## Main run files (all18 identities are listed in the research report)

| Pattern within `exp/main-research-v1/<condition>/seed<seed>/` | Role | Transfer priority |
|---|---|---|
| `identity.json`, `protocol.json`, `resolved-config.json`, `initialization.json` | Frozen settings/fitting/source/code/env/parameter evidence | T2/T3 |
| `history.csv`, `completion.json`, `numerics-through-*.json` | All15000 steps,60 validation checks, segment diagnostic metadata | T2/T3 |
| `checkpoints/step_00005000.pt`, `step_00010000.pt`, `step_00015000.pt` | Designated full model/Adam/scheduler/RNG/sampler states | T3 |
| `checkpoints/latest.pt`, `final.pt` | Durable recovery/final aliases, not extra independent models | T3 |
| `generation-compatibility-v1.json` | Root-type adapter/source hash and scope | T2/T3 |
| `generation-step-*/sampling-start.pt` | Saved root list and post-root RNG before draws | T3 |
| `generation-step-*/sample-000.pt` … `sample-059.pt` | Every generated weighted hierarchy and RNG-after state | T3; never discard failed-validity samples |
| `generation-step-*/generated.pickle.xz` | Exported list of60 coarse/leaf NetworkX graph pairs | T3 |
| `sampling.json`, `provenance.json`, `generation-complete.json` | Seed/root/continuous-RNG/checkpoint/export chains | T2/T3 |
| `inference-bn-buffers.pt` | Derived train-only inference BN buffers, separate from trained state | T3 |
| `community-diagnostics.json`, `completion-diagnostics.json` | Sizes/budgets/available completion flags, including observability gaps | T2/T3 |
| `validation-evaluation/metrics.json` |12 validation refs; allthree checkpoints | T2/T3 |
| `test-final-evaluation/metrics.json` |24 test refs;15k only, same saved graph set | T2/T3 |
| `community-references.json` | Train/common-development hierarchy summaries | T2/T3 |

`calibration/<cohort>/` contains three baseline RNG seeds, two60-graph methods per
seed, reference-specific results and six real-real records. IMDB A/B share one
calibration cohort. Baseline graph files are part of T3; their score/provenance JSON
belongs in T2. `logs/` preserves terminal invocations and exit-status TSVs.

The reviewed failure is preserved in WS0/1101/5k's
`reviewed-root-type-failure-v1/`. The IMDB B52202 interruption failure is archived
at its run root. Their presence records reviewed history; they are not unreviewed
failures to delete. Final metrics retain all45 hierarchy-invalid outputs.

## Measured storage by important prefix

| Prefix | Files | MiB | Status |
|---|---|---|---|
| exp/main-research-v1 | 4269 | 2163.1 | Current canonical generated artifacts |
| exp/protocol-engineering | 228 | 1051.0 | Generated artifact / historical |
| reports/main-experiments-v1 | 82 | 55.3 | Generated artifact / historical |
| reports/extended-training | 1023 | 662.8 | Generated artifact / historical |
| reports/validation-spike-diagnostic | 54 | 65.5 | Generated artifact / historical |
| data/ws | 918 | 25.9 | Generated artifact / historical |
| data/ba | 258 | 8.0 | Generated artifact / historical |
| data/imdb | 993 | 29.2 | Generated artifact / historical |

The main run directory is about2.11GiB, not an18-model source-code payload. The
older narrow-model checkpoints are smaller but still material. Totals exclude the
virtual environment and Git object database. Source fingerprints allow a teammate
to see which dependencies were actually transferred.

## Canonical research outputs

[Final analysis](../../reports/main-experiments-v1/final-analysis/) contains
`FINAL_REPORT.md`, `EXECUTIVE_SUMMARY.md`, `PRESENTATION_SUMMARY.md`,
`REPRODUCIBILITY.md`,11 PNG/PDF pairs, complete per-seed/aggregate/paired CSVs,
source/graph/community tables and JSON verification/input hashes. Preserve this
directory. `analysis-01/` is a previous saved-record summary, not the comprehensive
final narrative. The older LaTeX `reports/final-research-report/` is historical.

All figure copies in this handover are report-related derivatives of already
existing results. `hierarchy-pipeline.svg` and `hierarchy-swaps.svg` are new
explanatory diagrams only. Neither creates or changes a scientific graph sample.

## Sharing without changing Git history

Prefer a reviewed source/document bundle and separate artifact tiers. Do not send
credentials, virtual environments, Git internals, private editor state or unrelated
files. Ensure dataset permissions before graph transfer. No external message/upload
is performed here.

**WD: original repository root; optional future packaging commands create archives
outside the repository. They do not commit/push or run science. Not executed here.**

```bash
export PACKAGE_DIR="$(dirname "$PWD")/higen-handover-package"
mkdir -p "$PACKAGE_DIR"
tar --exclude='__pycache__' --exclude='*.pyc' -czf "$PACKAGE_DIR/source-overlay.tgz"   README.md .gitignore main.py model_higen.py higen_runner.py scripts configs utils   requirements-macos-smoke.txt EXPERIMENT_LOG.md docs/research-handover
```

This overlay includes the current shared source, so review ownership and contents
with teammates. The receiving clone must already have the original committed
repository. Report evidence is separate: choose the T1 report set deliberately;
archiving all `reports/` also includes its historical learned artifacts.

**WD: original repository root; optional future main-artifact transfer after terms
review. Creates archive only; no relocation/identity rewrite. Not executed here.**

```bash
tar -czf "$PACKAGE_DIR/main-artifacts.tgz" exp/main-research-v1 data/ws data/ba data/imdb
```

The data prefixes include old caches as well as pinned main caches; use the six
explicit paths above for a narrower permitted transfer. Deliver the checked
manifests and explain any omitted tier. Teammates can open the standalone HTML
before unpacking any heavyweight or license-sensitive graph archive.
