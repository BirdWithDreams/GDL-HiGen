# Practical reproduction and transfer guide

## 1. Choose the reproduction level first

| Level | What you can do | Necessary inputs | Verified portability |
|---|---|---|---|
| Read scientific findings | Open this handover/standalone HTML and figures | `docs/research-handover/` | Relative/copied figures; HTML embeds figures, no model environment needed |
| Re-summarize saved results | Read final/secondary JSON, recompute run mean/SD and paired deltas, plot saved metrics | Current source overlay, main matrix, main metrics/history/sampling/community records | `scripts.analyze_main_v1` reconstructs run paths relative to its repo root; does not load models |
| Audit exact archived chains | Check original code/cache/checkpoint/journal hashes | Full archived source, data, reports and experiment files | Historical audit scripts contain absolute metadata paths; relocation needs review |
| Re-run generation/training | Execute exact frozen runner | Full CPU environment, caches, identities, checkpoints or fresh run namespace | Verified on original CPU workspace; not a drop-in fresh-location/GPU procedure |
| Extend on GPU | New hardware-specific versioned engineering | Agreed migration plan and preflight | Not implemented or tested; see GPU guide |

**Do not rerun old report builders in place.** Some overwrite their historical output
folder or instantiate training through a convenience entry point. Inspect a script's
CLI and write scope before invoking it. No commands below were executed as part of
the documentation task unless explicitly labeled as documentation verification.

## 2. Branch, revision and source handoff

Observed branch: `new-datasets`. Observed HEAD and local tracking revision:
`464a34600b12fd1bfd87f9ebcfdeb7d99d9d6c83` (Andrii's existing Windows/CUDA setup commit).
Upstream original history includes `7a3b6dc` (preprocessing). The current research
is largely **uncommitted**, so that revision is a base, not the research release.
The snapshot is described by [source-file-manifest.json](source-file-manifest.json)
and [working-tree-baseline.json](working-tree-baseline.json). Do not imply the
remote branch already contains these research changes.

Every command in this guide states its working directory (WD) and write scope.
Use `$REPO_ROOT` for the clone and `$SCRATCH` for a new, separate reproduction area.
They are portable variables; no original personal directory is required here.

**WD: parent of intended clone; creates clone and local variables.**

```bash
git clone --branch new-datasets https://github.com/BirdWithDreams/GDL-HiGen.git GDL-HiGen
cd GDL-HiGen
export REPO_ROOT="$PWD"
export SCRATCH="$(dirname "$REPO_ROOT")/higen-review-scratch"
git rev-parse HEAD
git status --short
```

Compare the revision above and receive a reviewed **working-tree source overlay**
from the author before proceeding. It must include modified tracked files AND
untracked `scripts/`, research configs, dataset adapters, reports and requirements.
Applying an overlay changes the clone's working tree; do so in a dedicated review
clone, not over teammates' unsaved work. Verify the source hashes before experiments.
`git diff` alone is insufficient: it does not include the untracked research files.
Do not blanket-add `reports/`: it contains about663MiB of historical training artifacts.

## 3. Data and external artifact transfer

See [ARTIFACT_MANIFEST.md](ARTIFACT_MANIFEST.md) for exact paths, sizes and tiers.
`.gitignore` excludes all `exp/` plus custom `data/ws/`, `data/ba/`, `data/imdb/`.
These are not supplied by the branch clone. Copy directories with their relative
names intact; **never edit an old manifest/checkpoint to rewrite its identity**.

For saved-metric review, the matrix plus per-run `identity.json`, completion/history,
generation metadata/community diagnostics and validation/final metrics suffice.
For independent artifact integrity and graph illustrations, also transfer weighted
`.pickle.xz`, sample journals, BN buffers, checkpoints and source/hierarchy caches.
For the complete research journey, include historical report directories and their
referenced artifact tiers. The manifest marks these as separate from the lightweight
handover. Do not transfer `.venv` across architectures.

IMDB original/derived graph redistribution terms remain unresolved in the archived
source audit. Confirm the permitted transfer route. If raw transfer is unavailable,
the existing structure-only adapter can download the original benchmark, but a new
machine/library version may produce a different preprocessing cache. Rebuilding
is **not** claimed to recover the exact archived hierarchy identity.

## 4. Python environment and dependencies

Recorded CPU environment: native Apple Silicon, CPython3.10.22, torch2.8.0,
PyG2.6.1, torch-scatter2.1.2, NumPy1.26.4, SciPy1.15.3, NetworkX3.4.2,
scikit-learn1.7.2, igraph1.0.0, matplotlib3.10.9. Additional pinned native-CPU
requirements are in `requirements-macos-smoke.txt`; all installed distribution
versions at handover are in [environment-packages.json](environment-packages.json).
This is a recorded package inventory, not a cross-platform lock guarantee.

`pyproject.toml`/`uv.lock` retain the teammate's CUDA12.9 sources. Do not apply
`uv sync` indiscriminately on macOS. The native CPU procedure deliberately bypasses
that configuration. Linux/GPU wheels are a separate migration decision.

**WD: `$REPO_ROOT`; creates `.venv` and installs CPU packages. Requires uv and, on
macOS, compiler/Xcode Command Line Tools for a source scatter build. Not executed here.**

```bash
uv python install 3.10.22
uv venv --python 3.10.22 .venv
uv --no-config pip install --python .venv/bin/python -r requirements-macos-smoke.txt
MAX_JOBS=2 uv --no-config pip install --python .venv/bin/python \
  --no-build-isolation 'torch-scatter==2.1.2'
```

The first two `uv` commands may create tool-managed Python state outside the clone.
The exact macOS build was tested historically; source compilation/wheel availability
on another OS is not certified. Full original optional GGM/DGL/ORCA benchmark
metrics have dependencies beyond the structural main pipeline.

**WD: `$REPO_ROOT`; read-only import/version checks (no models or graph generation).**

```bash
.venv/bin/python -B -c 'import torch,torch_geometric,torch_scatter; print(torch.__version__,torch_geometric.__version__,torch_scatter.__version__,torch.version.cuda)'
.venv/bin/python -B -m scripts.main_research_v1 jobs
.venv/bin/python -B -m scripts.main_research_v1 status
```

For metadata-only table review without the full neural environment, the saved-record
analyzer needs Python and matplotlib/NumPy; importing `scripts.analyze_main_v1` does
not construct a model or import the neural runner.

## 5. Dataset preparation: interfaces, not an overwrite recommendation

The canonical route is transferring the archived caches in the artifact manifest.
If a team agrees to a **new isolated reproduction**, the following existing CLI
interfaces are available. They can create raw graphs, cache manifests/hierarchies,
and preprocessing metadata; source hashes/library versions enter new cache IDs.
Run only in a separate reproduction clone or after configuring a new cache namespace.
A main protocol YAML is a wrapper config; dataset preparation takes its historical
base YAML, not `configs/main_v1/*.yaml` directly.

**WD: separate reproduction clone root; creates cache/preprocessing artifacts.
Not executed here and not used to replace archived caches.**

```bash
.venv/bin/python -B -m scripts.prepare_ws \
  --config configs/ws_multiseed/higen_ws_p000_seed1101.yaml --limit 2
.venv/bin/python -B -m scripts.prepare_ba \
  --config configs/ba_multiseed/higen_ba_seed41101.yaml --limit 2
.venv/bin/python -B -m scripts.prepare_imdb \
  --config configs/imdb_binary/higen_imdb_seed51101.yaml --limit 2
```

`--limit 2` bounds hierarchies, not necessarily raw-cohort creation. No `--rebuild`
is recommended for an archive. `scripts.prepare_ws_multiseed` can prepare all three
WS conditions but also writes historical report paths; it is not a safe generic
fresh-analysis entry point. See its source before any future reuse. New library
spectral results may differ despite the same nominal seed.

## 6. Frozen command reference and portability blocker

**All18 main training runs already completed. Do not retrain to read their results.**
The recorded matrix is `configs/main_v1/matrix.json` (18 configs alongside it).
Per-run outputs are `exp/main-research-v1/<condition>/seed<seed>/`.
Main checkpoints: `checkpoints/step_00005000.pt`, `step_00010000.pt`,
`step_00015000.pt`, `latest.pt`, `final.pt`. Generation sets are
`generation-step-00005000/`, etc., each60 saved original weighted samples.

The following are the **actual supported archived commands**. They operate on the
original frozen identity; a fresh clone at another path/environment will normally
fail the identity seal. They are not a promise of cross-machine resume. A team must
first design a versioned path/environment relocation layer or a new isolated run
identity, test it, and retain lineage to original artifact hashes. No such code is
implemented by this documentation task. Do not delete the seal or weaken checks.

**WD: `$REPO_ROOT` in a compatible, verified original identity; creates/continues
scientific run artifacts. Reference only—not executed here.**

```bash
# Already completed; do not run merely to inspect results.
bash scripts/run_main_v1.sh train --resume

# If generation is genuinely missing, the compatibility script is required.
bash scripts/run_main_generation_compat_v1.sh generate-validation --resume
bash scripts/run_main_generation_compat_v1.sh evaluate-validation --resume
bash scripts/run_main_v1.sh calibrate-validation --resume

# Terminal15k only; reuses saved graphs, no extra HiGen sampling.
bash scripts/run_main_generation_compat_v1.sh evaluate-final --resume
bash scripts/run_main_v1.sh calibrate-final --resume
```

On macOS one may prefix a long-running command with `caffeinate -i`; it prevents
idle sleep, not power loss. On a server use the team's job scheduler/session policy.
The commands deliberately do not chain training into generation/evaluation.
Append a matrix job such as `ws0-seed1101` to training/generation/evaluation batch
actions to limit scope. Do not pass individual jobs to cohort-shared calibration.

### Exact resumption and failure recovery

Press Ctrl-C once, wait for a durable boundary save and process exit, then shut down.
Normal resume restores Adam/schedule/RNG/target sampler and exact step. A sudden kill
may repeat up to250 updates after the last durable latest snapshot. Completed runs
are skipped under `--resume`; unstarted jobs begin fresh. Changed identities,
nonempty unjournaled directories or recorded failures block automatic retry.

A failure record is **not a file to delete automatically**. Inspect stack/phase,
preserve the original bytes and provenance, and distinguish logging failure from
numerical or partial-generation failure. IMDB B52202's historical BrokenPipe record
was archived after its3113-step checkpoint was verified; the resumed history reaches15k.
That reviewed action is not authorization to ignore future failures.

The already-corrected root integer error is recorded under
`generation-step-00005000/reviewed-root-type-failure-v1/` for WS0/1101. Do not rerun
its one-time recovery command now: its preconditions no longer hold after successful
generation. Current generation must use the compatibility wrapper, not the original
broken entry point. Partial successful/invalid graphs are never replaced or filtered.

## 7. Reproduce summaries without retraining

**WD: `$REPO_ROOT`; creates a NEW saved-record analysis directory; no models, new
HiGen graphs, baseline generation or metric evaluation. Works with relocated
relative-layout result records after source-overlay/data availability checks.**

```bash
MPLBACKEND=Agg MPLCONFIGDIR="$SCRATCH/mpl-cache" \
.venv/bin/python -u -B -m scripts.analyze_main_v1 \
  --output reports/main-experiments-v1/teammate-review-01
```

Choose a new output name if it exists. This script reads saved metric JSON and
reports mean/sampleSD(ddof1), paired IMDB deltas, community/budget diagnostics,
missing/failure status and baseline records. It does not repair missing outputs.
It assumes the main matrix's relative folder layout; use the complete saved-record
transfer tier. It does not authenticate every underlying checkpoint/journal itself.

For pure table/narrative rebuild from existing derived data:

**WD: `$REPO_ROOT`; creates scratch copies/output Markdown only, preserving original
final-analysis. Does not require the original absolute cache paths.**

```bash
mkdir -p "$SCRATCH/final-analysis"
cp reports/main-experiments-v1/final-analysis/report.py \
   reports/main-experiments-v1/final-analysis/analysis-data.json \
   "$SCRATCH/final-analysis/"
.venv/bin/python -B "$SCRATCH/final-analysis/report.py"
```

The original final-analysis `analyze.py`, `figures.py` and `verify_outputs.py` are
archived full-audit/plotting tools, but some read absolute paths inside identities
or require fixed repository-relative placement. Their exact original commands are
in the archived reproduction notes. Do not run them in-place or claim they are
relocation-ready. This handover's copied figures/embedded HTML are the portable
visual reference; plotting scalar CSV/JSON in a new folder is possible without
training after a teammate reviews the reader's output/path assumptions.

## 8. Expected outputs and common errors

| Symptom | Meaning / action |
|---|---|
| Clone has no `scripts/main_research_v1.py` | Research overlay is missing, not a Python import bug |
| Missing pinned cache / FileNotFoundError with old absolute root | Transfer incomplete or relocation not supported; do not regenerate/replace silently |
| Frozen identity mismatch | Path, code, environment or config differs; investigate/new versioned lineage rather than bypass |
| Missing `requirements.txt` from the original README example | This tree has `requirement.txt` and the separate pinned CPU file; use the documented environment path, do not rename historical files |
| GraphGym optional lightning warning | Historically nonfatal for this pipeline; not the root-type failure |
| `'int' object has no attribute 'long'` | Original generation journal/root boundary; use documented compatibility wrapper, preserving any failure first |
| Missing `generation-complete.json` | Set not committed complete; evaluation must wait; never invent missing samples |
| `failure.json` or `failures.jsonl` blocks resume | Deliberate safety; diagnose and retain record before any specific recovery |
| Output directory exists | Choose a new report directory; do not overwrite historic analysis |
| GPU flag ignored/rejected | Current frozen runner is CPU-only by explicit calls; original `main.py --gpu` is a different path |

A complete main study has18 complete training receipts,54 sets×60 graphs,54 validation
metrics and18 final-test metrics. Secondary outputs are diagnostics, not a reason to
select a test winner. Original weighted graphs, all invalid outputs and inference
BN buffers must stay available for inspection. Read final `verification.json` and
`output-quality.json`; documentation portability does not turn prior-exposed tests
into new confirmatory data.
