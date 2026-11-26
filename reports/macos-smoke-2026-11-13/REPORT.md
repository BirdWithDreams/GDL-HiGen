# Apple Silicon HiGen smoke experiment — 2026-11-13

## Outcome and scope

Completed the existing `configs/higen_smoke.yaml` CPU experiment and generation
of three hierarchical graphs from its epoch-one checkpoint. The final generation
command exits successfully, including visualization and model-summary export.
This establishes execution and structural validity, not generation quality.

Starting branch: `new-datasets`, tracking `origin/new-datasets`; starting working
tree clean. Starting commit: `464a346` (Fix Windows CUDA environment and add
verified HiGen smoke config). No commits or pushes were made.

The experiment uses three hand-constructed two-level examples, all for training,
one epoch, batch size two, zero workers, seed 1234, and the original model options.
It performs two optimizer steps. It does not exercise raw dataset parsing or
spectral coarsening and has no validation/test reference set.

## Environment

- macOS 26.3, ARM64; native `.venv`, CPython 3.10.22.
- Default system Python was 3.14.4 and lacked the training dependencies.
- PyTorch 2.8.0, torch-geometric 2.6.1, torch-scatter 2.1.2, NumPy 1.26.4,
  SciPy 1.15.3, NetworkX 3.4.2, Matplotlib 3.10.9.
- `torch.version.cuda is None`; execution explicitly uses CPU, with AMP disabled.
- Built torch-scatter locally with Apple Clang, two build jobs, no CUDA.
  pyemd 1.0.0 also built successfully during installation.
- Full installed package snapshot: [environment.txt](environment.txt).
- GraphGPS, torch-sparse, pyg-lib, and Lightning were not required by the tested
  smoke path. They are not installed. Neither is DGL; full evaluation is untested.

The standalone `requirements-macos-smoke.txt` avoids changing the shared Windows/
CUDA dependency configuration. Use `uv --no-config pip` rather than `uv sync` for
this environment. The upstream [PyG installation guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html)
describes optional extensions and source builds; HiGen directly requires
torch-scatter on the path exercised here.

## Commands executed

From the repository root:

```bash
git status --short --branch
uv python install 3.10
uv venv --python 3.10 .venv
uv --no-config pip install --python .venv/bin/python 'torch==2.8.0' 'torch-geometric==2.6.1' 'numpy==1.26.4' 'scipy==1.15.3' 'networkx==3.4.2' 'matplotlib==3.10.9' 'pyemd==1.0.0' easydict igraph scikit-learn performer-pytorch yacs python-louvain pyyaml tensorboardx tqdm 'setuptools<81'
MAX_JOBS=2 uv --no-config pip install --python .venv/bin/python --no-build-isolation 'torch-scatter==2.1.2'
MPLBACKEND=Agg .venv/bin/python -B main.py -c configs/higen_smoke.yaml --gpu -1
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/higen-matplotlib .venv/bin/python -B main.py -c exp/smoke/simple/-/config.yaml --gpu -1 --test --model_name 1 --tag macos-generation
.venv/bin/python -B scripts/validate_smoke.py exp/smoke/simple/- > reports/macos-smoke-2026-11-13/validation.json
uv --no-config pip freeze --python .venv/bin/python > reports/macos-smoke-2026-11-13/environment.txt
git diff --check
```

The first training attempt ran before the scatter build finished and failed at
the missing import. Restarting after installation succeeded. Generation was
rerun after each fix below; there was no additional training or hyperparameter
search. The successful checkpoint was trained before the generation-only fixes.
The README provides the equivalent pinned installation command.

## Measured results

| Measurement | Result |
|---|---:|
| Step 1 NLL | 1.3586498498916626 |
| Step 2 NLL | 1.4495593309402466 |
| Mean step NLL (logged epoch loss) | 1.4041045904159546 |
| Train / validation / test examples | 3 / 0 / 0 |
| Trainable initialized parameters reported at generation | 212,733 |

The epoch mean is the runner's unweighted mean of the two batch losses, not an
independently computed per-graph likelihood. See [train.log](train.log).

| Generated sample | Coarse nodes | Leaf nodes | Leaf edges | Leaf weight sum | Maximum leaf weight |
|---|---:|---:|---:|---:|---:|
| 0 | 4 | 8 | 8 | 9 | 2 |
| 1 | 4 | 7 | 10 | 13 | 4 |
| 2 | 4 | 7 | 9 | 16 | 6 |

All three pass the validator: exactly two levels; nonempty undirected NetworkX
graphs; contiguous node identifiers; finite symmetric adjacency; finite positive
integer edge weights; no leaf self-loops; connected leaves; community membership
covers each leaf exactly once and agrees with leaf attributes; aggregated leaf
edge weights exactly equal coarse weights, including zero internal budgets.
See [validation.json](validation.json) and [generation.log](generation.log).

Some leaf weights exceed one under the unchanged `mix_multinomial` configuration.
These are valid weighted outputs; they are not binary graphs. No binarization,
edge deletion, retraining, or heuristic completion setting was used to conceal
this behavior. Generated node/edge counts are model outputs, not evidence of
exactly matching sampled root node statistics.

Local artifacts (ignored by Git):

- Checkpoint: `exp/smoke/simple/-/model_snapshot_0000001.pth`.
- Saved configuration: `exp/smoke/simple/-/config.yaml`.
- Loss history: `exp/smoke/simple/-/train_stats.p`.
- Graphs: `exp/smoke/simple/-/gen_graphs_epoch_0000001.pickle.xz`.
  Format: list of three samples, each a list of coarse/leaf NetworkX graphs.
- Six PNGs: `exp/smoke/simple/-/model_snapshot_0000001_gen_graphs_epoch_0000001_*.png`.
- Model summary: `exp/smoke/simple/-/model_summary.sum`.

## Changelog and experimental implications

| Category | File / change | Reason and implications |
|---|---|---|
| Environment | New `requirements-macos-smoke.txt` | Pins native CPU smoke dependencies; CUDA settings and shared lockfile remain unchanged. Different library versions/platform from the original paper must be reported in later comparisons. |
| Implementation bug | `model_higen.py`: absent bipartite completion string defaults to `''`, rather than `None` | Fixes membership-test `TypeError` for `gen_completion: NumEdges`. Enables the already-existing default sampling branch; adds no completion heuristic, parameters, or training changes. |
| Implementation bug affecting generated results | `model_higen.py`: finish zero-budget, loop-free connected multinomial communities as singletons | Previously they progressed into a negative-budget step, retaining hypothetical edges. All three initially generated leaves contained two forbidden self-loops. Fix retains only real empty partition edges; bipartite generation can connect the singleton. Scoped to connected multinomial partition generation. This changes affected outputs and must be included when reporting results; it enforces the configured constraint rather than postprocessing samples. |
| Implementation cleanup | `model_higen.py`: guard final augmented-attribute deletion | Completed singletons already discard those temporary attributes; cleanup must tolerate their absence. |
| Compatibility / visualization | `utils/vis_helper.py`: remove two `font_size` arguments from node drawing | NetworkX does not accept these arguments; generation otherwise saved graphs then crashed during plotting. No graph or model changes. |
| Reproducibility | New `scripts/validate_smoke.py`, report, versions, logs; README instructions | Independent output checks and repeatable native CPU setup. Validation reads trusted local pickle artifacts and does not modify graphs. |

Failure evidence: [initial completion-string error](generation-initial-failure.log)
and [visualization error](generation-plot-failure.log). The generation fixes were
described before implementation. No architecture, likelihood, loss, optimizer,
ordering, sampling mode, or smoke YAML settings were altered.

## Remaining problems and limits

- This is a tiny execution test, not a dataset benchmark or quality evaluation.
  The synthetic loader bypasses coarsening entirely. Larger runs were not started.
- Weighted leaves need an explicit, agreed evaluation convention before comparing
  against unweighted datasets. Switching distributions or binarizing samples
  would affect scientific results and was not done here.
- The runner redirects `save_dir` to `train.resume_dir` during construction when
  using the checkpoint's saved config, before test mode clears `is_resume`.
  Thus final graphs/plots are in the training directory despite the generation
  tag; nested tag directories contain test configs/logs. No path fix was needed
  for this experiment. Reruns overwrite the epoch's generated outputs.
- Nonfatal warnings remain: GraphGym suggests Lightning; old list-based tensor
  indexing is deprecated for PyTorch 2.9; `meshgrid` lacks an explicit indexing
  argument. PyTorch is pinned to 2.8.0 here.
- Initial Matplotlib/font caches were unwritable in the sandbox. Generation used
  a writable `MPLCONFIGDIR` and completed all plots; README uses a virtualenv-local
  cache for subsequent runs.
- Known dataset/evaluation concerns from inspection remain outside this smoke
  test: overlapping train/dev slices; stale hierarchy-cache reuse; Louvain is not
  implemented for fresh coarsening; evaluation CLI argument/metric-key issues;
  DGL required by the evaluation import path. No full metric run was attempted.
- Exact cross-platform numerical or stochastic reproducibility is not established.
