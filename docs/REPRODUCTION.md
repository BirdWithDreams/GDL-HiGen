# Enzyme and SBM reproduction

**Audit update:** The configurations and runs described below are exploratory
and do not fully match the paper. In particular, the later Enzyme HiGen-m run
corrected only its activation and learning rate; it still differs in other
settings. Read [paper configuration audit](../artifacts/audit/PAPER_CONFIGURATION_AUDIT.md) before any new reproduction run.
The separate `paper_candidate_*` configurations are not ready to launch until
their preprocessing and remaining ambiguities are resolved.

Run from the repository root using the locked Windows environment (`uv sync --locked`).
The four `configs/reproduce_*` files preserve the supplied dataset-specific
settings and set output directories, Windows worker count, and visualization.
The Bernoulli-leaf variant uses `mix_multinomial+PartBern`; the multinomial
variant uses `mix_multinomial`. These are candidate mappings of the paper's
two variants; the precise published checkpoint/hyperparameters are not verified.

## Inputs and protocol

The local raw files and archives match the Git objects at the local author
commit `7a3b6dcc94d8492f40073abda65bbfa1d21d3e87`; the current upstream head
has not been compared because Git network access failed. The upstream data
directory lists the same filenames. `ENZYMES.pkl` contains 562 graphs (10-125
nodes), while `sbm_200.pt` contains 200 (44-187 nodes); the paper says 587
Enzyme graphs and gives SBM maximum 180. Resolve this discrepancy before
claiming exact reproduction. The supplied archives contain precomputed splits:
Enzyme train/dev/test 449/112/113; SBM 160/40/40. All 112 Enzyme and all 40
SBM validation cache files are byte-identical to a training cache file; no
test cache file is byte-identical to a training file. Byte comparison alone
does not exclude graph-level duplicates. Validation is therefore not independent.
The actual paper's checkpoint-selection procedure is not established.

Extract `enzyme.zip` and `SBM.zip` under `data/` without overwriting existing
files. Precomputed split directories must exist under `data/enzyme/` and
`data/SBM/`; the reproduction configs load them and do not recompute them.
The local versions use PyTorch 2.8 rather than the authors' stated 1.13.1.
We disable memory-efficient SDPA because its backward generated NaNs on the
SBM smoke batch. This change and the newer libraries may affect results.

ORCA is needed for orbit metrics. On this machine it was built from the included
source using the Visual Studio x64 developer command prompt:

```bat
cl /nologo /O2 /EHsc utils\orca\orca.cpp /Fe:utils\orca\orca.exe /Fo:utils\orca\orca.obj
```

Alternatively set `HIGEN_ORCA` to a compatible ORCA executable. Structural
metrics do not require DGL. Use only trusted pickle and checkpoint inputs.

## Train, generate, evaluate

Each command below runs one variant; change the config and paths for the other
three. The default Enzyme and SBM runs are 1000 and 5000 epochs respectively;
measure runtime and memory first. The seed is 1234. Existing output directories
can be overwritten; use a unique `--tag` or copy the config and change
`exp_dir` for independent runs. Do not use AMP for the validated setup.

```powershell
.\.venv\Scripts\python.exe main.py -c configs/reproduce_enzyme_higen.yaml
.\.venv\Scripts\python.exe main.py -c configs/reproduce_enzyme_higen.yaml --draw_training
.\.venv\Scripts\python.exe main.py -c configs/reproduce_enzyme_higen.yaml -t --model_name 1000
.\.venv\Scripts\python.exe -m utils.evaluate_metrics -d enzyme -e - --exp_subdir - --base-dir exp/reproduction/higen --data-dir data --start_epoch 1000 --end_epoch 1000 --step 1
```

The generated graphs go in `exp/reproduction/higen/enzyme/-/-/`, with
reference graphs under `data/DEV_TEST/enzyme/`. Evaluation defaults to the
paper's Enzyme structural metrics with the EMD setting. For SBM, replace
`enzyme` with `SBM`, use the corresponding config, and select an existing
checkpoint (the default last epoch is 5000); evaluation then uses TV-based
degree, clustering, orbit and spectral metrics. For HiGen-m use the
`higen_m` config and `--base-dir exp/reproduction/higen_m`. Do not select an
epoch using test metrics. The evaluator reports test metrics paired with the
best validation epoch separately for each metric, so these can be different
models; predefine a single selection rule if a single model is required.

To compare multiple checkpoints, generate each with `-t --model_name EPOCH`,
then evaluate a matching `--start_epoch`, `--end_epoch` and `--step`. Keep
the output config, Git diff, raw data hashes, device details and all metrics.

## W&B monitoring

Install the optional SDK with `uv pip install wandb==0.23.1` in the active
HiGen environment. Set `WANDB_MODE=offline` for local recording or
`WANDB_MODE=online` after authenticating the job user on the machine that runs
HiGen. Set `WANDB_ENTITY` for a team project and `WANDB_PROJECT` to choose a
project. The default project is `higen-reproducibility`. Set `WANDB_RUN_GROUP`
to the same label for related training and evaluation jobs.

The existing training command logs epoch-average NLL, the next learning rate,
and epoch time. The standalone metric evaluator logs validation and test MMD
under separate names. Each invocation has a separate run by default, including
resumed training segments. W&B is disabled when `WANDB_MODE` is unset. Run
files are stored under each command's output directory. Keep API keys in the
SDK credential store and out of configs, shell arguments, and experiment logs.

## Small pipeline check

After extracting the archives, run `python prepare_reproduction_smoke.py`.
The `configs/repro_smoke_*.yaml` configurations use four train and two each
dev/test cached graphs, one epoch and two generated samples. They are for
software verification only, not comparisons with the paper. Follow the same
train/export/generate/evaluate sequence with `--base-dir exp/repro_smoke` and
`--data-dir data/repro_smoke`. The smoke outputs are disposable and ignored by
Git. Checkpoint and cache files from previous runs are not automatically cleared.
