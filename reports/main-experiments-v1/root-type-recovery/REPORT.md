# Main generation root-type recovery — 2026-11-24

The first WS0 seed1101 / step5000 generation attempt failed before decoder
invocation with `AttributeError: 'int' object has no attribute 'long'`. Zero
generated samples were committed. Calibration had completed; `sampling-start.pt`
already preserves the 60 root requests and full RNG state after root sampling.

## Demonstrated cause

The main wrapper converts sampled root statistics to Python integers for its
durable journal. It then passes the saved integer edge mass to
`HG.make_root_graph`, whose unchanged implementation explicitly invokes
`sum_leafedges.long()`. Development wrappers passed the original scalar tensors.
This is a newly introduced orchestration/type-conversion bug, not a trained-model
failure, bad checkpoint or decoder policy. The prior mocked orchestration tests
did not exercise the real root constructor and therefore missed it.

The later `Failed sample retained` error is a deliberate retry guard. Evaluation's
missing `generation-complete.json` is a downstream consequence, not a separate
scientific evaluation defect. The optional GraphGym/lightning warning is unrelated.

## Isolated correction and provenance

Added `scripts/main_generation_compat_v1.py`, which delegates to the original
frozen main runner. During generation only, it restores an integer root edge mass
to a scalar `torch.long` at the root-constructor boundary, then invokes that same
original constructor and decoder. The scoped adapter is restored even on exception.
It supports generation/evaluation/status only; it cannot launch training.

Training configurations, original runner/utility code, manifest, source graphs,
checkpoints and training identities are unchanged. The frozen identity checks are
still called; none are disabled, rewritten or bypassed. Additional adapter/code
hashes and the explicitly documented compatibility change are saved separately
in each run's `generation-compatibility-v1.json` when manually launched.

The reviewed original failure is moved intact to
`exp/main-research-v1/ws0/seed1101/generation-step-00005000/reviewed-root-type-failure-v1/failure.json`.
Adjacent `recovery.json` records the original failure SHA, unchanged sampling
journal SHA and checkpoint/identity binding. Recovery is allowed only for this
exact error with zero committed samples and no other returned/partial graphs.
The saved root requests and RNG state are retained, so resuming neither redraws
roots nor replaces any generated sample. Other generation failures remain blocked.

## Verification and execution boundary

Two isolated regression tests passed (see `tests.log`):

1. Reproduce the error with the **real** root constructor; compare every root
   attribute against the original tensor-input path under the adapter, including
   tensor dtype, keyword/positional calls and unchanged Torch RNG.
2. Confirm exception-safe restoration of the original classmethod.

Shell syntax validation passed for the new generation batch wrapper.
No model was loaded/constructed/forwarded by this correction task, no training,
HiGen generation, calibration forward or scientific evaluation was launched.
The full decoder remains for the user's manual execution; the tests establish
the constructor correction, not successful completion of all future samples.

## Manual commands

Use the new compatibility batch script for generation (the old generation command
still has the demonstrated integer-input defect). It retains the same matrix,
seeds, 60 samples/checkpoint, logging, fail-fast and resume behavior:

```bash
caffeinate -i bash scripts/run_main_generation_compat_v1.sh generate-validation --resume

# Only after generation completes:
caffeinate -i bash scripts/run_main_generation_compat_v1.sh evaluate-validation --resume

# Frozen final reporting later, using existing terminal-checkpoint samples:
caffeinate -i bash scripts/run_main_generation_compat_v1.sh evaluate-final --resume
```

Calibration and saved-record analysis commands in the original README are
unchanged. Do not rerun training, delete sample journals, or remove future
failure records without diagnosis. Every incomplete/hierarchy-invalid returned
sample is still retained. No commit or push was made.
