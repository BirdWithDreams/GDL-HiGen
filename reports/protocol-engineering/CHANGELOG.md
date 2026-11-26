# Step A changes and experimental implications

## New infrastructure

- `scripts/protocol_training.py`: versioned, configurable successor to the historical extended runner. Explicit pinned caches, Option A assertions, exact optimizer-update budgets, independent RNG streams, saved permutation/cursor, atomic durable state, resume identity checks and lock-protected metadata. Reuses existing HiGen model/data/loss code and historical atomic checkpoint helpers without editing them.
- Training logs include LR, gradient norms, step/validation time and numerical failures. Clipping is optional and disabled by default. Constant and update-based warmup/cosine schedules are available; no final scientific schedule was selected. Validation cannot stop a fixed-budget run.
- Initialization uses a zero-update, training-only evaluation-mode shape pass. Counts and hashes distinguish constructor-initialized, materialized and still-lazy parameters. Matched IMDB A/B initialization hashes are tested, not assumed.
- `configs/protocol/width64_*.yaml`: six new source-pinned engineering configs. IMDB A/B share development representations. Input projection remains training-maximum based; no universal padding dimension was silently introduced.

## New evaluation methodology

- `scripts/protocol_metrics.py`: PSD Laplacian-TV MMD with bandwidth 1 and 100 clustering bins, explicit validation/test routing, scalar W1 diagnostics, binary topology and weighted hierarchy validity, BLISS diversity and optional training-only ER/degree-switch baselines.
- Historical Gaussian squared-TV scores remain under separate field names. Old metric functions and historical recorded outputs are unchanged.
- Existing-artifact provenance binds sample/checkpoint/run/cache/sampling hashes, seed, fitting source IDs and generator-order root tuples. Reference and baseline source IDs and parameters are recorded. There is no HiGen-generation CLI in this implementation.
- Random-switch baselines retain zero-switch outcomes and do not claim uniform mixing. Histogram metrics remain marginal summaries, and test findings remain exploratory; PSD does not resolve those scientific limitations.

## Correctness fixes within NEW code

- In-memory graph copies prevent NetworkX cached read views from altering supplied objects during evaluation.
- Source manifest metadata is authoritative when a base YAML has a different cached coarsening offset; effective resolved settings reflect the pinned cache.
- Root provenance explicitly uses `[levels, nodes, mass, directed_edges]`, matching generation, rather than the different internal PMF tuple order.
- Resume recovers missing final/designated aliases after an interrupted atomic-write sequence, and documents rollback to the last durable update after abrupt interruption.
- Metadata writes occur under the run lock. Numerical failures are phase-labeled and preserve previous durable state.
- Sampling provenance checks continuity and explicit reset counts; identical consecutive RNG states are permitted when a deterministic decoder path consumes no RNG.

## Scope and preservation

- `scripts/test_protocol_infrastructure.py` supplies bounded unit/integration tests and writes only new test records. The real-model fixture makes six optimizer updates per suite execution; the paired IMDB test only materializes models. No scientific training/generation/evaluation was launched, and the 100-update smoke was not executed.
- Added this directory's documentation and a short appended root README navigation section; pre-existing root README changes were retained.
- Historical configs, models, checkpoints, caches, reports, evaluation implementations, runner and model architecture/decoder files remain unchanged. The existing audit's 1,126 input hashes are checked.
- New RNG streams, shape initialization and fixed-step scheduling define a new experimental protocol, not a claim of historical trajectory equivalence. A future width-only claim needs both widths run under this same infrastructure.
- Existing optional-Lightning and PyTorch deprecation warnings are documented, not patched in historical modules. CPU/zero-worker execution is the supported scope.
- No commit, push or final scientific hyperparameter decision was made.
