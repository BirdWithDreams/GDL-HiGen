# Step A: width-64 engineering infrastructure

This is a versioned successor to the extended-training workflow. Historical scripts, models, configurations, outputs and checkpoints are unchanged. In particular, `scripts/extended_training.py` stays byte-identical so historical source-code fingerprints and resume contracts remain valid. New execution uses `scripts.protocol_training` and writes only below `exp/protocol-engineering/`.

**Execution boundary:** only unit/bounded integration tests were run. The actual-model fixture compares two three-update trajectories on four archived training sources, with two development sources. Each suite execution makes six real HiGen optimizer updates; an additional IMDB initialization test makes no optimizer updates. There were no full training runs, HiGen-generated samples, scientific evaluations, or 100-update smoke runs. Random graphs used in metric/baseline tests are small fixtures, not scientific baseline batches.

## Configuration and model contract

New configs are in `configs/protocol/`: `width64_ws0.yaml`, `width64_ws01.yaml`, `width64_ws1.yaml`, `width64_ba.yaml`, `width64_imdb_a.yaml`, `width64_imdb_b.yaml`.

They pin an existing source cache and historical base YAML, then explicitly set Option A: embedding/community/GPS widths 64, community depth 2 with one propagation per layer, GPS depth 8, standard Transformer with four heads, six mixtures and unchanged multinomial likelihood. GRAN attention remains width 128; SignNet/context networks remain width 64. GPS attention dropout remains 0.5, GPS other dropout 0, BatchNorm enabled and LayerNorm disabled. PE/SE, ordering, decoder, connectivity constraints, completion behavior and edge-feature width remain baseline settings. Resolved values are checked before model construction.

All default configs retain batch size 2, Adam LR 0.0005 and weight decay 0. **Constant LR, no clipping and 100 updates are engineering examples, not the chosen scientific schedule/budget.** No architecture, probability, decoder or SC0 code was edited.

`input_width: train_max` retains the historical training-only input-width rule: 30 for synthetic cohorts and 55 for IMDB. Consequently initialized counts differ by 1,600 parameters. To require exactly equal projection capacity across families, explicitly choose the same sufficient `input_width` integer in new configs before any run; this is not enabled automatically. Match checks enforce equal width within matched-cohort studies.

IMDB A and B use their original distinct training caches but the **same A development cache**. This removes the previous difference in validation representations. It does not make teacher-forced validation NLL representation-neutral; scientific fixed-step comparisons do not select models using it.

The runner never calls a dataset generator or cache preparer. Source IDs, disjoint splits, train/dev cache paths and checksums, coarsening policy, root-fitting sources and training-only hierarchy statistics are recorded in `identity.json`. Root joint statistics and community-size PMFs are fitted from training HGs only. Test files are checksummed for provenance, never used to fit training/generation statistics.

## Fixed-step semantics and resume

- `max_updates` is an exact optimizer-update budget, including partial epochs. No validation-based stopper is constructed.
- A private Torch generator controls source shuffling. The full current permutation, epoch and next-source cursor are checkpointed. HigenData's NumPy target-sampling state and global Python/NumPy/Torch RNG states are also saved.
- Training uses zero workers and explicit indexed collation. It does not reconstruct a DataLoader iterator or consume skipped batches on resume.
- Fresh models receive an evaluation-mode, no-gradient **training-only shape-initialization batch** before optimization. This materializes active lazy parameters without BatchNorm running-stat updates. Constructor and materialized counts/hashes are recorded separately. Initialization targets use fixed seed 8000001.
- Model initialization uses `seed`; training randomness, source order and target sampling have separate derived seeds `seed+1000000`, `seed+2000000`, `seed+3000000`. Validation uses fixed seed 9000001, independent of training seed. These controls intentionally define a new trajectory, not a historical bitwise reproduction.
- Validation snapshots/restores model state, module modes, dataset RNG and global RNG. It rejects attempts to initialize an unused lazy layer before that layer is materialized. If such a case appears on a future cohort, expand initialization coverage using training graphs; do not let validation initialize model weights.
- Checkpoints contain model, Adam, schedule, all RNGs, sampler position, full step history, identity and parameter inventories. Named checkpoint steps are preserved. `latest.pt` is updated at the configured interval, at designated steps, on graceful interruption and at the exact budget. `final.pt` and `completion.json` record completion/interruption.
- Abrupt interruption resumes from the **last durable step**; subsequent uncommitted updates are replayed deterministically, not claimed to have survived. Uncommitted CSV rows are rolled back with an event record. Graceful SIGINT/SIGTERM checkpoints at an update boundary. Missing final/designated aliases after a write interruption are restored from `latest.pt` without another optimizer update.
- Resume refuses changed config, budget, schedule, code, cache or environment identity. To extend a planned staged run, choose its full ceiling initially and interrupt/resume it; a completed 100-update identity cannot silently become a 2,100-update experiment.

`history.csv` records update number, source indices, epoch/cursor, train loss, development loss, applied LR, gradient norm before/after optional clipping, update time and validation time. `failures.jsonl` records numerical exceptions and their phase. Finite checks cover loss, gradients/norms, validation and post-update parameters. Invalid updates never replace a prior durable state.

## Commands

Read-only resolution and matched-contract checks:

```sh
.venv/bin/python -B -m scripts.protocol_training inspect --config configs/protocol/width64_ws0.yaml
.venv/bin/python -B -m scripts.protocol_training check-match --configs configs/protocol/width64_imdb_a.yaml configs/protocol/width64_imdb_b.yaml
```

For cross-family checks, append `--different-cohorts`; architecture, hierarchy policy, sampling exposure, optimizer/schedule and evaluation settings must still agree. This intentionally permits different source cohorts and training-derived size statistics. Same-cohort checks additionally require identical source IDs/splits/raw graphs, root fitting and development representations.

**Exact 100-update engineering command — documented but NOT executed:**

```sh
caffeinate -i .venv/bin/python -u -B -m scripts.protocol_training train \
  --config configs/protocol/width64_ws0.yaml \
  --run-dir exp/protocol-engineering/ws0-width64-smoke100 \
  --updates 100 --validation-every 25 --checkpoint-steps 25 50 75 100
```

It uses all 84 training and 12 development sources and stops at update 100, inside the third epoch. Resume with the identical command plus `--resume`. Use a new run directory for another seed/configuration. No generation or structural evaluation is launched by training.

Schedules and clipping are explicit YAML controls. To try the alternative in a **new** config/run, for example:

```yaml
training:
  # Other required fields unchanged.
  schedule:
    name: warmup_cosine
    warmup_updates: 10
    min_lr_ratio: 0.1
  gradient_clip_norm: null   # Off. A positive threshold is an explicit opt-in.
```

For update k (one-indexed), warmup uses `base_lr*k/warmup_updates`. Subsequent cosine progress is `(k-warmup_updates)/(max_updates-warmup_updates)` and reaches the configured minimum ratio at the final update. Constant LR remains constant. These examples do not automatically choose a final scientific schedule or clipping threshold.

## PSD evaluation and provenance

The new primary kernel is **Laplacian total variation**, `exp(-TV(p,q)/tau)` with predefined `tau=1.0`. It is a product Laplacian-L1 kernel and is PSD. Per-graph normalized degree histograms and 100-bin [0,1] clustering histograms are retained; the biased V-statistic includes diagonals. Values are not clipped (floating tolerance 1e-12).

Historical `exp(-TV²/2)` scores are computed only under separate `historical_gaussian_squared_tv_mmd2_*` keys; historical result files are not rewritten. Other outputs include node-count W1 and absolute mean difference, density/degree/clustering/triangle distributions and W1, connectivity, exact BLISS topology classes, original weight diagnostics, and weighted hierarchy validity. Unrelated real/generated indices are never paired into MAE. Undefined samples are retained and make affected set metrics unavailable; hierarchy failures with measurable leaves remain included.

The evaluation CLI consumes **existing graph artifacts**. It has no HiGen-generation command. A new artifact must come with checkpoint/run identity and sampling provenance. `record-samples` only records an already-existing file:

```sh
.venv/bin/python -B -m scripts.protocol_metrics record-samples \
  --run-dir exp/protocol-engineering/RUN \
  --checkpoint exp/protocol-engineering/RUN/checkpoints/step_00000100.pt \
  --generated exp/protocol-engineering/RUN/generated.pickle.xz \
  --sampling-metadata exp/protocol-engineering/RUN/sampling.json \
  --output exp/protocol-engineering/RUN/sample-provenance.json

.venv/bin/python -B -m scripts.protocol_metrics evaluate \
  --config configs/protocol/width64_ws0.yaml \
  --generated exp/protocol-engineering/RUN/generated.pickle.xz \
  --provenance exp/protocol-engineering/RUN/sample-provenance.json \
  --split validation --stage development \
  --output exp/protocol-engineering/RUN/evaluation-validation
```

These commands are interface examples, not executed experiments. Sampling JSON follows the existing extended evaluator's schema: integer `seed`, `resets_inside_loop: 0`, `root_statistics` tuples `[levels,nodes,mass,directed_edges]`, and per-sample `rng` with `torch_before`/`torch_after`. Count, RNG continuity and membership in training-derived joint root statistics are verified. Provided provenance certifies internal consistency, not independent cryptographic proof that a particular decoder generated the file.

Development routing rejects `--split test`. A final held-out analysis must explicitly use `--stage final --split test`. References come from the pinned manifest, with source IDs included in each result. No automatic checkpoint selection occurs.

Optional `--baseline-seeds 81001 82002 83003` constructs training-only ER and degree-switch baselines in the new evaluation directory. No baseline is generated by default. Per-source seeds, fitting IDs, switching acceptance, source-cache hash, reference split, kernel parameters and output hashes are recorded. Zero-switch samples remain included; no chain mixing or connectivity guarantee is claimed.

## Tests and known limits

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -u -B -m scripts.test_protocol_infrastructure
```

See `test-results.json`, `materialization-test.json`, `imdb-initialization-test.json` and `test-output.log`. Tests cover exact mid-epoch stopping, flat-validation non-stopping, bitwise graceful and abrupt resume, checkpoint preservation/recovery, schedules, clipping, numerical failures, validation isolation, PSD and historical metric consistency, split/provenance routing, training-only baseline fixtures and matched cached cohorts.

Active parameters are materialized in initialization, but unused lazy branches deliberately remain uninitialized. Any later parameter materialization is visible in checkpoint inventories. Width-64 WS's observed constructor/materialized counts and IMDB matched counts are in the test records; no estimate is substituted for a count.

| Verified fixture | Constructor-initialized trainable parameters | Materialized before optimizer updates | Remaining lazy tensors |
|---|---:|---:|---:|
| WS width 64 | 1,762,029 | 2,012,845 | 26 |
| IMDB A and B width 64 | 1,763,629 | 2,014,445 | 26 |

These counts include unused initialized branches and deduplicate shared modules. A/B materialized parameter hashes are identical for the matched initialization seed. Random-stream separation and shape initialization define a new reproducibility protocol: comparing these runs against historical width-16 runs alone is not a pure capacity ablation. Retrain both widths under the same new protocol if making that claim later.

CPU and zero-worker behavior is tested; GPU/MPS/multiworker execution is not supported by this runner. Full 100-update execution, larger cohorts, HiGen generation from new checkpoints and scientific evaluation remain unexecuted. Existing optional GraphGym-Lightning and PyTorch indexing/meshgrid deprecation warnings remain in unchanged legacy modules; keep the pinned PyTorch 2.8 environment for this protocol. No final budget, schedule or clipping policy has been selected. Source/test structural duplicates, decoder size mismatch and representation sensitivity remain scientific questions, not silently repaired infrastructure issues.
