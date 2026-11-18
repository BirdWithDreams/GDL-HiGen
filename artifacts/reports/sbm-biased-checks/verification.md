# BiasedTransformer verification

Date: 2026-11-08. All checks passed. These are integration smoke tests and timing diagnostics, not trained benchmark results.

The original separate Transformer and BiasedTransformer branches are restored. Transformer uses padding-only attention. BiasedTransformer consumes the structural mask and excludes padding keys; padded query rows are made finite before they are discarded. Both boolean masks and additive masks are covered. Parent GPS retains its original fallback when no structural bias is supplied.

Both SBM candidate configs select CustomGatedGCN+BiasedTransformer and enable model.mask_bipart_attention. The preflight checks the effective configuration and confirms the existing 128/32/40 disjoint caches. A masked plain-Transformer configuration now fails explicitly. W&B metadata records the effective layer type and mask flag.

The shared mask builder runs in training and both joint and autoregressive generation. On all 128 training and 32 validation graphs in the current joint-all protocol, it agrees with the original mask formula on every real query/key pair: 1,956,698 comparisons, zero differences. Padding positions are intentionally handled separately.

Six unit tests passed locally and on the GPU instance. They cover the original branch distinction, boolean/additive structural masks, padding-only fallback, padding repair, blocked attention, finite gradients, community adjacency, target-label independence and configuration validation.

Each width completed one real training epoch on all 128 training graphs, strict checkpoint reload, validation on all 32 real graphs, and three generated graphs in each generation mode. Hooks confirmed masks were supplied and nontrivial restrictions were exercised in both modes.

| Width | Training seconds | Validation objective after one epoch | Generation mask coverage |
| --- | ---: | ---: | --- |
| 64 | 27.67 | 1.192454 | all: 3 calls (3 nontrivial), ar: 12 calls (3 nontrivial) |
| 128 | 28.02 | 1.187196 | all: 3 calls (1 nontrivial), ar: 16 calls (1 nontrivial) |

The validation values above only confirm finite integration behavior; they do not assess generalization or compare final model quality.

The preserved width-128 epoch-1000 checkpoint also loaded strictly under BiasedTransformer for a timing-only diagnostic. Validation objective took 4.59 s. Validation objective plus three 32-graph sampling replicates and four MMDs took 95.37 s; including full comparable training-objective reevaluation took 112.93 s. At 30 s per training epoch, every-20-epoch overhead is approximately 18.8%. Model loading/setup is separate.

The isolated workspace /workspace/higen-sbm-biased-checks-20261108 completed under supervisor job higen-sbm-biased-checks with BIASED_CHECKS_COMPLETE. Original runs, snapshots and the previous mask-check records were preserved. No long training trial was launched.

Raw records are alongside this report: checks.log, checks-error.log, mask-smoke/results.json, masked-evaluation-timing/timing.json, preflight/training.yaml, preflight/input-sha256.json, legacy_mask_comparison.json and source_manifest.json. The latter records the deployed source archive and individual source hashes. The protocol mapping and remaining paper ambiguities are in PAPER_CONFIGURATION_AUDIT.md. The mask rule was checked against [HiGen Appendix C.1](https://arxiv.org/html/2305.19337#A3.SS1).
