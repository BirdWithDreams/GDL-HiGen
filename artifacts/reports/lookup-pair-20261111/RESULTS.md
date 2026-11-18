# Matched training results: original vs corrected lookup

Job74646 completed successfully in15m51s. Both arms reached the fixed1,280-update endpoint with seed1234. All21 initialization/data/RNG comparisons matched. Same GPU allocation, original128 training graphs,32 validation graphs, physical batch2 and fixed model/optimizer settings. No best-checkpoint selection or additional training.

## Final metrics

All scores below are lower-is-better. MMD values are multiplied by1,000 and averaged over three sampling seeds,32 generated graphs per seed. Coarse and leaf components sum to twice the full normalized objective.

| Metric | Original | Corrected | Relative change |
|---|---:|---:|---:|
| Training evaluation NLL | 1.072739 | 1.051657 | -1.97% |
| Validation NLL | 1.067281 | 1.059303 | -0.75% |
| Validation coarse NLL | 0.159373 | 0.137220 | -13.90% |
| Validation leaf NLL | 1.975188 | 1.981386 | +0.31% |
| Degree MMD ×1000 | 20.963086 | 11.769929 | -43.85% |
| Clustering MMD ×1000 | 69.813679 | 69.679545 | -0.19% |
| Orbit MMD ×1000 | 132.089364 | 112.511701 | -14.82% |
| Spectral MMD ×1000 | 10.109394 | 9.972466 | -1.35% |

## Validation trajectory

| Update | Original | Corrected |
|---:|---:|---:|
| 64 | 1.217797 | 1.211597 |
| 320 | 1.109924 | 1.104035 |
| 1280 | 1.067281 | 1.059303 |

Corrected validation NLL improves on 21/32 graphs. Mean paired change = -0.007978; descriptive graph-bootstrap95% interval [-0.014112, -0.002232]. This resamples validation graphs conditional on these two trained models; it does not measure uncertainty across training seeds.

## Sampling consistency

| Sampling seed | Degree original → corrected | Clustering original → corrected | Orbit original → corrected | Spectral original → corrected |
|---:|---:|---:|---:|---:|
| 1234 | 20.084 → 9.878 | 70.198 → 69.463 | 140.959 → 105.007 | 10.808 → 9.079 |
| 2345 | 25.973 → 12.915 | 70.002 → 68.844 | 142.498 → 122.266 | 9.856 → 9.602 |
| 3456 | 16.832 → 12.517 | 69.241 → 70.732 | 112.811 → 110.263 | 9.665 → 11.236 |

Degree and orbit metrics improve for all three sampling seeds. Clustering and spectral metrics improve for two seeds and worsen for one; their mean changes are small. Three sampling seeds do not substitute for three training-seed replications.

## Interpretation

The matched intervention provides evidence that this bug harms early learning in this seed/configuration. Fixing it substantially improves degree MMD and moderately improves orbit MMD, despite only a0.75% full-validation-loss gain. Coarse loss improves13.9%; leaf loss slightly worsens0.31%. This updates the earlier frozen-checkpoint assessment: unchanged inference-only scores did not imply negligible training damage.

The result supports the bug as a contributor. It does not establish that it explains the full reproduction gap, guarantees a benefit across seeds, or would recover paper scores at96,000 updates. One short paired training run cannot settle those questions.

## W&B verification

[Original run](https://wandb.ai/zhuraa-usi-universit-della-svizzera-italiana/higen-reproducibility/runs/8d7d589a) · [Corrected run](https://wandb.ai/zhuraa-usi-universit-della-svizzera-italiana/higen-reproducibility/runs/b87fa696)

Both runs are finished, each has23 history rows, exactly nine scalar metrics plus step, and no step-zero scalar rows. Step-zero validation (~7.575e10 for both) remains in saved evaluation files. Online validation values and all final MMD values match the saved evaluation JSON.

The SDK artifact upload failed with Invalid Client ID digest even though scalar logging succeeded. A direct evaluation-file upload was attempted, but subsequent run-file listings did not confirm attachment. Treat the attachments as missing; authoritative evaluation outputs remain on Piz and the full metric/per-graph snapshot is saved locally in results-20261112.json. The full source/protocol bundle was excluded from this repair after automatic approval review rejected that broader upload. No metrics, checkpoints, model weights or additional runs were created or changed by the repair.

Full evidence is saved in results-20261112.json; generated graph archives and per-graph outputs remain on Piz and remain available for retrieval.
