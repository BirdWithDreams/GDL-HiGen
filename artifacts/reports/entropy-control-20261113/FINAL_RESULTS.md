# Final entropy comparison: job75004

Completed successfully, exit0, elapsed6m18s. Both W&B runs finished at5120 after320 matched updates from scratch-penalty4800. Snapshot UTC: 2026-11-13T20:53:06.087637+00:00

Both usage lambda=.01; only entropy beta differs0 vs.01. All six training input/RNG barriers and both exact-gradient preflights pass.

## Held-out generation

Mean MMD x1000, lower is better. Three matched sampling seeds,32 graphs each against32 validation graphs.

|Metric|Control|Entropy penalty|Change|
|---|---:|---:|---:|
|degree|9.319|6.708|-28.02%|
|clustering|64.859|66.652|+2.76%|
|orbits|89.999|94.866|+5.41%|
|spectral|8.539|8.307|-2.72%|

Degree improves in2/3 sampling draws; spectral in2/3; orbit worsens in2/3; clustering worsens in3/3. One training seed: sampling replicates do not establish training-seed robustness. Same seed does not guarantee identical generated roots/graphs because autoregressive random-number consumption can diverge.

## Validation and specialization

Total unregularized validation NLL1.036180→1.033509 (-0.258%). Leaf-community NLL1.739300→1.733862 (-0.313%);20/32 held-out graphs improve. Coarse NLL0.057308→0.057406 slightly worse. This small gain now occurs in the intended leaf loss. Full training-evaluation NLL0.964155→0.966549 slightly worse.

Normalized posterior row entropy0.89118→0.55257; effective aggregate components19.6618→18.7824; largest posterior share9.36%→11.19%. No renewed global collapse. Prior row entropy2.86386→1.78575 nats, posterior row entropy2.66975→1.65537 nats. This suggests sharper context-dependent routing rather than much stronger expert differentiation.

RMS pairwise edge-probability difference0.077452→0.075549: no increased predictive diversity. All20 components receive nonzero likelihood gradients in the final probe; the penalty does not revive inactive components because the common starting checkpoint already had active experts.

Best-likelihood expert counts span20 components in control and19 in treatment, with similar dominant best experts. Gate winners spread across more components under treatment, but marginal counts do not establish correct gate-to-expert matching or semantic specialization.

Interpretation: small held-out leaf-likelihood benefit and a degree-MMD benefit, mixed overall graph quality, clear routing sharpening but no demonstrated stronger expert specialization. Do not claim a general fix or improved all-metric graph quality. Short continuation cannot establish from-scratch or long-run behavior. Existing argmax sampler held unchanged. No experiments launched for this read-only analysis.

## Runs
- [Control](https://wandb.ai/zhuraa-usi-universit-della-svizzera-italiana/higen-reproducibility/runs/aba5f855)
- [Entropy penalty](https://wandb.ai/zhuraa-usi-universit-della-svizzera-italiana/higen-reproducibility/runs/14be1a1a)
