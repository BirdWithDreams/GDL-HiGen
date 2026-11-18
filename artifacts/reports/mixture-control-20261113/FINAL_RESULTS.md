# Final mixture-control results: job 74994

Job COMPLETED, exit0, elapsed41m27s. All four W&B runs finished. Scratch endpoint4800; recovery endpoint5120. Snapshot UTC: 2026-11-13T19:41:26.652181+00:00

## Scratch generation

Three matched sampling seeds;32 graphs per seed against32 validation graphs. MMD x1000; lower is better.

|Metric|Control|Penalty|Relative change|
|---|---:|---:|---:|
|degree|13.559|22.108|+63.0%|
|clustering|67.439|69.387|+2.9%|
|orbits|107.945|121.744|+12.8%|
|spectral|9.020|7.558|-16.2%|

Degree, clustering and orbit MMD worsen in each of the three matched sampling draws; spectral improves in each. These are sampling replicates from one training seed, not independent training replications. No overall graph-quality improvement demonstrated.

## Mechanism and validation

Effective posterior components1.02984→19.65637; largest component share99.684%→9.250%. The penalty prevents occupancy collapse and all20 components receive meaningful likelihood gradients in the saved probe.

Validation RMS pairwise edge-probability difference0.31820→0.07610 (about4.2 times smaller). Per-row posterior entropy0.0123→2.6908, compared with maximum ln20=2.9957. Evidence favors broad soft responsibilities and more similar experts, not demonstrated20-way specialization. Control diversity includes largely inactive components and is not itself useful diversity.

Total validation NLL1.065342→1.042056 improves2.19%; coarse loss0.111145→0.055520 explains the reduction. Leaf-community NLL1.743788→1.752841 worsens0.52%. Full training-evaluation NLL0.985224→0.970395. Thus total validation improvement is not evidence of better leaf generation.

Generation retains argmax component selection; balanced teacher-forced responsibilities do not imply balanced generation-time usage. Fixed batch-local regularization, shared backbone effects, and decoder mismatch are plausible explanations, not separately isolated causes.

Recovery results at5120: effective components1.00060→19.95358; total validation NLL unchanged1.069006→1.069035. Mean degree MMD9.707→9.716, clustering64.854→64.317, orbits86.249→77.883, spectral8.205→7.958. Recovery orbit gains do not replicate in scratch training.

All76 scratch and6 recovery matched-input/RNG checks passed; all four exact lambda-zero loss/gradient preflights passed. No new experiments launched for this analysis. These are one-seed controlled interventions, not exact paper reproductions.

## W&B
- [scratch/control](https://wandb.ai/zhuraa-usi-universit-della-svizzera-italiana/higen-reproducibility/runs/3eb630ca)
- [scratch/penalty](https://wandb.ai/zhuraa-usi-universit-della-svizzera-italiana/higen-reproducibility/runs/f920fd38)
- [recovery/penalty](https://wandb.ai/zhuraa-usi-universit-della-svizzera-italiana/higen-reproducibility/runs/33050651)
- [recovery/control](https://wandb.ai/zhuraa-usi-universit-della-svizzera-italiana/higen-reproducibility/runs/2037979f)
