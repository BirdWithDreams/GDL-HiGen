# Job 74994 interim results

Snapshot UTC: 2026-11-13T19:19:33.372328+00:00

Recovery completed at step5120. Scratch training reached4800; final generation evaluation is still running. Latest completed scratch validation is3840. W&B summary step4800 must not be interpreted as the step of its older validation fields.

| Comparison | Control effective components | Penalty effective components | Control total val NLL | Penalty total val NLL | Control leaf-community NLL | Penalty leaf-community NLL |
|---|---:|---:|---:|---:|---:|---:|
|scratch at 3840|1.018326|19.867329|1.071917|1.033829|1.731269|1.732727|
|recovery at 5120|1.000595|19.953575|1.069006|1.069035|1.740222|1.746573|

Effective component count is exp(entropy(mean posterior responsibility)), maximum20; it does not measure distinct useful modes. Recovery penalty reaches19.642 within64 updates. Scratch control falls to1.219 at64,1.002 at640; penalty reaches17.719 at64 and19.883 at640.

Recovery generation: three matched seeds,32 generated graphs per seed versus32 held-out validation graphs; mean MMD x1000, lower is better.

|Metric|Control|Penalty|Change|
|---|---:|---:|---:|
|degree|9.7075|9.7165|+0.09%|
|clustering|64.8539|64.3173|-0.83%|
|orbits|86.2489|77.8831|-9.70%|
|spectral|8.2049|7.9584|-3.00%|

The orbit improvement is not consistent across all three sampling seeds; generation replicates are not independent training replicates. No significance or generalization claim from this one training seed.

Mechanism: at recovery start only one component has theta likelihood-gradient norm above1e-10; after penalty all20 have norms0.0068–0.0153 on the saved next-batch probe. Control still has only one. At scratch4800 penalty all20 norms0.0035–0.0092. These are probe measurements, not whole-dataset gradient estimates.

Predictive diversity shrinks: validation RMS pairwise edge-probability difference recovery0.18954 control vs0.01799 penalty; scratch3840 0.25022 vs0.04808. High posterior row entropy (2.89 recovery,2.80 scratch; maximum ln20=2.996) suggests broad soft allocation and similar experts, not proven specialization. The inactive random control heads are not evidence of useful diversity.

Validation: recovery leaf NLL slightly worse1.74022→1.74657; total unchanged1.069006→1.069035. Scratch3840 leaf1.73127→1.73273; total improves1.07192→1.03383 because coarse loss0.13681→0.05918. No demonstrated leaf-generalization cure.

Controls verified:6 recovery and76 scratch matching checkpoints; all input/RNG comparisons pass. Lambda-zero all-parameter gradient equivalence maxerror0. Frozen inputs and source checkpoints preserved; both arms use corrected lookup, seed1234, lambda0 vs0.01. These are controlled interventions, not exact paper reproductions. All four W&B runs exist; recovery finished, scratch running at snapshot.

Generation still uses the existing argmax gate, so balanced teacher-forced posterior responsibilities do not guarantee balanced component use in generated graphs. No new training launched for this analysis.

## W&B
- [scratch/control](https://wandb.ai/zhuraa-usi-universit-della-svizzera-italiana/higen-reproducibility/runs/3eb630ca)
- [scratch/penalty](https://wandb.ai/zhuraa-usi-universit-della-svizzera-italiana/higen-reproducibility/runs/f920fd38)
- [recovery/penalty](https://wandb.ai/zhuraa-usi-universit-della-svizzera-italiana/higen-reproducibility/runs/33050651)
- [recovery/control](https://wandb.ai/zhuraa-usi-universit-della-svizzera-italiana/higen-reproducibility/runs/2037979f)
