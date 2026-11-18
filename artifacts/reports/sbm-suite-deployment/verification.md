# Selected SBM suite launch verification

2026-11-08 snapshot. Live W&B is the source for current progress.

The requested logging is implemented in the new step-based suite runner. Each validation event records evaluation-mode normalized training and validation objectives, leaf-community/bipartite components, graph-level summaries, degree/clustering/orbit/spectral MMD against training and validation references, explicit MMD x1000 aliases, generated graph statistics, calibration and uncertainty summaries. Raw MMD remains available. Evaluation preserves training RNG and module modes.

S is 96,000 updates, matching the user's confirmed 1,500 original-data epochs at physical batch 2. R1-R4 and R10 target S. R5 is the S-update prefix of the same uninterrupted model/data/optimizer/RNG trajectory that continues as R9 to 960,000 total updates. R10 uses ten microbatches of 2, with correct mean-gradient scaling and one Adam update. Its BatchNorm remains physical batch 2. A physical batch of 20 large training graphs failed forward at width128/full precision, with about 11.4 GiB in use on the 12 GiB instance. Raw memory-probe evidence is in exp/probes/physical_batch20.json.

The initial active workers are R1, R5/R9 and R10, with R2-R4 queued. At most three GPU worker models are resident. Validation cadence is S/20=4,800 updates, with extra early checks at 0,64,320,1280. This is the supplied suite's step-based cadence, replacing the previous epoch-based proposal.

- [R1](https://wandb.ai/zhuraa-usi-universit-della-svizzera-italiana/higen-reproducibility/runs/28513e08) - running; last logged optimizer update 704, last full evaluation 320.
- [R10](https://wandb.ai/zhuraa-usi-universit-della-svizzera-italiana/higen-reproducibility/runs/631fdcc3) - running; last logged optimizer update 64, last full evaluation 0.
- [R5](https://wandb.ai/zhuraa-usi-universit-della-svizzera-italiana/higen-reproducibility/runs/7afec62b) - running; last logged optimizer update 192, last full evaluation 64.

Original train/validation/test sizes 128/32/40 are preserved. The large training set includes the exact original 128 caches plus 1,152 independently generated graphs; an independent 512-graph audit validation set is also prepared. Cache hashes, identities, seeds and generator/preprocessing details were verified. Input-order snapshots are saved with each worker so checkpoint stream indices can be mapped correctly if the dataset is moved. All new trials use common 201-column input padding, common generation caps [6,201], and the same frozen BiasedTransformer implementation.

Twelve distinct unit tests passed across the attention and suite checks. Real GPU/online-W&B smoke checks covered width128 and64, accumulation, and the R5-to-R9 handoff. The final six suite tests include a shared-reference bootstrap regression and the CPU/CUDA edgeless-RWSE regression. The first smoke attempt exposed that latent integer-dtype RWSE error; its failed outputs are preserved, and the corrected smoke suite completed.

Online W&B histories were read back, not inferred from local logs. The smoke runs had train/evaluation losses and exactly scaled MMDs at trained steps. All three full runs now have complete initial evaluations; all 16 raw/scaled MMD pairs per run were checked. R1 also completed trained validation at step64: train evaluation NLL 1.22285, validation NLL 1.22238. At step320 those were 1.11511 and 1.12134. Step0 losses are extremely large before BatchNorm running statistics warm up; interpret NLL trends from trained checks rather than that initialization point. Training-mode losses are logged separately as train/nll.

The source archive SHA256 is 9ea00fc99c6e18bec086365c479a4fd730cfbe484ebd2e1f3d9cdf10ba9c2725. Each full W&B run's config records it. Source/data artifact logging was requested through the SDK, but artifact commitment was not confirmed while runs were active: the SDK listing query had an unused-variable compatibility error, and a read-only corrected query returned zero committed artifacts. Frozen source and manifests are retained locally and on the instance independently; metric logging is verified and unaffected.

Instance workspace: /workspace/higen-sbm-suite-20261108. Managed job: higen-sbm-selected-suite-20261108. Queue state and per-worker logs/checkpoints are under exp/selected-suite. Long jobs remain active; this report verifies launch and monitoring, not final results. R9/R10 are long controls, so the selected suite requires several days rather than the earlier three-small-run forecast.

See SBM_SUITE_PROTOCOL.md for the complete protocol and limitations. Original snapshots and prior results were preserved. Test scoring is deferred until validation selection; prior historical test inspection is already documented.
