# Corrected lookup continuation to original suite budget

Authorized November 12, 2026: continue corrected run b87fa696 from 4,800 to 96,000 total optimizer updates. The original suite protocol defines 1,500 original-data epochs; 128 training graphs / physical batch 2 = 64 updates per epoch. Therefore 91,200 additional updates remain. The candidate YAML's 5,000 epoch default is superseded by the explicitly selected suite budget. The original arm is not extended.

Paper equations 5-6, Appendix B.4, C.1 and D mapping remains as in the matched-pair protocols. Appendix D and the actual frozen configuration were reviewed: width128, GPS8, mixtures20, Adam5e-4 with default betas/epsilon, no weight decay/scheduler/AMP, fixed sorted128/32/40 split and preprocessing, caps[6,201], attention mask and corrected graph-level parent lookup all unchanged. Epoch budget and split are exploratory choices, not a claim of exact paper reproduction.

Copy frozen source and the step4800 checkpoint into a new isolated stage. Verify hashes, restored model and Adam state, all global and dataset/stream RNG state, and historical step4800 fingerprints. Resume same W&B ID with resume=must. Same blas2g GPU family and slice as the preceding continuation. No fresh seed reset after restoration. No concurrent control arm or matching-peer barrier in this stage.

Log training every64 steps; save a rolling restart checkpoint every64 steps, retaining distinct checkpoints at every3200 updates and final96000. Do not remove any old-stage checkpoint. Full training/validation objective and generation metrics every3200 updates (50 epochs), first6400, using the same three sampling seeds1234/2345/3456 with32 graphs each, same references and TV MMD estimator. Evaluation restores RNG state; no test-driven selection. Save detailed evaluations and generated graphs as files on the same W&B run, with unchanged nine scalar curves plus step. No step0 or4800 repeat. Final endpoint is predeclared96000.

Use normal QoS, one blas2g GPU, four CPUs,24GB RAM and24h walltime. This request launches the long continuation; no extra training beyond96000 is authorized.
