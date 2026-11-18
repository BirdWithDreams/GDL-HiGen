# Entropy specialization controlled continuation

Authorized November13,2026: two320-step continuations from the identical scratch-penalty step4800 checkpoint of W&B f920fd38. One Slurm job with two concurrent workers. Both preserve model, optimizer, global Python/NumPy/CPU/CUDA RNG, dataset RNG and stream position; no head reset or reseeding. End at5120.

ONLY scientific intervention: keep usage coefficient0.01 in both arms; entropy beta0 vs0.01. Add beta * sum_i w_i H(r_i)/ln20, with the same graph-equal/prefix-equal weights as usage KL, once after original level averaging, training only. Compute float64 posterior r=softmax(log_pi-component_BCE_sum), no gradient detach. Original marginal mixture likelihood and decoder unchanged. Entropy may induce arbitrary gate partitions; evaluate per-component likelihoods and held-out graph quality, not only low entropy.

Source mapping reviewed in preceding proposal: https://arxiv.org/html/2305.19337 equations5-6, AppendixB.4, C.1 and D. Paper likelihood is unchanged; both regularizers are interventions absent from the paper. Frozen effective mapping: corrected lookup, data128/32/40, same Louvain caches and lexical ordering, GPS8 width128,20 mixtures, cat72, Adam5e-4 wd0, batch2, no AMP/scheduler, cap[6,201], prefix50/bipart1 and masked attention. These remain controlled interventions, not exact reproduction.

Restoration checks compare all model/optimizer tensor states and checkpoint RNG exactly before work. All six boundaries4800,4864,4928,4992,5056,5120 compare actual cumulative training-input hashes and all stochastic states. Synthetic entropy tests check uniform=1, concentrated~0, finite nonuniform gradients with entropy-reducing sign. Lambda/beta-zero hook is loss/gradient identical to original. Diagnostics restore all RNG and buffers; no extra updates.

Validation at4800,4864,4928,5120, unregularized loss. Final generation3x32 graphs, seeds1234/2345/3456,32 validation graphs, unchanged argmax gate and MMD estimator. Record component likelihoods/best-expert counts, posterior and prior entropy/usage, predictive diversity, gradient norms and confident errors. New W&B training runs linked to f920fd38, group entropy-control-20261113. Evaluations attached to those runs. Compact existing metrics plus train/validation normalized entropy; full diagnostics in files. No test-based selection or automatic extension.

Keep source/results of all previous stages immutable. A complete final evaluation is reused on restart; incomplete evaluation directories are archived. Submission receipt prevents duplicate job launch.
