# Mixture collapse: source investigation and proposed controlled comparison

Prepared November 13, 2026. Proposal only: no jobs, new forward/backward probes, training runs or implementation changes were launched in this turn. Analysis uses existing diagnostic JSON, the source code, the original author source and literature. Existing checkpoints and W&B runs remain untouched.

## Finding and confidence

The strongest explanation is optimization-driven component starvation, amplified by head/input scale and unconstrained confidence. There is no newly established indexing, softmax-axis, hard-training-routing or detached-gradient bug in the leaf mixture. This does not prove the first trigger: the earliest existing gate measurements are at4,800, when the mixture is already collapsed. Historical checkpoints do not contain per-component gradient histories.

At both4,800 and96,000 the same component, zero-based index3, wins all1,511 sampled validation prefixes and all1,538 training-subset prefixes. On validation the mean top-two gate gap grows46.85 to166.39, and gate entropy falls1.17e-4 to8.55e-13. These are soft-probability saturation findings, not merely argmax counts. Independent loss arithmetic was already checked within1.3e-6.

A single active component is not intrinsically wrong: maximum likelihood does not promise all20 components will be useful, and an adequately simple conditional distribution may need one. The concerning observations are ineffective capacity plus the simultaneous train/validation divergence and excessive confidence. Forcing20 components to be equally active could harm a legitimately simpler distribution.

## Source trace

- `model_higen.py:497-521`: separate theta and alpha MLPs with20 output channels. Theta channels have separate final output rows but share an MLP trunk; these are mixture components, not20 fully separate GNN experts.
- `utils/nn.py:17-24`: Linear/ReLU head, no head LayerNorm or dropout. The Bernoulli heads do not call the custom init_weights function; they retain PyTorch defaults. This is not an uninitialized-weight bug. The custom call atmodel_higen.py:1309 belongs to the multinomial head.
- `model_higen.py:597-603,633-665`: the cat72 input includes parent embeddings, raw node/edge budget statistics, and sum-pooled community embeddings repeated across candidates. Their magnitudes can vary with graph size. The router subsequently averages per-edge logits, so it is NOT accidentally summing gate logits over row length; the sum-pooling concern is upstream in its input features.
- `model_higen.py:729-756`: valid edge BCE terms are summed for each component, then marginalized with log-softmax/logsumexp through utils/loss.py:91-106. No argmax or detach is used in the loss path. The summed BCE is correct for a product of Bernoulli edge probabilities. Replacing it with mean BCE inside logsumexp would change the probabilistic objective, not repair an arithmetic bug.
- `model_higen.py:771`: argmax appears in generation. It creates a sampling/objective mismatch but cannot directly cause the observed training-gradient collapse, because generation is not used for optimizer updates.
- `utils/sbm_steps.py:51-73`: ordinary Adam updates all model parameters with finite-gradient checks. Current configuration uses fixed5e-4 and zero weight decay. No occupancy, entropy, responsibility-balancing or logit-scale regularizer exists in this path.
- Relevant Output_Model code and normalization/generation patterns are present in author commit7a3b6dc. Nothing identifies component3 as a specially hardcoded output.

The saved untrained evaluation has leaf-community loss2,014,806.5, falling to approximately1.91 by64 updates. This warrants early initialization/activation diagnostics. It is not proof that training begins with the same activation scale: the measurement is eval-mode, and untrained BatchNorm statistics can differ from training-mode behavior. We cannot assign this startup problem to the router alone from existing evidence.

## Why starvation is expected mathematically

For rowi, define component edge NLL ell_ik=sum_e BCE(z_iek,y_ie), gate pi_ik=softmax(a_i)_k and row loss L_i=-log(sum_k pi_ik exp(-ell_ik)).

The posterior responsibility is r_ik=softmax(log(pi_i)-ell_i)_k. Before the positive graph-level weighting, the exact gradients are:

    dL_i/da_ik = pi_ik - r_ik
    dL_i/dz_iek = r_ik * (sigmoid(z_iek) - y_ie)

Once pi and r both concentrate on one component, the gate has little corrective gradient and other components receive almost no likelihood gradient. Row-wise likelihoods multiply edge probabilities, so modest per-edge advantages accumulate: an average advantage0.2 nats across30 candidate edges gives a component responsibility ratioexp(6), about403:1, even with equal gate priors. This is a legitimate property of mixture likelihoods, not evidence the sum should have been a mean. Saturation can additionally produce exactly zero probabilities/responsibilities in float32 at sufficiently large relative gaps.

The stored data directly show prior saturation, while this gradient-starvation mechanism is analytically predicted. Actual per-component likelihood-gradient norms and posterior occupancy must be measured in the proposed probe before claiming their full trajectory has been observed.

## Recommended loss candidate

Use a small graph-balanced aggregate POSTERIOR-usage penalty, rather than only maximizing gate entropy:

    r_ik = softmax(log_pi_ik - ell_ik)
    rbar_k = sum_i w_i r_ik
    L_total = L_existing + lambda * KL(Uniform(K) || rbar)
    lambda = 0.01 for the first predeclared pilot

Give each source graph equal total weight, then distribute that graph's weight equally over its sampled leaf prefixes. Pool across the entire optimizer batch; do not require each individual prefix or graph to have uniform responsibilities. This is a proposed adaptation for a dense probabilistic mixture, not a directly transferred sparse-MoE routing recipe. Lambda0.01 is an experimental choice, not a validated default.

Compute log responsibilities and log(rbar) using log_softmax and weighted logsumexp. Do not exponentiate tiny values and clamp them before taking log, and do not detach responsibilities. The reverse-KL direction penalizes vanishing component usage. Its derivative with respect to log(rbar_k) is-1/K, so a near-empty component retains a balancing signal when implemented in log space. That signal propagates to both gate and component fits; balancing gate priors alone does not guarantee posterior responsibility or expert learning.

Evaluation must report the ORIGINAL unregularized objective. The auxiliary term is an optimization intervention, not part of the probability assigned to a validation graph. It should be computed only for the leaf-community mixture; coarse and bipartite objectives remain unchanged.

Limitations: only two source graphs are in an optimizer batch, prefixes are correlated, uniform global usage is an assumption, and soft regularization does not guarantee meaningful specialization. A model can satisfy balance with20 near-identical predictors. Therefore monitor posterior usage, actual per-component likelihood gradients and prediction diversity, not only gate entropy or argmax counts. If needed later, balancing over a larger training-only window should be a separate controlled change.

## Smallest useful controlled test: recovery, not prevention

Two branches, each320 additional optimizer updates (five original-data epochs), from the SAME corrected step4,800 checkpoint; total640 updates:

| Setting | Control | Treatment |
|---|---|---|
| Starting checkpoint | Corrected4,800 | Identical copy |
| Objective | Existing objective | Existing objective +0.01 posterior-usage penalty |
| Endpoint |5,120 |5,120 |
| Architecture/data/batch/LR | Existing frozen setup | Identical |
| Optimizer state/RNG/source stream | Restore all | Restore identical copies |
| Lookup | Corrected | Corrected |
| Sampler | Existing sampler | Identical |

No resetting mixture heads, resetting Adam moments, changing dropout/weight decay, or modifying sampling in this comparison. The penalty introduces no random draws. Use fresh matching batch instances and compare sampled targets/stream/RNG evidence throughout; do not reuse mutated PyG batches. Preserve the original4,800 checkpoint and original completed run. These are new training interventions and would get two linked training W&B runs if authorized, never separate evaluation-only runs.

Before any updates, proposed instrumented checks on the same minibatch should verify: the lambda0 path reproduces old loss and gradients; both20-row output heads belong to the optimizer once; masks exclude padding; data gradients are finite; the log-space penalty supplies finite gradients to underused components. Unit checks should cover collapsed and balanced synthetic responsibilities. None of these probes has been launched in this turn.

Record at additional steps0,1,8,32,64,128,320:

- Mean gate priors AND posterior responsibilities; effective component count exp(H(mean responsibility)); largest occupancy; per-prefix gate/posterior entropy.
- Per-component final-layer gradient norms from the unregularized likelihood separately from the auxiliary term. Nonzero auxiliary gradients alone do not establish recovered likelihood learning.
- Held-out leaf NLL, original total NLL, train/validation gap and confident-wrong edge fraction.
- Pairwise differences between component Bernoulli probabilities, to detect balanced but identical copies.
- Full generation MMD at the endpoint only, with the existing3 seeds and32 graphs per seed, evaluated identically for both arms. No test-set selection or temperature retuning.

The primary mechanistic outcome is reduced posterior concentration and recovered likelihood learning by multiple components relative to control. A candidate must also improve or preserve unregularized held-out loss; merely adding an occupancy penalty or changing its own objective is not success. No guarantee is made that320 updates suffice to revive dormant experts with their existing Adam states. An inconclusive recovery test is not proof that the method cannot prevent collapse.

## Prevention test, if recovery warrants it

The proper prevention comparison starts both arms from the same saved step0 initialization and stochastic stream, with the corrected lookup. The earliest observed collapsed gate in current diagnostics is4,800, so4,800 steps per arm is the first evidence-grounded fixed endpoint for a prevention test. A1,280-step screen is cheaper but may be inconclusive if its control has not yet collapsed. Do not claim that a short continuation from an already collapsed checkpoint tests prevention from initialization. One seed remains mechanistic evidence; training-seed replication is needed before a general claim.

## Complementary architectural candidate: a scale-controlled mixture head

Test separately, not bundled into the minimal loss comparison:

1. Construct one causal prefix representation for the gate from parent context, mean-pooled observed-prefix node embeddings, and explicit scaled/log-transformed size and budget features. Include size explicitly so replacing sum pooling does not discard it. Handle signed remaining-budget values appropriately; fit any statistics on training data only.
2. Apply LayerNorm before the gate and edge-output MLPs. This targets uncontrolled input scale; it does not by itself guarantee balanced use.
3. Initialize the final gate matrix and bias to zero for uniform priors. Initialize the20 Bernoulli output rows with small INDEPENDENT perturbations around a training-derived base-rate logit. Do not initialize all component predictors identically, which can preserve symmetry and create20 copies.
4. Retain a modest posterior-usage penalty while verifying specialization and generalization. Component count20 remains fixed for comparability. A later K=1 control would establish whether mixture diversity is actually useful on this dataset.
5. Separately evaluate categorical sampling from the trained mixture weights instead of argmax. This restores the mixture interpretation during generation, but changing the sampler alone cannot repair training collapse and must not confound the first experiment.

A gate probability floor or uniform gates can prevent exact zero PRIOR weights but still leave posterior responsibilities and expert gradients effectively zero. A simple gate-entropy bonus can have tiny gradients near saturation. An unconditional average loss over all experts gives them gradients but can train20 identical predictors. These are reasons to target posterior usage and measure diversity explicitly.

Router-logit stabilization in ST-MoE is useful background, but its z-loss is not a guaranteed anti-collapse solution here: a common logit shift can make logsumexp(a)=0 without changing a highly concentrated softmax. A centered-logit penalty directly constrains differences, but it may impose overly uniform per-prefix priors. It is an optional separate ablation, not the recommended first combination.

## Sources and scope

- HiGen equations5-6, AppendixB.4, C.1 andD; the local frozen pair protocol maps the unchanged128-graph split, width128, GPS8,20 mixtures, Adam5e-4 and prefix50 settings. Proposed regularization/architecture are extensions, not exact paper reproduction.
- Existing measurements: loss-diagnostics.json and gating-diagnostics.json in this directory; early step0/64/320 observations in exp/lookup-pair-20261111/results-20261112.json.
- Mixture density background: https://www.microsoft.com/en-us/research/publication/mixture-density-networks/ . The responsibility gradients above are derived directly for this Bernoulli mixture.
- ST-MoE router-stability discussion: https://arxiv.org/html/2202.08906v2 . Sparse routing techniques are motivation, not proof that the same intervention solves this dense output mixture.

No experiment is queued or authorized by this document. It records a concrete proposal for review.
