# Enzyme: test-set results of the defence runs

**Status:** completed 2026-11-24 (job 76477, `enzyme_test_eval.py`, 5,817 s on CPU). One training seed.
This is a paper-aligned run with documented departures, **not a reproduction** of the HiGen paper's
Table 1. Protocol: [docs/defence-continue-20261124/PROTOCOL.md](../../../docs/defence-continue-20261124/PROTOCOL.md).

## Setup in one paragraph

- **Runs:** two Enzyme runs from 2026-11-14 (`defence-20261114`):
  - **control**: the original objective, W&B `61782b27`;
  - **penalty**: the original objective plus a mixture-usage term (0.01) and an entropy term (0.01),
    W&B `c37690f1`.
- **Shared settings:** HiGen with Bernoulli leaves and the GraphGPS backbone (8 layers, width 128), with
  the corrected parent lookup. 45,000 updates, which is 1,000 epochs at batch 8 (the authors' config).
- **Split:** shuffled with seed 1234 into 360 train, 90 validation (disjoint) and 112 test graphs. The
  archive has 562 graphs; the paper says 587.
- **Scoring:** each of the 40 evaluations saved 3 sampling seeds × 90 graphs. These are now scored
  against the test set with the paper's Enzyme metric, a Gaussian-EMD kernel (Deg., Clus., Orbit).
  Spectral is also reported. Checkpoints were selected on validation only.
- **Checks:** recomputing the validation EMD reproduced the training-time values exactly (difference 0.0),
  and the summary was attached to both W&B training runs.

## Results

Test Gaussian-EMD MMD, mean ± std over 3 sampling seeds. "×" is the ratio to the real-vs-real
mean (random 90-graph training subsets against the 112 test graphs, 20 draws).

| Row | Step | Degree | Clustering | Orbit | Spectral |
|---|---|---|---|---|---|
| Real vs real, mean [95% range] | | 0.0064 [0.0018, 0.0119] | 0.0110 [0.0052, 0.0217] | 0.0051 [0.0006, 0.0127] | 0.0200 [0.0197, 0.0203] |
| Control, `single` (validation EMD rank-sum) | 1,125 | 0.210 ± 0.036 (×33) | 0.348 ± 0.041 (×32) | 0.0117 ± 0.0030 (×2.3) | 0.0208 |
| Control, `final` | 45,000 | 0.443 ± 0.017 (×69) | 0.482 ± 0.036 (×44) | 0.0186 ± 0.0016 (×3.6) | 0.0216 |
| Penalty, `single` (validation EMD) | 3,375 | 0.091 ± 0.006 (×14) | 0.224 ± 0.002 (×20) | 0.0127 ± 0.0029 (×2.5) | 0.0206 |
| Penalty, `single` (validation TV), same as min-NLL | 2,250 | 0.082 ± 0.007 (×13) | 0.276 ± 0.032 (×25) | 0.0069 ± 0.0011 (×1.4) | 0.0207 |
| Penalty, `final` | 45,000 | 0.573 ± 0.019 (×90) | 0.526 ± 0.009 (×48) | 0.0456 ± 0.0011 (×9) | 0.0209 |
| Paper HiGen (Table 1) | | 0.012 | 0.038 | 7.2e-4 | – |
| Paper HiGen-m (Table 1) | | 0.027 | 0.157 | 1.2e-3 | – |
| Paper "training set" (Table 6) | | 0.0011 | 0.0025 | 3.7e-4 | – |

For control, every selection rule except minimum NLL picks step 1,125, the first evaluation. The best
test value over all 40 steps (test-selected, for scale only) equals the `single` row for control, and is
0.082 / 0.224 / 0.0069 for penalty.

![Enzyme test dynamics](enzyme-test-dynamics.png)

## Findings

1. **Enzyme is not reproduced.**
   - At the best validation-selected checkpoint, generated graphs are 13–33× further from the test set
     than real graphs on degree, and 20–32× on clustering.
   - In absolute terms the best degree (0.082) is 7× the paper's HiGen value and the best clustering
     (0.224) is 6×.
   - Only the orbit metric is near real-vs-real level, and only at the earliest checkpoints.
2. **The absolute numbers are not directly comparable with the paper.** The paper's "training set" row
   (Table 6) is 4–14× lower than our real-vs-real reference.
   - Their evaluator settings evidently differ: sample sizes, kernel bandwidth, or the reference set.
     None of these is stated.
   - Normalising each by its own real-data row, the paper's HiGen sits at about ×11 (degree), ×15
     (clustering) and ×2 (orbit).
   - Our best penalty checkpoint is at ×13, ×25 and ×1.4; our best control checkpoint at ×33, ×32 and ×2.3.
   - On that relative scale the penalty run's early checkpoint is roughly at the paper's level for
     degree and orbit, and worse on clustering. This is a rough comparison: the reference rows were
     computed differently.
3. **Training far past about 100 epochs only hurts.**
   - Degree and clustering are best in the first 2–4 evaluations (25–75 epochs). They jump to a much
     worse plateau by about 5,000 updates (about 110 epochs) and stay there for the remaining 900 epochs.
   - Validation NLL rises from about 0.71 at 3,375 to 1.74 at 45,000, starting at the same point. This is
     the same overfitting pattern as on SBM, only much earlier.
   - For control, the best checkpoint is the first one evaluated, so an even earlier one might be better.
     That cannot be checked without retraining.
4. **Validation tracks test closely** (dotted vs solid curves). Choosing on the disjoint validation set
   reliably finds the good checkpoints here. The gap to real data is not a selection effect.
5. **The mixture-usage penalty helps at the early checkpoints:** degree 0.08–0.09 vs 0.21, and
   clustering 0.22–0.28 vs 0.35. By the end both arms are equally bad. One seed; the gap at the selected
   checkpoints is several sampling standard deviations.
6. **Spectral EMD carries no information on Enzyme.** Every model and every real-data subset scores
   0.0206–0.0216 against a real-vs-real value of 0.0200. The paper does not report it for Enzyme either.

## Caveats

- One training seed per arm. The three sampling seeds do not measure training variance.
- 562 graphs instead of the paper's 587. Our split is not the authors'; their Enzyme archive validation
  overlaps training.
- The training budget (1,000 epochs) and batch size (8) come from the authors' config. The paper does not
  state them. Our results suggest that a much shorter run, or early stopping, is needed on this split.
- The EMD bandwidth and the generated-sample count (90 per seed) follow the repository's evaluator.

## Files

- Results: `exp/defence-continue-20261124/enzyme-test/enzyme-{control,penalty}.json`, `real_vs_real.json`.
  The Piz copy is under `exp/defence-continue-20261124/results/enzyme-test/`.
- Summary and plot: [summary.json](summary.json), [enzyme-test-dynamics.png](enzyme-test-dynamics.png).
- Scripts: `scripts/agent/exp/defence-continue-20261124/{enzyme_test_eval.py,summarize_enzyme.py}`.
