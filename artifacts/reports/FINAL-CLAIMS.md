# HiGen project: claims for the final report and their blind spots

Written 2026-11-24 from the existing reports; nothing new was run. Strength tags:
**solid** (direct evidence, robust to the selection rule), **reasonable** (consistent evidence, one seed),
**tentative** (suggestive only). All training results are one training seed, SBM unless stated.

## 1. Is the paper reproducible?

**Short answer: partly.** The method is implemented as described and trains to good SBM samples, but
the paper's SBM numbers are not reproduced under an honest protocol, and the gap is about the same size
as the evaluation noise. Only SBM was checked end to end.

| Claim | Strength | Evidence |
|---|---|---|
| The probabilistic model and training objective match the paper (binomial/multinomial formulas, budget split theorem, mixture, connectivity trick) | solid | Numerical checks to about 1e-5 ([docs/higen-paper-vs-code.md](../../docs/higen-paper-vs-code.md) §3) |
| The released code differs from the paper in generation and data handling: argmax/mode decoding instead of sampling, leaf budget overshoot (+7–12 edges per graph), second-node prefix shape bug, batch parent-lookup bug (every graph but the first in a batch reads another graph's coarse context), loss reduction drops exact zeros | solid | Same doc, §4.1–4.5; all have switches in this repo |
| The shipped SBM config is not the paper's config (DFS order, unmasked attention, width 64, lr 4e-4) | solid | §4.8 |
| Paper data differs from shipped data (Enzyme 562 vs 587 graphs; SBM max 187 vs 180 nodes) | solid | §4.11 |
| SBM samples reach roughly real-vs-real quality on degree, clustering and spectral. The best honest single checkpoints are at or near the real-vs-real floor | reasonable | R1 final, independent sample: 3.5 / 51.7 / 40.9 / 6.0 vs floor 3.9 / 49.8 / 41.5 / 6.3 ([protocol-diagnostics](protocol-diagnostics-20261116/REPORT.md)) |
| The paper's row (1.9 / 49.8 / 35.2 / 4.6) is **not** reached by one validation-selected model | solid | Every `single` row is worse, typically 4–6 / 50–52 / 55–60 / 5–7; on the authors' own released split: 4.0 / 51.9 / 60.0 / 4.7 (GraphGPS) |
| The paper's numbers are **plausible**, not suspicious: they lie inside the real-vs-real sampling range, and test-side minima over many checkpoints reach them | reasonable | protocol-diagnostics §1; reproducibility-analysis "Comparison with the published scores" |
| 4-orbit MMD is the hardest metric to reproduce; the same model's 4-orbit score moves by about 9 points between two samples | reasonable | Same reports |
| Applying all fixes helps modestly early on (degree −33 to −43%, orbit −17 to −20% at 4.8k updates), but the batch-lookup fix alone does not improve a 96k-update run | tentative | §6.2–6.3 |

## 2. Is their validation protocol methodologically correct?

**Short answer: no, it is a tuning procedure rather than an independent validation.** This is common
practice inherited from GRAN/SPECTRE-style benchmarks, so frame it as a field-level weakness, not as
misconduct.

| Claim | Strength | Evidence |
|---|---|---|
| The split is the first 80% of files in stored order, not the random split the paper states | solid | Released runner code (§4.6) |
| The validation set is inside the training set: 40/40 SBM and 112/112 Enzyme validation files are byte-identical to training files. It cannot detect overfitting | solid | Archive audit (reproducibility-analysis) |
| Checkpoints are selected **per metric** over hundreds of checkpoints, so a reported row can combine four different models | solid | Released evaluator (§4.7) |
| The evaluator also computes a test-set-minimum row (no evidence it was used for the paper) | solid (that it exists) | §4.7 |
| No repeated training seeds, no error bars, 40 test graphs. Our sampling noise alone is as large as many gaps between methods in Table 1 | solid | Noise measurements in §7 |
| The biased MMD includes a self-similarity term of 1/n + 1/m (50 × 10⁻³ at 40 vs 40), which is why clustering sits near 50 for every model, real data included | solid | leaf-loss audit |
| Overfitting is real and large: on a disjoint split, validation NLL rises from about 1.0 to 3–6, almost entirely in the within-community (leaf) model (train 0.09 vs validation 7.4) | solid | reproducibility-analysis, REPORT.md |
| Yet generation MMDs keep improving while validation NLL rises. NLL is therefore not a usable selection signal, and the overfitting does not produce copies: 0 exact copies of training graphs in 12,432 samples, and no mode collapse | reasonable | [ANALYSIS.md](ablation-backbone/analysis/ANALYSIS.md) §1–3 |
| The released per-metric rule alone brings degree and clustering to paper level, but not 4-orbit or spectral | reasonable | protocol-diagnostics §1 (21–30 checkpoints, not 500, so this understates the rule's optimism) |

Recommended protocol (what we used): shuffled disjoint split, one checkpoint for all metrics chosen on
validation (`single`), the `final` checkpoint reported alongside, the real-vs-real floor reported next to
results, and multiple seeds where affordable.

## 3. Do newer backbones work better?

**Short answer: no newer backbone is better.** GRIT is a working drop-in replacement, not an improvement.
**Updated 2026-11-29:** the GatedGCN+ deficit is mostly a depth effect. With 12 layers it nearly catches
up (see the tuning row), so "attention is essential" is too strong. Say instead that attention substitutes
for depth.

| Claim | Strength | Evidence |
|---|---|---|
| GRIT ≈ GraphGPS on both splits. Late-training means are within the noise: local split 6.1 / 52.1 / 67.0 / 7.3 vs 8.1 / 52.3 / 64.3 / 7.8; released split 7.8 / 53.1 / 77.7 / 6.4 vs 7.0 / 52.1 / 75.3 / 6.5 | reasonable | [REPORT.md](ablation-backbone/REPORT.md) |
| Removing global attention (GatedGCN+) **at the default 8 layers** hurts degree, 4-orbit and spectral MMD under every selection rule and on both splits. 4-orbit late mean is 97–99 vs 64–78 | reasonable | REPORT.md |
| **Tuning (32k-update screen):** GatedGCN+ with 12 layers closes about 60% of the 4-orbit gap (test 105 → 83 vs GraphGPS 69) and nearly all of the degree and spectral gap. No GRIT variant (dropout 0.1, attention dropout 0.2, 12 layers) beats its default | tentative (32k updates, one seed) | REPORT.md, tuning section |
| Over 20 sampling seeds per fixed checkpoint, whether GRIT or GraphGPS "wins" depends on the checkpoint: GRIT is better at the selected checkpoints and worse at the final ones, both significant | reasonable | REPORT.md, seed stability |
| The community attention mask is **not** what gives attention its advantage: GraphGPS without the mask keeps the 4-orbit fit. The mask stabilises node-count control (without it, 3 of 30 evaluations have about 150-node graphs) | reasonable | ANALYSIS.md, 2026-11-24 update |
| GRIT costs more memory (4.3 vs 2.7 GiB peak) for no quality gain | reasonable | REPORT.md, Cost |
| GatedGCN+ trained unstably on the released split (training NLL spikes); it did not on the local split | tentative | REPORT.md, second comparison |
| The cross-community edge predictor equals a uniform-allocation baseline in the attention arms, so swapping the bipartite backbone cannot change it. For SBM this is the right inductive bias | reasonable | ANALYSIS.md §1; reproducibility-analysis |

Suggested wording: "Replacing GraphGPS with GRIT gives equivalent quality at higher memory cost. An
attention-free GatedGCN+ with the same depth degrades structural fidelity, but a deeper GatedGCN+ recovers
most of the gap. Attention (not the attention mask) mainly substitutes for depth."

## 3b. HiGen-m (added 2026-11-29)

| Claim | Strength | Evidence |
|---|---|---|
| HiGen-m on SBM is **not reproduced** and is far worse than HiGen. At its best checkpoint it scores 38 / 70 / 176 / 23, against HiGen's 5.9 / 51.7 / 59.0 / 7.4 and the paper's HiGen-m row of 1.7 / 50.3 / 60.4 / 6.8 | solid (one seed, but the gap is huge) | REPORT.md, HiGen-m section |
| The cause is visible in the samples. The multinomial leaf puts several units on one edge (5% of edges, weights up to 9), so communities end up 25–74 distinct edges short of their budget. Graphs also get too many nodes (164–190 vs 111) and become too sparse | solid | Same |

## 3c. Measurement noise (added 2026-11-29)

| Claim | Strength | Evidence |
|---|---|---|
| One 40-graph sample is noisy. At a fixed checkpoint the coefficient of variation is 20–37% for degree MMD and 8–21% for 4-orbit, so one GraphGPS checkpoint spans degree 4.6–13.2 and 4-orbit 49–91 across seeds | solid | REPORT.md, seed stability |
| Checkpoint selection on three seeds suffers a winner's curse: the selected GraphGPS checkpoint scores 59.0 on 4-orbit when selected but 67.3 averaged over 20 seeds | reasonable | Same |

## 4. Other findings worth presenting

| Finding | Strength |
|---|---|
| Generated graphs have 10–41% too little between-community weight, created at the **coarse** level; the bipartite stage conserves whatever budget it gets | reasonable |
| The main remaining fidelity error is within communities: degree variance 1.4–1.6× the binomial value vs 0.92× in real SBM graphs, which drives degree MMD | reasonable |
| The 20-component mixture collapses to about one effective component. A usage penalty removes the collapse (≈ 20 effective components) but does not improve generation | reasonable |
| More data or weight decay reduces NLL overfitting but makes the generation MMDs worse | reasonable |

## 5. Blind spots

1. **One training seed everywhere.** Sampling seeds (3) do not measure training variance. Backbone gaps
   under about 2× the step-to-step spread should not be read as effects.
2. **SBM plus Enzyme only.**
   - **Enzyme, scored on test 2026-11-24** ([ENZYME_TEST.md](defence-continue-20261124/ENZYME_TEST.md)):
     **not reproduced.** At the best validation-selected checkpoint, degree and clustering EMD are 13–33×
     the real-vs-real level and about 6–7× the paper's values.
   - Enzyme quality is best after only 25–75 of 1,000 epochs and then degrades.
   - The paper's own evaluator gives real-data values 4–14× lower than ours, so absolute numbers do not
     compare directly.
   - **Ego2 and DD2 are still training** (status 2026-11-29):
     - Ego2 is at 67% in job 76477.
     - DD2 crashed at 54% (out of memory during an evaluation while sharing a slice) and was resubmitted
       alone as job 78950.
     - Both already show validation NLL rising since early training. Their best validation MMDs are at
       39k (Ego2) and 27k (DD2) of 294k and 354k steps.
   - Point cloud, the 3-level HiGen-s and the Fréchet metric are not available.
3. **HiGen-m was evaluated only on SBM** (§3b). It was not tested on other datasets or with any fix for the
   multinomial-leaf defect.
4. **Training budget:** 96,000 updates (1,500 epochs local, 1,200 on the released split) against 5,000
   epochs in the released SBM config. The paper does not state its budget.
5. **Preprocessing is re-created.** The released SBM cache is DFS-only. Our Louvain/BFS hierarchies
   match most but not all of the authors' communities.
6. **Evaluation instrument:** only TV-kernel MMD with 40 graphs. No GNN-based metrics, no alternative
   kernels, and no confidence intervals on the paper side.
7. **The fixes were tested only briefly.** All five fixes together were tested only at 4,800 updates;
   only the lookup fix was run to 96k. The fixed model's full-length performance is unknown.
8. **Cause of the cross-edge deficit not isolated** (argmax mixture, binomial mode, or coarse self-loop
   head).
9. **Baselines not rerun.** Table 1 copies baseline numbers from other papers. We cannot say whether HiGen
   beats GRAN, DiGress or SPECTRE under a fair protocol.
10. **Backbone tuning is a coarse 32k-update screen** (six configurations). The winners have not been run to
    96k, and GraphGPS was not tuned the same way.
11. **Scalability and sampling-time claims** of the paper were not checked.
12. **Minor:** GRIT's CUDA scatter kernels are not bit-deterministic after a resume (one reused
    evaluation; it affects no reported result).

## 6. One-slide summary

- HiGen's model is correctly implemented, but the release has several generation and data bugs, plus
  config drift from the paper.
- SBM: samples are close to real-vs-real quality. The paper's exact numbers are not reached by any single
  honestly selected model, but they are within the range that selection and sampling noise produce.
- The validation protocol (validation inside training, per-metric best of about 500 checkpoints, one seed,
  40 test graphs) is not an independent validation.
- Backbones: GRIT ≈ GraphGPS. GatedGCN+ without attention is worse at 8 layers, but mostly recovers at 12.
  The mask stabilises generation but is not the source of the gain.
- HiGen-m on SBM fails: multinomial leaves stack edges and inflate node counts.
- Enzyme is not reproduced, and it degrades after about 100 of 1,000 epochs. Ego and Protein show the same
  early overfitting.
