# Model-behaviour analysis: SBM backbone ablation (local split)

**Scope:** the three trained arms of Piz job 75398 (GraphGPS, GRIT, GatedGCN+). They used seed 1234
and the local disjoint 128/32/40 split. Main results:
[../REPORT.md](../REPORT.md). This is a post-hoc analysis of one training seed. It is not a
reproduction of the HiGen paper.

**Questions:** how well do the models reproduce the SBM distribution, do they memorise or collapse,
where does the overfitting live, and which failure modes drive the noisy MMD curves?

## What was analysed

| Source | Content |
|---|---|
| 9 checkpoints downloaded from Piz (hashes verified) | Per arm: early (3.2k), selected (`single` rule: GraphGPS 60.8k, GRIT 64k, GatedGCN+ 25.6k) and final (96k) |
| Local recomputation | Per-graph NLL on train/validation/test for all 9 checkpoints. Train/validation NLLs match the server values to 4 decimals, which confirms that local loading is correct. |
| Local samples (RTX 3060 Ti) | Selected checkpoints: 192 graphs (3 seeds × 64, released sampler) and 96 graphs (3 × 32, ancestral sampler). All 9 checkpoints: 8 size targets × 8 repeats for conditional diversity. |
| Server-saved samples | 120 graphs at each of 30 evaluations per arm (10,800 graphs), for dynamics and for the early and final checkpoints |
| Real graphs | 128 train, 32 validation, 40 test graphs from the same split, measured identically, as baselines |

Every generated graph is conditioned on a *size target* (node count and edge count) copied from a
random training graph (`stat_HG_pmf.sample2`). Matching sizes is therefore by design and is not evidence
of memorisation.

## Summary

1. **No memorisation of graphs and no mode collapse.** Of 12,432 generated graphs, none is isomorphic
   to a training or held-out graph, and all graphs within a sample are distinct. Samples with the same
   size target are as different from each other as distinct real graphs of that size. Structural
   similarity to training graphs is *lower* than for real held-out graphs. Recall and coverage are high
   (0.71–0.88).
2. **The NLL overfitting is local and mostly harmless for sampling.** Train-vs-held-out NLL diverges
   (0.2 vs 3–6), but nearly all of the gap is in the *within-community edge* model. In GraphGPS and GRIT, its NLL
   is 0.12 on train vs 7.1–7.2 on held-out. The community level and, in the attention arms, the
   between-community edges do not overfit. Generation quality plateaus from about 15k updates on rather
   than collapsing. The model overfits the likelihood of exact edge sets, not the generated
   distribution.
3. **In the attention arms the between-community edge model is pair-agnostic.** In GraphGPS and GRIT,
   per-graph between-community NLL is identical across the two backbones and across training (max
   difference below 0.001 per graph from 3.2k to 60.8k). The predictor never learns pair-specific
   information, so **swapping the bipartite backbone cannot change it.** For SBM this is the right
   inductive bias, because between-community edges are i.i.d. GatedGCN+ learns pair-specific scores and
   overfits them (train 0.11 vs test 0.54 at 25.6k and 1.86 at 96k).
   **Update 2026-11-23, confirmed 2026-11-24:** the GraphGPS no-mask control (jobs 76201 → 76338,
   completed) shows the same fixed values (train 0.278 / validation 0.276 at all 30 evaluations). The community mask
   is therefore **not** what makes the predictor pair-agnostic; the property goes with having global
   attention. The earlier hypothesis that the mask caused it is withdrawn.
4. **The main fidelity failures are within communities.**
   (a) **Over-dispersed within-community degrees:** variance is 1.4–1.6× the binomial (SBM) value in
   generated graphs, against 0.92× in real graphs. This raises degree std (3.4–3.5 vs 2.9) and
   clustering, and tracks degree MMD across evaluations (r = 0.72–0.84).
   (b) **Slightly too sparse communities:** within-community density is 0.278–0.297 against 0.302–0.307,
   and tracks spectral MMD (r = −0.61 to −0.78).
   (c) **More communities with out-of-range sizes:** 3.7–3.8 communities per graph against 3.55, and
   20–41% of graphs have a community outside 20–40 nodes, against 11–18% for real graphs.
5. **These failures fluctuate strongly between checkpoints.** The SBM-valid fraction jumps between
   15% and 93% from one evaluation to the next. This is the mechanism behind the noisy MMD curves and
   the reason checkpoint selection matters.
6. **The sampler is not the problem.** At equal sample counts, the released argmax-mixture sampler
   and the paper's ancestral sampler give the same MMDs within seed noise and the same diversity.
7. **Backbones:** GraphGPS and GRIT behave almost identically, as expected from finding 3. GatedGCN+
   has the lowest precision and density (0.62 / 0.34) and the weakest spectral gap and 4-orbit fit. It
   also drifts most after its best checkpoint: by 96k, precision is 0.43, coverage 0.42 and 4-orbit MMD
   114. It lacks both global attention and the community mask. The no-mask control (update below)
   shows that the overfitting between-community model and the 4-orbit deficit go with the missing
   attention, not the missing mask.

## 1. Likelihood: where the overfitting lives

![Likelihood](fig-3-likelihood.png)

Mean per-graph NLL by component (local recomputation):

| Arm, checkpoint | Split | Total | Coarse (community graph) | Leaf within-community | Leaf between-community |
|---|---|---|---|---|---|
| GraphGPS 3.2k | train / test | 1.02 / 1.07 | 0.11 / 0.14 | 1.65 / 1.69 | 0.278 / 0.309 |
| GraphGPS 60.8k | train / test | 0.22 / 3.74 | 0.04 / 0.07 | 0.12 / 7.09 | 0.278 / 0.309 |
| GRIT 64k | train / test | 0.22 / 3.78 | 0.04 / 0.08 | 0.12 / 7.17 | 0.278 / 0.309 |
| GatedGCN+ 25.6k | train / test | 0.33 / 3.66 | 0.04 / 0.10 | 0.52 / 6.68 | **0.106 / 0.536** |
| GatedGCN+ 96k | train / test | 0.18 / 5.66 | 0.04 / 0.09 | 0.22 / 9.38 | **0.110 / 1.855** |

- The within-community model memorises the exact edge sets of training communities: their NLL drops
  14-fold while held-out NLL rises 4-fold. The model becomes very confident about *which* edges exist
  in training communities. That does not make it copy them when sampling (section 2), because sampling
  conditions on its own partial outputs, which quickly differ from any training graph.
- The validation and test NLL distributions are the same. The 32 held-out validation graphs are
  representative, so the validation-based checkpoint selection is not biased by the split.
- Held-out NLL does not depend on graph size (right panel). The overfitting affects all graph sizes.
- Masked arms: the between-community NLL is fixed. Per graph, GraphGPS and GRIT agree to within 2e-4
  (train) and 1e-3 (test), and GraphGPS 3.2k and 60.8k agree to within 2e-4. The value is a function of
  community sizes and edge counts only, consistent with a uniform allocation of the known number of
  between-community edges over candidate pairs. The bipartite backbone has no measurable influence on
  it.

## 2. Memorisation and novelty

| Probe | Result |
|---|---|
| Exact copies of training graphs (WL hash + VF2 isomorphism) | 0 of 10,800 server samples and 0 of 1,632 local samples |
| Exact copies of held-out graphs | 0 |
| WL structural similarity to the nearest training graph, minus to the nearest test graph | +0.002 to +0.011 for generated graphs, against +0.014 for real held-out graphs (fig. 2). Generated graphs are not pulled towards training graphs. |
| Near-copies (similarity to train above the 95th percentile of real held-out graphs, where 5% is expected by chance) | 0–6.7% (GraphGPS 96k: 6.7%; selected checkpoints 0.5–3.1%) |
| Uniqueness within each sample set | 100% for every checkpoint and sampler |

## 3. Diversity and collapse

![Diversity](fig-4-diversity.png)

| Arm at selected step | Precision | Recall | Density | Coverage | Mean pairwise WL similarity |
|---|---|---|---|---|---|
| Real test vs real train (reference) | 0.93 | 0.97 | 0.87 | 0.69 | 0.643 (test), 0.650 (train) |
| GraphGPS 60.8k | 0.84 | 0.85 | 0.54 | 0.75 | 0.647 |
| GRIT 64k | 0.74 | 0.78 | 0.50 | 0.85 | 0.660 |
| GatedGCN+ 25.6k | 0.62 | 0.71 | 0.34 | 0.88 | 0.649 |

Precision, recall, density and coverage (Naeem et al. 2020, k = 5) are measured against the 72
held-out real graphs, in a standardised 14-feature descriptor space (size, degrees, clustering,
spectral gap, Louvain community statistics).

- **No unconditional collapse.** Recall and coverage are high, and the pairwise similarity of
  generated graphs equals that of real graphs. A collapsing model would show low recall and coverage
  and high pairwise similarity.
- **No conditional collapse.** For 8 fixed size targets with 8 samples each, the within-target WL
  similarity is 0.67–0.70 at every checkpoint and for both samplers. Distinct real graphs of the same
  size give 0.69, and every repeat is non-isomorphic. The model does not return a fixed graph for a
  given target.
- **The weakness is fidelity, not diversity.** Precision and density are below the real reference.
  Generated graphs spread over the real support but sit in lower-density regions of it, which is what
  the within-community failures in section 4 produce. The descriptor PCA (fig. 4, right) shows the
  generated cloud overlapping the real one, slightly shifted along the degree-spread direction.

## 4. Distribution fidelity

![Distribution](fig-1-distribution.png)

| Graphs | SBM-valid | p_in | p_out | Communities | Graphs with a community outside 20–40 nodes | Degree dispersion | Degree std | Clustering | Spectral gap |
|---|---|---|---|---|---|---|---|---|---|
| real train | 80% | 0.307 | 0.0117 | 3.52 | 11% | 0.92 | 2.92 | 0.278 | 0.038 |
| real test | 78% | 0.302 | 0.0108 | 3.55 | 18% | 0.92 | 2.90 | 0.274 | 0.036 |
| GraphGPS 3.2k | 25% | 0.256 | 0.0059 | 4.17 | 75% | 1.84 | 3.87 | 0.290 | 0.047 |
| GraphGPS 60.8k | 63% | 0.297 | 0.0088 | 3.76 | 37% | 1.37 | 3.49 | 0.291 | 0.038 |
| GraphGPS 96k | 49% | 0.269 | 0.0066 | 3.62 | 48% | 1.36 | 3.25 | 0.274 | 0.034 |
| GRIT 3.2k | 46% | 0.268 | 0.0049 | 3.76 | 54% | 1.65 | 3.56 | 0.301 | 0.036 |
| GRIT 64k | 59% | 0.285 | 0.0089 | 3.72 | 41% | 1.54 | 3.48 | 0.288 | 0.042 |
| GRIT 96k | 50% | 0.277 | 0.0067 | 3.65 | 46% | 1.59 | 3.57 | 0.295 | 0.035 |
| GatedGCN+ 3.2k | 21% | 0.244 | 0.0054 | 3.98 | 79% | 1.79 | 3.61 | 0.287 | 0.035 |
| GatedGCN+ 25.6k | 75% | 0.278 | 0.0042 | 3.78 | 20% | 1.51 | 3.42 | 0.293 | 0.018 |
| GatedGCN+ 96k | 63% | 0.271 | 0.0033 | 3.58 | 29% | 1.62 | 3.65 | 0.302 | 0.012 |

**How each measure is computed:**
- Densities (p_in, p_out), community counts and sizes use a Louvain partition of each graph.
- The model's own partition gives the same picture (`summary.json`, `*_model` fields).
- SBM-valid is SPECTRE's Wald test (generator p = 0.3 / 0.005, 2–5 communities of 20–40 nodes),
  applied to that partition. SPECTRE fits the partition with graph-tool instead, so absolute validity is
  lower here: real graphs pass only 78–80%. **Compare generated graphs with the real rows, not with
  100%.**
- Degree dispersion is within-community degree variance divided by the binomial variance.

**Main failure: degree over-dispersion.** Inside communities, generated node degrees vary 1.4–1.6×
more than a uniform SBM block allows. Real graphs sit at 0.92×, as the generator implies. The
autoregressive within-community model concentrates edges on some nodes. This is the clearest
qualitative difference from the real data, and no checkpoint or backbone removes it.

GatedGCN+ also places too few edges between communities (p_out 0.004 vs 0.011), giving a smaller
spectral gap (0.018 vs 0.036).

**Size targets** are followed closely but not exactly:
- GraphGPS and GRIT reach edge counts within about 2% (about +11 edges) and node counts within 5–6%.
- GatedGCN+ overshoots nodes by 7.8% and undershoots edges, which lowers its mean degree.

## 5. Behaviour during training

![Dynamics](fig-2-dynamics.png)

- **Early phase (to about 10k updates):** all arms start with too many, too sparse and badly sized
  communities (SBM-valid 21–46% at 3.2k). At 3.2k, GRIT is furthest ahead on validity, density, community
  count and dispersion, matching its better early MMDs.
- **After about 10k updates:** generation quality stops improving even though NLL keeps diverging.
  The SBM-valid fraction, community density and 4-orbit MMD then fluctuate from one evaluation to the
  next with no trend.
- **The fluctuations are the MMD noise.** Across the 30 evaluations of each arm:

| Correlation with validation MMD | Degree | Clustering | 4-orbit | Spectral |
|---|---|---|---|---|
| Degree dispersion: GraphGPS / GRIT / GatedGCN+ | 0.72 / 0.84 / 0.78 | 0.42 / 0.65 / 0.42 | 0.60 / 0.52 / −0.11 | −0.10 / 0.09 / 0.14 |
| Within-community density: GraphGPS / GRIT / GatedGCN+ | −0.22 / −0.21 / −0.69 | −0.47 / −0.05 / 0.41 | −0.48 / 0.03 / 0.54 | −0.72 / −0.61 / −0.78 |

## 6. Sampler: released vs ancestral

![Sampler](fig-5-sampler.png)

The released code chooses the highest-weight mixture component, while the paper (Algorithm 2) samples
it. Test MMD ×1000 at 32 graphs per seed × 3 seeds:

| Arm | Sampler | Degree | Clustering | 4-orbit | Spectral | SBM-valid |
|---|---|---|---|---|---|---|
| GraphGPS 60.8k | released | 8.7 ± 3.2 | 58.5 ± 0.3 | 73.3 ± 12.5 | 7.0 ± 0.4 | 63% |
| GraphGPS 60.8k | ancestral | 7.4 ± 1.6 | 57.9 ± 0.6 | 65.5 ± 15.3 | 7.4 ± 1.2 | 61% |
| GRIT 64k | released | 5.4 ± 1.9 | 56.8 ± 0.5 | 63.3 ± 10.2 | 8.0 ± 1.0 | 59% |
| GRIT 64k | ancestral | 5.6 ± 1.1 | 58.2 ± 1.2 | 58.5 ± 2.1 | 7.3 ± 0.5 | 49% |
| GatedGCN+ 25.6k | released | 6.6 ± 1.2 | 58.8 ± 1.3 | 82.6 ± 11.4 | 9.9 ± 0.7 | 75% |
| GatedGCN+ 25.6k | ancestral | 7.2 ± 0.4 | 59.4 ± 1.1 | 73.7 ± 12.0 | 8.5 ± 1.5 | 65% |

The two samplers are indistinguishable within seed noise. Diversity is also identical: 100% unique,
with the same conditional similarity. The argmax-mixture shortcut neither causes collapse nor explains
the fidelity gaps.

**Note on MMD values.** These use 32 graphs per seed, while training-time evaluations used 40. The
TV-MMD estimator includes self-pairs, so its value depends on the number of generated graphs
(clustering MMD falls by about 16 ×1000 from 32 to 64 graphs per seed). Absolute MMDs are comparable
only at equal sample counts. Every comparison in this section uses equal counts.

## 7. Examples

![Examples](fig-6-examples.png)

Adjacency matrices are ordered by community. Generated graphs have clean block structure, sparse
off-block edges and plausible community counts. Their within-block patterns look slightly more uneven
than the real ones, matching the dispersion finding. Banding along the diagonal is **not** a generation
artifact: the normalised distance between endpoints of within-community edges in BFS order is
0.229–0.243 for generated graphs and 0.242–0.245 for real graphs.

## Implications

- **For the backbone ablation:** in the attention arms, the bipartite backbone swap is
  likelihood-inert. GRIT-vs-GraphGPS differences can only come from the parent (context) backbone. The
  GraphGPS no-mask control separates attention from mask; see the update below.
- **For improving HiGen on SBM:** the gap is in within-community generation (degree heterogeneity
  and density), not in community structure, memorisation or diversity. Regularising the leaf community
  model (dropout or weight decay on that module, or earlier stopping driven by structural validity)
  targets the one component that overfits. The other levels already generalise.
- **For checkpoint selection:** structural statistics (dispersion, p_in, SBM-valid) track the MMDs
  closely and are cheap to compute. A selection rule using them would be less noisy than four
  40-sample MMDs.

## Update 2026-11-24: GraphGPS no-mask control (completed)

GraphGPS without the community attention mask, trained on the identical data stream (verified against
job 75398 every 64 updates, 1,501 checks). Job 76201 stopped at 79,936 updates on the 2026-11-22 disk
quota failure; job 76338 resumed from step 67,200 and completed all 96,000 updates and 30 evaluations
(2026-11-23 21:50 UTC, exit 0). The replayed losses equal the first attempt's exactly, so the reused
evaluations at 70,400–76,800 belong to the same trajectory. W&B run `3b7b2d09`. Plot:
[../mask-control-dynamics-final.png](../mask-control-dynamics-final.png); selection:
[../checkpoint-selection-mask-control.json](../checkpoint-selection-mask-control.json).
The 2026-11-23 partial version of this section (24 evaluations, mean over 38.4k–76.8k) is superseded.

| All 30 evaluations | `single` step | Test Deg / Clu / Orb / Spec at `single` | Mean test MMD over the 16 evaluations 48k–96k: Deg / Clu / Orb / Spec | Mean nodes per sample, 48k–96k |
|---|---|---|---|---|
| GraphGPS (mask) | 60,800 | 5.9 / 51.7 / 59.0 / 7.4 | 8.1 / 52.3 / 64.3 / 7.8 | 114.7 |
| GraphGPS no-mask | 96,000 | 5.5 / 51.7 / 60.6 / 6.5 | 14.5 / 53.0 / 62.2 / 11.5 | 123.5 |
| GRIT (mask) | 64,000 | 4.6 / 50.5 / 58.2 / 6.9 | 6.1 / 52.1 / 67.0 / 7.3 | 114.2 |
| GatedGCN+ (no attention, no mask) | 25,600 | 8.3 / 52.8 / 81.1 / 9.1 | 11.3 / 55.1 / 99.5 / 11.0 | 114.3 |

- **The pair-agnostic between-community predictor is not caused by the mask.** Without the mask,
  GraphGPS still has train 0.278 / validation 0.276 at all 30 evaluations, exactly like the masked arms.
- **The 4-orbit deficit of GatedGCN+ goes with the missing attention.** No-mask GraphGPS matches masked
  GraphGPS on 4-orbit MMD (62.2 vs 64.3 late average; GatedGCN+ 99.5).
- **Removing the mask makes GraphGPS intermittently unstable.** Three of its 30 evaluations (25.6k,
  35.2k, 60.8k) are catastrophic: test degree MMD about 49 and spectral MMD 29–36. At those
  checkpoints the generated graphs have 148–157 nodes, against about 115 for the masked arm, on the same
  edge budget. Within-community density falls to 0.17–0.18. No catastrophic evaluation follows
  60.8k, but milder oversizing persists: 5 other late evaluations have 126–130 nodes, and the late
  means of degree (14.5 vs 8.1) and spectral MMD (11.5 vs 7.8) stay well above the masked arm's.
  The coarse-level validation NLL also jumps once, at 92.8k (0.35 against 0.06–0.10 otherwise).
- **At a good checkpoint the no-mask arm equals the baseline.** Validation rank-sum selects the last
  step (96k), whose test MMDs match the masked arm's selected checkpoint. Which no-mask checkpoint is
  good is less predictable, though. The mask therefore mainly stabilises node-count control; it does
  not raise the best-case quality.
- One training seed; the spike frequency is not estimated.

## Caveats

- One training seed and one split.
- The near-copy test uses hashed WL subtree histograms, a coarse structural similarity. Exact-copy
  detection is complete (isomorphism).
- SBM validity uses Louvain or the model's own partition instead of graph-tool inference.
- Local samples use different sampling seeds from the training-time evaluations. Early and final
  checkpoint rows use the 120 server samples (40 per seed); selected rows use 192 local samples.

## Reproduction

| Step | Script (`scripts/agent/exp/backbone-ablation/analysis/`) | Output |
|---|---|---|
| Load checkpoints, losses, samples | `generate_local.py` | `exp/ablation_backbone/analysis-20261122/local/` |
| Per-graph features | `extract_features.py` (uses `graph_analysis.py`) | `.../features/{reference,server,local}.pkl` |
| Tables and figures | `summarize.py` | `summary.json`, `fig-*.png` (this folder) |

The checkpoints and evaluations downloaded from Piz are in `exp/ablation_backbone/analysis-20261122/piz/`.
The generation log is `.../generate.log`.
