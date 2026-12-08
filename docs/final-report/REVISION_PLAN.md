# Final report revision plan

Target: `artifacts/reports/final-report/gdl_report.tex` (compiled: 9 pages, needs 4–8 pages without references).
Style reference: IE2027-Glasses-Blinks paper (neutral verbs, one idea per paragraph, one number per claim, metrics defined before results, a separate Limitations section).

Status (2026-12-08): implemented in `gdl_report.tex`. It compiles to 8 pages: 7 of text and 1 of references.

Author decisions (2026-12-08):
1. Keep one footnote link to the repository.
2. Keep Extension III and explain why its setup differs.
3. Keep Protein and Ego in the main text.
4. HiGen-m failure is a secondary finding (not in the abstract).
5. Figures may be regenerated, added or removed.

What changed beyond the plan:
- New figures, all from saved results: `figures/noise.pdf`, `figures/backbone.pdf` and `figures/regimes.pdf`, drawn by `scripts/agent/report/final-report/make_figures.py`, plus a TikZ diagram of HiGen generation.
- The old figure files are no longer used by the report but remain in `figures/`.
- Corrected claims found while checking the sources: the generation-fix gains are described as the same size as the sampling noise; simple baselines lose to HiGen on small-world clustering; the Protein comparison and the HiGen-m edge deficit were corrected.
- Second review round (2026-12-08):
  - Dataset names are in italics via the `\ds{}` macro.
  - Bold summary sentences were rewritten as normal text.
  - Research questions RQ1–RQ5 are defined in the Introduction, used in the extension titles, and answered as a list in the Discussion.
  - Equation 2 symbols are explained.
  - The Figure 2 labels were fixed, with the backbone shown by a legend.
- Added four references: Gretton et al. 2012, Hočevar and Demšar 2014, Thompson et al. 2022, Pineau et al. 2021.

---

## Part 1. Problems, grouped

### G1. Abstract and introduction say too much, and in the wrong order
1. The abstract has 274 words. It lists all five bugs, three evaluation defects, flag-like names (`HiGen-m`), and numbers for each extension. It has no motivation sentence and no final takeaway.
2. The introduction's contribution list repeats the abstract and already gives results ("resolve the paradox", "recover substantial quality").
3. The introduction never gives a clear one-line verdict: did the reproduction succeed? (The course template asks for this.)
4. The research questions of the three extensions are not stated as questions anywhere.

### G2. Lab-notebook details (in-work information)
1. Branch names in Table 2 (`paper-fixes`, `permutation`, `new-datasets`, column "Study / Branch").
2. Cluster and infrastructure: `piz`, MIG slices `1g.24gb` / `2g.48gb`, W&B, "cryptographic hashes every 64 updates", "1,500 barriers".
3. Run and experiment names: `R1`, `Ego2`, `DD2`, `permutation-ablations trained 76 models`, `new-datasets (18 models)`, "defence runs", "legacy split", "three reused HiGen BFSDC models".
4. Seed values and RNG offsets: 1234–1236, 5678–5680, 6578–6580, 7678–7680, 9101–9103, offsets 2718 / 7001, "SC0 A/B".
5. Selection-rule names in monospace: `single`, `final`, `released`, `min-NLL`, `latest`, `single_emd`.
6. Config flags and class names: `fix_parent_lookup`, `gen_sampler: ancestral`, `leaf_stop_inclusive`, `fix_gen_prefix_block`, `fix_loss_reduction`, `CustomGatedGCN+BiasedTransformer`, `PartBern`, `NumEdges`.
7. Over-precise statistics: "clearing it by 0.000088", "prespecified 0.005 margin", macOS version differences, sample graph IDs `sbm150` / `sbm145`.
8. Figure titles carry the same information: "W&B history to step 96,000, seed 1234", "Enzyme defence runs (1,000 epochs, seed 1234)", "single_emd checkpoint", "Primary terminal checkpoint", "Realized training-cache strength".

### G3. References to code and files
`model_higen.py:606`, `utils/loss.py`, `SBM.yaml`, `SBM.zip`, `enzyme.zip`, `graphs[:num_dev]`, `parent_graph.x[g_batch.part_id]`, `parent_node_id`, the authors' repository URL in the text, and the "Study records" link to our own repository at a commit hash.
Open question: the template asks for one link to our code. Proposal: keep exactly one footnote with the repository URL and remove everything else.

### G4. Metrics and protocol are used but never defined
1. MMD is never defined. The four graph statistics (degree, clustering, 4-orbit, spectral) are not described.
2. Five different estimators appear with no explanation of why: GRAN TV-MMD ×10³, Gaussian EMD-MMD, PSD TV-MMD², Wasserstein-1, and unscaled TV-MMD in the ordering study.
3. Other quantities appear without definition: teacher-forced NLL (coarse / leaf / bipartite), conditional edge loss, unique isomorphism classes, coverage, coefficient of variation, "composite MMD ratio", "effective components", Adjusted Rand Index.
4. Core protocol terms are not introduced before use: real-vs-real reference ("floor"), single-checkpoint selection by validation rank-sum, final checkpoint, per-metric selection, sampling seed vs training seed, winner's curse.
5. Other terms used without introduction: BFSDC, DFS, Louvain, RRWP, SignNet, RWSE, PSD, "arms", "parent/bipartite roles", "connected-prefix constraint", "all-level shuffle", "topology-grouped split".

### G5. Language
1. Too many parentheses: about 330 `(` in the source. Most hold numbers ("($3.48$–$3.78$ vs. $3.95$)"), side remarks, or nested lists.
2. Slash-separated number tuples ("1.90 / 49.80 / 35.20 / 4.60") inside sentences.
3. Long sentences (often 40–70 words) with several clauses and em-dashes.
4. Strong or emotional words: "comprehensive", "line-by-line", "severe", "catastrophically", "stark contrast", "slashes", "crucially", "field-wide", "critical blind spot".
5. Too much markup: 91 `\textbf`, 106 `\texttt`. Bold is used inside running text as emphasis.
6. Mixed number styles: `96k`, `96\text{k}`, `$96,000$`.
7. Different voices across sections: Extension II is procedural and dense, Extensions I and III use bold numbered lists, Section 5.1 uses bold paragraph heads.

### G6. Structure and storytelling
1. Section 3 "Methodology and Code Audit" mixes the method description with findings. Table 1 sits in Methodology but contains results ("drops coarse NLL by 21%").
2. Section 4 mixes three different setups (paper-matched GPU runs, CPU ordering study, CPU width-64 multinomial study) in single paragraphs.
3. Section 5.1 has five dense paragraphs. Their order jumps between protocol variance, HiGen-m, fidelity fixes, the NLL paradox, and other datasets.
4. No extension opens with a question and closes with a one-sentence answer.
5. Extension III uses a different model, leaf type, width, and metric (PSD MMD²) than everything else. The reason is not explained, so its results cannot be compared with the rest.
6. Limitations exist only inside Extension II. There is no general Limitations section.
7. The conclusion mostly repeats the results. The "Recommendations" list (the most useful output) is hidden at the end.
8. Related work lists methods but does not say how each relates to what we test. Reproducibility and evaluation work is represented by one citation only.

### G7. Too many experiments in the main text
1. Table 3 (SBM) has 20 rows and five different comparisons, with arrows inside cells ("5.9→7.2").
2. Table 5 (backbones) has 20 rows in four blocks. The tuning block has a wrong cell ("do=0.1" in the Step column).
3. Table 4 mixes Gaussian EMD and TV-MMD and different training steps in one table.
4. Side studies that weaken the main line: the 4.8k factorial, weight decay / 10× data, mixture entropy penalty, coverage audit, over-dispersion correlation, the 3-layer GRAN, the post-hoc DFS GRAN, the connected-prefix BFSDC fit, the partial-ordering curve, IMDB tensor reorder counts.

### G8. Figures and tables
1. All figures are at `\columnwidth`. The 3×4 backbone grid and the 1×4 seed-stability plot cannot be read at that size.
2. The likelihood figure caption says overfitting is "confined to the within-community leaf model", but the figure shows total per-graph NLL, not a split by level. The caption and the figure do not match.
3. Figure suptitles and axis labels contain in-work wording (see G2.8).
4. Table 7 column "Bin/Wgt E" is cryptic.
5. Preamble hacks shrink title and float spacing to fit the page limit. After cutting content, these should not be needed.

### G9. Internal inconsistencies to fix during the rewrite
1. The abstract says HiGen "reaches the real-vs-real floor", but Section 5.1 says the honestly selected checkpoint does not (degree 4.86, orbit 57.1 vs 3.95 / 42.2).
2. The conclusion says 12-layer GatedGCN+ "recovers most of the global-attention benefit at lower memory cost". Results say it still lags on orbit and spectral, and memory is 2.6 vs 2.7 GiB, almost equal.
3. Leaf overshoot is reported as +12.2→+7.8 (Table 1), +9.6→+7.6 (text), and "+7 to +12" (bullet).
4. "Seven datasets" is followed by a list that counts differently (four benchmarks plus "five cohorts across three families").
5. Protein/DD text attributes the 4-orbit result 13.46 to the "early" checkpoint at step 8,850, but the table puts it at step 26,550.
6. The abstract says HiGen-m "fails completely", while results show a partial repair without retraining.
7. "Five material ways" vs Table 1, which lists five fixes plus config drift plus protocol.
8. "Table 12" in the ordering section is ambiguous (it means the HiGen paper's table).
9. ENZYMES peak: "within 75 epochs" (abstract) vs "25–75 epochs" (caption).

---

## Part 2. Proposed story

### One-sentence message
HiGen works well on graphs with clear communities, but its reported advantage is smaller than the evaluation noise. After fixing the code and the evaluation, it matches real data on SBM. Two of its central claims (lower ordering sensitivity, generality across graph types) do not hold in our tests.

### Narrative arc (four milestones)

**M1. Can we reproduce HiGen?** (reproduction)
We check the math (correct), compare code with paper (five departures), and train under a clean protocol. Answer: partially. Bernoulli-leaf HiGen is close to the real-data reference on SBM. The multinomial variant fails, and we show the exact reason.

**M2. Why the published numbers look better than ours** (evaluation; this is the bridge)
Validation data overlaps training data, the best checkpoint is picked separately for each metric, and 40-graph MMD varies a lot between sampling seeds. Choosing the best of many noisy scores reproduces paper-level numbers (winner's curse). This defines the protocol for every later experiment: disjoint splits, one checkpoint, several sampling seeds, real-vs-real reference.

**M3. Which parts of HiGen matter?** (three extensions, each tests one claim of the paper)
- E1 Backbone. Is GraphGPS needed? GRIT gives the same quality at higher memory. A deeper message-passing network fixes degree and stability, but global attention still helps 4-orbit and spectral.
- E2 Ordering. Is HiGen less sensitive to node order than GRAN? Not reproduced. HiGen's scores move more than GRAN's under the same shuffles. Training with shuffled orders reduces the effect inside communities, but not for community order.
- E3 Graph type and partition. Does HiGen work beyond community graphs? Quality depends on the graph family and on how the hierarchy is built. Simple baselines beat HiGen on random and scale-free graphs. Small-world graphs show mode collapse that MMD does not detect.

**M4. What this means** (discussion, limitations, recommendations)
Recommendations for graph-generation evaluation, plus honest limits (one training seed for the main SBM runs, small cohorts, one dataset for ordering).

### Links between milestones
- M1 → M2: "Our scores are worse than the paper's. Is our model worse, or is the paper's evaluation optimistic?"
- M2 → M3: "With a protocol we can trust, we can now test which design choices matter."
- Within M3: E1 changes the network inside the hierarchy, E2 changes the order inside the hierarchy, E3 changes the data and the hierarchy itself. From model, to input order, to data.
- M3 → M4: the same lesson appears in each extension: differences between arms are often smaller than seed-to-seed variance.

### Main accents
1. The evaluation lesson (M2) is our strongest and most general contribution. Make it the centre, not a side note.
2. Give a clear verdict per claim: reproduced, partly reproduced, or not reproduced.
3. Every comparison uses the same protocol. Say this once and then do not repeat it.
4. Use calm, factual language. Let numbers support claims instead of adjectives.

### What to keep, merge, or drop

| Study | Proposal |
|---|---|
| Math check of Theorems 3.1–3.2 | Keep: one sentence. |
| Code audit table | Keep, as a full-width table. Plain-language rows, no flags, no file names. Move to Results (M1). |
| SBM reproduction table | Reduce to ~8 rows: paper, real-vs-real, ours with released protocol, ours single checkpoint, ours final, ours + generation fixes, HiGen-m, HiGen-m + leaf repair. |
| Seed-stability figure | Keep, full width. Key evidence for M2. |
| 4.8k factorial fixes | Drop (one sentence at most). |
| NLL vs generation paradox | Keep a short paragraph (3–4 sentences). Drop the figure, or redraw it so it really shows leaf vs coarse NLL. |
| Weight decay, 10× data, entropy penalty, coverage, over-dispersion | Drop, or one sentence each in Discussion. |
| ENZYMES / Protein / Ego | Keep one compact table (paper / reference / ours best / ours final) and one paragraph: quality peaks early, then degrades. Drop the ENZYMES dynamics figure. |
| Backbone | Keep. Full-width figure with only the 4 test-MMD panels. Table with 5 rows (GPS, GRIT, GatedGCN+ 8L, GatedGCN+ 12L, GPS without mask), late-training mean ± SD. Drop the tuning and released-split blocks. |
| Ordering vs GRAN | Keep Table 6 and the augmentation result. Drop the partial-ordering curve, the 3-layer GRAN, the post-hoc DFS GRAN, and the connected-prefix fit. |
| WS / BA regimes | Keep the baselines figure (full width or one wide panel) and the mode-collapse finding. |
| IMDB coarsening | Keep 2–3 sentences. Table 7 optional, with renamed columns. |

### Page budget (8 pages, figures full width)

| Section | Pages |
|---|---|
| Abstract + Introduction | 1.0 |
| Related work | 0.5 |
| HiGen background (method) | 0.75 |
| Experimental setup: data, metrics, protocol, implementation | 1.0 |
| M1 + M2 Reproduction and evaluation | 2.0 |
| M3 Extensions (about 0.75 each) | 2.25 |
| Discussion, Limitations, Conclusion | 0.5 |

Full-width floats planned: audit table, seed-stability figure, backbone figure, regimes figure. This is tight. If it does not fit, the regimes figure goes back to one column.

---

## Part 3. Level of detail per section

| Section | Level of detail |
|---|---|
| **Abstract** | 150–180 words, 6–8 sentences: context → problem → what we did → 3–4 findings (max. one number each) → takeaway. No bug list, no model-variant names except HiGen, no metric acronyms beyond MMD. |
| **Introduction** | 4 short paragraphs: why graph generation and hierarchy; what HiGen claims; why reproducing it is not trivial; our verdict. Then 3–4 contribution bullets, 1–2 sentences each, one key number each. |
| **Related work** | 3 paragraphs: autoregressive / one-shot / diffusion generators; graph backbones (GraphGPS, GRIT, GatedGCN+); evaluation of graph generators. One sentence per method. End each paragraph with how it connects to our study. |
| **HiGen background** | Keep the two equations and the community / bipartite idea. Explain Bernoulli vs multinomial leaf in plain words. No implementation details. |
| **Experimental setup** | (a) Datasets: one short paragraph, maybe a small table (graphs, nodes, split). (b) **Metrics:** new subsection. Define MMD, the four statistics, why we report TV-MMD and EMD (to compare with the paper), PSD variant, NLL, uniqueness. (c) **Evaluation protocol:** disjoint split, single checkpoint by validation rank-sum, final checkpoint, number of sampling seeds, real-vs-real reference. (d) Implementation and hyperparameters: say what comes from the paper and what we chose. (e) Compute: GPU type, hours, CPU hours, without cluster or slice names. |
| **Results: reproduction (M1)** | Audit table, then 1 paragraph per finding. Explain mechanisms in plain words (wrong parent context in batches, deterministic decoding, edge budget overshoot). Numbers only for the main effect. |
| **Results: evaluation (M2)** | Seed-stability figure plus 2 paragraphs: (1) leakage and per-metric selection, (2) sampling variance and winner's curse. One number each: CV range, the best-of-many result. |
| **Extensions (M3)** | Each one: question (1 sentence) → setup difference from the main protocol (1–2 sentences) → one figure or table → 1–2 paragraphs of results → answer (1 sentence). |
| **Discussion** | Interpret across studies: what is robust, what depends on noise, what the model really learns. |
| **Limitations** | New section, 4–6 sentences: single training seed for SBM, small synthetic cohorts, one dataset for ordering, CPU / GPU setup differences, attributes ignored. |
| **Conclusion** | One paragraph plus the recommendations as a short numbered list. |

### Writing rules for the rewrite
- B2 English: sentences under ~25 words, active voice, common words.
- Parentheses only for citations, units, and very short definitions. Put comparisons in their own sentence ("HiGen reaches 3.5, close to the reference value of 4.0.").
- No number tuples with slashes in prose. Use tables for several metrics.
- Bold only in table headers or for best values. Monospace only for dataset names, if at all.
- One number format: `96k` in tables, "96,000" in prose.
- Same voice across all three authors' sections.

---

## Open questions for the authors
1. Keep one footnote link to our repository (the template asks for code access)?
2. Extension III uses another setup (CPU, width 64, multinomial leaf, PSD MMD²). Keep it and explain why, or cut it down to the WS / BA result only?
3. Keep Protein / Ego in the main text, or mention them in one sentence?
4. Should the HiGen-m failure be a main highlight (in the abstract), or a secondary finding?
5. Redraw figures to remove in-work titles: is it OK to regenerate them from the saved data?
