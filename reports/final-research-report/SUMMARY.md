# Research synthesis for the group paper

## Main findings

1. Under the shared short CPU protocol, WS degree/clustering MMD² decreased with rewiring: p=0 **0.67228 / 0.76335**, p=0.1 **0.25145 / 0.31488**, p=1 **0.02886 / 0.02676**. This survived three training seeds, but p=0 is one repeated topology and generated size/degree differ substantially.
2. High SC0 modularity did not imply better generation. The ring lattice had modularity 0.550 and the worst fidelity. Its low partition ARI was compatible with rotation/reflection-equivalent hierarchies, so redundant training was skipped.
3. Fixed-source IMDB offset variation changed weighted coarse graphs for **14/84** training sources and increased clustering MMD² in all three matched seeds: **0.20566 ± 0.04947** to **0.37911 ± 0.12186**.
4. The 14-source swap C reproduced much of B's mean clustering discrepancy (**0.37722 ± 0.11800**), but the other-70 swap D also worsened it (**0.31194 ± 0.08142**). C has the larger effect in two seeds, not all three. The interaction B−C−D+A is approximately zero for one seed and negative for two; mean −0.10439 on the MMD² scale.
5. The tensor audit limits the mechanism claim. Among 70 coarse-isomorphic pairs, 26 had matching numeric/tensor inputs under tested states, 43 reordered arrays with equal canonical edge/target maps, and source 968 had a different labeled cross-community mapping. Canonical maps do not prove full model or gradient invariance.

## Strongest evidence and limits

The strongest local evidence is the matched raw-source A/B/C/D intervention, not cross-family correlation. All runs use three model seeds, fixed 30 epochs/1,260 updates and 60 outputs. The study isolates complete cached representations, not triangle placement alone. Triangle totals were invariant per source; placement changes were concentrated in a few dense sources. Source 968 cannot be identified as the cause of D's effect.

Key limitations: one cohort per condition; three paired training/sampling seeds; two trained SC0 offsets; repeated test inspection during exploratory research; IMDB source-ID versus topology overlap (six test sources isomorphic to training); synthetic width 30 versus IMDB training-derived width 55 (+400 projection parameters); graph-size and density mismatch; weighted hierarchy termination failures; and unavailable historical minibatch trajectories. A/B validation/test HG files differ, but were not used for model fitting, final-checkpoint selection or raw-reference evaluation in this runner.

## Suggested evidence for a 4–8-page group paper

- Main family table: `tables/dataset-main.tex` (degree/clustering plus size).
- Controlled hierarchy table: `tables/swap-main.tex` and per-seed `tables/swap-seeds.tex`.
- Matched-seed plot: `figures/swap-paired.png`.
- One compact tensor-audit table (26/43/1), with explicit scope.
- If space permits, `figures/triangle-placement.png` explains concentration; it is not a causal mechanism test.
- Keep full per-seed and seed/provenance tables in supplementary material.

## Teammate connections

Permutation experiments can test controlled graph/tensor relabelings and forward invariance, addressing a mechanism this study leaves open. Backbone experiments can assess whether identical hierarchy targets yield different fidelity under another architecture. No teammate outcomes are assumed. Preserve hierarchy files, capacity rules and RNG documentation when joining these contributions.

## Suggested concluding claim

HiGen's observed fidelity depends on both source structure and the concrete hierarchy representation supplied to the training pipeline. Coarse structural equivalence does not guarantee equal numerical training inputs. The current experiments support local representation sensitivity, while triangle-placement and ordering explanations remain unresolved. The experimental phase can close at this scoped conclusion.
