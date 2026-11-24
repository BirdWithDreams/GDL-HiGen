# Baseline models from the HiGen paper: code sources

Status: **source survey only**. Nothing has been cloned, trained or evaluated yet.
Checked on 2026-11-18 against the ICLR 2024 camera-ready PDF (Section 5, Tables 1-2, Appendix C.2, D, E).

## 1. What the paper actually compares against

Section 5 names these as baselines:

- autoregressive: GraphRNN, GRAN
- diffusion: DiGress, GDSS, GraphARM, EDGE
- GAN: SPECTRE

Table 10 (Ego) adds DiscDDPM, and Table 2 / Table 11 (Point Cloud) add Erdős–Rényi.

**Important: the paper did not rerun most baselines.** The Table 1 caption says the baseline numbers were copied
from other papers:

| Dataset | Baselines in the table | Numbers copied from | Kernel |
|---|---|---|---|
| SBM | GraphRNN, GRAN, SPECTRE, DiGress | Martinkus et al. 2022 (SPECTRE), Vignac et al. 2022 (DiGress) | Gaussian TV (GRAN protocol) |
| Protein | GraphRNN, GRAN, SPECTRE | Martinkus et al. 2022 | Gaussian TV |
| Enzyme | GraphRNN, GRAN, GDSS, SPECTRE, DiGress, GraphARM | Kong et al. 2023 (GraphARM) | Gaussian EMD (GDSS protocol) |
| Ego | GraphRNN, GRAN, GDSS, DiscDDPM, DiGress, EDGE | Chen et al. 2023 (EDGE) | Gaussian EMD + GNN RBF + FD |
| Point Cloud | Erdős–Rényi, GRAN | Liao et al. 2019 (GRAN) | Gaussian TV |

GRAN is the only baseline the authors appear to have run themselves: parameter counts (Table 5), sampling times
(Table 7) and the node-ordering ablation (Table 12). Even there, no GRAN config or checkpoint is released with HiGen.

So each baseline row comes from a different source paper with its own data split, number of generated samples,
kernel and checkpoint rule. None of them uses HiGen's split, or ours. Running the baselines under our protocol is the
only way to get a like-for-like comparison.

## 2. Code sources

| Model | Venue | Code | Official? | License | Datasets supported out of the box (not yet checked against each repo; confirm when cloning) |
|---|---|---|---|---|---|
| GraphRNN | ICML 2018 | https://github.com/JiaxuanYou/graph-generation | Official | MIT | ego, protein (DD), community, grid, citeseer |
| GRAN | NeurIPS 2019 | https://github.com/lrjconan/GRAN | Official | MIT | grid, lobster, protein (DD), point cloud (FIRSTMM_DB) |
| SPECTRE | ICML 2022 | https://github.com/KarolisMart/SPECTRE | Official | MIT | SBM, planar, protein, community, ego, QM9 |
| DiGress | ICLR 2023 | https://github.com/cvignac/DiGress | Official | MIT | SBM, planar, comm20, QM9, MOSES, GuacaMol |
| GDSS | ICML 2022 | https://github.com/harryjo97/GDSS | Official | **none stated** | ego_small, community_small, enzymes, grid, QM9, ZINC250k |
| EDGE | ICML 2023 | https://github.com/tufts-ml/graph-generation-EDGE | Official | MIT | Ego, community, polblogs, cora, road networks, ... |
| DiscDDPM | NeurIPS 2022 workshop (LoG) | https://github.com/kilianhae/discrete_DPPM_Graphs | Official (first author's account; README says "official repository") | not checked | ego_small, community_small, SBM/planar via configs |
| GraphARM | ICML 2023 | https://github.com/caio-freitas/GraphARM | **Unofficial** third-party implementation | not checked | not verified |
| Erdős–Rényi | — | no repo needed; `networkx.gnp_random_graph` with p fitted per training graph size (as in GRAN) | — | — | any |
| HiGen (reference) | ICLR 2024 | https://github.com/Karami-m/HiGen_main | Official | — | this repository is based on it |

Notes:

- **GraphARM**: no official code was found. The arXiv page (2307.08849) and the authors' project page give no code
  link. The only public implementation is the unofficial `caio-freitas/GraphARM`. Results from it should be labelled
  as "GraphARM (unofficial reimplementation)", not compared with the paper's Enzyme row as if it were the same model.
- **GDSS** has no license file. Running it for internal research is fine in practice, but do not vendor its code into
  this repository; clone it next to this repository instead.
- The "datasets" column is what each repo ships loaders or configs for. Datasets that are missing need a loader for
  our pickled graphs (see section 3). Hyperparameters for those datasets are then our choice and must be recorded
  as departures.
- Several repos (GRAN, GraphRNN, DiscDDPM) date from 2018-2022 and pin old PyTorch / CUDA / DGL versions. Expect a
  separate environment per baseline.

## 3. How to put them under our evaluation protocol

Our protocol (see [higen-paper-vs-code.md](../higen-paper-vs-code.md), sections 4.6-4.7) uses shuffled, disjoint
train / validation / test splits, the held-out references in `data/DEV_TEST/<dataset>/`
(`DEV_graphs_<ds>.pickle`, `TEST_graphs_<ds>.pickle`), the repaired ORCA wrapper and the `single` / `final`
checkpoint rules. To keep the comparison fair:

1. **Same data.** Export the exact training graphs of our split (simple undirected `networkx` graphs) and feed them to
   each baseline through a small dataset adapter. Do not let a baseline re-split the data with its own loader.
2. **Same selection rule.** Choose each baseline's checkpoint on our validation graphs with the same `single` rule
   (or report `final`). Do not use the baseline repo's built-in test-set best.
3. **Same sample count and evaluator.** Generate as many graphs as the test set has. Save them as a pickle of
   `networkx` graphs and score them with `utils.evaluate_metrics.compute_emmd` against `TEST_graphs_<ds>.pickle`
   using the dataset's kernel (TV for SBM / Protein, EMD for Enzyme / Ego), with the same ORCA build. Never use the
   baseline repo's own MMD code for the reported numbers; it differs in kernel, sigma and self-loop handling.
4. **Same seeds.** Use the same number of seeds as the HiGen runs being compared, and report mean ± std.
5. **Tracking and scheduling** (per `AGENTS.md`): one W&B training run per baseline × dataset × seed with its
   evaluation attached, and all baselines in a batch under one Slurm job.

A protocol document for the actual runs should go in `docs/baselines/PROTOCOL.md` once the baseline set and datasets
are fixed. It should map each baseline's paper hyperparameters to the configs used.

## 4. Suggested priority

| Priority | Model | Reason |
|---|---|---|
| 1 | GRAN | Closest relative of HiGen; the paper's main comparison point; supports Protein and Point Cloud natively |
| 1 | DiGress | Strongest baseline in Table 1 (best Enzyme degree / orbit, best Ego clustering); actively maintained |
| 2 | SPECTRE | Supports SBM and Protein natively, which matches the TV-kernel datasets |
| 2 | EDGE | Best baseline on Ego; scales to large graphs |
| 3 | GDSS | Native Enzyme loader; no license |
| 3 | GraphRNN | Weak but cheap; old code |
| 4 | DiscDDPM, GraphARM | Only appear in one table each; GraphARM has no official code |
| — | Erdős–Rényi | Trivial sanity floor; costs nothing to add |
