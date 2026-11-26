# Teammate quick-start: HiGen dataset and hierarchy research

**Start here.** This package hands over Fatih's completed dataset integration and
hierarchical-representation investigation. It does not replace teammates' permutation
or backbone contributions, and no new experimental work is included.

For a concise offline overview, open [HANDOVER_BRIEF.html](HANDOVER_BRIEF.html).

## Recommended reading order

1. [Comprehensive handover](RESEARCH_HANDOVER.md): the complete research journey,
   intuitive model explanation, implementation scope, negative findings, final
   methods/results and limitations. [Standalone HTML](RESEARCH_HANDOVER.html) embeds
   the figures for offline reading; no repository checkout is needed for its narrative.
2. [Reproduction guide](REPRODUCTION_GUIDE.md): distinguish result review from exact
   model resume; dependencies, commands, failure recovery and portability blockers.
3. [Repository map](REPOSITORY_MAP.md): canonical, historical, diagnostic and proposed
   entries; no folders were physically reorganized.
4. [Artifact manifest](ARTIFACT_MANIFEST.md): Git status, external transfer tiers,
   ignored caches/checkpoints, measured sizes and sharing instructions.
5. [GPU extension guide](GPU_EXPERIMENTS.md): CPU/device audit and prioritized future
   controls. Recommendations only; no GPU support was implemented or verified.
6. [Original verified final analysis](../../reports/main-experiments-v1/final-analysis/FINAL_REPORT.md)
   and its CSV/JSON/figure evidence, then historical reports referenced in the chronology.

## Completed, canonical science

- WS p0/.1/1 and BA: three trained models each; IMDB A2718/B7001: three matched seeds.
- Width64, Adam constant0.0001, exactly15k updates/model, corrected masked likelihood,
  train-only calibrated parent GPS BN, no clipping, unchanged SC0/BFSDC/decoder.
- 18 completed models/270k updates;54×60=3240 HiGen outputs, all retained;
  1800 train-fitted baseline graphs and30 real-real comparisons.
- Primary15k test reporting; secondary5k/10k validation trajectories. Test identities
  were inspected historically; they are not pristine confirmatory data.
- WS0 remains poor; WS0.1 may match size but collapse diversity; best synthetic MMD
  condition still loses to simple baselines. IMDB B improves final clustering in
  allthree paired seeds but with heterogeneous magnitude and a historical sign reversal.
- All outputs connected/basic-valid;45 fail weighted hierarchy checks. Root-type
  generation recovery and one resumed logging interruption are fully documented.

## Two practical blockers to understand before running anything

1. **The source is not yet a committed research release.** Local `new-datasets` HEAD
   is `464a346`, the existing teammate environment commit. Most research files are
   untracked/local edits. A clone alone is insufficient. Get the reviewed overlay
   and appropriate artifact tier; never assume a patch includes untracked files.
2. **The frozen runner is CPU/path/environment bound.** New-machine checkpoint
   tensor loading is not the same as passing the original runner identity checks.
   The supported main scripts explicitly use CPU and serialize absolute cache paths.
   Do not bypass the seal or switch to original `main.py --gpu` and call it the same
   protocol. The reproduction guide identifies what is portable today.

## What needs team agreement, not another automatic run

- How to review/release the uncommitted contribution and preserve teammate ownership.
- What source/data/report/checkpoint tiers to transfer; IMDB redistribution terms
  remain unresolved in the recorded audit.
- A separately versioned path/device migration and resource profile, if usingGPU.
- Any scientific intervention: genuine stochastic sampling, extra generation seeds,
  width128, capacity×hierarchy interaction or completion changes. Suggested priorities
  favor inference/sampling questions before indiscriminate extra training.
- Which findings integrate with teammates' actual ablation results; their outcomes
  are not inferred from this local repository.

## Sharing

For immediate reading, send `RESEARCH_HANDOVER.html` or the whole
`docs/research-handover/` directory. The HTML contains its figures; external repository
links remain optional evidence references. For independent verification/reproduction,
provide the reviewed source overlay plus selected artifact tiers and the manifests.
Do not send a copied macOS virtual environment or promise direct GPU resume.

See [verification notes](VERIFICATION.md) for documentation-only preservation checks.
No implementation/configuration/experiment file was edited; the only permitted
existing-file change is the root README navigation entry. No commit/push or external
upload is performed by this task.
