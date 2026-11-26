# Presentation-oriented research synthesis

## Motivation and method (slides1–2)

**Question:** does graph organization change hierarchical graph-generation fidelity,
and does decomposing the same topology differently change the result?

Show four synthetic conditions plus paired IMDB hierarchies. All use120 source IDs,
84/12/24 splits, width64,15k fixed updates, three training seeds,60 saved samples per
checkpoint. Explain binary topology versus weighted edge budgets. Primary15k is fixed;
5k/10k are secondary validation trajectories. Tests were historically exposed.

## Five strongest findings (slides3–6)

1. **Relative fidelity depends on structure.** WS0 degree/clustering MMD²
   1.1098/1.1658 versus WS1 0.2149/0.1237. Show `01-rq1-mmd-baselines.pdf` and
   explicitly keep the simple baselines visible: a relative win is not absolute fidelity.
2. **Size is not enough.** WS0.1 node W1 is0.67 ±1.15, but only 3/6/14 topology
   classes appear among 60 outputs per seed. Show `02-rq1-structural-fidelity.pdf`.
3. **Hierarchy changes matter locally, with unequal seed effects.** IMDB clustering
   A0.5794 ±0.1678 versus B0.3963 ±0.0298; paired changes −0.322/−0.014/−0.213.
   Show `03-rq2-paired-results.pdf`; do not present only aggregate bars.
4. **Connected and weight-consistent are different.** All 3,240 connected/basic-valid;
   45 weighted failures retained. Synthetic mass can be exact while triangles and
   node counts are wrong. Show `07-validity-budget-weights.pdf`.
5. **Training objective is not free-running fidelity.** A has lower final calibrated
   validation loss in all IMDB pairs, while B has better final clustering MMD.
   Show selected panels of `09-learning-trajectories.pdf` alongside the paired plot.

## Interpretation and qualifications (slide7)

Supported: local structure- and representation-dependent behavior in this frozen
pipeline. Not established: one causal triangle mechanism, an ordering effect alone,
a universally better SC0 offset, or an intrinsic limitation of all HiGen variants.
Three seeds/one cohort and one generation realization per model limit uncertainty.
WS0 is one topology class; IMDB has source-structure duplicates across splits.
Historical narrow-width/squared-TV results cannot be numerically pooled with PSD
main results; the preferred A/B direction reverses across protocols.

## Suggested visual sequence

- Primary: figures01,02,03,07.
- Mechanism illustration: figure08 saved examples (median-size selection, not best cases).
- Backup: figure04 seed-specific sign changes; figure06 size/community CDFs;
  figure09 learning curves; figure10 finite gradient tails.
- Keep units explicit: SD over three runs, distributions over generated graphs,
  matched model deltas for A/B. Community counts are not model replicates.

## Execution footnote

A pre-sample root-constructor type bug was corrected with a separately recorded
adapter; checkpoints/decoder were unchanged and no generated sample was replaced.
Its provenance and the resumed logging interruption are documented, not hidden.
The completed project is ready to present; no additional campaign is required.
