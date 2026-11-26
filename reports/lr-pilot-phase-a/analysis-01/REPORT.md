# Phase A: corrected HiGen learning-rate pilot

**Decision: inconclusive overall; use constant LR 0.0005 (A) as the provisional,
simpler default for a bounded Phase B.** A learns faster and has better overall
validation/gradient stability. B has lower degree and clustering MMD² at every
saved generation checkpoint, but its final improvement accompanies a highly
incorrect size/density distribution. Do not describe A as the generation-quality
winner or dismiss B's measured MMD advantage. This single-seed pilot does not
establish an optimal LR strategy.

If the decision rule considered only the two MMD metrics, the recorded evidence
would favor **B**. The provisional A recommendation instead reflects the mixed
multi-diagnostic evidence and the requested simpler-default rule when overall
fidelity is inconclusive; it does not reverse that metric-specific finding.

This analysis reads existing records only. No model was loaded, trained or run;
no graph generation or new checkpoint evaluation occurred. All six planned
evaluations exist; no missing-artifact commands are needed. All outputs here are
new; the 59 input files were hash-checked before and after and remain unchanged.

## Design and verification

Both runs completed **5,000 updates**, or approximately 119.05 epochs over 84
training graphs (batch size 2, 42 updates/epoch). `completion.json` reports
`fixed_update_budget`, optimizer step 5,000, 119 complete epochs and the next
source cursor at 4. Early stopping and gradient clipping are disabled.

The runs use the same width-64 architecture, materialized initialization,
archived WS p=0 cohort and disjoint 84/12/24 source-ID split, SC0 hierarchies,
BFSDC order, Adam/weight decay 0, likelihood `masked-logsumexp-v2` and inference
policy `train_only_parent_gps_cumulative_v1`. Model initialization seed is 1101.
All 5,000 logged source-index sequences match between candidates. Training-only
fit/calibration identities, common development cache and kernel settings match.
Initialization records match exactly, with 2,012,845 materialized parameters.
These checks establish the recorded controls; numerical target tensors for every
training update are not independently archived/reconstructed by this analysis.

A uses constant LR 0.0005. B warms up linearly for 250 updates, reaches 0.0005,
and follows cosine decay to 0.00005 at update 30,000. At 1,000 / 2,500 / 5,000,
B's applied LRs are 0.0004992947 / 0.0004936788 / 0.0004722834. Thus B's post-warmup
LR has fallen only 5.54% from its peak at the end of Phase A. This is primarily
an early-warmup comparison, not a completed cosine-decay experiment. Every
logged LR agrees with its predefined formula to at most 1.09e-19.

There are 20 calibrated validation checks per run (every 250 updates), and
60 saved generated graphs at each of 1,000 / 2,500 / 5,000. Sampling seed 601101
is matched; saved within-set RNG continuity is verified without per-graph resets.
Different decoder paths may consume different amounts of RNG, so matching the
starting seed does not provide matched independent samples by index.

Generation artifacts, checkpoint bytes, sampling metadata, derived inference
BN buffers and their provenance hashes match the saved records. All references
are the same 12 **validation** source IDs, disjoint from training/calibration.
No held-out test metrics were read. Current model/training code hashes match the
saved run identities. See `verification.json` and `supplement.json`.

## Training dynamics

| Quantity | A: constant | B: warmup + cosine |
|---|---:|---:|
| Initial training loss | 1.990717 | 1.990717 |
| Final single-update training loss | 0.647110 | 0.643376 |
| First trailing-250 mean below 0.65 | Update 447 | Update 507 |
| Best calibrated validation loss | 0.606317 at 2,000 | 0.606152 at 4,500 |
| Final calibrated validation loss | 0.607298 | 0.629442 |
| Median of all validation checks | 0.607957 | 0.617418 |
| Mean of all validation checks | 0.627292 | 0.821529 |
| Validation checks above 1 | 0 | 4 |
| Logged nonfinite loss/gradient values | 0 | 0 |
| Recorded numerical failures | 0 | 0 |

**A learns faster initially.** During updates 1–250 its average loss is 0.893891,
versus B's 1.230130; the first validation losses are 0.635255 versus 1.497464.
This is consistent with B deliberately taking smaller initial steps. It is not
proof that warmup is generally harmful.

**After warmup, the training objectives are almost indistinguishable.** The
single-update final-loss difference is not representative of the trajectories:

| Window | A mean training loss | B mean training loss | A / B gradients >10 |
|---|---:|---:|---:|
| 1–250 | 0.893891 | 1.230130 | 7 / 11 |
| 251–1,000 | 0.638958 | 0.640660 | 0 / 0 |
| 1,001–2,500 | 0.641695 | 0.641674 | 0 / 0 |
| 2,501–5,000 | 0.637508 | 0.638384 | 3 / 3 |
| 4,001–5,000 (overlapping diagnostic) | 0.637609 | 0.639120 | 3 / 1 |

A has lower validation loss at **15 of 20** matched checks, including all three
structurally evaluated checkpoints. However, there is an important late-stage
qualification: over the final ten checks, A's mean/median are **0.642491 /
0.607062**, while B's are **0.610171 / 0.606990**. A has an excursion to **0.952479
at update 4,750**; B's late range is 0.606152–0.629442. B is steadier in this late
validation segment. Its slightly lower best loss (difference 0.000165) is too
small and selectively chosen to justify an overall superiority claim.

The saved ordinary-BN validation diagnostics also vary substantially (A range
0.636001–8.245417; B 0.693099–78.780848). Those are not the selected inference
policy or the primary validation curve. Training-only recalibration greatly
reduces these discrepancies, but residual calibrated validation excursions still
exist. This analysis does not contain new component-level instrumentation to
explain individual late excursions.

### Gradients and numerical stability

All values below use the **pre-clipping** total L2 gradient norm over all 5,000
updates. Clipping is off and the recorded post-clipping norms are identical.
Percentiles use NumPy's linear empirical quantiles; they are descriptive, not
confidence intervals.

| Statistic | A | B |
|---|---:|---:|
| Median | 0.071951 | 0.086588 |
| P95 | 0.518642 | 0.806274 |
| P99 | 1.866969 | 2.791886 |
| Maximum | 53.609322 at 79 | 77.857109 at 59 |
| Norm >1 | 132 | 206 |
| Norm >5 | 18 | 30 |
| Norm >10 | 10 | 14 |
| Norm >25 | 2 | 5 |
| Norm >50 | 2 | 2 |
| Norm >100 | 0 | 0 |

The thresholds are transparent descriptive cutoffs, not selected clipping
thresholds. A has lower overall typical norms and upper tails; B's warmup did
not reduce the observed extreme early gradients. Late spikes occur in both:
A reaches 50.782360 at 4,477; B reaches 54.111378 at 3,240. In the last 1,000
updates B has fewer >10 events (1 versus A's 3) and a lower P95 (0.476349 versus
0.636994). Thus “A is more stable” applies to the overall trajectory, not every
interval. There are no failure records and both numerical counters report zero
nonfinite multinomial results. This supports finite execution at this LR; it
does not establish convergence or universal numerical stability.

![Full training, validation, LR and gradient curves](training-dynamics.png)

![Gradient distributions and early/late ECDFs](gradient-distributions.png)

Additional trailing-window curves: `rolling-training-loss.png` (100/250/500
updates; vertical zoom 0.6–1.4). The full raw-loss range is shown above. Exact
rolling means, medians and P10/P90 are in `training-windows.csv`; overlapping
windows/updates are not independent experimental replicates.

## Saved generation results

The real WS p=0 validation distribution is degenerate in topology: every graph
has **30 nodes, 60 edges, mean degree 4, density 0.137931, mean local clustering
0.5 and 30 triangles**, and all are connected. Twelve source IDs are not twelve
independent structural examples.

All six sets have **60/60 basic-valid graphs, 60/60 weighted-hierarchy-valid
graphs and 100% connectivity**. This is **360 retained samples total**. Validity
means the recorded internal checks pass; it does not imply correct source size,
binary topology or fidelity.

| Candidate | Update | Degree PSD MMD² | Clustering PSD MMD² | Mean nodes | Node W1 | Mean degree | Density | Mean clustering | Mean triangles | Topology classes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 1,000 | 1.098494 | 1.264241 | 50.000 | 20.000 | 2.2600 | 0.046122 | 0.000000 | 0.000 | 59 |
| A | 2,500 | 1.088174 | 1.221684 | 50.000 | 20.000 | 2.3793 | 0.048558 | 0.004101 | 0.700 | 59 |
| A | 5,000 | 1.080381 | 1.197085 | 50.000 | 20.000 | 2.3133 | 0.047211 | 0.005408 | 1.167 | 58 |
| B | 1,000 | 0.953934 | 1.134553 | 40.133 | 10.133 | 2.4547 | 0.065890 | 0.035363 | 2.367 | 60 |
| B | 2,500 | 1.083090 | 1.200464 | 50.000 | 20.000 | 2.2200 | 0.045306 | 0.015093 | 1.067 | 57 |
| B | 5,000 | 0.731668 | 0.769518 | 28.667 | 20.000 | 3.0293 | 0.235973 | 0.332889 | 4.683 | 43 |

MMD² uses the same predefined **PSD Laplacian-TV kernel**,
`k(p,q)=exp(-TV(p,q)/1)`, normalized per-graph degree histograms, 100 bins on
[0,1] for node clustering coefficients, and a biased V-statistic including
diagonals. It is not the historical squared-TV Gaussian kernel; values can
exceed 1. Historical scores remain saved separately and are not substituted.
Graph-level mean clustering in this table/plots is a separate summary from the
node-clustering histograms used in MMD.

**B has a real measured MMD advantage in this realization:** at every checkpoint
both primary discrepancies are lower than A's. At 5,000 the absolute B-minus-A
changes are **−0.348712 degree MMD² and −0.427567 clustering MMD²**. These are
substantial changes on the chosen metric scale, but they do not by themselves
establish realistic graph generation or robustness across training seeds.

### Why the final B averages are misleading

Exact node-count frequencies (no generated graph has the correct 30 nodes):

| Candidate | 1,000 | 2,500 | 5,000 |
|---|---|---|---|
| A | 50 nodes ×60 | 50 nodes ×60 | 50 nodes ×60 |
| B | 34 nodes ×37; 50 nodes ×23 | 50 nodes ×60 | 10 nodes ×32; 50 nodes ×28 |

At 5,000 B's mean of 28.667 looks close to 30, but **every sample is 20 nodes
away**. Since the real count is always 30, unpaired empirical W1 equals
`mean(abs(generated_nodes - 30))`: it is **20 for both candidates**. The absolute
mean difference is only 1.333 for B versus 20 for A, illustrating why mean size
alone is inadequate.

B's final output separates into two regimes:

| Nodes | Graphs | Mean degree | Density | Mean clustering | Mean triangles | Maximum edge weight |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 32 | 3.6000 | 0.400000 | 0.624167 | 8.78125 | 9 |
| 50 | 28 | 2.3771 | 0.048513 | 0.000000 | 0.00000 | 1 or 2 |
| Real | 12 | 4.0000 | 0.137931 | 0.500000 | 30.00000 | 1 |

The 10-node dense graphs carry all of B's final triangles and clustering, while
the 50-node graphs have neither. This is observed size/structure coupling, not
proof of a particular decoder mechanism. It explains why the improved marginal
clustering histogram does not mean B has learned 30-node ring lattices. At 5,000,
B's clustering W1 is 0.299556 versus A's 0.494592, but its density W1 is worse:
**0.181498 versus 0.090720**. B's triangle W1 is 25.316667 versus A's 28.833333;
all B samples still have at most nine triangles, compared with the real 30.

The original **weighted leaf-edge mass is exactly 60 in every sample** across
all six sets. It is not generally the binary edge count. B's 10-node samples
have only 18 binary edges, with weights up to 9; all topology metrics use the
existing positive-weight binary projection and the original weighted outputs
remain untouched. A's final binary graphs have 55–60 edges.

A useful deterministic constraint follows from those saved statistics: with
positive integer weights and weighted mass 60, binary edges cannot exceed 60.
A 50-node graph therefore has mean binary degree at most **2×60/50 = 2.4**, so it
cannot match the real degree 4 while this size error persists. This is an
arithmetic implication of the observed sizes/weights, not a claim that LR is
incapable of changing future generated sizes. Weighted hierarchy validity and
preserving the edge budget do not enforce correct leaf node count.

Structural uniqueness is A: 59/59/58 and B: 60/57/43 isomorphism classes out of
60. B's final uniqueness fraction is 71.67%; A's is 96.67%. Neither high diversity
nor a decrease in diversity is inherently desirable here: a faithful WS p=0
model would generate a single ring-lattice isomorphism class. No exact
isomorphism-to-reference metric is newly evaluated in this analysis.

![MMD across predefined checkpoints](structural-mmd.png)

![Generated means, node-count W1 and real references](generated-summary-reference.png)

![Complete graph-level size and clustering distributions](generated-distributions.png)

![Final generated size versus clustering, marker area encodes repeated values](final-size-clustering.png)

Distribution quantiles/sample SDs are in `results.json`; exact per-sample saved
values are in `per-graph-saved-statistics.csv`. Mean±SD across these graph samples
would not be uncertainty across training seeds. Density/clustering distribution
W1s must not be replaced with absolute differences of means, since opposite
errors can cancel in a mean.

## Interpretation and recommendation

**Which learns faster?** A during the first few hundred updates; after warmup,
training-loss differences are tiny. **Which is more stable?** A overall by
validation excursions and gradient tails, with a meaningful late-window
exception favoring B. Neither has nonfinite failures.

**Which validates better?** A overall and at the three generation checkpoints.
Their best values and late medians are essentially equal; A's final-check
advantage should not erase its own update-4,750 excursion. Lower teacher-forced
loss is not a reliable selector of the better MMD result here: at each common
checkpoint A has lower validation loss while B has lower MMD².

**Which generates more realistic structures?** B on degree/clustering MMD²,
mean degree and several clustering/triangle summaries. Neither on full graph
fidelity: A stays large and sparse, B becomes bimodal with tiny dense and large
sparse graphs. Node-count W1 does not improve at the final checkpoint, density
W1 worsens for B, and neither produces correct-sized outputs. The metric
advantage is worth preserving as evidence, not sufficient to declare B the
better general-purpose strategy.

**Are differences practically meaningful?** B's MMD changes and its switch to
10/50-node output regimes are large within this realization; A's initial speed
and B's early validation instability are clear. Differences around 0.0002 in the
best validation loss are not a persuasive practical basis for selection.
Training-seed variation and a single generation-seed Monte Carlo realization
remain unmeasured, so no statistical significance is claimed.

**Are they clearly undertrained?** They are clearly *poor generators*, but
“undertrained” is not established. Training loss largely plateaus after the
first 500–1,000 updates, and additional steps to 5,000 produce little objective
improvement. A improves clustering only slightly. B improves at 5,000 but first
worsens at 2,500. This could reflect optimization dynamics, representation or
size reconstruction/decoding constraints; the existing records do not identify
which. Poor fidelity alone does not justify an unbounded longer run, and a
plateau is not proof of convergence.

**Can we select a strategy?** Not conclusively. For a default, prefer **A's
simpler constant LR**, consistent with the pilot decision rule. This is a
conservative engineering choice supported by speed and overall stability, not
proof that A maximizes generation quality. Preserve B's favorable MMD results
and late stability as counterevidence.

**Proceed to Phase B?** Yes, to a bounded, predeclared development-budget stage
using A as the provisional schedule, with both structural diagnostics and
validation loss retained. Before committing to an expensive full budget,
prioritize a read-only trace of root-size metadata versus reconstructed leaf
size and binary-versus-weighted edge allocation on the already saved samples;
do not force sizes to 30 or silently change decoding. A second matched training
seed at selected fixed checkpoints would help distinguish a reproducible LR
advantage from one trajectory's regime switch. These are recommendations, not
experiments executed here. The 30,000-update schedule horizon is not evidence
that 30,000 updates are necessary, nor a prepared Phase B continuation command.
Current 5,000-update identities cannot be extended by editing the old configs.

## Sources, reproducibility and limitations

Authoritative inputs:

- `exp/protocol-engineering/lr-phase-a-ws0-a/` and `.../lr-phase-a-ws0-b/`:
  full `history.csv`, `protocol.json`, `identity.json`, `initialization.json`,
  `completion.json`, `numerics-through-00005000.json`.
- Each run's `generation-step-00001000/`, `generation-step-00002500/`,
  `generation-step-00005000/`: existing generated artifact and derived BN
  buffers (integrity-checked, not run), `sampling.json`, `provenance.json`,
  `validation-evaluation/metrics.json`.
- `reports/lr-pilot-phase-a/comparison-01/` retained unchanged. The present
  tables use original per-checkpoint metrics rather than rerunning its evaluator.

Reproduce from the repository root into a new analysis directory by copying the
scripts and changing their output directory, or inspect the completed artifacts
in place. Scripts refuse to overwrite completed results:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B reports/lr-pilot-phase-a/analysis-01/analyze.py
.venv/bin/python -B reports/lr-pilot-phase-a/analysis-01/supplement.py
```

The scripts import no model, likelihood, decoder or evaluator. They summarize
saved scalar records, verify hashes and create static figures only. All figure
PNGs also have PDF counterparts. `training-table.md`, `generation-table.md`,
CSV tables, `results.json`, `supplement.json` and input/verification manifests
provide the exact numeric evidence. A nonfatal font-cache permission warning
occurred while plotting; all figures were produced and inspected.

Limits: one training seed and one sampling seed, an effectively single-topology
source distribution, previously inspected development references, no held-out
confirmation, coupled changes of warmup and mild decay in B, different stochastic
consumption along decoder paths, limited checkpoint coverage and unresolved
mode/statistics behavior. Graph size, density and clustering vary together;
these marginal discrepancies cannot isolate one mechanism. No confidence
intervals, significance tests, causal claims about hierarchy operations or claims
of convergence are warranted. No model code, source data, historical artifacts,
commits or pushes were changed by this analysis.
