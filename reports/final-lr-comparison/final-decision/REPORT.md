# Final configuration decision: corrected width-64 HiGen

**Freeze constant Adam LR 0.0001 and a fixed budget of 15,000 optimizer updates
for every main run. Proceed with the main comparative research experiments under
the existing corrected protocol, explicitly reporting its generation failures.**

This is a pragmatic common-protocol decision, not a claim of optimal fidelity or
convergence. Lower LR gives substantially more stable trajectories and some real
structural improvements, but does not uniformly improve generation. Fifteen
thousand is the largest directly studied lower-LR budget; extrapolating to
30,000 has no demonstrated structural benefit. No further LR search is recommended.

## Evidence and controls

Four runs completed exactly 15,000 updates: WS p=0 at seed 1101 and IMDB A at seed
51101, each at LR 0.0005 and 0.0001. The lower-LR runs start fresh; the WS baseline
is the verified state-preserving Phase A/B trajectory. Materialized initial-weight
hashes, all logged source-order sequences, hierarchy caches, splits, root-statistic
fitting and calibration policies match within each dataset. Only LR and run/stage
provenance differ. All checkpoint/sample/provenance hashes were verified.

There are **12 existing checkpoint evaluations and 720 retained samples**, 60 per
checkpoint. References are the same 12 development graphs within each dataset.
Kernel settings and root-request lists match across LRs and checkpoints, with
sampling seed 601101 and continuous RNG within each set. Decoder-dependent RNG
consumption prevents treating generated graph indices as independent paired draws.
This decision uses no held-out test metrics.

No model was constructed, loaded or forwarded; no training, generation or new
checkpoint evaluation occurred. All original input files remain unchanged.

## 1. Learning dynamics and gradient stability

| Dataset | LR | Gradient median | P95 | P99 | Maximum | >100 | >1,000 | Recorded failures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| WS p=0 | 0.0005 | 0.10931 | 22.96670 | 323.80328 | 284,420.16 | 335 | 77 | 0 |
| WS p=0 | **0.0001** | 0.10451 | 0.52921 | 1.62150 | 21.04 | 0 | 0 | 0 |
| IMDB A | 0.0005 | 2.25689 | 57.93732 | 387.06205 | 57,665.38 | 483 | 64 | 0 |
| IMDB A | **0.0001** | 2.11257 | 8.74682 | 24.21121 | 339.87 | 15 | 0 | 0 |

Norms are pre-clipping derivatives of the objective; clipping is disabled. A lower
LR does not directly multiply these logged gradients by a smaller number: it
changes the optimization trajectory. The tail reduction is therefore meaningful
within these matched realizations. Percentiles over correlated training updates
are descriptive, not independent replicates or uncertainty across seeds.

There are zero recorded nonfinite multinomial results or numerical failures in
all four runs. Both LRs are finite; only the lower LR avoids the severe late
spikes observed in the baseline. Norms >10 are WS **1,132 → 6** and IMDB
**2,723 → 600**. Norms >10,000 are **11 → 0** and **7 → 0**, respectively.

| Dataset / updates | Mean train loss, 0.0005 / 0.0001 | Median calibrated validation, 0.0005 / 0.0001 |
|---|---:|---:|
| WS 1–5,000 | 0.65180 / 0.68109 | 0.60796 / 1.11330 |
| WS 5,001–10,000 | 0.63753 / 0.63658 | 0.66394 / 0.60921 |
| WS 10,001–15,000 | 0.56132 / 0.63710 | 0.70235 / 0.60723 |
| IMDB 1–5,000 | 0.80764 / 0.90234 | 0.84368 / 0.87321 |
| IMDB 5,001–10,000 | 0.76219 / 0.75288 | 0.83117 / 0.81675 |
| IMDB 10,001–15,000 | 0.75242 / 0.72762 | 0.84379 / 0.80048 |

The lower LR learns more slowly initially. WS has pronounced early calibrated
validation excursions: its whole-trajectory mean is actually **0.78019**, versus
**0.74256** for the baseline. It would be inaccurate to claim uniformly lower
validation loss. Its late validation is much steadier and its final loss is
**0.60648 versus 0.69318**. The baseline's late training-loss decrease accompanies
worse validation and extreme gradients; it is not evidence of better generation.

IMDB's lower LR improves late training and validation objectives. Final validation
is **0.80104 versus 0.85879**; its best recorded value is 0.79436 at update 14,000.
WS's lower-LR best is 0.60614 at 12,250. These minima are descriptive: the main
protocol will not select per-run checkpoints using the best validation loss.

![Saved training, calibrated validation and gradient curves](learning-comparison.png)

![Saved gradient distributions](gradient-distributions.png)

## 2. Generation at every predefined checkpoint

Metrics are unchanged: normalized per-graph degree/clustering histograms, 100
clustering bins, PSD Laplacian-TV kernel `exp(-TV/1)`, biased MMD² V-statistic,
and positive-weight binary topology projection. Original weighted artifacts
remain intact. MMD values may exceed 1 and are not the historical squared-TV
kernel. All measurable leaves, including hierarchy-invalid outputs, remain in
reported topology metrics.

| Dataset | LR | Update | Degree MMD² ↓ | Clustering MMD² ↓ | Node W1 ↓ | Hierarchy valid |
|---|---:|---:|---:|---:|---:|---:|
| WS | 0.0005 | 5,000 | 1.08038 | 1.19709 | 20.00 | 60/60 |
| WS | 0.0005 | 10,000 | 1.08102 | 1.26424 | 20.00 | 60/60 |
| WS | 0.0005 | 15,000 | 1.00706 | 1.21887 | 20.00 | 60/60 |
| WS | 0.0001 | 5,000 | 0.88064 | 0.97743 | 15.47 | 60/60 |
| WS | 0.0001 | 10,000 | 1.08184 | 1.21760 | 17.25 | 60/60 |
| WS | 0.0001 | 15,000 | 1.05338 | 1.02023 | 8.53 | 60/60 |
| IMDB | 0.0005 | 5,000 | 0.12724 | 0.45284 | 3.20 | 60/60 |
| IMDB | 0.0005 | 10,000 | 0.40802 | 0.83620 | 26.03 | 53/60 |
| IMDB | 0.0005 | 15,000 | 0.44181 | 0.79659 | 30.98 | 52/60 |
| IMDB | 0.0001 | 5,000 | 0.44477 | 0.69825 | 6.85 | 57/60 |
| IMDB | 0.0001 | 10,000 | 0.35514 | 0.66762 | 15.97 | 53/60 |
| IMDB | 0.0001 | 15,000 | 0.43887 | 0.75175 | 19.17 | 48/60 |

**Lower LR improves more than gradient magnitudes, but it is not a uniform
fidelity win.** At 15,000 WS node W1 improves **20 → 8.53** and clustering MMD²
**1.21887 → 1.02023**, while degree MMD² is slightly worse. IMDB node W1 improves
**30.98 → 19.17**, clustering MMD² improves modestly and degree MMD² is almost
unchanged. However, IMDB hierarchy validity worsens **52/60 → 48/60**, and its
triangle fidelity is worse. The excellent IMDB baseline/5,000 result remains
better than every lower-LR checkpoint on both MMDs; it must not be hidden.

![Saved MMD and node-W1 trajectories](structural-comparison.png)

### Size and community distributions

WS baseline outputs always have 50 nodes, as five ten-node communities instead
of the reference five six-node communities. Lower LR changes the decoded regimes:

| Lower-LR checkpoint | Exact WS graph-size distribution | Exact community-size frequencies |
|---|---|---|
| 5,000 | 18×34 graphs; 50×26 graphs | 2×136 communities; 10×164 |
| 10,000 | 42×25 graphs; 51×35 graphs | 2×25; 10×240; 11×35 |
| 15,000 | 18×34 graphs; 34×26 graphs | 2×188; 10×112 |

No lower-LR sample has the correct 30 nodes; no six-node community appears.
Mean size alone is misleading: at 5,000 it is 31.87, yet W1 is 15.47. At 15,000
mean size is 24.93 and W1 8.53. This is a genuine distributional improvement over
baseline, not recovery of the ring lattice.

For IMDB, generated mean sizes at lower LR are **27.12 / 36.67 / 40.00**, versus
reference 20.83 and baseline **18.67 / 46.80 / 51.82**. Lower-LR pooled community
mean/median/max are **9.46/8/56**, **14.19/5/56**, **12.37/6/56**; the validation
community mean/median/max are **6.41/5/19**. The baseline's final pooled mean is
18.40. Lower LR reduces the late community-size inflation, but the tail at the
56-node bound remains. Community frequencies are pooled equally across
communities, not treated as independent graph or training-seed replicates.

![Final graph-size and community-size distributions](final-size-distributions.png)

### Density, triangles, weights, connectivity and diversity

The full twelve-row secondary statistics are in `generation-summary.csv`.
At the common final checkpoint:

| Dataset / LR | Mean density | Mean local clustering | Mean triangles | Binary edges | Weighted mass | Exact topology classes |
|---|---:|---:|---:|---:|---:|---:|
| Real WS | 0.13793 | 0.50000 | 30.00 | 60.00 | 60.00 | One source class |
| WS 0.0005 | 0.04805 | 0.00800 | 0.58 | 58.87 | 60.00 | 51/60 |
| WS 0.0001 | 0.12874 | 0.15007 | 5.82 | 32.93 | 60.00 | 16/60 |
| Real IMDB validation | 0.56783 | 0.95201 | 507.67 | 109.17 | 109.17 | Not newly measured |
| IMDB 0.0005 | 0.08136 | 0.20097 | 74.35 | 85.48 | 91.72 | 59/60 |
| IMDB 0.0001 | 0.09235 | 0.21771 | 13.57 | 57.75 | 70.95 | 57/60 |

Means are graph-level averages; degree is not calculated as a ratio of mean
edges and mean nodes. For WS, density W1 improves **0.08988 → 0.04546** and
triangle W1 **29.42 → 24.18**, but all values remain far from the true ring
structure. Weighted mass is preserved while fewer binary edges carry larger
weights; weight preservation is not unweighted topology fidelity.

For IMDB at lower LR, triangles are **13.72 / 27.07 / 13.57**, versus baseline
**156.37 / 56.70 / 74.35** and real mean 507.67. Triangle counts depend strongly on
size/density and are affected by a heavy reference tail. Density W1 is slightly
better at 10,000/15,000 with lower LR, but degree and triangle diagnostics still
show substantial underconnection. This is not high-quality generation.

All **720 returned graphs are basic-valid and connected**. Internal weighted
hierarchy validity is a separate requirement, with the rates shown above.
Original failures are retained. Lower-LR IMDB has **3 / 7 / 12** underfilled
communities at the unchanged 56-node bound. Mean requested-root minus realized
leaf mass is **13.15 / 21.03 / 22.17**, versus baseline **0 / 7.02 / 1.40**.
Thus stability improvement has not solved completion and worsens this aspect at
the final checkpoint. The final internal-community deficit totals 1,312, while
the full requested-root-to-leaf deficit totals 1,330; these are distinct budget
scopes, not interchangeable metrics. All root-budget mismatch samples are
already among the hierarchy-invalid samples here; no historical validity label
was changed.

WS uniqueness counts are baseline **58/60/51** versus lower **48/43/16**. IMDB
counts are baseline **60/60/59** versus lower **59/51/57**. Diversity is not
inherently fidelity: the real WS distribution is one isomorphism class, so lower
uniqueness alone is not evidence of failure or success. None of the generated
WS sizes matches the true class.

![Secondary quality and budget completion, all checkpoints](secondary-quality.png)

## 3. Trajectories: no convergence shortcut

- **WS, 0.0005:** largely flat poor generation, persistent wrong size, and severe
  late optimization instability. Lower teacher-forced training loss did not help.
- **WS, 0.0001:** stable late optimization, nonmonotonic generation. Its best
  sampled degree/clustering MMDs occur at 5,000; its best size W1 and higher mean
  clustering occur at 15,000. The 10,000 checkpoint is worse than 5,000 on several
  structural metrics. There is no monotonic convergence claim.
- **IMDB, 0.0005:** strong 5,000 checkpoint, then marked size/MMD/validity decline.
- **IMDB, 0.0001:** degree/clustering MMDs improve from 5,000 to 10,000 and worsen
  at 15,000; node W1 and validity worsen throughout. Calibrated validation keeps
  improving late and therefore does not select the best generation checkpoint.

The network's mode-based allocation and finite generation bounds remain possible
contributors, not newly identified causal mechanisms. The 56-node bound is an
explicit training-derived per-community loop limit; reaching it with unspent
budget can produce incomplete hierarchies. It is not a demonstrated reconstruction
counting bug. Exact reasons for the learned predictions, the role of capacity,
and effects across training/coarsening seeds are not established by these records.
No critical setup/implementation defect requiring a new LR search was found.

## 4. Final common budget: 15,000, not 30,000

**Choose 15,000 fixed optimizer updates for every main model.** This is an
observed, computationally bounded common exposure, not the empirically best
checkpoint for each dataset. It is better justified than 30,000 because:

1. Lower-LR stability has actually been observed through 15,000; 30,000 is an
   untested extrapolation. No consistent structural trajectory supports doubling.
2. Lower LR learns more slowly initially. By 15,000, both datasets have better
   late calibrated validation than baseline and WS has its best observed size W1.
3. A common terminal budget avoids selecting a different favorable checkpoint
   per condition. Preserve 5,000/10,000 as predefined secondary trajectory points;
   use **15,000 as the primary endpoint for every condition and seed**.
4. IMDB's worsening late validity and nonmonotonic fidelity argue against blindly
   extending. Fifteen thousand halves the proposed update count relative to
   30,000 without asserting that shorter training has converged.

**Counterevidence:** 10,000 is better for lower-LR IMDB MMD/validity, and 5,000 is
better for lower-LR WS MMDs. Fifteen thousand does not dominate these shorter
budgets, and this analysis cannot prove it is optimal. The final choice balances
common training exposure, delayed low-LR learning and an observed ceiling. It is
not a claim that every extra update improves fidelity. Do not retroactively
select the best checkpoint from the three when presenting the primary results.

## 5. Freeze and launch recommendation

**Yes: freeze LR 0.0001 and 15,000 updates and proceed with the planned main
comparative experiments, without another tuning campaign.** Freeze the existing
width-64 capacity rule, corrected likelihood, training-only BN calibration,
training-only root fitting, decoder/mode/bounds, no clipping, split policy and
metric definitions as well. This freezes the specification of the research
protocol; no executable main-run configs or experiments were launched here.

The scope is a study of **this explicitly specified implementation with bounded
decoding**, not evidence of a faithful high-quality generator or exact published
benchmark reproduction. Required reporting is part of interpreting the frozen
protocol, not a request for another selection experiment:

- Use the planned independent training seeds and matched hierarchy comparisons;
  do not retune LR/budget separately for each graph condition or coarsening seed.
- Report all requested samples, weighted hierarchy validity, root-budget
  shortfalls, node/community distributions and topology metrics together. Do not
  silently repair, resample or discard invalid/incomplete generations.
- Keep final 15,000 primary, earlier checkpoints secondary, and validation/test
  roles explicit. Do not use held-out outcomes to revise this decision.
- Retain negative results. Multi-seed main experiments will measure uncertainty
  in the research questions, not serve as a new hyperparameter search.

Remaining limits: one matched training seed per development dataset; one shared
sampling seed; twelve validation references; WS's single source isomorphism class;
IMDB heterogeneity/duplicates; correlated samples/communities; only three observed
generation checkpoints; reduced width-64 capacity; data-dependent input widths
and generation bounds; incompletely reconstructed budgets; and no direct test of
30,000 updates. This decision cannot establish significance, global LR optimality,
causes of hierarchy sensitivity, or a universal convergence budget. Better
optimization stability and some marginal metrics must not be described as
uniformly better graph generation.

## Sources and reproduction

Primary saved comparison: `reports/final-lr-comparison/comparison-01/`.
Runs: `phase-b-ws0-a`, `phase-b-imdb-a`, `final-lr-ws0-1e-4`,
`final-lr-imdb-a-1e-4`, all under `exp/protocol-engineering/`. The WS baseline/5,000
metric path intentionally points to the inherited original Phase A artifact.

`results.json` and `decision.json` record the exact recommendation and full
precision. Tables: `training-summary.csv`, `training-blocks.csv`,
`validation-history.csv`, `generation-summary.csv`, `paired-checkpoint-deltas.csv`,
`saved-community-records.csv`, `saved-per-graph-statistics.csv`, `primary-table.md`.
All five figure pairs have PNG/PDF versions. Three figure pairs are copied
unchanged from the existing comparison; two visualize already saved statistics.

Reproduction command from the repository root (copy the script to a new sibling
directory first; existing completed outputs refuse overwrite):

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B reports/final-lr-comparison/final-decision/analyze.py
```

Only JSON/CSV records and artifact hashes are read; no graph metrics or checkpoints
are newly evaluated. `inputs-sha256.json` and `verification.json` verify immutable
inputs, controls and zero model execution. Previous results, model/configuration
code, decoder and metrics remain untouched. No commit or push was made.

## Final decision record

- **Learning rate:** constant Adam **0.0001** for all main conditions and seeds.
- **Fixed budget:** **15,000 optimizer updates**, with final 15,000 primary and
  predefined 5,000/10,000 checkpoints secondary; do not extend to 30,000.
- **Supporting evidence:** far smaller gradient tails, better late calibrated
  validation, improved WS size/clustering and some IMDB distribution metrics;
  a directly measured budget instead of an untested extrapolation.
- **Remaining limitations:** mixed generation trends, worse IMDB completion,
  persistent wrong sizes, one development training seed per dataset and no
  evidence of global optimality or convergence.
- **Freeze/launch:** **yes**, for the explicitly bounded comparative research
  protocol with all failures reported. No additional LR search is proposed;
  no main experiments were launched by this analysis.
