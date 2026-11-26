# Executive summary

**Scope:** 18 trained models; 15,000 updates each; 54 checkpoint generation sets,
3,240 retained samples; primary held-out reporting at 15k. Corrected width64 HiGen,
constant Adam0.0001, stable masked likelihood, training-only calibrated BN, no clipping.
All 14,055 verification checks passed. This analysis launched no new experiments.

| Condition | Degree PSD MMD² ↓ | Clustering PSD MMD² ↓ | Node W1 (nodes) ↓ | Generated nodes | Generated mean degree |
|---|---|---|---|---|---|
| WS p=0 | 1.1098 ± 0.0534 | 1.1658 ± 0.1240 | 16.00 ± 6.93 | 42.00 ± 13.86 | 2.472 ± 0.183 |
| WS p=0.1 | 0.5205 ± 0.1198 | 0.4309 ± 0.0957 | 0.67 ± 1.15 | 30.67 ± 1.15 | 3.286 ± 0.164 |
| WS p=1 | 0.2149 ± 0.0428 | 0.1237 ± 0.0486 | 4.33 ± 0.58 | 34.33 ± 0.58 | 3.125 ± 0.076 |
| BA | 0.3314 ± 0.1680 | 0.3153 ± 0.0066 | 3.33 ± 1.15 | 33.33 ± 1.15 | 2.935 ± 0.115 |
| IMDB A | 0.3222 ± 0.2059 | 0.5794 ± 0.1678 | 14.22 ± 10.16 | 34.18 ± 14.09 | 4.207 ± 2.260 |
| IMDB B | 0.1204 ± 0.0467 | 0.3963 ± 0.0298 | 5.96 ± 3.42 | 23.89 ± 7.33 | 6.096 ± 1.276 |

**RQ1:** the ring-lattice stress test is consistently hardest and fully rewired WS
has the lowest synthetic MMDs. This is a relative ranking: WS1 and BA still lose to
both simple training-only baselines on both primary MMD means. WS0.1 often has the
right30 nodes but only 3/6/14 topology classes among 60 outputs. Correct size or
conserved mass alone does not establish fidelity.

**RQ2:** IMDB B has lower final clustering MMD in all three matched seeds:
B−A = −0.32195, −0.01391, −0.21330; mean −0.18305 ±0.15623. Initial weights, source
order, source IDs and root requests match. Effect magnitude and intermediate
trajectories vary; this local pipeline comparison does not isolate triangle
placement, ordering, BN calibration or sampling effects. The historical direction
was opposite under a different protocol/kernel, so neither offset is universally best.

**Structural validity:** all 3,240 outputs are basic-valid and connected;3195 pass
weighted hierarchy checks. All 45 failures occur on IMDB and have root mass shortfalls.
At the primary checkpoint, A/B have7/6 invalid graphs out of 180 each. All remain in
reported metrics. Most saved completion traces do not expose leaf completion flags.

**Execution correction:** the first generation attempt failed before decoder/sample1
because journal integers reached a tensor-only root constructor. The isolated
adapter restores the input type; preserved failure/root/RNG hashes and two archived
constructor tests support no changed decoder or replaced draw. All trained identities
and export/journal chains verify. One training logging interruption was resumed.

**Limitations:** three seeds, one cohort/condition, one sampling seed/model, previously
inspected test cohorts, IMDB structural duplicates, degenerate WS0, size-dependent
metrics and reduced/different benchmark capacity. No claims of population significance,
causal motifs, convergence or universal HiGen limitations are warranted.

**Readiness:** ready for final formatting and presentation. No further tuning is
needed to report the completed study. See `FINAL_REPORT.md`, the CSVs and figure PDFs.
