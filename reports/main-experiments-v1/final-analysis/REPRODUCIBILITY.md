# Reproducibility and verification notes

## Scope and commands

All analysis outputs are isolated under this directory. Original frozen code,
configurations, checkpoints, weighted graphs, metric records, source cohorts and
historical reports are read only. No training engine, model constructor/forward,
HiGen generation, random-graph generation, BN calibration forward, new checkpoint
evaluation or MMD computation is called by these scripts.

From the repository root:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -B \
  reports/main-experiments-v1/final-analysis/analyze.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -B \
  reports/main-experiments-v1/final-analysis/checkpoints.py
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/higen-final-mpl .venv/bin/python -u -B \
  reports/main-experiments-v1/final-analysis/figures.py
.venv/bin/python -u -B reports/main-experiments-v1/final-analysis/report.py
.venv/bin/python -u -B reports/main-experiments-v1/final-analysis/verify_outputs.py
```

These commands refresh derived outputs in this directory only. Copy the directory
before rerunning if you wish to retain a previous rendering. `analyze.py` can take
longer than plotting because it authenticates all 3,240 sample journals and loads
checkpoint states; it does not instantiate a model. Avoid running it while another
process is mutating experiment artifacts: input hash changes are errors.

## Data and seed provenance

The authoritative matrix is `configs/main_v1/matrix.json`; the frozen configuration
and identity seal is `reports/main-experiments-v1/manifest.json`. The final report
lists all 18 training seed/sampling seed mappings. Sampling seed = training seed
+500000, shared within matched IMDB A/B. Root requests use a continuous RNG stream;
no per-sample reseeding. Training/order/target seeds are +1000000/+2000000/+3000000.
Validation target seed9000001; train-only shape initialization seed8000001; inference
BN calibration seed9100001, batch2, all84 train graphs in canonical order.

Source generator seeds: WS141000/142000/143000 + index; BA241000+index; IMDB selection
341000. All archived cohorts/splits are reused. Source counts and IDs, cache
identity, source-code/dependency metadata and per-graph statistics remain in each
cache manifest. Split seed2026; 84/12/24 source-identity disjointness is verified.
SC0 offset2718 for the synthetic conditions/IMDB A; offset7001 for IMDB B. No
new coarsening was run. Original test references are identical within IMDB pairs;
the validation hierarchy representation is A's common archived cache.

Baseline seeds81001/82002/83003; real-real seeds91001/92002/93003. The verifier checks
actual saved baseline graph counts, hashes, fitting IDs, degree preservation and
fixed20E attempts, and real-real disjoint train-only subsets. It does not recreate
those graphs. Real-real uses12 versus60 train graphs for development calibration,
24 versus60 for final count calibration. It does not substitute held-out samples.

## Environment

The frozen run identities record Python3.10.22, PyTorch2.8.0, PyG2.6.1,
torch-scatter2.1.2, NumPy1.26.4, SciPy1.15.3, NetworkX3.4.2,
scikit-learn1.7.2 and igraph1.0.0 on Apple Silicon macOS CPU. Matplotlib only renders
existing data; spring-layout seed2026 chooses coordinates for saved examples.
No new dependency was installed for the analysis. Existing GraphGym optional
lightning/indexing/meshgrid warnings are retained in original logs.

## Verification coverage

`verification.json` records 14,055 provenance/data checks, 18 complete histories,
54 designated checkpoint states, 54 generation sets, 72 model-output evaluations,
1,800 baseline graphs, 60 baseline evaluation records and 30 real-real comparisons.
The same source/code hashes shared between runs are read once and checked against
each recorded identity. Each of3,240 sample journals matches the exported weighted
topology, hierarchy child mapping and continuous RNG metadata. Exports are also
cryptographically bound to completion/provenance/checkpoint records. Every model
output, including45 hierarchy-invalid graphs, remains in saved metric summaries.
The pre-existing readiness checks established raw-leaf isomorphism for all720
cached hierarchies; current archived hashes authenticate those same files. This
analysis additionally checks source/leaf counts and per-source descriptors.

`checkpoint-verification.json` / `checkpoint_diagnostics.csv` add54 finite Adam-state
checks and confirm fixed LR, scheduler position and unchanged initialized parameter
counts. Neither state inspection nor parameter counting constructs a network.
Unused lazy parameters are excluded by the existing checkpoint inventory convention.

`input-sha256.json` is the analysis input snapshot. `output-quality.json` reports
final hash stability, local-link checks, numeric aggregate checks and figure pairs.
Hashes authenticate available records, not undocumented off-pipeline actions.
Actual historical test inspection is acknowledged; no claim of pristine held-out
confirmation is made.

## Interruption and correction audit

The training `BrokenPipeError` at IMDB B52202 update3113 is preserved in
`failures-interruption-20261123-225735.jsonl`. The final model completes15k; its history
has all15000 updates and all60 finite validation values. The numerical sidecar
contains48 post-resume validation metadata entries. The initial segment's detailed
counter/BN metadata was not durably exported before the exception. The overwritten
latest/final interrupted aliases are not a separate preserved checkpoint3113 now;
this analysis does not invent an uninterrupted counterfactual or claim bitwise
resume equivalence from unavailable historical states.

The first WS0/1101/5k generation attempt failed at a root-constructor `.long()` call
before decoder invocation; zero draws existed. Its failure bytes, root request/RNG
journal and adapter hashes match the reviewed recovery record. The compatibility
adapter restores a scalar tensor type only. All18 saved adapter sidecars agree,
and the two archived constructor tests verify attribute/dtype equivalence and
no Torch RNG consumption. The complete science protocol/checkpoint identities
still match the original seal. No new corrective patch is made during analysis.

One analysis-only first attempt encountered `child_nodes=None` on leaf nodes in
its journal comparison helper. The helper now interprets absent leaf children as
empty when forming a topology signature; coarse membership and all edge weights
remain compared. `verification-attempt-01.log` is retained and the full rerun passes.
This was not an experiment failure or a change to metrics/graphs.

## Availability and inferential limits

All planned primary/secondary generation/evaluation artifacts are present and
verifiable. Not available: independent repeated generation seeds for each model,
new independent source cohorts, full leaf completion-event traces for most outputs,
all-update component-resolved gradients, and full first-segment numerical sidecars
for the interrupted run. Missing diagnostics are not fabricated or inferred from
coarse `remaining_weight=-1` sentinels. Available graph budgets provide directly
measured shortfalls independently of incomplete event traces.

Training timing sums logged update and validation intervals; generation timing
sums saved function intervals. Neither is a complete end-to-end process benchmark.
No new model or hyperparameter recommendation is selected using final test scores.

## Output navigation

- `FINAL_REPORT.md`: full scientific interpretation, methods, all primary seed
  values, secondary trajectories, limitations and linked evidence.
- `EXECUTIVE_SUMMARY.md`, `PRESENTATION_SUMMARY.md`: concise synthesis and slide plan.
- `primary_per_seed.csv`, `primary_aggregate.csv`, `primary_paired.csv`: final endpoints.
- `per_seed_all.csv`, `aggregate_all.csv`, `paired_B_minus_A.csv`, `paired_summary.csv`:
  all saved endpoint/trajectory comparisons and their sample SDs.
- `generated_per_graph.csv`, `generated_communities.csv`, `source_graphs.csv`:
  non-filtered scalar/community/source detail.
- `training_runs.csv`, `training_phases.csv`, `generation_runs.csv`: dynamics,
  finite gradient tails, measured intervals and budget/validity diagnostics.
- `baseline_per_seed.csv`, `baseline_aggregate.csv`, `baseline_verified.csv`:
  pre-existing baseline results and authenticated provenance.
- `rq2_pair_controls.csv`: equal initialization, full source order, raw graph hash,
  root requests, common validation cache and final references for all matched pairs.
- `figures/`: eleven PNG/PDF pairs. Saved-example selection is documented in
  `figure-example-selection.json`; no best-sample selection is used.
- `analysis-data.json`: machine-readable full derived records, including original
  scalar arrays and validity statuses. `verification*.json`, logs and hash manifests
  make verification scope explicit.

No commit/push and no historical artifact edits were performed.
