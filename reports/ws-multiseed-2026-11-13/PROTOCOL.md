# Fixed multi-seed Watts–Strogatz validation

This protocol was recorded before training or test evaluation. Branch:
`new-datasets`. Prior uncommitted environment, integration and preliminary work
is retained. No commits or pushes are authorized by this experiment.

## Cohorts and splits

Ordinary `networkx.watts_strogatz_graph(n=30,k=4,p=p,seed=base+sample_id)`, exactly
one call for every sample ID 0…119. Fresh cohorts use bases 141000, 142000 and
143000 for p=0, 0.1 and 1, respectively; they are not nested extensions of the old
30-graph cohorts. Every sample is retained raw. Disconnected inputs would fail
explicitly, without resampling or taking a largest component; all selected raw
samples are connected. At p=0, 120 distinct RNG seeds still yield one identical
ring-lattice topology, a degenerate distribution rather than 120 structural examples.

Use `RandomState(2026).permutation(120)` and disjoint slices of 84/12/24. Each p
condition has one fixed cohort, split, and cache shared by all three training seeds.
SC0 remains two-level, K=3…7 for n=30, 1,000 initializations, per-sample spectral
seed 2718+sample_id. No coarsening algorithm, ordering, feature or likelihood change.
Cache identity incorporates data/split/coarsening parameters, source hashes and
relevant library versions. Every original graph/HG and split is audited before
training; all manifests and per-graph properties are archived.

## Models, sampling and metrics

The `model` dictionary is identical to the previous preliminary baseline: the
smoke-width CustomGatedGCN+Transformer, eight GPS layers, width 16, six-component
mix_multinomial, BFSDC ordering and NumEdges completion. Keep all optimizer,
learning-rate, augmentation, feature and node-size settings unchanged. CPU, one
OMP/OpenBLAS thread, AMP off, batch size two, zero workers. Training seed controls
Python, NumPy, PyTorch, initialization, shuffling and subgraph sampling.

| p | Training seeds | Sampling seeds |
|---|---|---|
| 0 | 1101, 2202, 3303 | 501101, 502202, 503303 |
| 0.1 | 11101, 12202, 13303 | 511101, 512202, 513303 |
| 1 | 21101, 22202, 23303 | 521101, 522202, 523303 |

All nine training seeds are distinct; all nine sampling seeds are distinct. Run
sequentially. Each model starts fresh and receives 30 epochs × 42 optimizer steps
= **1,260 updates**, **11,340 total**; save/evaluate only the fixed epoch-30
checkpoint. No validation/test selection or adaptive training. Model/root/degree
statistics are fitted only on the 84 training graphs. Test references remain out
of all fitting; run test evaluation only after all nine training/generation jobs.

For each checkpoint, set the sampling seed **once after model construction/load**
and generate 60 graphs with batch size one and a continuously advancing RNG.
Never reset seeds between graphs. Preserve the original mode/approximate-mode
sampler (binomial/mixture modes plus stochastic multinomial best-of sampling).
These are independent draws from that existing sampler, not a switch to fully
ancestral probability sampling. Genuine duplicates under this discrete sampler are
retained and reported. RNG continuity and initialized-parameter hashes are audited.
No generated graph is forced to N=30 or filtered for size/validity/uniqueness.

Preserve original weighted outputs. Evaluate independent binary projections of
strictly positive edges, keeping every node. Primary metrics: biased per-graph
histogram MMD² with `k=exp(-TV(x,y)^2/(2*sigma^2))`, sigma=1, normalized degree
histograms, and 100 clustering bins on [0,1]; diagonal kernel terms included.
Compare all 60 generated samples against the same 24 held-out graphs per condition.
Retain previous estimator and settings exactly. Secondary diagnostics: node-count
distribution/Wasserstein distance, mean degree, clustering, connectivity, weights,
HG consistency, communities and diversity. No size matching or projection files
overwriting weighted artifacts.

Report arithmetic means and **sample SD (ddof=1)** across the three run-level
metrics. For node count and degree, first average each run's 60 graphs and then
aggregate its three run means; report within-run distributions separately. Do not
pool 180 outputs and call their variability training-seed uncertainty. No causal
or definitive ranking claims from three models and one shared cohort per condition.

## Execution and bounds

From the repository root in the existing Python 3.10 `.venv`:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR=/tmp/higen-matplotlib
.venv/bin/python -u -B -m scripts.prepare_ws_multiseed > reports/ws-multiseed-2026-11-13/preprocessing.log 2>&1
.venv/bin/python -B -m scripts.test_ws_integration > reports/ws-multiseed-2026-11-13/baseline-contracts.log 2>&1
.venv/bin/python -B -m scripts.test_ws_multiseed > reports/ws-multiseed-2026-11-13/multiseed-contracts.log 2>&1
.venv/bin/python -u -B -m scripts.run_ws_multiseed > reports/ws-multiseed-2026-11-13/execution.log 2>&1
.venv/bin/python -u -B -m scripts.summarize_ws_multiseed > reports/ws-multiseed-2026-11-13/summary.log 2>&1
```

The sequential dispatcher imposes a 300-second limit per training/generation
subprocess and 60 seconds per evaluation. Failed/time-limited commands are recorded
and halt dispatch; no condition/seed is silently excluded. It refuses to overwrite
existing run directories. Exact child argv, timings and return codes are recorded
in `commands.json`; full settings in `configs/ws_multiseed/` and archived checkpoint
configs. Dataset preparation has a fixed bound of 360 small graphs and does not
run model training. No full-size paper model or larger-node experiment is started.

Changes from the previous task are experiment configurations/driver/audits and an
optional explicit sampling-seed reset once per run. This separates model seed from
generation seed without changing the sampler's probability logic. RNG/initialization
hash recording is observational; no new learned parameters or graph mutations.
