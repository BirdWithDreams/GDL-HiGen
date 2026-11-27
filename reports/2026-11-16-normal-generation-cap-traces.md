# Normal generation cap traces and earlier root discrepancy

## Setup and scope

Generated and traced eight CPU graphs for each of generation seeds 1234, 1235 and 1236 for each of two independently trained models: BFSDC training seed 1234, checkpoint epoch 400, and within-community permutation seed 5678, training seed 1234, checkpoint epoch 600. The selected epochs minimize the mean of four validation MMDs across generation seeds 1234–1236 among epochs 400, 600, 800 and 1000. Inputs and checkpoint paths and hashes are recorded in each trace; configurations are `exp/ordering_full_seed_1234/bfsdc.yaml` and `exp/ordering_full_seed_1234/within_community.yaml`. Both use the existing false-connectivity split and fixed hierarchy. Normal `NumEdges_None` generation was used without artificial cap, zero-edge or zero-root overrides. The checked dataset retains known train/test topology overlap; exact historical working-tree provenance remains incomplete.

Trace artifacts are `results/normal_trace_20261116_<bfsdc|within>_<1234|1235|1236>/trace.json`, with copied configurations in each output directory. The trace wrapper records per-step state and final hierarchical block totals but infers stop reasons rather than receiving an explicit internal reason flag. It does not independently establish behavior-neutrality across all paths, all intermediate finiteness, or checkpoint provenance. Matching RNG seeds does not guarantee the same random choices after model paths diverge. No training or MMD scoring was run. These traces characterize generated samples; they are not a graph-quality evaluation.

## Results

| Model | Generation seed | Graphs | Leaf parts exceeding budget | Leaf parts incomplete at outer cap | Root total mismatches | Bipartite block mismatches |
|---|---:|---:|---:|---:|---:|---:|
| BFSDC | 1234 | 8 | 32 | 0 | 0 | 0/51 |
| BFSDC | 1235 | 8 | 36 | 0 | 0 | 0/65 |
| BFSDC | 1236 | 8 | 35 | 0 | 0 | 0/60 |
| Within | 1234 | 8 | 30 | 1 | 0 | 0/47 |
| Within | 1235 | 8 | 33 | 2 | 0 | 0/61 |
| Within | 1236 | 8 | 33 | 0 | 0 | 0/54 |

All 48 root totals matched input budgets; all 48 leaf totals differed from them. The BFSDC run had 103 leaf parts, all above their parent budgets. The within-community run had 99 leaf parts: 96 above budget and three equal to budget but incomplete at the outer cap. All 338 unordered bipartite blocks, including absent parent pairs, matched their parent off-diagonal weights. Counts are per community or graph, not independent training replicates; the three generation seeds characterize sampling of one checkpoint per arm. These observations do not establish population rates or an ordering effect.

The three incomplete parts occurred in two generated graphs: within seed 1234 graph index 6 part 0, and seed 1235 graph index 7 parts 1 and 2. Their final traced pre-cleanup steps were at 124 nodes, exactly matching the leaf outer cap; their budget/edge totals were 17/17, 11/11 and 10/10, respectively. All had `is_completed: false` and their last sampled row added no edge. Under the strict `>` Bernoulli stop condition, reaching equality does not itself complete a part. The final community node counts after isolated-node removal were 11, 8 and 6, respectively. The state and code support an outer-cap interpretation for these samples; no internal stop-reason flag is stored.

## Earlier short-run root discrepancy

Reopened all 12 saved `exp/disconnected_prefix_multistep/generated.pickle` graphs from the 16-step engineering diagnostic. Every root-level generated part had 11 nodes, `is_completed: false`, and one unit in `remaining_weight`; every parent adjacency total was exactly one below the recorded input budget. The current normal traces using the same underlying `data/paper_split/enzyme` cache show a root outer cap of 11. Together with the fixed outer loop in `model_higen.py`, this strongly supports root cap exhaustion as the mechanism behind the recorded discrepancy, rather than a discrepancy in how the input budget was stored. The old run did not preserve its individual step traces or explicit effective cap, so the precise historical execution is not independently proven. Its short-run checkpoint and generation history differ from the completed models tested here.

## Interpretation and next work

Natural cap exhaustion is observed for this within-community checkpoint under two generation seeds. The sample is far too small and uses too few independently trained models to claim that one ordering causes cap exhaustion more often. Parent-budget overruns and cap behavior are generator properties that should be documented when interpreting the existing MMD results; their effect on those results is unknown.

Before the community-block study in `TODO.md`, decide the intended stopping and budget semantics using the paper and upstream implementation, then design targeted tests for equality, zero budget, overshoot and cap exhaustion. Do not silently change the generator: any correction changes the experimental setup, requires a `protocol.md` update, and needs matched BFSDC and ablation reevaluation. Preserve these traces and earlier outputs.
