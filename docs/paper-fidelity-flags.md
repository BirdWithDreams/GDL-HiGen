# Paper-fidelity flags

Each flag is read with `config.model.get(name, default)`. Defaults reproduce the released behaviour exactly,
so both the released and the corrected pipeline can be run from the same code.

| Flag | Default | Released code | With the flag | Affects |
|---|---|---|---|---|
| `fix_parent_lookup` | `false` | Parent features are read as `parent_graph.x[part_id]`, but `part_id` is local to each source graph while `parent_graph.x` is concatenated over the batch, so graphs after the first read the wrong parent. | Uses the global (batch-offset) parent index `parent_node_id[ptr[:-1]]`. | Training and batched evaluation |
| `fix_loss_reduction` | `false` | Averages using `count_nonzero` of the losses as a "present" mask (a valid loss of exactly 0 is dropped) and then `nan_to_num`. | Counts present samples/parts/graphs explicitly (clamped to at least 1); no `nan_to_num`. | Training |
| `fix_gen_prefix_block` | `false` | When generating a leaf community, the empty prefix graph yields a 1x0 adjacency, so the second node sees a 2x1 block (edges (0,0),(1,0)) whereas training sees 2x2 (edges (0,1),(1,0),(1,1)). | Pads the generated prefix to a square `node_id_in_part x node_id_in_part` adjacency. | Generation only |
| `gen_sampler` | `released` | Mixture component by argmax; `gen_completion` may use modes / best-of-N sampling. | `ancestral`: categorical draw of the component (paper Algorithm 2), forces plain draws (no mode, `n_sample=1`). | Generation only |
| `leaf_stop_inclusive` | `false` | Leaf Bernoulli generation stops only when generated weight is strictly greater than the budget (continues at equality). | Stops when generated weight is greater than or equal to the budget. | Generation only |

## Checkpoint selection protocols

`utils.evaluate_metrics.select_checkpoints(out_dict, stats)` summarises selection over the evaluated epochs
(only epochs with every requested stat in both validation and test). `compute_metric` logs and pickles it
under the key `selection`; existing outputs are unchanged.

- `released`: for each metric separately, take the epoch with the smallest validation value and report its test
  value. This is the released evaluator's rule. It is an optimistic tuning rule, because each metric may use a
  different checkpoint.
- `single`: one checkpoint for all metrics, the smallest sum of per-metric validation ranks (ties go to the
  earliest epoch). This is the trustworthy protocol: all reported test numbers come from one model.
- `final`: the last evaluated epoch.

For the validation set to be trustworthy also set `dataset.shuffle_before_split: true` and
`dataset.holdout_validation: true` (both already implemented in `higen_runner.py`).
