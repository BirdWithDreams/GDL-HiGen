# Read-only IMDB training-tensor audit

## Finding

Across the 70 coarse-isomorphic source pairs, controlled calls to the actual `HigenData.__getitem__` and `collate_fn` give **26 exactly equal numeric/tensor representations, 43 with reordered edge/candidate arrays encoding the same weighted edge/target mapping, and one (TU source 968) with a different labeled cross-community edge/target mapping**. These counts hold for each of three reset sampling states (51101, 52202, 53303). Equality checks include shapes, dtypes and exact values, treating identical NaN padding as equal; this is tensor equality, not pickle-byte equality. No tolerance-based numerical matching is used. Strings and arbitrary object metadata are not counted as model inputs.

| Classification | Count | Interpretation |
|---|---:|---|
| Exact numeric/tensor equality at tested batch boundary | 26 | No measured model-input difference under these reset states |
| Edge/candidate ordering differences with equal canonical edge-target maps | 43 | Representation permutations, not changed unlabeled edge budgets |
| Different labeled edge/target mapping | 1 | Source 968; between-community leaf adjacency differs |

## Pipeline and consumed information

`HiGeN_Runner` splits the loaded HGs in the fixed manifest order, serializes each training item as a list containing one BFSDC HG, and constructs `HigenData`. The audit reads these **actual archived training files**, not freshly coarsened graphs. `__getitem__` unpickles a fresh item, establishes parent/root links, clones the parent graph, constructs edge features and SignNet/RWSE/Cycles positional/structural features, samples up to five autoregressive part steps per level using a dataset-local NumPy RandomState, and builds part prefix graphs and target candidate edges. `to_joint_aug_bp=all` builds all between-community targets, rather than randomly selecting one pair.

The outputs are `(part samples, bipart samples, parent graph)` per level. `collate_fn` assigns batch IDs and graph/sample counts, shifts parent-node indices, and creates PyG batches with offset indices, pointers and follow-batch vectors. CPU `to_device` does not change their values. `Graph_Gen_MultiLevels.forward` passes each level to `Conditional_Graph_Gen.forward`; parent/part/bipart GNNs consume graph and augmented adjacency, node/edge and PE/SE features, and parent links. Part and bipart likelihoods use candidate `edge_index_aug`, labels, remaining/cut/self weights, parent budgets, graph/part sizes, sample counts and batch grouping indices. Thus adjacency order, candidate order and grouping arrays can reach both GNN and likelihood computation.

Cached graph names and source IDs establish identity but are not numerical likelihood targets. The audit conservatively compares *all* tensors and numeric fields emitted at the forward-input boundary; not every emitted attribute is necessarily used on every model branch. It does not claim that merely differing serialized HG fields affect the model.

Relevant source: `utils/higen_data.py` (`HigenData`, augmentation functions), `utils/graph_helper.py` (`save_load_graphs`, `PMF_stat_HG`), `higen_runner.py` (training loader and loop), `model_higen.py` (level forward and likelihood), and `utils/gnn_model.py` (GNN features).

## Where pairs first diverge

All controlled part-sample outputs and the level-0 batches match. The measured differences are at level 1 in the parent edge arrays and all-bipart candidate arrays. Forty-four pairs have different `parent.edge_index`, aligned `edge_weight` and `edge_feat`, and bipart `edge_index_aug`; 43 have different label-array order. Twenty have different augmented edge-weight array order, and 19 have different `num_aug_edges` ordering, reflecting reordered community-pair blocks. Sorting edges together with their weights or candidate labels recovers the same mappings for 43 of these 44 pairs. The representation order already exists in the serialized training HG parent/child-bipart representation and is exposed by `__getitem__`; PyG collation propagates it. This is consistent with earlier equality of sorted coarse adjacency and leaf topology; those checks did not preserve serialized edge-array order.

Representative source **277** has no differing tensors after controlling NaN padding and random state. Source **968** has the same community sizes and coarse budgets but 14 leaf edge positions in the adjacency symmetric difference, all between communities. Its bipart candidate edge mapping differs even after canonical edge sorting. The previous topology audit found internal community graphs isomorphic for every pair. This audit does not recover original-source vertex permutations, so source 968 cannot be attributed specifically to changed node order versus changed community membership.

## Randomness and experimental comparability

For each source and each of three states, Python, global NumPy, Torch CPU and dataset-local NumPy generators are reset before evaluating A and B. Every paired dataset-local generator finishes in the same state. Each `__getitem__` reads a fresh HG, so in-memory PE and parent-link mutations are discarded; no cache is rewritten. Matching NaNs in padded SignNet eigenfields were initially reported as differences by ordinary `torch.equal`; the audit corrects this and reruns the comparison. The first harness attempt also required the same `update_config_with_defaults` normalization used by the actual application; the final execution uses it.

The archived A/B/C/D configs have matched source order, split IDs, model/training settings, BFSDC policy, CPU workers=0, shuffle=true, batch size 2, 42 batches per epoch and 1,260 updates. All four initial materialized-parameter SHA-256 values match within each training seed. Dataset-local sampling is stateful across real training: this audit deliberately pairs isolated items under controlled states, rather than claiming to replay every historical minibatch. Changes in graph/community sizes in the 14-source group can change subsequent RNG consumption. Torch's shuffled sampler and model operations share a random-state stream; equal seeds alone do not prove an identical 30-epoch batch trajectory when forward paths consume different amounts of randomness. The original runs did not log full batch sequences, so exact historical sequence identity cannot be verified retrospectively.

The archived A/B validation and test HG files differ, but training uses only training files; graph-generation statistics are fitted on training HGs; fixed epoch 30 is used without validation selection. Evaluation uses identical raw held-out graph IDs and metric kernels. C/D use A validation/test HGs. This limits the validation-representation concern under the implemented protocol.

## Interpretation and decision

D is not a numerically identical-input control: at least 44 of its 70 swapped sources change numerical array representations, including one different labeled cross-community target mapping. The observed D effect is therefore compatible with representation/order sensitivity, stochastic training amplification, or the one changed mapping. It does not establish that an edge permutation changes the exact mathematical model, nor that source 968 causes the observed effect. Scatter reductions, attention/encoding paths, random masks and optimization can make the practical trajectory sensitive even when weighted graphs are equivalent. No forward/loss invariance test was performed, and no nondeterminism diagnosis follows from this audit alone.

The previous swaps remain trustworthy as comparisons of *complete cached training representations*. They should not be described as an intervention only on intrinsic coarse graph structure or only on triangle placement. The 26 exact pairs cannot individually explain a controlled-input difference in the tested states; their outcomes can still be affected by changed other samples, optimizer history and sampling states. Three matched seeds do not establish a general permutation effect.

No additional training control is required to preserve that scoped conclusion. Close the experimental phase. For teammates' permutation/backbone work, record edge/candidate ordering and RNG trajectories explicitly; the present audit documents the confound without assigning a causal mechanism.

## Reproduction and limits

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -B -m scripts.audit_imdb_training_tensors
```

Run from repository root with the existing environment. `scripts/audit_imdb_training_tensors.py` reads archived A/B training files and the fixed pairing analysis; `per-source.json` records source IDs, ranks, reset seeds, differing fields and canonical mapping checks. `comparison.csv` gives compact classifications. The harness collates each item as a one-graph batch to isolate per-source differences, rather than reconstructing every original two-graph minibatch. It compares numeric fields at the forward boundary, not gradients, model-forward-created caches or every string/object field. Canonical edge sorting establishes edge/label equivalence, not a proof of full model permutation invariance. No architecture, historical dataset/cache, checkpoint or generation artifact was modified. No training, regeneration, commit or push occurred.
