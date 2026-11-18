# ORCA repair and baseline restart

Job75110: one gpu:1g:1 slice, Ego and Protein baseline workers concurrently. Added-objective runs excluded; prior Enzyme outputs and all historical W&B runs preserved pending explicit deletion clarification. New stage leaves previous source/checkpoints intact.

Observed failure: Ego validation graph self-loops cause ORCA to emit rejection without orbit-count marker; old wrapper parses empty output and raises ValueError. Corrected wrapper validates simple undirected input without mutating original graph, strips self-loops, reports nonzero exits/missing markers/malformed15-column counts, and returns zero orbits for edgeless graphs. Structural TV and EMD evaluations use consistent simple-graph projections. Model training targets and cached datasets unchanged.

Real ORCA regression checks passed on path3 versus its looped copy, edgeless graphs and simulated malformed output. All118 Ego validation graphs passed (98 graphs containing402 loops); all146 Protein validation graphs passed (no loops). Full evidence in orca_verification.json.

Memory logging: exact per-process PyTorch allocated/reserved lifetime peaks plus shared slice total/free usage sampled every0.5s. Scalars logged each epoch and evaluation to each existing condition's training run; gpu_memory.jsonl retains samples. Aggregate sampling can miss short instantaneous peaks. Earlier Enzyme source/results never rewritten. Ego had no trained checkpoint (failed during evaluator initialization); Protein had never started, so both start seeded baselines rather than pretending to resume trained weights.
