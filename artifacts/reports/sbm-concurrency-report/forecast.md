# SBM concurrency and 1,500-epoch forecast

Date: 2026-11-08. All bounded capacity checks completed. Current instance: RTX 4070 Ti, 12,282 MiB GPU memory, 28 available logical CPUs and approximately 58 GiB available host RAM at inspection.

Recommendation: run all three planned experiments concurrently: width 128 / Adam wd 0, width 64 / wd 0, and width 128 / wd 1e-4. This is a verified three-process capacity, not a measured hard maximum. Four or more were not tested.

The throughput checks used the verified BiasedTransformer implementation and known-parent community masks, the existing 128/32/40 disjoint caches, batch size 2, no AMP, Adam 5e-4, seed 1234, unchanged encodings/Louvain/BFSDC and released sampling. Each worker trained for two complete epochs and saved its checkpoint. The triple case then exercised real train/validation objectives and generation/MMD in all three processes. Old snapshots and prior results were preserved. These are resource diagnostics, not performance experiments. Their early validation MMDs are not used to judge model quality or select a configuration.

The paper mapping and unresolved protocol choices remain in PAPER_CONFIGURATION_AUDIT.md. The mask and architecture were rechecked against [Appendix C.1](https://arxiv.org/html/2305.19337#A3.SS1) and the training settings against [Appendix D](https://arxiv.org/html/2305.19337#A4) before preparing this diagnostic. Concurrency and two-epoch timing are engineering choices.

| Concurrent training runs | Measured seconds per epoch per run | Forecast to finish that group, 1,500 epochs each |
| --- | ---: | ---: |
| 1 | 28-31 from prior checks/history | 14-16 h |
| 2, both width 128 | 33.64-35.32 | about 18-21 h |
| 3, planned mixed-width set | 37.08-38.83 | about 20-24 h |

Forecasts include evaluation every 20 epochs: real training/validation objectives plus three generated sets of 32 graphs and all four MMDs. The pair forecast is approximate because concurrent evaluation was only measured for the triple case. The three-run recommendation requires one resident model per process, switching between training and evaluation; do not add three extra resident GPU evaluator models.

The sampled GPU memory peaks were 4.19 GiB for two runs and 5.35 GiB for the triple case, including evaluation/generation. Samples were one second apart and can miss transient peaks. Summing each process's individual PyTorch peak reserved memory gives 7.30 GiB for the triple training case, excluding CUDA context/driver overhead. This also leaves useful headroom within 12 GiB. Group-average GPU utilization was approximately 46% for two and 63% for three, including startup and different workload phases. No memory failures or non-finite losses/gradients occurred.

The prior long run's first 1,500 epochs averaged 31.30 s/epoch, approximately 13.04 h of training. The prior representative epoch-1000 evaluation benchmark costs 112.93 s per three-seed check including comparable train/validation objectives. Seventy-five checks add 2.35 h to a standalone run, giving about 15.4 h for width 128. Width 64's prior short check gives about 13.9 h with the same evaluation allowance. Three serial runs are therefore around 45 h in total.

For the triple benchmark, the slowest process averaged 38.46 s/epoch. During concurrent evaluation, train plus validation objectives took about 24 s per process; generation/conversion/four MMDs on 32 graphs took 43-45 s. Extending that one-seed timing linearly to three seeds gives approximately 158 s per evaluation event for the group. The arithmetic point projection is 19.3 h for all three, including evaluations. The recommended 20-24 h range allows for the short two-epoch measurement, different sampling seeds, changing generated graph sizes, system load and checkpoint overhead. It is an engineering forecast, not a confidence interval. If all training is paused and the three evaluations are serialized, the same arithmetic gives approximately 23.1 h before further margin.

Evaluation timing here used fresh epoch-2 weights, so generation lengths can differ from the epoch-1000 reference. The single-run long history is also from the older unmasked run; the new masked checks provide a current short comparison. Epoch 0 evaluation, final selected-checkpoint testing and model startup add a small amount beyond the 75 repeated checks. These estimates assume the present 128 training graphs. Expanding the dataset requires a new compute forecast based on updates and graphs seen.

Evidence: concurrency-20261108/results.json, summary.json, historical_epoch_timing.json, each worker's result.json and training.yaml, per-second capacity.json, logs, and concurrency-protocol-20261108.json. Benchmark source: benchmark_sbm_concurrency.py, SHA256 9ce05c7badd8082eac9b31ef599a8c5ea9d8bd53bfe93215be6d3c34979b8de3.

The supervised job higen-sbm-concurrency-20261108 exited after CONCURRENCY_CHECKS_COMPLETE; the GPU was idle afterward. No long training trial was launched.
