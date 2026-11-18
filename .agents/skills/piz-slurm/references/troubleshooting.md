# Troubleshooting piz and Slurm work

Treat each symptom as evidence to classify, then make the smallest task-authorized
next check. Keep raw application logs separate from scheduler state.

| Symptom | Checks | Interpretation |
|---|---|---|
| SSH fails or hangs | VPN, `ssh piz`, host/path preflight, then reconcile any submission receipt | Network failure, path/authentication failure, and an uncertain completed request are distinct; do not retry submission blindly. |
| Files are missing or extra after sync | Compare the explicit source list with the transfer receipt and destination listing | A still-running or broad copy can race submission; gate submission on completion and verification. |
| Job is pending | Query `squeue` state/reason and account/QOS/partition/GRES permissions | Pending is scheduler evidence, not application failure. Resource or policy constraints may be actionable. |
| Job vanished from the queue | Query accounting (`sacct`) and preserve unknown/query-failed results | An empty queue does not prove success; distinguish completed, failed, cancelled, and accounting lag. |
| Container cannot start | Resolve image path, requested mounts, workdir, partition/GRES, and scheduler rejection text inside the allocation context | Do not silently switch runtimes. Verify the image and mount assumptions. |
| Process is killed | Compare scheduler state/exit reason and application logs; check host-memory OOM versus CUDA OOM | A killed SSH process or guide diagnosis is not a universal cause. Evidence must identify the layer. |
| Output is absent | Confirm workdir/log paths, job terminal state, and selected output paths; inspect bounded logs | Absence can mean wrong paths, early failure, or incomplete accounting. Fetch only after evidence identifies files. |

Resource changes, environment changes, application parameter changes, and access
control changes require the task's authorization. Suggestions in the bundled guide
are remedies to assess, not automatic instructions.
