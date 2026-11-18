# piz and Slurm operational reference

Guide snapshot: `Slurm-Setup-USER_GUIDE.html`, imported from the user-supplied
local guide on 2026-09-08 UTC.
SHA-256: `264b1e790df428721a90ce9470b1d5267d3750748bcb07006e9955aa4b5adc56`.
Use the snapshot for detailed wording and anchors; its import date is not a
publication date. Current account access and scheduler responses take precedence
over dated quotas or hardware inventory.

## Connection and execution boundary

The cluster host is `piz.usilu.net`; use the configured `ssh piz` alias when it
exists. Off-campus access requires the institutional VPN. Login-node work is limited
to light editing, file operations, inspection, and submission. Heavy computation and
environment builds belong inside Slurm allocations. See `#1-connecting-to-the-cluster`,
`#vpn-required-for-off-campus`, and `#3-using-the-slurm-scheduler` in the guide.

The guide warns about the login-node process reaper and VS Code Remote Server; use
lightweight file access or an allocated environment instead of relying on a long
running login process (`#process-reaper-watchdog`, `#vs-code-ssh-fs`).

## Resources and containers

MIG resources require the explicit `blas` partition. RTX A6000 shard resources use
`adula`. MIG has hardware isolation; adula shards share a physical GPU and VRAM, so
a shard is not an isolated fraction of GPU memory. Check the account's actual
partition/GRES permissions and QOS limits before choosing resources. Validate GPU
RAM/CPU ratios and read scheduler rejection messages as evidence (`#gpu-resources`,
`#choosing-a-partition`, `#priority-qos--resource-limits`).

The `team` account has the `normal` and `filler` QoS. Their per-user caps are
separate and add up, as observed with `sacctmgr` on 2026-10-01:

| QoS | Max running jobs | Max GRES per user | Preemptible |
| --- | --- | --- | --- |
| `normal` | 3 | gpu=2, shard=4 | no; it preempts `filler` |
| `filler` | 4 | gpu=4, shard=8 | yes |

A 4-shard job therefore fits once in `normal` and twice in `filler`. Each MIG
slice counts as one `gres/gpu`, so one-slice jobs fit twice in `normal` and four
times in `filler`. A job over the cap pends with reason `QOSMaxGRESPerUser`. At
most 20 jobs may be submitted across all QoS combined.

Nodes, from `sinfo` and `scontrol show node` on 2026-10-01 (each node is its own
partition; the `team` account may use all three):

| Node | GPUs | GRES | CPUs |
| --- | --- | --- | --- |
| `adula` (default) | 4 RTX A6000, 48 GB | `shard` (16) or `gpu:rtx_a6000` (4) | 120 |
| `blas` | 4 RTX PRO 6000 Blackwell, 96 GB, as MIG | `gpu:2g` (4, 48 GB), `gpu:1g` (8, 24 GB) | 120 |
| `claro` | not in the guide; MIG | `gpu:2g` (2), `gpu:4g` (1) | 88 |

Whole-GPU jobs of other users on `adula` reduce the shards left. A MIG job must
name its partition (`--partition=blas` or `--partition=claro`); without it, it
goes to `adula` and pends forever. The RAM limit is 1.2 × the slice VRAM.

CPU-only jobs are capped at **1 GB of RAM per allocated CPU**. Requesting more is
rejected at submission time, before a job ID exists, with
`Rejected: CPU-only jobs are limited to 1 GB RAM per CPU`. Size a CPU-only job by
choosing `--cpus-per-task` at or above the memory it needs in GB (8 CPUs for 8 GB),
or request a GPU. Observed 2026-09-22 on `adula`.

GPU jobs require a container. Available container families include pip, mamba, uv,
and pixi. Choose the runtime
from the workload. Container working directories default to home, so set the desired
directory explicitly. Home is available; declare required `/data`, `/share`, and
optional `/scratch` mounts explicitly. The guide describes home/share as writable
NFS and curated `/data` as read-only; check scratch availability (`#container-jobs`,
`#storage-layout`).

The short `uv` image name was observed to be unreliable over non-interactive SSH on
2026-09-07; `/slurm/containers/massif-uv.sqsh` worked in that observation. Treat this
as dated compatibility evidence: resolve and verify an image path before use rather
than changing every workload to uv.

## Storage and remote development

Keep project data and outputs in explicitly selected locations. Do not infer mount
visibility or writeability from a previous run. Use explicit file lists and verify
transfers before submitting dependent work. See `#4-storage--etiquette` and
`#best-practices`.

The guide's permission and quota wording is account-dependent and has some variation;
the current account and scheduler response resolve that uncertainty. The guide is
operational documentation, not authorization to install software, create keys,
alter account configuration, send notifications, or run experiments.
