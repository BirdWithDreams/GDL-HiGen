---
name: piz-slurm
description: Work with the piz.usilu.net Slurm cluster for project-independent preflight checks, file transfer, batch submission, job status, bounded logs, and output retrieval.
---

Use this skill when a task involves the `piz` cluster or its Slurm jobs. Keep the
workload's project instructions, resource choices, runtime, mounts, and scientific
settings as task inputs. This skill supplies cluster mechanics and concise evidence;
it does not supply application defaults.

Read [references/server.md](references/server.md) for cluster facts and the bundled
guide snapshot. Read [references/troubleshooting.md](references/troubleshooting.md)
when a transfer, SSH, scheduler, container, storage, or runtime failure needs
interpretation. Use [references/commands.md](references/commands.md) for the helper
CLI signatures and execution examples.

Use the six helpers for repeatable mechanics:

- `preflight.sh`: inspect reachability, tool availability and host paths. It does
  not prove container mounts, runtime compatibility or account permissions; check
  those separately inside an allocation when relevant.
- `sync.sh`: preview and transfer an explicit file list, wait for completion, and
  verify the selected destination files. Prefer non-deleting transfers.
- `submit.sh`: submit an existing batch script or render the generic asset template;
  resolve workdir and logs, preserve requested dependencies, and record the job ID.
- `status.sh`: query named jobs and accounting together; report unknown states and
  accounting lag rather than treating an empty queue as success.
- `logs.sh`: return bounded new log text with a cursor and truncation indication;
  keep scheduler status separate from application logs.
- `fetch.sh`: retrieve explicitly selected outputs to a local destination without
  deleting local files.

Keep receipts and cursors in task-selected ignored state outside the installed skill.
After transfer, verification, and submission, reconcile the receipt and scheduler
before retrying an uncertain SSH response. Do not submit a duplicate job blindly.
Batch independent reads, but preserve sequential transfer → verify → submit steps.
Choose nodes by job role (user policy, 2026-10-01; the guide does not state it):

- `adula` (A6000 shards) is for tests: smoke runs, debugging and short checks.
- `blas` and `claro` (MIG slices, faster GPUs) are for long runs and real
  experiments: `--partition=blas` or `--partition=claro` with `--gres=gpu:2g:1`
  (or another slice size the workload needs).
- Add `adula` to long runs only when a large batch would otherwise leave jobs
  pending after `blas` and `claro` are full.

Before starting a batch of jobs, check the free capacity of both the `normal` and
`filler` QoS, then spread the batch to run as many jobs in parallel as the two
allow:

- the account's per-user caps (`sacctmgr -nP show qos format=name,maxtrespu,maxjobspu`);
- what the account already holds (`squeue -u $USER -o '%i %q %b %T'`);
- the free GRES on the target node (`scontrol show node <node>`: `CfgTRES` minus
  `AllocTRES`; GPUs and shards share the same physical GPUs).

Fill `normal` first, put the rest on `filler` (`--qos=filler`), and leave only
the overflow pending. Filler jobs can be preempted by `normal` jobs, so put a
job there only if it resumes from its own checkpoint, and check for preempted
or requeued jobs when observing it. Report the placement (job → QoS) with the
submission evidence.

When asked only to submit, return after acceptance and evidence; monitoring requires
bounded checks or an explicitly requested later follow-up.

Delegate only bounded read-only interpretation when it saves context: file-scout for
locating files, source-tracer for a cross-file launch/config path, and
server-observer for named-job snapshots. Each agent must return compact evidence,
paths/line references where applicable, unresolved ambiguity, and no mutation.
For independent discovery or tracing alongside useful parent work, spawn these
agents with fresh history (`fork_turns="none"` when supported), supplying only the
assignment, relevant rules and expected evidence. Prefer direct tools for a single
lookup. Reuse an existing helper for related questions rather than one per poll.

The generic template in `assets/job.sbatch.template` contains operational boilerplate
only. Supply resources, runtime/container, mounts, workdir, logs, and workload from
the current task. CPU work does not automatically require a GPU. Verify resolved
images and account permissions before submission.
