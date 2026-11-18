# Helper commands

Run with Bash. The local side requires Bash 3.2+, SSH, rsync, and shasum or
sha256sum. The remote side requires Bash, rsync, GNU coreutils and Slurm tools.
SSH uses existing configuration, BatchMode and a 15-second connection timeout;
it does not alter keys, host-key checks or SSH configuration.

Use absolute paths (no `~`), a configured SSH alias such as `piz`, and literal
arguments. Paths may contain spaces/apostrophes/shell punctuation; helpers quote
remote arguments. Newlines, tabs and carriage returns in names are unsupported.
Receipts must be fresh absolute directories outside the installed skill. They may
contain operational paths and options; do not pass secrets as CLI environment values.

From this repository, set this convenience variable in examples:

```bash
skill_root="$(git rev-parse --show-toplevel)/.agents/skills/piz-slurm"
```

## Check host paths

```text
preflight.sh HOST REMOTE_ROOT [REQUIRED_ABSOLUTE_PATH ...]
```

```bash
bash "$skill_root/scripts/preflight.sh" piz /home/USER/project \
  /slurm/containers/massif-uv.sqsh /data
```

This is read-only, lightweight login-node inspection. A missing project directory
is reported rather than created. It does not prove container visibility, imports,
CUDA availability or account permissions. An allocated runtime check is a separate
workload with task-selected resources and environment.

## Synchronize selected files

```text
sync.sh HOST LOCAL_ROOT REMOTE_ROOT FILE_LIST RECEIPT_DIR [--dry-run]
```

`FILE_LIST` is a local text file: one relative regular filename per line, no globs,
blank lines, directory entries or symlinks. Include the files needed by this task,
including intended uncommitted changes. Generate candidates with `rg --files` and
review the list. The source root and destination should be task-owned directories.
Do not synchronize into a running source snapshot. The helper does not delete
remote files and does not detect remote edits before replacing selected files.
It rejects symlink parents/targets in the selected destination paths before writing.
Use a task-owned destination without concurrent writers; this is not a lock against
another process changing paths during transfer.

```bash
bash "$skill_root/scripts/sync.sh" piz /absolute/local/project \
  /home/USER/project-snapshot /absolute/task/source-files.txt \
  /absolute/task/receipts/sync-preview --dry-run
bash "$skill_root/scripts/sync.sh" piz /absolute/local/project \
  /home/USER/project-snapshot /absolute/task/source-files.txt \
  /absolute/task/receipts/sync-1
```

Preview performs no remote writes; its parent remote directory must already exist.
Real transfer creates the remote root, transfers the list, and compares every
remote file with a pre-transfer SHA-256 manifest. Only `VERIFIED` permits dependent
submission. Failure keeps logs and partial files for inspection. This identifies
selected bytes; it does not prove that the file list contains every dependency.

## Submit a batch script

```text
submit.sh HOST REMOTE_ROOT BATCH_FILE RECEIPT_DIR
          [--sync-receipt DIR] [-- SBATCH_OPTIONS...]
```

`BATCH_FILE` is relative to `REMOTE_ROOT`. Supply `--sync-receipt` when submitting
files just transferred with `sync.sh`; it requires a matching verified receipt
whose manifest includes the batch script. Keep that source directory unchanged
between verification and job execution. The helper verifies the batch file's
recorded digest again immediately before `sbatch`; changes fail without submission.
Existing remote scripts can be submitted
without a sync receipt when no transfer is needed.

```bash
bash "$skill_root/scripts/submit.sh" piz /home/USER/project-snapshot \
  jobs/train.sbatch /absolute/task/receipts/submit-1 \
  --sync-receipt /absolute/task/receipts/sync-1 -- \
  --partition=adula --gres=shard:4 --cpus-per-task=8 --mem=32G \
  --time=01:00:00 --container-image=/slurm/containers/massif-uv.sqsh \
  --container-mounts=/data:/data \
  --container-workdir=/home/USER/project-snapshot
```

The resources above are an example, not a default. Choose them using the task and
current account constraints. Omitted resource options remain in the batch script.
Pass Slurm options as separate `--long-option=value` arguments. The helper owns
job name, working directory and output paths; it rejects their direct overrides
and command-string `--wrap`. Logs go to `REMOTE_ROOT/.piz-slurm/logs/JOB_ID.{out,err}`.
This explicit operational log convention overrides the batch file's log directives.
Use an existing project submission wrapper directly through SSH when it performs
additional setup or requires its own log/identity conventions; do not submit a
wrapper that itself calls sbatch as if it were a workload.

Environment settings are supplied explicitly with Slurm `--export=...` or inside
the batch script. Resources, runtime, mounts, dependencies and project variables
are never inferred from FOCAL or another experiment. A copied shell environment is
not a source of credentials to print or persist.

The helper writes a `SUBMITTING` receipt before contacting Slurm and never
resubmits automatically. `SUBMITTED` means scheduler acceptance only. An error or
lost response produces `UNCONFIRMED`; inspect captured output/error and reconcile
the saved job name via squeue/sacct before retrying. A reused receipt is rejected,
including failed receipts. Do not evade this by choosing a new receipt until the
uncertain submission has been reconciled.

## Observe jobs

```text
status.sh HOST JOB_ID [JOB_ID ...]
```

Accepts up to 20 numeric IDs or individual array task IDs (`123_4`). Submit responses
may include `;cluster`; status accepts only the numeric part on the selected host.
Multi-cluster/federated lookup is not implemented. Output is a bounded pipe-delimited
table. It distinguishes active queue data from accounting data and preserves
`UNKNOWN` when a job is missing or queries fail. It returns nonzero for unknown
jobs/query gaps; a known failed job is still a successful *status query*, so inspect
its state/exit columns. No application-completion claim is made.

## Read bounded logs

```text
logs.sh HOST ABSOLUTE_LOG_PATH [LINES=40] [LOCAL_CURSOR_FILE]
```

```bash
bash "$skill_root/scripts/logs.sh" piz /home/USER/project/.piz-slurm/logs/123.err \
  40 /absolute/task/cursors/123-err
```

At most 200 lines and 16 KiB of log content per call. With a cursor, unchanged size
and inode returns `UNCHANGED`; append-only growth returns only new bytes, subject
to those limits. First read, rotation or shrink returns a bounded tail. The cursor
is specific to host/path and advances to the observed extent after a successful
read. Large bursts may therefore omit intermediate text; inspect the original log
for exhaustive auditing. Same-size in-place rewrites are not detected. Do not share
one cursor between concurrent readers. Read-only agents can omit the cursor; the
parent can maintain cursor state. No background polling process is started.

## Retrieve selected outputs

```text
fetch.sh HOST REMOTE_ROOT FILE_LIST LOCAL_DEST RECEIPT_DIR
```

Same local file-list format as sync. The remote selected files must be regular,
without symlink parents. `LOCAL_DEST` must not exist: use a fresh collection
subdirectory, then review it. This prevents replacing existing user artifacts.
The helper preserves relative paths and returns the receipt and destination. It
supports any explicitly requested regular artifacts, including large ones; choose
and estimate the transfer scope before fetching. Partial output remains on failure.

## Ad hoc workload template

Copy `assets/job.sbatch.template` into task-owned files. Set the `workload` array
and `WORKDIR`; pass resource/image/mount options at submission or add reviewed
SBATCH directives. The allocation check runs before workload execution. The
submission helper creates log parents before Slurm opens them. The template does
not bootstrap environments, select Python or choose a GPU automatically.

## Exit handling

Helpers stop on validation/transport errors and leave their receipts/logs where
applicable. There is no automatic cancellation, resource escalation, deletion,
resubmission or live retry loop. Keep preflight and long runtime validation separate;
look at receipt state and scheduler evidence rather than relying on exit code alone.
