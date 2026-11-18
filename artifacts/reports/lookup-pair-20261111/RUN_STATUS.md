# Matched lookup comparison launch receipt

2026-11-11: submitted to Piz as job **74646**, partition blas, QoS filler, one gpu:1g slice, six CPUs, 24GB host memory, four-hour runtime limit. Last observed state PENDING, reason QOSMaxJobsPerUserLimit. Four unrelated filler jobs occupy the user's four-job quota; both normal GPU slots are also occupied. No unrelated jobs were changed. The queued pair starts automatically once quota/resources become available.

Initial allocation74645 was submitted under normal QoS. An older queued job took the slot freed by stopping73651. Slurm rejected a QoS change on74645, so that still-unstarted allocation was cancelled and replaced by74646. This supersedes the abbreviated placement history in the frozen source PROTOCOL.md. Both submissions and cancellation anchors are preserved in submission.json, submission-filler.json and stopped_previous.json.

Authorized previous job73651 was cancelled. Latest completed checkpoints preserved: R9 step292800, SHA256 2eebee1a94d5c16557e04734c5fa739e077e1dd23188d6369446480021309850; R10 step43200, SHA256 1f43c4a76485a03bd7baff500583462b7cf1159d91ac13d4e2d7f3e4ac936090. Updates after those checkpoints were not saved on demand; that old worker has no signal checkpoint handler.

Both local disabled-W&B two-update smoke runs completed training and final evaluation. Initial model/data/RNG fingerprints and post-update2 RNG fingerprints match exactly. Step-zero validation was approximately7.7e10 and retained in files, not scalar history. Source archive extraction and all130 deployed source files verified. W&B project access was checked read-only; no runs yet exist in the new group because the allocation has not started.

New W&B group: sbm-lookup-pair-seed1234-20261111, project zhuraa-usi-universit-della-svizzera-italiana/higen-reproducibility. Expected training run names: lookup-original-seed1234 and lookup-corrected-seed1234. Nine scalar curves plus step; detailed configuration and evaluation data attached to those same runs as artifacts. Step-zero scalars are omitted for both arms, with no deletion of historical runs or metrics.

Remote frozen source: /home/zhuraa/projects/GDL-HiGen/exp/lookup-pair-20261111/source

Remote worker logs: source/results/original.log and source/results/corrected.log under that experiment directory. Slurm logs: /home/zhuraa/projects/GDL-HiGen/exp/lookup-pair-20261111/logs/74646.out and74646.err. Matching proofs, checkpoints, W&B URLs, evaluation results and completion markers will be written under source/results. The launcher resumes unfinished workers from a common checkpoint on Slurm REQUEUE and can use an already completed peer's matching records without retraining that peer.
