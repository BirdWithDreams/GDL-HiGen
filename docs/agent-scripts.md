# Agent-created scripts

`root/` contains scripts formerly in the repository root. `exp/` preserves the
relative experiment-directory names of scripts formerly under the repository's
`exp/` directory. `move-manifest.json` records original paths and SHA-256 hashes.

These are historical research utilities, not a single supported interface. Some
use their script location, working directory, adjacent files, or old remote paths
to locate data, results, snapshots, or submission receipts. Their bytes were
preserved during the move, so those assumptions may need adjustment before reuse.
Review scripts, especially launch and submission scripts, before running them.
Experiment results, source snapshots and third-party packages remain in their
existing locations. Running jobs use their deployed remote copies.
