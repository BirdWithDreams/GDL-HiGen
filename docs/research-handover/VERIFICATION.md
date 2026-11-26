# Documentation-only verification

This handover task created only new documentation/figure copies under
`docs/research-handover/` and one bounded navigation block in root `README.md`.
No experiments, training, graph generation, checkpoint forwards, scientific
evaluation, test suites, dependency installation or GPU migration were executed.
No existing scientific code/configuration/data/result was moved, rewritten or deleted.

## Evidence and checks

- `preservation-before.json`: content hashes/byte sizes of9673 pre-existing files
  excluding Git internals, the virtual environment, Python bytecode and this new folder.
- `working-tree-baseline.json`, `git-status-before.txt`: starting branch/revision,
  existing dirty state and raw diff hash excluding root README.
- `preservation-check.json`: end-of-task byte comparisons, README-only exception,
  and proof that removing the marked navigation block recovers the original README.
- `documentation-check.json`: local links, copied figure hashes, table/seed checks,
  no personal home-directory paths and standalone HTML image embedding.
- `git-status-after.txt`, `git-diff-stat-after.txt`: final read-only Git inspection.

Pre-existing source edits are intentionally still visible in `git diff`. An empty
Git diff was neither expected nor manufactured. The non-README diff must remain
byte-identical to its pre-task value, and each pre-existing non-README file must
keep its hash. Root README gains only the `research-handover:start/end` block.

The scientific results are taken from the already verified final analysis, not
recomputed through models. Primary aggregate/per-seed text and paired deltas are
checked against those saved tables; historical results remain separately labeled.
All57 relevant archived Markdown files were read and indexed in
`evidence-reading-index.json`; actual implementation/configuration interfaces and
completion receipts were also inspected. The HTML is a dependency-free static
rendering with13 embedded images, not a deployed website.

## Explicitly unresolved

Research source is largely uncommitted; a clean branch clone is insufficient.
Exact path/environment-bound training identities cannot simply be resumed elsewhere;
a relocation design and GPU port are future work, not implemented here. CUDA/VRAM
behavior,128-width capacity, alternative samplers/completion and new sampling repeats
are unverified proposals. Teammate permutation/backbone results were not inferred.
IMDB raw/derived redistribution terms require confirmation. These limitations are
reported instead of hidden with code fixes, regenerated artifacts or new experiments.

The original final-analysis directory is preserved. There is no commit/push or
external transmission. Any future source release, identity migration, GPU code or
scientific experiment needs an explicit separate team decision.
