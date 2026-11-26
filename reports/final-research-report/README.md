# HiGen personal research reference

`report.pdf` is the compiled 26-page standalone personal research reference. Its expanded roadmap, explanations, glossary and source navigation complement the complete original findings and appendices; it is not the final 4–8-page team paper. `main.tex` is the editable source, `references.bib` contains verified bibliography entries, and `figures/` contains copies of actual experiment plots. No new training, graph generation, coarsening or model-forward experiment was performed to build it.

## Build

From the repository root, optionally refresh tables and copied figures using only saved results:

```sh
.venv/bin/python -B reports/final-research-report/build_assets.py
```

Then compile from this directory:

```sh
cd reports/final-research-report
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
cp main.pdf report.pdf
```

Requires a local TeX distribution with pdfLaTeX, BibTeX, Latin Modern, booktabs, microtype, natbib, geometry, hyperref and standard graphics/table packages. These were available locally. Tables are included as `.tex` files, so compiling the delivered source does not require Python or experiment caches. Refreshing tables requires the archived repository result files and source manifests. Do not execute historical training commands just to build this report.

## Provenance and checks

- Tables are exported from the archived per-seed CSVs/JSONs; figure copies are not hypothetical illustrations.
- `source-manifest.json` fingerprints 269 archived reports/result files, relevant configurations and source scripts at synthesis time.
- `build_assets.py` writes only inside this report directory. The report does not replace any historical experiment record.
- `qa/` contains rendered page previews and a contact sheet for visual inspection.
- Compilation logs record the local build. The final build was checked for errors, undefined references/citations and overflowing boxes.
- Reconciliation qualifications include preliminary versus main studies, source versus generated community definitions, byte equality versus numerical equality, and the limited canonical-map test in the final tensor audit.
- Smoke and dataset-specific parameter counts are reported at their documented scope; the exact smoke-versus-main parameter-count reconciliation is not established.
- `SUMMARY.md` identifies the evidence most suitable for the group's shorter paper.
- `REVISION_NOTES.md` summarizes the personal-reference additions.
- New explanatory inputs are `roadmap.tex`, `swap-diagram.tex`, `claims-guide.tex` and `reference-tools.tex`. Compile with them present; the existing build commands are unchanged.
- The A/B/C/D diagram is native LaTeX and does not require a new graphics package. Its illustrative boxes do not encode graph counts by width.
