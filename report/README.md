# HiGen reproducibility project

## Course requirements

- Write a **4–8 page report**, excluding references as specified in the supplied template. Be concise and clear, explain the concepts in your own words, and support your claims with evidence. The course penalises copy-pasted text. [GDL report template on iCorsi](https://www.icorsi.ch/pluginfile.php/2255758/mod_choice/intro/Template%20GDL%20Report.zip)
- Prepare a **20-minute class presentation**.
- Use or adapt the authors’ code when available. The Reproducibility Challenge guidance supplied with the assignment stresses that **“Just re-running code is not a reproducibility study.”** Verify that the code implements what the paper describes and assess whether the experiments support the paper’s conclusions.

## Report

Start with the supplied LaTeX template. The three files from the attached ZIP are together in this directory, including `gdl.cls` and `bibliography.bib`. Fill in the group ID, project ID and author details, then replace the template’s instructional text and example results table with your own work. The supplied class prints `GDL 2026` in the header. [Report source](gdl_template.tex)

From the repository root, run:

```sh
cd report
latexmk -pdf -outdir=build gdl_template.tex
```

For Overleaf, upload the three report source files into one project, choose `gdl_template.tex` as the main document and select pdfLaTeX.

## Presentation

The Beamer template has three layouts to reuse for the class presentation: a title slide, a content slide and a figure slide. Set the title, author and date in the preamble. [Beamer source](presentation/presentation.tex)

From the repository root, run:

```sh
cd report/presentation
latexmk -xelatex -outdir=build presentation.tex
```

XeLaTeX uses Arial when installed. The deck falls back to TeX Gyre Heros when Arial is unavailable or when you use `latexmk -pdf -outdir=build presentation.tex`. For Overleaf, upload `presentation.tex` as a separate project and select XeLaTeX or pdfLaTeX.

The Beamer deck uses a 16:9 canvas and defaults to Informatics yellow (`#FFCC52`). Change `\colorlet{usiaccent}{usiinfo}` to switch to another faculty colour. The deck uses the hex values shared by USI’s guides. For Economics, the PowerPoint manual gives RGB `133/176/154`, which matches `#85B09A`. The standalone colour sheet prints `133/178/154` alongside the same hex value. [USI faculty colour sheet](https://content.usi.ch/sites/default/files/storage/attachments/press/press-corporate-color-code-en.pdf) · [USI PowerPoint guide, p. 15](https://content.usi.ch/sites/default/files/storage/attachments/press/press-usi-manuale-utilizzo-template-powerpoint-eng.pdf#page=15)

USI Desk lists its official Word and PowerPoint resources on the campus network or through the USI VPN, and PowerPoint templates are also available through PowerPoint for staff. The deck is a custom Beamer adaptation. The source includes an optional `\titlegraphic` line for an official USI logo if you have permission to use it. [USI Desk corporate design](https://www.desk.usi.ch/en/corporate-design-templates-and-rules) · [USI logo rules](https://www.usi.ch/en/university/who-we-are/images-and-logo) · [Overleaf Beamer guide](https://www.overleaf.com/learn/latex/Beamer)
