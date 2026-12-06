# Technical Report (`acmart`)

This folder contains the 4–6 page ACM `acmart` (`sigconf,nonacm`) technical report for `helmholtz-wods`.

## Files

- `main.tex` — full report using frozen numbers from `docs/freeze-w5.txt` (6 Dec 2026) and validation status from `docs/run-w5.md`.
- `references.bib` — BibTeX entries for WoDS 2026 and Walk on Stars 2023.
- `figures/example_scene.png`, `figures/wave_height.png` — scene geometry and Pass D output figures.

## Before Compiling Final `report.pdf`

1. Review the four `% [TEAM-REVIEW ...]` sections in `main.tex` (Walk on Stars step, `1/J₀(kr)` weight, `(I - Q)u = b` + shared empty stamp, and RMSE definition) and edit into your own words so both authors can explain them aloud.
2. Compile via **Overleaf** (upload `main.tex`, `references.bib`, and `figures/` into an Overleaf project using the `pdfLaTeX` compiler — Overleaf includes `acmart`, `tikz`, and `pgfplots` preinstalled), or locally with MacTeX:
   ```bash
   latexmk -pdf main.tex
   ```
3. Save the compiled PDF as `docs/report/report.pdf` so the link in `docs/index.html` (`report/report.pdf`) resolves cleanly.
4. *(Optional bonus)* To produce the 4-page single-column abstract, change line 1 of `main.tex` to `\documentclass[manuscript,nonacm]{acmart}` and trim prose to 4 pages without changing any numbers.
