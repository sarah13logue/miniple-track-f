# Final report template (TA, Google Classroom)

The LaTeX template for the final project report, posted by the TA on Google Classroom. Copied here unchanged on
12 Dec 2026; the only difference is that the CVPR author kit's own README (the template's history) is kept as
`CVPR_AUTHOR_KIT_README.md`, so that this file can hold the TA's instructions.

## The TA's instructions (Classroom post)

> Hi everyone, you'll find the project report template here. The length is 2 pages, references excluded. Some teams
> didn't include references in their challenge reports; I'd like to emphasize that the references section is mandatory
> to fill out.
>
> In the following days we'll share a Google Form for deliverables.

## What the template asks for

- **Length:** at most 2 pages, references excluded, in the two-column CVPR format (repeated in `sec/1_intro.tex`).
  English only.
- **Abstract** (`sec/0_abstract.tex`): the highlights, the core problem, the final strategy and **the track we chose**
  (Track F).
- **Introduction** (`sec/1_intro.tex`): a brief overview of the challenge and our objectives.
- **Evaluated Approaches** (`sec/2_approaches.tex`): the approaches we tried first, what worked and what did not, and
  why we chose this track.
- **Results** (`sec/3_results.tex`): the final strategy, the concluding results, and why we chose that approach.
- **References** (`main.bib`, cited with `\cite{}`, numbered by the template): **mandatory**.

## Notes for us

- `../REPORT.md` is our long draft, written to the course's `templates/REPORT.md` structure; it is much longer than two
  pages. The detailed evidence (tables T2 and T5, `../result.json`, `../EXPERIMENT_LEDGER.md`, `../../results/`) can
  stay in the repository.
- Compile `main.tex` with pdfLaTeX and BibTeX, for example by uploading this folder to Overleaf.
- Deliverables go through the TA's Google Form (not shared yet on 12 Dec 2026).
