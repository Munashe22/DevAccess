# Paper

The course requires 8 to 12 pages excluding references. See
[DELIVERABLES.md](../../DELIVERABLES.md) for the full requirements.

## Build

Install Quarto and a LaTeX distribution with XeLaTeX, then run from the repository root:

```bash
quarto render deliverables/paper/paper.qmd --to pdf
```

The output is `deliverables/paper/paper.pdf`. The layout uses 11-point
TeX Gyre Termes, a Times-style font distributed with TeX Live, US Letter paper,
one-inch margins, numbered sections and no contents list. These are project
formatting choices; the repository's course requirements do not prescribe a font,
font size or margin width.

For TinyTeX, install the additional formatting dependencies if needed:

```bash
tlmgr install tex-gyre microtype xurl etoolbox caption
```

All manuscript assets use relative paths. Keep `paper.qmd`, `references.bib`
and `figures/architecture.png` together when sharing the
paper directory. No model API keys, Python environment or source-data downloads
are needed to render this manuscript. A complete XeLaTeX installation is required;
Quarto alone cannot compile the PDF.

## Sources and formatting

- `paper.qmd` contains the manuscript and PDF settings.
- `references.bib` contains bibliographic records migrated from the manuscript.
  Quarto citeproc generates author-date citations and the reference list.
- PDF typography and page-break settings are embedded in the YAML header.
  Long repository paths use `\nolinkurl{...}` for automatic line wrapping.
- `figures/architecture.png` is the architecture figure used by the paper.
  The existing `devaccess-architecture.*` files are unused alternatives.

Use `[@citation-key]` for parenthetical citations and `@citation-key` for narrative
citations. Add references to the bibliography instead of typing formatted entries
into the manuscript. The bibliography uses Quarto's default author-date style;
if a target venue specifies another style, add its CSL file and set `csl` in the
YAML header.

Separate paragraphs with a blank line. PDF lines wrap automatically. Use
`{{< pagebreak >}}` only for deliberate page breaks. Keep figure and table labels
so cross-references and numbering remain automatic. The four Table 5 source notes
are substantive provenance and should remain in the manuscript.
