# MetaKat PDF manual

The official MetaKat documentation as a PDF, generated from the
[MetaKat wiki](https://github.com/DCGM/MetaKat/wiki).

The wiki is the only place the documentation is written. This directory holds
just what turns it into a book: which pages go in and in which order, the
layout, and the build.

```
manual.yaml        the pages of the manual, its parts, and the texts of the title and funding pages
wiki/              the wiki, as a git submodule pinned to the revision the manual is built from
build.py           assembles the pages and runs pandoc
filters/wiki.lua   wiki pages to chapters: links, anchors, tables, code
template/          LaTeX layout (header.tex), the title, NAKI III funding and imprint pages
                   (titlepage.tex), and the FIT and MK ČR logos they show
pandoc.yaml        pandoc and document settings
svg2pdf.mjs        converts the wiki's SVG figures to PDF with Chrome
mermaid.json       diagram style
check_drift.py     lists technical pages whose READMEs changed since they were summarized
```

## Building

Requirements: Python 3 with PyYAML, pandoc 3, a full TeX Live with LuaLaTeX
(it brings the Libertinus and Inter fonts), the DejaVu and Liberation fonts
(`fonts-dejavu` and `fonts-liberation` on Debian and Ubuntu), Node.js with npm,
and Chrome or Chromium for the diagrams (set `CHROME` if it is not on the
`PATH`).

```bash
git submodule update --init docs/manual/wiki
cd docs/manual
make pdf                                  # build/MetaKat-manual.pdf
make pdf WIKI=/path/to/MetaKat.wiki       # build from a local wiki checkout instead
make tex                                  # also write build/manual.tex
```

The built manual is committed as `MetaKat-manual.pdf` beside this README. After
changing the manual or bumping the wiki, rebuild it and copy
`build/MetaKat-manual.pdf` over it in the same commit.

`make deps` installs mermaid-cli into `node_modules/` without its bundled
browser; the system Chrome renders the diagrams.

## How the wiki becomes the manual

- `manual.yaml` lists the pages. A page becomes one chapter, titled by its page
  name unless the manifest gives a title. Wiki pages that are not listed, such
  as the annotation instructions, stay online only; links to them point to the
  online wiki.
- Links between pages in the manual become links inside the PDF.
- Mermaid diagrams are rendered as vector graphics, all at one scale so their
  text is the same size. A left-to-right diagram too wide for that is drawn
  top-down when that makes its text larger.
- The overview figures are SVG files in the wiki's `images/`, drawn by
  `images/diagrams.py`; a page shows one as `![caption](images/name.svg)`,
  alone in its paragraph. They are converted to PDF and set to the text width,
  with the alt text as the caption.
- Every diagram and table is a numbered figure or table, captioned with the
  heading it stands under. A paragraph that leads into it with a colon, or a
  list whose last item does, gets a reference to it, as in "these settings
  (Table 9.4):". Every figure and table needs such a lead-in; the build
  reports any that has none. Diagrams and short
  tables float to the top of a page; long tables stay in place and break
  across pages.
- The manual numbers chapters and sections (x.y) only. A wiki page's own
  `##` headings become unnumbered subsections, and `###` and deeper become
  paragraphs that open with the heading in bold; links to them still work.
- The PDF opens with its bookmarks shown, numbered and expanded to sections.
- Each part of `manual.yaml` is a chapter: its first page, the part's
  overview, is the chapter's text under the part's title, and its other pages
  are the chapter's numbered sections (2.1, 2.2, …). Pages outside parts and
  in the appendix are chapters. Only chapters start a new page.
- Five comment markers, invisible on the wiki, adapt a page to the PDF:

  ```markdown
  <!-- pdf:skip -->
  Wiki-only text, such as a TODO or a note about the wiki's navigation.
  <!-- /pdf:skip -->

  <!-- pdf:only
  Text that only the PDF shows.
  -->

  <!-- pdf:caption The caption of the table or diagram right below -->

  <!-- pdf:place b -->

  <!-- pdf:appendix Output fields -->
  Reference material, such as exhaustive tables, that the PDF moves to an
  appendix chapter of this title.
  <!-- /pdf:appendix -->
  ```

  Give a caption where the heading does not say what a table or diagram
  shows, or where one section holds two of them. `pdf:place b` puts the
  diagram right below it at the bottom of a page instead of the top.
  `pdf:appendix` keeps the wiki page whole while the PDF's chapter stays
  short: the marked parts of all pages with the same title make one appendix
  chapter, placed before the appendix pages of `manual.yaml`. Their anchors
  stay those of their page, and a link to one from the body says
  “(Appendix A)” after it.

  Use them sparingly: text that differs much between the two belongs in the
  wiki in the form the manual needs.

## Keeping the manual current

1. Edit the wiki. User and deployment pages are written there directly.
2. The technical pages summarize the READMEs next to the code. Each one starts
   with a marker naming the READMEs and the MetaKat commit it was checked
   against:

   ```markdown
   <!-- summarizes: metakat/toc/README.md @ 12100d8 -->
   ```

   `make check-drift` lists the pages whose READMEs changed since then, with
   the commits. Review the page against them, update it if needed, and move
   the marker to the new commit.
3. `make wiki` moves the submodule to the newest wiki revision. Build, check
   the PDF, and commit the new submodule revision: the commit is the manual's
   release.

The imprint page of the PDF names the wiki and MetaKat revisions it was built
from.
