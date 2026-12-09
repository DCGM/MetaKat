# MetaKat PDF manual

The official MetaKat documentation as a PDF, generated from the
[MetaKat wiki](https://github.com/DCGM/MetaKat/wiki).

The wiki is the only place the documentation is written. This directory holds
just what turns it into a book: which pages go in and in which order, the
layout, and the build.

```
manual.yaml        the pages of the manual, its parts and title page text
wiki/              the wiki, as a git submodule pinned to the revision the manual is built from
build.py           assembles the pages and runs pandoc
filters/wiki.lua   wiki pages to chapters: links, anchors, tables, code
template/          LaTeX layout (header.tex) and title page (titlepage.tex)
pandoc.yaml        pandoc and document settings
mermaid.json       diagram style
check_drift.py     lists technical pages whose READMEs changed since they were summarized
```

## Building

Requirements: Python 3 with PyYAML, pandoc 3, a TeX Live with LuaLaTeX, Node.js
with npm, and Chrome or Chromium for the diagrams (set `CHROME` if it is not on
the `PATH`).

```bash
git submodule update --init docs/manual/wiki
cd docs/manual
make pdf                                  # build/MetaKat-manual.pdf
make pdf WIKI=/path/to/MetaKat.wiki       # build from a local wiki checkout instead
make tex                                  # also write build/manual.tex
```

`make deps` installs mermaid-cli into `node_modules/` without its bundled
browser; the system Chrome renders the diagrams.

## How the wiki becomes the manual

- `manual.yaml` lists the pages. A page becomes one chapter, titled by its page
  name unless the manifest gives a title. Wiki pages that are not listed, such
  as the annotation instructions, stay online only; links to them point to the
  online wiki.
- Links between pages in the manual become links inside the PDF.
- Mermaid diagrams are rendered as vector graphics. A wide left-to-right
  diagram is drawn top-down when that makes its text larger.
- Two comment markers, invisible on the wiki, adapt a page to the PDF:

  ```markdown
  <!-- pdf:skip -->
  Wiki-only text, such as a TODO or a note about the wiki's navigation.
  <!-- /pdf:skip -->

  <!-- pdf:only
  Text that only the PDF shows.
  -->
  ```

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
