#!/usr/bin/env python3
"""Build the MetaKat PDF manual from the wiki pages listed in manual.yaml.

The wiki stays the source: this script only selects pages, applies the PDF markers
(`<!-- pdf:skip -->`, `<!-- pdf:only ... -->`, `<!-- pdf:appendix ... -->`), renders mermaid
diagrams, and hands
the assembled Markdown to pandoc with the Lua filter and LaTeX settings in this
directory.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
READER = "commonmark_x+wikilinks_title_before_pipe"

SKIP = re.compile(r"<!--\s*pdf:skip\s*-->.*?<!--\s*/pdf:skip\s*-->\n?", re.S)
ONLY = re.compile(r"<!--\s*pdf:only\s*\n(.*?)-->", re.S)
# A part of a page the PDF moves to an appendix chapter of the given title.
APPENDIX = re.compile(r"<!--\s*pdf:appendix\s+(.+?)\s*-->\n?(.*?)<!--\s*/pdf:appendix\s*-->\n?", re.S)
MERMAID = re.compile(r"^```mermaid\s*\n(.*?)^```\s*$", re.S | re.M)
# A figure the wiki keeps as an SVG file, alone in its paragraph: ![caption](images/name.svg)
SVG_FIGURE = re.compile(r"^!\[([^\]]*)\]\(([^)\s]+\.svg)\)\s*$", re.M)


def git(cwd: Path, *args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def chrome() -> str:
    for candidate in (os.environ.get("CHROME"), "google-chrome", "chromium", "chromium-browser"):
        if candidate and shutil.which(candidate):
            return shutil.which(candidate)
    sys.exit("No Chrome or Chromium found for rendering diagrams; set CHROME to its path.")


# The space a diagram may take, in points (A4, 25 mm margins; see template/header.tex).
LINE_WIDTH = 453.0
MAX_HEIGHT = 0.6 * 670.0
# Every diagram is drawn at this scale, so the text of all of them is the same size (the
# 15 px of mermaid.json come out at about 8 pt); only one larger than the page is reduced.
SCALE = 0.7
LEFT_RIGHT = re.compile(r"^(\s*(?:flowchart|graph)\s+)(LR|RL)\b", re.M)


def pdf_size(pdf: Path) -> tuple[float, float]:
    box = re.search(rb"/MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", pdf.read_bytes())
    x0, y0, x1, y1 = (float(v) for v in box.groups())
    return x1 - x0, y1 - y0


def scale(pdf: Path) -> float:
    width, height = pdf_size(pdf)
    return min(LINE_WIDTH / width, MAX_HEIGHT / height, SCALE)


class Diagrams:
    """Renders mermaid blocks to vector PDFs, cached by content.

    A left-to-right flowchart too wide to be drawn at SCALE is also drawn top-down, and
    the layout whose text comes out larger is used.
    """

    def __init__(self, out: Path):
        self.out = out
        self.out.mkdir(parents=True, exist_ok=True)
        self.mmdc = HERE / "node_modules" / ".bin" / "mmdc"
        if not self.mmdc.exists():
            sys.exit("mermaid-cli is missing: run `make deps` (npm install) in docs/manual.")
        self.puppeteer = self.out / "puppeteer.json"
        self.puppeteer.write_text(json.dumps({"executablePath": chrome(), "args": ["--no-sandbox"]}))

    def render(self, source: str) -> Path:
        pdf = self._render(source)
        if scale(pdf) < SCALE and LEFT_RIGHT.search(source):
            compact = '%%{init: {"flowchart": {"rankSpacing": 18, "nodeSpacing": 30}}}%%\n'
            top_down = self._render(compact + LEFT_RIGHT.sub(r"\1TD", source, count=1))
            if scale(top_down) > scale(pdf):
                return top_down
        return pdf

    def figure(self, svg: Path) -> Path:
        """An SVG figure of the wiki as a vector PDF, cached by content."""
        data = svg.read_bytes()
        pdf = self.out / f"{hashlib.sha256(data).hexdigest()[:16]}.pdf"
        if not pdf.exists():
            subprocess.run(["node", str(HERE / "svg2pdf.mjs"), str(self.puppeteer), str(svg), str(pdf)], check=True)
        return pdf

    def _render(self, source: str) -> Path:
        key = hashlib.sha256(source.encode()).hexdigest()[:16]
        pdf = self.out / f"{key}.pdf"
        if not pdf.exists():
            mmd = self.out / f"{key}.mmd"
            mmd.write_text(source)
            subprocess.run(
                [str(self.mmdc), "-q", "-p", str(self.puppeteer), "-c", str(HERE / "mermaid.json"),
                 "-w", "2400", "-i", str(mmd), "-o", str(pdf), "--pdfFit"],
                check=True,
            )
        return pdf


def page_markdown(wiki: Path, name: str, title: str, level: int, diagrams: Diagrams,
                  appendices: dict[str, list[tuple[str, str]]]) -> str:
    """A wiki page as a chapter or section; its `pdf:appendix` parts go to `appendices`."""
    path = wiki / f"{name}.md"
    if not path.exists():
        sys.exit(f"manual.yaml names the wiki page {name}, but {path} does not exist.")
    text = path.read_text()
    text = SKIP.sub("", text)

    def appendix(match: re.Match) -> str:
        appendices.setdefault(match.group(1), []).append((name, match.group(2)))
        return ""

    text = APPENDIX.sub(appendix, text)
    return wikipage(wiki, name, title, level, text, diagrams)


def appendix_markdown(wiki: Path, title: str, parts: list[tuple[str, str]], number: int, diagrams: Diagrams) -> str:
    """An appendix chapter made of parts of wiki pages. Each part keeps its page, so its
    anchors and links are those of the page; `label` keeps its float numbers apart."""
    chapter = f"appendix-{number}"
    chunks = [f"# {title} {{#{chapter}}}\n"]
    for k, (name, text) in enumerate(parts):
        chunks.append(wikipage(wiki, name, None, 1, text, diagrams, label=f"{name}-{chapter}-{k}", appendix=chapter))
    return "\n".join(chunks)


def wikipage(wiki: Path, name: str, title: str | None, level: int, text: str, diagrams: Diagrams,
             label: str = "", appendix: str = "") -> str:
    text = ONLY.sub(lambda m: m.group(1), text)

    def diagram(match: re.Match) -> str:
        pdf = diagrams.render(match.group(1))
        # filters/wiki.lua adds the caption and label.
        return f"```{{=latex}}\n\\manualdiagram{{{pdf}}}{{{scale(pdf):.3f}}}\n```"

    text = MERMAID.sub(diagram, text)

    def figure(match: re.Match) -> str:
        # Drawn to the text width; its alt text is the caption (filters/wiki.lua).
        pdf = diagrams.figure(wiki / match.group(2))
        width, height = pdf_size(pdf)
        fit = min(LINE_WIDTH / width, MAX_HEIGHT / height)
        return (f"<!-- pdf:caption {match.group(1)} -->\n"
                f"```{{=latex}}\n\\manualdiagram{{{pdf}}}{{{fit:.3f}}}\n```")

    text = SVG_FIGURE.sub(figure, text)
    heading = f'{"#" * level} {title} {{#{name}}}\n\n' if title else ""
    attrs = f' page="{name}"' + (f' label="{label}" appendix="{appendix}"' if appendix else "")
    return f"::: {{.wikipage{attrs}}}\n{heading}{text}\n\n:::\n"


def entries(manifest: dict):
    """Yields ('page', name, title, level) and ('appendix',) in manual order.

    A part is a chapter (level 1): its first page, the part's overview, takes the part's
    title, and its other pages are the chapter's sections (level 2). The pages outside
    parts and in the appendix are chapters.
    """
    def page(entry, level, title=None):
        name = entry["wiki"]
        return ("page", name, title or entry.get("title") or name.replace("-", " "), level)

    for entry in manifest.get("chapters", []):
        yield page(entry, 1)
    for part in manifest.get("parts", []):
        first, *rest = part["chapters"]
        yield page(first, 1, title=part["title"])
        for entry in rest:
            yield page(entry, 2)
    if manifest.get("appendix"):
        yield ("appendix",)
        for entry in manifest["appendix"]:
            yield page(entry, 1)


def latex_escape(text: str) -> str:
    return "".join({"&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_", "$": r"\$"}.get(c, c) for c in text)


def titlepage(manifest: dict, build: Path, wiki: Path) -> Path:
    repo = HERE.parent.parent
    facts = {
        "date": dt.date.today().strftime("%-d %B %Y"),
        "wiki": git(wiki, "rev-parse", "--short", "HEAD"),
        "repo": git(repo, "rev-parse", "--short", "HEAD"),
    }
    tex = (HERE / "template" / "titlepage.tex").read_text()
    page, funding = manifest["title_page"], manifest["funding"]
    for key, value in {
        "VUTTITLE": latex_escape(page["title"]),
        # A name is never broken across lines.
        "AUTHORS": ", ".join(latex_escape(name.strip()).replace(" ", "~") for name in page["authors"].split(",")),
        "ORGANIZATION": latex_escape(page["organization"]),
        "INSTITUTIONS": r"\\".join(latex_escape(name) for name in page["institutions"]),
        "PLACE": latex_escape(page["place"]),
        "YEAR": str(dt.date.today().year),
        "OUTPUTNAME": latex_escape(funding["output_name"]),
        "OUTPUTTEXT": latex_escape(funding["output_text"]),
        "LANGUAGE": latex_escape(funding["language"]),
        "INVESTIGATOR": latex_escape(funding["investigator"]),
        "TEMPLATE": str(HERE / "template"),
        "DATE": facts["date"],
        "WIKICOMMIT": facts["wiki"],
        "REPOCOMMIT": facts["repo"],
        "WIKIURL": manifest["wiki_url"],
        "REPOURL": manifest["repository_url"],
    }.items():
        tex = tex.replace(f"@{key}@", value)
    out = build / "titlepage.tex"
    out.write_text(tex)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--wiki-dir", type=Path, default=HERE / "wiki",
                        help="wiki checkout to read the pages from (default: the wiki submodule)")
    parser.add_argument("--build-dir", type=Path, default=HERE / "build")
    parser.add_argument("--output", type=Path, default=HERE / "build" / "MetaKat-manual.pdf")
    parser.add_argument("--tex", action="store_true", help="also write the generated LaTeX source")
    args = parser.parse_args()

    manifest = yaml.safe_load((HERE / "manual.yaml").read_text())
    wiki = args.wiki_dir.resolve()
    build = args.build_dir.resolve()
    build.mkdir(parents=True, exist_ok=True)
    diagrams = Diagrams(build / "diagrams")

    pages, chunks, appendices = [], [], {}
    appendix_at = None
    for item in entries(manifest):
        if item[0] == "appendix":
            appendix_at = len(chunks)
            chunks.append("```{=latex}\n\\manualappendix\n```\n")
        else:
            _, name, title, level = item
            pages.append(name)
            chunks.append(page_markdown(wiki, name, title, level, diagrams, appendices))
    # Appendix chapters cut out of pages come first in the appendix, in the order of their pages.
    moved = [appendix_markdown(wiki, title, parts, k, diagrams) for k, (title, parts) in enumerate(appendices.items())]
    if moved:
        if appendix_at is None:
            appendix_at = len(chunks)
            chunks.append("```{=latex}\n\\manualappendix\n```\n")
        chunks[appendix_at + 1:appendix_at + 1] = moved
    source = build / "manual.md"
    source.write_text("\n".join(chunks))

    metadata = build / "metadata.yaml"
    metadata.write_text(yaml.safe_dump({
        "title": manifest["title"],
        "subtitle": manifest["subtitle"],
        "manual-pages": pages,
        "wiki-url": manifest["wiki_url"],
    }, allow_unicode=True))

    common = [
        "pandoc", str(source), "-f", READER,
        "--metadata-file", str(metadata),
        "--defaults", str(HERE / "pandoc.yaml"),
        "--lua-filter", str(HERE / "filters" / "wiki.lua"),
        "--include-in-header", str(HERE / "template" / "header.tex"),
        "--include-in-header", str(titlepage(manifest, build, wiki)),
        "--resource-path", f"{build}:{HERE}",
    ]
    if args.tex:
        subprocess.run([*common, "-t", "latex", "-o", str(build / "manual.tex")], check=True)
    subprocess.run([*common, "-o", str(args.output.resolve())], check=True)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
