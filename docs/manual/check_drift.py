#!/usr/bin/env python3
"""Report wiki summaries whose source READMEs changed since they were last reconciled.

A wiki page that summarizes READMEs starts with a marker such as

    <!-- summarizes: metakat/toc/README.md, metakat/common/vlm/README.md @ 12100d8 -->

(a parenthesis after a path names the sections and is ignored). For every such page
this script lists the commits that touched those files after the recorded one. After
reviewing a page against them, update the page and move its marker to the new commit.
Exit status 1 means at least one page needs review.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
MARKER = re.compile(r"<!--\s*summarizes:\s*(.*?)\s*@\s*([0-9a-f]{7,40})\s*-->")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, check=True, capture_output=True, text=True).stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--wiki-dir", type=Path, default=HERE / "wiki")
    parser.add_argument("--ref", default="HEAD", help="the MetaKat revision to compare with (default: HEAD)")
    args = parser.parse_args()

    stale = 0
    for page in sorted(args.wiki_dir.glob("*.md")):
        match = MARKER.search(page.read_text())
        if not match:
            continue
        files = [re.sub(r"\s*\(.*?\)", "", f).strip() for f in re.split(r",(?![^()]*\))", match.group(1))]
        base = match.group(2)
        try:
            log = git("log", "--oneline", f"{base}..{args.ref}", "--", *files)
        except subprocess.CalledProcessError:
            print(f"{page.stem}: unknown commit {base}; fetch it or fix the marker")
            stale += 1
            continue
        if log:
            stale += 1
            print(f"{page.stem}: {', '.join(files)} changed since {base}")
            for line in log.splitlines():
                print(f"    {line}")
        else:
            print(f"{page.stem}: up to date ({base})")
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
