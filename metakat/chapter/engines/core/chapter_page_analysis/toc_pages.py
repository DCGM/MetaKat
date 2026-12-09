"""TOC page selection from the document page classifications."""
import logging
from typing import Sequence

from metakat.chapter.engines.core.models import ChapterPageInput
from metakat.schemas.base_objects import PageType

logger = logging.getLogger(__name__)


def toc_pages_from_page_types(
    pages: Sequence[ChapterPageInput],
) -> tuple[ChapterPageInput, ...]:
    """The TOC of a document: its run of consecutive `tableOfContents` pages.

    A document has one TOC, so when the page-type stage finds several runs -
    a stray page classified as TOC, a list of illustrations - the longest
    run is the TOC, the one with the greater mean page-type confidence on a
    tie, the first on a full tie. Pages without a page type are not TOC."""
    runs: list[list[ChapterPageInput]] = []
    for page in sorted(pages, key=lambda page: page.position):
        if page.page_type != PageType.TABLE_OF_CONTENTS.value:
            continue
        if runs and page.position == runs[-1][-1].position + 1:
            runs[-1].append(page)
        else:
            runs.append([page])
    if not runs:
        return ()

    def confidence(run):
        return sum(page.page_type_confidence or 0. for page in run) / len(run)

    best = max(runs, key=lambda run: (len(run), confidence(run)))
    logger.info(
        "TOC pages from the page types: pages=%s, positions=%s, mean confidence=%.3f, runs=%s",
        [page.page_key for page in best],
        [page.position for page in best],
        confidence(best),
        [[page.position for page in run] for run in runs],
    )
    return tuple(best)
