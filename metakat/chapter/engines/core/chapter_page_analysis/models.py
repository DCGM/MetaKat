from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol, Sequence

from metakat.chapter.engines.core.models import ChapterPageInput
from metakat.common.models import DetectionEvidence
from metakat.common.vlm.report import VLMCallReport
from metakat.chapter.engines.core.physical_page_numbers.models import (
    PhysicalPageNumberEvidence,
)

@dataclass(frozen=True)
class DestinationChapterEvidence:
    title: DetectionEvidence

    def alignment_text(self) -> str:
        return self.title.text


@dataclass(frozen=True)
class ChapterPageAnalysisResult:
    toc_pages: tuple[ChapterPageInput, ...]
    destination_chapters: tuple[
        DestinationChapterEvidence, ...
    ] | None = None
    destination_page_numbers: tuple[
        PhysicalPageNumberEvidence, ...
    ] | None = None
    reports: tuple[VLMCallReport, ...] = ()
    # Expensive destination readers run only after extraction returns entries.
    propose_destinations: Callable[
        [Sequence[ChapterPageInput]],
        tuple[tuple[DestinationChapterEvidence, ...], tuple[VLMCallReport, ...]],
    ] | None = None


class ChapterPageAnalysisEngine(Protocol):
    def process(
        self,
        pages: Sequence[ChapterPageInput],
    ) -> ChapterPageAnalysisResult:
        ...
