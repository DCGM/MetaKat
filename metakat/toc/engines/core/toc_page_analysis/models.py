from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol, Sequence

from metakat.toc.engines.core.models import TocPageInput
from metakat.common.models import DetectionEvidence
from metakat.common.vlm.report import VLMCallReport
from metakat.toc.engines.core.physical_page_numbers.models import (
    PhysicalPageNumberEvidence,
)

@dataclass(frozen=True)
class DestinationPageEvidence:
    title: DetectionEvidence

    def alignment_text(self) -> str:
        return self.title.text


@dataclass(frozen=True)
class TocPageAnalysisResult:
    toc_pages: tuple[TocPageInput, ...]
    destination_chapters: tuple[
        DestinationPageEvidence, ...
    ] | None = None
    destination_page_numbers: tuple[
        PhysicalPageNumberEvidence, ...
    ] | None = None
    reports: tuple[VLMCallReport, ...] = ()
    # Expensive destination readers run only after extraction returns entries.
    propose_destinations: Callable[
        [Sequence[TocPageInput]],
        tuple[tuple[DestinationPageEvidence, ...], tuple[VLMCallReport, ...]],
    ] | None = None


class TocPageAnalysisEngine(Protocol):
    def process(
        self,
        pages: Sequence[TocPageInput],
    ) -> TocPageAnalysisResult:
        ...
