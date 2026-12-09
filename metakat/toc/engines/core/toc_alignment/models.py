from __future__ import annotations

from typing import Protocol, Sequence

from metakat.toc.engines.core.models import (
    TocPageInput,
    TocBase,
    TocResult,
)
from metakat.toc.engines.core.toc_page_analysis.models import (
    DestinationPageEvidence,
)
from metakat.toc.engines.core.physical_page_numbers.models import (
    PhysicalPageNumberEvidence,
)


class TocAlignmentEngine(Protocol):
    def process(
        self,
        *,
        pages: Sequence[TocPageInput],
        toc_pages: Sequence[TocPageInput],
        reference_toc: TocBase,
        destination_chapters: Sequence[DestinationPageEvidence] | None,
        destination_page_numbers: (
            Sequence[PhysicalPageNumberEvidence] | None
        ),
    ) -> TocResult:
        ...
