from __future__ import annotations

from typing import Protocol, Sequence

from metakat.toc.engines.core.models import (
    DestinationEntry,
    TocBase,
    TocPageInput,
    TocResult,
)
from metakat.page_number.engines.core.models import (
    PhysicalPageNumberEvidence,
)


class TocAlignmentEngine(Protocol):
    def process(
        self,
        *,
        pages: Sequence[TocPageInput],
        toc_pages: Sequence[TocPageInput],
        reference_toc: TocBase,
        destination_entries: Sequence[DestinationEntry] | None,
        destination_page_numbers: (
            Sequence[PhysicalPageNumberEvidence] | None
        ),
    ) -> TocResult:
        ...
