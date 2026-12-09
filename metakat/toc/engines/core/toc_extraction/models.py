from __future__ import annotations

from typing import Protocol, Sequence

from metakat.toc.engines.core.models import TocPageInput, TocBase


class TocExtractionEngine(Protocol):
    def process(
        self,
        toc_pages: Sequence[TocPageInput],
    ) -> TocBase:
        ...
