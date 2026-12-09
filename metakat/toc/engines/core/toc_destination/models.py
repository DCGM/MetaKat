from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

from metakat.common.vlm.report import VLMCallReport
from metakat.toc.engines.core.models import DestinationEntry, TocPageInput


@dataclass(frozen=True)
class TocDestinationResult:
    entries: tuple[DestinationEntry, ...] | None = None
    reports: tuple[VLMCallReport, ...] = ()


class TocDestinationEngine(Protocol):
    def process(
        self,
        pages: Sequence[TocPageInput],
    ) -> TocDestinationResult:
        ...
