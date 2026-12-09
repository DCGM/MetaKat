from __future__ import annotations

import logging
from typing import Sequence

from text_geometry_aligner import AlignmentPage

from metakat.common.engines.engine_yolo_alto import YOLO_ALTO_CONFIG_KEYS, EngineYOLOALTO
from metakat.engine_config import require_config_mapping, require_known_keys
from metakat.schemas.base_objects import ChapterType
from metakat.toc.engines.core.models import DestinationEntry, TocPageInput
from metakat.toc.engines.core.pipeline_utils import (
    load_chapter_label_mapping,
    region_label,
    region_to_evidence,
)
from metakat.toc.engines.core.toc_destination.models import TocDestinationResult

logger = logging.getLogger(__name__)


class TocDestinationEngineYOLOALTO:
    """Collect destination titles from non-TOC pages."""

    # The settings this engine accepts; the pipeline rejects any other before it runs.
    CONFIG_KEYS = frozenset({"name", "labels"}) | YOLO_ALTO_CONFIG_KEYS

    DEFAULT_LABELS: dict[ChapterType, str] = {
        ChapterType.LEVEL_1_TITLE: "kapitola",
        ChapterType.LEVEL_2_TITLE: "jiny nadpis",
        ChapterType.PAGE_NUMBER: "cislo strany",
        ChapterType.DESTINATION_TITLE: "nadpis v textu",
    }

    def __init__(self, config, *, alignment_engine=None):
        self.config = require_config_mapping(config, "TOC destination config")
        require_known_keys(self.config, self.CONFIG_KEYS, "TOC YOLO destination config")
        self.labels = load_chapter_label_mapping(
            self.config,
            self.DEFAULT_LABELS,
        )
        self.alignment_engine = alignment_engine or EngineYOLOALTO(
            self.config
        )

    def process(
        self,
        pages: Sequence[TocPageInput],
    ) -> TocDestinationResult:
        ordered_pages = tuple(sorted(pages, key=lambda page: page.position))
        if not ordered_pages:
            logger.info("TOC destination stage received no pages")
            return TocDestinationResult(entries=())

        document = self.alignment_engine.process(
            images=[str(page.image_path) for page in ordered_pages],
            alto_files=[str(page.alto_path) for page in ordered_pages],
        )
        alignments = {page.page_key: page for page in document.pages}
        missing = [
            page.page_key
            for page in ordered_pages
            if page.page_key not in alignments
        ]
        if missing:
            raise ValueError(
                "Destination alignment omitted page(s): "
                + ", ".join(missing)
            )

        entries = tuple(
            evidence
            for page in ordered_pages
            for evidence in self._destination_evidence(
                alignments[page.page_key]
            )
        )
        logger.info(
            "TOC destination stage collected %d destination entry/entries "
            "from %d page(s)",
            len(entries),
            len(ordered_pages),
        )
        return TocDestinationResult(entries=entries)

    def _destination_evidence(
        self,
        page: AlignmentPage,
    ) -> list[DestinationEntry]:
        return [
            DestinationEntry(title=title)
            for region in page.regions
            if region_label(region)
            == self.labels[ChapterType.DESTINATION_TITLE]
            if (title := region_to_evidence(region, page.page_key)) is not None
        ]
