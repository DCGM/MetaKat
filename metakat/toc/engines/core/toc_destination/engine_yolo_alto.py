from __future__ import annotations

import logging
from typing import Sequence

from PIL import Image
from text_geometry_aligner import AlignmentPage

from metakat.common.engines.engine_yolo_alto import EngineYOLOALTO
from metakat.engine_config import require_config_mapping
from metakat.schemas.base_objects import ChapterType
from metakat.toc.engines.core.models import DestinationEntry, TocPageInput
from metakat.toc.engines.core.physical_page_numbers.models import (
    PhysicalPageNumberEvidence,
)
from metakat.toc.engines.core.physical_page_numbers.parsers import (
    DecoratedPageNumberParser,
)
from metakat.toc.engines.core.physical_page_numbers.resolver import (
    PageNumberSelectionMode,
    PhysicalPageNumberResolver,
)
from metakat.toc.engines.core.pipeline_utils import (
    load_chapter_label_mapping,
    region_label,
    region_to_evidence,
)
from metakat.toc.engines.core.toc_destination.models import TocDestinationResult

logger = logging.getLogger(__name__)


class TocDestinationEngineYOLOALTO:
    """Collect destination titles and printed page numbers from non-TOC pages."""

    DEFAULT_LABELS: dict[ChapterType, str] = {
        ChapterType.LEVEL_1_TITLE: "kapitola",
        ChapterType.LEVEL_2_TITLE: "jiny nadpis",
        ChapterType.PAGE_NUMBER: "cislo strany",
        ChapterType.DESTINATION_TITLE: "nadpis v textu",
    }

    def __init__(self, config, *, alignment_engine=None):
        self.config = require_config_mapping(config, "TOC destination config")
        self.labels = load_chapter_label_mapping(
            self.config,
            self.DEFAULT_LABELS,
        )
        self.alignment_engine = alignment_engine or EngineYOLOALTO(
            self.config
        )
        self.page_number_resolver = (
            PhysicalPageNumberResolver.from_config(self.config)
        )

    def process(
        self,
        pages: Sequence[TocPageInput],
    ) -> TocDestinationResult:
        ordered_pages = tuple(sorted(pages, key=lambda page: page.position))
        if not ordered_pages:
            logger.info("TOC destination stage received no pages")
            return TocDestinationResult(entries=(), page_numbers=())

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
        page_numbers = tuple(
            evidence
            for page in ordered_pages
            if (
                evidence := self._page_number_evidence(
                    alignments[page.page_key],
                    page,
                    mode=PageNumberSelectionMode.STANDARD,
                )
            )
            is not None
        )
        logger.info(
            "TOC destination stage collected %d destination entry/entries "
            "and %d destination page number(s) from %d page(s)",
            len(entries),
            len(page_numbers),
            len(ordered_pages),
        )
        return TocDestinationResult(
            entries=entries,
            page_numbers=page_numbers,
        )

    @staticmethod
    def _page_width(page: TocPageInput) -> float:
        if page.image_dimensions is not None:
            return page.image_dimensions.width
        if page.alto_dimensions is not None:
            return page.alto_dimensions.width
        try:
            with Image.open(page.image_path) as image:
                width = image.width
        except OSError as error:
            raise ValueError(
                f"Unable to read page width from image {page.image_path}"
            ) from error
        if width <= 0:
            raise ValueError(
                f"Page image has invalid width {width}: {page.image_path}"
            )
        return float(width)

    @staticmethod
    def _page_height(page: TocPageInput) -> float:
        if page.image_dimensions is not None:
            return page.image_dimensions.height
        if page.alto_dimensions is not None:
            return page.alto_dimensions.height
        try:
            with Image.open(page.image_path) as image:
                height = image.height
        except OSError as error:
            raise ValueError(
                f"Unable to read page height from image {page.image_path}"
            ) from error
        if height <= 0:
            raise ValueError(
                f"Page image has invalid height {height}: {page.image_path}"
            )
        return float(height)

    def _page_number_evidence(
        self,
        alignment: AlignmentPage,
        page: TocPageInput,
        *,
        mode: PageNumberSelectionMode,
    ) -> PhysicalPageNumberEvidence | None:
        regions = tuple(
            region
            for region in alignment.regions
            if region_label(region)
            == self.labels[ChapterType.PAGE_NUMBER]
        )
        if not regions:
            return None
        candidates = tuple(
            evidence
            for region in regions
            if (
                evidence := DecoratedPageNumberParser.parse_region(
                    page_key=alignment.page_key,
                    region=region,
                )
            )
            is not None
        )
        if not candidates:
            return None
        return self.page_number_resolver.resolve(
            candidates,
            mode=mode,
            page_width=self._page_width(page),
            page_height=self._page_height(page),
        )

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
