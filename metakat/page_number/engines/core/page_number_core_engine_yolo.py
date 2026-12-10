import logging
import math
from dataclasses import replace
from collections.abc import Mapping
from pathlib import Path
from typing import Any, List

import cv2
from text_geometry_aligner import ALTOReader, AlignmentPage

from metakat.common.engines.engine_yolo_alto import YOLO_ALTO_CONFIG_KEYS, EngineYOLOALTO
from metakat.engine_config import require_known_keys
from metakat.common.engines.ocr import load_ocr
from metakat.common.models import AltoRefs, BoundingBox, PageDimensions
from metakat.common.page_geometry import read_image_dimensions
from metakat.page_number.engines.core.ndk_pagination import NdkPageContext
from metakat.page_number.engines.core.alto_recovery import (
    AltoPageNumberRecovery,
    mean_word_confidence,
    read_alto_word_confidences,
)
from metakat.page_number.engines.core.postprocessing import (
    PageNumberPostprocessor,
    PageNumberPostprocessConfig,
    PageNumberPostprocessInput,
)

from metakat.page_number.engines.core.page_number_core_engine import (
    PageNumberCoreEngine,
)
from metakat.page_number.engines.core.models import (
    PageNumberCoreResult,
    PhysicalPageNumberEvidence,
)
from metakat.page_number.engines.core.page_number_parsers import (
    DecoratedPageNumberParser,
)
from metakat.page_number.engines.core.page_number_resolver import (
    PhysicalPageNumberResolver,
)
from metakat.schemas.base_objects import PageNumberType

logger = logging.getLogger(__name__)

_CONFIG_KEYS = frozenset({
    "name", "labels", "postprocess", "page_number_edge_band_ratio", "page_number_edge_score_weight",
}) | YOLO_ALTO_CONFIG_KEYS



def _page_dimensions(
    page_key: str,
    page: AlignmentPage | None,
    image_path: str,
    alto_path: str,
) -> PageDimensions:
    """The size a page's boxes are measured against: its image's.

    The detector's boxes, and every box this stage gives out, are in pixels
    of the image, so a number's place on the page is judged against the
    image's size; ALTO lines recovered later are converted to it
    (AltoPageNumberRecovery). The size the aligner read is used, else the
    image's header. Only a page whose image cannot be read, and so has no
    detections, falls back to its ALTO page size.
    """
    if page is not None and page.image_width and page.image_height:
        return PageDimensions(page.image_width, page.image_height)
    if Path(image_path).is_file():
        dimensions = read_image_dimensions(image_path)
        if dimensions is not None:
            return dimensions
    if page is not None:
        width, height = page.alto_width, page.alto_height
    else:
        alto = ALTOReader().read(alto_path)
        width, height = alto.width, alto.height
    if width is None or height is None:
        raise ValueError(
            f"Page-number processing requires image or ALTO page dimensions: {page_key}"
        )
    return PageDimensions(width, height)

class PageNumberCoreEngineYOLO(PageNumberCoreEngine):
    # The settings this engine accepts; the pipeline rejects any other before it runs.
    CONFIG_KEYS = _CONFIG_KEYS

    DEFAULT_LABELS: dict[PageNumberType, str] = {
        PageNumberType.PAGE_NUMBER: "cislo strany",
    }

    def __init__(
        self,
        config: Mapping[str, Any],
        yolo_batch_size: int = 32,
        yolo_confidence_threshold: float = 0.25,
        yolo_image_size: int = 640,
        minimum_overlap_coverage: float = 0.65,
    ):
        super().__init__(config=config)
        self.labels = self._load_labels()
        require_known_keys(self.config, _CONFIG_KEYS, "Page-number YOLO core config")
        self.page_number_parser = DecoratedPageNumberParser
        configured = PageNumberPostprocessConfig.from_config(self.config)
        # The scan starts and ends with a document, so the final pass asserts complete documents
        # (their borders come from the page-type stage); the preliminary pass fills plain numbers only.
        preliminary = replace(
            configured, ndk=replace(configured.ndk, wholly_unnumbered=False)
        )
        self.postprocessors = {
            False: PageNumberPostprocessor(
                preliminary, bracketed=False, complete_document=False
            ),
            True: PageNumberPostprocessor(
                configured, bracketed=True, complete_document=True
            ),
        }
        self._final_pass = configured.ndk_pagination
        self.page_number_resolver = PhysicalPageNumberResolver.from_config(self.config)
        self.ocr = load_ocr()
        self.engine_yolo_alto = EngineYOLOALTO(
            config=self.config,
            yolo_batch_size=yolo_batch_size,
            yolo_confidence_threshold=yolo_confidence_threshold,
            yolo_image_size=yolo_image_size,
            minimum_overlap_coverage=minimum_overlap_coverage,
        )

    @property
    def has_final_pass(self) -> bool:
        return self._final_pass

    def process(
        self,
        images: List[str],
        alto_files: List[str],
        *,
        page_contexts: Mapping[str, NdkPageContext] | None = None,
        final: bool = False,
    ) -> PageNumberCoreResult:
        if len(images) != len(alto_files):
            raise ValueError(
                "Page-number images and ALTO files must have equal lengths"
            )
        page_keys = [Path(image).stem for image in images]
        page_key_set = set(page_keys)
        contexts = page_contexts or {}
        if set(contexts) - page_key_set:
            raise ValueError("Page-number context contains unknown page keys")
        if any(
            not isinstance(context, NdkPageContext) for context in contexts.values()
        ):
            raise ValueError("Page-number contexts must be NdkPageContext objects")
        if len(page_keys) != len(page_key_set):
            raise ValueError("Page-number images must have unique stems")
        if any(Path(alto).stem != page_key for page_key, alto in zip(page_keys, alto_files)):
            raise ValueError("Corresponding image and ALTO stems must match")
        if not images:
            return PageNumberCoreResult()
        alignment_pages = self._align(images, alto_files)
        aligned_by_page_key = {}
        for page in alignment_pages:
            if page.page_key in aligned_by_page_key:
                raise ValueError(
                    "Page-number core returned duplicate page key: " f"{page.page_key}"
                )
            if page.page_key not in page_key_set:
                raise ValueError(
                    f"Page-number core returned an unknown page key: {page.page_key}"
                )
            aligned_by_page_key[page.page_key] = page

        inputs = []
        for page_key, image_path, alto_path in zip(page_keys, images, alto_files):
            page = aligned_by_page_key.get(page_key)
            dimensions = _page_dimensions(page_key, page, image_path, alto_path)
            if page is None:
                # Some detectors omit empty pages; retain their physical place
                # in the sequence for postprocessing.
                inputs.append(
                    PageNumberPostprocessInput(
                        page_key, dimensions, pagination=contexts.get(page_key, NdkPageContext())
                    )
                )
                continue
            candidates = self._read_candidates(page, image_path, alto_path)
            selected = self.page_number_resolver.resolve(
                candidates,
                page_width=dimensions.width,
                page_height=dimensions.height,
            )
            inputs.append(
                PageNumberPostprocessInput(
                    page_key,
                    dimensions,
                    candidates,
                    selected,
                    pagination=contexts.get(page_key, NdkPageContext()),
                )
            )

        recover = (
            AltoPageNumberRecovery(dict(zip(page_keys, alto_files)))
            if self.ocr is None
            else None
        )
        result = self.postprocessors[final].process(inputs, recover=recover)

        logger.info(
            "Page number core resolved %d page number(s) from %d page(s)",
            sum(evidence is not None for evidence in result.page_numbers.values()),
            len(inputs),
        )
        return result

    MIN_ALTO_WORD_CONFIDENCE = 0.3

    def _read_candidates(
        self, page: AlignmentPage, image_path: str, alto_path: str | None = None
    ) -> tuple[PhysicalPageNumberEvidence, ...]:
        label = self.labels[PageNumberType.PAGE_NUMBER]
        regions = [region for region in page.regions if region.label_for_export == label]
        if self.ocr is None:
            wc_map = read_alto_word_confidences(alto_path) if alto_path else {}
            results = []
            for region in regions:
                word_conf = mean_word_confidence(region.words or (), wc_map)
                if word_conf is not None and word_conf < self.MIN_ALTO_WORD_CONFIDENCE:
                    logger.debug(
                        "Skipping low-WC page-number candidate on %s: text=%r wc=%.2f",
                        page.page_key,
                        region.alto_text,
                        word_conf,
                    )
                    continue
                evidence = self.page_number_parser.parse_region(
                    page_key=page.page_key, region=region
                )
                if evidence is not None:
                    results.append(evidence)
            return tuple(results)
        regions = [
            region for region in regions
            if region.input_geometry is not None
            and region.input_geometry_confidence is not None
        ]
        if not regions:
            return ()

        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Unable to read page image for crop OCR: {image_path}")
        height, width = image.shape[:2]
        crops, candidates = [], []
        for region in regions:
            bounds = region.input_geometry.bounds
            left = max(0, math.floor(bounds.x))
            top = max(0, math.floor(bounds.y))
            right = min(width, math.ceil(bounds.x + bounds.width))
            bottom = min(height, math.ceil(bounds.y + bounds.height))
            if left >= right or top >= bottom:
                continue
            crops.append(image[top:bottom, left:right])
            candidates.append(region)

        evidence = []
        for region, text in zip(candidates, self.ocr.recognize_lines(crops), strict=True):
            bounds = region.input_geometry.bounds
            value = self.page_number_parser.create(
                page_key=page.page_key,
                text=text,
                confidence=region.input_geometry_confidence,
                bbox=BoundingBox(bounds.x, bounds.y, bounds.width, bounds.height),
                alto=AltoRefs.from_words(region.words),
            )
            if value.normalized is not None:
                evidence.append(value)
        return tuple(evidence)

    def _align(
        self,
        images: List[str],
        alto_files: List[str],
    ) -> List[AlignmentPage]:
        return self.engine_yolo_alto.process(
            images=images,
            alto_files=alto_files,
        ).pages

    def _load_labels(self) -> dict[PageNumberType, str]:
        if "id2label" in self.config:
            raise ValueError("id2label is not supported; use the labels mapping")
        configured = self.config.get("labels", {})
        if not isinstance(configured, dict):
            raise ValueError("labels must be a JSON object")

        result = dict(self.DEFAULT_LABELS)
        for raw_type, label in configured.items():
            try:
                page_number_type = PageNumberType(raw_type)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Unknown page-number label type: {raw_type!r}"
                ) from error
            if page_number_type not in self.DEFAULT_LABELS:
                raise ValueError(
                    "Page-number label type "
                    f"{page_number_type.value!r} is not used by this engine"
                )
            if not isinstance(label, str) or not label.strip():
                raise ValueError(
                    f"Label for {page_number_type.value!r} must be a "
                    "non-empty string"
                )
            result[page_number_type] = label
        return result
