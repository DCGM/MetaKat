"""Recover numeral-only ALTO lines in predicted page-number search windows."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping
from xml.etree import ElementTree as ET

from metakat.common.models import AltoRefs, BoundingBox
from metakat.common.page_geometry import AltoToImage, alto_page_dimensions
from metakat.page_number.engines.core.models import PhysicalPageNumberEvidence
from metakat.page_number.engines.core.page_number_parsers import (
    DecoratedPageNumberParser,
)
from metakat.page_number.engines.core.postprocessing import PageNumberPostprocessInput

# PERO OCR reads paper texture, cloth covers, and bleed-through as low-confidence
# single-character lines (WC mostly < 0.3). Rejecting spans below this threshold
# prevents ALTO recovery from turning background noise into page numbers.
DEFAULT_MIN_WORD_CONFIDENCE = 0.5


def read_alto_word_confidences(alto_path: str) -> dict[tuple[str | None, str | None, str], list[float]]:
    """Map `(line_id, word_id, text)` to ALTO `WC` values present in `alto_path`."""
    try:
        root = ET.parse(alto_path).getroot()
    except (OSError, ET.ParseError):
        return {}
    confidences: dict[tuple[str | None, str | None, str], list[float]] = defaultdict(list)
    for line in root.iter():
        if not line.tag.endswith("TextLine"):
            continue
        line_id = line.get("ID")
        for element in line:
            if not element.tag.endswith("String"):
                continue
            raw_wc = element.get("WC")
            if raw_wc is None:
                continue
            try:
                wc = float(raw_wc)
            except ValueError:
                continue
            text = element.get("CONTENT") or ""
            word_id = element.get("ID")
            confidences[(line_id, word_id, text)].append(wc)
            if word_id is not None:
                confidences[(line_id, None, text)].append(wc)
    return confidences


def mean_word_confidence(
    words,
    wc_map: Mapping[tuple[str | None, str | None, str], list[float]],
) -> float | None:
    """Mean ALTO `WC` across `words`, or `None` when the ALTO provides no `WC`."""
    if not wc_map or not words:
        return None
    values: list[float] = []
    for word in words:
        matches = wc_map.get((word.alto_line_id, word.alto_word_id, word.text))
        if not matches and word.alto_word_id is not None:
            matches = wc_map.get((word.alto_line_id, None, word.text))
        if matches:
            values.append(matches[0])
    return (sum(values) / len(values)) if values else None


class AltoPageNumberRecovery:
    def __init__(
        self,
        paths: Mapping[str, str],
        *,
        min_word_confidence: float = DEFAULT_MIN_WORD_CONFIDENCE,
    ) -> None:
        self.paths = paths
        self.min_word_confidence = min_word_confidence

    def __call__(
        self, page: PageNumberPostprocessInput, windows: tuple[BoundingBox, ...]
    ) -> list[PhysicalPageNumberEvidence]:
        from text_geometry_aligner import ALTOReader

        alto_path = self.paths[page.page_key]
        alto = ALTOReader().read(alto_path)
        # The windows and the page's dimensions are in image pixels; the
        # ALTO words are converted to them.
        to_image = AltoToImage.for_page(page.dimensions, alto_page_dimensions(alto))
        wc_map = read_alto_word_confidences(alto_path)
        lines = defaultdict(list)
        for word in alto.words:
            key = (
                (word.block_index, word.line_index)
                if word.line_index is not None
                else ("word", word.index)
            )
            lines[key].append(word)
        # A running header and its folio may share one ALTO line. Split only
        # at a large geometric gap, keeping adjacent prose and split digits
        # together so arbitrary numbers inside a sentence are not recovered.
        spans = []
        for line_words in lines.values():
            span = []
            for word in sorted(line_words, key=lambda item: item.bbox.x):
                if span and word.bbox.x - span[-1].bbox.x_max > 2 * max(
                    word.bbox.height, span[-1].bbox.height
                ):
                    spans.append(span)
                    span = []
                span.append(word)
            if span:
                spans.append(span)
        candidates = []
        for words in spans:
            text = " ".join(word.text for word in words)
            # Unlike detector-guided parsing, recovery must not extract dates
            # or digits embedded in ordinary prose. Keep complete short lines,
            # including split digits and simple printed decoration.
            token = text.strip()
            if len(token) > 32 or re.search(
                r"[^\d\sIVXLCDMivxlcdm\u2160-\u2188.()\[\]—–\-·]", token
            ):
                continue
            left = min(word.bbox.x for word in words)
            top = min(word.bbox.y for word in words)
            box = to_image.box(BoundingBox(
                left,
                top,
                max(word.bbox.x_max for word in words) - left,
                max(word.bbox.y_max for word in words) - top,
            ))
            x, y = box.x + box.width / 2, box.y + box.height / 2
            if not any(
                box.x <= x <= box.x_max and box.y <= y <= box.y_max for box in windows
            ):
                continue
            word_conf = mean_word_confidence(words, wc_map)
            if word_conf is not None and word_conf < self.min_word_confidence:
                continue
            evidence = DecoratedPageNumberParser.create(
                page_key=page.page_key,
                text=text,
                confidence=0.0,
                bbox=box,
                alto=AltoRefs.from_words(words),
            )
            if evidence.value is not None:
                candidates.append(evidence)
        return candidates
