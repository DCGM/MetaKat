from __future__ import annotations

import argparse
from io import BytesIO
import logging
import math
import os
from statistics import median
import tempfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Optional
from uuid import UUID

from PIL import Image

from metakat.common.aux.document_groups import (
    LowestDocumentGroup,
    lowest_document_groups,
)
from metakat.io.metakat_json import read_metakat_io
from metakat.schemas.base_objects import (
    AgentValue,
    ClassifiedValue,
    DocumentType,
    MetakatBibliographic,
    MetakatChapter,
    MetakatElement,
    MetakatInternalPart,
    MetakatIO,
    MetakatPage,
    PageType,
    TitleValue,
    TocEntryKind,
    Value,
)


logger = logging.getLogger(__name__)

_NOTE_SIZE = 18.0
_DETECTION_BOX_COLOR = (0.85, 0.1, 0.1)
_DETECTION_BOX_LINE_WIDTH = 0.6
_DETECTION_BOX_OPACITY = 0.55
_DOCUMENT_START_COLOR = (0.0, 0.35, 0.8)
# Front matter uses turquoise shades; matching back matter uses violet shades.
_PAGE_TYPE_COLORS_HEX = {
    "abstract": "9CAFC4", "advertisement": "CFA77A", "appendix": "B1A2C7",
    "backCover": "7440AD", "backEndPaper": "B798D8", "backEndSheet": "9470C0",
    "bibliography": "A38FB8", "blank": "E3E3E3", "calibrationTable": "ADC5BF",
    "colophon": "A666B2", "cover": "719FA1", "customInclude": "B2B99B",
    "dedication": "7FC4BA", "edge": "B4ADA5", "errata": "C59EAE",
    "flyleaf": "C4D4C0", "fragmentsOfBookbinding": "9F9385",
    "frontCover": "008C95", "frontEndPaper": "8ED6CF", "frontEndSheet": "44B6B2",
    "frontJacket": "00ABBF", "frontispiece": "6DB5CA", "illustration": "B6C89D",
    "impressum": "AD80C4", "imprimatur": "8CC4AF", "index": "A491C5",
    "jacket": "80A7AF", "listOfIllustrations": "B5B8D1", "listOfMaps": "B0C4D1",
    "listOfTables": "C1B5D1", "map": "9FBEAC", "normalPage": "808080",
    "obituary": "A8A0AA", "preface": "80BEB5", "sheetMusic": "C8B5A2",
    "spine": "9F8A78", "table": "ADBEBD", "tableOfContents": "FF8800",
    "titlePage": "00AF40",
}
_PAGE_TYPE_COLORS = {key: tuple(int(value[i:i + 2], 16) / 255 for i in (0, 2, 4))
                     for key, value in _PAGE_TYPE_COLORS_HEX.items()}
_UNKNOWN_COLOR = (0.92, 0.92, 0.92)
_SIDE_COLORS = {"left": (0.2, 0.55, 0.9), "right": (0.9, 0.35, 0.6),
                "singlePage": (0.85, 0.7, 0.1)}
_PAGE_NUMBER_COLORS = {"missing": (0.8, 0.8, 0.8), "bracketed": (0.65, 0.4, 0.85),
                       "discontinuity": (0.95, 0.15, 0.12), "normal": (0.2, 0.7, 0.4)}
_INTERNAL_PART_TYPES = frozenset({
    DocumentType.CHAPTER.value,
    DocumentType.ARTICLE.value,
})

_INTERNAL_PART_STRUCTURAL_FIELDS = frozenset({
    "type",
    "id",
    "parent_id",
    "groups",
    "pageIndexStart",
    "pageIndexEnd",
    "pageIndexTocPage",
    "entryKindTocPage",
})

_BIBLIO_STRUCTURAL_FIELDS = frozenset({
    "type",
    "id",
    "parent_id",
    "hierarchy",
    "groups",
})

def _pair_toc_and_destination_fields(field_names: tuple[str, ...]) -> tuple[str, ...]:
    """Place each `<field>TocPage` immediately after its matching `<field>`."""
    field_set = set(field_names)
    ordered: list[str] = []
    seen: set[str] = set()
    for name in field_names:
        if name in seen:
            continue
        if name.endswith("TocPage"):
            base = name[: -len("TocPage")]
            if base in field_set and base not in seen:
                continue
            ordered.append(name)
            seen.add(name)
        else:
            ordered.append(name)
            seen.add(name)
            toc_twin = f"{name}TocPage"
            if toc_twin in field_set and toc_twin not in seen:
                ordered.append(toc_twin)
                seen.add(toc_twin)
    return tuple(ordered)


# Derive field lists directly from the Pydantic schemas so newly added fields
# are rendered automatically instead of being silently ignored.
_INTERNAL_PART_ANNOTATION_FIELDS = _pair_toc_and_destination_fields(
    tuple(
        name
        for name in MetakatInternalPart.model_fields
        if name not in _INTERNAL_PART_STRUCTURAL_FIELDS
    )
)

_TOC_EVIDENCE_FIELDS = tuple(
    name for name in _INTERNAL_PART_ANNOTATION_FIELDS if name.endswith("TocPage")
)

_DESTINATION_EVIDENCE_FIELDS = tuple(
    name for name in _INTERNAL_PART_ANNOTATION_FIELDS if not name.endswith("TocPage")
)

_BIBLIO_FIELD_NAMES = tuple(
    name
    for name in MetakatBibliographic.model_fields
    if name not in _BIBLIO_STRUCTURAL_FIELDS
)

_BIBLIO_ELEMENT_TYPES = frozenset({
    DocumentType.TITLE.value,
    DocumentType.VOLUME.value,
    DocumentType.ISSUE.value,
    DocumentType.SUPPLEMENT.value,
})


@dataclass(frozen=True)
class _RenderedPage:
    page: MetakatPage
    pdf_index: int
    scale_x: float
    scale_y: float
    content_width: float | None = None


def _load_pymupdf():
    try:
        import pymupdf
    except ImportError:
        try:
            import fitz as pymupdf
        except ImportError as error:
            raise RuntimeError(
                "Interactive PDF creation requires PyMuPDF"
            ) from error
    return pymupdf


# Every page of the PDF is drawn this high (PDF points), so a mixed scan does not jump between huge and tiny
# pages: the size of a scan in the PDF would otherwise follow its pixel size and resolution (400x550 to 2600x3500
# points in one batch). At this height the metadata panel text is at least readable at 100% zoom.
DEFAULT_PAGE_HEIGHT = 1200.
# Smallest font of the metadata panel, whatever the page shape (PDF points).
MINIMUM_PANEL_FONT = 9.


def create_interactive_pdf(
    batch_dir: str | os.PathLike[str],
    metakat_io: MetakatIO,
    output_path: str | os.PathLike[str],
    *,
    downscale: bool = False,
    min_text_pixels: float = 16.,
    max_image_dimension: int = 2400,
    page_height: float | None = DEFAULT_PAGE_HEIGHT,
) -> Path:
    """Create an interactive PDF, optionally reducing embedded raster resolution.

    The long-edge target is soft: small detected/OCR text can require more pixels.
    Source images and schema geometry stay unchanged; a white metadata strip
    extends each PDF page to the right. All pages are drawn `page_height` points high,
    keeping their aspect ratio and scaling all geometry together; None keeps the size
    the scan has on its own, where textless pages inherit their document's height.
    """
    if page_height is not None and (not math.isfinite(page_height) or page_height <= 0):
        raise ValueError('page_height must be finite and positive, or None')
    if not math.isfinite(min_text_pixels) or min_text_pixels <= 0:
        raise ValueError('min_text_pixels must be finite and positive')
    if not isinstance(max_image_dimension, int) or isinstance(max_image_dimension, bool) or max_image_dimension < 1:
        raise ValueError('max_image_dimension must be a positive integer')
    pymupdf = _load_pymupdf()
    batch_path = Path(batch_dir)
    destination = Path(output_path)
    groups = lowest_document_groups(metakat_io, log=logger)
    if not groups:
        raise ValueError("Cannot create an interactive PDF without pages")

    pages = sorted(
        (page for group in groups for page in group.pages),
        key=lambda page: page.batch_index,
    )
    if len({page.id for page in pages}) != len(pages):
        raise ValueError("A MetaKat page belongs to multiple document groups")

    image_mapping = metakat_io.page_to_image_mapping or {}
    destination.parent.mkdir(parents=True, exist_ok=True)
    document = pymupdf.open()
    temporary_path: Path | None = None
    try:
        text_heights = _detection_text_heights(metakat_io)
        document_defaults = _document_rendering_defaults(
            pymupdf, batch_path, groups, metakat_io, text_heights,
            min_text_pixels, max_image_dimension)
        rendered_by_page_id = _render_pages(
            pymupdf,
            document,
            batch_path,
            pages,
            image_mapping,
            metakat_io=metakat_io if downscale else None,
            text_heights=text_heights,
            min_text_pixels=min_text_pixels,
            max_image_dimension=max_image_dimension,
            document_defaults=document_defaults,
            page_height=page_height,
        )
        rendered_by_page_id = _add_metadata_strips(pymupdf, document, rendered_by_page_id)
        page_maps = _document_page_maps(groups, rendered_by_page_id)
        outline, chapter_destinations = _build_outline(
            metakat_io,
            groups,
            page_maps,
            rendered_by_page_id,
        )
        corner_slots: dict[UUID, int] = defaultdict(int)
        _insert_toc_links(
            pymupdf,
            document,
            metakat_io,
            groups,
            page_maps,
            rendered_by_page_id,
            chapter_destinations,
            corner_slots=corner_slots,
        )
        _insert_page_metadata_notes(
            pymupdf,
            document,
            metakat_io,
            groups,
            rendered_by_page_id,
            corner_slots=corner_slots,
        )
        _insert_detection_boxes(
            pymupdf,
            document,
            metakat_io,
            rendered_by_page_id,
        )
        document_starts = sorted(
            (rendered for rendered in rendered_by_page_id.values()
             if rendered.page.startsDocument is not None and rendered.page.startsDocument.val),
            key=lambda rendered: rendered.pdf_index,
        )
        _insert_page_info_panel(pymupdf, document, rendered_by_page_id)
        if document_starts:
            outline.append([1, "Detected document starts", document_starts[0].pdf_index + 1])
            for number, rendered in enumerate(document_starts, 1):
                outline.append([2, f"Document start {number} | scan page {rendered.pdf_index + 1}",
                                rendered.pdf_index + 1])
        if outline:
            document.set_toc(outline)

        with tempfile.NamedTemporaryFile(
            prefix=f".{destination.name}.",
            suffix=".pdf",
            dir=destination.parent,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
        save_options = dict(garbage=4, deflate=True) if downscale else {}
        document.save(temporary_path, **save_options)
        os.replace(temporary_path, destination)
        temporary_path = None
    finally:
        document.close()
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    logger.info(
        "Interactive MetaKat PDF saved to %s: pages=%d, outline_entries=%d",
        destination,
        len(pages),
        len(outline),
    )
    return destination


def _add_metadata_strips(pymupdf, document, rendered_by_page_id):
    """Extend the canvas; image pixels and all source-coordinate transforms stay put."""
    result = {}
    for page_id, rendered in rendered_by_page_id.items():
        page = document[rendered.pdf_index]
        rect = page.rect
        strip_width = _panel_dimensions(pymupdf, min(rect.width, rect.height))[0]
        page.set_mediabox(pymupdf.Rect(0, 0, rect.width + strip_width, rect.height))
        page.draw_rect(pymupdf.Rect(rect.width, 0, rect.width + strip_width, rect.height),
                       color=None, fill=(1, 1, 1), overlay=True)
        result[page_id] = replace(rendered, content_width=rect.width)
    return result


def _metadata_rect(pymupdf, page, rendered):
    return pymupdf.Rect(rendered.content_width, 0, page.rect.x1, page.rect.y1)


def _panel_dimensions(pymupdf, short_edge):
    font_size = max(short_edge * 0.018, MINIMUM_PANEL_FONT)
    padding = font_size / 3
    label_width = max(pymupdf.get_text_length(value, fontname="hebo", fontsize=font_size)
                      for value in ("NONE", *(kind.value for kind in PageType)))
    return label_width + 2 * padding, font_size, padding


def _page_number_states(pages):
    """Flag numeric jumps, counting missing scans, resetting at document starts.

    A Roman-to-Arabic restart at 1 is valid. Red takes precedence over brackets.
    This is a display diagnostic, never a change to any model prediction.
    """
    from metakat.page_number.engines.core.page_number_parsers import DecoratedPageNumberParser
    from metakat.page_number.engines.core.models import PageNumberNumeralSystem

    states = {}
    previous = None
    parent = None
    for page in sorted(pages, key=lambda p: p.batch_index):
        if ((page.startsDocument is not None and page.startsDocument.val)
                or page.parent_id != parent):
            previous = None
        parent = page.parent_id
        value = page.pageNumber
        text = "" if value is None else value.text.strip()
        if not text:
            states[page.id] = "missing"
            continue
        state = "bracketed" if "[" in text or "]" in text else "normal"
        parsed = DecoratedPageNumberParser.create(page_key=str(page.id), text=text,
                                                   confidence=1., bbox=None)
        if parsed.value is not None:
            if previous is not None:
                system, number, index = previous
                expected = number + page.batch_index - index
                restart = (system == PageNumberNumeralSystem.ROMAN
                           and parsed.numeral_system == PageNumberNumeralSystem.ARABIC
                           and parsed.value == 1)
                if not restart and (parsed.numeral_system != system or parsed.value != expected):
                    state = "discontinuity"
            previous = (parsed.numeral_system, parsed.value, page.batch_index)
        states[page.id] = state
    return states


def _boundary_probability(starts):
    if starts is None:
        return None
    return starts.confidence if starts.val else 1. - starts.confidence


def _boundary_color(starts):
    """Boundary probability: white at 0, red at .5, blue at 1."""
    if starts is None:
        return _UNKNOWN_COLOR
    probability = _boundary_probability(starts)
    if probability <= .5:
        return (1., 1. - 2 * probability, 1. - 2 * probability)
    amount = 2 * probability - 1.
    return tuple((1. - amount) * red + amount * blue
                 for red, blue in zip((1., 0., 0.), _DOCUMENT_START_COLOR))


def _side_color(side):
    """Fade from white at zero confidence to the side color at confidence one."""
    if side is None:
        return _UNKNOWN_COLOR
    color = _SIDE_COLORS.get(side.text, _UNKNOWN_COLOR)
    # A side given without a confidence (supplied, not classified) is shown as certain.
    strength = 1. if side.confidence is None else side.confidence
    return tuple(1. - strength * (1. - channel) for channel in color)


def _confidence_label(value) -> str:
    # "--" for no value, and for one its source gave no confidence for.
    return "--" if value is None or value.confidence is None else f"{value.confidence:.2f}"


def _insert_page_info_panel(pymupdf, document, rendered_by_page_id):
    """Use the full panel height, reserving only space for stacked labels."""
    number_states = _page_number_states([r.page for r in rendered_by_page_id.values()])
    for rendered in rendered_by_page_id.values():
        page = document[rendered.pdf_index]
        rect = _metadata_rect(pymupdf, page, rendered)
        short_edge = min(rendered.content_width, rect.height)
        _, font_size, padding = _panel_dimensions(pymupdf, short_edge)
        center = (rect.x0 + rect.x1) / 2
        top = 0.
        starts = rendered.page.startsDocument
        kind, side, number = rendered.page.pageType, rendered.page.side, rendered.page.pageNumber
        items = (
            (_boundary_color(starts),
             None, "--" if starts is None else f"{_boundary_probability(starts):.2f}"),
            (_PAGE_TYPE_COLORS.get(kind.text, _UNKNOWN_COLOR) if kind else _UNKNOWN_COLOR,
             "NONE" if kind is None else kind.text, _confidence_label(kind)),
            (_side_color(side),
             "NONE" if side is None else side.text, _confidence_label(side)),
            (_PAGE_NUMBER_COLORS[number_states[rendered.page.id]],
             "NONE" if number is None or not number.text.strip() else " ".join(number.text.split()),
             "--" if number is None or not number.text.strip() else _confidence_label(number)),
        )
        # One confidence line for starts; a value and confidence for the other
        # three. Allocate all remaining height equally to the color patches.
        line_counts = [1 if label is None else 2 for _, label, _ in items]
        text_height = sum((count * 1.5 + 0.5) * font_size for count in line_counts)
        band_height = (rect.height - text_height - len(items) * padding) / len(items)
        for color, label, confidence in items:
            band = pymupdf.Rect(rect.x0, top, rect.x1, top + band_height)
            page.draw_rect(band, color=None, fill=color, overlay=True)
            baseline = band.y1 + font_size * 1.5
            for text in (() if label is None else (label,)) + (confidence,):
                measured = pymupdf.get_text_length(text, fontname="hebo", fontsize=font_size)
                size = font_size * min(1., (rect.width - 2 * padding) / max(measured, 1e-9))
                text_width = pymupdf.get_text_length(text, fontname="hebo", fontsize=size)
                page.insert_text((center - text_width / 2, baseline), text, fontname="hebo",
                                 fontsize=size, color=(0, 0, 0), overlay=True)
                baseline += font_size * 1.5
            line_count = 1 if label is None else 2
            top = band.y1 + (line_count * 1.5 + 0.5) * font_size + padding


def _detection_text_heights(metakat_io: MetakatIO) -> dict[UUID, float]:
    """Conservative per-page text-size estimate using every valid detection.

    Geometry is in original image pixels. For multiline readings, character
    count and box area prevent treating the whole block height as one text line.
    Unlabelled detections use their box height. Bad geometry is ignored.
    """
    readings = {}
    for element in metakat_io.elements:
        for name in type(element).model_fields:
            field = getattr(element, name)
            for value in field if isinstance(field, list) else (field,):
                if isinstance(value, Value):
                    readings[value.id] = value.text
    result = {}
    for ident, box in (metakat_io.detection_to_bbox or {}).items():
        page_id = (metakat_io.detection_to_page_mapping or {}).get(ident)
        if page_id is None or len(box) != 4 or not all(math.isfinite(x) for x in box):
            continue
        x, y, width, height = box
        if width <= 0 or height <= 0:
            continue
        text = readings.get(ident, '')
        if text.strip():
            lines = max(1, len([line for line in text.splitlines() if line.strip()]))
            height = min(height / lines, math.sqrt(2 * width * height / max(1, len(text))))
        result[page_id] = min(result.get(page_id, math.inf), height)
    return result


def _ocr_text_height(path: Path, image_height: int) -> float | None:
    """Read ALTO/PAGE text geometry only; never OCR text or word content.

    Streaming aggregates keep memory bounded to one XML page. Page coordinates
    are converted to image pixels, including ALTO files using physical units.
    """
    minimum, word_minimum, coordinate_height = math.inf, math.inf, None
    line_word_height = 0.
    try:
        for event, node in ET.iterparse(path, events=('start', 'end')):
            name = node.tag.rsplit('}', 1)[-1]
            if event == 'start':
                if name == 'TextLine':
                    line_word_height = 0.
                if name == 'Page':
                    raw = node.get('HEIGHT') or node.get('imageHeight')
                    if raw:
                        coordinate_height = float(raw)
                continue
            if name in ('String', 'TextLine'):
                raw = node.get('HEIGHT')
                height = float(raw) if raw else None
                if height is None and name == 'TextLine':
                    coords = next((c for c in node if c.tag.rsplit('}', 1)[-1] == 'Coords'), None)
                    if coords is not None and coords.get('points'):
                        ys = [float(point.split(',')[1]) for point in coords.get('points').split()]
                        height = max(ys) - min(ys)
                if name == 'String' and height is not None and math.isfinite(height) and height > 0:
                    line_word_height = max(line_word_height, height)
                    word_minimum = min(word_minimum, height)
                if name == 'TextLine':
                    if height is None and line_word_height > 0:
                        height = line_word_height
                    if height is not None and math.isfinite(height) and height > 0:
                        minimum = min(minimum, height)
            # PAGE Coords must remain until their enclosing TextLine is visited.
            if name != 'Coords':
                node.clear()
    except (OSError, ET.ParseError, ValueError, IndexError):
        logger.warning('Unable to use OCR geometry for PDF downscaling: %s', path)
        return None
    # A dot can have a much smaller glyph box than the font it belongs to.
    # Prefer line geometry (or its tallest word), then standalone word geometry.
    if minimum == math.inf:
        minimum = word_minimum
    if minimum == math.inf or coordinate_height is None or not math.isfinite(coordinate_height) or coordinate_height <= 0:
        return None
    return minimum * image_height / coordinate_height


def _downscale_ratio(width, height, text_height, min_text_pixels, max_image_dimension):
    # Without text evidence, retain a more conservative 3000-pixel long edge.
    target = max_image_dimension if text_height is not None else max(3000, max_image_dimension)
    ratio = min(1., target / max(width, height))
    if text_height is not None:
        ratio = min(1., max(ratio, min_text_pixels / text_height))
    return ratio


def _reduced_image(path: Path, width: int, height: int, ratio: float) -> bytes | None:
    size = (max(1, math.ceil(width * ratio)), max(1, math.ceil(height * ratio)))
    if size == (width, height):
        return None
    with Image.open(path) as image:
        # The existing converter owns EXIF orientation; avoid changing it while
        # dropping metadata in a newly encoded raster.
        if image.getexif().get(274, 1) != 1:
            return None
        if image.mode in ('RGBA', 'LA') or 'transparency' in image.info:
            image = image.convert('RGBA')
        if image.mode not in ('1', 'L', 'RGB', 'RGBA'):
            image = image.convert('RGB')
        if image.mode == 'RGBA':
            background = Image.new('RGB', image.size, 'white')
            background.paste(image, mask=image.getchannel('A'))
            image = background
        if image.mode == '1':
            # Antialias before reducing text; keep the result lossless.
            image = image.convert('L').resize(size, Image.Resampling.LANCZOS)
            fmt, options = 'PNG', {'optimize': True}
        else:
            image = image.resize(size, Image.Resampling.LANCZOS)
            fmt, options = 'JPEG', {'quality': 90, 'optimize': True, 'subsampling': 0}
        stream = BytesIO()
        image.save(stream, format=fmt, **options)
        encoded = stream.getvalue()
    # Re-encoding a highly compressible original can cost more than it saves.
    if len(encoded) >= path.stat().st_size:
        return None
    logger.info('PDF raster downscale %s: %dx%d -> %dx%d', path.name, width, height, *size)
    return encoded


def _document_rendering_defaults(pymupdf, batch_dir, groups, metakat_io, text_heights,
                                 min_text_pixels, max_image_dimension):
    """Use only the same document's text pages as scale references; keep no rasters."""
    defaults = {}
    nontext_types = {PageType.BLANK.value, PageType.SPINE.value, PageType.EDGE.value,
                     PageType.CALIBRATION_TABLE.value, PageType.FRAGMENTS_OF_BOOKBINDING.value}
    for group in groups:
        candidates, normal, problematic = [], [], []
        for page in group.pages:
            name = (metakat_io.page_to_image_mapping or {}).get(page.id)
            if not name or not (batch_dir / name).is_file():
                continue  # _render_pages reports missing assets.
            path = batch_dir / name
            with Image.open(path) as image:
                width, height = image.size
            text_height = text_heights.get(page.id)
            ocr = ((metakat_io.page_to_alto_mapping or {}).get(page.id)
                   or (metakat_io.page_to_xml_mapping or {}).get(page.id))
            if ocr:
                measured = _ocr_text_height(batch_dir / ocr, height)
                if measured is not None:
                    text_height = min(text_height, measured) if text_height is not None else measured
            text_heights[page.id] = text_height
            kind = None if page.pageType is None else page.pageType.text
            if text_height is None or kind in nontext_types:
                problematic.append(page.id)
                continue
            with pymupdf.open(path) as source:
                display_height = source[0].rect.height
            candidate = (display_height, _downscale_ratio(width, height, text_height,
                                                         min_text_pixels, max_image_dimension))
            candidates.append(candidate)
            if kind == PageType.NORMAL_PAGE.value:
                normal.append(candidate)
        references = normal or candidates
        if references:
            reference = (median(item[0] for item in references), median(item[1] for item in references))
            for page_id in problematic:
                defaults[page_id] = reference
    return defaults


def _render_pages(
    pymupdf,
    document,
    batch_dir: Path,
    pages: list[MetakatPage],
    image_mapping: dict,
    *,
    metakat_io: MetakatIO | None = None,
    text_heights: dict | None = None,
    min_text_pixels: float = 16.,
    max_image_dimension: int = 2400,
    document_defaults: dict | None = None,
    page_height: float | None = None,
) -> dict[UUID, _RenderedPage]:
    rendered: dict[UUID, _RenderedPage] = {}
    for page in pages:
        image_name = image_mapping.get(page.id)
        if not image_name:
            raise ValueError(f"Page {page.id} has no image mapping")
        image_path = batch_dir / image_name
        if not image_path.is_file():
            raise FileNotFoundError(
                f"Mapped image for page {page.id} was not found: "
                f"{image_path}"
            )

        with Image.open(image_path) as image:
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError(
                    f"Page image must contain exactly one frame: {image_path}"
                )
            image_width, image_height = image.size
        if image_width <= 0 or image_height <= 0:
            raise ValueError(f"Page image has invalid dimensions: {image_path}")

        reference = (document_defaults or {}).get(page.id)
        reduced = None
        if page_height is not None:
            target = pymupdf.Rect(0, 0, page_height * image_width / image_height, page_height)
        elif reference:
            target = pymupdf.Rect(0, 0, reference[0] * image_width / image_height, reference[0])
        else:
            target = None
        if metakat_io is not None:
            height = (text_heights or {}).get(page.id)
            ratio = (reference[1] if reference else _downscale_ratio(
                image_width, image_height, height, min_text_pixels, max_image_dimension))
            reduced = _reduced_image(image_path, image_width, image_height, ratio)
        if reduced is not None:
            # The uniform page height, else the scan's own extent (textless pages use their document's
            # reference). Coordinate scales below follow either extent.
            if target is None:
                with pymupdf.open(str(image_path)) as original:
                    rect = original[0].rect
            else:
                rect = target
            pdf_page = document.new_page(width=rect.width, height=rect.height)
            pdf_page.insert_image(pdf_page.rect, stream=reduced, keep_proportion=False)
            rendered[page.id] = _RenderedPage(page, document.page_count - 1,
                                              rect.width / image_width, rect.height / image_height)
            continue

        image_document = pymupdf.open(str(image_path))
        try:
            pdf_bytes = image_document.convert_to_pdf()
        finally:
            image_document.close()
        image_pdf = pymupdf.open("pdf", pdf_bytes)
        try:
            if image_pdf.page_count != 1:
                raise ValueError(
                    f"Page image must convert to one PDF page: {image_path}"
                )
            if target is not None:
                pdf_page = document.new_page(width=target.width, height=target.height)
                pdf_page.show_pdf_page(target, image_pdf, 0)
            else:
                document.insert_pdf(image_pdf)
        finally:
            image_pdf.close()

        pdf_index = document.page_count - 1
        pdf_rect = document[pdf_index].rect
        rendered[page.id] = _RenderedPage(
            page=page,
            pdf_index=pdf_index,
            scale_x=pdf_rect.width / image_width,
            scale_y=pdf_rect.height / image_height,
        )
    return rendered


def _document_page_maps(
    groups: list[LowestDocumentGroup],
    rendered_by_page_id: dict[UUID, _RenderedPage],
) -> dict[UUID, dict[int, _RenderedPage]]:
    result: dict[UUID, dict[int, _RenderedPage]] = {}
    for group in groups:
        page_map: dict[int, _RenderedPage] = {}
        for page in group.pages:
            if page.pageIndex is None:
                continue
            if page.pageIndex in page_map:
                raise ValueError(
                    f"Duplicate pageIndex {page.pageIndex} in "
                    f"{group.container.type} {group.container.id}"
                )
            page_map[page.pageIndex] = rendered_by_page_id[page.id]
        result[group.container.id] = page_map
    return result


def _build_outline(
    metakat_io: MetakatIO,
    groups: list[LowestDocumentGroup],
    page_maps: dict[UUID, dict[int, _RenderedPage]],
    rendered_by_page_id: dict[UUID, _RenderedPage],
) -> tuple[list[list[Any]], dict[UUID, _RenderedPage]]:
    elements_by_id = {element.id: element for element in metakat_io.elements}
    chapters = [
        element
        for element in metakat_io.elements
        if element.type in _INTERNAL_PART_TYPES
    ]
    group_by_container_id = {group.container.id: group for group in groups}
    group_by_chapter_id: dict[UUID, LowestDocumentGroup] = {}
    for chapter in chapters:
        group_by_chapter_id[chapter.id] = _chapter_group(
            chapter,
            elements_by_id,
            group_by_container_id,
        )

    chapter_by_id = {chapter.id: chapter for chapter in chapters}
    children: dict[UUID, list[MetakatChapter]] = {}
    roots: dict[UUID, list[MetakatChapter]] = {
        group.container.id: [] for group in groups
    }
    for chapter in chapters:
        parent = chapter_by_id.get(chapter.parent_id)
        if parent is None:
            roots[group_by_chapter_id[chapter.id].container.id].append(chapter)
        else:
            if (
                group_by_chapter_id[parent.id].container.id
                != group_by_chapter_id[chapter.id].container.id
            ):
                raise ValueError(
                    f"Chapter {chapter.id} has a parent in another document"
                )
            children.setdefault(parent.id, []).append(chapter)

    outline: list[list[Any]] = []
    destinations: dict[UUID, _RenderedPage] = {}
    # The units above each lowest-level document, top first: a periodical's
    # title and volume above an issue, a multipart title above a part.
    ancestors = {group.container.id: _ancestors(group.container, elements_by_id) for group in groups}
    include_document_level = len(groups) > 1 or any(ancestors.values())

    def heading_fallback_destination(
        chapter: MetakatChapter,
        group: LowestDocumentGroup,
        seen: set[UUID],
    ) -> _RenderedPage:
        stack = list(reversed(children.get(chapter.id, [])))
        visited_desc = set(seen)
        while stack:
            desc = stack.pop()
            if desc.id in visited_desc:
                continue
            visited_desc.add(desc.id)
            desc_start = _start_index(desc)
            if desc_start is not None:
                desc_dest = page_maps[group.container.id].get(desc_start)
                if desc_dest is not None:
                    return desc_dest
            stack.extend(reversed(children.get(desc.id, [])))
        if chapter.pageIndexTocPage is not None:
            toc_dest = page_maps[group.container.id].get(chapter.pageIndexTocPage)
            if toc_dest is not None:
                return toc_dest
        return _container_destination(group, rendered_by_page_id)

    def add_chapter(
        chapter: MetakatChapter,
        level: int,
        visiting: set[UUID],
    ) -> None:
        if chapter.id in visiting:
            raise ValueError(f"Chapter hierarchy cycle detected at {chapter.id}")
        visiting.add(chapter.id)
        group = group_by_chapter_id[chapter.id]
        start_index = _start_index(chapter)
        destination = (
            None
            if start_index is None
            else page_maps[group.container.id].get(start_index)
        )
        label = _chapter_label(chapter)
        included = False
        if destination is not None and label is not None:
            outline.append([level, label, destination.pdf_index + 1])
            destinations[chapter.id] = destination
            included = True
        elif start_index is None and _is_heading(chapter) and label is not None:
            fallback = heading_fallback_destination(chapter, group, visiting)
            outline.append([level, label, fallback.pdf_index + 1])
            included = True
        elif start_index is None and label is not None:
            fallback = heading_fallback_destination(chapter, group, visiting)
            outline.append([level, f"[unresolved] {label}", fallback.pdf_index + 1])
            included = True
        elif destination is None:
            logger.warning(
                "Chapter %s pageIndexStart=%s is not present in %s %s; "
                "skipping bookmark",
                chapter.id,
                start_index,
                group.container.type,
                group.container.id,
            )
        elif label is None:
            logger.warning("Chapter %s has no bookmark label; skipping", chapter.id)

        child_level = level + 1 if included else level
        for child in children.get(chapter.id, []):
            add_chapter(child, child_level, visiting)
        visiting.remove(chapter.id)

    # The documents follow in scan order, so the units above them are
    # contiguous runs: each gets its bookmark where its first document starts
    # and nests the documents below it.
    open_chain: list[UUID] = []
    for group in groups:
        chapter_level = 1
        if include_document_level:
            chain = ancestors[group.container.id]
            shared = 0
            while (shared < min(len(chain), len(open_chain))
                   and chain[shared].id == open_chain[shared]):
                shared += 1
            first_page = rendered_by_page_id[min(group.pages, key=lambda page: page.batch_index).id]
            for depth, ancestor in enumerate(chain[shared:], shared + 1):
                outline.append([depth, _element_label(ancestor), first_page.pdf_index + 1])
            open_chain = [ancestor.id for ancestor in chain]
            container_destination = _container_destination(
                group,
                rendered_by_page_id,
            )
            outline.append(
                [
                    len(chain) + 1,
                    _container_label(group),
                    container_destination.pdf_index + 1,
                ]
            )
            chapter_level = len(chain) + 2
        for root in roots[group.container.id]:
            add_chapter(root, chapter_level, set())
    return outline, destinations


def _chapter_group(
    chapter: MetakatChapter,
    elements_by_id: dict[UUID, MetakatElement],
    group_by_container_id: dict[UUID, LowestDocumentGroup],
) -> LowestDocumentGroup:
    visited: set[UUID] = {chapter.id}
    current_id = chapter.parent_id
    while current_id is not None:
        if current_id in visited:
            raise ValueError(f"Chapter hierarchy cycle detected at {current_id}")
        visited.add(current_id)
        group = group_by_container_id.get(current_id)
        if group is not None:
            return group
        current = elements_by_id.get(current_id)
        if current is None:
            break
        current_id = getattr(current, "parent_id", None)
    raise ValueError(
        f"Chapter {chapter.id} does not belong to a lowest-level document"
    )


def _container_destination(
    group: LowestDocumentGroup,
    rendered_by_page_id: dict[UUID, _RenderedPage],
) -> _RenderedPage:
    # The page that represents the unit, else its first page.
    page = next((page for page in group.pages if page.representative), group.pages[0])
    return rendered_by_page_id[page.id]


def _first(values: list[Value] | None) -> Value | None:
    return values[0] if values else None


def _indices(entries: list[tuple[int, UUID]] | None) -> list[int] | None:
    return None if entries is None else [index for index, _ in entries]


def _start_index(chapter: MetakatChapter) -> int | None:
    # The scan index of the chapter's first run. A chapter can have several
    # runs; its bookmark goes to where it starts.
    return chapter.pageIndexStart[0][0] if chapter.pageIndexStart else None


def _value_text(values: list[Value] | None) -> str | None:
    value = _first(values)
    if value is None:
        return None
    text = value.text.strip()
    return text or None


def _ancestors(element: MetakatElement, elements_by_id: dict[UUID, MetakatElement]) -> list[MetakatElement]:
    # The units an element's parent chain passes through, top first.
    chain: list[MetakatElement] = []
    seen: set[UUID] = {element.id}
    current = elements_by_id.get(getattr(element, "parent_id", None))
    while current is not None and current.id not in seen:
        seen.add(current.id)
        chain.append(current)
        current = elements_by_id.get(getattr(current, "parent_id", None))
    return chain[::-1]


def _element_label(element: MetakatElement) -> str:
    """A unit's bookmark: its kind, then what names it - its number, name, date or title."""
    hierarchy = getattr(element, "hierarchy", None)
    hierarchy = getattr(hierarchy, "value", hierarchy)
    if element.type == DocumentType.TITLE.value:
        kind, fields = hierarchy or "title", ("title",)
    elif element.type == DocumentType.VOLUME.value and hierarchy == "periodical":
        kind, fields = "volume", ("partNumber", "dateIssued")
    elif element.type == DocumentType.VOLUME.value and hierarchy == "multipart":
        kind, fields = "part", ("partNumber", "partName", "title")
    elif element.type == DocumentType.VOLUME.value:
        kind, fields = "monograph", ("title",)
    elif element.type in (DocumentType.ISSUE.value, DocumentType.SUPPLEMENT.value):
        kind, fields = element.type, ("partNumber", "dateIssued", "title")
    else:
        kind, fields = element.type, ("partNumber", "title")
    parts = [kind, *(text for field in fields
                     if (text := _value_text(getattr(element, field, None))) is not None)]
    return " | ".join(parts)


def _container_label(group: LowestDocumentGroup) -> str:
    return _element_label(group.container)


def _is_heading(chapter: MetakatChapter) -> bool:
    if chapter.entryKindTocPage is None:
        return False
    try:
        return TocEntryKind(chapter.entryKindTocPage.text) == TocEntryKind.HEADING
    except ValueError:
        return False


def _chapter_label(chapter: MetakatChapter) -> str | None:
    title = (
        _value_text(chapter.titleTocPage)
        or _value_text(chapter.title)
        or _value_text(chapter.reviewedWorkTitleTocPage)
        or _value_text(chapter.reviewedWorkTitle)
        or _value_text(chapter.reviewedWorkCitationTocPage)
        or _value_text(chapter.reviewedWorkCitation)
        or _value_text(chapter.designationTocPage)
        or _value_text(chapter.partNumber)
    )
    parts = (
        _value_text(chapter.partNumberTocPage),
        title,
        _value_text(chapter.pageNumberStartTocPage),
    )
    label = " | ".join(part for part in parts if part is not None)
    if not label:
        return None
    if _is_heading(chapter):
        return f"[heading] {label}"
    return label


def _insert_toc_links(
    pymupdf,
    document,
    metakat_io: MetakatIO,
    groups: list[LowestDocumentGroup],
    page_maps: dict[UUID, dict[int, _RenderedPage]],
    rendered_by_page_id: dict[UUID, _RenderedPage],
    chapter_destinations: dict[UUID, _RenderedPage],
    *,
    corner_slots: dict[UUID, int] | None = None,
) -> None:
    if corner_slots is None:
        corner_slots = defaultdict(int)
    detection_to_bbox = metakat_io.detection_to_bbox or {}
    detection_to_page = metakat_io.detection_to_page_mapping or {}
    chapters = [
        element
        for element in metakat_io.elements
        if element.type in _INTERNAL_PART_TYPES
    ]
    elements_by_id = {element.id: element for element in metakat_io.elements}
    group_by_container_id = {group.container.id: group for group in groups}
    for chapter in chapters:
        destination = chapter_destinations.get(chapter.id)
        subject = (
            "Article metadata"
            if chapter.type == DocumentType.ARTICLE.value
            else "Chapter metadata"
        )
        description = _chapter_annotation_text(
            chapter,
            _chapter_level(chapter, elements_by_id),
        )

        group = _chapter_group(
            chapter,
            elements_by_id,
            group_by_container_id,
        )
        source = (
            None
            if chapter.pageIndexTocPage is None
            else page_maps[group.container.id].get(chapter.pageIndexTocPage)
        )
        evidence = _toc_evidence(
            chapter,
            detection_to_bbox,
            detection_to_page,
            rendered_by_page_id,
        )
        evidence_page_ids = {page_id for page_id, _ in evidence}
        if source is None and len(evidence_page_ids) == 1:
            source = rendered_by_page_id[next(iter(evidence_page_ids))]

        source_rectangle = None
        if source is not None:
            toc_detections = _field_detection_rectangles(
                pymupdf,
                document,
                chapter,
                source,
                _TOC_EVIDENCE_FIELDS,
                detection_to_bbox,
                detection_to_page,
                rendered_by_page_id,
            )
            for rect, lines in toc_detections:
                _add_sticky_note(
                    document[source.pdf_index],
                    _note_point(document[source.pdf_index].rect, rect),
                    "\n".join(lines),
                    subject="TOC detection",
                )
            bboxes = [bbox for page_id, bbox in evidence if page_id == source.page.id]
            if bboxes:
                rectangle = _scaled_union_rectangle(
                    pymupdf,
                    document[source.pdf_index].rect,
                    source,
                    bboxes,
                )
                if rectangle is not None:
                    source_rectangle = rectangle
                    # Always leave the chapter's metadata on the left beside its
                    # TOC entry (not along the right-side page-number column).
                    _add_sticky_note(
                        document[source.pdf_index],
                        _note_point(
                            document[source.pdf_index].rect,
                            source_rectangle,
                            side="left",
                        ),
                        description,
                        subject=subject,
                    )
            if source_rectangle is None:
                # Even without TOC bounding-box geometry, keep the entry's full
                # metadata visible on its TOC page in a corner sticky note.
                slot = corner_slots[source.page.id]
                corner_slots[source.page.id] += 1
                _add_sticky_note(
                    document[source.pdf_index],
                    _corner_note_point(
                        document[source.pdf_index].rect,
                        "top_left",
                        slot,
                    ),
                    description,
                    subject=subject,
                )

        if destination is None:
            continue

        if source is not None and source_rectangle is not None:
            _insert_described_link(
                pymupdf,
                document[source.pdf_index],
                {
                    "kind": pymupdf.LINK_GOTO,
                    "from": source_rectangle,
                    "page": destination.pdf_index,
                },
                description,
            )

        destination_detections = _field_detection_rectangles(
            pymupdf,
            document,
            chapter,
            destination,
            _DESTINATION_EVIDENCE_FIELDS,
            detection_to_bbox,
            detection_to_page,
            rendered_by_page_id,
        )
        destination_title_rectangle = _destination_anchor_rectangle(
            pymupdf,
            document,
            chapter,
            destination,
            detection_to_bbox,
            detection_to_page,
            rendered_by_page_id,
        )
        if destination_title_rectangle is not None and source is not None:
            reverse_link = {
                "kind": pymupdf.LINK_GOTO,
                "from": destination_title_rectangle,
                "page": source.pdf_index,
            }
            if source_rectangle is not None:
                reverse_link["to"] = pymupdf.Point(
                    source_rectangle.x0,
                    source_rectangle.y0,
                )
            _insert_described_link(
                pymupdf,
                document[destination.pdf_index],
                reverse_link,
                description,
            )

        det_subject = (
            "Article detection"
            if chapter.type == DocumentType.ARTICLE.value
            else "Chapter detection"
        )
        for rect, lines in destination_detections:
            _add_sticky_note(
                document[destination.pdf_index],
                _note_point(document[destination.pdf_index].rect, rect),
                "\n".join(lines),
                subject=det_subject,
            )
        slot = corner_slots[destination.page.id]
        corner_slots[destination.page.id] += 1
        _add_sticky_note(
            document[destination.pdf_index],
            _corner_note_point(
                document[destination.pdf_index].rect,
                "top_left",
                slot,
            ),
            description,
            subject=subject,
        )


def _field_detection_rectangles(
    pymupdf,
    document,
    chapter: MetakatChapter,
    target_page: _RenderedPage,
    field_names: tuple[str, ...],
    detection_to_bbox: dict,
    detection_to_page: dict,
    rendered_by_page_id: dict[UUID, _RenderedPage],
) -> list[tuple[Any, list[str]]]:
    """Collect `(rect, [field_lines...])` for every detection of `field_names` on `target_page`,
    grouping lines that share the exact same box (e.g. copied affiliations)."""
    by_box: dict[tuple[float, float, float, float], tuple[Any, list[str]]] = {}
    for field_name in field_names:
        raw = getattr(chapter, field_name, None)
        if not raw:
            continue
        values = raw if isinstance(raw, list) else (raw,)
        for value in values:
            if not isinstance(value, Value):
                continue
            found = _evidence_rectangle(
                pymupdf,
                document,
                value,
                detection_to_bbox,
                detection_to_page,
                rendered_by_page_id,
            )
            if found is None:
                continue
            found_page, rectangle = found
            if found_page.page.id != target_page.page.id:
                continue
            box_key = (
                round(rectangle.x0, 2),
                round(rectangle.y0, 2),
                round(rectangle.x1, 2),
                round(rectangle.y1, 2),
            )
            line = _bibliographic_line(field_name, value)
            if box_key not in by_box:
                by_box[box_key] = (rectangle, [line])
            elif line not in by_box[box_key][1]:
                by_box[box_key][1].append(line)
    return list(by_box.values())


def _destination_anchor_rectangle(
    pymupdf,
    document,
    chapter: MetakatChapter,
    destination: _RenderedPage,
    detection_to_bbox: dict,
    detection_to_page: dict,
    rendered_by_page_id: dict[UUID, _RenderedPage],
):
    preferred = (
        "title",
        "reviewedWorkTitle",
        "reviewedWorkCitation",
        "partNumber",
        "subTitle",
    )
    field_order = (
        *preferred,
        *(name for name in _DESTINATION_EVIDENCE_FIELDS if name not in preferred),
    )
    for field_name in field_order:
        raw = getattr(chapter, field_name, None)
        if not raw:
            continue
        values = raw if isinstance(raw, list) else (raw,)
        for value in values:
            if not isinstance(value, Value):
                continue
            found = _evidence_rectangle(
                pymupdf,
                document,
                value,
                detection_to_bbox,
                detection_to_page,
                rendered_by_page_id,
            )
            if found is None:
                continue
            found_page, rectangle = found
            if found_page.page.id == destination.page.id:
                return rectangle
    return None


def _chapter_level(
    chapter: MetakatChapter,
    elements_by_id: dict[UUID, MetakatElement],
) -> int:
    level = 1
    current = elements_by_id.get(chapter.parent_id)
    while current is not None and current.type in _INTERNAL_PART_TYPES:
        level += 1
        current = elements_by_id.get(current.parent_id)
    return level


def _chapter_annotation_text(
    chapter: MetakatChapter,
    level: int,
) -> str:
    heading = "Article" if chapter.type == DocumentType.ARTICLE.value else "Chapter"
    lines = []
    for field_name in _INTERNAL_PART_ANNOTATION_FIELDS:
        raw = getattr(chapter, field_name, None)
        if raw is None:
            continue
        values = raw if isinstance(raw, list) else [raw]
        for value in values:
            lines.append(_bibliographic_line(field_name, value))
    lines.append(f"level: {level}")
    if chapter.entryKindTocPage is not None:
        lines.append(f"entryKindTocPage: {TocEntryKind(chapter.entryKindTocPage.text).value} "
                     f"{_confidence_suffix(chapter.entryKindTocPage.confidence).strip()}")
    lines.append(f"pageIndexTocPage: {chapter.pageIndexTocPage}")
    lines.append(f"pageIndexStart: {_indices(chapter.pageIndexStart)}")
    lines.append(f"pageIndexEnd: {_indices(chapter.pageIndexEnd)}")
    return "\n".join((heading, *lines))


def _insert_described_link(pymupdf, page, link: dict, description: str) -> None:
    existing_xrefs = {item[0] for item in page.annot_xrefs()}
    page.insert_link(link)
    created_xrefs = [
        item[0]
        for item in page.annot_xrefs()
        if item[0] not in existing_xrefs
    ]
    if len(created_xrefs) != 1:
        raise RuntimeError(
            "Could not identify the newly created PDF link annotation"
        )
    page.parent.xref_set_key(
        created_xrefs[0],
        "Contents",
        pymupdf.get_pdf_str(description),
    )


def _insert_page_metadata_notes(
    pymupdf,
    document,
    metakat_io: MetakatIO,
    groups: list[LowestDocumentGroup],
    rendered_by_page_id: dict[UUID, _RenderedPage],
    *,
    corner_slots: dict[UUID, int] | None = None,
) -> None:
    if corner_slots is None:
        corner_slots = defaultdict(int)
    detection_to_bbox = metakat_io.detection_to_bbox or {}
    detection_to_page = metakat_io.detection_to_page_mapping or {}
    pages = [
        element
        for element in metakat_io.elements
        if element.type == DocumentType.PAGE.value
    ]
    for page in pages:
        rendered = rendered_by_page_id.get(page.id)
        if rendered is None:
            continue
        pdf_page = document[rendered.pdf_index]
        if page.pageNumber is not None:
            page_number_rectangle = _evidence_rectangle(
                pymupdf,
                document,
                page.pageNumber,
                detection_to_bbox,
                detection_to_page,
                rendered_by_page_id,
            )
            if page_number_rectangle is None:
                logger.warning(
                    "Page %s has page-number evidence without usable "
                    "geometry; skipping sticky note",
                    page.id,
                )
                continue
            evidence_page, rectangle = page_number_rectangle
            if evidence_page.page.id != page.id:
                logger.warning(
                    "Page %s page-number evidence belongs to page %s; "
                    "skipping sticky note",
                    page.id,
                    evidence_page.page.id,
                )
                continue
            _add_sticky_note(
                pdf_page,
                _note_point(pdf_page.rect, rectangle),
                _detection_note_text(
                    "pageNumber", page.pageNumber.text, page.pageNumber.confidence
                ),
                subject="Page number",
            )

    elements_by_id = {element.id: element for element in metakat_io.elements}
    biblio_elements = [
        element
        for element in metakat_io.elements
        if element.type in _BIBLIO_ELEMENT_TYPES
    ]
    evidence_by_detection: dict[UUID, list[tuple[str, Value]]] = defaultdict(
        list
    )
    evidence_by_element: dict[UUID, list[tuple[str, Value | ClassifiedValue]]] = {}
    for element in biblio_elements:
        evidence = list(_bibliographic_evidence(element))
        evidence_by_element[element.id] = evidence
        for field_name, value in evidence:
            if isinstance(value, Value):
                evidence_by_detection[value.id].append((field_name, value))

    for detection_id, evidence in evidence_by_detection.items():
        rectangle_result = _detection_rectangle(
            pymupdf,
            document,
            detection_id,
            detection_to_bbox,
            detection_to_page,
            rendered_by_page_id,
        )
        if rectangle_result is None:
            continue
        rendered, rectangle = rectangle_result
        field_name, value = evidence[0]
        pdf_page = document[rendered.pdf_index]
        _add_sticky_note(
            pdf_page,
            _note_point(pdf_page.rect, rectangle),
            _bibliographic_line(field_name, value),
            subject="Bibliographic detection",
        )

    group_by_container_id = {group.container.id: group for group in groups}
    descendant_pages_by_unit: dict[UUID, list[MetakatPage]] = defaultdict(list)
    for group in groups:
        for ancestor in _ancestors(group.container, elements_by_id):
            descendant_pages_by_unit[ancestor.id].extend(group.pages)

    for element in biblio_elements:
        evidence = evidence_by_element.get(element.id, [])
        if not evidence:
            continue
        group = group_by_container_id.get(element.id)
        if group is not None:
            candidate_pages = list(group.pages)
        else:
            candidate_page_ids = {
                detection_to_page.get(value.id) for _, value in evidence
            }
            candidate_pages = [
                page
                for page in pages
                if page.id in candidate_page_ids
            ]
            if not candidate_pages:
                candidate_pages = descendant_pages_by_unit.get(element.id, [])
        if not candidate_pages:
            continue
        title_pages = sorted(
            (
                page
                for page in candidate_pages
                if page.pageType is not None
                and page.pageType.text == PageType.TITLE_PAGE.value
            ),
            key=lambda page: page.batch_index,
        )
        if title_pages:
            target_page = title_pages[0]
        else:
            rep = next((p for p in candidate_pages if p.representative), None)
            target_page = rep or min(candidate_pages, key=lambda page: page.batch_index)
        rendered = rendered_by_page_id.get(target_page.id)
        if rendered is None:
            continue
        pdf_page = document[rendered.pdf_index]
        slot = corner_slots[target_page.id]
        corner_slots[target_page.id] += 1
        lines = tuple(
            dict.fromkeys(
                _bibliographic_line(field_name, item) for field_name, item in evidence
            )
        )
        _add_sticky_note(
            pdf_page,
            _corner_note_point(pdf_page.rect, "top_left", slot),
            f"{element.type.capitalize()} bibliography\n"
            + "\n".join(lines),
            subject="Complete bibliographic information",
        )


def _insert_detection_boxes(
    pymupdf,
    document,
    metakat_io: MetakatIO,
    rendered_by_page_id: dict[UUID, _RenderedPage],
) -> None:
    detection_to_bbox = metakat_io.detection_to_bbox or {}
    detection_to_page = metakat_io.detection_to_page_mapping or {}
    drawn = 0
    for detection_id, bbox in detection_to_bbox.items():
        page_id = detection_to_page.get(detection_id)
        rendered = rendered_by_page_id.get(page_id)
        if rendered is None:
            logger.warning(
                "Detection %s has no resolvable page; skipping bbox overlay",
                detection_id,
            )
            continue
        pdf_page = document[rendered.pdf_index]
        rectangle = _scaled_union_rectangle(
            pymupdf,
            pdf_page.rect,
            rendered,
            [bbox],
        )
        if rectangle is None:
            logger.warning(
                "Detection %s has invalid geometry; skipping bbox overlay",
                detection_id,
            )
            continue
        pdf_page.draw_rect(
            rectangle,
            color=_DETECTION_BOX_COLOR,
            fill=None,
            width=_DETECTION_BOX_LINE_WIDTH,
            stroke_opacity=_DETECTION_BOX_OPACITY,
            overlay=True,
        )
        drawn += 1
    logger.info("Drew %d detection bounding boxes", drawn)


def _bibliographic_evidence(element):
    for field_name in _BIBLIO_FIELD_NAMES:
        raw = getattr(element, field_name, None)
        if raw is None:
            continue
        values = raw if isinstance(raw, list) else (raw,)
        for value in values:
            if isinstance(value, (Value, ClassifiedValue)):
                yield field_name, value


def _confidence_suffix(confidence: Optional[float]) -> str:
    # A value its source gave no confidence for (a catalogue's) shows none.
    return "" if confidence is None else f" ({confidence:.2f})"


def _bibliographic_line(field_name: str, value: Value | ClassifiedValue) -> str:
    text = getattr(value.text, "value", value.text)
    qualifiers: list[str] = []
    if getattr(value, "lang", None):
        qualifiers.append(f"lang={value.lang}")
    if isinstance(value, TitleValue) and value.translated:
        qualifiers.append("translated")
    if isinstance(value, AgentValue) and value.type is not None:
        agent_type = getattr(value.type, "value", value.type)
        qualifiers.append(str(agent_type))
    qualifier_str = f" [{', '.join(qualifiers)}]" if qualifiers else ""
    return f"{field_name}: {text}{qualifier_str}{_confidence_suffix(value.confidence)}"


def _evidence_rectangle(
    pymupdf,
    document,
    evidence,
    detection_to_bbox: dict,
    detection_to_page: dict,
    rendered_by_page_id: dict[UUID, _RenderedPage],
):
    if evidence is None:
        return None
    return _detection_rectangle(
        pymupdf,
        document,
        evidence.id,
        detection_to_bbox,
        detection_to_page,
        rendered_by_page_id,
    )


def _detection_rectangle(
    pymupdf,
    document,
    detection_id: UUID,
    detection_to_bbox: dict,
    detection_to_page: dict,
    rendered_by_page_id: dict[UUID, _RenderedPage],
):
    page_id = detection_to_page.get(detection_id)
    rendered = rendered_by_page_id.get(page_id)
    bbox = detection_to_bbox.get(detection_id)
    if rendered is None or bbox is None:
        return None
    rectangle = _scaled_union_rectangle(
        pymupdf,
        document[rendered.pdf_index].rect,
        rendered,
        [bbox],
    )
    if rectangle is None:
        return None
    return rendered, rectangle


def _detection_note_text(field_name: str, value, confidence: Optional[float]) -> str:
    return f"{field_name}: {value}{_confidence_suffix(confidence)}"


def _add_sticky_note(page, point, content: str, *, subject: str) -> None:
    annotation = page.add_text_annot(point, content, icon="Note")
    annotation.set_info(title="MetaKat", subject=subject)
    annotation.update()


def _note_point(page_rectangle, anchor_rectangle, *, side: str = "right"):
    if side == "left":
        x = min(
            max(anchor_rectangle.x0 - _NOTE_SIZE - 2, page_rectangle.x0 + 2),
            page_rectangle.x1 - _NOTE_SIZE - 2,
        )
    else:
        x = min(
            max(anchor_rectangle.x1 + 2, page_rectangle.x0 + 2),
            page_rectangle.x1 - _NOTE_SIZE - 2,
        )
    y = min(
        max(anchor_rectangle.y0, page_rectangle.y0 + 2),
        page_rectangle.y1 - _NOTE_SIZE - 2,
    )
    return x, y


def _corner_note_point(page_rectangle, corner: str, slot: int = 0):
    y = page_rectangle.y0 + 2
    if corner == "top_right":
        return page_rectangle.x1 - _NOTE_SIZE - 2, y
    if corner == "top_left":
        x = page_rectangle.x0 + 2 + slot * (_NOTE_SIZE + 2)
        return min(x, page_rectangle.x1 - _NOTE_SIZE - 2), y
    raise ValueError(f"Unsupported sticky-note corner: {corner}")


def _toc_evidence(
    chapter: MetakatChapter,
    detection_to_bbox: dict,
    detection_to_page: dict,
    rendered_by_page_id: dict[UUID, _RenderedPage],
) -> list[tuple[UUID, tuple[float, float, float, float]]]:
    # What the TOC entry itself says, which is what the TOC link covers. The
    # unsuffixed title is the chapter's own heading, read on another page.
    result = []
    for field_name in _TOC_EVIDENCE_FIELDS:
        for value in getattr(chapter, field_name, None) or []:
            page_id = detection_to_page.get(value.id)
            bbox = detection_to_bbox.get(value.id)
            if page_id not in rendered_by_page_id or bbox is None:
                logger.warning(
                    "Chapter %s %s detection %s is missing page or geometry",
                    chapter.id,
                    field_name,
                    value.id,
                )
                continue
            result.append((page_id, bbox))
    return result


def _scaled_union_rectangle(
    pymupdf,
    page_rect,
    source: _RenderedPage,
    bboxes: list[tuple[float, float, float, float]],
):
    valid = [
        bbox
        for bbox in bboxes
        if len(bbox) == 4
        and all(math.isfinite(value) for value in bbox)
        and bbox[2] > 0
        and bbox[3] > 0
    ]
    if not valid:
        return None
    x0 = min(bbox[0] for bbox in valid) * source.scale_x
    y0 = min(bbox[1] for bbox in valid) * source.scale_y
    x1 = max(bbox[0] + bbox[2] for bbox in valid) * source.scale_x
    y1 = max(bbox[1] + bbox[3] for bbox in valid) * source.scale_y
    x0 = max(page_rect.x0, min(x0, page_rect.x1))
    y0 = max(page_rect.y0, min(y0, page_rect.y1))
    x1 = max(page_rect.x0, min(x1, page_rect.x1))
    y1 = max(page_rect.y0, min(y1, page_rect.y1))
    if x1 <= x0 or y1 <= y0:
        return None
    return pymupdf.Rect(x0, y0, x1, y1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create an interactive PDF from MetaKat JSON and images"
    )
    parser.add_argument(
        "--batch-dir",
        type=str,
        required=True,
        help="Path to the batch directory processed by process_batch",
    )
    parser.add_argument(
        "--metakat-json",
        type=str,
        required=True,
        help="Path to input Metakat JSON file",
    )
    parser.add_argument(
        "--output-metakat-pdf",
        type=str,
        required=True,
        help="Path to output interactive MetaKat PDF file",
    )
    parser.add_argument('--downscale', action='store_true', help='Reduce embedded images using detected/OCR text sizes')
    parser.add_argument('--min-text-pixels', type=float, default=16., help='Minimum estimated text height after reduction (default: 16)')
    parser.add_argument('--max-image-dimension', type=int, default=2400, help='Soft long-edge target; text readability can exceed it (default: 2400)')
    parser.add_argument('--page-height', type=float, default=DEFAULT_PAGE_HEIGHT,
                        help=f'Height of every page in PDF points (default: {DEFAULT_PAGE_HEIGHT:g}); 0 keeps the size of each scan')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - CREATE METAKAT PDF - %(levelname)s - %(message)s",
    )
    metakat_io = read_metakat_io(args.metakat_json)
    create_interactive_pdf(
        args.batch_dir,
        metakat_io,
        args.output_metakat_pdf,
        downscale=args.downscale,
        min_text_pixels=args.min_text_pixels,
        max_image_dimension=args.max_image_dimension,
        page_height=args.page_height or None,
    )


if __name__ == "__main__":
    main()
