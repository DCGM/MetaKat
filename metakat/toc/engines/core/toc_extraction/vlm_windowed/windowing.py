"""Plan reading-order image windows from a TOC scan's ALTO for local Qwen3.5 TOC models.

Matches the ALTO-based windowing, line24 sizing, visual target-region/page-seam
markers, rolling context, and prompt contract used during training.
"""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any, Mapping, Sequence

from metakat.common.vlm.image_preprocessing import (
    DEFAULT_LINE_HEIGHT_MAX_IMAGE_TOKENS,
    DEFAULT_LINE_HEIGHT_MIN_PIXELS,
    DEFAULT_LINE_HEIGHT_PX,
    DEFAULT_VISUAL_PATCH_SIZE,
    image_tokens,
    line_height_target_size,
)

PATCH = DEFAULT_VISUAL_PATCH_SIZE
DEFAULT_MAX_LINES = 32
DEFAULT_MIN_PIXELS = DEFAULT_LINE_HEIGHT_MIN_PIXELS
DEFAULT_MAX_IMAGE_TOKENS = DEFAULT_LINE_HEIGHT_MAX_IMAGE_TOKENS

GUTTER_WIDTH = 12
SEAM_TILE_SIZE = 12
MARKER_LEGEND = "The solid stripe in the left margin marks where entries may start. "
SEAM_LEGEND = "The horizontal checker stripe separates two pages. "
PAGE_INSTRUCTION = (
    "For every entry and heading, include tocPage, the zero-based index of the page "
    "where its first printed line starts. "
)


def _box(element: ET.Element) -> tuple[float, float, float, float]:
    x, y, w, h = (float(element.get(key) or 0.0) for key in ("HPOS", "VPOS", "WIDTH", "HEIGHT"))
    return x, y, x + w, y + h


@dataclass(frozen=True)
class Line:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str

    @property
    def y(self) -> float:
        return (self.y0 + self.y1) / 2


def read_alto(path: str | Path) -> tuple[float, float, list[Line]]:
    """Read page dimensions and word-sorted text lines from an ALTO XML file."""
    page = ET.parse(path).find(".//{*}Page")
    if page is None:
        return 0.0, 0.0, []
    lines: list[Line] = []
    for element in page.iterfind(".//{*}TextLine"):
        words = [word for word in element.findall("./{*}String") if word.get("CONTENT")]
        if words:
            boxes = [_box(word) for word in words]
            text = " ".join(
                word.get("CONTENT", "")
                for word in sorted(words, key=lambda w: float(w.get("HPOS") or 0.0))
            )
            lines.append(
                Line(
                    min(b[0] for b in boxes),
                    min(b[1] for b in boxes),
                    max(b[2] for b in boxes),
                    max(b[3] for b in boxes),
                    text,
                )
            )
    return float(page.get("WIDTH") or 0.0), float(page.get("HEIGHT") or 0.0), lines


def _quantile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[round(fraction * (len(ordered) - 1))]


def gutters(lines: Sequence[Line], width: float, left: float = 0.0, right: float | None = None) -> list[float]:
    """Split where two text columns have persistent, horizontally separate bodies."""
    right = width if right is None else right
    body = [line for line in lines if sum(c.isalpha() for c in line.text) >= 5]
    if len(body) < 14:
        return []
    choices = []
    for i in range(1, 100):
        cut = left + (right - left) * i / 100
        if min(cut - left, right - cut) < 0.16 * width:
            continue
        a = [line for line in body if line.x1 <= cut]
        b = [line for line in body if line.x0 >= cut]
        if min(len(a), len(b)) < 7 or len(body) - len(a) - len(b) > max(2, 0.08 * len(body)):
            continue
        gap_left = _quantile([line.x1 for line in a], 0.93)
        gap_right = _quantile([line.x0 for line in b], 0.07)
        if gap_right - gap_left < 0.009 * width:
            continue
        ay = _quantile([line.y for line in a], 0.05), _quantile([line.y for line in a], 0.95)
        by = _quantile([line.y for line in b], 0.05), _quantile([line.y for line in b], 0.95)
        if min(ay[1], by[1]) - max(ay[0], by[0]) < 0.55 * min(ay[1] - ay[0], by[1] - by[0]):
            continue
        choices.append((len(a) + len(b), gap_right - gap_left, -abs(cut - (gap_left + gap_right) / 2), cut))
    if not choices:
        return []
    cut = max(choices)[-1]
    return (
        gutters([line for line in lines if line.x1 <= cut], width, left, cut)
        + [cut]
        + gutters([line for line in lines if line.x0 >= cut], width, cut, right)
    )


def field_gutters(cuts: Sequence[float], lines: Sequence[Line], width: float) -> list[float]:
    """Keep narrow page-reference and uppercase author fields with their entries."""
    cuts = list(cuts)
    index = 0
    while cuts and index <= len(cuts):
        edges = [0.0, *cuts, width]
        left, right = edges[index : index + 2]
        side = [line for line in lines if left <= (line.x0 + line.x1) / 2 < right]
        if len(side) >= 7:
            numeric = [
                line for line in side
                if any(c.isdigit() for c in line.text) and sum(c.isalpha() for c in line.text) < 3
            ]
            names = [
                line for line in side
                if (line.text.isupper() and re.search(r"\b[^\W\d_]\.(?:[, ]|$)", line.text))
                or (len(line.text.split()) <= 5 and re.match(r"^\w\.\s", line.text))
            ]
            if len(numeric) > 0.55 * len(side) and median(line.x1 - line.x0 for line in side) < 0.10 * width:
                cuts.pop(index - 1 if index else 0)
                index = max(0, index - 1)
                continue
            if index < len(cuts) and len(names) > 0.65 * len(side):
                titles = [
                    line for line in lines
                    if right <= (line.x0 + line.x1) / 2 < edges[index + 2]
                    and not line.text.isupper()
                    and sum(c.isalpha() for c in line.text) >= 8
                ]
                paired = sum(
                    any(
                        abs(line.y - title.y) <= 0.55 * max(line.y1 - line.y0, title.y1 - title.y0)
                        for title in titles
                    )
                    for line in names
                )
                if paired >= 0.60 * len(names):
                    cuts.pop(index)
                    continue
        index += 1
    return cuts


def reading_regions(
    width: float,
    height: float,
    lines: Sequence[Line],
) -> tuple[list[float], list[tuple[tuple[float, float, float, float], list[Line]]]]:
    """Partition page lines into reading-order regions, splitting on column gutters and spanning headings."""
    if not lines or width <= 0 or height <= 0:
        return [], []
    cuts = field_gutters(gutters(lines, width), lines, width)
    if not cuts:
        return cuts, [((0.0, 0.0, width, height), list(lines))]
    line_height = median(line.y1 - line.y0 for line in lines)
    dividers = [
        line for line in lines
        if any(line.x0 < cut < line.x1 for cut in cuts)
        and sum(c.isalpha() for c in line.text) >= 5
        and (abs((line.x0 + line.x1) / 2 - width / 2) < 0.07 * width or line.x1 - line.x0 > 0.60 * width)
        and not any(other is not line and abs(other.y - line.y) < 0.65 * line_height for other in lines)
    ]
    dividers.sort(key=lambda line: line.y)
    bands = []
    top = 0.0
    remaining = list(lines)
    for line in dividers:
        edge0 = max(top, line.y0)
        edge1 = max(edge0, line.y1)
        if edge1 <= top:
            continue
        above = [item for item in remaining if item.y < edge0]
        if above:
            bands.append((top, edge0, above, cuts))
        middle = [item for item in remaining if edge0 <= item.y < edge1]
        bands.append((top if not above else edge0, edge1, middle, []))
        remaining = [item for item in remaining if item.y >= edge1]
        top = edge1
    if remaining:
        bands.append((top, height, remaining, cuts))
    elif bands:
        top, _, band, band_cuts = bands[-1]
        bands[-1] = (top, height, band, band_cuts)
    regions = []
    for top, bottom, band, band_cuts in bands:
        edges = [0.0, *band_cuts, width]
        for x0, x1 in zip(edges, edges[1:]):
            selected = [item for item in band if x0 <= (item.x0 + item.x1) / 2 < x1]
            if selected:
                regions.append(((x0, top, x1, bottom), selected))
    return cuts, regions


def region_rows(
    region: tuple[tuple[float, float, float, float], Sequence[Line]],
) -> tuple[list[float], list[str]]:
    """Group lines in one region into horizontal rows and return row y-edges and row texts."""
    (_, top, _, bottom), lines = region
    rows: list[list[Line]] = []
    for line in sorted(lines, key=lambda item: (item.y, item.x0)):
        if rows and abs(line.y - rows[-1][0].y) <= 0.45 * min(
            line.y1 - line.y0,
            rows[-1][0].y1 - rows[-1][0].y0,
        ):
            rows[-1].append(line)
        else:
            rows.append([line])
    centers = [median(item.y for item in row) for row in rows]
    edges = [top, *((a + b) / 2 for a, b in zip(centers, centers[1:])), bottom]
    texts = [" ".join(item.text for item in sorted(row, key=lambda item: item.x0)) for row in rows]
    return edges, texts


def _make_window(
    region_id: int,
    x0: float,
    x1: float,
    edges: Sequence[float],
    texts: Sequence[str],
    start: int,
    end: int,
) -> dict[str, Any]:
    first, last = max(0, start - 2), min(len(texts), end + 2)
    return {
        "region": region_id,
        "crop": [x0, edges[first], x1, edges[last]],
        "core": [x0, edges[start], x1, edges[end]],
        "before": list(texts[first:start]),
        "lines": list(texts[start:end]),
        "after": list(texts[end:last]),
        "row_start": start,
        "row_end": end,
    }


def window_plan(
    regions: Sequence[tuple[tuple[float, float, float, float], Sequence[Line]]],
    *,
    max_lines: int = DEFAULT_MAX_LINES,
) -> list[dict[str, Any]]:
    """Cover each reading region once with deterministic inference windows and +/-2 context rows."""
    windows: list[dict[str, Any]] = []
    for region_id, region in enumerate(regions):
        x0, _, x1, _ = region[0]
        edges, texts = region_rows(region)
        start = 0
        while start < len(texts):
            end = min(start + max_lines, len(texts))
            if len(texts) - end == 1 and end - start > 2:
                end -= 1
            while end - start > 1 and sum(len(s) for s in texts[start:end]) > 2200:
                end -= 1
            windows.append(_make_window(region_id, x0, x1, edges, texts, start, end))
            start = end
    return windows


def split_window(
    window: Mapping[str, Any],
    regions: Sequence[tuple[tuple[float, float, float, float], Sequence[Line]]],
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Split a window vertically at the midpoint of its target rows, or return None if unsplittable."""
    region_id = window.get("region")
    start = window.get("row_start")
    end = window.get("row_end")
    if (
        not isinstance(region_id, int)
        or not isinstance(start, int)
        or not isinstance(end, int)
        or not 0 <= region_id < len(regions)
        or end - start < 2
    ):
        return None
    x0, _, x1, _ = regions[region_id][0]
    edges, texts = region_rows(regions[region_id])
    if not (0 <= start < end <= len(texts)):
        return None
    mid = (start + end) // 2
    return (
        _make_window(region_id, x0, x1, edges, texts, start, mid),
        _make_window(region_id, x0, x1, edges, texts, mid, end),
    )


def line24_target_size(
    size: tuple[float, float],
    body: float | None,
    *,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_image_tokens: int = DEFAULT_MAX_IMAGE_TOKENS,
) -> tuple[int, int]:
    """Compute the line24 target (width, height) matching Qwen3.5 TOC training."""
    return line_height_target_size(
        size,
        body,
        target_line_px=DEFAULT_LINE_HEIGHT_PX,
        min_pixels=min_pixels,
        max_image_tokens=max_image_tokens,
        patch_size=PATCH,
    )


def compact(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def marked_size(width: int, height: int, seams: int = 0) -> tuple[int, int]:
    return width + GUTTER_WIDTH, height + seams * SEAM_TILE_SIZE


def page_seams(window: Mapping[str, Any]) -> list[float]:
    _, top, _, bottom = window["crop"]
    return sorted({y for y in window.get("page_seams", ()) if top < y < bottom})


def resized_row(y: float, crop: Sequence[float], height: int) -> int:
    span = crop[3] - crop[1]
    if span <= 0:
        return 0
    return max(0, min(height, round((y - crop[1]) * height / span)))


def view_instructions(window: Mapping[str, Any], content_height: int | None = None) -> str:
    seams = page_seams(window)
    if not seams:
        return MARKER_LEGEND + PAGE_INSTRUCTION + "Use tocPage 0 for this view. "
    if content_height is None:
        content_height = window["content_height"]
    height = content_height + len(seams) * SEAM_TILE_SIZE
    positions = [
        round(
            1000
            * (resized_row(y, window["crop"], content_height) + (index + 0.5) * SEAM_TILE_SIZE)
            / height
        )
        for index, y in enumerate(seams)
    ]
    return (
        MARKER_LEGEND
        + PAGE_INSTRUCTION
        + SEAM_LEGEND
        + "Use tocPage 0 above the stripe or 1 below it. "
        + "".join(f"Page border in the image (coordinates out of 1000): y {y}. " for y in positions)
    )


def target_region_text(
    window: Mapping[str, Any],
    content_width: int,
    content_height: int | None = None,
) -> str:
    crop, core = window["crop"], window["core"]
    seams = page_seams(window)
    if seams:
        if content_height is None:
            content_height = window["content_height"]
        height = content_height + len(seams) * SEAM_TILE_SIZE
        top = round(
            1000
            * (resized_row(core[1], crop, content_height) + sum(y <= core[1] for y in seams) * SEAM_TILE_SIZE)
            / height
        )
        bottom = round(
            1000
            * (resized_row(core[3], crop, content_height) + sum(y < core[3] for y in seams) * SEAM_TILE_SIZE)
            / height
        )
    else:
        span_y = crop[3] - crop[1]
        if span_y <= 0:
            top = bottom = 0
        else:
            top, bottom = (round(1000 * (y - crop[1]) / span_y) for y in (core[1], core[3]))
    width, _ = marked_size(content_width, 1)
    span_x = crop[2] - crop[0]
    if span_x <= 0:
        left = right = round(1000 * GUTTER_WIDTH / width)
    else:
        left, right = (
            round(1000 * (GUTTER_WIDTH + (x - crop[0]) * content_width / span_x) / width)
            for x in (core[0], core[2])
        )
    return f"Target region in the image (coordinates out of 1000): left {left}, top {top}, right {right}, bottom {bottom}."


def prompt(
    window: Mapping[str, Any],
    headings: Sequence[Mapping[str, Any]],
    recent: Sequence[Mapping[str, Any]],
    *,
    content_width: int | None = None,
) -> str:
    if content_width is None:
        content_width = window["content_width"]
    return (
        "Extract TOC headings and entries whose first printed line starts in the target region. "
        "Return JSON with an entries array in reading order. Include visible continuations "
        "below the target region for entries starting inside it. Ignore neighboring columns. "
        + view_instructions(window)
        + target_region_text(window, content_width)
        + "\n"
        f'Previous TOC context: {compact({"headings": list(headings), "recentItems": list(recent[-2:])})}\n'
        f'OCR above: {" ".join(window["before"])}\n'
        "Target OCR:\n"
        + "\n".join(window["lines"])
        + f'\nOCR below: {" ".join(window["after"])}'
    )


def advance(
    headings: list[dict[str, Any]],
    recent: list[dict[str, Any]],
    entries: Sequence[Mapping[str, Any]],
) -> None:
    """Update active headings and the last two non-heading entries after a window."""
    for raw in entries:
        if not isinstance(raw, Mapping):
            continue
        entry = {key: value for key, value in raw.items() if key != "tocPage"}
        level = entry.get("level")
        if not isinstance(level, int) or isinstance(level, bool):
            level = 1
        headings[:] = [
            heading
            for heading in headings
            if isinstance(heading.get("level"), int)
            and not isinstance(heading.get("level"), bool)
            and heading["level"] < level
        ]
        if entry.get("kind") == "heading":
            headings.append(entry)
        else:
            recent.append(entry)
    del recent[:-2]


def stitch_window(
    window: Mapping[str, Any],
    size: tuple[int, int],
    source: str,
    dimensions: tuple[float, float],
    previous_regions: Sequence[tuple[tuple[float, float, float, float], Sequence[Line]]],
    target_rows: int = 0,
    *,
    previous_image_size: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Prepend the previous scan's last two rows in reading order."""
    width, height = size
    parts: list[tuple[list[float], int, int]] = []
    context: list[str] = []
    target_text: list[str] = []
    target_height = 0
    image_size = previous_image_size or tuple(max(1, round(d)) for d in dimensions)
    for region in reversed(previous_regions):
        (left, _, right, _), _ = region
        edges, texts = region_rows(region)
        end = len(texts)
        start = end - (target_rows if not parts else 0)
        first = max(0, start - (2 - len(context)))
        box = [left, edges[first], right, edges[end]]
        x0, y0, x1, y1 = crop_bounds(box, dimensions, image_size)
        part_width = min(width, x1 - x0)
        part_height = max(1, round((y1 - y0) * part_width / (x1 - x0)))
        if target_rows and not parts:
            target_text = texts[start:end]
            denom = max(1e-6, edges[end] - edges[first])
            target_height = round(part_height * (edges[end] - edges[start]) / denom)
        context[:0] = texts[first:start]
        parts.insert(0, (box, part_width, part_height))
        if len(context) == 2:
            break
    previous_height = sum(part_height for _, _, part_height in parts)
    x0, y0, x1, y1 = window["crop"]
    left, top, right, bottom = window["core"]
    span_x = max(1e-6, x1 - x0)
    span_y = max(1e-6, y1 - y0)
    core_top = previous_height - target_height
    if not target_rows:
        core_top = previous_height + round(height * (top - y0) / span_y)
    return {
        **window,
        "crop": [0, 0, width, previous_height + height],
        "core": [
            width * (left - x0) / span_x,
            core_top,
            width * (right - x0) / span_x,
            previous_height + round(height * (bottom - y0) / span_y),
        ],
        "before": context + list(window["before"]),
        "lines": target_text + list(window["lines"]),
        "page_seams": [previous_height],
        "content_width": width,
        "content_height": previous_height + height,
        "previous_source": source,
        "previous_parts": parts,
        "previous_dimensions": dimensions,
        "current_crop": list(window["crop"]),
    }


def restore_source_pages(
    entries: Sequence[Mapping[str, Any]],
    page_indices: Sequence[int],
) -> list[dict[str, Any]]:
    """Map window-local tocPage values to their document TOC scan indices."""
    result: list[dict[str, Any]] = []
    for entry in entries:
        index = entry.get("tocPage")
        if type(index) is not int or not 0 <= index < len(page_indices):
            raise ValueError(f"Invalid tocPage {index!r} for {len(page_indices)} page(s)")
        result.append({**entry, "tocPage": page_indices[index]})
    return result


def crop_bounds(crop, page_size, image_size):
    """Map ALTO coordinates to a nonempty crop in scan pixels."""
    width, height = page_size
    iw, ih = image_size
    x0, y0, x1, y1 = crop
    left = max(0, min(iw - 1, round(x0 * iw / width))) if width > 0 else 0
    top = max(0, min(ih - 1, round(y0 * ih / height))) if height > 0 else 0
    right = max(left + 1, min(iw, round(x1 * iw / width))) if width > 0 else iw
    bottom = max(top + 1, min(ih, round(y1 * ih / height))) if height > 0 else ih
    return left, top, right, bottom


def scan_window_size(crop, body, page_size, image_size):
    """Size the actual scan crop using body text height in scan pixels."""
    left, top, right, bottom = crop_bounds(crop, page_size, image_size)
    return line24_target_size((right - left, bottom - top), body)


def crop_image(image, crop: Sequence[float], width: float, height: float, size: tuple[int, int] | None = None):
    from PIL import Image

    cropped = image.crop(crop_bounds(crop, (width, height), image.size))
    if size is None or size == cropped.size:
        return cropped
    return cropped.resize(size, Image.Resampling.LANCZOS)


def mark_window(image, window: Mapping[str, Any]):
    """Mark target rows with a 12px left stripe and page seams with a 12px checker band."""
    from PIL import Image, ImageDraw

    crop = window["crop"]
    _, top, _, bottom = window["core"]
    width, height = image.size
    seams = page_seams(window)
    canvas = Image.new("RGB", marked_size(width, height, len(seams)), "white")
    draw = ImageDraw.Draw(canvas)

    previous_row = 0
    offset = 0
    for seam in seams:
        row = resized_row(seam, crop, height)
        canvas.paste(image.crop((0, previous_row, width, row)), (GUTTER_WIDTH, previous_row + offset))
        for x in range(GUTTER_WIDTH, canvas.width, 2 * SEAM_TILE_SIZE):
            draw.rectangle(
                (x, row + offset, min(x + SEAM_TILE_SIZE, canvas.width) - 1, row + offset + SEAM_TILE_SIZE - 1),
                fill="black",
            )
        previous_row = row
        offset += SEAM_TILE_SIZE
    canvas.paste(image.crop((0, previous_row, width, height)), (GUTTER_WIDTH, previous_row + offset))
    start = resized_row(top, crop, height) + sum(y <= top for y in seams) * SEAM_TILE_SIZE
    stop = resized_row(bottom, crop, height) + sum(y < bottom for y in seams) * SEAM_TILE_SIZE
    if start < stop:
        draw.rectangle((0, start, GUTTER_WIDTH - 1, stop - 1), fill="black")
    return canvas


def fit_marked_window(window, size):
    """Fit the entire view, including its fixed-width gutter and seams."""
    parts = window.get("previous_parts", ())
    seams = page_seams(window)

    def dimensions(scale):
        width, height = (max(1, round(length * scale)) for length in size)
        strips = [
            (box, max(1, round(part_width * scale)), max(1, round(part_height * scale)))
            for box, part_width, part_height in parts
        ]
        return width, height, strips

    def fits(scale):
        width, height, strips = dimensions(scale)
        height += sum(part[2] for part in strips)
        return image_tokens(*marked_size(width, height, len(seams))) <= DEFAULT_MAX_IMAGE_TOKENS

    if fits(1):
        return window, size
    low, high = 0.0, 1.0
    for _ in range(32):
        midpoint = (low + high) / 2
        if fits(midpoint):
            low = midpoint
        else:
            high = midpoint
    width, height, strips = dimensions(low)
    if not strips:
        return window, (width, height)

    (old_seam,) = seams
    seam = sum(part[2] for part in strips)
    old_width, old_height = window["content_width"], window["content_height"]
    left, top, right, bottom = window["core"]

    def map_row(row):
        if row < old_seam:
            return seam + (row - old_seam) * strips[-1][2] / parts[-1][2]
        return seam + (row - old_seam) * height / (old_height - old_seam)

    return dict(
        window, crop=[0, 0, width, seam + height],
        core=[left * width / old_width, map_row(top), right * width / old_width, map_row(bottom)],
        page_seams=[seam], content_width=width, content_height=seam + height, previous_parts=strips,
    ), (width, height)


def render_window(
    image,
    window: Mapping[str, Any],
    width: float,
    height: float,
    size: tuple[int, int] | None = None,
    previous_image=None,
):
    """Render one window (single-page or stitched) with its visual reading markers."""
    if "previous_parts" not in window:
        return mark_window(crop_image(image, window["crop"], width, height, size), window)

    from PIL import Image

    (seam,) = window["page_seams"]
    content_width, content_height = window["content_width"], window["content_height"]
    current = crop_image(image, window["current_crop"], width, height, (content_width, content_height - seam))
    canvas = Image.new("RGB", (content_width, content_height), "white")
    top = 0
    for part_box, part_width, part_height in window["previous_parts"]:
        previous = crop_image(previous_image, part_box, *window["previous_dimensions"], (part_width, part_height))
        canvas.paste(previous, (0, top))
        top += part_height
    canvas.paste(current, (0, seam))
    return mark_window(canvas, window)
