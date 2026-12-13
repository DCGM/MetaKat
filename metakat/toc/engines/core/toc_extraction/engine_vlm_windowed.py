"""Local windowed TOC extraction with fine-tuned Qwen3.5 line24 + OCR models over vLLM.

Both book and article TOC checkpoints use the same ALTO-based reading-region
windowing, line24 image resizing, visual target/page-seam markers, rolling
previous-TOC context, and JSON response envelope (`{"entries": [...]}`).
Each window's `tocPage` index is mapped back to the source TOC scan, all
windows are assembled in reading order, and entries are grounded in ALTO and
converted to `TocBase` using the same helper as `TocExtractionEngineVLMPrompts`.
"""
from __future__ import annotations

import base64
import dataclasses
import io
import logging
from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any

from metakat.common.vlm.client import (
    VLMClient,
    VLMConfig,
    VLMImage,
    VLMPrompt,
    VLMResponseError,
    parse_vlm_confidence,
)
from metakat.toc.engines.core.pipeline_utils import toc_page_to_image
from metakat.common.vlm.local_server import serve
from metakat.common.vlm.report import VLMCallReport, VLMImageSize
from metakat.common.vlm.image_preprocessing import body_text_height
from metakat.engine_config import require_config_mapping, require_known_keys
from metakat.toc.engines.core.models import TocBase, TocPageInput
from metakat.toc.engines.core.toc_extraction.engine_vlm_prompts import (
    DEFAULT_CONFIDENCE,
    entries_to_toc_base,
    slice_entry_confidences,
)
from metakat.toc.engines.core.toc_extraction.vlm_windowed.windowing import (
    DEFAULT_MAX_LINES,
    GUTTER_WIDTH,
    SEAM_TILE_SIZE,
    advance,
    fit_marked_window,
    page_seams,
    prompt,
    read_alto,
    reading_regions,
    render_window,
    restore_source_pages,
    scan_window_size,
    split_window,
    stitch_window,
    window_plan,
)

logger = logging.getLogger(__name__)

_CONFIG_KEYS = {"name", "vlm", "confidence", "max_lines"}
_TRUNCATION_REASONS = ("length", "max_output_tokens")

_RESPONSE_SCHEMA = {
    "type": "object",
    "required": ["entries"],
    "properties": {
        "entries": {
            "type": "array",
            "items": {"type": "object"},
        },
    },
}


def _encode_window_image(rendered, original_size: tuple[int, int]) -> VLMImage:
    buffer = io.BytesIO()
    rendered.save(buffer, format="JPEG", quality=93)
    data = base64.b64encode(buffer.getvalue()).decode("ascii")
    return VLMImage(
        f"data:image/jpeg;base64,{data}",
        VLMImageSize(original=original_size, sent=rendered.size),
    )


def _map_window_entries(
    raw_entries: Sequence[Mapping[str, Any]],
    page_indices: Sequence[int],
    default_scan_index: int,
    request_id: str,
) -> list[dict[str, Any]]:
    try:
        return restore_source_pages(raw_entries, page_indices)
    except ValueError:
        mapped: list[dict[str, Any]] = []
        for entry in raw_entries:
            index = entry.get("tocPage")
            if type(index) is int and 0 <= index < len(page_indices):
                mapped.append({**entry, "tocPage": page_indices[index]})
            else:
                logger.warning(
                    "Invalid tocPage %r in window %s (expected 0..%d); assigning scan %d",
                    index,
                    request_id,
                    len(page_indices) - 1,
                    default_scan_index,
                )
                mapped.append({**entry, "tocPage": default_scan_index})
        return mapped


class TocExtractionEngineVLMWindowed:
    """Read book or article TOC hierarchies with a locally served windowed Qwen3.5 VLM."""

    # The settings this engine accepts; the pipeline rejects any other before it runs.
    CONFIG_KEYS = frozenset(_CONFIG_KEYS)

    def __init__(self, config: Mapping[str, Any], *, client: Any = None):
        self.config = require_config_mapping(config, "TOC extraction config")
        require_known_keys(self.config, _CONFIG_KEYS, "TOC extraction config")

        self.name = self.config.get("name") or "toc_extraction_engine_vlm_windowed"

        vlm_overrides = self.config.get("vlm")
        if not isinstance(vlm_overrides, Mapping) or vlm_overrides.get("vllm_server") is None:
            raise ValueError("TOC extraction local vLLM config requires vlm.vllm_server")
        vlm = {
            "response_format": "json",
            "max_tokens": None,
            "max_attempts": 1,
            "temperature": 0,
            **vlm_overrides,
        }
        self.vlm_config = VLMConfig.from_config(vlm, "TOC extraction vlm config")
        self.local = self.vlm_config.vllm_server
        self._client = client

        self.confidence = parse_vlm_confidence(self.config, "TOC extraction")

        self.max_lines = self.config.get("max_lines", DEFAULT_MAX_LINES)
        if isinstance(self.max_lines, bool) or not isinstance(self.max_lines, int) or self.max_lines <= 0:
            raise ValueError("TOC extraction max_lines must be a positive integer")

    def process(self, toc_pages: Sequence[TocPageInput]) -> TocBase:
        from PIL import Image
        from text_geometry_aligner import ALTOReader

        pages = tuple(sorted(toc_pages, key=lambda page: page.position))
        if not pages:
            logger.info("TOC extraction received no selected TOC pages")
            return TocBase(())

        keys = [page.page_key for page in pages]
        logger.info("Extracting TOC hierarchy from %d page(s) with local windowed vLLM: pages=%s", len(pages), keys)
        alto_pages = [ALTOReader().read(str(page.alto_path)) for page in pages]

        all_entries: list[dict[str, Any]] = []
        all_confidences: list[dict[tuple[str | int, ...], float]] = []
        reports: list[VLMCallReport] = []
        headings: list[dict[str, Any]] = []
        recent: list[dict[str, Any]] = []

        previous_regions: list = []
        previous_dimensions: tuple[float, float] = (0.0, 0.0)
        previous_image = None
        previous_page_key = ""

        try:
            with serve(self.local) as api_url:
                client = VLMClient(
                    dataclasses.replace(self.vlm_config, api_url=api_url),
                    self._client,
                    local=True,
                    require_complete=True,
                )
                for scan_index, page in enumerate(pages):
                    width, height, lines = read_alto(page.alto_path)
                    _, regions = reading_regions(width, height, lines)
                    windows = window_plan(regions, max_lines=self.max_lines)
                    if not windows:
                        if previous_image is not None:
                            previous_image.close()
                            previous_image = None
                        previous_regions = []
                        previous_dimensions = (0.0, 0.0)
                        previous_page_key = ""
                        continue

                    with Image.open(page.image_path) as opened:
                        image = opened.convert("RGB")
                    body = body_text_height(page.alto_path, image.size)

                    try:
                        pending: deque[tuple[dict[str, Any], str, bool]] = deque(
                            (
                                window,
                                f"w{win_index}",
                                win_index == 0 and bool(previous_regions) and previous_image is not None,
                            )
                            for win_index, window in enumerate(windows)
                        )
                        while pending:
                            base_window, label, stitch_with_previous = pending.popleft()
                            size = scan_window_size(base_window["crop"], body, (width, height), image.size)
                            earlier = None
                            page_indices = [scan_index]
                            window = dict(base_window)
                            if stitch_with_previous and previous_regions and previous_image is not None:
                                window = stitch_window(
                                    window,
                                    size,
                                    previous_page_key,
                                    previous_dimensions,
                                    previous_regions,
                                    previous_image_size=previous_image.size,
                                )
                                earlier = previous_image
                                page_indices = [scan_index - 1, scan_index]

                            window, size = fit_marked_window(window, size)
                            rendered = render_window(image, window, width, height, size, earlier)
                            window["content_width"] = rendered.width - GUTTER_WIDTH
                            window["content_height"] = rendered.height - len(page_seams(window)) * SEAM_TILE_SIZE
                            vlm_image = _encode_window_image(rendered, image.size)
                            user_prompt = prompt(window, headings, recent)
                            request_id = f"{page.page_key}:{label}"
                            report_keys = [keys[idx] for idx in page_indices]

                            try:
                                reply = client.request(
                                    [VLMPrompt("user", user_prompt)],
                                    [vlm_image],
                                    _RESPONSE_SCHEMA,
                                    request_id=request_id,
                                )
                            except VLMResponseError as error:
                                if error.report is not None:
                                    reports.append(error.report.for_engine(self.name, (), report_keys))
                                if error.reason in _TRUNCATION_REASONS:
                                    halves = split_window(base_window, regions)
                                    if halves is not None:
                                        top_half, bottom_half = halves
                                        logger.warning(
                                            "TOC window %s truncated (%s); splitting %d lines into %d + %d",
                                            request_id,
                                            error.reason,
                                            len(base_window["lines"]),
                                            len(top_half["lines"]),
                                            len(bottom_half["lines"]),
                                        )
                                        pending.appendleft((bottom_half, f"{label}b", False))
                                        pending.appendleft((top_half, f"{label}a", stitch_with_previous))
                                        continue
                                logger.warning("Skipping malformed TOC window %s: %s", request_id, error)
                                continue

                            reports.append(reply.report.for_engine(self.name, (), report_keys))
                            raw_list = reply.data.get("entries") or ()
                            raw_entries = [
                                entry for entry in raw_list if isinstance(entry, Mapping)
                            ]
                            if raw_entries:
                                advance(headings, recent, raw_entries)
                                all_entries.extend(
                                    _map_window_entries(raw_entries, page_indices, scan_index, request_id)
                                )
                                all_confidences.extend(slice_entry_confidences(raw_list, reply.confidences))
                    finally:
                        if previous_image is not None:
                            previous_image.close()
                        previous_image = image
                        previous_regions = regions
                        previous_dimensions = (width, height)
                        previous_page_key = page.page_key
        finally:
            if previous_image is not None:
                previous_image.close()

        return entries_to_toc_base(
            all_entries, alto_pages, keys, self.confidence, reports=reports,
            entry_confidences=all_confidences,
            to_image=[toc_page_to_image(page, alto_page) for page, alto_page in zip(pages, alto_pages)],
        )
