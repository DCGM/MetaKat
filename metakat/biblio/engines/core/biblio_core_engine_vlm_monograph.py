"""Monograph biblio core engine using a local fine-tuned Qwen3.5 VLM.

Unlike `biblio_core_engine_vlm_prompts_monograph` (which sends a system prompt,
user prompt, and multi-page spans to a general VLM), this engine drives a
task-specific fine-tuned local model served via vLLM in its exact training
format:

- one page per request, with a single `user` message carrying the page's ALTO
  OCR text (`alto_text`) and its `line24`-scaled image (`body_text_height` +
  `line_height_target_size` with `target_line_px=24.0`, `min_width=512`,
  `max_image_tokens=2500`, no upscaling);
- no system prompt;
- sparse structured JSON parsed with `page_from_reply()` and aligned back to
  that page's ALTO words via `_text_aligner()`;
- multi-page spans are read page by page and merged with `merge_span()`.
"""
from __future__ import annotations

import base64
import io
import logging
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Optional

from metakat.biblio.engines.core.biblio_core_engine import BiblioCoreEngine
from metakat.biblio.engines.core.biblio_core_engine_vlm_prompts import (
    DEFAULT_CONFIDENCE,
    _alignable,
    _text_aligner,
    alto_text,
)
from metakat.biblio.engines.core.biblio_core_engine_vlm_prompts_monograph import (
    BiblioCoreEngineVLMPromptsMonograph,
    page_from_reply,
)
from metakat.biblio.engines.core.models import (
    BiblioCoreResult,
    BiblioPage,
    BiblioSpan,
    BiblioSpanResult,
    merge_span,
)
from metakat.common.models import AltoRefs, DetectionEvidence
from metakat.common.vlm import (
    VLMCallReport,
    VLMClient,
    VLMConfig,
    VLMImage,
    VLMPrompt,
    VLMResponseError,
)
from metakat.common.vlm.image_preprocessing import (
    DEFAULT_LINE_HEIGHT_PX,
    body_text_height,
    line_height_target_size,
)
from metakat.common.vlm.local_server import serve
from metakat.common.vlm.report import VLMImageSize
from metakat.common.page_geometry import AltoToImage, alto_page_dimensions
from metakat.common.vlm.word_regions import words_region
from metakat.engine_config import require_known_keys

logger = logging.getLogger(__name__)

_CONFIG_KEYS = {"name", "vlm", "confidence"}
_RESPONSE_SCHEMA = {"type": "object"}
_LABEL_KEYS = BiblioCoreEngineVLMPromptsMonograph.LABEL_KEYS


def line24_page_image(page: BiblioPage) -> VLMImage:
    """Resize a page scan to 24 px body text line height as in training."""
    from PIL import Image

    with Image.open(page.image) as image:
        width, height = image.size
        body_height = body_text_height(page.alto, (width, height)) if page.alto is not None else None
        size = line_height_target_size(
            (width, height),
            body_height,
            target_line_px=DEFAULT_LINE_HEIGHT_PX,
            allow_upscale_min_width=False,
        )
        rgb = image.convert("RGB")
        if size != (width, height):
            rgb = rgb.resize(size, Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        rgb.save(buffer, format="JPEG", quality=95)
    data = base64.b64encode(buffer.getvalue()).decode("ascii")
    return VLMImage(f"data:image/jpeg;base64,{data}", VLMImageSize(original=(width, height), sent=size))


class BiblioCoreEngineVLMMonograph(BiblioCoreEngine):
    """Read monograph title pages with a local fine-tuned Qwen3.5 VLM."""

    # The settings this engine accepts; the pipeline rejects any other before it runs.
    CONFIG_KEYS = frozenset(_CONFIG_KEYS)

    def __init__(self, config: Mapping[str, Any], *, client: Any = None):
        super().__init__(config=config)
        require_known_keys(self.config, _CONFIG_KEYS, "Biblio core config")

        vlm_overrides = self.config.get("vlm")
        if not isinstance(vlm_overrides, Mapping) or vlm_overrides.get("vllm_server") is None:
            raise ValueError("Biblio VLM monograph local config requires vlm.vllm_server")
        vlm = {
            "response_format": "json",
            "max_tokens": None,
            "max_attempts": 1,
            "temperature": 0,
            **vlm_overrides,
        }
        self.vlm_config = VLMConfig.from_config(vlm, "Biblio core vlm config")
        self.local = self.vlm_config.vllm_server
        self._client = client

        self.confidence = self.config.get("confidence", DEFAULT_CONFIDENCE)
        if (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (int, float))
            or not 0 <= self.confidence <= 1
        ):
            raise ValueError("Biblio core confidence must be a number from 0 to 1")

        self.aligner = _text_aligner()
        logger.info(
            "Biblio core VLM (monograph): local model %s, response format %s",
            self.local.model_dir,
            self.vlm_config.response_format,
        )

    def process(self, spans: Sequence[BiblioSpan]) -> BiblioCoreResult:
        keys = [page.page_key for span in spans for page in span]
        if len(set(keys)) != len(keys):
            raise ValueError("Biblio core got a page key in more than one place")
        spans = list(spans)
        if not any(spans):
            return BiblioCoreResult(spans=tuple(None for _ in spans))

        results: list[Optional[BiblioSpanResult]] = []
        reports: list[VLMCallReport] = []
        with serve(self.local) as api_url:
            client = VLMClient(
                replace(self.vlm_config, api_url=api_url),
                self._client,
                local=True,
                require_complete=True,
            )
            for span in spans:
                if not span:
                    results.append(None)
                    continue
                page_results: list[BiblioSpanResult] = []
                for page in span:
                    page_result, report = self.read_page(client, page)
                    if report is not None:
                        reports.append(report)
                    if page_result is not None:
                        page_results.append(page_result)
                if len(span) == 1:
                    results.append(page_results[0] if page_results else None)
                else:
                    results.append(
                        merge_span([page.page_key for page in span], page_results)
                        if page_results
                        else None
                    )

        logger.info(
            "Biblio core read bibliographic information on %d of %d span(s)",
            sum(result is not None for result in results),
            len(spans),
        )
        return BiblioCoreResult(spans=tuple(results), reports=tuple(reports))

    def read_page(
        self,
        client: VLMClient,
        page: BiblioPage,
    ) -> tuple[Optional[BiblioSpanResult], Optional[VLMCallReport]]:
        """Read one title page, returning its BiblioSpanResult (or None) and call report."""
        from text_geometry_aligner import ALTOReader

        alto_page = ALTOReader().read(page.alto) if page.alto is not None else None
        if alto_page is None:
            logger.warning("Page %s has no ALTO: its values will have no box", page.page_key)
        ocr = "" if alto_page is None else alto_text(alto_page.words)
        image = line24_page_image(page)

        try:
            answer = client.request(
                [VLMPrompt("user", ocr)],
                [image],
                _RESPONSE_SCHEMA,
                request_id=page.page_key,
            )
        except VLMResponseError as error:
            logger.error("Biblio core skips page %s: %s", page.page_key, error)
            return None, self._report(error.report, page.page_key)

        reply = answer.data
        report = self._report(answer.report, page.page_key)
        located = self._locate(alto_page, reply)
        # The words' boxes are in ALTO coordinates; MetaKat gives boxes in image pixels.
        to_image = AltoToImage.for_page(image.original_dimensions, alto_page_dimensions(alto_page))

        def evidence(path: tuple, text: Optional[str]) -> Optional[DetectionEvidence]:
            if text is None or not text.strip():
                return None
            region = located.get(path)
            geometry = None if region is None else region.alto_geometry
            return DetectionEvidence(
                text=text.strip(),
                confidence=self.confidence,
                bbox=None if geometry is None else to_image.box(geometry),
                page_key=page.page_key,
                alto=AltoRefs() if region is None else AltoRefs.from_words(region.words),
            )

        result = page_from_reply(reply, evidence, [page.page_key])
        logger.info("Page %s: located %d value(s) in the ALTO", page.page_key, len(located))
        return result, report

    def _report(self, report: Optional[VLMCallReport], page_key: str) -> Optional[VLMCallReport]:
        return None if report is None else report.for_engine(self.name, (), [page_key])

    def _locate(self, alto_page: Any, reply: Any) -> dict[tuple, Any]:
        if alto_page is None:
            return {}
        document = self.aligner.align_pages([alto_page], _alignable(reply, _LABEL_KEYS))
        return {
            tuple(region.json_text_path): words_region(
                [word for word in region.words if word.page_index == region.page_index]
            )
            for region in document.pages[0].regions
            if region.json_text_path is not None and region.alto_geometry is not None
        }
