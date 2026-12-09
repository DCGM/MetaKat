"""Read article openings with the trained OCR-and-image chat format."""
import base64
import io
import logging
import math
from dataclasses import replace
from xml.etree import ElementTree

from metakat.chapter.engines.core.article_metadata import ArticleTitleEvidence, objects, reviewed_work_title
from metakat.chapter.engines.core.chapter_extraction.engine_vlm import _text_aligner
from metakat.chapter.engines.core.chapter_page_analysis.models import (
    ChapterPageAnalysisResult, DestinationChapterEvidence,
)
from metakat.chapter.engines.core.chapter_page_analysis.toc_pages import toc_pages_from_page_types
from metakat.common.models import AltoRefs, BoundingBox
from metakat.common.vlm.client import VLMClient, VLMConfig, VLMImage, VLMPrompt, VLMResponseError
from metakat.common.vlm.local_server import LocalModelConfig, serve
from metakat.common.vlm.report import VLMImageSize

logger = logging.getLogger(__name__)

_RESPONSE_SCHEMA = {
    "type": "object",
    "required": ["items"],
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "titleInfo": {"type": "array", "items": {"type": "object"}},
                    "agents": {"type": "array", "items": {"type": "object"}},
                },
            },
        },
    },
}


def read_ocr(alto_path):
    """Use ALTO line order and character-weighted body height as in training."""
    root = ElementTree.parse(alto_path).getroot()
    lines, heights = [], []
    for line in root.findall(".//{*}TextLine"):
        words = [word.get("CONTENT") for word in line.findall("{*}String") if word.get("CONTENT")]
        if not words:
            continue
        lines.append(" ".join(words))
        chars = sum(map(len, words))
        height = float(line.get("HEIGHT") or 0)
        if chars >= 3 and height > 0:
            heights.append((height, chars))
    half = sum(chars for _, chars in heights) / 2
    for height, chars in sorted(heights):
        half -= chars
        if half <= 0:
            return "\n".join(lines), height
    return "\n".join(lines), None


def line24_image(page, body_height):
    from PIL import Image

    with Image.open(page.image_path) as image:
        width, height = image.size
        if body_height and page.alto_dimensions is not None:
            body_height *= height / page.alto_dimensions.height
        scale = min(1.0, max(512 / width, 24 / body_height)) if body_height else 1.0
        tokens = max(1, round(width * scale / 32)) * max(1, round(height * scale / 32))
        if tokens > 2500:
            scale *= math.sqrt(2500 / tokens)
        size = max(1, round(width * scale)), max(1, round(height * scale))
        buffer = io.BytesIO()
        image.convert("RGB").resize(size, Image.Resampling.LANCZOS).save(buffer, format="JPEG", quality=95)
    data = base64.b64encode(buffer.getvalue()).decode("ascii")
    return VLMImage(f"data:image/jpeg;base64,{data}", VLMImageSize(original=(width, height), sent=size))


class ChapterPageAnalysisEngineVLLM:
    """Select TOC scans by page type and propose article openings through local vLLM."""

    def __init__(self, config, *, client=None):
        self.name = config["name"]
        self.local = LocalModelConfig.from_config(config["local"], "Article destination local config")
        self.vlm_config = VLMConfig(
            api_url="http://127.0.0.1", model=self.local.served_model_name, api_key="local",
            response_format="raw", max_tokens=2048, max_attempts=1, temperature=0,
        )
        self.client = client

    def process(self, pages):
        return ChapterPageAnalysisResult(
            toc_pages_from_page_types(pages), (), propose_destinations=self.propose,
        )

    def propose(self, pages):
        proposals, reports = [], []
        if not pages:
            return (), ()
        with serve(self.local) as api_url:
            client = VLMClient(replace(self.vlm_config, api_url=api_url), self.client, local=True)
            for page in pages:
                ocr, body = read_ocr(page.alto_path)
                image = line24_image(page, body)
                try:
                    reply = client.request(
                        [VLMPrompt("user", ocr)], [image], _RESPONSE_SCHEMA, request_id=page.page_key,
                    )
                except VLMResponseError as error:
                    logger.warning("Skipping malformed article proposals on %s: %s", page.page_key, error)
                    if error.report is not None:
                        reports.append(error.report.for_engine(self.name, (), [page.page_key]))
                    continue
                reports.append(reply.report.for_engine(self.name, (), [page.page_key]))
                proposals.extend(self._proposals(page, reply.data["items"]))
        logger.info("Article destination stage proposed %d opening(s) from %d scans", len(proposals), len(pages))
        return tuple(proposals), tuple(reports)

    @staticmethod
    def _proposals(page, items):
        from text_geometry_aligner import ALTOReader

        titles = []
        for item in items:
            for index, info in enumerate(objects(item.get("titleInfo"))):
                title = info.get("title") or info.get("subTitle")
                if isinstance(title, str) and title.strip():
                    titles.append((title.strip(), index, item, info.get("lang")))
                    break
            else:
                if item.get("genre") == "review":
                    title, lang = reviewed_work_title(item)
                    if title:
                        titles.append((title, None, item, lang))
        if not titles:
            return ()
        alto = ALTOReader().read(str(page.alto_path))
        aligned = _text_aligner(reorder_columns=False).align_pages(
            [alto], {"titles": [title for title, _, _, _ in titles]},
        )
        regions = {region.json_text_path[-1]: region for region in aligned.pages[0].regions
                   if region.json_text_path and region.alto_geometry is not None}
        proposals = []
        for ordinal, (title, index, item, lang) in enumerate(titles):
            region = regions.get(ordinal)
            geometry = None if region is None else region.alto_geometry
            bbox = None
            if geometry is not None:
                sx = sy = 1.0
                if page.image_dimensions is not None and page.alto_dimensions is not None:
                    sx = page.image_dimensions.width / page.alto_dimensions.width
                    sy = page.image_dimensions.height / page.alto_dimensions.height
                bbox = BoundingBox(geometry.x * sx, geometry.y * sy, geometry.width * sx, geometry.height * sy)
            proposals.append(DestinationChapterEvidence(ArticleTitleEvidence(
                title, 0.9, bbox, page.page_key,
                alto=AltoRefs.from_words(None if region is None else region.words),
                lang=lang if isinstance(lang, str) else None,
                item=item, title_index=index,
            )))
        return proposals
