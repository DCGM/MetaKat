"""Read article openings with the trained OCR-and-image chat format."""
import base64
import contextlib
import io
import logging
from collections.abc import Mapping
from dataclasses import replace
from xml.etree import ElementTree

from metakat.toc.engines.core.article_metadata import objects, strings
from metakat.toc.engines.core.models import (
    DestinationEntry,
    TocAgent,
    TocReviewedWork,
    TocTitleVersion,
)
from metakat.toc.engines.core.toc_extraction.engine_vlm_prompts import _text_aligner
from metakat.toc.engines.core.toc_destination.models import TocDestinationResult
from metakat.common.models import AgentRole, AltoRefs, DetectionEvidence
from metakat.common.vlm.client import VLMClient, VLMConfig, VLMImage, VLMPrompt, VLMResponseError
from metakat.common.vlm.image_preprocessing import (
    DEFAULT_LINE_HEIGHT_PX,
    line_height_target_size,
    weighted_median_line_height,
)
from metakat.common.vlm.local_server import serve
from metakat.common.vlm.report import VLMImageSize
from metakat.toc.engines.core.pipeline_utils import toc_page_to_image
from metakat.engine_config import require_config_mapping, require_known_keys
from metakat.schemas.base_objects import ArticleGenre, ClassifiedValue, NameType

logger = logging.getLogger(__name__)

_CONFIG_KEYS = {"name", "vlm"}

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


def _forced_response_schema(min_items: int = 1) -> dict:
    """Schema for forced pass-2 extraction requiring at least `min_items` non-empty openings."""
    min_items = max(1, int(min_items))
    title_item = {
        "type": "object",
        "additionalProperties": True,
        "required": ["titleInfo"],
        "properties": {
            "titleInfo": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "additionalProperties": True,
                    "anyOf": [
                        {
                            "required": ["title"],
                            "properties": {"title": {"type": "string", "minLength": 1}},
                        },
                        {
                            "required": ["subTitle"],
                            "properties": {"subTitle": {"type": "string", "minLength": 1}},
                        },
                    ],
                },
            },
            "agents": {"type": "array", "items": {"type": "object"}},
        },
    }
    review_item = {
        "type": "object",
        "additionalProperties": True,
        "required": ["genre", "reviewedWorks"],
        "properties": {
            "genre": {"const": "review"},
            "reviewedWorks": {
                "type": "array",
                "minItems": 1,
                "items": {"type": "object", "additionalProperties": True},
            },
            "agents": {"type": "array", "items": {"type": "object"}},
        },
    }
    return {
        "type": "object",
        "required": ["items"],
        "properties": {
            "items": {
                "type": "array",
                "minItems": min_items,
                "items": {
                    "anyOf": [title_item, review_item],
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
    return "\n".join(lines), weighted_median_line_height(heights)


def line24_image(page, body_height):
    from PIL import Image

    with Image.open(page.image_path) as image:
        width, height = image.size
        if body_height and page.alto_dimensions is not None:
            body_height *= height / page.alto_dimensions.height
        size = line_height_target_size(
            (width, height),
            body_height,
            target_line_px=DEFAULT_LINE_HEIGHT_PX,
            allow_upscale_min_width=False,
        )
        buffer = io.BytesIO()
        image.convert("RGB").resize(size, Image.Resampling.LANCZOS).save(buffer, format="JPEG", quality=95)
    data = base64.b64encode(buffer.getvalue()).decode("ascii")
    return VLMImage(f"data:image/jpeg;base64,{data}", VLMImageSize(original=(width, height), sent=size))


class TocDestinationEngineVLMArticleOpening:
    """Propose article openings from non-TOC pages through local vLLM."""

    # The settings this engine accepts; the pipeline rejects any other before it runs.
    CONFIG_KEYS = frozenset(_CONFIG_KEYS)

    def __init__(self, config, *, client=None):
        self.config = require_config_mapping(config, "Article destination config")
        require_known_keys(self.config, _CONFIG_KEYS, "Article destination config")

        self.name = self.config.get("name") or "toc_destination_engine_vlm_article_opening"

        vlm_overrides = self.config.get("vlm")
        if not isinstance(vlm_overrides, Mapping) or vlm_overrides.get("vllm_server") is None:
            raise ValueError("Article destination local vLLM config requires vlm.vllm_server")
        vlm = {
            "response_format": "json",
            "max_tokens": None,
            "max_attempts": 1,
            "temperature": 0,
            **vlm_overrides,
        }
        self.vlm_config = VLMConfig.from_config(vlm, "Article destination vlm config")
        self.local = self.vlm_config.vllm_server
        self.client = client
        self._active_api_url: str | None = None

    @contextlib.contextmanager
    def session(self):
        """Keep the local vLLM server alive across pass-1 and pass-2 calls."""
        if self._active_api_url is not None:
            yield self._active_api_url
            return
        with serve(self.local) as api_url:
            self._active_api_url = api_url
            try:
                yield api_url
            finally:
                self._active_api_url = None

    @contextlib.contextmanager
    def _api_url(self):
        if self._active_api_url is not None:
            yield self._active_api_url
            return
        with serve(self.local) as api_url:
            yield api_url

    def process(
        self,
        pages,
        *,
        min_items_by_page: Mapping[str, int] | None = None,
    ) -> TocDestinationResult:
        proposals, reports = [], []
        if not pages:
            return TocDestinationResult(entries=())
        forced = min_items_by_page is not None
        with self._api_url() as api_url:
            vlm_config = (
                replace(self.vlm_config, api_url=api_url, response_format="schema")
                if forced
                else replace(self.vlm_config, api_url=api_url)
            )
            client = VLMClient(
                vlm_config,
                self.client,
                local=True,
                require_complete=True,
            )
            for page in pages:
                if forced:
                    min_items = max(1, int(min_items_by_page.get(page.page_key, 1)))
                    schema = _forced_response_schema(min_items)
                    request_id = f"{page.page_key}:min{min_items}"
                else:
                    schema = _RESPONSE_SCHEMA
                    request_id = page.page_key
                ocr, body = read_ocr(page.alto_path)
                image = line24_image(page, body)
                try:
                    reply = client.request(
                        [VLMPrompt("user", ocr)],
                        [image],
                        schema,
                        request_id=request_id,
                    )
                except VLMResponseError as error:
                    logger.warning(
                        "Skipping malformed %sarticle proposals on %s: %s",
                        "forced " if forced else "",
                        page.page_key,
                        error,
                    )
                    if error.report is not None:
                        reports.append(error.report.for_engine(self.name, (), [page.page_key]))
                    continue
                reports.append(reply.report.for_engine(self.name, (), [page.page_key]))
                proposals.extend(self._proposals(page, reply.data["items"]))
        logger.info(
            "Article destination %s proposed %d opening(s) from %d scan(s)",
            "forced pass" if forced else "stage",
            len(proposals),
            len(pages),
        )
        return TocDestinationResult(
            entries=tuple(proposals),
            reports=tuple(reports),
        )

    @staticmethod
    def _proposals(page, items):
        from text_geometry_aligner import ALTOReader

        def clean_text(value):
            if isinstance(value, bool) or not isinstance(value, (str, int)):
                return None
            text = str(value).strip()
            return text or None

        def make_ev(text, *, lang=None, bbox=None, alto=None):
            cleaned = clean_text(text)
            if cleaned is None:
                return None
            return DetectionEvidence(
                cleaned,
                0.9,
                bbox,
                page.page_key,
                alto=AltoRefs() if alto is None else alto,
                lang=lang if isinstance(lang, str) else None,
            )

        candidates = []
        for item in items:
            title_infos = objects(item.get("titleInfo"))
            main_index = next(
                (i for i, info in enumerate(title_infos) if clean_text(info.get("title") or info.get("subTitle"))),
                None,
            )
            if main_index is not None:
                info = title_infos[main_index]
                anchor_text = clean_text(info.get("title") or info.get("subTitle"))
                candidates.append(("title", anchor_text, main_index, item))
                continue
            works = objects(item.get("reviewedWorks"))
            if item.get("genre") == "review" and works:
                anchor_text = None
                for work in works:
                    for info in objects(work.get("titleInfo")):
                        anchor_text = clean_text(info.get("title"))
                        if anchor_text:
                            subtitle = clean_text(info.get("subTitle"))
                            if subtitle:
                                anchor_text = f"{anchor_text}: {subtitle}"
                            break
                    if anchor_text:
                        break
                    anchor_text = clean_text(work.get("citation"))
                    if anchor_text:
                        break
                if anchor_text:
                    candidates.append(("review", anchor_text, None, item))

        if not candidates:
            return ()

        alto = ALTOReader().read(str(page.alto_path))
        # The words' boxes are in ALTO coordinates; MetaKat gives boxes in image pixels.
        to_image = toc_page_to_image(page, alto)
        aligned = _text_aligner(reorder_columns=False).align_pages(
            [alto], {"titles": [anchor_text for _, anchor_text, _, _ in candidates]},
        )
        regions = {region.json_text_path[-1]: region for region in aligned.pages[0].regions
                   if region.json_text_path and region.alto_geometry is not None}

        proposals = []
        for ordinal, (anchor_kind, anchor_text, main_index, item) in enumerate(candidates):
            region = regions.get(ordinal)
            geometry = None if region is None else region.alto_geometry
            bbox = None if geometry is None else to_image.box(geometry)
            anchor_alto = AltoRefs.from_words(None if region is None else region.words)

            title_infos = objects(item.get("titleInfo"))
            title_ev = subtitle_ev = part_number_ev = None
            parallel_titles = []
            if main_index is not None:
                main_info = title_infos[main_index]
                main_lang = main_info.get("lang")
                if clean_text(main_info.get("title")):
                    title_ev = make_ev(main_info.get("title"), lang=main_lang, bbox=bbox, alto=anchor_alto)
                    subtitle_ev = make_ev(main_info.get("subTitle"), lang=main_lang)
                else:
                    title_ev = make_ev(main_info.get("subTitle"), lang=main_lang, bbox=bbox, alto=anchor_alto)
                part_number_ev = make_ev(main_info.get("partNumber"), lang=main_lang)
                for index, info in enumerate(title_infos):
                    if index == main_index:
                        continue
                    lang = info.get("lang")
                    version = TocTitleVersion(
                        title=make_ev(info.get("title"), lang=lang),
                        subtitle=make_ev(info.get("subTitle"), lang=lang),
                        part_number=make_ev(info.get("partNumber"), lang=lang),
                    )
                    if version != TocTitleVersion():
                        parallel_titles.append(version)

            agents = []
            for agent in objects(item.get("agents")):
                name_ev = make_ev(agent.get("name"))
                if name_ev is None:
                    continue
                role_raw = agent.get("role")
                role = (
                    AgentRole(role_raw)
                    if isinstance(role_raw, str) and role_raw in AgentRole._value2member_map_
                    else AgentRole.OTHER
                )
                type_raw = agent.get("type")
                name_type = (
                    NameType(type_raw)
                    if isinstance(type_raw, str) and type_raw in NameType._value2member_map_
                    else None
                )
                agents.append(TocAgent(
                    role=role,
                    name=name_ev,
                    type=name_type,
                    affiliations=tuple(ev for value in strings(agent.get("affiliation")) if (ev := make_ev(value))),
                    terms_of_address=tuple(
                        ev for value in strings(agent.get("termsOfAddress")) if (ev := make_ev(value))
                    ),
                    emails=tuple(ev for value in strings(agent.get("email")) if (ev := make_ev(value))),
                ))

            reviewed_works = []
            used_review_anchor = False
            for work in objects(item.get("reviewedWorks")):
                work_infos = objects(work.get("titleInfo"))
                work_info = work_infos[0] if work_infos else {}
                work_lang = work_info.get("lang")
                work_title_text = clean_text(work_info.get("title"))
                work_sub_text = clean_text(work_info.get("subTitle"))
                attach_title_bbox = anchor_kind == "review" and not used_review_anchor and work_title_text is not None
                attach_citation_bbox = (
                    anchor_kind == "review" and not used_review_anchor and not attach_title_bbox
                    and clean_text(work.get("citation")) is not None
                )
                if attach_title_bbox or attach_citation_bbox:
                    used_review_anchor = True

                work_agents = []
                for person in objects(work.get("agents")):
                    person_name = make_ev(person.get("name"))
                    if person_name is None:
                        continue
                    role_raw = person.get("role")
                    role = (
                        AgentRole(role_raw)
                        if isinstance(role_raw, str) and role_raw in AgentRole._value2member_map_
                        else AgentRole.OTHER
                    )
                    type_raw = person.get("type")
                    name_type = (
                        NameType(type_raw)
                        if isinstance(type_raw, str) and type_raw in NameType._value2member_map_
                        else None
                    )
                    work_agents.append(TocAgent(role=role, name=person_name, type=name_type))

                publication = work.get("publication")
                imprint_text = None
                if isinstance(publication, dict):
                    imprint_text = ", ".join(
                        str(publication[key]).strip()
                        for key in ("placeTerm", "publisher", "dateIssued")
                        if clean_text(publication.get(key))
                    ) or None

                built_work = TocReviewedWork(
                    title=make_ev(
                        work_title_text,
                        lang=work_lang,
                        bbox=bbox if attach_title_bbox else None,
                        alto=anchor_alto if attach_title_bbox else None,
                    ),
                    subtitle=make_ev(work_sub_text, lang=work_lang),
                    agents=tuple(work_agents),
                    citation=make_ev(
                        work.get("citation"),
                        bbox=bbox if attach_citation_bbox else None,
                        alto=anchor_alto if attach_citation_bbox else None,
                    ),
                    imprint=make_ev(imprint_text),
                    etal=make_ev(work.get("etal")),
                )
                if built_work != TocReviewedWork():
                    reviewed_works.append(built_work)

            genre_raw = item.get("genre")
            article_genre = (
                ClassifiedValue(text=ArticleGenre(genre_raw), confidence=0.9)
                if isinstance(genre_raw, str) and genre_raw in ArticleGenre._value2member_map_
                else None
            )
            languages = tuple(ClassifiedValue(text=lang, confidence=0.9) for lang in strings(item.get("language")))
            abstracts = tuple(
                ev for abstract in objects(item.get("abstracts"))
                if (ev := make_ev(abstract.get("text"), lang=abstract.get("lang")))
            )
            keywords = tuple(
                ev
                for kw_group in objects(item.get("keywords"))
                for word in strings(kw_group.get("values"))
                if (ev := make_ev(word, lang=kw_group.get("lang")))
            )

            proposals.append(DestinationEntry(
                title=title_ev,
                page_key=page.page_key,
                subtitle=subtitle_ev,
                parallel_titles=tuple(parallel_titles),
                part_number=part_number_ev,
                agents=tuple(agents),
                author_cipher=make_ev(item.get("authorCipher")),
                reviewed_works=tuple(reviewed_works),
                article_genre=article_genre,
                date_issued=make_ev(item.get("dateIssued")),
                language=languages,
                abstracts=abstracts,
                keywords=keywords,
            ))
        return proposals
