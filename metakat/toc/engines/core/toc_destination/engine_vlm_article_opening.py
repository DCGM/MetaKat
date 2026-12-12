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
from metakat.toc.engines.core.toc_destination.models import TocDestinationResult
from metakat.common.models import AgentRole, AltoRefs, DetectionEvidence
from metakat.common.vlm.client import (
    DEFAULT_VLM_CONFIDENCE,
    VLMClient,
    VLMConfig,
    VLMImage,
    VLMPrompt,
    VLMResponseError,
    parse_vlm_confidence,
)
from metakat.common.vlm.image_preprocessing import (
    DEFAULT_LINE_HEIGHT_PX,
    line_height_target_size,
    weighted_median_line_height,
)
from metakat.common.vlm.local_server import serve
from metakat.common.vlm.logprobs import mean_confidence
from metakat.common.vlm.report import VLMImageSize
from metakat.toc.engines.core.pipeline_utils import toc_page_to_image
from metakat.engine_config import require_config_mapping, require_known_keys
from metakat.schemas.base_objects import ArticleGenre, ClassifiedValue, NameType

logger = logging.getLogger(__name__)

_CONFIG_KEYS = {"name", "vlm", "confidence"}

_ALIGNMENT_TIME_LIMIT_SECONDS = 5.0

# Values that may be printed once and repeated across agents within one article
# (e.g. a shared affiliation/institution or an author in multiple roles).
_COPIED_PATHS = (
    "items[i].agents[*].name",
    "items[i].agents[*].termsOfAddress[*]",
    "items[i].agents[*].affiliation[*]",
    "items[i].agents[*].email[*]",
    "items[i].reviewedWorks[w].agents[*].name",
)

_SKIP_KEYS = ("lang", "role", "type", "genre", "language")

# Values printed inside the words of a composite field of the same article
# (e.g. reviewed-work fields inside an unparsed citation, or an inline author).
_INSIDE_PATHS = {
    "items[i].agents[*].name": ["items[i].titleInfo[*].title", "items[i].titleInfo[*].subTitle"],
    "items[i].reviewedWorks[w].titleInfo[*].title": "items[i].reviewedWorks[w].citation",
    "items[i].reviewedWorks[w].titleInfo[*].subTitle": "items[i].reviewedWorks[w].citation",
    "items[i].reviewedWorks[w].agents[*].name": "items[i].reviewedWorks[w].citation",
    "items[i].reviewedWorks[w].publication.placeTerm": "items[i].reviewedWorks[w].citation",
    "items[i].reviewedWorks[w].publication.publisher": "items[i].reviewedWorks[w].citation",
    "items[i].reviewedWorks[w].publication.dateIssued": "items[i].reviewedWorks[w].citation",
}


def _article_opening_text_aligner():
    from text_geometry_aligner import CPSATCandidateSelector, TextAligner
    from text_geometry_aligner.normalization import TextNormalizationPipeline
    from text_geometry_aligner.text_matching.candidate_generators import (
        AnchoredFuzzyTextCandidateGenerator,
        CompositeCandidateGenerator,
        ExactTextCandidateGenerator,
        FuzzyCandidateConfig,
    )

    return TextAligner(
        candidate_generator=CompositeCandidateGenerator((
            ExactTextCandidateGenerator(),
            AnchoredFuzzyTextCandidateGenerator(FuzzyCandidateConfig()),
        )),
        candidate_selector=CPSATCandidateSelector(
            time_limit_seconds=_ALIGNMENT_TIME_LIMIT_SECONDS,
            require_optimal=False,
        ),
        normalizer=TextNormalizationPipeline.from_optional_names(["lowercase", "strip-punctuation"]),
        min_similarity=0.5,
        skip_keys=_SKIP_KEYS,
        copy_identical_paths=_COPIED_PATHS,
        inside_paths=_INSIDE_PATHS,
        prefer_sibling_proximity=True,
    )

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
    """Schema for forced extraction requiring at least `min_items` non-empty openings.

    Leaves item properties unconstrained (except `minProperties: 1`) so xgrammar
    does not override the model's trained JSON key ordering.
    """
    return {
        "type": "object",
        "required": ["items"],
        "properties": {
            "items": {
                "type": "array",
                "minItems": max(1, int(min_items)),
                "items": {
                    "type": "object",
                    "minProperties": 1,
                    "additionalProperties": True,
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
        self.confidence = parse_vlm_confidence(self.config, "Article destination")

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
        """Keep the local vLLM server alive across repeated destination passes."""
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
        forced_pages = {
            page_key: int(min_items)
            for page_key, min_items in (min_items_by_page or {}).items()
            if int(min_items) >= 1
        }
        forced_count = 0
        with self._api_url() as api_url:
            normal_client = VLMClient(
                replace(self.vlm_config, api_url=api_url),
                self.client,
                local=True,
                require_complete=True,
            )
            forced_client = (
                VLMClient(
                    replace(self.vlm_config, api_url=api_url, response_format="schema"),
                    self.client,
                    local=True,
                    require_complete=True,
                )
                if forced_pages
                else None
            )
            for page in pages:
                min_items = forced_pages.get(page.page_key)
                if min_items is not None:
                    forced_count += 1
                    client = forced_client
                    schema = _forced_response_schema(min_items)
                    request_id = f"{page.page_key}:min{min_items}"
                else:
                    client = normal_client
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
                        "forced " if min_items is not None else "",
                        page.page_key,
                        error,
                    )
                    if error.report is not None:
                        reports.append(error.report.for_engine(self.name, (), [page.page_key]))
                    continue
                reports.append(reply.report.for_engine(self.name, (), [page.page_key]))
                proposals.extend(
                    self._proposals(
                        page,
                        reply.data["items"],
                        confidences=reply.confidences,
                        default_confidence=self.confidence,
                    )
                )
        logger.info(
            "Article destination stage proposed %d opening(s) from %d scan(s) (%d forced)",
            len(proposals),
            len(pages),
            forced_count,
        )
        return TocDestinationResult(
            entries=tuple(proposals),
            reports=tuple(reports),
        )

    @staticmethod
    def _proposals(page, items, *, confidences=None, default_confidence: float = DEFAULT_VLM_CONFIDENCE):
        from text_geometry_aligner import ALTOReader

        confidences = confidences or {}

        def clean_text(value):
            if isinstance(value, bool) or not isinstance(value, (str, int)):
                return None
            text = str(value).strip()
            return text or None

        def work_imprint(work):
            publication = work.get("publication")
            if not isinstance(publication, dict):
                return None
            return ", ".join(
                str(publication[key]).strip()
                for key in ("placeTerm", "publisher", "dateIssued")
                if clean_text(publication.get(key))
            ) or None

        candidates = []
        for raw_index, item in enumerate(items):
            title_infos = objects(item.get("titleInfo"))
            main_index = next(
                (i for i, info in enumerate(title_infos) if clean_text(info.get("title") or info.get("subTitle"))),
                None,
            )
            if main_index is not None:
                candidates.append((raw_index, main_index, item))
                continue
            works = objects(item.get("reviewedWorks"))
            if item.get("genre") == "review" and works:
                has_review_anchor = any(
                    any(clean_text(info.get("title")) for info in objects(work.get("titleInfo")))
                    or clean_text(work.get("citation"))
                    for work in works
                )
                if has_review_anchor:
                    candidates.append((raw_index, None, item))

        if not candidates:
            return ()

        raw_to_ordinal = {raw_index: ordinal for ordinal, (raw_index, _, _) in enumerate(candidates)}
        cand_confidences = {
            ("items", raw_to_ordinal[path[1]], *path[2:]): value
            for path, value in confidences.items()
            if len(path) >= 2 and path[0] == "items" and path[1] in raw_to_ordinal
        }

        alto = ALTOReader().read(str(page.alto_path))
        # The words' boxes are in ALTO coordinates; MetaKat gives boxes in image pixels.
        to_image = toc_page_to_image(page, alto)
        # Pass the raw VLM JSON directly; _SKIP_KEYS excludes non-text labels.
        aligned = _article_opening_text_aligner().align_pages(
            [alto], {"items": [item for _, _, item in candidates]}
        )
        regions = {
            tuple(region.json_text_path): region
            for region in aligned.pages[0].regions
            if region.json_text_path and region.alto_geometry is not None
        }

        def make_ev(text, *, lang=None, path=None):
            cleaned = clean_text(text)
            if cleaned is None:
                return None
            region = None if path is None else regions.get(path)
            geometry = None if region is None else region.alto_geometry
            conf = default_confidence if path is None else cand_confidences.get(path, default_confidence)
            return DetectionEvidence(
                cleaned,
                conf,
                None if geometry is None else to_image.box(geometry),
                page.page_key,
                alto=AltoRefs() if region is None else AltoRefs.from_words(region.words),
                lang=lang if isinstance(lang, str) else None,
            )

        def make_union_ev(text, *, lang=None, paths=()):
            cleaned = clean_text(text)
            if cleaned is None:
                return None
            conf = mean_confidence(cand_confidences, paths, default_confidence)
            matched = [r for p in paths if (r := regions.get(p)) is not None]
            if not matched:
                return DetectionEvidence(
                    cleaned,
                    conf,
                    None,
                    page.page_key,
                    alto=AltoRefs(),
                    lang=lang if isinstance(lang, str) else None,
                )
            words = [w for r in matched for w in r.words]
            xs0 = [r.alto_geometry.x_min for r in matched]
            ys0 = [r.alto_geometry.y_min for r in matched]
            xs1 = [r.alto_geometry.x_max for r in matched]
            ys1 = [r.alto_geometry.y_max for r in matched]
            from types import SimpleNamespace
            union_geom = SimpleNamespace(
                x_min=min(xs0), y_min=min(ys0), x_max=max(xs1), y_max=max(ys1),
                width=max(xs1) - min(xs0), height=max(ys1) - min(ys0),
            )
            return DetectionEvidence(
                cleaned,
                conf,
                to_image.box(union_geom),
                page.page_key,
                alto=AltoRefs.from_words(words),
                lang=lang if isinstance(lang, str) else None,
            )

        def string_items(parent_path, key, raw):
            if isinstance(raw, list):
                return [
                    ((*parent_path, key, idx), val.strip())
                    for idx, val in enumerate(raw)
                    if isinstance(val, str) and val.strip()
                ]
            if isinstance(raw, str) and raw.strip():
                return [((*parent_path, key), raw.strip())]
            return []

        proposals = []
        for ordinal, (_, main_index, item) in enumerate(candidates):
            item_path = ("items", ordinal)
            title_infos = objects(item.get("titleInfo"))
            title_ev = subtitle_ev = part_number_ev = None
            parallel_titles = []
            if main_index is not None:
                main_info = title_infos[main_index]
                main_lang = main_info.get("lang")
                main_tpath = (*item_path, "titleInfo", main_index)
                if clean_text(main_info.get("title")):
                    title_ev = make_ev(main_info.get("title"), lang=main_lang, path=(*main_tpath, "title"))
                    subtitle_ev = make_ev(main_info.get("subTitle"), lang=main_lang, path=(*main_tpath, "subTitle"))
                else:
                    title_ev = make_ev(main_info.get("subTitle"), lang=main_lang, path=(*main_tpath, "subTitle"))
                part_number_ev = make_ev(
                    main_info.get("partNumber"), lang=main_lang, path=(*main_tpath, "partNumber")
                )
                for index, info in enumerate(title_infos):
                    if index == main_index:
                        continue
                    lang = info.get("lang")
                    tpath = (*item_path, "titleInfo", index)
                    version = TocTitleVersion(
                        title=make_ev(info.get("title"), lang=lang, path=(*tpath, "title")),
                        subtitle=make_ev(info.get("subTitle"), lang=lang, path=(*tpath, "subTitle")),
                        part_number=make_ev(info.get("partNumber"), lang=lang, path=(*tpath, "partNumber")),
                    )
                    if version != TocTitleVersion():
                        parallel_titles.append(version)

            agents = []
            for agent_index, agent in enumerate(objects(item.get("agents"))):
                apath = (*item_path, "agents", agent_index)
                name_ev = make_ev(agent.get("name"), path=(*apath, "name"))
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
                    affiliations=tuple(
                        ev for path, value in string_items(apath, "affiliation", agent.get("affiliation"))
                        if (ev := make_ev(value, path=path))
                    ),
                    terms_of_address=tuple(
                        ev for path, value in string_items(apath, "termsOfAddress", agent.get("termsOfAddress"))
                        if (ev := make_ev(value, path=path))
                    ),
                    emails=tuple(
                        ev for path, value in string_items(apath, "email", agent.get("email"))
                        if (ev := make_ev(value, path=path))
                    ),
                ))

            reviewed_works = []
            for work_index, work in enumerate(objects(item.get("reviewedWorks"))):
                wpath = (*item_path, "reviewedWorks", work_index)
                work_infos = objects(work.get("titleInfo"))
                work_info = work_infos[0] if work_infos else {}
                work_lang = work_info.get("lang")

                work_agents = []
                for person_index, person in enumerate(objects(work.get("agents"))):
                    person_name = make_ev(person.get("name"), path=(*wpath, "agents", person_index, "name"))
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

                built_work = TocReviewedWork(
                    title=make_ev(work_info.get("title"), lang=work_lang, path=(*wpath, "titleInfo", 0, "title")),
                    subtitle=make_ev(
                        work_info.get("subTitle"), lang=work_lang, path=(*wpath, "titleInfo", 0, "subTitle")
                    ),
                    agents=tuple(work_agents),
                    citation=make_ev(work.get("citation"), path=(*wpath, "citation")),
                    imprint=make_union_ev(
                        work_imprint(work),
                        paths=tuple((*wpath, "publication", key) for key in ("placeTerm", "publisher", "dateIssued")),
                    ),
                    etal=make_ev(work.get("etal"), path=(*wpath, "etal")),
                )
                if built_work != TocReviewedWork():
                    reviewed_works.append(built_work)

            genre_raw = item.get("genre")
            article_genre = (
                ClassifiedValue(
                    text=ArticleGenre(genre_raw),
                    confidence=cand_confidences.get((*item_path, "genre"), default_confidence),
                )
                if isinstance(genre_raw, str) and genre_raw in ArticleGenre._value2member_map_
                else None
            )
            languages = tuple(
                ClassifiedValue(
                    text=lang,
                    confidence=cand_confidences.get(path, default_confidence),
                )
                for path, lang in string_items(item_path, "language", item.get("language"))
            )
            abstracts = tuple(
                ev
                for abs_index, abstract in enumerate(objects(item.get("abstracts")))
                if (
                    ev := make_ev(
                        abstract.get("text"),
                        lang=abstract.get("lang"),
                        path=(*item_path, "abstracts", abs_index, "text"),
                    )
                )
            )
            keywords = []
            for g_index, kw_group in enumerate(objects(item.get("keywords"))):
                for path, word in string_items((*item_path, "keywords", g_index), "values", kw_group.get("values")):
                    ev = make_ev(
                        word,
                        lang=kw_group.get("lang"),
                        path=path,
                    )
                    if ev is not None:
                        keywords.append(ev)
            keywords = tuple(keywords)

            proposals.append(DestinationEntry(
                title=title_ev,
                page_key=page.page_key,
                subtitle=subtitle_ev,
                parallel_titles=tuple(parallel_titles),
                part_number=part_number_ev,
                agents=tuple(agents),
                author_cipher=make_ev(item.get("authorCipher"), path=(*item_path, "authorCipher")),
                reviewed_works=tuple(reviewed_works),
                article_genre=article_genre,
                date_issued=make_ev(item.get("dateIssued"), path=(*item_path, "dateIssued")),
                language=languages,
                abstracts=abstracts,
                keywords=keywords,
            ))
        return proposals
