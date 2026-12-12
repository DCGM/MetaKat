"""Read book chapter openings with the trained OCR-and-image chat format."""
import contextlib
import logging
from collections.abc import Mapping
from dataclasses import replace

from metakat.common.models import AltoRefs, DetectionEvidence
from metakat.common.vlm.client import (
    DEFAULT_VLM_CONFIDENCE,
    VLMClient,
    VLMConfig,
    VLMPrompt,
    VLMResponseError,
    parse_vlm_confidence,
)
from metakat.common.vlm.local_server import serve
from metakat.engine_config import require_config_mapping, require_known_keys
from metakat.toc.engines.core.article_metadata import objects
from metakat.toc.engines.core.models import DestinationEntry, TocTitleVersion
from metakat.toc.engines.core.pipeline_utils import toc_page_to_image
from metakat.toc.engines.core.toc_destination.engine_vlm_article_opening import (
    line24_image,
    read_ocr,
)
from metakat.toc.engines.core.toc_destination.models import TocDestinationResult

logger = logging.getLogger(__name__)

_ALIGNMENT_TIME_LIMIT_SECONDS = 5.0


_SKIP_KEYS = ("lang",)

_INSIDE_PATHS = {
    "entries[i].partNumber": "entries[i].designation",
}


def _destination_text_aligner():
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
        inside_paths=_INSIDE_PATHS,
        prefer_sibling_proximity=True,
    )

_CONFIG_KEYS = {"name", "vlm", "confidence"}

_RESPONSE_SCHEMA = {
    "type": "object",
    "required": ["entries"],
    "properties": {
        "entries": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "designation": {"type": ["string", "null"]},
                    "partNumber": {"type": ["string", "integer", "null"]},
                    "titleInfo": {
                        "type": ["array", "null"],
                        "items": {
                            "type": "object",
                            "properties": {
                                "title": {"type": ["string", "null"]},
                                "lang": {"type": ["string", "null"]},
                            },
                        },
                    },
                },
            },
        },
    },
}


def _forced_response_schema(min_entries: int = 1) -> dict:
    """Schema for forced extraction requiring at least `min_entries` non-empty openings.

    Leaves entry properties unconstrained (except `minProperties: 1`) so xgrammar
    does not override the model's trained JSON key ordering.
    """
    return {
        "type": "object",
        "required": ["entries"],
        "properties": {
            "entries": {
                "type": "array",
                "minItems": max(1, int(min_entries)),
                "items": {
                    "type": "object",
                    "minProperties": 1,
                    "additionalProperties": True,
                },
            },
        },
    }


class TocDestinationEngineVLMChapterOpening:
    """Propose book chapter and section openings from non-TOC pages through local vLLM."""

    # The settings this engine accepts; the pipeline rejects any other before it runs.
    CONFIG_KEYS = frozenset(_CONFIG_KEYS)

    def __init__(self, config, *, client=None):
        self.config = require_config_mapping(config, "Chapter destination config")
        require_known_keys(self.config, _CONFIG_KEYS, "Chapter destination config")

        self.name = self.config.get("name") or "toc_destination_engine_vlm_chapter_opening"
        self.confidence = parse_vlm_confidence(self.config, "Chapter destination")

        vlm_overrides = self.config.get("vlm")
        if not isinstance(vlm_overrides, Mapping) or vlm_overrides.get("vllm_server") is None:
            raise ValueError("Chapter destination local vLLM config requires vlm.vllm_server")
        vlm = {
            "response_format": "json",
            "max_tokens": None,
            "max_attempts": 1,
            "temperature": 0,
            **vlm_overrides,
        }
        self.vlm_config = VLMConfig.from_config(vlm, "Chapter destination vlm config")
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
            page_key: int(min_entries)
            for page_key, min_entries in (min_items_by_page or {}).items()
            if int(min_entries) >= 1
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
                min_entries = forced_pages.get(page.page_key)
                if min_entries is not None:
                    forced_count += 1
                    client = forced_client
                    schema = _forced_response_schema(min_entries)
                    request_id = f"{page.page_key}:min{min_entries}"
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
                        "Skipping malformed %schapter proposals on %s: %s",
                        "forced " if min_entries is not None else "",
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
                        reply.data["entries"],
                        confidences=reply.confidences,
                        default_confidence=self.confidence,
                    )
                )
        logger.info(
            "Chapter destination stage proposed %d opening(s) from %d scan(s) (%d forced)",
            len(proposals),
            len(pages),
            forced_count,
        )
        return TocDestinationResult(
            entries=tuple(proposals),
            reports=tuple(reports),
        )

    @staticmethod
    def _proposals(page, entries, *, confidences=None, default_confidence: float = DEFAULT_VLM_CONFIDENCE):
        from text_geometry_aligner import ALTOReader

        confidences = confidences or {}

        def clean_text(value):
            if isinstance(value, bool) or not isinstance(value, (str, int)):
                return None
            text = str(value).strip()
            return text or None

        candidates = []
        for raw_index, entry in enumerate(entries):
            title_infos = objects(entry.get("titleInfo"))
            main_index = next(
                (i for i, info in enumerate(title_infos) if clean_text(info.get("title"))),
                None,
            )
            designation_text = clean_text(entry.get("designation"))
            part_number_text = clean_text(entry.get("partNumber"))
            if main_index is None and designation_text is None and part_number_text is None:
                continue
            candidates.append((raw_index, entry, main_index, title_infos, designation_text, part_number_text))

        if not candidates:
            return ()

        raw_to_ordinal = {raw_index: ordinal for ordinal, (raw_index, *_) in enumerate(candidates)}
        cand_confidences = {
            ("entries", raw_to_ordinal[path[1]], *path[2:]): value
            for path, value in confidences.items()
            if len(path) >= 2 and path[0] == "entries" and path[1] in raw_to_ordinal
        }

        alto = ALTOReader().read(str(page.alto_path))
        # The words' boxes are in ALTO coordinates; MetaKat gives boxes in image pixels.
        to_image = toc_page_to_image(page, alto)
        # Pass the raw VLM JSON directly; _SKIP_KEYS excludes non-text labels.
        aligned = _destination_text_aligner().align_pages(
            [alto], {"entries": [entry for _, entry, *_ in candidates]}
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

        proposals = []
        for ordinal, (_, _, main_index, title_infos, designation_text, part_number_text) in enumerate(candidates):
            epath = ("entries", ordinal)
            title_ev = None
            parallel_titles = []
            if main_index is not None:
                main_info = title_infos[main_index]
                title_ev = make_ev(
                    main_info.get("title"),
                    lang=main_info.get("lang"),
                    path=(*epath, "titleInfo", main_index, "title"),
                )
                for index, info in enumerate(title_infos):
                    if index == main_index:
                        continue
                    version = TocTitleVersion(
                        title=make_ev(
                            info.get("title"),
                            lang=info.get("lang"),
                            path=(*epath, "titleInfo", index, "title"),
                        )
                    )
                    if version != TocTitleVersion():
                        parallel_titles.append(version)

            designation_ev = make_ev(designation_text, path=(*epath, "designation"))
            part_number_ev = make_ev(part_number_text, path=(*epath, "partNumber"))

            proposals.append(
                DestinationEntry(
                    title=title_ev,
                    page_key=page.page_key,
                    parallel_titles=tuple(parallel_titles),
                    part_number=part_number_ev,
                    designation=designation_ev,
                )
            )
        return proposals
