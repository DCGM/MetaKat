"""Read book chapter openings with the trained OCR-and-image chat format."""
import contextlib
import logging
from collections.abc import Mapping
from dataclasses import replace

from metakat.common.models import AltoRefs, DetectionEvidence
from metakat.common.vlm.client import VLMClient, VLMConfig, VLMPrompt, VLMResponseError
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
    )

_CONFIG_KEYS = {"name", "vlm"}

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
    """Schema for forced pass-2 extraction requiring at least `min_entries` non-empty openings."""
    min_entries = max(1, int(min_entries))
    title_entry = {
        "type": "object",
        "required": ["titleInfo"],
        "properties": {
            "designation": {"type": ["string", "null"]},
            "partNumber": {"type": ["string", "integer", "null"]},
            "titleInfo": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "required": ["title"],
                    "properties": {
                        "title": {"type": "string", "minLength": 1},
                        "lang": {"type": ["string", "null"]},
                    },
                },
            },
        },
    }
    designation_entry = {
        "type": "object",
        "required": ["designation"],
        "properties": {
            "designation": {"type": "string", "minLength": 1},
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
    }
    part_number_entry = {
        "type": "object",
        "required": ["partNumber"],
        "properties": {
            "designation": {"type": ["string", "null"]},
            "partNumber": {
                "anyOf": [
                    {"type": "string", "minLength": 1},
                    {"type": "integer"},
                ],
            },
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
    }
    return {
        "type": "object",
        "required": ["entries"],
        "properties": {
            "entries": {
                "type": "array",
                "minItems": min_entries,
                "items": {
                    "anyOf": [title_entry, designation_entry, part_number_entry],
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
                    min_entries = max(1, int(min_items_by_page.get(page.page_key, 1)))
                    schema = _forced_response_schema(min_entries)
                    request_id = f"{page.page_key}:min{min_entries}"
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
                        "Skipping malformed %schapter proposals on %s: %s",
                        "forced " if forced else "",
                        page.page_key,
                        error,
                    )
                    if error.report is not None:
                        reports.append(error.report.for_engine(self.name, (), [page.page_key]))
                    continue
                reports.append(reply.report.for_engine(self.name, (), [page.page_key]))
                proposals.extend(self._proposals(page, reply.data["entries"]))
        logger.info(
            "Chapter destination %s proposed %d opening(s) from %d scan(s)",
            "forced pass" if forced else "stage",
            len(proposals),
            len(pages),
        )
        return TocDestinationResult(
            entries=tuple(proposals),
            reports=tuple(reports),
        )

    @staticmethod
    def _proposals(page, entries):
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
        for entry in entries:
            title_infos = objects(entry.get("titleInfo"))
            main_index = next(
                (i for i, info in enumerate(title_infos) if clean_text(info.get("title"))),
                None,
            )
            designation_text = clean_text(entry.get("designation"))
            part_number_text = clean_text(entry.get("partNumber"))
            if main_index is not None:
                anchor_kind = "title"
                anchor_text = clean_text(title_infos[main_index].get("title"))
            elif designation_text is not None:
                anchor_kind = "designation"
                anchor_text = designation_text
            elif part_number_text is not None:
                anchor_kind = "part_number"
                anchor_text = part_number_text
            else:
                continue
            candidates.append((anchor_kind, anchor_text, main_index, title_infos, designation_text, part_number_text))

        if not candidates:
            return ()

        alto = ALTOReader().read(str(page.alto_path))
        # The words' boxes are in ALTO coordinates; MetaKat gives boxes in image pixels.
        to_image = toc_page_to_image(page, alto)
        aligned = _destination_text_aligner().align_pages(
            [alto],
            {"titles": [anchor_text for _, anchor_text, _, _, _, _ in candidates]},
        )
        regions = {
            region.json_text_path[-1]: region
            for region in aligned.pages[0].regions
            if region.json_text_path and region.alto_geometry is not None
        }

        proposals = []
        for ordinal, (anchor_kind, _, main_index, title_infos, designation_text, part_number_text) in enumerate(
            candidates
        ):
            region = regions.get(ordinal)
            geometry = None if region is None else region.alto_geometry
            bbox = None if geometry is None else to_image.box(geometry)
            anchor_alto = AltoRefs.from_words(None if region is None else region.words)

            title_ev = None
            parallel_titles = []
            if main_index is not None:
                main_info = title_infos[main_index]
                title_ev = make_ev(
                    main_info.get("title"),
                    lang=main_info.get("lang"),
                    bbox=bbox,
                    alto=anchor_alto,
                )
                for index, info in enumerate(title_infos):
                    if index == main_index:
                        continue
                    version = TocTitleVersion(title=make_ev(info.get("title"), lang=info.get("lang")))
                    if version != TocTitleVersion():
                        parallel_titles.append(version)

            designation_ev = make_ev(
                designation_text,
                bbox=bbox if anchor_kind == "designation" else None,
                alto=anchor_alto if anchor_kind == "designation" else None,
            )
            part_number_ev = make_ev(
                part_number_text,
                bbox=bbox if anchor_kind == "part_number" else None,
                alto=anchor_alto if anchor_kind == "part_number" else None,
            )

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
