"""Chapter extraction with a vision-language model: the TOC read from the images of its pages.

The model gets every selected TOC page - its image and its ALTO text, each
under its image index - in one request, with the book TOC prompt and schema
in vlm_prompts/ (smart_digiline books_toc.2026-10-20, prompt_toc.txt). It returns the
entries of the one logical TOC as a flat list in reading order, each with its
level, the index of the image it starts on (`tocPage`), its number, its titles
and its printed page reference. The entries are built into the hierarchy of
the stage contract (TocBase), the parent of an entry being the nearest
preceding entry of a smaller level, as the YOLO stage builds it.

The model names no regions, so each value is located afterwards by finding
its text among the ALTO words of all the pages, read as one text in their
order (text-geometry-aligner's align_pages), so an entry is found wherever it
is printed and a value running over a page break is found too. Ordered entry
anchors disambiguate nearby fields; conservative two-column reading order is
enabled, within each page, unless entries contain parallel title versions.
Every word is given to at most one value. A value found gets the page it
starts on, the box of its words there and their ALTO IDs; one that is not
keeps only the entry's page. The model gives no per-value confidence, so every value carries
the configured `confidence` (0.95 unless set).

Of an entry the stage reads:

- the title of its main `titleInfo` object - the one not flagged
  `translated` - as `title_toc_page`; an entry printed with only its
  designation ("Kapitola 3") has no title: the title the NDK gives such a
  chapter is made from the designation by the normalization, not read;
- the subtitle and the synopsis of its main `titleInfo` object, as
  `subtitle_toc_page` and `description_toc_page`; the title, subtitle and
  synopsis are in the `lang` of that object;
- the other `titleInfo` objects, the parallel versions in other
  languages, as `parallel_titles_toc_page`, each with its title, subtitle,
  synopsis and `lang`, bound as translated titles;
- its `agents`, as `agents_toc_page`, each in its role, with its type, its
  terms of address, its life `dates`, its `description` and its
  `affiliation`, every one located as a value of its own, except an
  affiliation printed in its agent's description and an author named inside
  the entry's title ("Erbenova" of "Erbenova Kytice"), which are located
  within the words of the description or the title (_INSIDE_PATHS), and a
  name, term of address, life dates, description or affiliation printed once
  for several agents of the entry, which takes the words of its identical
  value (_COPIED_PATHS);
- its `etal`, the phrase saying there are more agents than named ("a kol."),
  as `etal_toc_page`;
- its `designation`, the whole printed entry marker with its words and
  punctuation ("Kapitola VIII."), as `designation_toc_page`;
- its `partNumber`, the printed numbering without its words, as
  `part_number_toc_page`; it is printed in the designation's words, and a
  word goes to one value only, so it is located within the designation's
  words (_INSIDE_PATHS);
- its `pageReference`, the reference as printed, as
  `page_reference_toc_page`, located in the ALTO;
- its `pages`, the reference split by the model into its pages and ranges,
  as `page_runs_toc_page`, which the binder writes as the page numbers; the
  same split, each page parsed as a number
  (ArabicRomanTocPageNumberParser.parse_page), is `page_number_toc_page`,
  which the alignment anchors the chapter by: one page a single number, one
  range a range, several a list of their first pages, and no number when a
  page is not one ("12a") or there are none ("mapa za titulem").

- its `kind`, heading or item, as `kind_toc_page` with the configured
  confidence; a heading is an entry as an item is, the parent of the
  entries of a higher level after it.

The model is either behind an API (`vlm.api_url`) or a local one that vLLM
serves only while `process()` runs (`vlm.vllm_server`, metakat.common.vlm.local_server),
as for the VLM biblio cores. Configuration, besides `name`:

- `vlm` - how to call the model (metakat.common.vlm.VLMConfig); for a local
  model, nest `vllm_server` (LocalModelConfig) inside `vlm` instead of
  `api_url`, `model` and the key;
- `prompt_profile` - `book` (default) or `article`, selecting bundled prompts and
  schema from `vlm_prompts/<profile>/`;
- `system_prompt_path`, `user_prompt_path` - the prompts, when not the
  stage's own. The system prompt is what every request shares, so that it
  can be cached (`vlm.prompt_cache`); the user prompt holds the page data.
  Both receive `images` (the page keys, one per
  attached image, in page order) and `ocr` (the ALTO text of each page, a
  line per TextLine and a blank line between blocks, None for a page without
  text);
- `confidence` - the confidence given to every value.
"""
from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, Optional, Sequence
from urllib.parse import urlsplit

from metakat.toc.engines.core.toc_extraction.openrouter_guard import openrouter_toc_client
from metakat.toc.engines.core.toc_page_number_parsers import (
    ArabicRomanTocPageNumberParser,
)
from metakat.toc.engines.core.models import (
    TocAgent,
    TocEntryBase,
    TocPageInput,
    TocPageNumberEvidence,
    TocPageNumberKind,
    TocPageRun,
    TocReviewedWork,
    TocTitleVersion,
    TocBase,
)
from metakat.common.models import AgentRole, AltoRefs, DetectionEvidence
from metakat.common.page_geometry import AltoToImage
from metakat.common.vlm import (
    DEFAULT_VLM_CONFIDENCE,
    VLMCallReport,
    VLMClient,
    VLMConfig,
    VLMImage,
    VLMResponseError,
    load_prompts,
    parse_vlm_confidence,
    prompt_refs,
    prompt_sources,
    render_prompts,
)
from metakat.toc.engines.core.pipeline_utils import toc_page_to_image
from metakat.common.vlm.local_server import LocalModelConfig, serve
from metakat.common.vlm.word_regions import words_region
from metakat.engine_config import require_config_mapping, require_known_keys
from metakat.schemas.base_objects import ClassifiedValue, NameType, TocEntryKind

logger = logging.getLogger(__name__)

_RESOURCES = Path(__file__).parent / "vlm_prompts"
_CONFIG_KEYS = {"name", "vlm", "prompt_profile", "system_prompt_path", "user_prompt_path", "confidence"}
DEFAULT_CONFIDENCE = DEFAULT_VLM_CONFIDENCE
# The CP-SAT selection is exact but may take long on a page with many
# candidates; past this limit the best selection found so far is used.
_SELECTION_TIME_LIMIT_SECONDS = 10.0
# Every role the schema has is the field of the same name.
_ROLES = {role.value: role for role in AgentRole}


class TocExtractionEngineVLMPrompts:
    """Read the TOC hierarchy from the TOC pages with a vision-language model."""

    # The settings this engine accepts; the pipeline rejects any other before it runs.
    CONFIG_KEYS = frozenset(_CONFIG_KEYS)

    resources = _RESOURCES

    def __init__(self, config, *, client: Any = None):
        self.config = require_config_mapping(config, "Chapter extraction config")
        require_known_keys(self.config, _CONFIG_KEYS, "Chapter extraction config")

        self.vlm_config = VLMConfig.from_config(self.config.get("vlm") or {}, "Chapter extraction vlm config")
        self.local: Optional[LocalModelConfig] = self.vlm_config.vllm_server
        self._client = client
        profile = self.config.get("prompt_profile", "book")
        if profile not in ("book", "article"):
            raise ValueError("TOC extraction prompt_profile must be book or article")
        profile_dir = self.resources / profile
        schema_path = profile_dir / "schema.json"
        prompt_files = [
            {"role": "developer",
             "path": str(self.config.get("system_prompt_path") or profile_dir / "prompt_system.txt")},
            {"role": "user", "path": str(self.config.get("user_prompt_path") or profile_dir / "prompt_user.txt")},
        ]
        self.prompts = load_prompts(prompt_files)
        self.schema = json.loads(schema_path.read_text(encoding="utf-8"))
        self.prompt_refs = prompt_refs([*prompt_sources(prompt_files), ("schema", schema_path)])
        self.confidence = parse_vlm_confidence(self.config, "Chapter extraction")

    def process(self, toc_pages: Sequence[TocPageInput]) -> TocBase:
        from text_geometry_aligner import ALTOReader

        pages = tuple(sorted(toc_pages, key=lambda page: page.position))
        if not pages:
            logger.info("Chapter extraction received no selected TOC pages")
            return TocBase(())
        keys = [page.page_key for page in pages]
        logger.info("Extracting TOC hierarchy from %d page(s) with a VLM: pages=%s", len(pages), keys)
        alto_pages = [ALTOReader().read(str(page.alto_path)) for page in pages]
        prompts = render_prompts(self.prompts, {
            "images": keys,
            "ocr": [alto_text(alto_page.words) or None for alto_page in alto_pages],
        })
        images = [VLMImage.from_file(page.image_path, self.vlm_config.image_preprocessing, page.alto_path) for page in pages]
        try:
            with self._model(pages[0].alto_path.parent) as client:
                answer = client.request(prompts, images, self.schema, request_id=f"{keys[0]}+{len(keys) - 1}")
        except VLMResponseError as error:
            logger.error("Chapter extraction got no valid TOC for pages %s: %s", keys, error)
            return TocBase((), reports=() if error.report is None else (self._report(error.report, keys),))
        reply, report = answer.data, self._report(answer.report, keys)

        raw_entries = reply.get("entries") or ()
        entries = [entry for entry in raw_entries if isinstance(entry, Mapping)]
        return entries_to_toc_base(
            entries, alto_pages, keys, self.confidence, reports=(report,),
            entry_confidences=slice_entry_confidences(raw_entries, answer.confidences),
            to_image=[toc_page_to_image(page, alto_page, image)
                      for page, alto_page, image in zip(pages, alto_pages, images)],
        )

    def _report(self, report: VLMCallReport, page_keys: Sequence[str]) -> VLMCallReport:
        return report.for_engine(self.config.get("name") or "toc_extraction_engine_vlm_prompts", self.prompt_refs, page_keys)

    @contextlib.contextmanager
    def _model(self, batch_dir: Path) -> Iterator[VLMClient]:
        """A client for the model; a local one is served only inside the block."""
        if self.local is None:
            if urlsplit(self.vlm_config.api_url).hostname == "openrouter.ai":
                yield openrouter_toc_client(self.vlm_config, self._client, batch_dir)
            else:
                yield VLMClient(self.vlm_config, self._client)
            return
        with serve(self.local) as api_url:
            yield VLMClient(dataclasses.replace(self.vlm_config, api_url=api_url), self._client, local=True)

    def _locate(self, entries: Sequence[Mapping[str, Any]], alto_pages) -> dict:
        return locate_entries(entries, alto_pages)


def locate_entries(entries: Sequence[Mapping[str, Any]], alto_pages) -> dict:
    """(entry index, field, ...) -> (page index, aligned region) of every value
    found in the ALTO, by its path in _entry_texts.

    The pages are one table of contents, aligned at once as one text
    (align_pages): an entry is found wherever it is printed, whatever
    page the model gives it, and a value printed across a page break is
    found too. Such a value keeps its words on the page it starts on,
    since its evidence names one page."""
    located: dict[tuple, tuple[int, Any]] = {}
    parallel_titles = any(
        sum(bool(title.get("title") or title.get("description"))
            for title in entry.get("titleInfo") or () if isinstance(title, Mapping)) > 1
        for entry in entries
    )
    aligner = _text_aligner(reorder_columns=not parallel_titles)
    if alto_pages:
        document = aligner.align_pages(alto_pages, {"entries": [_entry_texts(entry) for entry in entries]})
        for region in document.pages[0].regions:
            path = region.json_text_path
            if path is None or region.alto_geometry is None:
                continue
            words = [word for word in region.words if word.page_index == region.page_index]
            located[tuple(path[1:])] = (region.page_index, words_region(words))
    return located


def slice_entry_confidences(
    raw_entries: Sequence[Any],
    confidences: Mapping[tuple[str | int, ...], float],
) -> list[dict[tuple[str | int, ...], float]]:
    """Per-entry confidence maps (keyed by path relative to each entry) for kept Mapping entries."""
    by_raw: dict[int, dict[tuple[str | int, ...], float]] = {}
    for path, value in confidences.items():
        if len(path) >= 3 and path[0] == "entries" and isinstance(path[1], int):
            by_raw.setdefault(path[1], {})[path[2:]] = value
    return [by_raw.get(idx, {}) for idx, entry in enumerate(raw_entries) if isinstance(entry, Mapping)]


def entries_to_toc_base(
    entries: Sequence[Mapping[str, Any]],
    alto_pages,
    page_keys: Sequence[str],
    confidence: float = DEFAULT_CONFIDENCE,
    *,
    reports: Sequence[VLMCallReport] = (),
    to_image: Sequence[AltoToImage] | None = None,
    entry_confidences: Sequence[Mapping[tuple[str | int, ...], float]] | None = None,
) -> TocBase:
    """Ground flat TOC entry dicts in ALTO and build the shared TocBase hierarchy.

    to_image converts each page's boxes, found in ALTO coordinates, to pixels
    of its image (toc_page_to_image), in the order of alto_pages; without it
    they are given as they are."""
    located = locate_entries(entries, alto_pages)

    def field_confidence(index: int, conf_path: tuple[str | int, ...] | None) -> float:
        if entry_confidences is None or conf_path is None or index >= len(entry_confidences):
            return confidence
        return entry_confidences[index].get(conf_path, confidence)

    def evidence(index: int, field: str, text: Any, item: tuple = (),
                 lang: Any = None, conf_path: tuple[str | int, ...] | None = None) -> Optional[DetectionEvidence]:
        if not isinstance(text, str) or not text.strip():
            return None
        key = (index, field, *item)
        page_index, region = located.get(key, (_page_index(entries[index], len(page_keys)), None))
        geometry = None if region is None else region.alto_geometry
        return DetectionEvidence(
            text=text.strip(),
            confidence=field_confidence(index, conf_path),
            bbox=None if geometry is None else (
                AltoToImage() if to_image is None else to_image[page_index]).box(geometry),
            page_key=page_keys[page_index],
            alto=AltoRefs() if region is None else AltoRefs.from_words(region.words),
            lang=lang if isinstance(lang, str) else None,
        )

    result = TocBase(
        build_hierarchy(entries, evidence, page_keys, confidence, entry_confidences=entry_confidences),
        reports=tuple(reports),
    )
    logger.info("TOC extraction produced %d entry/entries, %d root(s); located %d value(s) in the ALTO",
                len(entries), len(result.entries), len(located))
    return result


def build_hierarchy(entries: Sequence[Mapping[str, Any]], evidence, page_keys: Sequence[str],
                    confidence: float = DEFAULT_CONFIDENCE, *,
                    entry_confidences: Sequence[Mapping[tuple[str | int, ...], float]] | None = None) -> tuple:
    """The flat entries as a tree: the parent of an entry is the nearest preceding entry of a smaller level.
    An entry's `kind` is classified with its logprob confidence or `confidence`."""
    roots: list[dict] = []
    open_entries: list[tuple[int, dict]] = []
    for index, entry in enumerate(entries):
        level = entry.get("level") if isinstance(entry.get("level"), int) and entry.get("level") > 0 else 1
        reference = evidence(index, "pageReference", entry.get("pageReference"), conf_path=("pageReference",))
        runs = page_runs(entry.get("pages")) if reference is not None else None
        kind = entry.get("kind")
        indexed_titles = _indexed_title_infos(entry)
        main_ti, title_info = indexed_titles[0] if indexed_titles else (None, {})
        lang = title_info.get("lang")
        title = _own_title(entry)
        kind_conf = (
            entry_confidences[index].get(("kind",), confidence)
            if entry_confidences is not None and index < len(entry_confidences)
            else confidence
        )
        node = {
            "chapter": dict(
                toc_page_key=page_keys[_page_index(entry, len(page_keys))],
                title_toc_page=evidence(
                    index, "title", title, lang=lang,
                    conf_path=None if main_ti is None else ("titleInfo", main_ti, "title"),
                ),
                subtitle_toc_page=evidence(
                    index, "subTitle", title_info.get("subTitle"), lang=lang,
                    conf_path=None if main_ti is None else ("titleInfo", main_ti, "subTitle"),
                ),
                description_toc_page=evidence(
                    index, "description", title_info.get("description"), lang=lang,
                    conf_path=None if main_ti is None else ("titleInfo", main_ti, "description"),
                ),
                agents_toc_page=_toc_agents(index, entry, evidence),
                etal_toc_page=evidence(index, "etal", entry.get("etal"), conf_path=("etal",)),
                author_cipher_toc_page=evidence(
                    index, "authorCipher", entry.get("authorCipher"), conf_path=("authorCipher",),
                ),
                parallel_titles_toc_page=_parallel_titles(index, entry, evidence),
                title_translated_toc_page=(title_info.get("translated")
                                           if isinstance(title_info.get("translated"), bool) else None),
                designation_toc_page=evidence(
                    index, "designation", entry.get("designation"), conf_path=("designation",),
                ),
                part_number_toc_page=evidence(
                    index, "partNumber", entry.get("partNumber"), conf_path=("partNumber",),
                ),
                page_number_toc_page=None if reference is None else page_number(reference, runs),
                page_reference_toc_page=reference,
                page_runs_toc_page=runs,
                kind_toc_page=(ClassifiedValue[TocEntryKind](text=TocEntryKind(kind), confidence=kind_conf)
                               if kind in TocEntryKind._value2member_map_ else None),
                reviewed_works_toc_page=_reviewed_works(index, entry, evidence),
            ),
            "children": [],
        }
        while open_entries and open_entries[-1][0] >= level:
            open_entries.pop()
        (open_entries[-1][1]["children"] if open_entries else roots).append(node)
        open_entries.append((level, node))

    def freeze(node: dict) -> TocEntryBase:
        return TocEntryBase(**node["chapter"], children=tuple(freeze(child) for child in node["children"]))

    return tuple(freeze(node) for node in roots)


def page_runs(pages: Any) -> tuple[TocPageRun, ...]:
    """The model's `pages` as runs: a string a single page, an object a range; empty texts left out."""
    def text(value: Any) -> Optional[str]:
        return value.strip() if isinstance(value, str) and value.strip() else None

    runs = []
    for item in pages if isinstance(pages, list) else ():
        if isinstance(item, Mapping):
            if text(item.get("start")) is not None:
                runs.append(TocPageRun(text(item.get("start")), text(item.get("end"))))
        elif text(item) is not None:
            runs.append(TocPageRun(text(item)))
    return tuple(runs)


def page_number(reference: DetectionEvidence, runs: Sequence[TocPageRun]) -> TocPageNumberEvidence:
    """The page reference parsed from the model's split: one page a single number, one range a range (its
    start alone when its end is in another numeral system or lower), several runs a list of their first
    pages; no number when a page of it is not one or there are none."""
    def parsed(run: TocPageRun) -> Optional[tuple]:
        start = ArabicRomanTocPageNumberParser.parse_page(run.start)
        end = None if run.end is None else ArabicRomanTocPageNumberParser.parse_page(run.end)
        return None if start is None or (run.end is not None and end is None) else (start, end)

    items = [parsed(run) for run in runs]
    kind, normalized = None, ()
    if items and all(item is not None for item in items):
        if len(items) > 1:
            kind, normalized = TocPageNumberKind.LIST, tuple(start for start, _ in items)
        else:
            [(start, end)] = items
            if end is not None and end[2] is start[2] and end[1] >= start[1]:
                kind, normalized = TocPageNumberKind.RANGE, (start, end)
            else:
                kind, normalized = TocPageNumberKind.SINGLE, (start,)
    return TocPageNumberEvidence(text=reference.text, confidence=reference.confidence, bbox=reference.bbox,
                                     page_key=reference.page_key, alto=reference.alto, lang=reference.lang,
                                     kind=kind, normalized_items=normalized)


def _page_index(entry: Mapping[str, Any], page_count: int) -> int:
    # The image the entry starts on; an index out of range is read as the
    # nearest page.
    index = entry.get("tocPage")
    if not isinstance(index, int) or isinstance(index, bool):
        return 0
    return min(max(index, 0), page_count - 1)


def _indexed_title_infos(entry: Mapping[str, Any]) -> list[tuple[int, Mapping[str, Any]]]:
    # The entry's language versions with original titleInfo indices: main first, then parallel.
    items = [(i, item) for i, item in enumerate(entry.get("titleInfo") or ()) if isinstance(item, Mapping)]
    main = next((pair for pair in items if pair[1].get("translated") is not True), items[0] if items else None)
    return [] if main is None else [main, *(pair for pair in items if pair is not main)]


def _title_infos(entry: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [item for _, item in _indexed_title_infos(entry)]


def _first_title_info(entry: Mapping[str, Any]) -> Mapping[str, Any]:
    # The main language version, which the stage reads as the entry's title;
    # {} when there is none.
    return next(iter(_title_infos(entry)), {})


def _own_title(entry: Mapping[str, Any]) -> Optional[str]:
    # The title of the main titleInfo object, None when it has none.
    title = _first_title_info(entry).get("title")
    return title if isinstance(title, str) and title.strip() else None


def _indexed_agents(entry: Mapping[str, Any]) -> list[tuple[int, Mapping[str, Any]]]:
    # The entry's agents with a name, in a role the stage knows, paired with original indices.
    return [(i, agent) for i, agent in enumerate(entry.get("agents") or ())
            if isinstance(agent, Mapping) and agent.get("role") in _ROLES
            and isinstance(agent.get("name"), str) and agent["name"].strip()]


def _agents(entry: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [agent for _, agent in _indexed_agents(entry)]


def _indexed_texts(values: Any) -> list[tuple[int, str]]:
    return [(i, text) for i, text in enumerate(values or ()) if isinstance(text, str) and text.strip()]


def _descriptions(agent: Mapping[str, Any]) -> list[str]:
    return [text for text in agent.get("description") or () if isinstance(text, str) and text.strip()]


def _affiliations(agent: Mapping[str, Any]) -> list[str]:
    return [text for text in agent.get("affiliation") or () if isinstance(text, str) and text.strip()]


def _dates(agent: Mapping[str, Any]) -> list[str]:
    # The life dates, one value or none.
    return [agent["dates"]] if _has_text(agent.get("dates")) else []


def _terms(agent: Mapping[str, Any]) -> list[str]:
    return [text for text in agent.get("termsOfAddress") or () if isinstance(text, str) and text.strip()]


def _toc_agents(index: int, entry: Mapping[str, Any], evidence) -> tuple[TocAgent, ...]:
    # Every value of an agent is located by its path in _entry_texts.
    agents = []
    for item, (raw_ai, agent) in enumerate(_indexed_agents(entry)):

        def located(field: str, raw_field: str) -> tuple:
            return tuple(
                evidence(
                    index, "agents", text, (item, field, number),
                    conf_path=("agents", raw_ai, raw_field, raw_vi),
                )
                for number, (raw_vi, text) in enumerate(_indexed_texts(agent.get(raw_field)))
            )

        label = agent.get("type")
        agents.append(TocAgent(
            role=_ROLES[agent["role"]],
            name=evidence(index, "agents", agent["name"], (item, "name"), conf_path=("agents", raw_ai, "name")),
            type=NameType(label) if isinstance(label, str) and label in NameType._value2member_map_ else None,
            affiliations=located("affiliations", "affiliation"),
            terms_of_address=located("termsOfAddress", "termsOfAddress"),
            dates=evidence(index, "agents", agent.get("dates"), (item, "dates"), conf_path=("agents", raw_ai, "dates")),
            descriptions=located("descriptions", "description"),
        ))
    return tuple(agents)


def _title_versions(entry: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    # The titleInfo objects besides the main one: the parallel versions.
    return _title_infos(entry)[1:]


def _parallel_titles(index: int, entry: Mapping[str, Any], evidence) -> tuple[TocTitleVersion, ...]:
    versions = []
    for number, (raw_ti, item) in enumerate(_indexed_title_infos(entry)[1:], start=1):
        lang = item.get("lang")
        version = TocTitleVersion(
            title=evidence(index, f"title.{number}", item.get("title"), lang=lang,
                           conf_path=("titleInfo", raw_ti, "title")),
            subtitle=evidence(index, f"subTitle.{number}", item.get("subTitle"), lang=lang,
                              conf_path=("titleInfo", raw_ti, "subTitle")),
            description=evidence(index, f"description.{number}", item.get("description"), lang=lang,
                                 conf_path=("titleInfo", raw_ti, "description")),
        )
        if version != TocTitleVersion():
            versions.append(version)
    return tuple(versions)


def _indexed_reviewed_work_entries(entry: Mapping[str, Any]) -> list[tuple[int, Mapping[str, Any]]]:
    return [(i, work) for i, work in enumerate(entry.get("reviewedWorks") or ()) if isinstance(work, Mapping)]


def _reviewed_work_entries(entry: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [work for _, work in _indexed_reviewed_work_entries(entry)]


def _reviewed_works(index: int, entry: Mapping[str, Any], evidence) -> tuple[TocReviewedWork, ...]:
    works: list[TocReviewedWork] = []
    for work_index, (raw_wi, work) in enumerate(_indexed_reviewed_work_entries(entry)):
        work_titles = _indexed_title_infos(work)
        work_ti, title_info = work_titles[0] if work_titles else (None, {})
        lang = title_info.get("lang")
        work_agents: list[TocAgent] = []
        for agent_index, (raw_ai, agent) in enumerate(_indexed_agents(work)):
            label = agent.get("type")
            work_agents.append(TocAgent(
                role=_ROLES[agent["role"]],
                name=evidence(
                    index, "reviewedWorks", agent["name"], (work_index, "agents", agent_index, "name"),
                    conf_path=("reviewedWorks", raw_wi, "agents", raw_ai, "name"),
                ),
                type=NameType(label) if isinstance(label, str) and label in NameType._value2member_map_ else None,
            ))
        built = TocReviewedWork(
            title=evidence(
                index, "reviewedWorks", title_info.get("title"), (work_index, "title"), lang=lang,
                conf_path=None if work_ti is None else ("reviewedWorks", raw_wi, "titleInfo", work_ti, "title"),
            ),
            subtitle=evidence(
                index, "reviewedWorks", title_info.get("subTitle"), (work_index, "subTitle"), lang=lang,
                conf_path=None if work_ti is None else ("reviewedWorks", raw_wi, "titleInfo", work_ti, "subTitle"),
            ),
            agents=tuple(work_agents),
            citation=evidence(
                index, "reviewedWorks", work.get("citation"), (work_index, "citation"),
                conf_path=("reviewedWorks", raw_wi, "citation"),
            ),
            etal=evidence(
                index, "reviewedWorks", work.get("etal"), (work_index, "etal"),
                conf_path=("reviewedWorks", raw_wi, "etal"),
            ),
        )
        if built != TocReviewedWork():
            works.append(built)
    return tuple(works)


def _entry_texts(entry: Mapping[str, Any]) -> dict:
    # The values of an entry the stage reads, by field: only they are
    # looked for in the ALTO, so no other text takes their words.
    title = _own_title(entry)
    reviewed_texts = []
    for work in _reviewed_work_entries(entry):
        info = _first_title_info(work)
        work_text = {
            "citation": work.get("citation"),
            "title": info.get("title"),
            "subTitle": info.get("subTitle"),
            "agents": [{"name": agent["name"]} for agent in _agents(work)],
            "etal": work.get("etal"),
        }
        cleaned = {k: v for k, v in work_text.items() if _has_text(v) or (isinstance(v, list) and v)}
        if cleaned:
            reviewed_texts.append(cleaned)
    texts = {
        "title": title,
        "subTitle": _first_title_info(entry).get("subTitle"),
        "description": _first_title_info(entry).get("description"),
        **{f"{field}.{number}": item.get(field)
           for number, item in enumerate(_title_versions(entry), start=1)
           for field in ("title", "subTitle", "description")},
        "agents": [{"name": agent["name"], "termsOfAddress": _terms(agent), "dates": next(iter(_dates(agent)), None),
                    "descriptions": _descriptions(agent), "affiliations": _affiliations(agent)}
                   for agent in _agents(entry)],
        "etal": entry.get("etal"),
        "authorCipher": entry.get("authorCipher"),
        "designation": entry.get("designation"),
        "partNumber": entry.get("partNumber"),
        "pageReference": entry.get("pageReference"),
        "reviewedWorks": reviewed_texts,
    }
    return {field: text for field, text in texts.items() if _has_text(text) or (isinstance(text, list) and text)}


def _has_text(text: Any) -> bool:
    return isinstance(text, str) and bool(text.strip())


def alto_text(words) -> str:
    """A page's ALTO text: a line per TextLine, a blank line between blocks."""
    lines: list[str] = []
    current_line = current_block = object()
    for word in words:
        if word.block_index != current_block and lines:
            lines.append("")
        if word.line_index != current_line or word.block_index != current_block:
            lines.append(word.text)
        else:
            lines[-1] += " " + word.text
        current_line, current_block = word.line_index, word.block_index
    return "\n".join(lines)


# The values the prompt repeats on purpose within one entry, which the
# aligner gives words to once: a person in two roles with their terms of
# address and life dates, a description or an affiliation printed once for
# several persons. An unmatched one takes the match of its identical value in
# the same entry (copy_identical_paths); a name expanded from a ditto mark in
# another entry is not printed there and stays unmatched.
_COPIED_PATHS = ("entries[i].agents[*].name", "entries[i].agents[*].termsOfAddress[*]", "entries[i].agents[*].dates",
                 "entries[i].agents[*].descriptions[*]", "entries[i].agents[*].affiliations[*]")

# The values printed inside the words of another value of their entry: the
# part number in the designation ("3" of "Kapitola 3"), an author named
# inside the title ("Erbenova" of "Erbenova Kytice"), an affiliation in its
# agent's description. One whose text is in its container's text is located
# within the container's words (inside_paths), as a word goes to one value
# only.
_INSIDE_PATHS = {
    "entries[i].partNumber": "entries[i].designation",
    "entries[i].agents[*].name": ["entries[i].title", "entries[i].subTitle"],
    "entries[i].agents[a].affiliations[*]": "entries[i].agents[a].descriptions[*]",
    "entries[i].reviewedWorks[w].title": "entries[i].reviewedWorks[w].citation",
    "entries[i].reviewedWorks[w].subTitle": "entries[i].reviewedWorks[w].citation",
    "entries[i].reviewedWorks[w].agents[*].name": "entries[i].reviewedWorks[w].citation",
}


def _text_aligner(*, reorder_columns: bool):
    from text_geometry_aligner import (
        ColumnReadingOrder, CPSATCandidateSelector, OrderedGroupsCandidateGenerator, TextAligner,
    )
    from text_geometry_aligner.normalization import TextNormalizationPipeline
    from text_geometry_aligner.text_matching.candidate_generators import (
        AnchoredFuzzyTextCandidateGenerator,
        CompositeCandidateGenerator,
        ExactTextCandidateGenerator,
        FuzzyCandidateConfig,
    )

    return TextAligner(
        candidate_generator=OrderedGroupsCandidateGenerator(
            CompositeCandidateGenerator((
                ExactTextCandidateGenerator(),
                AnchoredFuzzyTextCandidateGenerator(FuzzyCandidateConfig()),
            )),
            group_depth=2,
            reading_order=ColumnReadingOrder() if reorder_columns else None,
        ),
        candidate_selector=CPSATCandidateSelector(
            time_limit_seconds=_SELECTION_TIME_LIMIT_SECONDS,
            require_optimal=False,
        ),
        normalizer=TextNormalizationPipeline.from_optional_names(["lowercase", "strip-punctuation"]),
        min_similarity=0.5,
        copy_identical_paths=_COPIED_PATHS,
        inside_paths=_INSIDE_PATHS,
    )
