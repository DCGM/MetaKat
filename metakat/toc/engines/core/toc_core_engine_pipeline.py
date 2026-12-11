from __future__ import annotations

import contextlib
import inspect
import logging
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from metakat.engine_config import require_known_keys
from metakat.toc.engines.core.toc_core_engine import TocCoreEngine
from metakat.toc.engines.core.models import (
    TocPageInput,
    TocEntryResult,
    TocResult,
)
from metakat.common.engines.registry import (
    EngineEntry,
    check_engine_requirements,
    resolve_engine_class,
)
from metakat.common.models import PageDimensions
from metakat.toc.engines.core.toc_alignment import (
    TocAlignmentEngine,
)
from metakat.toc.engines.core.toc_extraction import (
    TocExtractionEngine,
)
from metakat.toc.engines.core.toc_destination import (
    DestinationEntry,
    TocDestinationEngine,
)
from metakat.toc.engines.core.toc_pages import toc_pages_from_page_types
from metakat.page_number.engines.core.models import (
    PhysicalPageNumberEvidence,
)

logger = logging.getLogger(__name__)

# Stage implementations are named rather than imported, so a chapter pipeline
# only pays for the dependencies of the stages it actually selects.
_STAGE_ENGINES = {
    "extraction": {
        "toc_extraction_engine_yolo_alto": EngineEntry(
            module=(
                "metakat.toc.engines.core.toc_extraction"
                ".engine_yolo_alto"
            ),
            attribute="TocExtractionEngineYOLOALTO",
            requires=("ultralytics", "text_geometry_aligner"),
            extra="inference",
        ),
        "toc_extraction_engine_vlm_prompts": EngineEntry(
            module="metakat.toc.engines.core.toc_extraction.engine_vlm_prompts",
            attribute="TocExtractionEngineVLMPrompts",
            requires=("openai", "jsonschema", "jinja2", "text_geometry_aligner", "ortools"),
            extra="vlm",
        ),
        "toc_extraction_engine_vlm_windowed": EngineEntry(
            module="metakat.toc.engines.core.toc_extraction.engine_vlm_windowed",
            attribute="TocExtractionEngineVLMWindowed",
            requires=("openai", "jsonschema", "PIL", "text_geometry_aligner", "ortools"),
            extra="vlm",
        ),
    },
    "destination": {
        "toc_destination_engine_vlm_article_opening": EngineEntry(
            module="metakat.toc.engines.core.toc_destination.engine_vlm_article_opening",
            attribute="TocDestinationEngineVLMArticleOpening",
            requires=("openai", "jsonschema", "PIL", "text_geometry_aligner", "ortools"),
            extra="vlm",
        ),
        "toc_destination_engine_vlm_chapter_opening": EngineEntry(
            module="metakat.toc.engines.core.toc_destination.engine_vlm_chapter_opening",
            attribute="TocDestinationEngineVLMChapterOpening",
            requires=("openai", "jsonschema", "PIL", "text_geometry_aligner", "ortools"),
            extra="vlm",
        ),
        "toc_destination_engine_yolo_alto": EngineEntry(
            module=(
                "metakat.toc.engines.core.toc_destination"
                ".engine_yolo_alto"
            ),
            attribute="TocDestinationEngineYOLOALTO",
            requires=("ultralytics", "text_geometry_aligner"),
            extra="inference",
        ),
    },
    "alignment": {
        "toc_alignment_engine_fuzzy": EngineEntry(
            module=(
                "metakat.toc.engines.core.toc_alignment.engine_fuzzy"
            ),
            attribute="TocAlignmentEngineFuzzy",
            requires=("ortools",),
            extra="inference",
        ),
    },
}


def check_toc_pipeline_stages(config) -> None:
    """Verify every stage the chapter pipeline config selects is available."""
    for stage_name in _STAGE_ENGINES:
        check_engine_requirements(
            _STAGE_ENGINES[stage_name],
            _require_stage_config(config, stage_name),
            f"Chapter core config {stage_name!r}",
            f"{stage_name} engine",
        )


def _require_stage_config(config, stage_name: str):
    stage_config = config.get(stage_name)
    if not isinstance(stage_config, dict):
        raise ValueError(
            f"Chapter core config requires an object at {stage_name!r}"
        )
    return stage_config


class TocPipelineCoreEngine(TocCoreEngine):
    """Compose independently replaceable chapter-processing stages."""

    # The settings this engine accepts; the pipeline rejects any other before it runs.
    CONFIG_KEYS = frozenset({"name", "retry_missed_destinations", *_STAGE_ENGINES})

    def __init__(
        self,
        config,
        *,
        toc_extraction_engine: TocExtractionEngine | None = None,
        toc_destination_engine: TocDestinationEngine | None = None,
        toc_alignment_engine: TocAlignmentEngine | None = None,
    ):
        super().__init__(config)
        require_known_keys(self.config, self.CONFIG_KEYS, "TOC pipeline core config")
        retry_missed = self.config.get("retry_missed_destinations", True)
        if not isinstance(retry_missed, bool):
            raise ValueError("retry_missed_destinations must be a boolean")
        self.retry_missed_destinations = retry_missed
        self.toc_extraction_engine = (
            toc_extraction_engine
            or self._load_stage("extraction")
        )
        self.toc_destination_engine = (
            toc_destination_engine
            or self._load_stage("destination")
        )
        self.toc_alignment_engine = (
            toc_alignment_engine
            or self._load_stage("alignment")
        )

    def process(
        self,
        images: Sequence[str],
        alto_files: Sequence[str],
        page_numbers: Sequence[PhysicalPageNumberEvidence] | None = None,
        image_dimensions: Sequence[PageDimensions | None] | None = None,
        alto_dimensions: Sequence[PageDimensions | None] | None = None,
        page_types: Sequence[tuple[str, float] | None] | None = None,
    ) -> TocResult:
        pages = self._pair_pages(
            images,
            alto_files,
            image_dimensions,
            alto_dimensions,
            page_types,
        )
        external_destination_page_numbers = (
            self._external_destination_page_numbers(page_numbers)
        )
        external_page_number_count = (
            0
            if external_destination_page_numbers is None
            else len(external_destination_page_numbers)
        )
        logger.info(
            "Starting chapter pipeline: pages=%d, range=%r..%r, "
            "page_number_source=%s, available_page_numbers=%d",
            len(pages),
            None if not pages else pages[0].page_key,
            None if not pages else pages[-1].page_key,
            "external" if page_numbers is not None else "page analysis",
            external_page_number_count,
        )

        toc_pages = toc_pages_from_page_types(pages)
        if not toc_pages:
            logger.warning(
                "No TOC pages were classified as tableOfContents; "
                "stopping TOC pipeline before extraction and destination stages"
            )
            return TocResult(entries=())

        stage_started = time.perf_counter()
        logger.info(
            "Starting TOC extraction stage for pages=%s",
            [page.page_key for page in toc_pages],
        )
        reference_toc = self.toc_extraction_engine.process(toc_pages)
        logger.info(
            "Completed TOC extraction stage in %.3f s: roots=%d",
            time.perf_counter() - stage_started,
            len(reference_toc.entries),
        )
        if not reference_toc.entries:
            logger.info(
                "TOC extraction returned no entries; skipping destination "
                "and alignment stages"
            )
            return TocResult(entries=(), reports=reference_toc.reports)

        toc_page_keys = {page.page_key for page in toc_pages}
        destination_pages = tuple(
            page for page in pages if page.page_key not in toc_page_keys
        )
        destination_page_numbers = _filter_destination_page_numbers(
            external_destination_page_numbers,
            pages,
            toc_page_keys,
        )
        pages_by_key = {page.page_key: page for page in destination_pages}
        use_feedback_loop = (
            self.retry_missed_destinations
            and _supports_forced_destination(self.toc_destination_engine)
        )
        session_cm = (
            self.toc_destination_engine.session()
            if destination_pages and hasattr(self.toc_destination_engine, "session")
            else contextlib.nullcontext()
        )
        reports = [*reference_toc.reports]
        logger.info(
            "Destination page-number evidence for TOC alignment: "
            "source=%s, status=%s",
            "internally detected"
            if external_destination_page_numbers is None
            else "externally supplied",
            _evidence_capability_status(destination_page_numbers),
        )
        with session_cm:
            destination_entries: tuple[DestinationEntry, ...] | None = None
            attempted: dict[str, int] = {}
            has_run_destination = False
            aligned_toc: TocResult | None = None
            iteration = 0
            while True:
                iteration += 1
                next_min_items: dict[str, int] = {}
                if has_run_destination or use_feedback_loop:
                    logger.info(
                        "Passing all %d document page(s) and %d selected TOC page(s) "
                        "to TOC alignment (iteration %d); destination_entries=%s, "
                        "destination_page_numbers=%s",
                        len(pages),
                        len(toc_page_keys),
                        iteration,
                        _evidence_capability_status(destination_entries),
                        _evidence_capability_status(destination_page_numbers),
                    )
                    stage_started = time.perf_counter()
                    logger.info("Starting TOC alignment stage (iteration %d)", iteration)
                    aligned_toc = self.toc_alignment_engine.process(
                        pages=pages,
                        toc_pages=toc_pages,
                        reference_toc=reference_toc,
                        destination_entries=destination_entries,
                        destination_page_numbers=destination_page_numbers,
                    )
                    logger.info(
                        "Completed TOC alignment stage (iteration %d) in %.3f s: "
                        "root_entries=%d, total_entries=%d",
                        iteration,
                        time.perf_counter() - stage_started,
                        len(aligned_toc.entries),
                        _count_resolved_entries(aligned_toc.entries),
                    )
                    if has_run_destination and (
                        not use_feedback_loop or destination_entries is None
                    ):
                        break
                    next_min_items = {
                        key: count
                        for key, count in _missed_destination_pages(
                            aligned_toc.entries,
                            destination_entries or (),
                            toc_page_keys,
                            attempted,
                        ).items()
                        if key in pages_by_key
                    }

                if not has_run_destination:
                    target_pages = destination_pages
                else:
                    target_pages = tuple(pages_by_key[key] for key in next_min_items)
                    if not target_pages:
                        break

                attempted.update(next_min_items)
                stage_started = time.perf_counter()
                if use_feedback_loop:
                    logger.info(
                        "Starting TOC destination stage (iteration %d) on %d page(s) "
                        "(enforcing %d proposed page(s): %s)",
                        iteration,
                        len(target_pages),
                        len(next_min_items),
                        next_min_items,
                    )
                    destination_result = self.toc_destination_engine.process(
                        target_pages,
                        min_items_by_page=next_min_items,
                    )
                else:
                    logger.info(
                        "Starting TOC destination stage for %d non-TOC page(s)",
                        len(target_pages),
                    )
                    destination_result = self.toc_destination_engine.process(target_pages)
                logger.info(
                    "Completed TOC destination stage (iteration %d) in %.3f s: "
                    "destination_entries=%s",
                    iteration,
                    time.perf_counter() - stage_started,
                    _evidence_capability_status(destination_result.entries),
                )
                reports.extend(destination_result.reports)
                if (
                    not has_run_destination
                    and destination_result.entries is None
                    and external_destination_page_numbers is None
                ):
                    raise ValueError(
                        "The three-stage TOC pipeline requires the destination stage "
                        "or external input to supply destination-entry or "
                        "destination-page-number evidence"
                    )
                iteration_entries = _filter_destination_entries(
                    destination_result.entries,
                    pages,
                    toc_page_keys,
                )
                if not has_run_destination:
                    destination_entries = iteration_entries
                    has_run_destination = True
                else:
                    if not iteration_entries:
                        break
                    assert destination_entries is not None
                    destination_entries = _merge_destination_entries(
                        destination_entries,
                        iteration_entries,
                    )

        assert aligned_toc is not None
        if reports:
            aligned_toc = replace(aligned_toc, reports=tuple(reports))
        return self._prune_titleless_entries(aligned_toc)

    @staticmethod
    def _prune_titleless_entries(toc: TocResult) -> TocResult:
        pruned_count = 0

        def prune(
            entries: Sequence[TocEntryResult],
        ) -> tuple[TocEntryResult, ...]:
            nonlocal pruned_count
            retained: list[TocEntryResult] = []
            for entry in entries:
                children = prune(entry.children)
                if (
                    entry.title_toc_page is None
                    and not entry.reviewed_works_toc_page
                    and (
                        entry.destination is None
                        or (
                            entry.destination.title is None
                            and not entry.destination.reviewed_works
                        )
                    )
                ):
                    pruned_count += 1
                    retained.extend(children)
                    continue
                if children == entry.children:
                    retained.append(entry)
                else:
                    retained.append(replace(entry, children=children))
            return tuple(retained)

        entries = prune(toc.entries)
        if pruned_count == 0:
            return toc
        logger.info(
            "Pruned %d titleless TOC entry/entries from the TOC "
            "pipeline result and promoted their retained children",
            pruned_count,
        )
        return replace(toc, entries=entries)

    def _load_stage(self, stage_name: str):
        stage_config = _require_stage_config(self.config, stage_name)
        engine_class, _ = resolve_engine_class(
            _STAGE_ENGINES[stage_name],
            stage_config,
            f"Chapter core config {stage_name!r}",
            f"{stage_name} engine",
        )
        # The stage engine receives the caller's own mapping, as it did before
        # the registry was introduced; resolve_engine_class returns a deepcopy.
        return engine_class(stage_config)

    @staticmethod
    def _pair_pages(
        images: Sequence[str],
        alto_files: Sequence[str],
        image_dimensions: Sequence[PageDimensions | None] | None = None,
        alto_dimensions: Sequence[PageDimensions | None] | None = None,
        page_types: Sequence[tuple[str, float] | None] | None = None,
    ) -> tuple[TocPageInput, ...]:
        image_paths = tuple(Path(path) for path in images)
        supplied_page_types = None if page_types is None else tuple(page_types)
        if supplied_page_types is not None and len(supplied_page_types) != len(image_paths):
            raise ValueError(
                "Page-type inputs must have the same length as images: "
                f"{len(supplied_page_types)} != {len(image_paths)}"
            )
        alto_paths = tuple(Path(path) for path in alto_files)
        supplied_image_dimensions = (
            None if image_dimensions is None else tuple(image_dimensions)
        )
        supplied_alto_dimensions = (
            None if alto_dimensions is None else tuple(alto_dimensions)
        )
        for option_name, dimensions in (
            ("Image-dimension", supplied_image_dimensions),
            ("ALTO-dimension", supplied_alto_dimensions),
        ):
            if dimensions is not None and len(dimensions) != len(image_paths):
                raise ValueError(
                    f"{option_name} inputs must have the same length as "
                    f"images: {len(dimensions)} != {len(image_paths)}"
                )
            if dimensions is not None:
                for position, item in enumerate(dimensions):
                    if item is not None and not isinstance(
                        item,
                        PageDimensions,
                    ):
                        raise TypeError(
                            f"{option_name} inputs must contain only "
                            "PageDimensions or None; item "
                            f"{position} is {type(item).__name__}"
                        )
        for path in (*image_paths, *alto_paths):
            if not path.is_file():
                raise FileNotFoundError(f"Chapter pipeline input not found: {path}")

        images_by_stem = _unique_by_stem(image_paths, "image")
        altos_by_stem = _unique_by_stem(alto_paths, "ALTO")
        missing_altos = images_by_stem.keys() - altos_by_stem.keys()
        missing_images = altos_by_stem.keys() - images_by_stem.keys()
        if missing_altos or missing_images:
            details = []
            if missing_altos:
                details.append(
                    "missing ALTO for " + ", ".join(sorted(missing_altos))
                )
            if missing_images:
                details.append(
                    "missing image for " + ", ".join(sorted(missing_images))
                )
            raise ValueError("Cannot pair chapter inputs: " + "; ".join(details))

        return tuple(
            TocPageInput(
                page_key=image_path.stem,
                position=position,
                image_path=image_path,
                alto_path=altos_by_stem[image_path.stem],
                image_dimensions=(
                    None
                    if supplied_image_dimensions is None
                    else supplied_image_dimensions[position]
                ),
                alto_dimensions=(
                    None
                    if supplied_alto_dimensions is None
                    else supplied_alto_dimensions[position]
                ),
                page_type=(
                    None
                    if supplied_page_types is None or supplied_page_types[position] is None
                    else supplied_page_types[position][0]
                ),
                page_type_confidence=(
                    None
                    if supplied_page_types is None or supplied_page_types[position] is None
                    else supplied_page_types[position][1]
                ),
            )
            for position, image_path in enumerate(image_paths)
        )

    @staticmethod
    def _external_destination_page_numbers(
        page_numbers: Sequence[PhysicalPageNumberEvidence] | None,
    ) -> tuple[PhysicalPageNumberEvidence, ...] | None:
        if page_numbers is None:
            return None
        supplied_page_numbers = tuple(page_numbers)
        for position, page_number in enumerate(supplied_page_numbers):
            if not isinstance(page_number, PhysicalPageNumberEvidence):
                raise TypeError(
                    "Page-number inputs must contain only "
                    "PhysicalPageNumberEvidence; "
                    f"item {position} is {type(page_number).__name__}"
                )
        return supplied_page_numbers


def _unique_by_stem(
    paths: Sequence[Path],
    kind: str,
) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for path in paths:
        if path.stem in result:
            raise ValueError(
                f"{kind} inputs must have unique stems: "
                f"{result[path.stem]} and {path}"
            )
        result[path.stem] = path
    return result


def _count_resolved_entries(entries) -> int:
    return sum(
        1 + _count_resolved_entries(entry.children)
        for entry in entries
    )


def _evidence_capability_status(evidence: Sequence | None) -> str:
    if evidence is None:
        return "unavailable"
    if not evidence:
        return "implemented-empty"
    return f"implemented(count={len(evidence)})"


def _supports_forced_destination(engine: TocDestinationEngine) -> bool:
    process_fn = getattr(engine, "process", None)
    if process_fn is None:
        return False
    try:
        params = inspect.signature(process_fn).parameters
    except (TypeError, ValueError):
        return False
    return "min_items_by_page" in params


def _missed_destination_pages(
    entries: Sequence[TocEntryResult],
    current_entries: Sequence[DestinationEntry],
    toc_page_keys: set[str],
    attempted: dict[str, int],
) -> dict[str, int]:
    """Return `{page_key: min_items}` for aligned pages needing another destination pass.

    A page is queued with `min_items = total_aligned[page_key]` when:
    1. `current_proposals[page_key] < total_aligned[page_key]` (which implies
       at least one aligned TOC entry on the page has `destination is None`), and
    2. `total_aligned[page_key] > attempted.get(page_key, 0)` (not already
       forced at this count in an earlier iteration).
    """
    total_aligned: Counter[str] = Counter()
    order: list[str] = []

    def visit(items: Sequence[TocEntryResult]) -> None:
        for entry in items:
            page_key = entry.page_start_key
            if page_key is not None and page_key not in toc_page_keys:
                if page_key not in total_aligned:
                    order.append(page_key)
                total_aligned[page_key] += 1
            if entry.children:
                visit(entry.children)

    visit(entries)
    current_counts: Counter[str] = Counter(
        page_key
        for item in current_entries
        if (page_key := item.resolved_page_key()) is not None
    )
    return {
        page_key: total_aligned[page_key]
        for page_key in order
        if current_counts[page_key] < total_aligned[page_key]
        and total_aligned[page_key] > attempted.get(page_key, 0)
    }


def _merge_destination_entries(
    existing_entries: Sequence[DestinationEntry],
    new_entries: Sequence[DestinationEntry],
) -> tuple[DestinationEntry, ...]:
    """Merge newly recovered entries into existing ones, replacing entries on re-read pages."""
    replaced_pages = {
        page_key
        for item in new_entries
        if (page_key := item.resolved_page_key()) is not None
    }
    kept = [
        item
        for item in existing_entries
        if item.resolved_page_key() not in replaced_pages
    ]
    return tuple([*kept, *new_entries])


def _filter_destination_entries(
    evidence: Sequence[DestinationEntry] | None,
    pages: Sequence[TocPageInput],
    toc_page_keys: set[str],
) -> tuple[DestinationEntry, ...] | None:
    if evidence is None:
        return None
    known_page_keys = {page.page_key for page in pages}
    filtered = []
    for item in evidence:
        page_key = item.resolved_page_key()
        if page_key not in known_page_keys:
            raise ValueError(
                "Destination entry evidence refers to an unknown page_key: "
                f"{page_key!r}"
            )
        if page_key not in toc_page_keys:
            filtered.append(item)
    return tuple(filtered)


def _filter_destination_page_numbers(
    evidence: Sequence[PhysicalPageNumberEvidence] | None,
    pages: Sequence[TocPageInput],
    toc_page_keys: set[str],
) -> tuple[PhysicalPageNumberEvidence, ...] | None:
    if evidence is None:
        return None
    known_page_keys = {page.page_key for page in pages}
    seen_page_keys: set[str] = set()
    filtered = []
    for item in evidence:
        if item.page_key not in known_page_keys:
            raise ValueError(
                "Destination page-number evidence refers to an unknown "
                f"page_key: {item.page_key!r}"
            )
        if item.page_key in seen_page_keys:
            raise ValueError(
                "Destination page-number evidence contains duplicate "
                f"page_key: {item.page_key!r}"
            )
        seen_page_keys.add(item.page_key)
        if item.page_key not in toc_page_keys:
            filtered.append(item)
    return tuple(filtered)
