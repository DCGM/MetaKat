from __future__ import annotations

import logging
import time
from dataclasses import replace
from pathlib import Path
from typing import Sequence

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
from metakat.toc.engines.core.toc_page_analysis import (
    DestinationPageEvidence,
    TocPageAnalysisEngine,
    TocPageAnalysisResult,
)
from metakat.toc.engines.core.physical_page_numbers.models import (
    PhysicalPageNumberEvidence,
)

logger = logging.getLogger(__name__)

# Stage implementations are named rather than imported, so a chapter pipeline
# only pays for the dependencies of the stages it actually selects.
_STAGE_ENGINES = {
    "page_analysis": {
        "toc_page_analysis_engine_vlm_article_opening": EngineEntry(
            module="metakat.toc.engines.core.toc_page_analysis.engine_vlm_article_opening",
            attribute="TocPageAnalysisEngineVLMArticleOpening",
            requires=("openai", "jsonschema", "PIL", "text_geometry_aligner", "ortools"),
            extra="vlm",
        ),
        "toc_page_analysis_engine_yolo_alto": EngineEntry(
            module=(
                "metakat.toc.engines.core.toc_page_analysis"
                ".engine_yolo_alto"
            ),
            attribute="TocPageAnalysisEngineYOLOALTO",
            requires=("ultralytics", "text_geometry_aligner"),
            extra="inference",
        ),
    },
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

    def __init__(
        self,
        config,
        *,
        toc_page_analysis_engine: TocPageAnalysisEngine | None = None,
        toc_extraction_engine: TocExtractionEngine | None = None,
        toc_alignment_engine: TocAlignmentEngine | None = None,
    ):
        super().__init__(config)
        self.toc_page_analysis_engine = (
            toc_page_analysis_engine
            or self._load_stage("page_analysis")
        )
        self.toc_extraction_engine = (
            toc_extraction_engine
            or self._load_stage("extraction")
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

        stage_started = time.perf_counter()
        logger.info("Starting chapter page analysis stage")
        analysis = self.toc_page_analysis_engine.process(pages)
        logger.info(
            "Completed chapter page analysis stage in %.3f s: "
            "toc_pages=%d, destination_titles=%s, "
            "destination_page_numbers=%s",
            time.perf_counter() - stage_started,
            len(analysis.toc_pages),
            _evidence_capability_status(analysis.destination_chapters),
            _evidence_capability_status(
                analysis.destination_page_numbers
            ),
        )
        _validate_toc_pages(analysis.toc_pages, pages)
        effective_destination_page_numbers = (
            analysis.destination_page_numbers
            if external_destination_page_numbers is None
            else external_destination_page_numbers
        )
        if (
            analysis.destination_chapters is None
            and effective_destination_page_numbers is None
        ):
            raise ValueError(
                "The three-stage chapter pipeline requires stage 1 or "
                "external input to implement destination-title or "
                "destination-page-number evidence"
            )
        if not analysis.toc_pages:
            logger.warning(
                "No TOC pages were selected during page analysis; "
                "stopping chapter pipeline before chapter extraction and "
                "alignment"
            )
            return TocResult(chapters=())

        stage_started = time.perf_counter()
        logger.info(
            "Starting chapter extraction stage for pages=%s",
            [page.page_key for page in analysis.toc_pages],
        )
        reference_toc = self.toc_extraction_engine.process(
            analysis.toc_pages
        )
        logger.info(
            "Completed chapter extraction stage in %.3f s: roots=%d",
            time.perf_counter() - stage_started,
            len(reference_toc.chapters),
        )
        toc_page_keys = {
            page.page_key for page in analysis.toc_pages
        }
        if analysis.propose_destinations is not None and reference_toc.chapters:
            proposals, reports = analysis.propose_destinations(
                tuple(page for page in pages if page.page_key not in toc_page_keys),
            )
            analysis = replace(analysis, destination_chapters=proposals,
                               reports=(*analysis.reports, *reports))
        destination_chapters = _filter_destination_chapters(
            analysis.destination_chapters,
            pages,
            toc_page_keys,
        )
        destination_page_numbers = _filter_destination_page_numbers(
            effective_destination_page_numbers,
            pages,
            toc_page_keys,
        )
        logger.info(
            "Destination page-number evidence for chapter alignment: "
            "source=%s, status=%s",
            "internally detected"
            if external_destination_page_numbers is None
            else "externally supplied",
            _evidence_capability_status(destination_page_numbers),
        )

        logger.info(
            "Passing all %d document page(s) and %d selected TOC page(s) "
            "to chapter alignment; destination_titles=%s, "
            "destination_page_numbers=%s",
            len(pages),
            len(toc_page_keys),
            _evidence_capability_status(destination_chapters),
            _evidence_capability_status(destination_page_numbers),
        )

        stage_started = time.perf_counter()
        logger.info("Starting chapter alignment stage")
        aligned_toc = self.toc_alignment_engine.process(
            pages=pages,
            toc_pages=analysis.toc_pages,
            reference_toc=reference_toc,
            destination_chapters=destination_chapters,
            destination_page_numbers=destination_page_numbers,
        )
        logger.info(
            "Completed chapter alignment stage in %.3f s: root_chapters=%d, "
            "total_chapters=%d",
            time.perf_counter() - stage_started,
            len(aligned_toc.chapters),
            _count_resolved_chapters(aligned_toc.chapters),
        )
        reports = (*reference_toc.reports, *analysis.reports)
        if reports:
            aligned_toc = replace(aligned_toc, reports=reports)
        return self._prune_titleless_chapters(aligned_toc)

    @staticmethod
    def _prune_titleless_chapters(toc: TocResult) -> TocResult:
        pruned_count = 0

        def prune(
            chapters: Sequence[TocEntryResult],
        ) -> tuple[TocEntryResult, ...]:
            nonlocal pruned_count
            retained: list[TocEntryResult] = []
            for chapter in chapters:
                children = prune(chapter.children)
                if (
                    chapter.title_toc_page is None
                    and not chapter.reviewed_works_toc_page
                    and (
                        chapter.destination is None
                        or (
                            chapter.destination.title is None
                            and not chapter.destination.reviewed_works
                        )
                    )
                ):
                    pruned_count += 1
                    retained.extend(children)
                    continue
                if children == chapter.children:
                    retained.append(chapter)
                else:
                    retained.append(replace(chapter, children=children))
            return tuple(retained)

        chapters = prune(toc.chapters)
        if pruned_count == 0:
            return toc
        logger.info(
            "Pruned %d titleless chapter entry/entries from the chapter "
            "pipeline result and promoted their retained children",
            pruned_count,
        )
        return replace(toc, chapters=chapters)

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


def _count_resolved_chapters(chapters) -> int:
    return sum(
        1 + _count_resolved_chapters(chapter.children)
        for chapter in chapters
    )


def _evidence_capability_status(evidence: Sequence | None) -> str:
    if evidence is None:
        return "unavailable"
    if not evidence:
        return "implemented-empty"
    return f"implemented(count={len(evidence)})"


def _validate_toc_pages(
    toc_pages: Sequence[TocPageInput],
    pages: Sequence[TocPageInput],
) -> None:
    known_page_keys = {page.page_key for page in pages}
    seen_page_keys: set[str] = set()
    for page in toc_pages:
        if page.page_key not in known_page_keys:
            raise ValueError(
                "Chapter page analysis returned an unknown page_key: "
                f"{page.page_key!r}"
            )
        if page.page_key in seen_page_keys:
            raise ValueError(
                "Chapter page analysis returned a duplicate page_key: "
                f"{page.page_key!r}"
            )
        seen_page_keys.add(page.page_key)


def _filter_destination_chapters(
    evidence: Sequence[DestinationPageEvidence] | None,
    pages: Sequence[TocPageInput],
    toc_page_keys: set[str],
) -> tuple[DestinationPageEvidence, ...] | None:
    if evidence is None:
        return None
    known_page_keys = {page.page_key for page in pages}
    filtered = []
    for item in evidence:
        page_key = item.resolved_page_key()
        if page_key not in known_page_keys:
            raise ValueError(
                "Destination title evidence refers to an unknown page_key: "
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
