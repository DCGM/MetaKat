from __future__ import annotations

import copy
import logging
import os
from pathlib import Path
from typing import List, Tuple
from uuid import UUID, uuid4

from metakat.common.aux.document_groups import (
    LowestDocumentGroup,
    lowest_document_groups,
)
from metakat.toc.engines.bind.toc_bind_engine import TocBindEngine
from metakat.toc.engines.core.models import (
    TocAgent,
    TocPageNumberEvidence,
    TocPageNumberKind,
    TocEntryResult,
    TocResult,
)
from metakat.common.models import (
    AgentRole,
    BoundingBox,
    DetectionEvidence,
    PageDimensions,
)
from metakat.page_number.engines.core.models import (
    PhysicalPageNumberEvidence,
)
from metakat.page_number.engines.core.page_number_parsers import (
    DecoratedPageNumberParser,
)
from metakat.schemas.base_objects import (
    AgentValue,
    DocumentType,
    GroupType,
    MetakatAltoRefs,
    MetakatChapter,
    MetakatElement,
    MetakatGroup,
    MetakatIO,
    MetakatPage,
    TitleValue,
    Value,
)

logger = logging.getLogger(__name__)


class TocBindEngineBase(TocBindEngine):
    part_class = MetakatChapter
    part_type = DocumentType.CHAPTER.value
    use_page_numbers_without_geometry = False

    def _destination_title(self, resolved: TocEntryResult):
        return None if resolved.destination is None else resolved.destination.title

    def _destination_fields(self, resolved: TocEntryResult, new_value):
        destination = resolved.destination
        if destination is None:
            return {}, []

        fields = {}
        groups = []

        def add(field, evidence, value_type=None, **attributes):
            if evidence is None:
                return None
            args = (value_type,) if value_type is not None else ()
            value = new_value(evidence, evidence.text, *args, **attributes)
            fields.setdefault(field, []).append(value)
            return value.id

        add("partNumber", destination.part_number)

        for version in destination.parallel_titles:
            members = [
                member
                for member in (
                    add("title", version.title, TitleValue, translated=True),
                    add("subTitle", version.subtitle, TitleValue, translated=True),
                    add("partNumber", version.part_number),
                )
                if member is not None
            ]
            if len(members) > 1:
                groups.append(MetakatGroup(type=GroupType.TITLE_INFO, members=members))

        return fields, groups

    def process(
        self,
        batch_dir: str,
        metakat_io: MetakatIO,
    ) -> MetakatIO:
        metakat_io = copy.deepcopy(metakat_io)
        image_mapping = metakat_io.page_to_image_mapping or {}
        alto_mapping = metakat_io.page_to_alto_mapping or {}
        if metakat_io.detection_to_bbox is None:
            metakat_io.detection_to_bbox = {}
        if metakat_io.detection_to_page_mapping is None:
            metakat_io.detection_to_page_mapping = {}

        groups = self._document_groups(metakat_io)
        logger.info(
            "Starting chapter binding for %d lowest-level document(s)",
            len(groups),
        )
        for group in groups:
            processable_pages = [
                page
                for page in group.pages
                if page.id in image_mapping and page.id in alto_mapping
            ]
            skipped = len(group.pages) - len(processable_pages)
            if skipped:
                logger.warning(
                    "Skipping %d page(s) without both image and ALTO "
                    "mappings in %s %s",
                    skipped,
                    group.container.type,
                    group.container.id,
                )
            if not processable_pages:
                logger.warning(
                    "Skipping chapter processing for %s %s because it has "
                    "no pages with both image and ALTO mappings",
                    group.container.type,
                    group.container.id,
                )
                continue

            images = [
                os.path.join(batch_dir, image_mapping[page.id])
                for page in processable_pages
            ]
            alto_files = [
                os.path.join(batch_dir, alto_mapping[page.id])
                for page in processable_pages
            ]
            logger.info(
                "Processing %d page(s) from %s %s with chapter core engine: "
                "batch_index_range=%s..%s, page_index_range=%s..%s",
                len(processable_pages),
                group.container.type,
                group.container.id,
                processable_pages[0].batch_index,
                processable_pages[-1].batch_index,
                next(
                    (
                        page.pageIndex
                        for page in processable_pages
                        if page.pageIndex is not None
                    ),
                    None,
                ),
                next(
                    (
                        page.pageIndex
                        for page in reversed(processable_pages)
                        if page.pageIndex is not None
                    ),
                    None,
                ),
            )
            page_by_key = self._page_by_image_key(
                processable_pages,
                image_mapping,
            )
            page_key_by_id = {
                page.id: page_key for page_key, page in page_by_key.items()
            }
            existing_page_numbers = tuple(
                evidence
                for page in processable_pages
                if (
                    evidence := self._physical_page_number_from_metakat(
                        page,
                        page_key_by_id[page.id],
                        metakat_io,
                    )
                )
                is not None
            )
            logger.info(
                "Chapter core input for %s %s contains %d externally "
                "supplied page number(s)",
                group.container.type,
                group.container.id,
                len(existing_page_numbers),
            )
            image_dimensions = tuple(
                None
                if page.imageDim is None
                else PageDimensions(
                    width=page.imageDim.width,
                    height=page.imageDim.height,
                )
                for page in processable_pages
            )
            alto_dimensions = tuple(
                None
                if page.altoDim is None
                else PageDimensions(
                    width=page.altoDim.width,
                    height=page.altoDim.height,
                )
                for page in processable_pages
            )
            core_options = {
                "page_numbers": (
                    existing_page_numbers if existing_page_numbers else None
                ),
            }
            if any(value is not None for value in image_dimensions):
                core_options["image_dimensions"] = image_dimensions
            if any(value is not None for value in alto_dimensions):
                core_options["alto_dimensions"] = alto_dimensions
            # What the page-type stage found decides the TOC pages.
            page_types = tuple(
                None
                if page.pageType is None
                else (
                    getattr(page.pageType.text, "value", page.pageType.text),
                    page.pageType.confidence,
                )
                for page in processable_pages
            )
            if any(value is not None for value in page_types):
                core_options["page_types"] = page_types
            core_result = self.core_engine.process(
                images,
                alto_files,
                **core_options,
            )
            flat_result = _flatten_resolved_chapters(core_result.entries)
            logger.info(
                "Chapter core result for %s %s: roots=%d, chapters=%d, "
                "resolved_starts=%d, unresolved_starts=%d, resolved_ends=%d",
                group.container.type,
                group.container.id,
                len(core_result.entries),
                len(flat_result),
                sum(chapter.page_start_key is not None for chapter in flat_result),
                sum(chapter.page_start_key is None for chapter in flat_result),
                sum(chapter.page_end_key is not None for chapter in flat_result),
            )
            new_elements, bbox_by_id, page_by_detection, alto_by_id = (
                self.extract_metakat_elements_from_pipeline(
                    core_result,
                    page_by_key,
                    container_id=group.container.id,
                )
            )
            logger.info(
                "%s pipeline returned %d %s(s) for %s %s",
                self.part_type.capitalize(),
                len(new_elements),
                self.part_type,
                group.container.type,
                group.container.id,
            )
            self._insert_elements_after_container(
                metakat_io.elements,
                container_id=group.container.id,
                new_elements=new_elements,
            )
            metakat_io.detection_to_bbox.update(bbox_by_id)
            metakat_io.detection_to_page_mapping.update(page_by_detection)
            if alto_by_id:
                metakat_io.detection_to_alto = {**(metakat_io.detection_to_alto or {}), **alto_by_id}
            # A call concerned the TOC pages it sent and the document they list.
            reports = [
                report.to_metakat([page_by_key[key].id for key in report.page_keys], stage=self.part_type,
                                  engine=metakat_io.engine, also=[group.container.id])
                for report in core_result.reports
            ]
            if reports:
                metakat_io.vlm_processing_reports = [*(metakat_io.vlm_processing_reports or []), *reports]
        return metakat_io

    @staticmethod
    def _insert_elements_after_container(
        elements: list[MetakatElement],
        *,
        container_id: UUID,
        new_elements: list[MetakatElement],
    ) -> None:
        if not new_elements:
            return
        try:
            container_index = next(
                index
                for index, element in enumerate(elements)
                if element.id == container_id
            )
        except StopIteration as error:
            raise ValueError(
                "Cannot insert chapters after missing document container: "
                f"{container_id}"
            ) from error
        insertion_index = container_index + 1
        elements[insertion_index:insertion_index] = new_elements

    @classmethod
    def _physical_page_number_from_metakat(
        cls,
        page: MetakatPage,
        page_key: str,
        metakat_io: MetakatIO,
    ) -> PhysicalPageNumberEvidence | None:
        if page.pageNumber is None:
            return None
        detection_id = page.pageNumber.id
        bbox = (metakat_io.detection_to_bbox or {}).get(detection_id)
        if bbox is None and not cls.use_page_numbers_without_geometry:
            logger.warning(
                "Page %r has page-number evidence %s without geometry; "
                "omitting it from chapter-core input",
                page_key,
                detection_id,
            )
            return None
        return DecoratedPageNumberParser.create(
            page_key=page_key,
            text=page.pageNumber.text,
            confidence=page.pageNumber.confidence,
            bbox=None if bbox is None else BoundingBox(*bbox),
        )

    @staticmethod
    def _document_groups(
        metakat_io: MetakatIO,
    ) -> list[LowestDocumentGroup]:
        # The biblio stage attaches every page to an issue or volume; this
        # binder only reads those units and never creates one. Pages without
        # a unit can only come from an input MetakatIO, and are left out.
        groups = []
        for group in lowest_document_groups(metakat_io, log=logger):
            if group.synthetic:
                logger.warning(
                    "Skipping %d page(s) that belong to no issue or volume",
                    len(group.pages),
                )
                continue
            groups.append(group)
        return groups

    @staticmethod
    def _page_by_image_key(
        pages: List[MetakatPage],
        image_mapping: dict,
    ) -> dict[str, MetakatPage]:
        result: dict[str, MetakatPage] = {}
        page_by_id = {page.id: page for page in pages}
        for page_id, image_filename in image_mapping.items():
            if page_id not in page_by_id:
                continue
            page_key = Path(image_filename).stem
            if page_key in result:
                raise ValueError(
                    f"Page image mappings must have unique stems: {page_key}"
                )
            result[page_key] = page_by_id[page_id]
        return result

    def extract_metakat_elements_from_pipeline(
        self,
        result: TocResult,
        page_by_key: dict[str, MetakatPage],
        *,
        container_id: UUID,
    ) -> Tuple[List[MetakatElement], dict, dict, dict]:
        elements: list[MetakatElement] = []
        bbox_by_id: dict[UUID, tuple[float, float, float, float]] = {}
        page_by_detection: dict[UUID, UUID] = {}
        alto_by_id: dict[UUID, MetakatAltoRefs] = {}

        def page_index_entries(
            page: MetakatPage | None,
        ) -> list[tuple[int, UUID]] | None:
            # One scan run, so one entry, carrying its own id.
            if page is None or page.pageIndex is None:
                return None
            return [(page.pageIndex, uuid4())]

        def new_value(evidence: DetectionEvidence, text: str, value_type: type[Value] = Value, **fields) -> Value:
            # Every value gets its own id; values read from one region share
            # its geometry, page and ALTO elements. The value is in the
            # language of its reading.
            source_page = page_by_key.get(evidence.page_key)
            if source_page is None:
                raise ValueError(
                    f"Detection evidence refers to unknown page key: "
                    f"{evidence.page_key}"
                )
            value_id = uuid4()
            if evidence.bbox is not None:
                bbox_by_id[value_id] = (
                    evidence.bbox.x,
                    evidence.bbox.y,
                    evidence.bbox.width,
                    evidence.bbox.height,
                )
            page_by_detection[value_id] = source_page.id
            if not evidence.alto.is_empty():
                alto_by_id[value_id] = MetakatAltoRefs(
                    blocks=list(evidence.alto.blocks),
                    lines=list(evidence.alto.lines),
                    words=list(evidence.alto.words),
                )
            return value_type(text=text, confidence=evidence.confidence, id=value_id, lang=evidence.lang, **fields)

        def bind_evidence(
            evidence: DetectionEvidence | None,
        ) -> list[Value] | None:
            # A one-element list: the schema's fields are lists, and the
            # chapter core yields at most one reading per field.
            if evidence is None:
                return None
            return [new_value(evidence, evidence.text)]

        def bind_title(
            evidence: DetectionEvidence | None, translated: bool | None,
        ) -> list[Value] | None:
            # A title or subtitle, with whether its version is a parallel one.
            if evidence is None:
                return None
            return [new_value(evidence, evidence.text, TitleValue, translated=translated)]

        def bind_agents(
            agents: tuple[TocAgent, ...],
        ) -> tuple[dict[str, list[Value]], list[list[UUID]]]:
            # Each name, with what the agent is, goes to the TOC field of its
            # role; a name, its terms of address, life dates, descriptions and
            # affiliations are one <name>.
            fields: dict[str, list[Value]] = {}
            groups = []
            for agent in agents:
                name = new_value(agent.name, agent.name.text, AgentValue, type=agent.type)
                terms = [new_value(evidence, evidence.text) for evidence in agent.terms_of_address]
                dates = [new_value(evidence, evidence.text) for evidence in (agent.dates,) if evidence is not None]
                descriptions = [new_value(evidence, evidence.text) for evidence in agent.descriptions]
                affiliations = [new_value(evidence, evidence.text) for evidence in agent.affiliations]
                fields.setdefault(f"{agent.role.value}TocPage", []).append(name)
                fields.setdefault("termsOfAddressTocPage", []).extend(terms)
                fields.setdefault("nameDateTocPage", []).extend(dates)
                fields.setdefault("nameDescriptionTocPage", []).extend(descriptions)
                fields.setdefault("affiliationTocPage", []).extend(affiliations)
                groups.append([name.id, *(value.id for value in (*terms, *dates, *descriptions, *affiliations))])
            return {field: values for field, values in fields.items() if values}, groups

        def bind_page_runs(
            resolved: TocEntryResult,
        ) -> list[tuple[Value, Value | None]]:
            # The TOC entry's page reference as (start, end) runs. Split by
            # the reader when it splits it - each page a start, each range a
            # start and an end, as printed - otherwise by its parsed shape: a
            # single page is a start, a range a start and an end, a list one
            # start per page. An unparsed reference keeps its raw text as the
            # start. Every value has the geometry of the whole reference.
            evidence = resolved.page_number_toc_page
            if resolved.page_runs_toc_page is not None:
                source = resolved.page_reference_toc_page or evidence
                return [(new_value(source, run.start), None if run.end is None else new_value(source, run.end))
                        for run in resolved.page_runs_toc_page]
            if evidence is None:
                return []
            if evidence.kind is TocPageNumberKind.RANGE:
                return [(new_value(evidence, evidence.normalized_start()),
                         new_value(evidence, evidence.normalized_end()))]
            if evidence.kind is TocPageNumberKind.LIST:
                return [(new_value(evidence, text), None) for text, _, _ in evidence.normalized_items]
            if evidence.kind is TocPageNumberKind.SINGLE:
                return [(new_value(evidence, evidence.normalized_start()), None)]
            return [(new_value(evidence, evidence.output_text()), None)]

        def bind_toc_reviewed_works(works) -> tuple[dict[str, list[Value]], list[MetakatGroup]]:
            fields: dict[str, list[Value]] = {}
            groups: list[MetakatGroup] = []
            for work in works:
                members: list[UUID] = []
                if work.title is not None:
                    title_text = work.title.text
                    if work.subtitle is not None:
                        title_text = f"{title_text}: {work.subtitle.text}"
                    value = new_value(work.title, title_text)
                    fields.setdefault("reviewedWorkTitleTocPage", []).append(value)
                    members.append(value.id)
                for agent in work.agents:
                    if agent.role is AgentRole.AUTHOR and agent.name is not None:
                        value = new_value(agent.name, agent.name.text)
                        fields.setdefault("reviewedWorkAuthorTocPage", []).append(value)
                        members.append(value.id)
                if work.citation is not None:
                    value = new_value(work.citation, work.citation.text)
                    fields.setdefault("reviewedWorkCitationTocPage", []).append(value)
                    members.append(value.id)
                if len(members) > 1:
                    groups.append(MetakatGroup(type=GroupType.REVIEWED_WORK, members=members))
            return fields, groups

        def bind_chapter(
            resolved: TocEntryResult,
            *,
            depth: int,
            parent_chapter_id: UUID | None,
        ) -> None:
            chapter_label = self._resolved_chapter_label(resolved)
            toc_page = page_by_key.get(resolved.toc_page_key)
            if toc_page is None:
                raise ValueError(
                    "Resolved chapter refers to unknown TOC page key: "
                    f"{resolved.toc_page_key}"
                )
            if toc_page.pageIndex is None:
                logger.warning(
                    "TOC page %r has no pageIndex for chapter %r",
                    resolved.toc_page_key,
                    chapter_label,
                )
            start_page = page_by_key.get(resolved.page_start_key)
            if resolved.page_start_key is not None and start_page is None:
                logger.warning(
                    "Chapter %r refers to unknown start page key %r",
                    chapter_label,
                    resolved.page_start_key,
                )
            elif start_page is not None and start_page.pageIndex is None:
                logger.warning(
                    "Start page %r has no pageIndex for chapter %r",
                    resolved.page_start_key,
                    chapter_label,
                )
            end_page = page_by_key.get(resolved.page_end_key)
            if resolved.page_end_key is not None and end_page is None:
                logger.warning(
                    "Chapter %r refers to unknown end page key %r",
                    chapter_label,
                    resolved.page_end_key,
                )
            elif end_page is not None and end_page.pageIndex is None:
                logger.warning(
                    "End page %r has no pageIndex for chapter %r",
                    resolved.page_end_key,
                    chapter_label,
                )

            if parent_chapter_id is not None:
                parent_id = parent_chapter_id
            else:
                parent_id = container_id

            # TocEntryResult mirrors MetakatChapter: an unsuffixed field was
            # read on the destination page, a `_toc_page` one in the TOC entry.
            page_index_start = page_index_entries(start_page)
            page_index_end = page_index_entries(end_page)
            title = bind_evidence(self._destination_title(resolved))
            title_toc_page = bind_title(resolved.title_toc_page, resolved.title_translated_toc_page)
            subtitle_toc_page = bind_title(resolved.subtitle_toc_page, resolved.title_translated_toc_page)
            description_toc_page = bind_evidence(resolved.description_toc_page)
            agents_toc_page, agent_groups = bind_agents(resolved.agents_toc_page)
            reviewed_toc_page, reviewed_toc_groups = bind_toc_reviewed_works(resolved.reviewed_works_toc_page)
            # Each parallel version of the title is a titleInfo of its own,
            # after the first version; its synopsis an abstract in its language.
            versions = [(bind_title(version.title, True), bind_title(version.subtitle, True),
                         bind_evidence(version.description))
                        for version in resolved.parallel_titles_toc_page]

            def with_versions(first: list[Value] | None, position: int) -> list[Value] | None:
                values = [*(first or ()), *(value for version in versions for value in (version[position] or ()))]
                return values or None

            part_number_toc_page = bind_evidence(resolved.part_number_toc_page)
            # The reference as printed: the reader's own reading of it, else
            # the text the parsed number was read from.
            page_reference_toc_page = bind_evidence(resolved.page_reference_toc_page or resolved.page_number_toc_page)
            page_runs = bind_page_runs(resolved)
            page_number_start = [start for start, _ in page_runs] or None
            page_number_end = [end for _, end in page_runs if end is not None] or None
            destination_fields, destination_groups = self._destination_fields(resolved, new_value)
            destination_titles = destination_fields.pop("title", [])
            grouped_destination_ids = {member for group in destination_groups for member in group.members}
            main_destination_values = [
                value for field in ("subTitle", "partNumber") for value in destination_fields.get(field, ())
                if value.id not in grouped_destination_ids and not getattr(value, "translated", False)
            ]
            groups = self._chapter_groups(
                titles=(title, main_destination_values, title_toc_page, subtitle_toc_page, part_number_toc_page),
                parallel_titles=[[value.id for values in version[:2] for value in (values or ())]
                                 for version in versions],
                page_index_start=page_index_start,
                page_index_end=page_index_end,
                page_runs=page_runs,
                agents=agent_groups,
            )
            chapter = self.part_class(
                id=uuid4(),
                parent_id=parent_id,
                pageIndexStart=page_index_start,
                pageIndexEnd=page_index_end,
                title=[*(title or ()), *destination_titles] or None,
                pageIndexTocPage=toc_page.pageIndex,
                entryKindTocPage=resolved.kind_toc_page,
                titleTocPage=with_versions(title_toc_page, 0),
                subTitleTocPage=with_versions(subtitle_toc_page, 1),
                partNumberTocPage=part_number_toc_page,
                designationTocPage=bind_evidence(resolved.designation_toc_page),
                **agents_toc_page,
                **reviewed_toc_page,
                **destination_fields,
                etalTocPage=bind_evidence(resolved.etal_toc_page),
                authorCipherTocPage=bind_evidence(resolved.author_cipher_toc_page),
                pageReferenceTocPage=page_reference_toc_page,
                pageNumberStartTocPage=page_number_start,
                pageNumberEndTocPage=page_number_end,
                abstractTocPage=with_versions(description_toc_page, 2),
                groups=[*(groups or ()), *reviewed_toc_groups, *destination_groups] or None,
            )
            logger.debug(
                "Binding chapter depth=%d, label=%r, toc_page=%r, "
                "start_page=%r, end_page=%r, pageIndexTocPage=%s, "
                "pageIndexStart=%s, pageIndexEnd=%s",
                depth,
                chapter_label,
                resolved.toc_page_key,
                resolved.page_start_key,
                resolved.page_end_key,
                chapter.pageIndexTocPage,
                chapter.pageIndexStart,
                chapter.pageIndexEnd,
            )
            elements.append(chapter)
            for child in resolved.children:
                bind_chapter(
                    child,
                    depth=depth + 1,
                    parent_chapter_id=chapter.id,
                )

        for root in result.entries:
            bind_chapter(
                root,
                depth=0,
                parent_chapter_id=None,
            )
        return elements, bbox_by_id, page_by_detection, alto_by_id

    @staticmethod
    def _chapter_groups(
        *,
        titles: tuple[list[Value] | None, ...],
        page_index_start: list[tuple[int, UUID]] | None,
        page_index_end: list[tuple[int, UUID]] | None,
        page_runs: list[tuple[Value, Value | None]],
        agents: list[list[UUID]] | None = None,
        parallel_titles: list[list[UUID]] | None = None,
    ) -> list[MetakatGroup] | None:
        # Only what this binder knows belongs together. All title readings
        # describe the one chapter. The resolved scan start and end are its
        # one run, and a TOC reference of one page or one range is the number
        # the core aligned that run to; of a reference of several pages and
        # ranges, which one the run belongs to is not known here, so only each
        # range is a run of its own, its start with its end. An agent's name, its terms of
        # address and its affiliations are one <name>. A parallel version of
        # the title is a titleInfo of its own. A group of one pairs nothing.
        groups = []
        title_members = [value.id for values in titles for value in (values or [])]
        if len(title_members) > 1:
            groups.append(MetakatGroup(type=GroupType.TITLE_INFO, members=title_members))
        groups += [MetakatGroup(type=GroupType.TITLE_INFO, members=members)
                   for members in parallel_titles or () if len(members) > 1]
        run_members = [entry_id for _, entry_id in (page_index_start or [])]
        run_members += [entry_id for _, entry_id in (page_index_end or [])]
        if len(page_runs) == 1:
            run_members += [value.id for value in page_runs[0] if value is not None]
        if len(run_members) > 1:
            groups.append(MetakatGroup(type=GroupType.PAGE_RANGE, members=run_members))
        if len(page_runs) > 1:
            groups += [MetakatGroup(type=GroupType.PAGE_RANGE, members=[start.id, end.id])
                       for start, end in page_runs if end is not None]
        groups += [MetakatGroup(type=GroupType.AGENT, members=members) for members in agents or () if len(members) > 1]
        return groups or None

    @staticmethod
    def _resolved_chapter_label(resolved: TocEntryResult) -> str:
        destination_title = None if resolved.destination is None else resolved.destination.title
        reviewed_title = next(
            (work.title for work in resolved.reviewed_works_toc_page if work.title is not None),
            None,
        )
        for evidence in (
            resolved.title_toc_page,
            resolved.subtitle_toc_page,
            reviewed_title,
            destination_title,
            resolved.page_number_toc_page,
        ):
            if evidence is not None:
                return evidence.text
        return "<untitled chapter>"


def _flatten_resolved_chapters(
    chapters: Tuple[TocEntryResult, ...],
) -> tuple[TocEntryResult, ...]:
    return tuple(
        chapter
        for root in chapters
        for chapter in (
            root,
            *_flatten_resolved_chapters(root.children),
        )
    )
