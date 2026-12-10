import dataclasses
import logging
import types
from datetime import datetime, timezone
from unittest import mock
from uuid import uuid4

import pytest

from metakat.toc.engines.bind.toc_bind_engine_base import (
    TocBindEngineBase,
)
from metakat.toc.engines.core.toc_page_number_parsers import (
    ArabicRomanTocPageNumberParser,
)
from metakat.toc.engines.core.models import (
    DestinationEntry,
    TocAgent,
    TocEntryResult,
    TocPageRun,
    TocResult,
    TocTitleVersion,
)
from metakat.common.models import AgentRole, AltoRefs, BoundingBox, PageDimensions
from metakat.common.vlm import VLMCallReport
from metakat.page_number.engines.core.page_number_parsers import (
    DecoratedPageNumberParser,
)
from metakat.schemas.base_objects import (
    ClassifiedValue,
    TocEntryKind,
    HierarchyType,
    NameType,
    MetakatChapter,
    MetakatIO,
    MetakatIssue,
    MetakatPage,
    MetakatPageDimensions,
    MetakatVLMAttempt,
    MetakatVolume,
    Value,
)

BIND_LOGGER = "metakat.toc.engines.bind.toc_bind_engine_base"


def _indices(entries):
    """The scan indices of a pageIndexStart/pageIndexEnd list."""
    return [index for index, _ in entries]


@pytest.fixture
def bind_engine():
    """The bind engine with __init__ bypassed, as these tests drive it."""
    return object.__new__(TocBindEngineBase)


def _pages(count, parent_id, *, batch_id=None, page_index=lambda index: index):
    batch_id = batch_id or uuid4()
    return [
        MetakatPage(
            id=uuid4(),
            batch_id=batch_id,
            batch_index=index,
            pageIndex=page_index(index),
            parent_id=parent_id,
        )
        for index in range(count)
    ]


def _messages(caplog):
    return "\n".join(
        record.getMessage()
        for record in caplog.records
        if record.name.startswith(BIND_LOGGER)
    )


def test_process_passes_existing_page_numbers_to_core(bind_engine):
    batch_id = uuid4()
    page_number_detection_id = uuid4()
    volume = MetakatVolume(id=uuid4(), hierarchy=HierarchyType.MONOGRAPH)
    first = MetakatPage(
        id=uuid4(),
        batch_id=batch_id,
        batch_index=0,
        parent_id=volume.id,
        pageNumber=Value(text="XIV", confidence=0.9, id=page_number_detection_id),
        imageDim=MetakatPageDimensions(width=100, height=200),
        altoDim=MetakatPageDimensions(width=90, height=180),
    )
    second = MetakatPage(
        id=uuid4(),
        batch_id=batch_id,
        batch_index=1,
        parent_id=volume.id,
        altoDim=MetakatPageDimensions(width=95, height=190),
    )
    metakat_io = MetakatIO(
        batch_id=batch_id,
        elements=[volume, first, second],
        page_to_image_mapping={
            first.id: "first.jpg",
            second.id: "second.jpg",
        },
        page_to_alto_mapping={
            first.id: "first.xml",
            second.id: "second.xml",
        },
        detection_to_bbox={
            page_number_detection_id: (10, 20, 30, 40),
        },
    )
    bind_engine.core_engine = types.SimpleNamespace(
        process=mock.Mock(return_value=TocResult(()))
    )

    bind_engine.process("/batch", metakat_io)

    bind_engine.core_engine.process.assert_called_once_with(
        ["/batch/first.jpg", "/batch/second.jpg"],
        ["/batch/first.xml", "/batch/second.xml"],
        page_numbers=(
            DecoratedPageNumberParser.create(
                page_key="first",
                text="XIV",
                confidence=0.9,
                bbox=BoundingBox(10, 20, 30, 40),
            ),
        ),
        image_dimensions=(PageDimensions(100, 200), None),
        alto_dimensions=(
            PageDimensions(90, 180),
            PageDimensions(95, 190),
        ),
    )


def test_process_omits_page_numbers_when_none_are_available(bind_engine):
    batch_id = uuid4()
    volume = MetakatVolume(id=uuid4(), hierarchy=HierarchyType.MONOGRAPH)
    page = MetakatPage(
        id=uuid4(),
        batch_id=batch_id,
        batch_index=0,
        parent_id=volume.id,
    )
    metakat_io = MetakatIO(
        batch_id=batch_id,
        elements=[volume, page],
        page_to_image_mapping={page.id: "page.jpg"},
        page_to_alto_mapping={page.id: "page.xml"},
    )
    bind_engine.core_engine = types.SimpleNamespace(
        process=mock.Mock(return_value=TocResult(()))
    )

    bind_engine.process("/batch", metakat_io)

    bind_engine.core_engine.process.assert_called_once_with(
        ["/batch/page.jpg"],
        ["/batch/page.xml"],
        page_numbers=None,
    )


def test_a_call_is_reported_on_its_toc_pages_and_their_document(bind_engine):
    batch_id = uuid4()
    volume = MetakatVolume(id=uuid4(), hierarchy=HierarchyType.MONOGRAPH)
    pages = _pages(3, volume.id, batch_id=batch_id)
    call = VLMCallReport(api="completions", api_url="u", model="m", reasoning_effort=None,
                         started_utc=datetime.now(timezone.utc), duration_s=1.0,
                         attempts=(MetakatVLMAttempt(status="ok", duration_s=1.0),))
    metakat_io = MetakatIO(
        batch_id=batch_id,
        elements=[volume, *pages],
        page_to_image_mapping={page.id: f"p{page.batch_index}.jpg" for page in pages},
        page_to_alto_mapping={page.id: f"p{page.batch_index}.xml" for page in pages},
    )
    bind_engine.core_engine = types.SimpleNamespace(process=mock.Mock(return_value=TocResult(
        (), reports=(call.for_engine("toc_extraction_engine_vlm_prompts", (), ("p1", "p2")),))))

    [report] = bind_engine.process("/batch", metakat_io).vlm_processing_reports

    assert report.element_ids == [pages[1].id, pages[2].id, volume.id]
    assert (report.stage, report.core_engine) == ("chapter", "toc_extraction_engine_vlm_prompts")


def test_issues_are_processed_as_independent_documents(bind_engine, evidence):
    batch_id = uuid4()
    periodical = MetakatVolume(
        id=uuid4(),
        hierarchy=HierarchyType.PERIODICAL,
    )
    first_issue = MetakatIssue(id=uuid4(), parent_id=periodical.id)
    second_issue = MetakatIssue(id=uuid4(), parent_id=periodical.id)
    pages = [
        MetakatPage(
            id=uuid4(),
            batch_id=batch_id,
            batch_index=index,
            pageIndex=index,
            parent_id=(first_issue.id if index < 2 else second_issue.id),
        )
        for index in range(4)
    ]
    metakat_io = MetakatIO(
        batch_id=batch_id,
        elements=[periodical, first_issue, second_issue, *pages],
        page_to_image_mapping={
            pages[0].id: "issue-1/shared.jpg",
            pages[1].id: "issue-1/second.jpg",
            pages[2].id: "issue-2/shared.jpg",
            pages[3].id: "issue-2/second.jpg",
        },
        page_to_alto_mapping={
            pages[0].id: "issue-1/shared.xml",
            pages[1].id: "issue-1/second.xml",
            pages[2].id: "issue-2/shared.xml",
            pages[3].id: "issue-2/second.xml",
        },
    )
    core_result = TocResult(
        (
            TocEntryResult(
                toc_page_key="shared",
                title_toc_page=evidence("Chapter", "shared"),
                page_start_key="shared",
            ),
        )
    )
    bind_engine.core_engine = types.SimpleNamespace(
        process=mock.Mock(side_effect=(core_result, core_result))
    )

    result = bind_engine.process("/batch", metakat_io)

    assert bind_engine.core_engine.process.call_args_list == [
        mock.call(
            [
                "/batch/issue-1/shared.jpg",
                "/batch/issue-1/second.jpg",
            ],
            [
                "/batch/issue-1/shared.xml",
                "/batch/issue-1/second.xml",
            ],
            page_numbers=None,
        ),
        mock.call(
            [
                "/batch/issue-2/shared.jpg",
                "/batch/issue-2/second.jpg",
            ],
            [
                "/batch/issue-2/shared.xml",
                "/batch/issue-2/second.xml",
            ],
            page_numbers=None,
        ),
    ]
    chapter_parents = {
        element.parent_id
        for element in result.elements
        if element.type == "chapter"
    }
    assert chapter_parents == {first_issue.id, second_issue.id}
    for issue in (first_issue, second_issue):
        issue_index = result.elements.index(issue)
        chapter = result.elements[issue_index + 1]
        assert chapter.type == "chapter"
        assert chapter.parent_id == issue.id


def test_leaf_volumes_keep_chapter_parents_and_ends_separate(
    bind_engine,
    evidence,
):
    batch_id = uuid4()
    first_volume = MetakatVolume(
        id=uuid4(),
        hierarchy=HierarchyType.MONOGRAPH,
    )
    second_volume = MetakatVolume(
        id=uuid4(),
        hierarchy=HierarchyType.MULTIPART,
    )
    first_page = MetakatPage(
        id=uuid4(),
        batch_id=batch_id,
        batch_index=0,
        pageIndex=5,
        parent_id=first_volume.id,
    )
    second_page = MetakatPage(
        id=uuid4(),
        batch_id=batch_id,
        batch_index=1,
        pageIndex=50,
        parent_id=second_volume.id,
    )
    metakat_io = MetakatIO(
        batch_id=batch_id,
        elements=[first_volume, second_volume, first_page, second_page],
        page_to_image_mapping={
            first_page.id: "first/page.jpg",
            second_page.id: "second/page.jpg",
        },
        page_to_alto_mapping={
            first_page.id: "first/page.xml",
            second_page.id: "second/page.xml",
        },
    )

    def process(images, alto_files, page_numbers=None):
        assert len(images) == 1
        return TocResult(
            (
                TocEntryResult(
                    toc_page_key="page",
                    title_toc_page=evidence("Chapter", "page"),
                    page_start_key="page",
                    page_end_key="page",
                ),
            ),
        )

    bind_engine.core_engine = types.SimpleNamespace(
        process=mock.Mock(side_effect=process)
    )

    result = bind_engine.process("/batch", metakat_io)

    chapters = {
        element.parent_id: element
        for element in result.elements
        if element.type == "chapter"
    }
    assert bind_engine.core_engine.process.call_count == 2
    assert _indices(chapters[first_volume.id].pageIndexEnd) == [5]
    assert _indices(chapters[second_volume.id].pageIndexEnd) == [50]


def test_pages_with_ineligible_non_null_parents_are_ignored(bind_engine, caplog):
    batch_id = uuid4()
    volume = MetakatVolume(
        id=uuid4(),
        hierarchy=HierarchyType.MULTIPART,
    )
    existing_chapter = MetakatChapter(id=uuid4(), parent_id=volume.id)
    page = MetakatPage(
        id=uuid4(),
        batch_id=batch_id,
        batch_index=0,
        parent_id=existing_chapter.id,
    )
    unknown_parent_page = MetakatPage(
        id=uuid4(),
        batch_id=batch_id,
        batch_index=1,
        parent_id=uuid4(),
    )
    metakat_io = MetakatIO(
        batch_id=batch_id,
        elements=[volume, existing_chapter, page, unknown_parent_page],
        page_to_image_mapping={
            page.id: "page.jpg",
            unknown_parent_page.id: "unknown.jpg",
        },
        page_to_alto_mapping={
            page.id: "page.xml",
            unknown_parent_page.id: "unknown.xml",
        },
    )
    bind_engine.core_engine = types.SimpleNamespace(
        process=mock.Mock(return_value=TocResult(()))
    )

    with caplog.at_level(logging.WARNING, logger=BIND_LOGGER):
        result = bind_engine.process("/batch", metakat_io)

    bind_engine.core_engine.process.assert_not_called()
    assert (
        "Ignoring 2 page(s) whose direct parent is not an eligible"
        in _messages(caplog)
    )
    assert sum(element.type == "volume" for element in result.elements) == 1


def test_pages_without_a_unit_are_skipped_and_no_unit_is_created(
    bind_engine, caplog,
):
    # Attaching pages to issues and volumes is the biblio stage's job alone.
    # A page reaching this binder without one can only come from input, and
    # is left out rather than given a unit here.
    batch_id = uuid4()
    volume = MetakatVolume(
        id=uuid4(),
        hierarchy=HierarchyType.MONOGRAPH,
    )
    grouped_page = MetakatPage(
        id=uuid4(),
        batch_id=batch_id,
        batch_index=0,
        parent_id=volume.id,
    )
    orphan_page = MetakatPage(
        id=uuid4(),
        batch_id=batch_id,
        batch_index=1,
        parent_id=None,
    )
    metakat_io = MetakatIO(
        batch_id=batch_id,
        elements=[volume, grouped_page, orphan_page],
        page_to_image_mapping={
            grouped_page.id: "grouped.jpg",
            orphan_page.id: "orphan.jpg",
        },
        page_to_alto_mapping={
            grouped_page.id: "grouped.xml",
            orphan_page.id: "orphan.xml",
        },
    )
    bind_engine.core_engine = types.SimpleNamespace(
        process=mock.Mock(return_value=TocResult(()))
    )

    with caplog.at_level(logging.WARNING):
        result = bind_engine.process("/batch", metakat_io)

    volumes = [
        element for element in result.elements if element.type == "volume"
    ]
    orphan = next(
        element for element in result.elements if element.id == orphan_page.id
    )
    assert [item.id for item in volumes] == [volume.id]
    assert orphan.parent_id is None
    assert bind_engine.core_engine.process.call_count == 1
    assert "belong to no issue or volume" in caplog.text


def test_empty_input_does_not_call_core(bind_engine):
    metakat_io = MetakatIO(batch_id=uuid4())
    bind_engine.core_engine = types.SimpleNamespace(process=mock.Mock())

    result = bind_engine.process("/batch", metakat_io)

    bind_engine.core_engine.process.assert_not_called()
    assert result.elements == []


def test_duplicate_page_stems_are_rejected_only_within_a_document(bind_engine):
    batch_id = uuid4()
    volume = MetakatVolume(
        id=uuid4(),
        hierarchy=HierarchyType.MONOGRAPH,
    )
    pages = [
        MetakatPage(
            id=uuid4(),
            batch_id=batch_id,
            batch_index=index,
            parent_id=volume.id,
        )
        for index in range(2)
    ]
    metakat_io = MetakatIO(
        batch_id=batch_id,
        elements=[volume, *pages],
        page_to_image_mapping={
            pages[0].id: "first/page.jpg",
            pages[1].id: "second/page.jpg",
        },
        page_to_alto_mapping={
            pages[0].id: "first/page.xml",
            pages[1].id: "second/page.xml",
        },
    )
    bind_engine.core_engine = types.SimpleNamespace(process=mock.Mock())

    with pytest.raises(ValueError, match="unique stems"):
        bind_engine.process("/batch", metakat_io)

    bind_engine.core_engine.process.assert_not_called()


def test_pages_without_alto_are_not_passed_to_the_core(
    bind_engine,
    evidence,
):
    batch_id = uuid4()
    volume = MetakatVolume(
        id=uuid4(),
        hierarchy=HierarchyType.MONOGRAPH,
    )
    first = MetakatPage(
        id=uuid4(),
        batch_id=batch_id,
        batch_index=0,
        pageIndex=1,
        parent_id=volume.id,
    )
    missing_alto = MetakatPage(
        id=uuid4(),
        batch_id=batch_id,
        batch_index=1,
        pageIndex=10,
        parent_id=volume.id,
    )
    metakat_io = MetakatIO(
        batch_id=batch_id,
        elements=[volume, first, missing_alto],
        page_to_image_mapping={
            first.id: "first.jpg",
            missing_alto.id: "last.jpg",
        },
        page_to_alto_mapping={first.id: "first.xml"},
    )
    bind_engine.core_engine = types.SimpleNamespace(
        process=mock.Mock(
            return_value=TocResult(
                (
                    TocEntryResult(
                        toc_page_key="first",
                        title_toc_page=evidence("Chapter", "first"),
                        page_start_key="first",
                    ),
                ),
            )
        )
    )

    result = bind_engine.process("/batch", metakat_io)

    bind_engine.core_engine.process.assert_called_once_with(
        ["/batch/first.jpg"],
        ["/batch/first.xml"],
        page_numbers=None,
    )
    assert any(element.type == "chapter" for element in result.elements)


def test_page_with_parent_cycle_is_ignored(bind_engine, caplog):
    batch_id = uuid4()
    first_id = uuid4()
    second_id = uuid4()
    first = MetakatChapter(id=first_id, parent_id=second_id)
    second = MetakatChapter(id=second_id, parent_id=first_id)
    page = MetakatPage(
        id=uuid4(),
        batch_id=batch_id,
        batch_index=0,
        parent_id=first.id,
    )
    metakat_io = MetakatIO(
        batch_id=batch_id,
        elements=[first, second, page],
        page_to_image_mapping={page.id: "page.jpg"},
        page_to_alto_mapping={page.id: "page.xml"},
    )
    bind_engine.core_engine = types.SimpleNamespace(
        process=mock.Mock(return_value=TocResult(()))
    )

    with caplog.at_level(logging.WARNING, logger=BIND_LOGGER):
        result = bind_engine.process("/batch", metakat_io)

    assert (
        "Ignoring 1 page(s) whose direct parent is not an eligible"
        in _messages(caplog)
    )
    bind_engine.core_engine.process.assert_not_called()
    assert not any(element.type == "volume" for element in result.elements)
    result_page = next(
        element for element in result.elements if element.type == "page"
    )
    assert result_page.parent_id == first.id


def test_recursive_result_binds_schema_and_detection_provenance(
    bind_engine,
    evidence,
):
    volume_id = uuid4()
    batch_id = uuid4()
    pages = [
        MetakatPage(
            id=uuid4(),
            batch_id=batch_id,
            batch_index=index,
            pageIndex=page_index,
            parent_id=volume_id,
        )
        for index, page_index in enumerate((3, 10, 20))
    ]
    result = TocResult(
        entries=(
            TocEntryResult(
                toc_page_key="toc",
                title_toc_page=evidence("Chapter", "toc"),
                subtitle_toc_page=dataclasses.replace(evidence("Subtitle", "toc", y=30), lang="eng"),
                description_toc_page=evidence("Topics 12", "toc", y=60),
                agents_toc_page=(
                    TocAgent(AgentRole.AUTHOR, evidence("Anna Nová", "toc", y=90), NameType.PERSONAL),
                    TocAgent(AgentRole.TRANSLATOR, evidence("Jan Novák", "toc", y=120), NameType.PERSONAL,
                                 affiliations=(evidence("Praha", "toc", y=150),),
                                 terms_of_address=(evidence("Dr.", "toc", y=170),),
                                 dates=evidence("1890—1950", "toc", y=172),
                                 descriptions=(evidence("profesor", "toc", y=174),)),
                ),
                etal_toc_page=evidence("a kol.", "toc", y=175),
                designation_toc_page=evidence("Kapitola 3.", "toc", y=5),
                parallel_titles_toc_page=(
                    TocTitleVersion(title=evidence("Kapitel", "toc", y=180),
                                        subtitle=evidence("Untertitel", "toc", y=190)),
                    TocTitleVersion(title=evidence("Chapitre", "toc", y=200)),
                ),
                page_number_toc_page=ArabicRomanTocPageNumberParser.create(
                    evidence("10", "toc", x=500)
                ),
                destination=DestinationEntry(evidence("CHAPTER", "destination")),
                page_start_key="destination",
                page_end_key="last",
                children=(
                    TocEntryResult(
                        toc_page_key="toc",
                        title_toc_page=evidence("Child", "toc", y=50),
                        page_start_key="last",
                        page_end_key="last",
                    ),
                ),
            ),
        ),
    )
    page_by_key = {
        "toc": pages[0],
        "destination": pages[1],
        "last": pages[2],
    }

    elements, bbox_by_id, page_by_detection, _ = (
        bind_engine.extract_metakat_elements_from_pipeline(
            result,
            page_by_key,
            container_id=volume_id,
        )
    )

    chapters = [element for element in elements if element.type == "chapter"]
    assert len(chapters) == 2
    root, child = chapters
    assert root.parent_id == volume_id
    assert child.parent_id == root.id
    assert root.pageIndexTocPage == 3
    assert _indices(root.pageIndexStart) == [10]
    assert _indices(root.pageIndexEnd) == [20]
    assert _indices(child.pageIndexEnd) == [20]
    assert root.pageNumberStartTocPage[0].text == "10"
    assert root.subTitleTocPage[0].text == "Subtitle"
    # A value is in the language of its reading.
    assert (root.subTitleTocPage[0].lang, root.titleTocPage[0].lang) == ("eng", None)
    # The synopsis printed with the entry is its abstract, outside the titleInfo group.
    assert root.abstractTocPage[0].text == "Topics 12"
    assert root.abstractTocPage[0].id not in root.groups[0].members
    # Each agent printed with the entry is a value in the TOC field of its
    # role, with what it is; its affiliations are one <name> with it.
    assert [(value.text, value.type) for value in root.authorTocPage] == [("Anna Nová", "personal")]
    [translator] = root.translatorTocPage
    [affiliation] = root.affiliationTocPage
    [term], [dates], [description] = root.termsOfAddressTocPage, root.nameDateTocPage, root.nameDescriptionTocPage
    assert (translator.text, term.text, dates.text, description.text, affiliation.text) == (
        "Jan Novák", "Dr.", "1890—1950", "profesor", "Praha")
    groups = [(group.type, group.members) for group in root.groups]
    assert ("agent", [translator.id, term.id, dates.id, description.id, affiliation.id]) in groups
    # A phrase saying there are more agents than named is a value of its own.
    assert [value.text for value in root.etalTocPage] == ["a kol."]
    # The entry's marker as printed, for the normalization to title by.
    assert [value.text for value in root.designationTocPage] == ["Kapitola 3."]
    # Each parallel version follows the first in its field, a titleInfo of
    # its own when it has more than a title.
    assert [value.text for value in root.titleTocPage] == ["Chapter", "Kapitel", "Chapitre"]
    # The main version's flag is unknown here: the core did not say.
    assert [value.translated for value in root.titleTocPage] == [None, True, True]
    assert [value.text for value in root.subTitleTocPage] == ["Subtitle", "Untertitel"]
    assert ("titleInfo", [root.titleTocPage[1].id, root.subTitleTocPage[1].id]) in groups
    assert not any(root.titleTocPage[2].id in members for _, members in groups)
    # The core calls the TOC reading `title`; the schema keeps the heading
    # read on the chapter's own page in `title` and the TOC's in titleTocPage.
    assert root.title[0].text == "CHAPTER"
    assert root.titleTocPage[0].text == "Chapter"
    assert root.id not in bbox_by_id
    assert page_by_detection[root.titleTocPage[0].id] == pages[0].id
    assert page_by_detection[root.title[0].id] == pages[1].id
    # The printed reference is a value of its own beside the number it parses into.
    assert root.pageReferenceTocPage[0].text == "10"
    assert len(bbox_by_id) == 18


def test_explicit_container_parents_all_chapter_roots(bind_engine, evidence):
    container_id = uuid4()
    page = MetakatPage(
        id=uuid4(),
        batch_id=uuid4(),
        batch_index=0,
        pageIndex=0,
    )
    result = TocResult(
        entries=(
            TocEntryResult(
                toc_page_key="page",
                title_toc_page=evidence("One", "page"),
            ),
            TocEntryResult(
                toc_page_key="page",
                title_toc_page=evidence("Two", "page"),
            ),
        ),
    )

    elements, _, _, _ = bind_engine.extract_metakat_elements_from_pipeline(
        result,
        {"page": page},
        container_id=container_id,
    )

    chapters = [element for element in elements if element.type == "chapter"]
    assert not any(isinstance(element, MetakatVolume) for element in elements)
    assert all(chapter.parent_id == container_id for chapter in chapters)


def test_titleless_chapter_uses_destination_title_evidence(bind_engine, evidence):
    volume_id = uuid4()
    page = MetakatPage(
        id=uuid4(),
        batch_id=uuid4(),
        batch_index=0,
        pageIndex=7,
        parent_id=volume_id,
    )
    result = TocResult(
        entries=(
            TocEntryResult(
                toc_page_key="page",
                title_toc_page=None,
                page_number_toc_page=ArabicRomanTocPageNumberParser.create(
                    evidence("10", "page")
                ),
                destination=DestinationEntry(
                    evidence(
                        "Destination title",
                        "page",
                    )
                ),
                page_start_key="page",
            ),
        ),
    )

    elements, bbox_by_id, page_by_detection, _ = (
        bind_engine.extract_metakat_elements_from_pipeline(
            result,
            {"page": page},
            container_id=volume_id,
        )
    )

    chapter = next(element for element in elements if element.type == "chapter")
    assert chapter.titleTocPage is None
    assert chapter.title[0].text == "Destination title"
    assert _indices(chapter.pageIndexStart) == [7]
    assert len(bbox_by_id) == 3
    assert page_by_detection[chapter.title[0].id] == page.id


def _bind_one_chapter(bind_engine, evidence, printed_pages, *, end_key="last"):
    """Bind one chapter from a TOC entry printing `printed_pages`."""
    volume_id = uuid4()
    batch_id = uuid4()
    pages = {
        key: MetakatPage(
            id=uuid4(),
            batch_id=batch_id,
            batch_index=index,
            pageIndex=index + 1,
            parent_id=volume_id,
        )
        for index, key in enumerate(("toc", "destination", "last"))
    }
    result = TocResult(
        entries=(
            TocEntryResult(
                toc_page_key="toc",
                title_toc_page=evidence("Chapter", "toc"),
                subtitle_toc_page=evidence("Subtitle", "toc", y=30),
                page_number_toc_page=ArabicRomanTocPageNumberParser.create(
                    evidence(printed_pages, "toc", x=500)
                ),
                destination=DestinationEntry(evidence("CHAPTER", "destination")),
                page_start_key="destination",
                page_end_key=end_key,
            ),
        ),
    )
    elements, bbox_by_id, page_by_detection, _ = (
        bind_engine.extract_metakat_elements_from_pipeline(
            result, pages, container_id=volume_id,
        )
    )
    chapter = next(element for element in elements if element.type == "chapter")
    return chapter, bbox_by_id, page_by_detection


def _group(chapter, group_type):
    groups = [group for group in chapter.groups or [] if group.type == group_type]
    assert len(groups) <= 1
    return groups[0] if groups else None


def _texts(values):
    return None if values is None else [value.text for value in values]


def test_a_printed_page_range_becomes_a_start_and_an_end_of_one_run(
    bind_engine, evidence,
):
    chapter, bbox_by_id, _ = _bind_one_chapter(bind_engine, evidence, "12-15")

    assert _texts(chapter.pageNumberStartTocPage) == ["12"]
    assert _texts(chapter.pageNumberEndTocPage) == ["15"]
    # Both numbers were read from the one printed reference.
    start, end = chapter.pageNumberStartTocPage[0], chapter.pageNumberEndTocPage[0]
    assert start.id != end.id
    assert bbox_by_id[start.id] == bbox_by_id[end.id]
    # The scan run and the printed range it was aligned to form one pageRange.
    assert set(_group(chapter, "pageRange").members) == {
        chapter.pageIndexStart[0][1],
        chapter.pageIndexEnd[0][1],
        start.id,
        end.id,
    }


def test_a_single_printed_page_joins_the_run_as_its_start(bind_engine, evidence):
    chapter, _, _ = _bind_one_chapter(bind_engine, evidence, "12")

    assert _texts(chapter.pageNumberStartTocPage) == ["12"]
    assert chapter.pageNumberEndTocPage is None
    assert set(_group(chapter, "pageRange").members) == {
        chapter.pageIndexStart[0][1],
        chapter.pageIndexEnd[0][1],
        chapter.pageNumberStartTocPage[0].id,
    }


def test_a_printed_page_list_gives_ungrouped_starts(bind_engine, evidence):
    # Which listed page the resolved run belongs to is not known to the
    # binder, so the listed pages stay out of the run's group.
    chapter, _, _ = _bind_one_chapter(bind_engine, evidence, "12, 15")

    assert _texts(chapter.pageNumberStartTocPage) == ["12", "15"]
    assert chapter.pageNumberEndTocPage is None
    assert set(_group(chapter, "pageRange").members) == {
        chapter.pageIndexStart[0][1],
        chapter.pageIndexEnd[0][1],
    }


def test_an_unresolved_end_with_one_printed_page_still_pairs_them(
    bind_engine, evidence,
):
    chapter, _, _ = _bind_one_chapter(bind_engine, evidence, "12", end_key=None)

    assert chapter.pageIndexEnd is None
    assert set(_group(chapter, "pageRange").members) == {
        chapter.pageIndexStart[0][1],
        chapter.pageNumberStartTocPage[0].id,
    }


def test_all_title_readings_of_a_chapter_form_one_title_info_group(
    bind_engine, evidence,
):
    chapter, _, _ = _bind_one_chapter(bind_engine, evidence, "12")

    assert set(_group(chapter, "titleInfo").members) == {
        chapter.title[0].id,
        chapter.titleTocPage[0].id,
        chapter.subTitleTocPage[0].id,
    }


def test_values_carry_the_alto_ids_of_the_evidence_they_were_read_from(bind_engine, evidence):
    batch_id, volume_id = uuid4(), uuid4()
    pages = {
        key: MetakatPage(id=uuid4(), batch_id=batch_id, batch_index=index, pageIndex=index + 1, parent_id=volume_id)
        for index, key in enumerate(("toc", "destination", "last"))
    }
    toc_refs = AltoRefs(blocks=("TB1",), lines=("TL1",))
    result = TocResult(
        entries=(
            TocEntryResult(
                toc_page_key="toc",
                title_toc_page=dataclasses.replace(evidence("Chapter", "toc"), alto=toc_refs),
                page_number_toc_page=ArabicRomanTocPageNumberParser.create(
                    dataclasses.replace(evidence("12-15", "toc", x=500), alto=AltoRefs(lines=("TL2",)))
                ),
                destination=DestinationEntry(evidence("CHAPTER", "destination")),
                page_start_key="destination",
                page_end_key="last",
            ),
        ),
    )

    elements, _, _, alto_by_id = bind_engine.extract_metakat_elements_from_pipeline(
        result, pages, container_id=volume_id,
    )

    chapter = next(element for element in elements if element.type == "chapter")
    assert alto_by_id[chapter.titleTocPage[0].id].lines == ["TL1"]
    # Both ends of the printed range were read from the one reference.
    start, end = chapter.pageNumberStartTocPage[0], chapter.pageNumberEndTocPage[0]
    assert alto_by_id[start.id].lines == alto_by_id[end.id].lines == ["TL2"]
    # A destination title read from an ALTO without IDs has no entry.
    assert chapter.title[0].id not in alto_by_id


def test_process_passes_the_page_types_to_the_core(bind_engine):
    from metakat.schemas.base_objects import PageType

    batch_id = uuid4()
    volume = MetakatVolume(id=uuid4(), hierarchy=HierarchyType.MONOGRAPH)
    toc = MetakatPage(id=uuid4(), batch_id=batch_id, batch_index=0, parent_id=volume.id,
                      pageType=(PageType.TABLE_OF_CONTENTS, 0.9))
    untyped = MetakatPage(id=uuid4(), batch_id=batch_id, batch_index=1, parent_id=volume.id)
    metakat_io = MetakatIO(
        batch_id=batch_id,
        elements=[volume, toc, untyped],
        page_to_image_mapping={toc.id: "toc.jpg", untyped.id: "page.jpg"},
        page_to_alto_mapping={toc.id: "toc.xml", untyped.id: "page.xml"},
    )
    bind_engine.core_engine = types.SimpleNamespace(process=mock.Mock(return_value=TocResult(())))

    bind_engine.process("/batch", metakat_io)

    assert bind_engine.core_engine.process.call_args.kwargs["page_types"] == (("tableOfContents", 0.9), None)


def test_a_reference_the_reader_split_gives_its_pages_and_ranges_as_printed(bind_engine, evidence):
    # "58, 69, 81—83": the reader's split, not the parser's, which fails on a
    # range inside a list. Each range is a run of its own, its start with its
    # end; which run the resolved scan run is is not known.
    reference = evidence("58, 69, 81—83", "toc", x=500)
    page = MetakatPage(id=uuid4(), batch_id=uuid4(), batch_index=0, pageIndex=1)
    result = TocResult(entries=(TocEntryResult(
        toc_page_key="toc", title_toc_page=evidence("Chapter", "toc"),
        page_number_toc_page=ArabicRomanTocPageNumberParser.create(reference),
        page_reference_toc_page=reference,
        page_runs_toc_page=(TocPageRun("58"), TocPageRun("69"), TocPageRun("81", "83")),
    ),))

    elements, bbox_by_id, _, _ = bind_engine.extract_metakat_elements_from_pipeline(
        result, {"toc": page}, container_id=uuid4())

    chapter = next(element for element in elements if element.type == "chapter")
    assert _texts(chapter.pageReferenceTocPage) == ["58, 69, 81—83"]
    assert _texts(chapter.pageNumberStartTocPage) == ["58", "69", "81"]
    assert _texts(chapter.pageNumberEndTocPage) == ["83"]
    assert [group.members for group in chapter.groups if group.type == "pageRange"] == [
        [chapter.pageNumberStartTocPage[2].id, chapter.pageNumberEndTocPage[0].id]]
    assert len({bbox_by_id[value.id] for value in (*chapter.pageNumberStartTocPage, *chapter.pageReferenceTocPage)}) == 1


def test_the_kind_of_a_toc_entry_is_its_chapters(bind_engine, evidence):
    page = MetakatPage(id=uuid4(), batch_id=uuid4(), batch_index=0, pageIndex=1)
    kind = ClassifiedValue[TocEntryKind](text=TocEntryKind.HEADING, confidence=.9)
    result = TocResult(entries=(TocEntryResult(toc_page_key="toc", title_toc_page=evidence("Část první", "toc"),
                                               kind_toc_page=kind),))

    elements, _, _, _ = bind_engine.extract_metakat_elements_from_pipeline(result, {"toc": page}, container_id=uuid4())

    chapter = next(element for element in elements if element.type == "chapter")
    assert (chapter.entryKindTocPage.text, chapter.entryKindTocPage.confidence) == (TocEntryKind.HEADING, .9)
    assert MetakatChapter.model_validate_json(chapter.model_dump_json()).entryKindTocPage.text == TocEntryKind.HEADING


def test_destination_part_number_and_parallel_titles_bind_onto_chapter(bind_engine, evidence):
    batch_id, volume_id = uuid4(), uuid4()
    pages = {
        key: MetakatPage(id=uuid4(), batch_id=batch_id, batch_index=index, pageIndex=index + 1, parent_id=volume_id)
        for index, key in enumerate(("toc", "destination"))
    }
    result = TocResult(
        entries=(
            TocEntryResult(
                toc_page_key="toc",
                title_toc_page=evidence("Britanie a Amerika", "toc"),
                destination=DestinationEntry(
                    title=evidence("Britanie a Amerika.", "destination"),
                    page_key="destination",
                    part_number=evidence("50", "destination"),
                    designation=evidence("§. 50.", "destination"),
                    parallel_titles=(TocTitleVersion(title=evidence("Britain and America", "destination")),),
                ),
                page_start_key="destination",
            ),
        ),
    )

    elements, _, _, _ = bind_engine.extract_metakat_elements_from_pipeline(result, pages, container_id=volume_id)

    chapter = next(element for element in elements if element.type == "chapter")
    assert _texts(chapter.title) == ["Britanie a Amerika.", "Britain and America"]
    assert chapter.title[1].translated is True
    assert _texts(chapter.partNumber) == ["50"]
    title_groups = [group.members for group in (chapter.groups or ()) if group.type == "titleInfo"]
    assert any(chapter.partNumber[0].id in members and chapter.title[0].id in members for members in title_groups)
