import logging
import types
from unittest import mock

import pytest

from metakat.common.models import PageDimensions
from metakat.toc.engines.core.models import (
    DestinationEntry,
    TocBase,
    TocEntryBase,
    TocEntryResult,
    TocResult,
)
from metakat.toc.engines.core.toc_core_engine_pipeline import (
    TocPipelineCoreEngine,
)
from metakat.toc.engines.core.toc_destination.models import (
    TocDestinationResult,
)

PIPELINE_LOGGER = "metakat.toc.engines.core.toc_core_engine_pipeline"


def _messages(caplog):
    return "\n".join(
        record.getMessage()
        for record in caplog.records
        if record.name.startswith(PIPELINE_LOGGER)
    )


@pytest.fixture
def pipeline_inputs(tmp_path):
    """Touch the TOC and destination page files the pipeline expects on disk."""

    def _build(*stems):
        images = [tmp_path / f"{stem}.jpg" for stem in stems]
        altos = [tmp_path / f"{stem}.xml" for stem in stems]
        for path in (*images, *altos):
            path.touch()
        return (
            [str(path) for path in images],
            [str(path) for path in altos],
            images,
            altos,
        )

    return _build


def test_wrapper_prunes_titleless_results_and_splices_children(evidence, caplog):
    child = TocEntryResult(
        toc_page_key="toc",
        title_toc_page=evidence("Child", "toc"),
        page_start_key="page-2",
    )
    titleless = TocEntryResult(
        toc_page_key="toc",
        title_toc_page=None,
        page_start_key="page-1",
        children=(child,),
    )
    destination_titled = TocEntryResult(
        toc_page_key="toc",
        title_toc_page=None,
        destination=DestinationEntry(
            evidence(
                "Destination title",
                "page-3",
            )
        ),
        page_start_key="page-3",
    )

    with caplog.at_level(logging.INFO, logger=PIPELINE_LOGGER):
        result = TocPipelineCoreEngine._prune_titleless_entries(
            TocResult((titleless, destination_titled))
        )

    assert result.entries == (child, destination_titled)
    assert "Pruned 1 titleless TOC entry" in _messages(caplog)


def test_wrapper_uses_internal_page_numbers_when_none_are_supplied(
    tmp_path,
    write_engine_config,
    read_engine_config,
    pipeline_inputs,
    evidence,
    physical_page_number,
    caplog,
):
    write_engine_config(tmp_path, {"name": "toc_core_engine_pipeline"})
    image_paths, alto_paths, _, _ = pipeline_inputs("toc", "destination")
    page_number = physical_page_number("001", "destination")
    entry = TocEntryBase("toc", evidence("Destination title", "toc"))
    extraction_engine = types.SimpleNamespace(
        process=lambda pages: TocBase((entry,))
    )
    destination_engine = types.SimpleNamespace(
        process=lambda pages: TocDestinationResult(
            entries=(
                DestinationEntry(evidence("TOC title", "toc")),
                DestinationEntry(
                    evidence("Destination title", "destination")
                ),
            ),
            page_numbers=(page_number,),
        )
    )
    expected = TocResult(())
    aligned_inputs = []
    alignment_engine = types.SimpleNamespace(
        process=lambda **kwargs: (aligned_inputs.append(kwargs) or expected)
    )
    engine = TocPipelineCoreEngine(
        read_engine_config(tmp_path),
        toc_extraction_engine=extraction_engine,
        toc_destination_engine=destination_engine,
        toc_alignment_engine=alignment_engine,
    )

    with caplog.at_level(logging.INFO, logger=PIPELINE_LOGGER):
        result = engine.process(
            image_paths,
            alto_paths,
            page_types=[("tableOfContents", 0.9), ("normalPage", 0.9)],
        )

    assert result is expected
    assert not hasattr(aligned_inputs[0]["pages"][0], "page_number")
    assert tuple(page.page_key for page in aligned_inputs[0]["pages"]) == (
        "toc",
        "destination",
    )
    assert tuple(page.page_key for page in aligned_inputs[0]["toc_pages"]) == (
        "toc",
    )
    assert aligned_inputs[0]["destination_page_numbers"] == (page_number,)
    log_output = _messages(caplog)
    assert "Starting TOC extraction stage" in log_output
    assert "Completed TOC extraction stage" in log_output
    assert "Starting TOC destination stage" in log_output
    assert "Completed TOC destination stage" in log_output
    assert "Starting TOC alignment stage" in log_output
    assert "Completed TOC alignment stage" in log_output


def test_wrapper_prefers_supplied_page_numbers_and_validates_them(
    tmp_path,
    write_engine_config,
    read_engine_config,
    pipeline_inputs,
    evidence,
    physical_page_number,
):
    write_engine_config(tmp_path, {"name": "toc_core_engine_pipeline"})
    image_paths, alto_paths, _, _ = pipeline_inputs("toc", "destination")
    page_types = [("tableOfContents", 0.9), ("normalPage", 0.9)]
    entry = TocEntryBase("toc", evidence("Title", "toc"))
    extraction_engine = types.SimpleNamespace(
        process=lambda pages: TocBase((entry,))
    )
    destination_engine = types.SimpleNamespace(
        process=lambda pages: TocDestinationResult(
            entries=(),
            page_numbers=(physical_page_number("1", "destination"),),
        )
    )
    aligned_inputs = []
    alignment_engine = types.SimpleNamespace(
        process=lambda **kwargs: (aligned_inputs.append(kwargs) or TocResult(()))
    )
    engine = TocPipelineCoreEngine(
        read_engine_config(tmp_path),
        toc_extraction_engine=extraction_engine,
        toc_destination_engine=destination_engine,
        toc_alignment_engine=alignment_engine,
    )

    engine.process(
        image_paths,
        alto_paths,
        page_types=page_types,
        page_numbers=(
            physical_page_number("I", "toc"),
            physical_page_number("2", "destination"),
        ),
        image_dimensions=(
            PageDimensions(10, 20),
            PageDimensions(100, 200),
        ),
        alto_dimensions=(
            PageDimensions(9, 18),
            PageDimensions(90, 180),
        ),
    )
    assert aligned_inputs[0]["destination_page_numbers"] == (
        physical_page_number("2", "destination"),
    )
    assert aligned_inputs[0]["pages"][1].image_dimensions == PageDimensions(
        100, 200
    )
    assert aligned_inputs[0]["pages"][1].alto_dimensions == PageDimensions(90, 180)

    engine.process(
        image_paths,
        alto_paths,
        page_types=page_types,
        page_numbers=(),
    )
    assert aligned_inputs[1]["destination_page_numbers"] == ()

    with pytest.raises(TypeError, match="PhysicalPageNumberEvidence"):
        engine.process(
            image_paths,
            alto_paths,
            page_types=page_types,
            page_numbers=(None,),
        )
    with pytest.raises(ValueError, match="same length"):
        engine.process(
            image_paths,
            alto_paths,
            page_types=page_types,
            image_dimensions=(),
        )
    with pytest.raises(TypeError, match="PageDimensions or None"):
        engine.process(
            image_paths,
            alto_paths,
            page_types=page_types,
            image_dimensions=((100, 200), None),
        )


def test_wrapper_stops_when_no_toc_pages_are_classified(
    tmp_path,
    write_engine_config,
    read_engine_config,
    pipeline_inputs,
    caplog,
):
    write_engine_config(tmp_path, {"name": "toc_core_engine_pipeline"})
    image_paths, alto_paths, _, _ = pipeline_inputs("page")
    extraction_engine = types.SimpleNamespace(process=mock.Mock())
    destination_engine = types.SimpleNamespace(process=mock.Mock())
    alignment_engine = types.SimpleNamespace(process=mock.Mock())
    engine = TocPipelineCoreEngine(
        read_engine_config(tmp_path),
        toc_extraction_engine=extraction_engine,
        toc_destination_engine=destination_engine,
        toc_alignment_engine=alignment_engine,
    )

    with caplog.at_level(logging.INFO, logger=PIPELINE_LOGGER):
        result = engine.process(
            image_paths,
            alto_paths,
            page_types=[("normalPage", 0.9)],
        )

    assert result == TocResult(entries=())
    extraction_engine.process.assert_not_called()
    destination_engine.process.assert_not_called()
    alignment_engine.process.assert_not_called()
    log_output = _messages(caplog)
    assert "No TOC pages were classified as tableOfContents" in log_output
    assert "Starting TOC extraction stage" not in log_output
    assert "Starting TOC destination stage" not in log_output
    assert "Starting TOC alignment stage" not in log_output


def test_wrapper_stops_before_destination_when_extraction_returns_empty(
    tmp_path,
    write_engine_config,
    read_engine_config,
    pipeline_inputs,
):
    write_engine_config(tmp_path, {"name": "toc_core_engine_pipeline"})
    image_paths, alto_paths, _, _ = pipeline_inputs("toc", "destination")
    extraction_engine = types.SimpleNamespace(
        process=mock.Mock(return_value=TocBase(()))
    )
    destination_engine = types.SimpleNamespace(process=mock.Mock())
    alignment_engine = types.SimpleNamespace(process=mock.Mock())
    engine = TocPipelineCoreEngine(
        read_engine_config(tmp_path),
        toc_extraction_engine=extraction_engine,
        toc_destination_engine=destination_engine,
        toc_alignment_engine=alignment_engine,
    )

    result = engine.process(
        image_paths,
        alto_paths,
        page_types=[("tableOfContents", 0.9), ("normalPage", 0.9)],
    )

    assert result == TocResult(entries=())
    extraction_engine.process.assert_called_once()
    destination_engine.process.assert_not_called()
    alignment_engine.process.assert_not_called()


def test_external_empty_page_numbers_supply_the_missing_capability(
    tmp_path,
    write_engine_config,
    read_engine_config,
    pipeline_inputs,
    evidence,
):
    write_engine_config(tmp_path, {"name": "toc_core_engine_pipeline"})
    image_paths, alto_paths, _, _ = pipeline_inputs("toc", "destination")
    received_inputs = []
    entry = TocEntryBase("toc", evidence("Title", "toc"))
    extraction_engine = types.SimpleNamespace(
        process=mock.Mock(return_value=TocBase((entry,)))
    )
    alignment_engine = types.SimpleNamespace(
        process=lambda **kwargs: (received_inputs.append(kwargs) or TocResult(()))
    )
    engine = TocPipelineCoreEngine(
        read_engine_config(tmp_path),
        toc_extraction_engine=extraction_engine,
        toc_destination_engine=types.SimpleNamespace(
            process=lambda pages: TocDestinationResult()
        ),
        toc_alignment_engine=alignment_engine,
    )

    engine.process(
        image_paths,
        alto_paths,
        page_types=[("tableOfContents", 0.9), ("normalPage", 0.9)],
        page_numbers=(),
    )

    extraction_engine.process.assert_called_once()
    assert received_inputs[0]["destination_entries"] is None
    assert received_inputs[0]["destination_page_numbers"] == ()


def test_wrapper_rejects_unavailable_destination_capabilities(
    tmp_path,
    write_engine_config,
    read_engine_config,
    pipeline_inputs,
    evidence,
):
    write_engine_config(tmp_path, {"name": "toc_core_engine_pipeline"})
    image_paths, alto_paths, _, _ = pipeline_inputs("toc", "destination")
    entry = TocEntryBase("toc", evidence("Title", "toc"))
    extraction_engine = types.SimpleNamespace(
        process=mock.Mock(return_value=TocBase((entry,)))
    )
    alignment_engine = types.SimpleNamespace(process=mock.Mock())
    engine = TocPipelineCoreEngine(
        read_engine_config(tmp_path),
        toc_extraction_engine=extraction_engine,
        toc_destination_engine=types.SimpleNamespace(
            process=lambda pages: TocDestinationResult()
        ),
        toc_alignment_engine=alignment_engine,
    )

    with pytest.raises(ValueError, match="three-stage TOC pipeline requires"):
        engine.process(
            image_paths,
            alto_paths,
            page_types=[("tableOfContents", 0.9), ("normalPage", 0.9)],
        )

    alignment_engine.process.assert_not_called()


def test_wrapper_passes_all_pages_and_filters_toc_evidence(
    tmp_path,
    write_engine_config,
    read_engine_config,
    pipeline_inputs,
    evidence,
    physical_page_number,
):
    write_engine_config(tmp_path, {"name": "toc_core_engine_pipeline"})
    image_paths, alto_paths, _, _ = pipeline_inputs("toc", "destination")
    page_types = [("tableOfContents", 0.9), ("normalPage", 0.9)]
    entry = TocEntryBase("toc", evidence("Title", "toc"))

    destination_seen = []
    destination_engine = types.SimpleNamespace(
        process=lambda pages: (
            destination_seen.append(tuple(p.page_key for p in pages))
            or TocDestinationResult(
                entries=(
                    DestinationEntry(evidence("TOC title", "toc")),
                    DestinationEntry(
                        evidence("Destination title", "destination")
                    ),
                ),
                page_numbers=(
                    physical_page_number("i", "toc"),
                    physical_page_number("1", "destination"),
                ),
            )
        )
    )
    extraction_engine = types.SimpleNamespace(
        process=lambda pages: TocBase((entry,))
    )
    received_inputs = []
    alignment_engine = types.SimpleNamespace(
        process=lambda **kwargs: (received_inputs.append(kwargs) or TocResult(()))
    )
    engine = TocPipelineCoreEngine(
        read_engine_config(tmp_path),
        toc_extraction_engine=extraction_engine,
        toc_destination_engine=destination_engine,
        toc_alignment_engine=alignment_engine,
    )

    engine.process(image_paths, alto_paths, page_types=page_types)
    engine.process(
        image_paths,
        alto_paths,
        page_types=page_types,
        page_numbers=(
            physical_page_number("II", "toc"),
            physical_page_number("2", "destination"),
        ),
    )

    assert destination_seen == [("destination",), ("destination",)]
    for inputs in received_inputs:
        assert tuple(page.page_key for page in inputs["pages"]) == (
            "toc",
            "destination",
        )
        assert tuple(page.page_key for page in inputs["toc_pages"]) == ("toc",)
    assert received_inputs[0]["destination_page_numbers"] == (
        physical_page_number("1", "destination"),
    )
    for inputs in received_inputs:
        assert tuple(
            item.title.page_key for item in inputs["destination_entries"]
        ) == ("destination",)
    assert received_inputs[1]["destination_page_numbers"] == (
        physical_page_number("2", "destination"),
    )


@pytest.mark.parametrize(
    "case,message",
    (
        ("unknown-page-key", "unknown page_key"),
        ("duplicate-page-key", "duplicate page_key"),
    ),
)
def test_wrapper_rejects_unknown_and_duplicate_destination_evidence(
    tmp_path,
    write_engine_config,
    read_engine_config,
    pipeline_inputs,
    evidence,
    physical_page_number,
    case,
    message,
):
    write_engine_config(tmp_path, {"name": "toc_core_engine_pipeline"})
    image_paths, alto_paths, _, _ = pipeline_inputs("toc", "destination")
    entry = TocEntryBase("toc", evidence("Title", "toc"))
    extraction_engine = types.SimpleNamespace(
        process=lambda pages: TocBase((entry,))
    )
    alignment_engine = types.SimpleNamespace(process=mock.Mock())

    if case == "unknown-page-key":
        dest_result = TocDestinationResult(
            entries=(DestinationEntry(evidence("Unknown", "unknown")),),
            page_numbers=(),
        )
    else:
        dest_result = TocDestinationResult(
            entries=(),
            page_numbers=(
                physical_page_number("1", "destination"),
                physical_page_number("2", "destination"),
            ),
        )

    engine = TocPipelineCoreEngine(
        read_engine_config(tmp_path),
        toc_extraction_engine=extraction_engine,
        toc_destination_engine=types.SimpleNamespace(
            process=lambda pages, result=dest_result: result
        ),
        toc_alignment_engine=alignment_engine,
    )
    with pytest.raises(ValueError, match=message):
        engine.process(
            image_paths,
            alto_paths,
            page_types=[("tableOfContents", 0.9), ("normalPage", 0.9)],
        )

    alignment_engine.process.assert_not_called()
