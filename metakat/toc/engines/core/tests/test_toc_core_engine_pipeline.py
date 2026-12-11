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


def test_wrapper_runs_three_stages_without_external_page_numbers(
    tmp_path,
    write_engine_config,
    read_engine_config,
    pipeline_inputs,
    evidence,
    caplog,
):
    write_engine_config(tmp_path, {"name": "toc_core_engine_pipeline"})
    image_paths, alto_paths, _, _ = pipeline_inputs("toc", "destination")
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
    assert aligned_inputs[0]["destination_page_numbers"] is None
    log_output = _messages(caplog)
    assert "Starting TOC extraction stage" in log_output
    assert "Completed TOC extraction stage" in log_output
    assert "Starting TOC destination stage" in log_output
    assert "Completed TOC destination stage" in log_output
    assert "Starting TOC alignment stage" in log_output
    assert "Completed TOC alignment stage" in log_output


def test_wrapper_uses_supplied_page_numbers_and_validates_them(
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
        process=lambda pages: TocDestinationResult(entries=())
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
    assert received_inputs[0]["destination_page_numbers"] is None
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
        )
        supplied_page_numbers = None
    else:
        dest_result = TocDestinationResult(entries=())
        supplied_page_numbers = (
            physical_page_number("1", "destination"),
            physical_page_number("2", "destination"),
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
            page_numbers=supplied_page_numbers,
        )

    alignment_engine.process.assert_not_called()


def test_wrapper_loops_on_missed_aligned_pages_until_convergence(
    tmp_path,
    write_engine_config,
    read_engine_config,
    pipeline_inputs,
    evidence,
    physical_page_number,
):
    import contextlib

    write_engine_config(tmp_path, {"name": "toc_core_engine_pipeline"})
    image_paths, alto_paths, _, _ = pipeline_inputs("toc", "p1", "p2", "p3", "p4")
    page_types = [
        ("tableOfContents", 0.9),
        ("normalPage", 0.9),
        ("normalPage", 0.9),
        ("normalPage", 0.9),
        ("normalPage", 0.9),
    ]
    entry1 = TocEntryBase("toc", evidence("Alpha", "toc"))
    entry2 = TocEntryBase("toc", evidence("Beta", "toc"))
    entry3 = TocEntryBase("toc", evidence("Gamma", "toc"))
    entry4 = TocEntryBase("toc", evidence("Delta", "toc"))
    extraction_engine = types.SimpleNamespace(
        process=lambda pages: TocBase((entry1, entry2, entry3, entry4))
    )

    events = []
    dest_calls = []

    class _DestEngine:
        @contextlib.contextmanager
        def session(self):
            events.append("session_enter")
            try:
                yield
            finally:
                events.append("session_exit")

        def process(self, pages, *, min_items_by_page=None):
            call_num = len(dest_calls) + 1
            events.append(f"dest_{call_num}")
            dest_calls.append(
                (
                    tuple(p.page_key for p in pages),
                    None if min_items_by_page is None else dict(min_items_by_page),
                )
            )
            if call_num == 1:
                # First destination scan runs on ALL non-TOC pages, enforcing
                # p1 (min=1) and p2 (min=2) proposed by initial page-number alignment.
                # p1 fails to recover (must NOT be retried later); p2 recovers both
                # entries on the first scan; p3 runs unforced and emits 1 proposal.
                return TocDestinationResult(
                    entries=(
                        DestinationEntry(evidence("Beta", "p2")),
                        DestinationEntry(evidence("Beta-2", "p2")),
                        DestinationEntry(evidence("Wrong title on p3", "p3")),
                    )
                )
            # Second destination scan runs ONLY on newly proposed p4.
            return TocDestinationResult(
                entries=(DestinationEntry(evidence("Delta", "p4")),)
            )

    align_calls = []

    def fake_align(**kwargs):
        call_num = len(align_calls) + 1
        events.append(f"align_{call_num}")
        align_calls.append(kwargs["destination_entries"])
        if call_num == 1:
            # Initial page-number-only alignment (before destination runs).
            return TocResult(
                entries=(
                    TocEntryResult(
                        toc_page_key="toc",
                        title_toc_page=entry1.title_toc_page,
                        page_start_key="p1",
                        destination=None,
                    ),
                    TocEntryResult(
                        toc_page_key="toc",
                        title_toc_page=entry2.title_toc_page,
                        page_start_key="p2",
                        destination=None,
                        children=(
                            TocEntryResult(
                                toc_page_key="toc",
                                title_toc_page=evidence("Beta-2", "toc"),
                                page_start_key="p2",
                                destination=None,
                            ),
                        ),
                    ),
                    TocEntryResult(
                        toc_page_key="toc",
                        title_toc_page=entry3.title_toc_page,
                        page_start_key=None,
                        destination=None,
                    ),
                    TocEntryResult(
                        toc_page_key="toc",
                        title_toc_page=entry4.title_toc_page,
                        page_start_key=None,
                        destination=None,
                    ),
                )
            )
        if call_num == 2:
            # After full destination scan:
            # - p1 is STILL missing (attempted=1 -> won't be retried again)
            # - p2 is matched with both entries
            # - p3 is aligned and already has 1 destination proposal -> not retried
            # - p4 just became aligned via new anchor -> queued for next tick!
            return TocResult(
                entries=(
                    TocEntryResult(
                        toc_page_key="toc",
                        title_toc_page=entry1.title_toc_page,
                        page_start_key="p1",
                        destination=None,
                    ),
                    TocEntryResult(
                        toc_page_key="toc",
                        title_toc_page=entry2.title_toc_page,
                        page_start_key="p2",
                        destination=DestinationEntry(evidence("Beta", "p2")),
                        children=(
                            TocEntryResult(
                                toc_page_key="toc",
                                title_toc_page=evidence("Beta-2", "toc"),
                                page_start_key="p2",
                                destination=DestinationEntry(evidence("Beta-2", "p2")),
                            ),
                        ),
                    ),
                    TocEntryResult(
                        toc_page_key="toc",
                        title_toc_page=entry3.title_toc_page,
                        page_start_key="p3",
                        destination=None,
                    ),
                    TocEntryResult(
                        toc_page_key="toc",
                        title_toc_page=entry4.title_toc_page,
                        page_start_key="p4",
                        destination=None,
                    ),
                )
            )
        return TocResult(
            entries=(
                TocEntryResult(
                    toc_page_key="toc",
                    title_toc_page=entry4.title_toc_page,
                    page_start_key="p4",
                    destination=DestinationEntry(evidence("Delta", "p4")),
                ),
            )
        )

    engine = TocPipelineCoreEngine(
        read_engine_config(tmp_path),
        toc_extraction_engine=extraction_engine,
        toc_destination_engine=_DestEngine(),
        toc_alignment_engine=types.SimpleNamespace(process=fake_align),
    )

    result = engine.process(
        image_paths,
        alto_paths,
        page_types=page_types,
        page_numbers=(
            physical_page_number("1", "p1"),
            physical_page_number("2", "p2"),
            physical_page_number("3", "p3"),
            physical_page_number("4", "p4"),
        ),
    )

    assert events == [
        "session_enter",
        "align_1",
        "dest_1",
        "align_2",
        "dest_2",
        "align_3",
        "session_exit",
    ]
    assert align_calls[0] is None
    assert dest_calls == [
        (("p1", "p2", "p3", "p4"), {"p1": 1, "p2": 2}),
        (("p4",), {"p4": 1}),
    ]
    assert [
        (item.resolved_page_key(), item.title.text)
        for item in align_calls[2]
    ] == [
        ("p2", "Beta"),
        ("p2", "Beta-2"),
        ("p3", "Wrong title on p3"),
        ("p4", "Delta"),
    ]
    assert len(result.entries) == 1
    assert result.entries[0].destination.title.text == "Delta"


def test_wrapper_loops_uniformly_without_page_numbers(
    tmp_path,
    write_engine_config,
    read_engine_config,
    pipeline_inputs,
    evidence,
):
    write_engine_config(tmp_path, {"name": "toc_core_engine_pipeline"})
    image_paths, alto_paths, _, _ = pipeline_inputs("toc", "p1", "p2")
    entry = TocEntryBase("toc", evidence("Alpha", "toc"))
    events = []
    dest_calls = []

    class _DestEngine:
        def process(self, pages, *, min_items_by_page=None):
            call_num = len(dest_calls) + 1
            events.append(f"dest_{call_num}")
            dest_calls.append(
                (
                    tuple(p.page_key for p in pages),
                    None if min_items_by_page is None else dict(min_items_by_page),
                )
            )
            if call_num == 1:
                return TocDestinationResult(entries=())
            return TocDestinationResult(
                entries=(DestinationEntry(evidence("Alpha", "p2")),)
            )

    align_calls = 0

    def fake_align(**kwargs):
        nonlocal align_calls
        align_calls += 1
        events.append(f"align_{align_calls}")
        if align_calls == 1:
            # No destination entries or page numbers yet -> unresolved.
            return TocResult(
                entries=(
                    TocEntryResult(
                        toc_page_key="toc",
                        title_toc_page=entry.title_toc_page,
                        page_start_key=None,
                        destination=None,
                    ),
                )
            )
        if align_calls == 2:
            return TocResult(
                entries=(
                    TocEntryResult(
                        toc_page_key="toc",
                        title_toc_page=entry.title_toc_page,
                        page_start_key="p2",
                        destination=None,
                    ),
                )
            )
        return TocResult(
            entries=(
                TocEntryResult(
                    toc_page_key="toc",
                    title_toc_page=entry.title_toc_page,
                    page_start_key="p2",
                    destination=DestinationEntry(evidence("Alpha", "p2")),
                ),
            )
        )

    engine = TocPipelineCoreEngine(
        read_engine_config(tmp_path),
        toc_extraction_engine=types.SimpleNamespace(
            process=lambda pages: TocBase((entry,))
        ),
        toc_destination_engine=_DestEngine(),
        toc_alignment_engine=types.SimpleNamespace(process=fake_align),
    )

    result = engine.process(
        image_paths,
        alto_paths,
        page_types=[
            ("tableOfContents", 0.9),
            ("normalPage", 0.9),
            ("normalPage", 0.9),
        ],
    )

    assert events == ["align_1", "dest_1", "align_2", "dest_2", "align_3"]
    assert dest_calls == [
        (("p1", "p2"), {}),
        (("p2",), {"p2": 1}),
    ]
    assert result.entries[0].destination.title.text == "Alpha"


def test_wrapper_skips_retry_when_disabled_in_config(
    tmp_path,
    write_engine_config,
    read_engine_config,
    pipeline_inputs,
    evidence,
    physical_page_number,
):
    write_engine_config(
        tmp_path,
        {"name": "toc_core_engine_pipeline", "retry_missed_destinations": False},
    )
    image_paths, alto_paths, _, _ = pipeline_inputs("toc", "p1")
    entry = TocEntryBase("toc", evidence("Alpha", "toc"))
    dest_calls = []

    class _DestEngine:
        def process(self, pages, *, min_items_by_page=None):
            dest_calls.append(min_items_by_page)
            return TocDestinationResult(entries=())

    alignment_engine = types.SimpleNamespace(
        process=mock.Mock(
            return_value=TocResult(
                entries=(
                    TocEntryResult(
                        toc_page_key="toc",
                        title_toc_page=entry.title_toc_page,
                        page_start_key="p1",
                        destination=None,
                    ),
                )
            )
        )
    )
    engine = TocPipelineCoreEngine(
        read_engine_config(tmp_path),
        toc_extraction_engine=types.SimpleNamespace(
            process=lambda pages: TocBase((entry,))
        ),
        toc_destination_engine=_DestEngine(),
        toc_alignment_engine=alignment_engine,
    )

    engine.process(
        image_paths,
        alto_paths,
        page_types=[("tableOfContents", 0.9), ("normalPage", 0.9)],
        page_numbers=(physical_page_number("1", "p1"),),
    )

    assert dest_calls == [None]
    assert alignment_engine.process.call_count == 1
