import logging
from pathlib import Path

import pytest

from metakat.common.models import PageDimensions
from metakat.toc.engines.core.models import TocPageInput
from metakat.toc.engines.core.toc_destination.engine_yolo_alto import (
    TocDestinationEngineYOLOALTO,
)
from metakat.toc.engines.core.toc_pages import toc_pages_from_page_types

DESTINATION_LOGGER = (
    "metakat.toc.engines.core.toc_destination.engine_yolo_alto"
)


def _records(caplog):
    return [
        record.getMessage()
        for record in caplog.records
        if record.name.startswith(DESTINATION_LOGGER)
    ]


@pytest.fixture
def destination_engine(
    tmp_path,
    write_engine_config,
    read_engine_config,
    fake_alignment_engine,
):
    """Build the destination engine over a config directory and fake aligner."""

    def _build(config=None, alignment_pages=(), *, aligner=None, directory=None):
        target = directory or tmp_path
        write_engine_config(
            target,
            {
                "name": "toc_destination_engine_yolo_alto",
                **(config or {}),
            },
        )
        return TocDestinationEngineYOLOALTO(
            read_engine_config(target),
            alignment_engine=(
                aligner
                if aligner is not None
                else fake_alignment_engine(list(alignment_pages))
            ),
        )

    return _build


def test_page_dimensions_use_metadata_precedence_then_image(tmp_path, page_image):
    image_path = tmp_path / "page.jpg"
    page_image(image_path, size=(400, 300))
    common = {
        "page_key": "page",
        "position": 0,
        "image_path": image_path,
        "alto_path": tmp_path / "page.xml",
    }

    assert (
        TocDestinationEngineYOLOALTO._page_height(
            TocPageInput(
                **common,
                image_dimensions=PageDimensions(100, 120),
                alto_dimensions=PageDimensions(100, 240),
            )
        )
        == 120
    )
    assert (
        TocDestinationEngineYOLOALTO._page_height(
            TocPageInput(
                **common,
                alto_dimensions=PageDimensions(100, 240),
            )
        )
        == 240
    )
    assert (
        TocDestinationEngineYOLOALTO._page_height(TocPageInput(**common))
        == 300
    )
    assert (
        TocDestinationEngineYOLOALTO._page_width(
            TocPageInput(
                **common,
                image_dimensions=PageDimensions(110, 120),
                alto_dimensions=PageDimensions(210, 240),
            )
        )
        == 110
    )
    assert (
        TocDestinationEngineYOLOALTO._page_width(
            TocPageInput(
                **common,
                alto_dimensions=PageDimensions(210, 240),
            )
        )
        == 210
    )
    assert (
        TocDestinationEngineYOLOALTO._page_width(TocPageInput(**common))
        == 400
    )


def test_page_height_fails_when_image_cannot_be_read(tmp_path):
    image_path = tmp_path / "page.jpg"
    image_path.write_text("not an image", encoding="utf-8")
    page = TocPageInput(
        "page",
        0,
        image_path,
        tmp_path / "page.xml",
    )
    with pytest.raises(ValueError, match="Unable to read page height"):
        TocDestinationEngineYOLOALTO._page_height(page)


def test_destination_engine_collects_titles_and_page_numbers(
    tmp_path,
    destination_engine,
    alignment_page,
    region,
    fake_alignment_engine,
    caplog,
):
    inputs, alignments = [], []
    for position in range(3):
        page_key = f"page-{position}"
        image_path = tmp_path / f"{page_key}.jpg"
        alto_path = tmp_path / f"{page_key}.xml"
        image_path.touch()
        alto_path.touch()
        inputs.append(
            TocPageInput(
                page_key,
                position,
                image_path,
                alto_path,
                image_dimensions=PageDimensions(1000, 1000),
            )
        )
        if position == 0:
            regions = [
                region(0, "nadpis v textu", "Destination", 10, 10),
                region(1, "cislo strany", "wrong", 500, 900, confidence=0.5),
                region(2, "cislo strany", "005", 500, 930, confidence=0.95),
            ]
        elif position == 1:
            regions = [region(0, "cislo strany", "XIV", 500, 900)]
        else:
            regions = [region(0, "nadpis v textu", "Second", 10, 20)]
        alignments.append(alignment_page(page_key, regions))

    aligner = fake_alignment_engine(alignments)
    engine = destination_engine(aligner=aligner)

    with caplog.at_level(logging.INFO, logger=DESTINATION_LOGGER):
        result = engine.process(inputs)

    assert tuple(item.title.text for item in result.entries) == (
        "Destination",
        "Second",
    )
    assert {item.page_key: item.text for item in result.page_numbers} == {
        "page-0": "005",
        "page-1": "XIV",
    }
    assert aligner.call_count == 1
    assert (
        "TOC destination stage collected 2 destination entry/entries and 2 "
        "destination page number(s) from 3 page(s)"
        in "\n".join(_records(caplog))
    )


def test_destination_engine_handles_empty_input(destination_engine):
    engine = destination_engine()
    result = engine.process(())
    assert result.entries == ()
    assert result.page_numbers == ()


def _typed(position, page_type=None, confidence=None):
    return TocPageInput(
        f"page-{position}",
        position,
        Path(f"/b/page-{position}.jpg"),
        Path(f"/b/page-{position}.xml"),
        page_type=page_type,
        page_type_confidence=confidence,
    )


def test_the_longest_run_of_toc_pages_is_the_toc():
    pages = [
        _typed(0, "titlePage", 0.9),
        _typed(1, "tableOfContents", 0.99),
        _typed(2, "normalPage", 0.9),
        _typed(5, "tableOfContents", 0.6),
        _typed(6, "tableOfContents", 0.7),
        _typed(7),
    ]

    assert [page.position for page in toc_pages_from_page_types(pages)] == [5, 6]


def test_of_equally_long_toc_runs_the_more_confident_is_the_toc():
    pages = [
        _typed(1, "tableOfContents", 0.7),
        _typed(3, "tableOfContents", 0.95),
        _typed(9, "tableOfContents", 0.8),
    ]

    assert [page.position for page in toc_pages_from_page_types(pages)] == [3]
    assert toc_pages_from_page_types([_typed(0, "normalPage", 0.9)]) == ()
