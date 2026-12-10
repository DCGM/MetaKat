import types
from unittest import mock

import cv2
import numpy as np
import pytest

from metakat.common.models import AltoRefs, BoundingBox, PageDimensions
from metakat.page_number.engines.core.ndk_pagination import NdkPageContext
from metakat.page_number.engines.core.page_number_core_engine_yolo import (
    PageNumberCoreEngineYOLO,
)
from metakat.schemas.base_objects import PageNumberType

ALIGNER = (
    "metakat.page_number.engines.core." "page_number_core_engine_yolo.EngineYOLOALTO"
)


def test_yolo_core_validates_page_number_labels(
    tmp_path,
    write_engine_config,
    read_engine_config,
):
    valid = tmp_path / "valid"
    write_engine_config(
        valid,
        {
            "name": "page_number_core_engine_yolo",
            "labels": {"PageNumber": "printed page number"},
        },
    )
    with mock.patch(ALIGNER):
        engine = PageNumberCoreEngineYOLO(read_engine_config(valid))
    assert engine.labels == {PageNumberType.PAGE_NUMBER: "printed page number"}
    assert not hasattr(engine, "id2label")

    invalid = tmp_path / "invalid"
    write_engine_config(
        invalid,
        {
            "name": "page_number_core_engine_yolo",
            "labels": {"Chapter": "chapter"},
        },
    )
    with pytest.raises(ValueError, match="Unknown page-number label type"):
        PageNumberCoreEngineYOLO(read_engine_config(invalid))

    old_mapping = tmp_path / "old-mapping"
    write_engine_config(
        old_mapping,
        {
            "name": "page_number_core_engine_yolo",
            "id2label": {"0": "PageNumber"},
        },
    )
    with pytest.raises(ValueError, match="id2label"):
        PageNumberCoreEngineYOLO(read_engine_config(old_mapping))


def test_yolo_core_returns_resolved_page_number_result(
    tmp_path,
    write_engine_config,
    read_engine_config,
    alignment_page,
):
    core = tmp_path / "core"
    write_engine_config(
        core,
        {
            "name": "page_number_core_engine_yolo",
            "labels": {"PageNumber": "printed page number"},
        },
    )
    alignment_engine = mock.Mock()
    alignment_engine.process.return_value = types.SimpleNamespace(
        pages=[
            alignment_page(
                [(" 42 ", 0.9, 20)],
                label="printed page number",
            )
        ]
    )
    with mock.patch(ALIGNER, return_value=alignment_engine):
        engine = PageNumberCoreEngineYOLO(read_engine_config(core))

    result = engine.process(["page-1.jpg"], ["page-1.xml"])

    assert result.page_numbers["page-1"].text == " 42 "
    assert result.page_numbers["page-1"].output_text() == "42"
    assert result.page_numbers["page-1"].bbox == BoundingBox(100, 20, 50, 20)


@pytest.mark.parametrize(
    "transcript, alto_text, expected",
    [("42", "99", 42), ("42", None, 42), ("", "99", None)],
)
def test_crop_ocr_supplies_text_and_alto_supplies_references(
    tmp_path, alignment_page, transcript, alto_text, expected
):
    image = np.zeros((200, 300, 3), dtype=np.uint8)
    image[20:40, 100:150] = (20, 60, 170)
    path = tmp_path / "page-1.png"
    assert cv2.imwrite(str(path), image)
    page = alignment_page([(alto_text, 0.9, 20)], alto_width=300, alto_height=200)
    if alto_text is not None:
        page.regions[0].words = [
            types.SimpleNamespace(alto_block_id="b", alto_line_id="l", alto_word_id="w")
        ]
    config = {
        "name": "page_number_core_engine_yolo",
    }
    module = PageNumberCoreEngineYOLO.__module__
    with (
        mock.patch(ALIGNER) as aligner,
        mock.patch(f"{module}.load_ocr") as recognizer,
        mock.patch(f"{module}.AltoPageNumberRecovery") as recovery,
    ):
        aligner.return_value.process.return_value = types.SimpleNamespace(pages=[page])
        recognizer.return_value.recognize_lines.return_value = [transcript]
        engine = PageNumberCoreEngineYOLO(config)
        result = engine.process([str(path)], ["page-1.xml"])

    recognizer.assert_called_once_with()
    recovery.assert_not_called()
    crops = recognizer.return_value.recognize_lines.call_args.args[0]
    assert len(crops) == 1
    np.testing.assert_array_equal(crops[0], image[20:40, 100:150])
    evidence = result.page_numbers["page-1"]
    if expected is None:
        assert evidence is None
    else:
        assert evidence.value == expected
        assert evidence.bbox == BoundingBox(100, 20, 50, 20)
        assert evidence.alto == (
            AltoRefs(blocks=("b",), lines=("l",), words=("w",))
            if alto_text is not None else AltoRefs()
        )


def test_engine_recovers_missed_page_and_retains_input_order(tmp_path, alignment_page):
    from metakat.page_number.engines.core.tests.test_alto_recovery import write_alto

    aligned = []
    images, altos = [], []
    for i in range(9):
        key = f"p{i}"
        images.append(str(tmp_path / f"{key}.jpg"))
        altos.append(str(write_alto(tmp_path / f"{key}.xml", [([str(10 + i)], 950)])))
        p = alignment_page(
            [] if i == 4 else [(str(10 + i), 0.1, 950)],
            alto_width=1000,
            x=480,
            width=20,
        )
        p.page_key = key
        aligned.append(p)
    alignment_engine = mock.Mock()
    alignment_engine.process.return_value = types.SimpleNamespace(
        pages=list(reversed(aligned))
    )
    with mock.patch(ALIGNER, return_value=alignment_engine):
        engine = PageNumberCoreEngineYOLO({"name": "page_number_core_engine_yolo"})
    result = engine.process(images, altos)
    assert list(result.page_numbers) == [f"p{i}" for i in range(9)]
    assert result.page_numbers["p4"].value == 14
    assert result.decisions["p4"].action == "recovered"
    assert result.page_numbers["p4"].alto.words == ("w0-0",)
    assert result.page_numbers["p4"].confidence > 0.9


def test_engine_includes_pages_omitted_by_detector(tmp_path):
    from metakat.page_number.engines.core.tests.test_alto_recovery import write_alto

    alto = write_alto(tmp_path / "p.xml", [])
    with mock.patch(ALIGNER) as aligner:
        aligner.return_value.process.return_value = types.SimpleNamespace(pages=[])
        engine = PageNumberCoreEngineYOLO({"name": "page_number_core_engine_yolo"})
    result = engine.process(["p.jpg"], [str(alto)])
    assert result.page_numbers == {"p": None}


@pytest.mark.parametrize(
    "images,altos,match",
    [
        (["p.jpg"], [], "equal lengths"),
        (["p.jpg", "p.png"], ["p.xml", "p.xml"], "unique stems"),
        (["p.jpg"], ["q.xml"], "stems must match"),
    ],
)
def test_engine_validates_inputs_before_detection(images, altos, match):
    with mock.patch(ALIGNER) as aligner:
        engine = PageNumberCoreEngineYOLO({"name": "page_number_core_engine_yolo"})
    with pytest.raises(ValueError, match=match):
        engine.process(images, altos)
    aligner.return_value.process.assert_not_called()


def test_engine_reports_missing_dimensions_clearly(alignment_page):
    alignment_engine = mock.Mock()
    alignment_engine.process.return_value = types.SimpleNamespace(
        pages=[alignment_page([], alto_width=None)]
    )
    with mock.patch(ALIGNER, return_value=alignment_engine):
        engine = PageNumberCoreEngineYOLO({"name": "page_number_core_engine_yolo"})
    with pytest.raises(ValueError, match="requires image or ALTO page dimensions"):
        engine.process(["page-1.jpg"], ["page-1.xml"])


def test_engine_supplies_ndk_label_when_neither_detector_nor_alto_has_number(
    tmp_path, alignment_page
):
    from metakat.page_number.engines.core.tests.test_alto_recovery import write_alto

    aligned, images, altos = [], [], []
    for i in range(9):
        key = f"p{i}"
        images.append(str(tmp_path / f"{key}.jpg"))
        altos.append(
            str(
                write_alto(
                    tmp_path / f"{key}.xml", [] if i == 4 else [([str(10 + i)], 950)]
                )
            )
        )
        p = alignment_page(
            [] if i == 4 else [(str(10 + i), 0.9, 950)],
            alto_width=1000,
            x=480,
            width=20,
        )
        p.page_key = key
        aligned.append(p)
    with mock.patch(ALIGNER) as aligner:
        aligner.return_value.process.return_value = types.SimpleNamespace(pages=aligned)
        engine = PageNumberCoreEngineYOLO({"name": "page_number_core_engine_yolo"})
    result = engine.process(images, altos)
    assert result.page_numbers["p4"].output_text() == "14"
    assert result.page_numbers["p4"].supplied
    assert result.page_numbers["p4"].bbox is None
    assert result.decisions["p4"].pagination_rule == "interior_sequence"


def test_engine_validates_context_keys_before_detection():
    from metakat.page_number.engines.core.ndk_pagination import NdkPageContext

    with mock.patch(ALIGNER) as aligner:
        engine = PageNumberCoreEngineYOLO({"name": "page_number_core_engine_yolo"})
    with pytest.raises(ValueError, match="unknown page keys"):
        engine.process(["p.jpg"], ["p.xml"], page_contexts={"other": NdkPageContext()})
    aligner.return_value.process.assert_not_called()


def test_engine_segments_combined_books_before_learning_positions(
    tmp_path, alignment_page
):
    from metakat.page_number.engines.core.tests.test_alto_recovery import write_alto

    aligned, images, altos = [], [], []
    values = list(range(90, 98)) + list(range(1, 7))
    for i, value in enumerate(values):
        key = f"p{i}"
        y = 950 if i < 8 else 20
        images.append(str(tmp_path / f"{key}.jpg"))
        altos.append(str(write_alto(tmp_path / f"{key}.xml", [([str(value)], y)])))
        p = alignment_page([(str(value), 0.01, y)], alto_width=1000, x=480, width=20)
        p.page_key = key
        aligned.append(p)
    with mock.patch(ALIGNER) as aligner:
        aligner.return_value.process.return_value = types.SimpleNamespace(pages=aligned)
        engine = PageNumberCoreEngineYOLO({"name": "page_number_core_engine_yolo"})
    result = engine.process(images, altos)
    assert [chunk.page_keys[0] for chunk in result.chunks] == ["p0", "p8"]
    assert [e.value for e in result.page_numbers.values()] == values
    assert all(e.confidence >= 0.98 for e in result.page_numbers.values())


def test_only_the_final_pass_supplies_bracketed_labels_at_document_edges(tmp_path, alignment_page):
    from metakat.page_number.engines.core.tests.test_alto_recovery import write_alto

    aligned, images, altos = [], [], []
    for i in range(17):
        key = f"p{i}"
        images.append(str(tmp_path / f"{key}.jpg"))
        # pages 0-1 and 9 carry no number; the second document restarts at 1
        number = i + 1 if 2 <= i < 9 else i - 9 if i > 9 else None
        altos.append(str(write_alto(tmp_path / f"{key}.xml", [([str(number)], 950)] if number else [])))
        p = alignment_page([(str(number), 0.9, 950)] if number else [], alto_width=1000, x=480, width=20)
        p.page_key = key
        aligned.append(p)
    with mock.patch(ALIGNER) as aligner:
        aligner.return_value.process.return_value = types.SimpleNamespace(pages=aligned)
        engine = PageNumberCoreEngineYOLO({"name": "page_number_core_engine_yolo"})
    documents = {f"p{i}": NdkPageContext(unit_key="a" if i < 9 else "b") for i in range(17)}

    preliminary = engine.process(images, altos)
    assert [preliminary.page_numbers[f"p{i}"] for i in (0, 1, 9)] == [None, None, None]
    final = engine.process(images, altos, page_contexts=documents, final=True)
    assert [final.page_numbers[f"p{i}"].output_text() for i in (0, 1)] == ["[1]", "[2]"]
    assert final.page_numbers["p9"].output_text() == "[1a]"
    assert all(final.page_numbers[f"p{i}"].supplied for i in (0, 1, 9))


def test_one_ndk_flag_disables_the_gap_fill_and_the_final_pass(tmp_path, alignment_page):
    with mock.patch(ALIGNER):
        on = PageNumberCoreEngineYOLO({"name": "page_number_core_engine_yolo"})
        off = PageNumberCoreEngineYOLO(
            {"name": "page_number_core_engine_yolo", "postprocess": {"ndk_pagination": False}}
        )
    assert on.has_final_pass and not off.has_final_pass
    with pytest.raises(ValueError, match="Unknown postprocess.ndk"):
        with mock.patch(ALIGNER):
            PageNumberCoreEngineYOLO(
                {"name": "page_number_core_engine_yolo", "postprocess": {"ndk": {"complete_document": True}}}
            )


def test_a_number_is_placed_on_the_image_when_the_alto_has_another_size(
    alignment_page,
):
    # The image is 1600x2000 and its ALTO describes it at 800x1000. The
    # detection near the image's bottom is inside the image, though outside
    # the ALTO page's size: judged against the image, it is kept.
    page = alignment_page([("42", 0.9, 1900)], alto_width=800, alto_height=1000)
    page.image_width, page.image_height = 1600, 2000
    alignment_engine = mock.Mock()
    alignment_engine.process.return_value = types.SimpleNamespace(pages=[page])
    with mock.patch(ALIGNER, return_value=alignment_engine):
        engine = PageNumberCoreEngineYOLO({"name": "page_number_core_engine_yolo"})

    result = engine.process(["page-1.jpg"], ["page-1.xml"])

    assert result.page_numbers["page-1"].value == 42
    assert result.page_numbers["page-1"].bbox == BoundingBox(100, 1900, 50, 20)


def test_a_page_omitted_by_the_detector_takes_its_image_size(tmp_path, alignment_page):
    from PIL import Image

    from metakat.page_number.engines.core import page_number_core_engine_yolo as core

    image = tmp_path / "page-2.png"
    Image.new("RGB", (300, 400)).save(image)

    assert core._page_dimensions("page-2", None, str(image), "unused.xml") == PageDimensions(300, 400)
