"""Tests for the pipeline wiring in process_batch itself.

These gather the process_batch assertions that previously sat in the test files
of the components they happen to reach through.
"""

import types
from unittest import mock
from uuid import uuid4

import pytest

import metakat.process_batch as process_batch_module
from metakat.schemas.base_objects import MetakatApplication, MetakatIO
from metakat.io.pdf.writer import DEFAULT_PAGE_HEIGHT


def test_process_batch_calls_exporter_only_when_requested():
    metakat_io = MetakatIO(batch_id=uuid4())
    with (
        mock.patch.object(
            process_batch_module,
            "init_io",
            return_value=metakat_io,
        ),
        mock.patch.object(
            process_batch_module,
            "create_interactive_pdf",
        ) as create,
    ):
        process_batch_module.process_batch(
            batch_dir="batch",
            engine_config={},
        )
        create.assert_not_called()
        process_batch_module.process_batch(
            batch_dir="batch",
            engine_config={},
            output_metakat_pdf="output.pdf",
        )

    create.assert_called_once_with("batch", metakat_io, "output.pdf", page_height=DEFAULT_PAGE_HEIGHT)


def test_process_batch_runs_page_number_before_and_after_page_type():
    order = []

    def loader(name):
        def load(bind_config, core_config):
            return types.SimpleNamespace(
                process=lambda **kwargs: (
                    order.append(name) or kwargs["metakat_io"]
                ),
                process_final=lambda **kwargs: (
                    order.append(f"{name} final") or kwargs["metakat_io"]
                ),
            )
        return load

    initial = MetakatIO(batch_id=uuid4())
    with (
        mock.patch.object(
            process_batch_module,
            "init_io",
            return_value=initial,
        ),
        # This test asserts component ordering with stub engine names, so the
        # real engine-availability preflight has nothing to validate.
        mock.patch.object(
            process_batch_module,
            "_preflight_engine_requirements",
        ),
        mock.patch.object(
            process_batch_module,
            "load_page_number_bind_engine",
            side_effect=loader("page_number"),
        ),
        mock.patch.object(
            process_batch_module,
            "load_page_type_bind_engine",
            side_effect=loader("page_type"),
        ),
        mock.patch.object(
            process_batch_module,
            "load_biblio_bind_engine",
            side_effect=loader("biblio"),
        ),
        mock.patch.object(
            process_batch_module,
            "load_toc_bind_engine",
            side_effect=loader("toc"),
        ),
    ):
        process_batch_module.process_batch(
            batch_dir="batch",
            engine_config={
                category: {
                    "core": {"name": f"{category}-core"},
                    "bind": {"name": f"{category}-bind"},
                }
                for category in (
                    "page_number",
                    "page_type",
                    "biblio",
                    "toc",
                )
            },
        )

    assert order == ["page_number", "page_type", "page_number final", "biblio", "toc"]


def test_a_given_proarc_json_reaches_init_io():
    initial = MetakatIO(batch_id=uuid4())
    package = {"type": "monograph", "objects": []}
    with (
        mock.patch.object(process_batch_module, "init_io", return_value=initial) as init_io,
        mock.patch.object(process_batch_module, "_preflight_engine_requirements"),
    ):
        process_batch_module.process_batch(batch_dir="batch", engine_config={}, proarc_data=package)

    assert init_io.call_args.kwargs["proarc_data"] is package


def _stage(category):
    return {"core": {"name": f"{category}-core"}, "bind": {"name": f"{category}-bind"}}


def test_toc_engine_without_biblio_is_rejected_before_processing():
    # Only the biblio stage attaches pages to issues and volumes, and TOC
    # entries are found per issue or volume, so this configuration cannot work. The
    # engine-availability checks are stubbed: stub names are not real engines.
    with (
        mock.patch.object(process_batch_module, "check_toc_core_engine"),
        mock.patch.object(process_batch_module, "check_biblio_core_engine"),
        mock.patch.object(process_batch_module, "_check_bind_engine"),
    ):
        with pytest.raises(ValueError, match="requires the biblio engine"):
            process_batch_module._preflight_engine_requirements(
                {"toc": _stage("toc")}
            )
        process_batch_module._preflight_engine_requirements(
            {"biblio": _stage("biblio"), "toc": _stage("toc")}
        )


def test_engine_is_recorded_only_when_the_caller_names_it():
    for engine_name, expected in ((None, None), ("monograph", ("monograph", "v1.5.0"))):
        with mock.patch.object(
            process_batch_module,
            "init_io",
            return_value=MetakatIO(batch_id=uuid4()),
        ):
            result = process_batch_module.process_batch(
                batch_dir="batch",
                engine_config={},
                engine_name=engine_name,
                engine_version="v1.5.0",
            )
        recorded = None if result.engine is None else (result.engine.name, result.engine.version)
        assert recorded == expected
        # Every file declares how its boxes are to be read.
        assert result.bbox_coordinates.model_dump() == {
            "unit": "px", "origin": "top-left", "format": "xywh", "reference": "image",
        }


def test_the_run_names_itself_as_the_metakat_that_wrote_the_file(monkeypatch):
    # A MetaKat JSON given with the batch names the run that wrote it; this run replaces it.
    monkeypatch.setenv("APP_VERSION", "1.0.0")
    earlier = MetakatIO(batch_id=uuid4(), application=MetakatApplication(version="0.9.0"))
    with mock.patch.object(process_batch_module, "init_io", return_value=earlier):
        result = process_batch_module.process_batch(batch_dir="batch", engine_config={})

    assert (result.application.name, result.application.version) == ("MetaKat", "1.0.0")


def test_process_batch_forwards_pdf_downscale_settings():
    io=MetakatIO(batch_id=uuid4())
    with (mock.patch.object(process_batch_module,'init_io',return_value=io),
          mock.patch.object(process_batch_module,'create_interactive_pdf') as create):
        process_batch_module.process_batch('batch',engine_config={},output_metakat_pdf='out.pdf',
            pdf_downscale=True,pdf_min_text_pixels=20,pdf_max_image_dimension=2000)
    create.assert_called_once_with('batch',io,'out.pdf',page_height=DEFAULT_PAGE_HEIGHT,downscale=True,
                                   min_text_pixels=20,max_image_dimension=2000)


# --- settings the pipeline does not support -----------------------------------

_PAGE_NUMBER = {
    "core": {"name": "page_number_core_engine_yolo", "model_path": "/models/page-number.pt"},
    "bind": {"name": "page_number_bind_engine_base"},
}


@pytest.mark.parametrize("config, message", [
    ({"page_number": _PAGE_NUMBER, "chapter": _PAGE_NUMBER}, "Pipeline config has unsupported settings: chapter"),
    ({"page_number": {**_PAGE_NUMBER, "options": {}}}, "Pipeline page_number config has unsupported settings: options"),
    ({"page_number": {**_PAGE_NUMBER, "core": {**_PAGE_NUMBER["core"], "yolo_imgsz": 640}}},
     "page_number_core_engine_yolo|unsupported settings: yolo_imgsz"),
    ({"page_number": {**_PAGE_NUMBER, "bind": {"name": "page_number_bind_engine_base", "strict": True}}},
     "Pipeline page_number.bind config has unsupported settings: strict"),
], ids=["unknown stage", "key beside core and bind", "core setting", "bind setting"])
def test_an_unsupported_setting_fails_before_processing(config, message):
    pytest.importorskip("ultralytics")
    with pytest.raises(ValueError, match=message):
        process_batch_module._preflight_engine_requirements(config)


def test_the_supported_settings_pass():
    pytest.importorskip("ultralytics")
    process_batch_module._preflight_engine_requirements({"page_number": _PAGE_NUMBER})
