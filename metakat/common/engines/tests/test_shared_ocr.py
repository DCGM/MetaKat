from unittest.mock import patch

import pytest

from metakat.common import device as device_module
from metakat.common.device import runtime_device_scope
from metakat.common.engines import ocr
from metakat.engine_config import load_config_file, prepare_engine_config


def _make_shared_ocr_dir(tmp_path, filename, config, *, cuda_weights=True, cpu_weights=True):
    tmp_path.mkdir(parents=True, exist_ok=True)
    config_path = tmp_path / filename
    config_path.write_text(config)
    engine_config = prepare_engine_config(load_config_file(config_path), base_dir=tmp_path)
    model_dir = tmp_path / "model"
    model_dir.mkdir(exist_ok=True)
    (model_dir / "ocr_engine.json").write_text('{"checkpoint": "weights.pt"}')
    if cuda_weights:
        (model_dir / "weights.pt").touch()
    if cpu_weights:
        (model_dir / "weights.pt.cpu").touch()
    return engine_config, model_dir


@pytest.mark.parametrize("filename, config", [
    ("config.json", '{"backend": "ctc", "model_config_path": "model/ocr_engine.json"}'),
    ("scan-ocr.yaml", "backend: ctc\nmodel_config_path: model/ocr_engine.json\n"),
])
def test_ocr_is_available_inside_pipeline_scope(tmp_path, filename, config):
    engine_config, model_dir = _make_shared_ocr_dir(tmp_path, filename, config)

    assert ocr.load_ocr() is None
    with patch.object(ocr, "LineOCREngine") as load, \
         runtime_device_scope("cpu"), \
         ocr.shared_ocr_scope(engine_config, tmp_path):
        assert ocr.load_ocr() is load.return_value
        load.assert_called_once_with(
            model_config_path=model_dir / "ocr_engine.json", backend="ctc", device="cpu", batch_size=8,
        )
    assert ocr.load_ocr() is None


def test_single_archive_runs_on_cpu_and_cuda_hosts(tmp_path, monkeypatch):
    monkeypatch.delenv("METAKAT_DEVICE", raising=False)
    engine_config, model_dir = _make_shared_ocr_dir(
        tmp_path,
        "config.json",
        '{"backend": "transformer", "model_config_path": "model/ocr_engine.json"}',
    )

    with patch.object(device_module, "_cuda_availability", return_value=(False, 0)), \
         patch.object(ocr, "LineOCREngine") as load, \
         ocr.shared_ocr_scope(engine_config, tmp_path):
        ocr.load_ocr()
        load.assert_called_once_with(
            model_config_path=model_dir / "ocr_engine.json", backend="transformer", device="cpu", batch_size=8,
        )

    with patch.object(device_module, "_cuda_availability", return_value=(True, 2)), \
         patch.object(ocr, "LineOCREngine") as load, \
         ocr.shared_ocr_scope(engine_config, tmp_path):
        ocr.load_ocr()
        load.assert_called_once_with(
            model_config_path=model_dir / "ocr_engine.json", backend="transformer", device="cuda:0", batch_size=8,
        )

    with patch.object(device_module, "_cuda_availability", return_value=(True, 2)), \
         patch.object(ocr, "LineOCREngine") as load, \
         runtime_device_scope("cuda:1"), \
         ocr.shared_ocr_scope(engine_config, tmp_path):
        ocr.load_ocr()
        load.assert_called_once_with(
            model_config_path=model_dir / "ocr_engine.json", backend="transformer", device="cuda:1", batch_size=8,
        )


def test_optional_archive_device_override_is_respected(tmp_path):
    engine_config, model_dir = _make_shared_ocr_dir(
        tmp_path,
        "config.json",
        '{"backend": "ctc", "model_config_path": "model/ocr_engine.json", "device": "cpu"}',
    )

    with patch.object(device_module, "_cuda_availability", return_value=(True, 2)), \
         patch.object(ocr, "LineOCREngine") as load, \
         runtime_device_scope("cuda:1"), \
         ocr.shared_ocr_scope(engine_config, tmp_path):
        ocr.load_ocr()
        load.assert_called_once_with(
            model_config_path=model_dir / "ocr_engine.json", backend="ctc", device="cpu", batch_size=8,
        )


def test_missing_device_specific_checkpoint_reports_device_and_path(tmp_path):
    cpu_only_config, _ = _make_shared_ocr_dir(
        tmp_path / "cpu_only",
        "config.json",
        '{"backend": "ctc", "model_config_path": "model/ocr_engine.json"}',
        cuda_weights=False,
        cpu_weights=True,
    )
    with patch.object(device_module, "_cuda_availability", return_value=(True, 1)):
        with pytest.raises(FileNotFoundError, match=r"cuda:0.*weights\.pt$"):
            ocr.validate_ocr_config(cpu_only_config, tmp_path / "cpu_only", device="cuda:0")

    cuda_only_config, _ = _make_shared_ocr_dir(
        tmp_path / "cuda_only",
        "config.json",
        '{"backend": "ctc", "model_config_path": "model/ocr_engine.json"}',
        cuda_weights=True,
        cpu_weights=False,
    )
    with pytest.raises(FileNotFoundError, match=r"cpu.*weights\.pt\.cpu"):
        ocr.validate_ocr_config(cuda_only_config, tmp_path / "cuda_only", device="cpu")


def test_a_model_in_the_hugging_face_cache_finds_its_checkpoint_beside_the_link(tmp_path):
    # The cache keeps each file as a blob and links to it from the snapshot:
    # the checkpoint is beside the link, not beside the blob.
    blobs, snapshot = tmp_path / "blobs", tmp_path / "snapshots" / "c0ffee"
    blobs.mkdir()
    snapshot.mkdir(parents=True)
    for name, blob, content in (("ocr_engine.json", "a1", '{"checkpoint": "weights.pt"}'),
                                ("weights.pt.cpu", "b2", "cpu")):
        (blobs / blob).write_text(content)
        (snapshot / name).symlink_to(blobs / blob)

    options = ocr.validate_ocr_config(
        {"backend": "ctc", "model_config_path": str(snapshot / "ocr_engine.json")}, None, device="cpu")

    assert options["model_config_path"] == snapshot / "ocr_engine.json"
