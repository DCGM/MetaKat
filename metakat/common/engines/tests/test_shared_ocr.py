from unittest.mock import patch

import pytest

from metakat.common.engines import ocr
from metakat.engine_config import load_config_file, prepare_engine_config


@pytest.mark.parametrize("filename, config", [
    ("config.json", '{"backend": "ctc", "model_config_path": "model/ocr_engine.json"}'),
    ("scan-ocr.yaml", "backend: ctc\nmodel_config_path: model/ocr_engine.json\n"),
])
def test_ocr_is_available_inside_pipeline_scope(tmp_path, filename, config):
    config_path = tmp_path / filename
    config_path.write_text(config)
    engine_config = prepare_engine_config(load_config_file(config_path), base_dir=tmp_path)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "ocr_engine.json").write_text('{"checkpoint": "weights.pt"}')
    (model_dir / "weights.pt.cpu").touch()

    assert ocr.load_ocr() is None
    with patch.object(ocr, "LineOCREngine") as load, ocr.shared_ocr_scope(engine_config, tmp_path):
        assert ocr.load_ocr() is load.return_value
        load.assert_called_once_with(
            model_config_path=model_dir / "ocr_engine.json", backend="ctc", device="cpu", batch_size=8,
        )
    assert ocr.load_ocr() is None
