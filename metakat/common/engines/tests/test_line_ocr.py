import json
from unittest import mock

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")
torch = pytest.importorskip("torch")

from metakat.common import device as device_module
from metakat.common.engines.ocr import LineOCREngine


class CTCExport(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.shape[2] == 16 and x.shape[3] % 32 == 0
        assert x.dtype == torch.float32 and x.max() <= 1
        assert not x[:, :, :, :32].any()
        first_letter = (x[:, 0].amax((1, 2)) > 0.5).long()
        blank = torch.full_like(first_letter, 2)
        tokens = torch.stack(
            [first_letter, first_letter, blank, first_letter, blank], dim=1
        )
        return torch.nn.functional.one_hot(tokens, 3).transpose(1, 2).float()


class TransformerExport(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("weight", torch.ones(1))

    @torch.jit.export
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        assert x.shape[2] == 16 and x.shape[3] == 1088
        assert x.dtype == self.weight.dtype
        assert not x[:, :, :, :450].any()
        return (x[:, 0].amax((1, 2)) > 0.5).long()

    @torch.jit.export
    def adapt(self, x: torch.Tensor) -> torch.Tensor:
        return x

    @torch.jit.export
    def decode_step(self, encoded: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
        assert (prefix[:, 0] == 2).all()
        boundary = torch.full_like(encoded, 2)
        if prefix.shape[1] == 1:
            token = torch.where(encoded == 1, encoded, boundary)
        elif prefix.shape[1] == 2:
            token = torch.full_like(encoded, 3)
        elif prefix.shape[1] == 3:
            token = torch.zeros_like(encoded)
        else:
            token = boundary
        return torch.nn.functional.one_hot(token, 4).float()


def write_model(tmp_path, model=None, **config):
    config_path = tmp_path / "ocr_engine.json"
    config_path.write_text(json.dumps({
        "checkpoint": "./model.pt",
        "characters": ["a", "b"],
        "line_px_height": 16,
        "max_line_width": 128,
        **config,
    }))
    if model is not None:
        torch.jit.script(model).save(str(tmp_path / "model.pt.cpu"))
    return config_path


def test_ctc_collapses_repeats_and_preserves_input_order(tmp_path):
    engine = LineOCREngine(write_model(tmp_path, CTCExport()), backend="ctc", device="cpu", batch_size=2)
    crops = [
        np.full((16, 20, 3), 255, dtype=np.uint8),
        np.zeros((8, 30, 3), dtype=np.uint8),
        np.zeros((32, 80, 3), dtype=np.uint8),
    ]

    assert engine.recognize_lines(crops) == ["bb", "aa", "aa"]
    assert engine.recognize_lines([]) == []


def test_transformer_stops_each_line_and_skips_ignored_tokens(tmp_path):
    config = write_model(tmp_path, TransformerExport(), exported="true")
    engine = LineOCREngine(config, backend="transformer", device="cpu", batch_size=8)
    crops = [
        np.zeros((16, 30, 3), dtype=np.uint8),
        np.full((16, 60, 3), 255, dtype=np.uint8),
    ]

    assert engine.recognize_lines(crops) == ["", "ba"]


def test_rejects_invalid_or_oversized_crops(tmp_path):
    engine = LineOCREngine(write_model(tmp_path, CTCExport()), backend="ctc", device="cpu")

    with pytest.raises(ValueError, match="nonempty uint8 BGR"):
        engine.recognize_lines([np.zeros((16, 20), dtype=np.uint8)])
    with pytest.raises(ValueError, match="exceeding 128"):
        engine.recognize_lines([np.zeros((8, 70, 3), dtype=np.uint8)])


def test_checks_export_flag_and_device_checkpoint(tmp_path):
    config = write_model(tmp_path, exported="false")

    with pytest.raises(ValueError, match="exported PERO TorchScript"):
        LineOCREngine(config, backend="transformer", device="cpu")
    with pytest.raises(FileNotFoundError, match=r"cpu.*model\.pt\.cpu"):
        LineOCREngine(config, backend="ctc", device="cpu")
    with mock.patch.object(device_module, "_cuda_availability", return_value=(True, 1)):
        with pytest.raises(FileNotFoundError, match=r"cuda:0.*model\.pt$"):
            LineOCREngine(config, backend="ctc", device="cuda")
    with mock.patch.object(device_module, "_cuda_availability", return_value=(False, 0)):
        with pytest.raises(RuntimeError, match="no CUDA device is available"):
            LineOCREngine(config, backend="ctc", device="cuda:0")


def test_selects_checkpoint_variant_for_resolved_device(tmp_path):
    config = write_model(tmp_path, CTCExport())
    (tmp_path / "model.pt").touch()

    with mock.patch.object(device_module, "_cuda_availability", return_value=(False, 0)):
        cpu_engine = LineOCREngine(config, backend="ctc", device="auto")
    assert cpu_engine.device == torch.device("cpu")

    fake_model = mock.Mock()
    fake_model.eval.return_value = fake_model
    with mock.patch.object(device_module, "_cuda_availability", return_value=(True, 2)), \
         mock.patch.object(torch.jit, "load", return_value=fake_model) as jit_load:
        cuda_engine = LineOCREngine(config, backend="ctc", device="cuda:1")
    assert cuda_engine.device == torch.device("cuda:1")
    jit_load.assert_called_once_with(str(tmp_path / "model.pt"), map_location=torch.device("cuda:1"))
