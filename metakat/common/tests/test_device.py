from unittest import mock

import pytest

from metakat.common import device as device_module
from metakat.common.device import (
    DEVICE_ENV_VAR,
    get_runtime_device_spec,
    normalize_device_spec,
    resolve_device,
    runtime_device_scope,
)


@pytest.mark.parametrize("raw, expected", [
    ("auto", "auto"),
    (" AUTO ", "auto"),
    ("cpu", "cpu"),
    ("CPU", "cpu"),
    ("cuda", "cuda"),
    ("CUDA", "cuda"),
    ("cuda:0", "cuda:0"),
    ("CUDA:02", "cuda:2"),
])
def test_normalize_device_spec_accepts_valid_strings(raw, expected):
    assert normalize_device_spec(raw) == expected


@pytest.mark.parametrize("raw, expected", [
    (0, "cuda:0"),
    (2, "cuda:2"),
    ("0", "cuda:0"),
    (" 3 ", "cuda:3"),
])
def test_normalize_device_spec_accepts_gpu_indices_when_allowed(raw, expected):
    assert normalize_device_spec(raw, allow_index=True) == expected
    with pytest.raises(ValueError):
        normalize_device_spec(raw)


@pytest.mark.parametrize("raw", [
    "",
    "   ",
    "gpu",
    "mps",
    "cuda:",
    "cuda:-1",
    "cuda:+0",
    "cuda:abc",
    "cuda:²",
    -1,
    True,
    False,
    None,
])
def test_normalize_device_spec_rejects_invalid_values(raw):
    with pytest.raises(ValueError):
        normalize_device_spec(raw, allow_index=True)


def test_normalize_device_spec_accepts_torch_device():
    torch = pytest.importorskip("torch")
    assert normalize_device_spec(torch.device("cpu")) == "cpu"
    assert normalize_device_spec(torch.device("cuda")) == "cuda"
    assert normalize_device_spec(torch.device("cuda:1")) == "cuda:1"
    with pytest.raises(ValueError, match="Unsupported device"):
        normalize_device_spec(torch.device("meta"))


def test_resolve_device_cpu_only_host(monkeypatch):
    monkeypatch.delenv(DEVICE_ENV_VAR, raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    with mock.patch.object(device_module, "_cuda_availability", return_value=(False, 0)) as probe:
        assert resolve_device("cpu") == "cpu"
        probe.assert_not_called()

        assert resolve_device("auto") == "cpu"
        assert resolve_device() == "cpu"

        with pytest.raises(RuntimeError, match="Requested device 'cuda', but no CUDA device is available"):
            resolve_device("cuda")
        with pytest.raises(RuntimeError, match="Requested device 'cuda:0', but no CUDA device is available"):
            resolve_device("cuda:0")


def test_resolve_device_cuda_visibility_and_indexing(monkeypatch):
    monkeypatch.delenv(DEVICE_ENV_VAR, raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")

    with mock.patch.object(device_module, "_cuda_availability", return_value=(True, 2)):
        assert resolve_device("auto") == "cuda:0"
        assert resolve_device() == "cuda:0"
        assert resolve_device("cpu") == "cpu"
        assert resolve_device("cuda") == "cuda:0"
        assert resolve_device("cuda:0") == "cuda:0"
        assert resolve_device("cuda:1") == "cuda:1"
        assert resolve_device(1, allow_index=True) == "cuda:1"

        with pytest.raises(
            RuntimeError,
            match=r"Requested device 'cuda:2', but only 2 CUDA device\(s\) visible.*0\.\.1.*CUDA_VISIBLE_DEVICES='2,3'",
        ):
            resolve_device("cuda:2")


def test_resolve_device_reports_empty_cuda_visible_devices(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    with mock.patch.object(device_module, "_cuda_availability", return_value=(False, 0)):
        assert resolve_device("auto") == "cpu"
        with pytest.raises(RuntimeError, match=r"no CUDA device is available \(CUDA_VISIBLE_DEVICES=''\)"):
            resolve_device("cuda:0")


def test_runtime_device_precedence_env_scope_and_explicit(monkeypatch):
    monkeypatch.setenv(DEVICE_ENV_VAR, "cuda:1")
    assert get_runtime_device_spec() == "cuda:1"

    with mock.patch.object(device_module, "_cuda_availability", return_value=(True, 2)):
        assert resolve_device() == "cuda:1"

        with runtime_device_scope("cpu"):
            assert get_runtime_device_spec() == "cpu"
            assert resolve_device() == "cpu"
            assert resolve_device("cuda:0") == "cuda:0"
            with runtime_device_scope(None):
                assert get_runtime_device_spec() == "cpu"

        assert get_runtime_device_spec() == "cuda:1"
        assert resolve_device() == "cuda:1"
