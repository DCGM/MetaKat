import json
import os
import socket
import urllib.request

import pytest

from metakat.common.vlm import local_server
from metakat.common.vlm.local_server import (
    LocalModelConfig,
    VLLMSettings,
    local_model_locations,
    serve,
)

_GIB = 1024 ** 3

def _port_open(port: int) -> bool:
    with socket.socket() as probe:
        return probe.connect_ex(("127.0.0.1", port)) == 0


def _starts(fake_vllm) -> int:
    return int((fake_vllm.parent / (fake_vllm.name + ".starts")).read_text())


def test_the_server_runs_only_inside_the_block(fake_vllm, monkeypatch):
    model = LocalModelConfig.from_config({"model_dir": "/models/qwen-biblio", "vllm_args": ["--max-model-len", "8192"]})
    port = int(os.environ["VLLM_PORT"])

    with serve(model) as api_url:
        assert api_url == f"http://127.0.0.1:{port}/v1"
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as response:
            assert response.status == 200
    assert not _port_open(port)

    args = json.loads(fake_vllm.read_text())
    assert args[:2] == ["serve", "/models/qwen-biblio"]
    assert args[args.index("--served-model-name") + 1] == "qwen-biblio"
    assert args[args.index("--host") + 1] == "127.0.0.1"
    assert args[args.index("--port") + 1] == str(port)
    assert args[args.index("--gpu-memory-utilization") + 1] == "0.85"
    assert args[-2:] == ["--max-model-len", "8192"]


def test_the_server_stops_when_the_block_fails(fake_vllm):
    with pytest.raises(KeyError):
        with serve(LocalModelConfig.from_config({"model_dir": "/models/m"})) as api_url:
            port = int(api_url.rsplit(":", 1)[1].split("/")[0])
            raise KeyError("boom")
    assert not _port_open(port)


def test_a_server_that_dies_while_starting_reports_its_log_at_once(fake_vllm, monkeypatch):
    monkeypatch.setenv("FAKE_VLLM_FAIL", "1")

    with pytest.raises(RuntimeError, match="(?s)exited with code 3.*unrecognized arguments"):
        with serve(LocalModelConfig.from_config({"model_dir": "/models/m"})):
            pass
    assert _starts(fake_vllm) == 1


def test_the_server_output_goes_to_the_log(fake_vllm, monkeypatch, caplog):
    monkeypatch.setenv("FAKE_VLLM_FAIL", "1")

    with caplog.at_level("INFO", logger="metakat.common.vlm.local_server.vllm"):
        with pytest.raises(RuntimeError):
            with serve(LocalModelConfig.from_config({"model_dir": "/models/m"})):
                pass

    assert [r.getMessage() for r in caplog.records if r.name.endswith(".vllm")] == [
        "vllm: error: unrecognized arguments: --bogus"]


@pytest.mark.parametrize("error", [
    "AssertionError: Error in memory profiling. Initial free memory 8.65 GiB, current free memory 16.04 GiB.",
    "ValueError: No available memory for the cache blocks. Try increasing `gpu_memory_utilization`",
    "ValueError: Free memory on device cuda:0 (5.1/23.5 GiB) on startup is less than desired GPU memory "
    "utilization (0.3, 7.1 GiB).",
    "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1.00 GiB.",
    "RuntimeError: CUDA error: out of memory",
    "RuntimeError: CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`",
])
def test_a_start_spoiled_by_another_process_on_the_gpu_is_tried_again(fake_vllm, monkeypatch, caplog, error):
    monkeypatch.setenv("FAKE_VLLM_MEMORY_FAILURES", "2")
    monkeypatch.setenv("FAKE_VLLM_MEMORY_ERROR", error)

    with caplog.at_level("WARNING", logger="metakat.common.vlm.local_server"):
        with serve(LocalModelConfig.from_config({"model_dir": "/models/m"})) as api_url:
            assert api_url.startswith("http://127.0.0.1:")
    assert _starts(fake_vllm) == 3
    retries = [r.getMessage() for r in caplog.records if r.name == "metakat.common.vlm.local_server"]
    assert len(retries) == 2 and all("starting it again" in message for message in retries)


def test_a_start_spoiled_every_time_fails_after_three_attempts(fake_vllm, monkeypatch):
    monkeypatch.setenv("FAKE_VLLM_MEMORY_FAILURES", "9")
    monkeypatch.setenv("FAKE_VLLM_MEMORY_ERROR", "AssertionError: Error in memory profiling.")

    with pytest.raises(RuntimeError, match="(?s)exited with code 1.*Error in memory profiling"):
        with serve(LocalModelConfig.from_config({"model_dir": "/models/m"})):
            pass
    assert _starts(fake_vllm) == 3


def test_a_retry_pauses_first(fake_vllm, monkeypatch):
    monkeypatch.setenv("FAKE_VLLM_MEMORY_FAILURES", "2")
    monkeypatch.setenv("FAKE_VLLM_MEMORY_ERROR", "AssertionError: Error in memory profiling.")
    monkeypatch.setattr(local_server, "_RETRY_PAUSES_SECONDS", (0.2, 0.4))
    pauses = []
    sleep = local_server.time.sleep
    monkeypatch.setattr(local_server.time, "sleep", lambda seconds: (pauses.append(seconds), sleep(seconds)))

    with serve(LocalModelConfig.from_config({"model_dir": "/models/m"})):
        pass
    assert [p for p in pauses if p in (0.2, 0.4)] == [0.2, 0.4]


def test_a_port_in_use_is_reported_before_starting(fake_vllm):
    port = int(os.environ["VLLM_PORT"])
    with socket.socket() as other:
        other.bind(("127.0.0.1", port))
        other.listen()
        with pytest.raises(RuntimeError, match=f"Port {port} of 127.0.0.1 is in use.*VLLM_PORT"):
            with serve(LocalModelConfig.from_config({"model_dir": "/models/m"})):
                pass
    assert not (fake_vllm.parent / (fake_vllm.name + ".starts")).exists()


def test_the_next_server_reuses_the_port(fake_vllm):
    for _ in range(2):
        with serve(LocalModelConfig.from_config({"model_dir": "/models/m"})) as api_url:
            with urllib.request.urlopen(api_url.removesuffix("/v1") + "/health") as response:
                assert response.status == 200
    assert _starts(fake_vllm) == 2


class _FakeGpu:
    """Free memory of a 24 GiB GPU, one reading after another; the last one stays."""

    def __init__(self, monkeypatch, *free_gib):
        self.readings = list(free_gib)
        self.devices = []
        monkeypatch.setenv("VLLM_GPU_WAIT_TIMEOUT", "30")
        monkeypatch.setenv("VLLM_GPU_MEMORY_UTILIZATION", "0.3")
        monkeypatch.setattr(local_server, "_GPU_POLL_SECONDS", 0.01)
        monkeypatch.setattr(local_server, "_gpu_memory", self)

    def __call__(self, cuda_visible_devices):
        self.devices.append(cuda_visible_devices)
        free = self.readings.pop(0) if len(self.readings) > 1 else self.readings[0]
        return "0", int(free * _GIB), 24 * _GIB


def test_vllm_starts_once_the_gpu_has_room(fake_vllm, monkeypatch, caplog):
    # 0.3 of 24 GiB is 7.2 GiB, and 0.5 GiB of margin: 7.7 GiB.
    gpu = _FakeGpu(monkeypatch, 3.0, 7.5, 7.8)

    with caplog.at_level("INFO", logger="metakat.common.vlm.local_server"):
        with serve(LocalModelConfig.from_config({"model_dir": "/models/m"})):
            pass
    assert len(gpu.devices) == 3
    assert any("Waiting for 7.7 GiB free on GPU 0" in r.getMessage() and "3.0 GiB free now" in r.getMessage()
               for r in caplog.records)
    assert _starts(fake_vllm) == 1


def test_a_gpu_without_room_fails_the_start_after_the_wait(fake_vllm, monkeypatch):
    _FakeGpu(monkeypatch, 3.0)
    monkeypatch.setenv("VLLM_GPU_WAIT_TIMEOUT", "0.1")

    with pytest.raises(RuntimeError, match=r"GPU 0 had only 3\.0 GiB free of the 7\.7 GiB vLLM needs for m"):
        with serve(LocalModelConfig.from_config({"model_dir": "/models/m"})):
            pass
    assert not (fake_vllm.parent / (fake_vllm.name + ".starts")).exists()


def test_the_gpu_checked_is_the_one_vllm_runs_on(fake_vllm, monkeypatch):
    gpu = _FakeGpu(monkeypatch, 20.0)
    monkeypatch.setenv("VLLM_CUDA_VISIBLE_DEVICES", "1,2")

    with serve(LocalModelConfig.from_config({"model_dir": "/models/m"})):
        pass
    assert gpu.devices == ["1,2"]


def test_no_wait_when_the_gpu_cannot_be_read(fake_vllm, monkeypatch):
    monkeypatch.setenv("VLLM_GPU_WAIT_TIMEOUT", "30")
    monkeypatch.setattr(local_server, "_gpu_memory", lambda devices: None)

    with serve(LocalModelConfig.from_config({"model_dir": "/models/m"})):
        pass
    assert _starts(fake_vllm) == 1


def test_a_missing_executable_is_reported(monkeypatch):
    monkeypatch.setenv("VLLM_EXECUTABLE", "/nonexistent/vllm")

    with pytest.raises(RuntimeError, match="Cannot start vLLM"):
        with serve(LocalModelConfig.from_config({"model_dir": "/models/m"})):
            pass


def test_machine_settings_come_from_the_environment():
    settings = VLLMSettings.from_environment({
        "VLLM_EXECUTABLE": "/opt/vllm/bin/vllm",
        "VLLM_GPU_MEMORY_UTILIZATION": "0.6",
        "VLLM_STARTUP_TIMEOUT": "120",
        "VLLM_CUDA_VISIBLE_DEVICES": "1",
        "VLLM_PORT": "18101",
        "VLLM_GPU_WAIT_TIMEOUT": "0",
    })
    assert settings == VLLMSettings(executable="/opt/vllm/bin/vllm", gpu_memory_utilization=0.6, startup_timeout=120.0,
                                    cuda_visible_devices="1", port=18101, gpu_wait_timeout=0.0)
    assert VLLMSettings.from_environment({}) == VLLMSettings()
    assert (VLLMSettings().port, VLLMSettings().gpu_wait_timeout) == (18100, 600.0)
    for name, value in [("VLLM_GPU_MEMORY_UTILIZATION", "1.5"), ("VLLM_PORT", "70000"),
                        ("VLLM_GPU_WAIT_TIMEOUT", "-1")]:
        with pytest.raises(ValueError, match=name):
            VLLMSettings.from_environment({name: value})


@pytest.mark.parametrize("config, message", [
    ({}, "needs model_dir"),
    ({"model_dir": "m", "vllm_args": ["--port", "1"]}, "must not set --port"),
    ({"model_dir": "m", "vllm_args": ["--gpu-memory-utilization=0.9"]}, "must not set --gpu-memory-utilization"),
    ({"model_dir": "m", "vllm_args": "--max-model-len 8192"}, "list of strings"),
    ({"model_dir": "m", "command": ["rm"]}, "unsupported settings: command"),
])
def test_invalid_local_model_configuration_is_rejected(config, message):
    with pytest.raises(ValueError, match=message):
        LocalModelConfig.from_config(config)


def test_local_models_are_found_anywhere_in_a_configuration():
    override = {
        "biblio": {"core": {"name": "biblio_core_engine_vlm_prompts_monograph", "vlm": {"vllm_server": {"model_dir": "m"}}}},
        "toc": {"core": {"stages": [{"vlm": {"vllm_server": {}}}]}},
        "page_type": {"core": {"vlm": {"model": "x"}}},
    }
    assert local_model_locations(override) == ["biblio.core.vlm.vllm_server", "toc.core.stages[0].vlm.vllm_server"]
    assert local_model_locations(None) == []


@pytest.mark.parametrize("model_dir, name", [
    ("/engine/models/metakat-chapter-toc-qwen", "metakat-chapter-toc-qwen"),
    # hf:// references resolve into the Hugging Face cache: a whole repo is named after it, not its commit.
    ("/data/huggingface/hub/models--BUT-FIT--metakat-chapter-toc-qwen/snapshots/1ac0a90d", "metakat-chapter-toc-qwen"),
    ("/data/huggingface/hub/models--BUT-FIT--multi/snapshots/1ac0a90d/qwen", "qwen"),
])
def test_a_model_without_a_served_name_is_named_after_its_directory_or_repo(model_dir, name):
    assert local_server.default_served_model_name(model_dir) == name
