"""A vision-language model served locally by vLLM, only while it is needed.

A local model is part of an engine, as a YOLO model is: its files come with
the engine, and `model_dir` with the `vllm_args` that belong to the model
(context length, image limit, chat template, ...) are in the engine
configuration. How vLLM runs on this machine is the machine's business and is
read from the environment, so the worker and a standalone process_batch run
it the same way:

| Variable | Default | Meaning |
|---|---|---|
| `VLLM_EXECUTABLE` | `vllm` | The `vllm` command, typically from vLLM's own environment, which pins its own torch. |
| `VLLM_GPU_MEMORY_UTILIZATION` | `0.85` | The fraction of the GPU's memory vLLM reserves. |
| `VLLM_STARTUP_TIMEOUT` | `900` | Seconds to wait until the server answers. |
| `VLLM_CUDA_VISIBLE_DEVICES` | - | The GPU(s) to run on; unset leaves CUDA_VISIBLE_DEVICES as it is. |
| `VLLM_PORT` | `18100` | The port of 127.0.0.1 vLLM listens on; two workers on one host network need two ports. |
| `VLLM_GPU_WAIT_TIMEOUT` | `600` | Seconds to wait for the GPU to have room for vLLM's share before starting it; `0` does not wait. |

`serve()` waits until the GPU has room for vLLM's share, starts `vllm serve`
as a process group of its own on VLLM_PORT of 127.0.0.1, waits until it
answers /health and yields the OpenAI-compatible base URL. A start spoiled by
another process on a shared GPU (see _MEMORY_ERRORS) is tried again. On leaving - normally or by an error - the whole group is
terminated, so all of its GPU memory returns to the system. vLLM's output goes
line by line to the `metakat.common.vlm.local_server.vllm` logger, so it is in
the worker's general log and in the job's; an error names its last lines.
"""
from __future__ import annotations

import contextlib
import logging
import math
import os
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from metakat.engine_config import require_known_keys

logger = logging.getLogger(__name__)
# vLLM's own output, line by line, so it is in the worker's logs: the general
# log and the job's.
vllm_logger = logging.getLogger(f"{__name__}.vllm")

# Set by the server itself from the machine's settings.
_RESERVED_ARGS = ("--host", "--port", "--gpu-memory-utilization", "--served-model-name", "--api-key")
_LOCAL_KEYS = {"model_dir", "served_model_name", "vllm_args"}
_STOP_TIMEOUT_SECONDS = 60.0
_POLL_SECONDS = 1.0
_LOG_TAIL_LINES = 40
_START_ATTEMPTS = 3
# Before the second and the third attempt.
_RETRY_PAUSES_SECONDS = (15.0, 30.0)
_GPU_POLL_SECONDS = 5.0
_GPU_WAIT_LOG_SECONDS = 60.0
# Free memory above vLLM's share, so a small change does not spoil its start.
_GPU_MARGIN_BYTES = 512 * 1024 ** 2
_GIB = 1024 ** 3
# What vLLM prints when another process on the GPU changed its memory while
# vLLM started: nothing is wrong with the model or the machine, so it is
# started again.
_MEMORY_ERRORS = {
    # vLLM, when free memory grew while it profiled the model.
    "Error in memory profiling": "another process released GPU memory while vLLM profiled the model",
    # vLLM, when free memory shrank while it profiled: its KV cache came out negative.
    "No available memory for the cache blocks": "another process took GPU memory while vLLM profiled the model",
    # vLLM, when less than its share was free as it started.
    "is less than desired GPU memory utilization": "less than vLLM's share of GPU memory was free as it started",
    # torch and CUDA, when an allocation failed.
    "CUDA out of memory": "the GPU ran out of memory while vLLM started",
    "CUDA error: out of memory": "the GPU ran out of memory while vLLM started",
    "CUBLAS_STATUS_ALLOC_FAILED": "the GPU ran out of memory while vLLM started",
}


@dataclass(frozen=True)
class LocalModelConfig:
    """The engine's part: which model, and the vLLM arguments it needs."""

    model_dir: str
    served_model_name: str
    vllm_args: tuple[str, ...] = ()

    @classmethod
    def from_config(cls, config: Mapping[str, Any], location: str = "Local VLM config") -> "LocalModelConfig":
        if not isinstance(config, Mapping):
            raise ValueError(f"{location} must be an object")
        require_known_keys(config, _LOCAL_KEYS, location)
        model_dir = config.get("model_dir")
        if not isinstance(model_dir, str) or not model_dir:
            raise ValueError(f"{location} needs model_dir")
        args = config.get("vllm_args") or ()
        if isinstance(args, (str, bytes)) or not all(isinstance(arg, str) for arg in args):
            raise ValueError(f"{location} vllm_args must be a list of strings")
        reserved = sorted({arg.split("=", 1)[0] for arg in args} & set(_RESERVED_ARGS))
        if reserved:
            raise ValueError(f"{location} vllm_args must not set {', '.join(reserved)}; the server sets it")
        return cls(
            model_dir=model_dir,
            served_model_name=config.get("served_model_name") or default_served_model_name(model_dir),
            vllm_args=tuple(args),
        )


@dataclass(frozen=True)
class VLLMSettings:
    """The machine's part, from the environment."""

    executable: str = "vllm"
    gpu_memory_utilization: float = 0.85
    startup_timeout: float = 900.0
    cuda_visible_devices: str | None = None
    port: int = 18100
    gpu_wait_timeout: float = 600.0

    @classmethod
    def from_environment(cls, environ: Mapping[str, str] = os.environ) -> "VLLMSettings":
        settings = cls(
            executable=environ.get("VLLM_EXECUTABLE") or cls.executable,
            gpu_memory_utilization=float(environ.get("VLLM_GPU_MEMORY_UTILIZATION") or cls.gpu_memory_utilization),
            startup_timeout=float(environ.get("VLLM_STARTUP_TIMEOUT") or cls.startup_timeout),
            cuda_visible_devices=environ.get("VLLM_CUDA_VISIBLE_DEVICES") or None,
            port=int(environ.get("VLLM_PORT") or cls.port),
            gpu_wait_timeout=float(environ.get("VLLM_GPU_WAIT_TIMEOUT") or cls.gpu_wait_timeout),
        )
        if not 0 < settings.gpu_memory_utilization <= 1:
            raise ValueError("VLLM_GPU_MEMORY_UTILIZATION must be in (0, 1]")
        if not 0 < settings.port < 65536:
            raise ValueError("VLLM_PORT must be a port number, 1 to 65535")
        if settings.gpu_wait_timeout < 0:
            raise ValueError("VLLM_GPU_WAIT_TIMEOUT must not be negative")
        return settings


@contextlib.contextmanager
def serve(model: LocalModelConfig, settings: VLLMSettings | None = None) -> Iterator[str]:
    """Run vLLM for the duration of the block; yields its /v1 base URL."""
    settings = settings or VLLMSettings.from_environment()
    environment = dict(os.environ)
    executable_dir = os.path.dirname(settings.executable)
    if executable_dir:
        # As activating vLLM's environment would: vLLM runs tools installed
        # beside it, such as ninja when it compiles the model.
        environment["PATH"] = os.pathsep.join(filter(None, (executable_dir, environment.get("PATH"))))
    if settings.cuda_visible_devices is not None:
        environment["CUDA_VISIBLE_DEVICES"] = settings.cuda_visible_devices

    process, output = _start(model, settings, environment)
    try:
        yield f"http://127.0.0.1:{settings.port}/v1"
    finally:
        _stop(process)
        output.join()
        logger.info("vLLM for %s stopped", model.served_model_name)


def _start(model: LocalModelConfig, settings: VLLMSettings,
           environment: Mapping[str, str]) -> tuple[subprocess.Popen, "_Output"]:
    """Start vLLM and wait until it answers; returns the process and its output.

    vLLM sizes its KV cache from how much GPU memory became used while it loaded
    and profiled the model, so another process on a shared GPU that takes or
    releases memory meanwhile spoils the start (_MEMORY_ERRORS). Nothing is
    wrong with the model or the machine then, so after a pause and once the GPU
    has room again it is started again, up to _START_ATTEMPTS times in all. Any
    other failure is reported at once.
    """
    port = settings.port
    command = [
        settings.executable, "serve", model.model_dir,
        "--served-model-name", model.served_model_name,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--gpu-memory-utilization", str(settings.gpu_memory_utilization),
        *model.vllm_args,
    ]
    for attempt in range(1, _START_ATTEMPTS + 1):
        _check_port_free(port)
        _wait_for_gpu_room(model, settings, environment)
        logger.info("Starting vLLM for %s on port %d: %s", model.served_model_name, port, " ".join(command))
        started = time.monotonic()
        try:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=environment,
                                       start_new_session=True)
        except OSError as error:
            raise RuntimeError(f"Cannot start vLLM ({settings.executable}): {error}") from error
        output = _Output(process)
        try:
            _wait_until_healthy(process, port, settings.startup_timeout, output)
        except BaseException:
            _stop(process)
            output.join()
            reason = output.memory_error()
            if attempt < _START_ATTEMPTS and reason:
                pause = _RETRY_PAUSES_SECONDS[attempt - 1]
                logger.warning("vLLM for %s did not start: %s; starting it again in %.0f s (attempt %d of %d)",
                               model.served_model_name, reason, pause, attempt + 1, _START_ATTEMPTS)
                time.sleep(pause)
                continue
            raise
        logger.info("vLLM serving %s after %.0f s", model.served_model_name, time.monotonic() - started)
        return process, output
    raise AssertionError("unreachable")


def _check_port_free(port: int) -> None:
    """Fail at once, and clearly, if something else listens on the port vLLM is to use."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        # As vLLM's server binds: connections that are closing do not count.
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError as error:
            raise RuntimeError(f"Port {port} of 127.0.0.1 is in use, so vLLM cannot listen on it; "
                               f"set VLLM_PORT to a free port ({error})") from error


def _wait_for_gpu_room(model: LocalModelConfig, settings: VLLMSettings, environment: Mapping[str, str]) -> None:
    """Wait until the GPU vLLM runs on has its share free, and a margin.

    vLLM needs that much free as it starts, and starting it while another
    process holds the memory would only fail after loading the model.
    """
    if settings.gpu_wait_timeout <= 0:
        return
    memory = _gpu_memory(environment.get("CUDA_VISIBLE_DEVICES"))
    if memory is None:
        return
    device, free, total = memory
    needed = math.ceil(total * settings.gpu_memory_utilization) + _GPU_MARGIN_BYTES
    if free >= needed:
        return
    started = time.monotonic()
    deadline = started + settings.gpu_wait_timeout
    logged = None
    while free < needed:
        now = time.monotonic()
        if now >= deadline:
            raise RuntimeError(
                f"GPU {device} had only {free / _GIB:.1f} GiB free of the {needed / _GIB:.1f} GiB vLLM needs "
                f"for {model.served_model_name} (VLLM_GPU_MEMORY_UTILIZATION {settings.gpu_memory_utilization} "
                f"of {total / _GIB:.1f} GiB) for {settings.gpu_wait_timeout:.0f} s; other processes hold the rest"
            )
        if logged is None or now - logged >= _GPU_WAIT_LOG_SECONDS:
            logger.info("Waiting for %.1f GiB free on GPU %s to start vLLM for %s; %.1f GiB free now",
                        needed / _GIB, device, model.served_model_name, free / _GIB)
            logged = now
        time.sleep(_GPU_POLL_SECONDS)
        memory = _gpu_memory(environment.get("CUDA_VISIBLE_DEVICES"))
        if memory is None:
            return
        device, free, total = memory
    logger.info("GPU %s has room for vLLM after %.0f s", device, time.monotonic() - started)


def _gpu_memory(cuda_visible_devices: str | None) -> tuple[str, int, int] | None:
    """The GPU vLLM will run on (the first visible one), its free and total memory in bytes.

    Read through NVML, which, unlike torch, does not make this process hold GPU
    memory of its own. None if it cannot be read: then vLLM's own check stands.
    A GPU given by index is counted as NVML counts (in PCI bus order).
    """
    device = (cuda_visible_devices or "0").split(",")[0].strip()
    try:
        import pynvml
    except ImportError:
        logger.warning("Cannot check the GPU's free memory before starting vLLM: pynvml is not installed")
        return None
    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError as error:
        logger.warning("Cannot check the GPU's free memory before starting vLLM: %s", error)
        return None
    try:
        if device.startswith(("GPU-", "MIG-")):
            handle = pynvml.nvmlDeviceGetHandleByUUID(device)
        else:
            handle = pynvml.nvmlDeviceGetHandleByIndex(int(device))
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return device, int(info.free), int(info.total)
    except (pynvml.NVMLError, ValueError) as error:
        logger.warning("Cannot check the free memory of GPU %s before starting vLLM: %s", device, error)
        return None
    finally:
        with contextlib.suppress(pynvml.NVMLError):
            pynvml.nvmlShutdown()


class _Output:
    """Logs vLLM's output as it comes and keeps its last lines for an error message."""

    def __init__(self, process: subprocess.Popen) -> None:
        self._lines: deque[str] = deque(maxlen=_LOG_TAIL_LINES)
        self._seen: list[str] = []
        self._thread = threading.Thread(target=self._read, args=(process.stdout,), name="vllm-output", daemon=True)
        self._thread.start()

    def _read(self, stream) -> None:
        with stream:
            for raw in stream:
                line = raw.decode("utf-8", errors="replace").rstrip()
                if line:
                    self._lines.append(line)
                    self._seen.extend(text for text in _MEMORY_ERRORS if text in line and text not in self._seen)
                    vllm_logger.info("%s", line)

    def join(self, timeout: float = 10.0) -> None:
        self._thread.join(timeout)

    def memory_error(self) -> str | None:
        """Why the GPU's memory spoiled the start, if one of _MEMORY_ERRORS was printed (the first one)."""
        return _MEMORY_ERRORS[self._seen[0]] if self._seen else None

    def tail(self) -> str:
        return "\n".join(self._lines) or "(no output)"


def _wait_until_healthy(process: subprocess.Popen, port: int, timeout: float, output: _Output) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            # Everything it wrote before exiting, not just what was read so far.
            output.join()
            raise RuntimeError(
                f"vLLM exited with code {process.returncode} before it was ready:\n{output.tail()}"
            )
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        time.sleep(_POLL_SECONDS)
    raise RuntimeError(f"vLLM did not become ready within {timeout:.0f} s:\n{output.tail()}")


def _stop(process: subprocess.Popen) -> None:
    # The whole group: vLLM runs its engine in child processes, and they hold
    # the GPU memory. A child left behind by a server that already exited is
    # killed too.
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=_STOP_TIMEOUT_SECONDS)
        except ProcessLookupError:
            pass
        except subprocess.TimeoutExpired:
            logger.warning("vLLM did not stop within %.0f s; killing it", _STOP_TIMEOUT_SECONDS)
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, signal.SIGKILL)
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(timeout=10)


def default_served_model_name(model_dir: str) -> str:
    """The model's name when the configuration gives none: its directory's name.

    A whole repository in the Hugging Face cache (`hf://` references) lies in
    `models--<owner>--<repo>/snapshots/<commit>`; it is named after the repo,
    not the commit.
    """
    path = Path(model_dir)
    repo_dir = path.parent.parent.name
    if path.parent.name == "snapshots" and repo_dir.startswith("models--") and repo_dir.count("--") >= 2:
        return repo_dir.rsplit("--", 1)[1]
    return path.name


def local_model_locations(config: Any, location: str = "") -> list[str]:
    """Where a configuration sets up a local vLLM server: every `vllm_server` key, by path.

    A job override must not: a local model is part of the engine, and its
    settings start a process on the worker.
    """
    found = []
    if isinstance(config, Mapping):
        for key, value in config.items():
            path = f"{location}.{key}" if location else str(key)
            if key == "vllm_server":
                found.append(path)
            else:
                found.extend(local_model_locations(value, path))
    elif isinstance(config, list):
        for index, value in enumerate(config):
            found.extend(local_model_locations(value, f"{location}[{index}]"))
    return found

