"""Runtime device specification and resolution shared across MetaKat engines.

MetaKat processes choose their execution device at runtime rather than baking
host-specific GPU indices into engine archives:

1. An explicit per-engine override (Python caller argument, or an optional
   ``device`` / ``yolo_device`` key in a stage config for tailored setups).
2. Otherwise, an active :func:`runtime_device_scope` (set by
   ``process_batch`` / ``MetakatWorker``) is used.
3. Otherwise, the ``METAKAT_DEVICE`` environment variable is read.
4. If none of the above is set, ``"auto"`` is used: the first visible CUDA
   device (``"cuda:0"``) when CUDA is available, falling back to ``"cpu"``.

Supported specifications are ``auto``, ``cpu``, ``cuda``, and ``cuda:<index>``
where ``<index>`` is a zero-based index into the CUDA devices visible to the
current process (respecting ``CUDA_VISIBLE_DEVICES``). An explicit CUDA request
fails clearly when CUDA is unavailable or the requested index is out of range.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

__all__ = [
    "DEFAULT_DEVICE_SPEC",
    "DEVICE_ENV_VAR",
    "get_runtime_device_spec",
    "normalize_device_spec",
    "resolve_device",
    "runtime_device_scope",
]

DEVICE_ENV_VAR = "METAKAT_DEVICE"
DEFAULT_DEVICE_SPEC = "auto"

_runtime_device_spec: ContextVar[str | None] = ContextVar(
    "metakat_runtime_device_spec",
    default=None,
)


def normalize_device_spec(
    device: Any,
    *,
    allow_index: bool = False,
) -> str:
    """Validate and canonicalize a MetaKat device specification without importing torch."""
    if _is_torch_device(device):
        device_type = device.type
        device_index = device.index
        if device_type == "cpu" and device_index is None:
            return "cpu"
        if device_type == "cuda":
            if device_index is None:
                return "cuda"
            if isinstance(device_index, int) and device_index >= 0:
                return f"cuda:{device_index}"
        raise ValueError(
            f"Unsupported device {device!r}; expected auto, cpu, cuda, or cuda:<index>"
        )

    if allow_index and type(device) is int:
        if device < 0:
            raise ValueError(
                f"Device index must be a non-negative integer, got {device!r}"
            )
        return f"cuda:{device}"

    if not isinstance(device, str):
        expected = (
            "auto, cpu, cuda, cuda:<index>, or a non-negative GPU index"
            if allow_index
            else "auto, cpu, cuda, or cuda:<index>"
        )
        raise ValueError(f"Invalid device {device!r}; expected {expected}")

    text = device.strip().lower()
    if text in ("auto", "cpu", "cuda"):
        return text
    if allow_index and text.isascii() and text.isdigit():
        return f"cuda:{int(text)}"
    if text.startswith("cuda:"):
        index_text = text[5:]
        if index_text.isascii() and index_text.isdigit():
            return f"cuda:{int(index_text)}"
    expected = (
        "auto, cpu, cuda, cuda:<index>, or a non-negative GPU index"
        if allow_index
        else "auto, cpu, cuda, or cuda:<index>"
    )
    raise ValueError(f"Invalid device {device!r}; expected {expected}")


def get_runtime_device_spec() -> str:
    """Return the active runtime device specification (scope -> env -> 'auto')."""
    scoped = _runtime_device_spec.get()
    if scoped is not None:
        return scoped
    env_value = os.environ.get(DEVICE_ENV_VAR, "").strip()
    if env_value:
        return normalize_device_spec(env_value)
    return DEFAULT_DEVICE_SPEC


@contextmanager
def runtime_device_scope(device: Any | None):
    """Temporarily set the process's runtime device specification."""
    if device is None:
        yield
        return
    normalized = normalize_device_spec(device)
    token = _runtime_device_spec.set(normalized)
    try:
        yield
    finally:
        _runtime_device_spec.reset(token)


def resolve_device(
    device: Any | None = None,
    *,
    allow_index: bool = False,
) -> str:
    """Resolve a device specification to ``'cpu'`` or ``'cuda:<index>'``.

    When *device* is ``None``, the active runtime device specification
    (:func:`get_runtime_device_spec`) is used. ``'cpu'`` never imports torch.
    """
    spec = (
        get_runtime_device_spec()
        if device is None
        else normalize_device_spec(device, allow_index=allow_index)
    )
    if spec == "cpu":
        return "cpu"

    cuda_available, device_count = _cuda_availability()
    visible_env = os.environ.get("CUDA_VISIBLE_DEVICES")
    visibility_hint = (
        f" (CUDA_VISIBLE_DEVICES={visible_env!r})"
        if visible_env is not None
        else ""
    )

    if spec == "auto":
        if cuda_available and device_count > 0:
            return "cuda:0"
        return "cpu"

    if not cuda_available or device_count < 1:
        raise RuntimeError(
            f"Requested device {spec!r}, but no CUDA device is available{visibility_hint}"
        )

    if spec == "cuda":
        return "cuda:0"

    index = int(spec.split(":", 1)[1])
    if index >= device_count:
        raise RuntimeError(
            f"Requested device {spec!r}, but only {device_count} CUDA device(s) "
            f"visible to this process (valid indices: 0..{device_count - 1}){visibility_hint}"
        )
    return f"cuda:{index}"


def _cuda_availability() -> tuple[bool, int]:
    """Inspect CUDA availability and visible device count via torch."""
    try:
        import torch
    except ModuleNotFoundError:
        return False, 0
    if not torch.cuda.is_available():
        return False, 0
    return True, int(torch.cuda.device_count())


def _is_torch_device(value: Any) -> bool:
    cls = type(value)
    return (
        cls.__name__ == "device"
        and cls.__module__.startswith("torch")
        and hasattr(value, "type")
        and hasattr(value, "index")
    )
