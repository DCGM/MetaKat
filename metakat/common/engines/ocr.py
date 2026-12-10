"""Line recognition using exported PERO OCR models.

Input preparation and decoding are adapted from PERO OCR at
e1fd6ea3ae54092c9049ea13ec5acd26431643ad.

BSD 3-Clause License

Copyright (c) 2019, DCGM
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from metakat.common.device import resolve_device
from metakat.engine_config import require_config_mapping, require_known_keys

if TYPE_CHECKING:
    import numpy as np
    import torch

__all__ = ["LineOCREngine", "load_ocr", "shared_ocr_scope", "validate_ocr_config"]

_PADDING = 32
_TRANSFORMER_MIN_WIDTH = 1088
_TRANSFORMER_MAX_STEPS = 210
_DEFAULT_MAX_LINE_WIDTH = 3840 - 2 * _PADDING


# The recognizers LineOCREngine runs.
OCR_BACKENDS = ("ctc", "transformer")

class LineOCREngine:
    """Recognize batches of single-line BGR crops with a PERO TorchScript export."""

    def __init__(
        self,
        model_config_path: str | Path,
        *,
        backend: Literal["ctc", "transformer"],
        device: str | torch.device | None = None,
        batch_size: int = 8,
    ):
        import torch

        if backend not in OCR_BACKENDS:
            raise ValueError(f"Unknown line OCR backend: {backend!r}")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("OCR batch_size must be a positive integer")
        self.backend = backend
        resolved_device = resolve_device(device)
        self.device = torch.device(resolved_device)
        self.batch_size = batch_size

        config_path = Path(model_config_path)
        config = _read_model_config(config_path)
        self.line_height = _positive_int(config.get("line_px_height"), "line_px_height")
        self.max_line_width = _positive_int(
            config.get("max_line_width", _DEFAULT_MAX_LINE_WIDTH), "max_line_width"
        )
        characters = config.get("characters")
        if (
            not isinstance(characters, (list, str))
            or not characters
            or any(not isinstance(char, str) or not char for char in characters)
        ):
            raise ValueError("PERO OCR characters must be a nonempty alphabet")
        self.characters = tuple(characters)

        exported = config.get("exported")
        if backend == "transformer" and not (
            exported is True or (isinstance(exported, str) and exported.lower() == "true")
        ):
            raise ValueError("Transformer OCR requires an exported PERO TorchScript model")

        model_path = _checkpoint_path(config_path, config, str(self.device))
        self.model = torch.jit.load(str(model_path), map_location=self.device).eval()
        self.dtype = torch.float32
        self.embed_id = None
        if backend == "transformer":
            if not all(hasattr(self.model, method) for method in ("encode", "adapt", "decode_step")):
                raise ValueError("PERO Transformer export must provide encode, adapt and decode_step")
            weight = next(iter(self.model.state_dict().values()), None)
            if weight is None or not weight.is_floating_point():
                raise ValueError("PERO Transformer export must declare its floating-point dtype")
            self.dtype = weight.dtype
        elif "embed_id" in config:
            embed_id = config["embed_id"]
            self.embed_id = (
                self.model.embeddings_layer.weight.shape[0] - 1
                if embed_id == "mean"
                else int(embed_id)
            )

    def recognize_lines(self, crops: Sequence[np.ndarray]) -> list[str]:
        """Read uint8 BGR crops in input order. Each crop must contain one line."""
        import torch

        with torch.inference_mode():
            return self._recognize_lines(crops)

    def _recognize_lines(self, crops: Sequence[np.ndarray]) -> list[str]:
        import cv2
        import numpy as np
        import torch

        widths = []
        for index, crop in enumerate(crops):
            if (
                not isinstance(crop, np.ndarray)
                or crop.dtype != np.uint8
                or crop.ndim != 3
                or crop.shape[2] != 3
                or not crop.size
            ):
                raise ValueError(f"OCR crop {index} must be a nonempty uint8 BGR image")
            height, width = crop.shape[:2]
            width = max(1, round(width * self.line_height / height))
            if width > self.max_line_width:
                raise ValueError(
                    f"OCR crop {index} scales to {width} px at model height "
                    f"{self.line_height}, exceeding {self.max_line_width} px"
                )
            widths.append(width)

        order = sorted(range(len(widths)), key=widths.__getitem__, reverse=True)
        results = [""] * len(order)
        start = 0
        while start < len(order):
            widest = widths[order[start]]
            padded_width = ((widest + _PADDING - 1) // _PADDING + 2) * _PADDING
            canvas_width = padded_width
            if self.backend == "transformer":
                canvas_width = max(canvas_width, _TRANSFORMER_MIN_WIDTH)
            count = max(1, min(self.batch_size, 480 * self.batch_size // canvas_width))
            indices = order[start : start + count]
            start += len(indices)
            left = _PADDING + (canvas_width - padded_width) // 2

            batch = np.zeros((len(indices), self.line_height, canvas_width, 3), dtype=np.uint8)
            for row, index in enumerate(indices):
                crop = crops[index]
                width = widths[index]
                if crop.shape[:2] != (self.line_height, width):
                    interpolation = (
                        cv2.INTER_AREA
                        if crop.shape[0] > self.line_height
                        else cv2.INTER_CUBIC
                    )
                    crop = cv2.resize(crop, (width, self.line_height), interpolation=interpolation)
                batch[row, :, left : left + width] = crop
            inputs = torch.from_numpy(batch).permute(0, 3, 1, 2)
            inputs = inputs.to(device=self.device, dtype=self.dtype).div_(255.0)
            texts = (
                self._decode_ctc(inputs)
                if self.backend == "ctc"
                else self._decode_transformer(inputs)
            )
            for index, text in zip(indices, texts, strict=True):
                results[index] = text
        return results

    def _decode_ctc(self, inputs: torch.Tensor) -> list[str]:
        import torch

        if self.embed_id is None:
            logits = self.model(inputs)
        else:
            ids = torch.full((len(inputs),), self.embed_id, device=self.device, dtype=torch.long)
            logits = self.model(inputs, ids)

        blank = len(self.characters)
        if logits.ndim != 3 or logits.shape[1] != blank + 1:
            raise ValueError("PERO CTC output classes do not match the model alphabet")
        texts = []
        for line in logits.argmax(dim=1).tolist():
            previous = blank
            tokens = []
            for token in line:
                if token != blank and token != previous:
                    tokens.append(self.characters[token])
                previous = token
            texts.append("".join(tokens))
        return texts

    def _decode_transformer(self, inputs: torch.Tensor) -> list[str]:
        import torch

        boundary = len(self.characters)
        ignored = boundary + 1
        encoded = self.model.adapt(self.model.encode(inputs))
        prefix = torch.full((len(inputs), 1), boundary, device=self.device, dtype=torch.long)
        finished = torch.zeros(len(inputs), dtype=torch.bool, device=self.device)
        for _ in range(_TRANSFORMER_MAX_STEPS):
            logits = self.model.decode_step(encoded, prefix)
            if logits.ndim != 2 or logits.shape != (len(inputs), ignored + 1):
                raise ValueError("PERO Transformer output classes do not match the model alphabet")
            token = logits.argmax(dim=-1).masked_fill(finished, boundary)
            finished |= token == boundary
            prefix = torch.cat((prefix, token[:, None]), dim=1)
            if finished.all():
                break

        return [
            "".join(self.characters[token] for token in line if token < boundary)
            for line in prefix[:, 1:].tolist()
        ]


# The settings of the shared OCR's config.json; any other is an error.
OCR_CONFIG_KEYS = frozenset({"backend", "model_config_path", "device", "batch_size"})


def validate_ocr_config(
    config: Mapping[str, Any],
    directory: str | Path | None,
    *,
    device: str | Any | None = None,
    require_within_base: bool = False,
) -> dict[str, Any]:
    """Validate the prepared configuration and return arguments for LineOCREngine.

    `directory` is the OCR engine's directory, or None for an engine without
    files, whose model comes from a Hugging Face reference (see
    metakat.hf_reference). Runtime device selection belongs to the MetaKat
    process rather than the shared OCR engine.
    """
    directory = Path(directory).resolve() if directory is not None else None
    location = f"Shared OCR configuration in {directory}" if directory is not None else "Shared OCR configuration"
    config = require_config_mapping(config, location)
    require_known_keys(config, OCR_CONFIG_KEYS, location)
    engine_root = directory if require_within_base else None
    model_config_path = config.get("model_config_path")
    if not isinstance(model_config_path, str) or not Path(model_config_path).is_absolute():
        raise ValueError("Shared OCR configuration requires a resolved model_config_path")
    # Absolute but not resolved: in the Hugging Face cache the file is a link
    # to a blob, and the checkpoint lies beside the link, not the blob.
    model_config = Path(os.path.abspath(model_config_path))
    _require_within_engine(model_config, engine_root)
    backend = config.get("backend")
    if backend not in OCR_BACKENDS:
        raise ValueError("Shared OCR backend must be ctc or transformer")
    configured_device = config.get("device")
    resolved_device = resolve_device(
        configured_device if configured_device is not None else device
    )
    batch_size = _positive_int(config.get("batch_size", 8), "batch_size")
    _checkpoint_path(model_config, _read_model_config(model_config), resolved_device, engine_root)
    return {
        "model_config_path": model_config,
        "backend": backend,
        "device": resolved_device,
        "batch_size": batch_size,
    }


_shared_ocr_config: ContextVar[dict[str, Any] | None] = ContextVar("shared_ocr_config", default=None)


@contextmanager
def shared_ocr_scope(
    config: Mapping[str, Any] | None,
    directory: str | Path | None,
    *,
    device: str | Any | None = None,
):
    options = None
    if config is not None:
        options = validate_ocr_config(config, directory, device=device)
    token = _shared_ocr_config.set(options)
    try:
        yield
    finally:
        _shared_ocr_config.reset(token)


def load_ocr() -> LineOCREngine | None:
    """Load the shared recognizer for a stage that needs it."""
    config = _shared_ocr_config.get()
    return LineOCREngine(**config) if config is not None else None


def _read_model_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("PERO OCR model configuration must be a JSON object")
    return config


def _checkpoint_path(
    config_path: Path, config: Mapping[str, Any], device: str, engine_root: Path | None = None,
) -> Path:
    checkpoint = config.get("checkpoint")
    if not isinstance(checkpoint, str) or not checkpoint or checkpoint.endswith(".cpu"):
        raise ValueError("PERO OCR checkpoint must name the file without a .cpu suffix")
    if engine_root is not None and Path(checkpoint).is_absolute():
        raise ValueError("PERO OCR checkpoint path must be relative to the model configuration")
    path = config_path.parent / checkpoint
    if device.split(":", 1)[0] == "cpu":
        path = path.with_name(path.name + ".cpu")
    _require_within_engine(path, engine_root)
    if not path.is_file():
        raise FileNotFoundError(f"PERO OCR checkpoint for {device} not found: {path}")
    return path


def _require_within_engine(path: Path, root: Path | None) -> None:
    if root is not None and not path.resolve().is_relative_to(root):
        raise ValueError(f"Shared OCR file is outside the engine directory: {path}")


def _positive_int(value: object, key: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"PERO OCR {key} must be a positive integer")
    return value
