"""How large an image is sent to a vision-language model.

This module holds both VLM image-sizing modes used across MetaKat:

1. **General / prompt-based VLM engines** (`ImagePreprocessing` +
   `smallest_text_height`, invoked via `VLMImage.from_file`):
   Used by general prompt-driven engines (commercial APIs or general local
   models via `*_vlm_prompts`) configured through the `vlm.image_preprocessing`
   section:
   - `max_pixels` - width x height at most; always applies. Leaving it out
     keeps the default, and it cannot be switched off: sending more takes
     stating a larger number. The default keeps huge archive scans from
     reaching the model as they are, while a newspaper page keeps its smallest
     text readable;
   - `max_w`, `max_h` - width and height at most, optional;
   - `text_height` - the height in pixels the *smallest* text line on the page
     is scaled down to, optional; measured in the page's ALTO
     (`smallest_text_height`, filtered by OCR confidence so paper noise is
     ignored);
   - `min_pixels` - how far `text_height` may scale a page down, optional; a
     guard for text the OCR missed. It never scales anything up.
   The maxes win over `min_pixels`: they are what the endpoint accepts. The
   aspect ratio is kept and no image is scaled up.

2. **Fine-tuned local VLM engines** (`body_text_height`,
   `weighted_median_line_height`, `line_height_target_size`,
   `resize_to_line_height`, `image_tokens`):
   Used by task-specific fine-tuned Qwen3.5 VLM engines (e.g.
   `toc_extraction_engine_vlm_windowed`, `toc_destination_engine_vlm_article_opening`,
   `toc_destination_engine_vlm_chapter_opening`,
   `biblio_core_engine_vlm_monograph`, `biblio_core_engine_vlm_periodical`)
   that must match their training
   preprocessing (`line24`, etc.):
   - scales by the *character-weighted median body* text line height
     (`body_text_height`, no OCR confidence filter) so body text lands at
     `target_line_px` (default `24.0` px);
   - guards narrow inputs with `min_width` (default `512` px);
   - caps total image size by visual-token budget (`max_image_tokens=2500`
     at `patch_size=32` px for Qwen3.5).
"""
from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from statistics import median
from typing import Any, Optional
from xml.etree import ElementTree

from metakat.engine_config import require_known_keys

# A broadsheet page at about 190 dpi. On the evaluation and consistency
# batches no page needs more for its smallest text to reach 20 px, newspapers
# included (at most 11.6M); endpoints reject far larger images anyway (OpenAI:
# 30000 32 px patches per image, about 30.7M pixels).
DEFAULT_MAX_PIXELS = 12_000_000

# What counts as text when looking for the smallest: PERO OCR reads cloth
# covers, paper texture, bleed-through and blank paper as lines too, with a
# mean word confidence mostly below 0.3, and specks as one or two characters.
# Probed on the evaluation and consistency batches, the smallest line passing
# both is real text, and what they reject below it is nearly all noise.
MIN_TEXT_CONFIDENCE = 0.5
MIN_TEXT_CHARACTERS = 3

# Defaults for fine-tuned local Qwen3.5 VLM engines (e.g. line24 + OCR).
DEFAULT_LINE_HEIGHT_PX = 24.0
DEFAULT_LINE_HEIGHT_MIN_WIDTH = 512
DEFAULT_LINE_HEIGHT_MAX_IMAGE_TOKENS = 2500
DEFAULT_VISUAL_PATCH_SIZE = 32


@dataclass(frozen=True)
class ImagePreprocessing:
    max_pixels: int = DEFAULT_MAX_PIXELS
    max_w: Optional[int] = None
    max_h: Optional[int] = None
    text_height: Optional[int] = None
    min_pixels: Optional[int] = None

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if value is None and item.name == "max_pixels":
                raise ValueError("VLM image_preprocessing max_pixels cannot be null; "
                                 "leave it out for the default or give a number")
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise ValueError(f"VLM image_preprocessing {item.name} must be a positive integer")
        if self.min_pixels is not None and self.min_pixels > self.max_pixels:
            raise ValueError("VLM image_preprocessing min_pixels exceeds max_pixels")

    @classmethod
    def from_config(cls, config: Mapping[str, Any], location: str = "VLM image_preprocessing") -> "ImagePreprocessing":
        if not isinstance(config, Mapping):
            raise ValueError(f"{location} must be an object")
        require_known_keys(config, {f.name for f in fields(cls)}, location)
        return cls(**dict(config))

    def scale(self, width: int, height: int, text_height: Optional[float] = None) -> float:
        """The factor an image of this size is scaled by; `text_height` is its smallest text in pixels."""
        pixels = width * height
        scale = 1.0
        if self.text_height is not None and text_height:
            scale = min(1.0, self.text_height / text_height)
            if self.min_pixels is not None:
                scale = max(scale, min(1.0, math.sqrt(self.min_pixels / pixels)))
        limits = [math.sqrt(self.max_pixels / pixels)]
        if self.max_w is not None:
            limits.append(self.max_w / width)
        if self.max_h is not None:
            limits.append(self.max_h / height)
        return min(scale, *limits)

    def scaled_size(self, width: int, height: int, text_height: Optional[float] = None) -> tuple[int, int]:
        """The size the image is sent at; its own size when it is not scaled."""
        scale = self.scale(width, height, text_height)
        if scale >= 1.0:
            return width, height
        return max(1, math.floor(width * scale)), max(1, math.floor(height * scale))


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _number(element: ElementTree.Element, name: str) -> Optional[float]:
    value = element.get(name)
    try:
        return None if value is None else float(value)
    except ValueError:
        return None


def smallest_text_height(alto: str | os.PathLike[str], image_size: tuple[int, int]) -> Optional[float]:
    """The height in image pixels of the page's smallest text line; None if none counts as text.

    A line is measured as the median height of its words, which neither skew
    nor a larger letter in the line inflates, or by its own box when its words
    have none. It counts as text with at least MIN_TEXT_CHARACTERS letters or
    digits and, when the ALTO gives word confidences, a mean of at least
    MIN_TEXT_CONFIDENCE. ALTO coordinates are converted to image pixels by the
    page size; without it they must be pixels.
    """
    root = ElementTree.parse(alto).getroot()
    page = next((element for element in root.iter() if _local(element.tag) == "Page"), None)
    page_height = None if page is None else _number(page, "HEIGHT")
    if page_height:
        to_pixels = image_size[1] / page_height
    else:
        unit = next((element.text for element in root.iter() if _local(element.tag) == "MeasurementUnit"), None)
        if unit not in (None, "pixel"):
            return None
        to_pixels = 1.0

    smallest = None
    for line in root.iter():
        if _local(line.tag) != "TextLine":
            continue
        words = [word for word in line if _local(word.tag) == "String"]
        if sum(character.isalnum() for word in words for character in word.get("CONTENT") or "") < MIN_TEXT_CHARACTERS:
            continue
        confidences = [value for value in (_number(word, "WC") for word in words) if value is not None]
        if confidences and sum(confidences) / len(confidences) < MIN_TEXT_CONFIDENCE:
            continue
        heights = [value for value in (_number(word, "HEIGHT") for word in words) if value]
        height = median(heights) if heights else _number(line, "HEIGHT")
        if height and (smallest is None or height < smallest):
            smallest = height
    return None if smallest is None else smallest * to_pixels


# ---------------------------------------------------------------------------
# Fine-tuned local VLM line-height resizing (e.g. Qwen3.5 line24 + OCR)
# ---------------------------------------------------------------------------


def image_tokens(
    width: float,
    height: float,
    *,
    patch_size: int = DEFAULT_VISUAL_PATCH_SIZE,
) -> int:
    """Estimated visual token count for a patch-based VLM (default: 32 px Qwen patches)."""
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    return max(1, round(width / patch_size)) * max(1, round(height / patch_size))


def weighted_median_line_height(
    heights_and_weights: Sequence[tuple[float, float]],
) -> Optional[float]:
    """Return the weighted median of positive `(height, weight)` pairs, or None if empty."""
    valid = [(height, weight) for height, weight in heights_and_weights if height > 0 and weight > 0]
    if not valid:
        return None
    half = sum(weight for _, weight in valid) / 2.0
    for height, weight in sorted(valid):
        half -= weight
        if half <= 0:
            return height
    return valid[-1][0]


def body_text_height(
    alto: str | os.PathLike[str],
    image_size: tuple[int, int],
) -> Optional[float]:
    """Character-weighted median TextLine height in image pixels for fine-tuned VLM resizing.

    Unlike `smallest_text_height` (used by general prompt-based VLMs), this
    measures the *body* text height without an OCR confidence filter to match
    the training preprocessing of fine-tuned local Qwen3.5 models.
    """
    root = ElementTree.parse(alto).getroot()
    page = next((element for element in root.iter() if _local(element.tag) == "Page"), None)
    page_height = None if page is None else _number(page, "HEIGHT")
    if page_height:
        to_pixels = image_size[1] / page_height
    else:
        unit = next((element.text for element in root.iter() if _local(element.tag) == "MeasurementUnit"), None)
        if unit not in (None, "pixel"):
            return None
        to_pixels = 1.0

    heights: list[tuple[float, float]] = []
    for line in root.iter():
        if _local(line.tag) != "TextLine":
            continue
        words = [word.get("CONTENT") for word in line if _local(word.tag) == "String" and word.get("CONTENT")]
        if not words:
            continue
        chars = sum(map(len, words))
        height = _number(line, "HEIGHT")
        if chars >= MIN_TEXT_CHARACTERS and height and height > 0:
            heights.append((height, float(chars)))
    body = weighted_median_line_height(heights)
    return None if body is None else body * to_pixels


def line_height_target_size(
    size: tuple[float, float],
    body_height: Optional[float],
    *,
    target_line_px: float = DEFAULT_LINE_HEIGHT_PX,
    min_width: int = DEFAULT_LINE_HEIGHT_MIN_WIDTH,
    max_image_tokens: int = DEFAULT_LINE_HEIGHT_MAX_IMAGE_TOKENS,
    patch_size: int = DEFAULT_VISUAL_PATCH_SIZE,
    allow_upscale_min_width: bool = False,
) -> tuple[int, int]:
    """Compute target `(width, height)` for fine-tuned local VLM line-height resizing.

    Scales an image (or cropped window) so body text of height `body_height` px
    lands at `target_line_px` (default 24 px), without shrinking width below
    `min_width`, and caps total size by `max_image_tokens` visual patches.

    When `allow_upscale_min_width` is False (whole-page scans, e.g. article
    opening detection), scale is clamped to `<= 1.0` so images are never
    upscaled. When True (cropped windows, e.g. windowed TOC extraction), narrow
    crops under `min_width` are upscaled to `min_width` before applying the
    visual-token cap.
    """
    if target_line_px <= 0:
        raise ValueError("target_line_px must be positive")
    if min_width < 0:
        raise ValueError("min_width must be non-negative")
    if max_image_tokens <= 0:
        raise ValueError("max_image_tokens must be positive")

    width, height = size
    if body_height and body_height > 0:
        scale = min(1.0, target_line_px / body_height)
    else:
        scale = 1.0

    if width > 0 and min_width > 0 and width * scale < min_width:
        min_width_scale = min_width / width
        scale = min_width_scale if allow_upscale_min_width else min(1.0, min_width_scale)

    tokens = image_tokens(width * scale, height * scale, patch_size=patch_size)
    if tokens > max_image_tokens:
        scale *= math.sqrt(max_image_tokens / tokens)
    return max(1, round(width * scale)), max(1, round(height * scale))


def resize_to_line_height(
    image: Any,
    body_height: Optional[float],
    *,
    target_line_px: float = DEFAULT_LINE_HEIGHT_PX,
    min_width: int = DEFAULT_LINE_HEIGHT_MIN_WIDTH,
    max_image_tokens: int = DEFAULT_LINE_HEIGHT_MAX_IMAGE_TOKENS,
    patch_size: int = DEFAULT_VISUAL_PATCH_SIZE,
    allow_upscale_min_width: bool = False,
) -> Any:
    """Resize a PIL Image using `line_height_target_size` and LANCZOS resampling."""
    from PIL import Image

    target = line_height_target_size(
        image.size,
        body_height,
        target_line_px=target_line_px,
        min_width=min_width,
        max_image_tokens=max_image_tokens,
        patch_size=patch_size,
        allow_upscale_min_width=allow_upscale_min_width,
    )
    if target == image.size:
        return image
    return image.resize(target, Image.Resampling.LANCZOS)
