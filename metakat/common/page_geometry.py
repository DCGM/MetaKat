"""Boxes from a page's ALTO coordinates to pixels of its image.

MetaKat keeps every box it outputs in pixels of the page's image
(MetakatBBoxCoordinates). Boxes taken from ALTO words, such as those of a
value an engine found in the text, are in ALTO coordinates: the same numbers
when the ALTO describes the image at its size, other numbers when the ALTO
was made from a scan of another resolution or uses physical units. An engine
converts such a box with the page's AltoToImage before giving it out.
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from typing import Any, Optional

from metakat.common.models import BoundingBox, PageDimensions

__all__ = ["AltoToImage", "alto_page_dimensions", "read_image_dimensions"]

logger = logging.getLogger(__name__)

# Boxes are rounded to this many decimals, which removes the floating-point
# error of scaling a box one way and back.
_DECIMALS = 6


def read_image_dimensions(path: str | os.PathLike[str]) -> Optional[PageDimensions]:
    """The size of an image, read from its header; None, with a warning, when it cannot be read."""
    from PIL import Image

    try:
        with Image.open(path) as image:
            return PageDimensions(*image.size)
    except (OSError, ValueError) as error:
        logger.warning("Unable to read image dimensions from %s: %s", path, error)
        return None


def alto_page_dimensions(alto_page: Any) -> Optional[PageDimensions]:
    """The size of a parsed ALTO page (its Page WIDTH and HEIGHT); None when it gives none."""
    width, height = getattr(alto_page, "width", None), getattr(alto_page, "height", None)
    if width is None or height is None:
        return None
    try:
        return PageDimensions(width, height)
    except ValueError:
        return None


@dataclass(frozen=True)
class AltoToImage:
    """Converts boxes of one page from ALTO coordinates to pixels of its image.

    Each axis is scaled by image size / ALTO page size. Without both sizes
    the boxes are taken as already in image pixels, as MetaKat did before it
    compared the two, and only copied.
    """

    scale_x: float = 1.0
    scale_y: float = 1.0

    def __post_init__(self) -> None:
        for value in (self.scale_x, self.scale_y):
            if not (math.isfinite(value) and value > 0):
                raise ValueError("AltoToImage scales must be finite and positive")

    @classmethod
    def for_page(
        cls,
        image: Optional[PageDimensions],
        alto: Optional[PageDimensions],
    ) -> "AltoToImage":
        """The conversion of a page whose image and ALTO page have these sizes."""
        if image is None or alto is None:
            return cls()
        return cls(image.width / alto.width, image.height / alto.height)

    @property
    def is_identity(self) -> bool:
        return self.scale_x == 1.0 and self.scale_y == 1.0

    def box(self, geometry: Any) -> BoundingBox:
        """The box in image pixels of any geometry with x, y, width and height in ALTO coordinates."""
        if self.is_identity:
            return BoundingBox(geometry.x, geometry.y, geometry.width, geometry.height)
        return BoundingBox(
            round(geometry.x * self.scale_x, _DECIMALS),
            round(geometry.y * self.scale_y, _DECIMALS),
            round(geometry.width * self.scale_x, _DECIMALS),
            round(geometry.height * self.scale_y, _DECIMALS),
        )
