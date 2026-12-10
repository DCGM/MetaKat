from types import SimpleNamespace

import pytest
from PIL import Image

from metakat.common.models import BoundingBox, PageDimensions
from metakat.common.page_geometry import (
    AltoToImage,
    alto_page_dimensions,
    read_image_dimensions,
)


def test_boxes_are_scaled_per_axis_by_image_over_alto_size():
    to_image = AltoToImage.for_page(PageDimensions(1000, 1500), PageDimensions(2000, 2000))

    assert (to_image.scale_x, to_image.scale_y) == (0.5, 0.75)
    assert to_image.box(SimpleNamespace(x=100, y=200, width=40, height=20)) == BoundingBox(50, 150, 20, 15)


@pytest.mark.parametrize("image, alto", [
    (None, PageDimensions(10, 10)),
    (PageDimensions(10, 10), None),
    (PageDimensions(10, 10), PageDimensions(10, 10)),
])
def test_without_both_sizes_or_with_equal_ones_boxes_are_copied(image, alto):
    to_image = AltoToImage.for_page(image, alto)

    assert to_image.is_identity
    assert to_image.box(BoundingBox(1.25, 2, 3, 4)) == BoundingBox(1.25, 2, 3, 4)


def test_rounding_removes_the_error_of_a_round_trip():
    there = AltoToImage.for_page(PageDimensions(2000, 2000), PageDimensions(1371, 1371))
    back = AltoToImage.for_page(PageDimensions(1371, 1371), PageDimensions(2000, 2000))
    assert 3.5 * there.scale_x * back.scale_x != 3.5

    assert back.box(there.box(BoundingBox(3.5, 1.5, 6, 7))) == BoundingBox(3.5, 1.5, 6, 7)


def test_scales_must_be_positive():
    with pytest.raises(ValueError):
        AltoToImage(0, 1)


def test_read_image_dimensions(tmp_path, caplog):
    Image.new("RGB", (30, 20)).save(tmp_path / "page.png")
    (tmp_path / "broken.png").write_bytes(b"not an image")

    assert read_image_dimensions(tmp_path / "page.png") == PageDimensions(30, 20)
    assert read_image_dimensions(tmp_path / "broken.png") is None
    assert "Unable to read image dimensions" in caplog.text


def test_alto_page_dimensions():
    assert alto_page_dimensions(SimpleNamespace(width=10.0, height=20.0)) == PageDimensions(10, 20)
    assert alto_page_dimensions(SimpleNamespace(width=None, height=20.0)) is None
    assert alto_page_dimensions(SimpleNamespace(width=0, height=20.0)) is None
    assert alto_page_dimensions(None) is None
