"""Tests for normalized crop_box helpers in typolith.engines.preprocess."""

from __future__ import annotations

import pytest
from PIL import Image, ImageDraw

from typolith.engines.preprocess import apply_normalized_crop_box, remap_bbox_from_crop


def test_apply_normalized_crop_box_izbornik_1073() -> None:
    img = Image.new("RGB", (2000, 1000), color=(240, 235, 220))
    draw = ImageDraw.Draw(img)
    crop_box = (0.491, 0.08, 0.995, 0.695)
    expected_px = (
        int(round(crop_box[0] * 2000)),
        int(round(crop_box[1] * 1000)),
        int(round(crop_box[2] * 2000)),
        int(round(crop_box[3] * 1000)),
    )
    draw.rectangle(expected_px, fill=(180, 40, 40))

    cropped, crop_px = apply_normalized_crop_box(img, crop_box)
    assert crop_px == expected_px
    assert cropped.size == (expected_px[2] - expected_px[0], expected_px[3] - expected_px[1])
    assert cropped.getpixel((cropped.size[0] // 2, cropped.size[1] // 2)) == (180, 40, 40)


@pytest.mark.parametrize(
    "bad_box",
    [
        (0.5, 0.1, 0.5, 0.8),
        (0.6, 0.1, 0.4, 0.8),
        (-0.01, 0.1, 0.5, 0.8),
        (0.1, -0.1, 0.5, 0.8),
        (0.1, 0.1, 1.01, 0.8),
        (0.1, 0.1, 0.5, 1.2),
        (0.1, 0.1, 0.5),
        (0.1, 0.1, 0.5, 0.8, 0.9),
        (float("nan"), 0.1, 0.5, 0.8),
        (0.1, 0.1, float("inf"), 0.8),
    ],
)
def test_apply_normalized_crop_box_invalid_bounds(bad_box: tuple[float, ...]) -> None:
    img = Image.new("RGB", (100, 100), color=(255, 255, 255))
    with pytest.raises(ValueError):
        apply_normalized_crop_box(img, bad_box)


def test_remap_bbox_from_crop_round_trip() -> None:
    img = Image.new("RGB", (2000, 1000), color=(255, 255, 255))
    crop_box = (0.491, 0.08, 0.995, 0.695)
    cropped, crop_px = apply_normalized_crop_box(img, crop_box)
    assert cropped.size[0] == crop_px[2] - crop_px[0]

    local_bbox = (12.5, 34.0, 212.5, 74.0)
    full_bbox = remap_bbox_from_crop(local_bbox, crop_px)
    assert full_bbox == (
        12.5 + crop_px[0],
        34.0 + crop_px[1],
        212.5 + crop_px[0],
        74.0 + crop_px[1],
    )
    # Round-trip back into crop coordinates
    back = (
        full_bbox[0] - crop_px[0],
        full_bbox[1] - crop_px[1],
        full_bbox[2] - crop_px[0],
        full_bbox[3] - crop_px[1],
    )
    assert back == local_bbox
