"""Tests for the pure NumPy/Pillow noise filter."""

from __future__ import annotations

import numpy as np
from PIL import Image

from typolith.engines.noise_filter import (
    assess_line_noise,
    estimate_page_ink_contrast,
    filter_noise_regions,
)
from typolith.ir.models import TextLine, TextRegion

CREAM = (245, 240, 225)


def _canvas(width: int = 240, height: int = 80, color: tuple[int, int, int] = CREAM) -> np.ndarray:
    return np.full((height, width, 3), color, dtype=np.uint8)


def _image(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(arr, mode="RGB")


def _black_text_img() -> Image.Image:
    arr = _canvas()
    for y in (18, 30, 42, 54):
        arr[y : y + 4, 24:216] = (25, 22, 20)
    return _image(arr)


def _cinnabar_img() -> Image.Image:
    arr = _canvas()
    arr[20:30, 20:220] = (185, 35, 30)
    arr[42:52, 40:200] = (185, 35, 30)
    return _image(arr)


def _stamp_img(color: tuple[int, int, int]) -> Image.Image:
    arr = _canvas(120, 60, (250, 248, 242))
    arr[14:46, 10:110] = color
    return _image(arr)


def _faint_text_img() -> Image.Image:
    arr = _canvas(color=(240, 238, 232))
    for y in (16, 34, 52):
        arr[y : y + 8, 16:224] = (212, 210, 204)
    return _image(arr)


def _sparse_blot_img() -> Image.Image:
    arr = _canvas(20, 20)
    arr[8:12, 8:12] = (30, 28, 25)
    return _image(arr)


def _dense_blot_img() -> Image.Image:
    arr = _canvas(20, 20)
    arr[2:18, 2:18] = (30, 28, 25)
    return _image(arr)


def test_black_text_is_ok() -> None:
    result = assess_line_noise(_black_text_img())
    assert result.is_noise is False
    assert result.reason == "ok"


def test_cinnabar_is_preserved() -> None:
    result = assess_line_noise(_cinnabar_img(), preserve_cinnabar=True)
    assert result.is_noise is False
    assert result.reason == "ok"
    assert result.metrics["cinnabar_ratio"] > 0.0


def test_blue_violet_green_stamps_are_detected() -> None:
    for color in ((40, 70, 175), (115, 55, 165), (35, 140, 75)):
        result = assess_line_noise(_stamp_img(color))
        assert result.is_noise is True
        assert result.reason == "colored_stamp"
        assert result.metrics["stamp_count"] >= 18
        assert result.metrics["stamp_ratio"] >= 0.35


def test_bleed_flagged_on_contrasty_page() -> None:
    result = assess_line_noise(_faint_text_img(), page_ink_contrast=180.0)
    assert result.is_noise is True
    assert result.reason == "low_contrast_bleed"


def test_bleed_not_flagged_on_pale_page() -> None:
    result = assess_line_noise(_faint_text_img(), page_ink_contrast=35.0)
    assert result.is_noise is False
    assert result.reason == "ok"


def test_high_conf_faint_line_is_protected() -> None:
    result = assess_line_noise(_faint_text_img(), page_ink_contrast=180.0, conf=0.92)
    assert result.is_noise is False
    assert result.reason == "ok"


def test_empty_and_tiny_crops() -> None:
    uniform = _image(_canvas(120, 60))
    result = assess_line_noise(uniform)
    assert result.is_noise is True
    assert result.reason == "empty_crop"

    tiny = _image(_canvas(1, 1))
    assert assess_line_noise(tiny).reason == "empty_crop"


def test_margin_blot_detected() -> None:
    sparse = assess_line_noise(
        _sparse_blot_img(),
        bbox=[10.0, 400.0, 30.0, 420.0],
        page_size=(1000, 1000),
        text=".,",
        conf=0.35,
    )
    assert sparse.is_noise is True
    assert sparse.reason == "margin_blot"

    dense = assess_line_noise(
        _dense_blot_img(),
        bbox=[0.0, 0.0, 20.0, 20.0],
        page_size=(1000, 1000),
        text="",
        conf=0.30,
    )
    assert dense.is_noise is True
    assert dense.reason == "margin_blot"


def test_center_blot_is_not_margin_noise() -> None:
    result = assess_line_noise(
        _sparse_blot_img(),
        bbox=[480.0, 480.0, 500.0, 500.0],
        page_size=(1000, 1000),
        text=".,",
        conf=0.35,
    )
    assert result.is_noise is False
    assert result.reason == "ok"


def _filter_page() -> Image.Image:
    arr = np.full((300, 400, 3), CREAM, dtype=np.uint8)
    arr[80:86, 60:180] = (20, 20, 20)
    arr[96:102, 60:180] = (20, 20, 20)
    arr[140:148, 60:180] = (185, 35, 30)
    arr[200:220, 60:160] = (40, 70, 175)
    return Image.fromarray(arr, mode="RGB")


def _filter_regions() -> list[TextRegion]:
    black_poly = [(55, 75), (185, 75), (185, 108), (55, 108)]
    red_poly = [(55, 135), (185, 135), (185, 155), (55, 155)]
    blue_poly = [(55, 195), (165, 195), (165, 225), (55, 225)]
    return [
        TextRegion(
            id="r-black",
            reading_order=0,
            lines=[TextLine(id="l-black", text="printed line", polygon=black_poly)],
        ),
        TextRegion(
            id="r-red",
            reading_order=1,
            lines=[TextLine(id="l-red", text="rubric", polygon=red_poly)],
        ),
        TextRegion(
            id="r-blue",
            reading_order=2,
            lines=[TextLine(id="l-blue", text="stamp", polygon=blue_poly)],
        ),
        TextRegion(id="r-ornament", reading_order=3, region_type="ornament"),
    ]


def test_filter_noise_regions_mixed_and_unmutated() -> None:
    page = _filter_page()
    regions = _filter_regions()
    snapshot = [region.model_dump() for region in regions]
    line_snapshot = [[line.model_dump() for line in region.lines] for region in regions]

    kept, dropped = filter_noise_regions(regions, page)

    assert [region.id for region in kept] == ["r-black", "r-red", "r-ornament"]
    assert len(dropped) == 1
    assert dropped[0]["line_id"] == "l-blue"
    assert dropped[0]["reason"] == "colored_stamp"
    assert [region.model_dump() for region in regions] == snapshot
    assert [[line.model_dump() for line in region.lines] for region in regions] == line_snapshot


def test_filter_noise_regions_all_noise_omits_region() -> None:
    page = _filter_page()
    regions = [_filter_regions()[2]]

    kept, dropped = filter_noise_regions(regions, page)

    assert kept == []
    assert len(dropped) == 1
    assert dropped[0]["reason"] == "colored_stamp"


def test_estimate_page_ink_contrast() -> None:
    high = np.full((200, 200, 3), 250, dtype=np.uint8)
    high[60:140, 60:140] = (10, 10, 10)
    high_value = estimate_page_ink_contrast(Image.fromarray(high, mode="RGB"))
    assert high_value > 100.0

    blank = np.full((200, 200, 3), 240, dtype=np.uint8)
    blank_value = estimate_page_ink_contrast(Image.fromarray(blank, mode="RGB"))
    assert blank_value < 1.0


def test_segment_page_filter_noise_opt_in(monkeypatch) -> None:
    from pathlib import Path
    import typolith.engines.layout_onnx as layout_mod

    page = _filter_page()
    fake_vec = {
        "regions": [
            {
                "region_type": "paragraph",
                "polygon": [(55, 75), (185, 75), (185, 108), (55, 108)],
                "lines": [
                    {
                        "baseline": [(60, 102), (180, 102)],
                        "polygon": [(55, 75), (185, 75), (185, 108), (55, 108)],
                    }
                ],
            },
            {
                "region_type": "paragraph",
                "polygon": [(55, 195), (165, 195), (165, 225), (55, 225)],
                "lines": [
                    {
                        "baseline": [(60, 220), (160, 220)],
                        "polygon": [(55, 195), (165, 195), (165, 225), (55, 225)],
                    }
                ],
            },
        ],
        "structural_regions": [],
    }

    class _DummySession:
        def run(self, _names, _inputs):
            zeros = np.zeros((1, 1, 8, 8), dtype=np.float32)
            geom = np.zeros((1, 2, 8, 8), dtype=np.float32)
            return [zeros, geom, zeros]

    monkeypatch.setattr(
        layout_mod,
        "preprocess_page_for_layout",
        lambda im, max_side, multiple: (np.zeros((1, 3, 64, 64), dtype=np.float32), 1.0, 1.0, 64, 64, im.width, im.height),
    )
    monkeypatch.setattr(layout_mod, "vectorize_layout", lambda **kwargs: fake_vec)

    engine = layout_mod.OnnxLayoutEngine.__new__(layout_mod.OnnxLayoutEngine)
    engine.max_side = 1024
    engine.input_multiple = 32
    engine.out_stride = 8
    engine.geom_scale_px = 1.0
    engine.baseline_thresh = 0.5
    engine.fallback_to_projection = False
    engine._coreml_enabled = False
    engine.session = _DummySession()
    engine.output_names = ["a", "b", "c"]
    engine.input_name = "x"

    unfiltered = engine.segment_page(Path("dummy.png"), "p1", page_image=page, filter_noise=False)
    filtered = engine.segment_page(Path("dummy.png"), "p1", page_image=page, filter_noise=True)

    assert len(unfiltered) == 2
    assert len(filtered) == 1
    assert filtered[0].lines[0].id == "p1_l001"
