"""Offline tests for neighbor-aware line cropping and vertical paper padding."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from typolith.engines.geometry import compute_neighbor_aware_polygons
from typolith.engines.preprocess import (
    add_vertical_paper_padding,
    build_neighbor_aware_crops,
)
from typolith.ir.models import TextLine


def _make_line(
    lid: str,
    baseline_y: int,
    *,
    x0: int = 100,
    x1: int = 500,
    top_off: int = 80,
    bot_off: int = 50,
) -> TextLine:
    baseline = [(x0, baseline_y), (x1, baseline_y)]
    polygon = [
        (x0, baseline_y - top_off),
        (x1, baseline_y - top_off),
        (x1, baseline_y + bot_off),
        (x0, baseline_y + bot_off),
    ]
    return TextLine(
        id=lid,
        text="t",
        baseline=baseline,
        polygon=polygon,
        raw_polygon=list(polygon),
    )


def test_neighbor_aware_polygons_clamp_above_and_below():
    lines = [
        _make_line("l0", 100, x0=100, x1=500, top_off=80, bot_off=50),
        _make_line("l1", 160, x0=100, x1=500, top_off=80, bot_off=50),
        _make_line("l2", 220, x0=100, x1=500, top_off=80, bot_off=50),
    ]
    infos = compute_neighbor_aware_polygons(lines, image_height=400)
    mid = infos[1]
    ys = [p[1] for p in mid["polygon"]]
    roof = min(ys)
    floor = max(ys)

    prev_y = 100.0
    next_y = 220.0
    dy_above = mid["dy_above"]
    dy_below = mid["dy_below"]
    assert abs(dy_above - 60.0) < 1e-6
    assert abs(dy_below - 60.0) < 1e-6

    prev_guard = 0.08
    next_guard = 0.65
    # roof must not over-reach the previous line's baseline (guard band respected)
    assert roof >= prev_y + prev_guard * dy_above - 0.6
    # floor must not over-reach the next line's top
    assert floor <= next_y - next_guard * dy_below + 0.6
    # descender floor must survive the clamp
    assert floor >= 160 + 0.18 * dy_below - 0.6


def test_estimate_robust_pitch_ignores_short_interline_fragments():
    lines = [
        _make_line("m0", 100, x0=100, x1=500, top_off=30, bot_off=20),
        _make_line("m1", 180, x0=100, x1=500, top_off=30, bot_off=20),
        _make_line("m2", 260, x0=100, x1=500, top_off=30, bot_off=20),
        _make_line("m3", 340, x0=100, x1=500, top_off=30, bot_off=20),
        _make_line("f0", 140, x0=300, x1=340, top_off=10, bot_off=5),
        _make_line("f1", 220, x0=300, x1=340, top_off=10, bot_off=5),
    ]
    infos = compute_neighbor_aware_polygons(lines, image_height=400)
    pitches = [info["page_pitch"] for info in infos]
    assert pitches
    assert all(abs(p - 80.0) <= 5.0 for p in pitches)


def test_add_vertical_paper_padding_tone_and_dimensions():
    paper = (225, 215, 195)
    img = Image.new("RGB", (200, 50), paper)
    draw = ImageDraw.Draw(img)
    draw.rectangle([60, 15, 140, 35], fill=(38, 33, 28))

    out = add_vertical_paper_padding(
        img,
        pad_top_ratio=0.07,
        min_pad_top=5,
        pad_bot_ratio=0.04,
        min_pad_bot=3,
    )
    assert out.size == (200, 58)

    arr = np.asarray(out)
    top = arr[:5].reshape(-1, 3)
    bot = arr[-3:].reshape(-1, 3)
    # padding strips must be uniform paper tone, never pure black or white
    assert np.all(top == top[0])
    assert np.all(bot == bot[0])
    tr, tg, tb = int(top[0, 0]), int(top[0, 1]), int(top[0, 2])
    assert tr > 100 and abs(tr - paper[0]) < 40
    assert abs(tg - paper[1]) < 40
    assert abs(tb - paper[2]) < 40


def test_add_vertical_paper_padding_bitonal_white_scan():
    """Verify pure white bitonal scans pad with white paper rather than black ink."""
    img = Image.new("RGB", (200, 50), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 15, 180, 35], fill=(0, 0, 0))

    out = add_vertical_paper_padding(
        img,
        pad_top_ratio=0.07,
        min_pad_top=5,
        pad_bot_ratio=0.04,
        min_pad_bot=3,
    )
    arr = np.asarray(out)
    top = arr[:5].reshape(-1, 3)
    bot = arr[-3:].reshape(-1, 3)
    assert np.all(top == 255)
    assert np.all(bot == 255)


def test_build_neighbor_aware_crops_non_mutating_and_only_line_ids():
    img = Image.new("RGB", (600, 300), (240, 232, 214))
    draw = ImageDraw.Draw(img)
    for y in (80, 150, 220):
        draw.rectangle([110, y - 12, 490, y + 8], fill=(35, 30, 26))

    lines = [
        _make_line("l0", 80, x0=100, x1=500, top_off=40, bot_off=25),
        _make_line("l1", 150, x0=100, x1=500, top_off=40, bot_off=25),
        _make_line("l2", 220, x0=100, x1=500, top_off=40, bot_off=25),
    ]
    orig_polys = [list(ln.polygon) for ln in lines]

    crops = build_neighbor_aware_crops(img, lines, only_line_ids={lines[1].id})

    assert set(crops.keys()) == {lines[1].id}
    assert isinstance(crops[lines[1].id], Image.Image)
    # all three lines were used as neighbor context, but inputs stay untouched
    assert [list(ln.polygon) for ln in lines] == orig_polys


def test_optical_engine_uses_neighbor_aware_crop_only_for_early_print():
    from typolith.engines.optical import OnnxCtcOpticalEngine, OnnxModelMeta

    def _dummy_engine(*, model_id: str, script_profile: str | None = None, crop_mode: str | None = None):
        eng = OnnxCtcOpticalEngine.__new__(OnnxCtcOpticalEngine)
        eng.meta = OnnxModelMeta(
            model_id=model_id,
            alphabet=["", "а"],
            script_profile=script_profile,
            crop_mode=crop_mode,
        )
        return eng

    assert _dummy_engine(model_id="cu_synodal_v4", script_profile="cu_early_print")._uses_neighbor_aware_crop() is True
    assert _dummy_engine(model_id="early_cyrillic_v2")._uses_neighbor_aware_crop() is True
    assert _dummy_engine(model_id="any_pack", crop_mode="neighbor_aware_v2")._uses_neighbor_aware_crop() is True

    assert _dummy_engine(model_id="cu_synodal_v4", script_profile="cu_synodal")._uses_neighbor_aware_crop() is False
    assert _dummy_engine(model_id="ru_prereform_v4", script_profile="ru_prereform")._uses_neighbor_aware_crop() is False
    assert _dummy_engine(model_id="hsbm_v1", script_profile="hsbm")._uses_neighbor_aware_crop() is False
    assert _dummy_engine(model_id="cu_prenikon_v1", script_profile="cu_prenikon")._uses_neighbor_aware_crop() is False
    assert (
        _dummy_engine(
            model_id="early_cyrillic_v2", script_profile="cu_early_print", crop_mode="standard"
        )._uses_neighbor_aware_crop()
        is False
    )
