from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from typolith.engines.layout_column_cleanup import (
    detect_ink_vertical_rules,
    detect_virtual_column_gutters,
    erase_vertical_separators,
    extract_vertical_separator_boxes,
    filter_bleedthrough_ghost_lines,
    split_pre_lines_at_virtual_gutters,
)

ORIG_W = 1000
ORIG_H = 1200
OUT_STRIDE = 4
GRID_H = ORIG_H // OUT_STRIDE
GRID_W = ORIG_W // OUT_STRIDE


def _make_two_column_page(dx: float, gutter_w: int = 28) -> np.ndarray:
    page = np.full((ORIG_H, ORIG_W), 240, dtype=np.uint8)
    cx = ORIG_W / 2.0
    y_mid = ORIG_H / 2.0
    for y in range(120, ORIG_H - 120, 24):
        gx = cx + dx * ((y - y_mid) / ORIG_H)
        g0 = int(round(gx - gutter_w / 2.0))
        g1 = int(round(gx + gutter_w / 2.0))
        page[y : y + 10, 80:g0] = 35
        page[y : y + 10, g1 : ORIG_W - 80] = 35
    return page


def _make_p_base_two_column(dx: float, gutter_w: int = 28) -> np.ndarray:
    p_base = np.zeros((GRID_H, GRID_W), dtype=np.float32)
    cx = ORIG_W / 2.0
    y_mid = ORIG_H / 2.0
    for gy in range(30, GRID_H - 30, 6):
        y_orig = gy * OUT_STRIDE
        gx = cx + dx * ((y_orig - y_mid) / ORIG_H)
        g0 = int(round((gx - gutter_w / 2.0) / OUT_STRIDE))
        g1 = int(round((gx + gutter_w / 2.0) / OUT_STRIDE))
        p_base[gy : gy + 2, 20:g0] = 0.9
        p_base[gy : gy + 2, g1 : GRID_W - 20] = 0.9
    return p_base


def _make_pre_line(idx: int, x0: int, x1: int, y: int) -> dict:
    xs = list(range(x0, x1 + 1, 20))
    if xs[-1] != x1:
        xs.append(x1)
    bl = [(x, y) for x in xs]
    return {
        "idx": idx,
        "it": {"region_type": "text", "x0": x0, "x1": x1},
        "bl_orig": bl,
        "roofs_sm": [10.0] * len(bl),
        "descs_sm": [4.0] * len(bl),
        "x0": x0,
        "x1": x1,
        "y_med": float(y),
    }


@pytest.mark.parametrize("dx", [0.0, 14.0])
def test_virtual_gutter_splits_vostokov_straight_and_slanted(dx: float) -> None:
    page = _make_two_column_page(dx)
    p_base = _make_p_base_two_column(dx)

    v_barrier, v_seps_grid, v_gutters_orig = detect_virtual_column_gutters(
        page, p_base, 1.0, 1.0, OUT_STRIDE, []
    )
    assert len(v_seps_grid) == 1
    assert len(v_gutters_orig) == 1
    assert v_barrier.any()
    gx0, gy0, gx1, gy1 = v_seps_grid[0]
    assert gx0 <= GRID_W // 2 <= gx1
    assert gy1 > gy0

    merged = _make_pre_line(0, 80, ORIG_W - 80, 600)
    left_only = _make_pre_line(1, 80, 420, 300)
    right_only = _make_pre_line(2, 580, ORIG_W - 80, 900)
    pre_lines = [merged, left_only, right_only]

    out = split_pre_lines_at_virtual_gutters(pre_lines, v_gutters_orig, page, ORIG_W)
    assert len(out) == 4
    idxs = [pl["idx"] for pl in out]
    assert len(set(idxs)) == len(idxs)

    halves = [pl for pl in out if pl["idx"] in (0, 3)]
    assert len(halves) == 2
    for pl in halves:
        assert len(pl["bl_orig"]) >= 2
        assert (pl["x1"] - pl["x0"]) >= 12
    assert halves[0]["x1"] < halves[1]["x0"]

    untouched = [pl for pl in out if pl["idx"] in (1, 2)]
    assert len(untouched) == 2
    for pl in untouched:
        assert pl["bl_orig"] == pre_lines[pl["idx"]]["bl_orig"]


def test_single_column_no_false_positive_gutter_or_rule() -> None:
    page = np.full((ORIG_H, ORIG_W), 240, dtype=np.uint8)
    for y in range(120, ORIG_H - 120, 24):
        page[y : y + 10, 80 : ORIG_W - 80] = 35
    p_base = np.zeros((GRID_H, GRID_W), dtype=np.float32)
    for gy in range(30, GRID_H - 30, 6):
        p_base[gy : gy + 2, 20 : GRID_W - 20] = 0.9

    v_barrier, v_seps_grid, v_gutters_orig = detect_virtual_column_gutters(
        page, p_base, 1.0, 1.0, OUT_STRIDE, []
    )
    assert not v_barrier.any()
    assert v_seps_grid == []
    assert v_gutters_orig == []

    rgb = Image.fromarray(np.stack([page] * 3, axis=-1), mode="RGB")
    lines = []
    for i in range(16):
        y = 120 + i * 60
        lines.append(
            SimpleNamespace(
                polygon=[(80, y), (ORIG_W - 80, y), (ORIG_W - 80, y + 10), (80, y + 10)]
            )
        )
    assert detect_ink_vertical_rules(rgb, lines) == []


def _make_two_column_rgb_with_rule(tilt: float) -> tuple[Image.Image, int]:
    arr = np.full((ORIG_H, ORIG_W, 3), 242, dtype=np.uint8)
    cx = ORIG_W / 2.0
    y_mid = ORIG_H / 2.0
    rule_xs = []
    for y in range(120, ORIG_H - 120, 40):
        rx = int(round(cx + tilt * ((y - y_mid) / ORIG_H)))
        arr[y : y + 12, rx - 11 : rx - 8] = 40
        arr[y : y + 12, rx + 9 : rx + 12] = 40
    for y in range(100, ORIG_H - 100):
        rx = int(round(cx + tilt * ((y - y_mid) / ORIG_H)))
        arr[y, rx - 1 : rx + 2] = 30
    return Image.fromarray(arr, mode="RGB"), int(round(cx))


def _mock_lines_two_column() -> list[SimpleNamespace]:
    lines = []
    for i in range(16):
        y = 120 + i * 60
        lines.append(
            SimpleNamespace(polygon=[(80, y), (460, y), (460, y + 12), (80, y + 12)])
        )
        lines.append(
            SimpleNamespace(polygon=[(540, y), (920, y), (920, y + 12), (540, y + 12)])
        )
    return lines


@pytest.mark.parametrize("tilt", [0.0, 8.0])
def test_detect_and_erase_vertical_rule_straight_and_tilted(tilt: float) -> None:
    rgb, cx = _make_two_column_rgb_with_rule(tilt)
    lines = _mock_lines_two_column()

    boxes = detect_ink_vertical_rules(rgb, lines)
    assert len(boxes) == 1
    bx0, by0, bx1, by1 = boxes[0]
    assert bx0 <= cx <= bx1
    assert by1 > by0

    erased = erase_vertical_separators(rgb, boxes)
    out = np.asarray(erased.convert("L"), dtype=np.uint8)
    y_mid = ORIG_H // 2
    rx = int(round(cx + tilt * ((y_mid - ORIG_H / 2.0) / ORIG_H)))
    assert int(out[y_mid, rx]) > 200
    assert int(out[y_mid, rx - 10]) < 80
    assert int(out[y_mid, rx + 10]) < 80

    assert erase_vertical_separators(rgb, []) is rgb


def test_extract_vertical_separator_boxes() -> None:
    regions = [
        SimpleNamespace(
            region_type="separator",
            polygon=[(490, 100), (496, 100), (496, 1100), (490, 1100)],
        ),
        SimpleNamespace(
            region_type="separator",
            polygon=[(100, 500), (900, 500), (900, 506), (100, 506)],
        ),
        SimpleNamespace(
            region_type="separator",
            polygon=[(490, 100), (496, 100), (496, 200), (490, 200)],
        ),
        SimpleNamespace(
            region_type="separator",
            polygon=[(100, 100), (400, 100), (400, 1100), (100, 1100)],
        ),
        SimpleNamespace(
            region_type="text",
            polygon=[(490, 100), (496, 100), (496, 1100), (490, 1100)],
        ),
    ]
    boxes = extract_vertical_separator_boxes(regions, ORIG_W, ORIG_H)
    assert boxes == [(490, 100, 496, 1100)]


def _line_with_contrast(x0: int, y0: int, contrast: float, **extra) -> dict:
    ln = {
        "polygon": [(x0, y0), (x0 + 200, y0), (x0 + 200, y0 + 20), (x0, y0 + 20)],
        "rubric_ratio": 0.0,
        "region_type": "text",
    }
    ln.update(extra)
    return ln


def test_filter_bleedthrough_ghost_lines() -> None:
    page = np.full((ORIG_H, ORIG_W), 240, dtype=np.uint8)
    lines: list[dict] = []
    y = 40
    for _ in range(15):
        page[y + 5 : y + 15, 110:290] = 100
        lines.append(_line_with_contrast(100, y, 140.0))
        y += 28
    for _ in range(3):
        page[y + 5 : y + 15, 110:290] = 215
        lines.append(_line_with_contrast(100, y, 25.0))
        y += 28
    page[y + 5 : y + 15, 110:290] = 215
    lines.append(_line_with_contrast(100, y, 25.0, rubric_ratio=0.5))
    y += 28
    page[y + 5 : y + 15, 110:290] = 215
    lines.append(_line_with_contrast(100, y, 25.0, region_type="drop-capital"))
    y += 28
    for _ in range(15):
        page[y + 5 : y + 15, 110:290] = 100
        lines.append(_line_with_contrast(100, y, 140.0))
        y += 28

    kept = filter_bleedthrough_ghost_lines(lines, page)
    assert len(kept) == 32
    assert sum(1 for ln in kept if ln["rubric_ratio"] == 0.5) == 1
    assert sum(1 for ln in kept if ln["region_type"] == "drop-capital") == 1
    assert sum(1 for ln in kept if ln["rubric_ratio"] == 0.0 and ln["region_type"] == "text") == 30

    pale = np.full((ORIG_H, ORIG_W), 240, dtype=np.uint8)
    pale_lines: list[dict] = []
    y = 40
    for _ in range(16):
        pale[y + 5 : y + 15, 110:290] = 205
        pale_lines.append(_line_with_contrast(100, y, 35.0))
        y += 28
    assert len(filter_bleedthrough_ghost_lines(pale_lines, pale)) == 16
