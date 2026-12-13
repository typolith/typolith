"""Unit tests for wave-2 geometry helpers."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

from typolith.engines.dewarp import dewarp_page_image
from typolith.engines.geometry_bspline import (
    BSplineField,
    fit_bspline_displacement_field,
    validate_bspline_field,
)
from typolith.engines.geometry_wave2 import (
    compute_neighbor_bounded_pad_x,
    estimate_gutter_compression,
    eval_gutter_dx,
    refine_curved_folio_edges,
    trace_text_ridges_path_b,
)
from typolith.engines.preprocess import build_neighbor_aware_crops
from typolith.ir.models import TextLine


def _ridged_page(w=600, h=800, amp=16.0, period=380.0, rows=6):
    arr = np.full((h, w), 255, dtype=np.uint8)
    for k in range(rows):
        base = 110.0 + k * 105.0
        for x in range(30, w - 30):
            off = amp * math.sin(2.0 * math.pi * (x - 30.0) / period)
            y = int(round(base + off))
            arr[max(0, y - 4):min(h, y + 5), x] = 0
    return Image.fromarray(arr, mode="L")


def _assert_valid_field(anchors, w, h):
    field, info = fit_bspline_displacement_field(anchors, w, h)
    assert field is not None, info
    assert info["ok"] is True, info
    ok, reason, _ = validate_bspline_field(field)
    assert ok, reason
    return field


def test_ridges_curved_page():
    res = trace_text_ridges_path_b(_ridged_page())
    assert res["ok"] is True
    assert res["ridge_count"] >= 5
    assert res["max_curl_px"] >= 8.0
    assert len(res["anchors"]) >= 24
    _assert_valid_field(res["anchors"], res["ridges"] and 600 or 600, 800)


def test_ridges_flat_and_blank():
    flat = trace_text_ridges_path_b(_ridged_page(amp=0.0))
    assert (flat["ok"] is True) or (flat["max_curl_px"] < 3.0)
    assert flat["max_curl_px"] < 3.0
    blank = trace_text_ridges_path_b(Image.new("L", (600, 800), 255))
    assert blank["ok"] is False
    assert blank["ridge_count"] == 0
    assert blank["max_curl_px"] == 0.0
    tiny = trace_text_ridges_path_b(Image.new("L", (40, 40), 0))
    assert tiny["ok"] is False
    assert tiny["ridges"] == []


def _bars(w=600, h=800, left_pitch=None, right_pitch=None, base=12):
    arr = np.full((h, w), 255, dtype=np.uint8)
    x = 20
    while x < w - 20:
        if left_pitch is not None and x < 0.34 * w:
            pitch = left_pitch
        elif right_pitch is not None and x > 0.66 * w:
            pitch = right_pitch
        else:
            pitch = base
        arr[80:h - 80, x:x + 2] = 0
        x += pitch
    return Image.fromarray(arr, mode="L")


def test_gutter_flat_page_not_detected():
    res = estimate_gutter_compression(_bars())
    assert res["detected"] is False
    assert res["side"] == "none"
    assert res["dx_anchors"] == []
    assert res["width"] == 600


def test_gutter_left_and_right_detected():
    left = estimate_gutter_compression(_bars(left_pitch=10))
    assert left["detected"] is True
    assert left["side"] == "left"
    assert 0.72 <= left["ratio"] <= 0.88
    assert 0.0 <= left["confidence"] <= 1.0
    _assert_valid_field(left["dx_anchors"], 600, 800)

    right = estimate_gutter_compression(_bars(right_pitch=10))
    assert right["detected"] is True
    assert right["side"] == "right"
    assert 0.72 <= right["ratio"] <= 0.88
    _assert_valid_field(right["dx_anchors"], 600, 800)


def test_eval_gutter_dx_math():
    info = {"detected": True, "side": "left", "ratio": 0.8, "width": 600}
    xs = np.array([0.0, 1.0, 300.0, 450.0, 599.0])
    dx = eval_gutter_dx(xs, np.zeros_like(xs), info)
    assert dx[0] > 0.0
    assert abs(dx[2]) < 1e-9 and abs(dx[3]) < 1e-9
    slope = 1.0 + (dx[1] - dx[0]) / 1.0
    assert abs(slope - 0.8) < 0.01

    info_r = {"detected": True, "side": "right", "ratio": 0.8, "width": 600}
    xr = np.array([0.0, 599.0, 600.0])
    dr = eval_gutter_dx(xr, np.zeros_like(xr), info_r)
    assert abs(dr[0]) < 1e-9
    assert dr[2] < 0.0
    slope_r = 1.0 + (dr[2] - dr[1]) / 1.0
    assert abs(slope_r - 0.8) < 0.01

    off = eval_gutter_dx(xs, np.zeros_like(xs), {"detected": False, "side": "left"})
    assert np.allclose(off, 0.0)


def _folio_mask(sw=400, sh=600, bow=0.0):
    m = np.zeros((sh, sw), dtype=bool)
    for x in range(40, 361):
        t = (x - 200.0) / 160.0
        top = int(round(100 + bow * (1.0 - t * t)))
        m[top:500, x] = True
    return m


def test_folio_rectangular_vs_bowed():
    rect = refine_curved_folio_edges(_folio_mask(), 400, 600)
    assert rect["curved_edges"] is False
    assert rect["edge_anchors"] == []
    assert rect["top_bow_px"] < 6.0

    bowed = refine_curved_folio_edges(_folio_mask(bow=30.0), 400, 600)
    assert bowed["curved_edges"] is True
    assert bowed["top_bow_px"] >= 10.0
    assert len(bowed["edge_anchors"]) > 0
    for a in bowed["edge_anchors"]:
        assert len(a) == 5


class _FakeLine:
    def __init__(self, lid, x0, y0, x1, y1):
        self.id = lid
        self.polygon = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        self.baseline = [(x0, y1), (x1, y1)]
        self.raw_polygon = None


def test_pad_isolated_line():
    line = _FakeLine("a", 100, 100, 300, 140)
    assert compute_neighbor_bounded_pad_x(line, [line], 1000) == (7, 7)


def test_pad_tight_neighbor_gap():
    a = _FakeLine("a", 100, 100, 300, 140)
    b = _FakeLine("b", 306, 100, 500, 140)
    assert compute_neighbor_bounded_pad_x(a, [a, b], 1000) == (7, 2)
    assert compute_neighbor_bounded_pad_x(b, [a, b], 1000) == (2, 7)


def test_pad_one_pixel_gap():
    a = _FakeLine("a", 100, 100, 300, 140)
    b = _FakeLine("b", 301, 100, 500, 140)
    left, right = compute_neighbor_bounded_pad_x(a, [a, b], 1000)
    assert left == 7
    assert right == 1


def test_pad_vertical_neighbors_unbounded():
    a = _FakeLine("a", 100, 100, 300, 140)
    above = _FakeLine("c", 100, 20, 300, 60)
    below = _FakeLine("d", 100, 220, 300, 260)
    assert compute_neighbor_bounded_pad_x(a, [a, above, below], 1000) == (7, 7)


def test_pad_clamped_to_image_edge():
    line = _FakeLine("a", 3, 100, 300, 140)
    pad_left, pad_right = compute_neighbor_bounded_pad_x(line, [line], 305)
    assert pad_left == 3
    assert pad_right == 4


def _textured_curved_page(w=720, h=900, amp=16.0, left_pitch=None, base_pitch=14):
    arr = np.full((h, w, 3), 245, dtype=np.uint8)
    for row_idx, y_center in enumerate(np.linspace(110.0, h - 110.0, 9)):
        v = (y_center - 0.5 * h) / (0.5 * h)
        row_amp = amp * (1.0 + 0.55 * abs(v))
        x = 50
        while x < w - 50:
            frac = (x - 50.0) / float(w - 100)
            y = int(round(y_center + row_amp * (math.sin(math.pi * frac) ** 2)))
            arr[max(0, y - 5):min(h, y + 6), x:min(w, x + 4)] = 25
            pitch = left_pitch if (left_pitch is not None and x < 0.34 * w) else base_pitch
            x += pitch
    return Image.fromarray(arr, mode="RGB")


def test_e2e_dewarp_path_b_curved_vs_flat():
    flat_img = _textured_curved_page(amp=0.0)
    _, _, flat_rep = dewarp_page_image(flat_img, mode="auto", page=None)
    assert flat_rep["applied"] is False

    curved_img = _textured_curved_page(amp=16.0)
    out_img, transform, rep = dewarp_page_image(curved_img, mode="force", page=None)
    assert rep["applied"] is True
    assert rep["dewarp_model"] == "bspline"
    assert rep["bspline_info"]["anchor_source"] == "path_b_ridges"
    assert transform.bspline_field is not None
    after_ridges = trace_text_ridges_path_b(out_img)
    assert after_ridges["ok"] is True
    assert after_ridges["max_curl_px"] < rep["before"]["max_curl_px"]


def test_e2e_dewarp_curved_with_gutter_compression():
    img = _textured_curved_page(amp=14.0, left_pitch=10, base_pitch=15)
    _, transform, rep = dewarp_page_image(img, mode="force", page=None)
    assert rep["applied"] is True
    assert rep["dewarp_model"] == "bspline"
    assert rep["bspline_info"]["gutter_compression"]["detected"] is True
    assert rep["bspline_info"]["gutter_compression"]["side"] == "left"
    assert transform.bspline_field is not None
    field = BSplineField.from_dict(transform.bspline_field)
    ok, reason, _ = validate_bspline_field(field)
    assert ok, reason
    max_dx = max(abs(val) for row in field.ctrl_dx for val in row)
    assert max_dx > 1.0
    pts = [(80.0, 200.0), (360.0, 450.0), (620.0, 700.0)]
    fwd = transform.map_points_forward(pts)
    back = transform.map_points_inverse(fwd)
    for (x0, y0), (x1, y1) in zip(pts, back):
        assert math.hypot(x1 - x0, y1 - y0) < 1.0


def test_e2e_build_neighbor_aware_crops_separates_tight_columns():
    arr = np.full((120, 420, 3), 245, dtype=np.uint8)
    arr[40:80, 30:190] = 20
    arr[40:80, 196:360] = 10
    img = Image.fromarray(arr, mode="RGB")
    left = TextLine(
        id="col1",
        polygon=[(30, 40), (189, 40), (189, 79), (30, 79)],
        baseline=[(30, 75), (189, 75)],
    )
    right = TextLine(
        id="col2",
        polygon=[(196, 40), (359, 40), (359, 79), (196, 79)],
        baseline=[(196, 75), (359, 75)],
    )
    crops = build_neighbor_aware_crops(img, [left, right], dewarp=False)
    isolated = build_neighbor_aware_crops(img, [left], dewarp=False)
    left_np = np.asarray(crops["col1"], dtype=np.uint8)
    iso_np = np.asarray(isolated["col1"], dtype=np.uint8)
    # Tight 7 px gap caps right padding to 2 px (160 + 13 left + 2 right = 175 < isolated 186)
    assert left_np.shape[1] == 175
    assert iso_np.shape[1] == 186
    assert float(left_np[:, -2:].mean()) > 200.0
