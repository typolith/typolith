import numpy as np
import pytest
from PIL import Image

from typolith.engines.geometry_bspline import (
    BSplineField,
    bspline_basis_deriv_matrix,
    bspline_basis_matrix,
    densify_polyline,
    eval_bspline_points,
    fit_bspline_displacement_field,
    invert_bspline_points,
    validate_bspline_field,
    warp_rgb_bspline,
)
from typolith.engines.dewarp import (
    PageGeometryTransform,
    dewarp_page_image,
    remap_page_geometry,
)
from typolith.ir.models import Page, TextLine, TextRegion


def _zero_field(w=1000, h=1400):
    return BSplineField(w, h, 6, 10, 3, [[0.0] * 6 for _ in range(10)],
                        [[0.0] * 6 for _ in range(10)])


def test_bspline_basis_partition_of_unity_and_derivative():
    t = np.linspace(0.0, 1.0, 257)
    b = bspline_basis_matrix(t, 8, 3)
    assert b.shape == (t.size, 8)
    np.testing.assert_allclose(b.sum(axis=1), 1.0, atol=1e-10)
    assert bspline_basis_matrix(np.array([1.0]), 8, 3)[0, -1] == 1.0
    assert bspline_basis_matrix(np.array([0.0]), 8, 3)[0, 0] == 1.0
    d = bspline_basis_deriv_matrix(t, 8, 3)
    assert d.shape == (t.size, 8)
    h = 1e-6
    ti = t[1:-1]
    fd = (bspline_basis_matrix(ti + h, 8, 3) - bspline_basis_matrix(ti - h, 8, 3)) / (2.0 * h)
    np.testing.assert_allclose(d[1:-1], fd, atol=1e-7)
    np.testing.assert_allclose(d.sum(axis=1), 0.0, atol=1e-6)


def _synthetic(dx_coeff=6.0, dy_coeff=8.0, w=1000, h=1400):
    def dx(x, y):
        xn = x / w
        yn = y / h
        return dx_coeff * np.sin(2 * np.pi * (xn * 0.5 + yn * 0.9)) * (1 - 2 * (yn - 0.5) ** 2)

    def dy(x, y):
        xn = x / w
        yn = y / h
        return dy_coeff * np.cos(2 * np.pi * (xn * 0.7 - yn * 0.35)) * (1 - 2 * (xn - 0.5) ** 2)

    return dx, dy


def test_fit_validate_and_invert_smooth_2d_field():
    w, h = 1000, 1400
    dxf, dyf = _synthetic(w=w, h=h)
    gx = np.linspace(0.03 * w, 0.97 * w, 10)
    gy = np.linspace(0.03 * h, 0.97 * h, 9)
    xx, yy = np.meshgrid(gx, gy)
    xs, ys = xx.ravel(), yy.ravel()
    anchors = [(float(x), float(y), float(dxf(x, y)), float(dyf(x, y)), 1.0)
               for x, y in zip(xs, ys)]
    assert len(anchors) >= 80
    field, info = fit_bspline_displacement_field(anchors, w, h)
    assert field is not None, info
    assert info["ok"] is True
    assert info["rms_px"] < 1.0
    ok, reason, stats = validate_bspline_field(field)
    assert ok is True, reason
    # round-trip on interior points
    px = np.linspace(0.1 * w, 0.9 * w, 9)
    py = np.linspace(0.1 * h, 0.9 * h, 9)
    mx, my = np.meshgrid(px, py)
    sx, sy = eval_bspline_points(mx, my, field)
    rx, ry = invert_bspline_points(sx, sy, field)
    np.testing.assert_allclose(rx, mx, atol=0.2)
    np.testing.assert_allclose(ry, my, atol=0.2)


def test_validate_rejects_folded_negative_jacobian():
    w, h = 400, 500
    gx, gy = 6, 10
    dx = [[0.0] * gx for _ in range(gy)]
    # keep borders fixed so Jacobian folding is tested directly without border drift
    for r in range(gy):
        dx[r][2] = 0.35 * w
        dx[r][3] = -0.35 * w
    field = BSplineField(w, h, gx, gy, 3, dx, [[0.0] * gx for _ in range(gy)])
    ok, reason, _ = validate_bspline_field(field)
    assert ok is False
    assert reason == "jacobian_below_min"


def test_fit_rejects_insufficient_anchors_and_narrow_support():
    w, h = 1000, 1400
    few = [(0.5 * w, 0.5 * h, 1.0, 1.0, 1.0)] * 10
    field, info = fit_bspline_displacement_field(few, w, h)
    assert field is None
    assert info["reason"] == "insufficient_anchors"

    xs = np.linspace(0.5 * w - 20, 0.5 * w + 20, 6)
    ys = np.linspace(0.5 * h - 20, 0.5 * h + 20, 6)
    xx, yy = np.meshgrid(xs, ys)
    narrow = [(float(x), float(y), 0.5, 0.5, 1.0) for x, y in zip(xx.ravel(), yy.ravel())]
    field, info = fit_bspline_displacement_field(narrow, w, h)
    assert field is None
    assert info["reason"] == "insufficient_support"


def test_warp_rgb_bspline_identity_and_non_identity():
    w, h = 64, 80
    rng = np.random.RandomState(0)
    arr = rng.randint(0, 256, size=(h, w, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    zero = BSplineField(w, h, 6, 10, 3, [[0.0] * 6 for _ in range(10)],
                        [[0.0] * 6 for _ in range(10)])
    out = warp_rgb_bspline(img, zero, (0, 0, 0))
    np.testing.assert_array_equal(np.asarray(out), arr)

    ctrl_dx = [[2.0 * np.sin(0.5 * r + 0.3 * c) for c in range(6)] for r in range(10)]
    ctrl_dy = [[1.5 * np.cos(0.4 * r - 0.2 * c) for c in range(6)] for r in range(10)]
    nz = BSplineField(w, h, 6, 10, 3, ctrl_dx, ctrl_dy)
    a = np.asarray(warp_rgb_bspline(img, nz, (10, 20, 30), strip_rows=32))
    b = np.asarray(warp_rgb_bspline(img, nz, (10, 20, 30), strip_rows=256))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, arr)


def test_densify_polyline_open_and_closed():
    pts = [(0, 0), (100, 0)]
    dense = densify_polyline(pts, max_step_px=16.0, closed=False)
    assert dense[0] == (0, 0)
    assert dense[-1] == (100, 0)
    for a, b in zip(dense, dense[1:]):
        assert np.hypot(b[0] - a[0], b[1] - a[1]) <= 16.0 + 1e-9

    square = [(0, 0), (200, 0), (200, 200), (0, 200)]
    dense = densify_polyline(square, max_step_px=25.0, closed=True)
    assert dense[0] == (0, 0)
    assert len([p for p in dense if p == (0, 0)]) == 1
    for a, b in zip(dense, dense[1:]):
        assert a != b
        assert np.hypot(b[0] - a[0], b[1] - a[1]) <= 25.0 + 1e-9
    # closing edge back to start should be represented by the final point
    assert dense[-1] != (0, 0)
    assert np.hypot(dense[-1][0] - 0, dense[-1][1] - 0) <= 25.0 + 1e-9


def _make_warped_page(w=1000, h=1200, n_lines=8, with_polys=2):
    xs = np.linspace(0.08 * w, 0.92 * w, 21)
    lines = []
    for i in range(n_lines):
        frac = i / (n_lines - 1)
        base_y = 0.14 * h + frac * (0.86 - 0.14) * h
        # Positive non-linear row curl: large enough for poly detection, quadratic in row Y
        amp = 10.0 + 22.0 * (np.sin(np.pi * frac) ** 2)
        pts = []
        for x in xs:
            un = (x - xs[0]) / (xs[-1] - xs[0])
            dy = amp * np.sin(np.pi * un)
            pts.append((int(round(x)), int(round(base_y + dy))))
        poly = []
        if i < with_polys:
            ymin = min(p[1] for p in pts) - 4
            ymax = max(p[1] for p in pts) + 4
            poly = [
                (int(xs[0]), int(ymin)),
                (int(xs[-1]), int(ymin)),
                (int(xs[-1]), int(ymax)),
                (int(xs[0]), int(ymax)),
            ]
        lines.append(TextLine.model_construct(baseline=pts, polygon=poly, raw_polygon=None))
    region = TextRegion.model_construct(region_type="text", lines=lines, polygon=[])
    return Page.model_construct(width=w, height=h, regions=[region])


def test_dewarp_page_image_flat_sheet_and_sparse_fallback():
    flat = Image.new("RGB", (600, 800), (240, 238, 232))
    _, _, report = dewarp_page_image(flat, page=None)
    assert report["applied"] is False
    assert report["dewarp_model"] == "none"

    sparse = _make_warped_page(w=600, h=800, n_lines=2, with_polys=0)
    sparse_img = Image.new("RGB", (600, 800), (238, 236, 230))
    _, _, rep2 = dewarp_page_image(sparse_img, page=sparse)
    assert rep2["dewarp_model"] in ("poly", "none")
    assert rep2["bspline_info"].get("accepted") is not True


def test_dewarp_page_image_prefers_bspline_on_2d_warped_baselines_and_roundtrips():
    w, h = 1000, 1200
    img = Image.new("RGB", (w, h), (238, 236, 230))
    page = _make_warped_page(w=w, h=h, n_lines=8, with_polys=2)

    _, transform, report = dewarp_page_image(img, page=page, mode="force")
    assert report["applied"] is True
    assert report["dewarp_model"] == "bspline"
    assert transform.bspline_field is not None
    assert report["after"]["max_curl_px"] < report["before"]["max_curl_px"]

    restored = PageGeometryTransform.from_dict(transform.to_dict())
    assert restored.bspline_field == transform.bspline_field

    test_pts = [(200, 300), (500, 600), (700, 800), (300, 900)]
    fwd = transform.map_points_forward(test_pts)
    back = transform.map_points_inverse(fwd)
    for a, b in zip(test_pts, back):
        assert abs(a[0] - b[0]) <= 2 and abs(a[1] - b[1]) <= 2

    remapped = remap_page_geometry(page, transform)
    assert len(remapped.regions[0].lines[0].polygon) > 4
