"""Full-page geometric analysis, perspective un-keystoning, deskewing, and 3D dewarping."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageFilter

from typolith.engines.geometry_bspline import (
    BSplineField,
    densify_polyline,
    eval_bspline_points,
    fit_bspline_displacement_field,
    invert_bspline_points,
    warp_rgb_bspline,
)
from typolith.engines.geometry_wave2 import (
    estimate_gutter_compression,
    eval_gutter_dx,
    refine_curved_folio_edges,
    trace_text_ridges_path_b,
)
from typolith.engines.enhance_guard import compute_bleed_threshold
from typolith.engines.preprocess import assess_page_degradation
from typolith.ir.models import Page, Point, TextLine, TextRegion


def _estimate_paper_rgb(image: Image.Image) -> tuple[int, int, int]:
    """Estimate natural paper RGB tone from central 80th percentile pixels."""
    rgb = image.convert("RGB") if image.mode != "RGB" else image
    w, h = rgb.size
    sw = min(240, max(16, w))
    sh = min(240, max(16, h))
    small = rgb.resize((sw, sh), Image.Resampling.BILINEAR) if (sw, sh) != (w, h) else rgb
    arr = np.asarray(small, dtype=np.uint8)
    y0, y1 = int(0.10 * sh), max(int(0.10 * sh) + 1, int(0.90 * sh))
    x0, x1 = int(0.10 * sw), max(int(0.10 * sw) + 1, int(0.90 * sw))
    interior = arr[y0:y1, x0:x1].reshape(-1, 3)
    vals = np.percentile(interior, 84.0, axis=0)
    return (
        int(np.clip(round(float(vals[0])), 0, 255)),
        int(np.clip(round(float(vals[1])), 0, 255)),
        int(np.clip(round(float(vals[2])), 0, 255)),
    )


def _solve_homography(
    src_pts: Sequence[tuple[float, float]],
    dst_pts: Sequence[tuple[float, float]],
) -> np.ndarray | None:
    """Solve 3x3 planar homography mapping src_pts -> dst_pts via 8x8 DLT linear system."""
    if len(src_pts) != 4 or len(dst_pts) != 4:
        return None
    a_rows: list[list[float]] = []
    b_vals: list[float] = []
    for (x, y), (u, v) in zip(src_pts, dst_pts):
        a_rows.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y])
        b_vals.append(u)
        a_rows.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y])
        b_vals.append(v)
    a_mat = np.asarray(a_rows, dtype=np.float64)
    b_vec = np.asarray(b_vals, dtype=np.float64)
    try:
        h_vec = np.linalg.solve(a_mat, b_vec)
    except np.linalg.LinAlgError:
        return None
    h_mat = np.array(
        [
            [h_vec[0], h_vec[1], h_vec[2]],
            [h_vec[3], h_vec[4], h_vec[5]],
            [h_vec[6], h_vec[7], 1.0],
        ],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(h_mat)) or abs(float(np.linalg.det(h_mat))) < 1e-8:
        return None
    return h_mat


def _apply_homography_points(
    h_mat: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    denom = h_mat[2, 0] * xs + h_mat[2, 1] * ys + h_mat[2, 2]
    safe_denom = np.where(np.abs(denom) < 1e-7, 1e-7, denom)
    ox = (h_mat[0, 0] * xs + h_mat[0, 1] * ys + h_mat[0, 2]) / safe_denom
    oy = (h_mat[1, 0] * xs + h_mat[1, 1] * ys + h_mat[1, 2]) / safe_denom
    return ox, oy


def _warp_homography_rgb(
    rgb_img: Image.Image,
    inv_h: np.ndarray,
    out_w: int,
    out_h: int,
    paper_rgb: tuple[int, int, int],
) -> Image.Image:
    """Warp an RGB image using inverse homography (out -> src) with chunked bilinear sampling."""
    src_u8 = np.asarray(rgb_img, dtype=np.uint8)
    src_h, src_w = src_u8.shape[:2]
    out_u8 = np.empty((out_h, out_w, 3), dtype=np.uint8)
    bg = np.asarray(paper_rgb, dtype=np.float32).reshape(1, 1, 3)

    x_grid = np.arange(out_w, dtype=np.float64)[np.newaxis, :]
    chunk = 512
    for y0 in range(0, out_h, chunk):
        y1 = min(out_h, y0 + chunk)
        y_grid = np.arange(y0, y1, dtype=np.float64)[:, np.newaxis]
        sx, sy = _apply_homography_points(inv_h, x_grid, y_grid)
        valid = (sx >= 0.0) & (sx <= float(src_w - 1)) & (sy >= 0.0) & (sy <= float(src_h - 1))

        x_lo = np.clip(np.floor(sx).astype(np.int32), 0, src_w - 1)
        x_hi = np.clip(x_lo + 1, 0, src_w - 1)
        y_lo = np.clip(np.floor(sy).astype(np.int32), 0, src_h - 1)
        y_hi = np.clip(y_lo + 1, 0, src_h - 1)

        wx = np.clip(sx - x_lo, 0.0, 1.0).astype(np.float32)[:, :, np.newaxis]
        wy = np.clip(sy - y_lo, 0.0, 1.0).astype(np.float32)[:, :, np.newaxis]

        p00 = src_u8[y_lo, x_lo].astype(np.float32)
        p01 = src_u8[y_lo, x_hi].astype(np.float32)
        p10 = src_u8[y_hi, x_lo].astype(np.float32)
        p11 = src_u8[y_hi, x_hi].astype(np.float32)

        top = p00 * (1.0 - wx) + p01 * wx
        bot = p10 * (1.0 - wx) + p11 * wx
        sampled = top * (1.0 - wy) + bot * wy
        blended = np.where(valid[:, :, np.newaxis], sampled, bg)
        out_u8[y0:y1] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)

    return Image.fromarray(out_u8, mode="RGB")


def _eval_warp_ab(
    u: np.ndarray,
    coeffs: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(A(u), B(u))`` such that ``delta_y(u, v) = A(u) + B(u) * v`` in pixel units."""
    a1, b1, a2, b2, a3, b3 = (float(coeffs[i]) if i < len(coeffs) else 0.0 for i in range(6))
    u2 = u * u
    u3 = u2 * u
    a_u = a1 * u + a2 * u2 + a3 * u3
    b_u = b1 * u + b2 * u2 + b3 * u3
    return a_u, b_u


def _clamp_warp_coeffs(
    coeffs: Sequence[float],
    height: int,
) -> list[float]:
    """Clamp surface coefficients to guarantee monotone, fold-free vertical mapping."""
    out = [float(coeffs[i]) if i < len(coeffs) else 0.0 for i in range(6)]
    hy = max(16.0, 0.5 * float(max(1, height - 1)))
    max_total_shift = 0.14 * float(height)
    max_b_sum = 0.22 * hy

    b_sum = abs(out[1]) + abs(out[3]) + abs(out[5])
    if b_sum > max_b_sum and b_sum > 1e-6:
        scale_b = max_b_sum / b_sum
        out[1] *= scale_b
        out[3] *= scale_b
        out[5] *= scale_b

    a_sum = abs(out[0]) + abs(out[2]) + abs(out[4])
    if a_sum > max_total_shift and a_sum > 1e-6:
        scale_a = max_total_shift / a_sum
        out[0] *= scale_a
        out[2] *= scale_a
        out[4] *= scale_a

    return out


def _warp_vertical_poly_rgb(
    rgb_img: Image.Image,
    coeffs: Sequence[float],
    paper_rgb: tuple[int, int, int],
) -> Image.Image:
    """Apply smooth 2D vertical polynomial dewarp ``y_src = y_out + delta_y(u, v)``."""
    src_u8 = np.asarray(rgb_img, dtype=np.uint8)
    h, w = src_u8.shape[:2]
    if w < 4 or h < 4:
        return rgb_img.copy()

    eff_coeffs = _clamp_warp_coeffs(coeffs, h)
    hx = max(1.0, 0.5 * float(w - 1))
    hy = max(1.0, 0.5 * float(h - 1))
    cx = 0.5 * float(w - 1)
    cy = 0.5 * float(h - 1)

    u = ((np.arange(w, dtype=np.float32) - cx) / hx)[np.newaxis, :]
    a_u, b_u = _eval_warp_ab(u, eff_coeffs)

    out_u8 = np.empty((h, w, 3), dtype=np.uint8)
    bg = np.asarray(paper_rgb, dtype=np.float32).reshape(1, 1, 3)
    col_idx = np.arange(w, dtype=np.int32)[np.newaxis, :]

    chunk = 512
    for y0 in range(0, h, chunk):
        y1 = min(h, y0 + chunk)
        y_out = np.arange(y0, y1, dtype=np.float32)[:, np.newaxis]
        v = (y_out - cy) / hy
        y_src = y_out + a_u + b_u * v
        valid = (y_src >= 0.0) & (y_src <= float(h - 1))

        yi0 = np.clip(np.floor(y_src).astype(np.int32), 0, h - 1)
        yi1 = np.clip(yi0 + 1, 0, h - 1)
        wy = np.clip(y_src - yi0.astype(np.float32), 0.0, 1.0)[:, :, np.newaxis]

        p0 = src_u8[yi0, col_idx].astype(np.float32)
        p1 = src_u8[yi1, col_idx].astype(np.float32)
        sampled = p0 * (1.0 - wy) + p1 * wy
        blended = np.where(valid[:, :, np.newaxis], sampled, bg)
        out_u8[y0:y1] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)

    return Image.fromarray(out_u8, mode="RGB")


@dataclass(slots=True)
class PageGeometryTransform:
    """Reversible coordinate transform between an archival scan and a rectified folio."""

    orig_w: int
    orig_h: int
    out_w: int
    out_h: int
    homography: list[list[float]] | None = None
    persp_w: int | None = None
    persp_h: int | None = None
    deskew_deg: float = 0.0
    poly_coeffs: list[float] = field(default_factory=lambda: [0.0] * 6)
    applied_ops: list[str] = field(default_factory=list)
    bspline_field: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PageGeometryTransform:
        return cls(
            orig_w=int(data["orig_w"]),
            orig_h=int(data["orig_h"]),
            out_w=int(data["out_w"]),
            out_h=int(data["out_h"]),
            homography=data.get("homography"),
            persp_w=data.get("persp_w"),
            persp_h=data.get("persp_h"),
            deskew_deg=float(data.get("deskew_deg") or 0.0),
            poly_coeffs=[float(x) for x in (data.get("poly_coeffs") or [0.0] * 6)],
            applied_ops=[str(x) for x in (data.get("applied_ops") or [])],
            bspline_field=data.get("bspline_field"),
        )

    def map_points_forward(
        self,
        points: Sequence[Point],
        *,
        clamp: bool = True,
    ) -> list[Point]:
        """Map original scan coordinates ``[(x, y), ...]`` into rectified image coordinates."""
        if not points:
            return []
        xs = np.asarray([float(p[0]) for p in points], dtype=np.float64)
        ys = np.asarray([float(p[1]) for p in points], dtype=np.float64)

        w_cur = float(self.persp_w or self.orig_w)
        h_cur = float(self.persp_h or self.orig_h)

        if self.homography is not None:
            h_mat = np.asarray(self.homography, dtype=np.float64)
            xs, ys = _apply_homography_points(h_mat, xs, ys)

        if abs(self.deskew_deg) >= 1e-4:
            rad = math.radians(self.deskew_deg)
            cos_a = math.cos(rad)
            sin_a = math.sin(rad)
            cx = 0.5 * w_cur
            cy = 0.5 * h_cur
            dx = xs - cx
            dy = ys - cy
            xs = cx + dx * cos_a + dy * sin_a
            ys = cy - dx * sin_a + dy * cos_a

        if any(abs(c) >= 1e-4 for c in self.poly_coeffs):
            hx = max(1.0, 0.5 * max(1.0, float(self.out_w - 1)))
            hy = max(1.0, 0.5 * max(1.0, float(self.out_h - 1)))
            cx_p = 0.5 * float(self.out_w - 1)
            cy_p = 0.5 * float(self.out_h - 1)
            u = (xs - cx_p) / hx
            a_u, b_u = _eval_warp_ab(u, self.poly_coeffs)
            denom = np.maximum(0.5, 1.0 + b_u / hy)
            ys = (ys - a_u + b_u * (cy_p / hy)) / denom

        if self.bspline_field is not None:
            bf = BSplineField.from_dict(self.bspline_field)
            xs, ys = invert_bspline_points(xs, ys, bf)

        out: list[Point] = []
        for x_val, y_val in zip(xs.tolist(), ys.tolist()):
            xi = int(round(x_val))
            yi = int(round(y_val))
            if clamp:
                xi = max(0, min(self.out_w - 1, xi))
                yi = max(0, min(self.out_h - 1, yi))
            out.append((xi, yi))
        return out

    def map_points_inverse(
        self,
        points: Sequence[Point],
        *,
        clamp: bool = True,
    ) -> list[Point]:
        """Map rectified coordinates back to original archival image coordinates."""
        if not points:
            return []
        xs = np.asarray([float(p[0]) for p in points], dtype=np.float64)
        ys = np.asarray([float(p[1]) for p in points], dtype=np.float64)

        if self.bspline_field is not None:
            bf = BSplineField.from_dict(self.bspline_field)
            xs, ys = eval_bspline_points(xs, ys, bf)

        if any(abs(c) >= 1e-4 for c in self.poly_coeffs):
            hx = max(1.0, 0.5 * max(1.0, float(self.out_w - 1)))
            hy = max(1.0, 0.5 * max(1.0, float(self.out_h - 1)))
            cx_p = 0.5 * float(self.out_w - 1)
            cy_p = 0.5 * float(self.out_h - 1)
            u = (xs - cx_p) / hx
            v = (ys - cy_p) / hy
            a_u, b_u = _eval_warp_ab(u, self.poly_coeffs)
            ys = ys + a_u + b_u * v

        w_cur = float(self.persp_w or self.orig_w)
        h_cur = float(self.persp_h or self.orig_h)
        if abs(self.deskew_deg) >= 1e-4:
            rad = math.radians(self.deskew_deg)
            cos_a = math.cos(rad)
            sin_a = math.sin(rad)
            cx = 0.5 * w_cur
            cy = 0.5 * h_cur
            dx = xs - cx
            dy = ys - cy
            xs = cx + dx * cos_a - dy * sin_a
            ys = cy + dx * sin_a + dy * cos_a

        if self.homography is not None:
            try:
                inv_h = np.linalg.inv(np.asarray(self.homography, dtype=np.float64))
                xs, ys = _apply_homography_points(inv_h, xs, ys)
            except np.linalg.LinAlgError:
                pass

        out: list[Point] = []
        for x_val, y_val in zip(xs.tolist(), ys.tolist()):
            xi = int(round(x_val))
            yi = int(round(y_val))
            if clamp:
                xi = max(0, min(self.orig_w - 1, xi))
                yi = max(0, min(self.orig_h - 1, yi))
            out.append((xi, yi))
        return out


def _fit_robust_line(
    pts_x: np.ndarray,
    pts_y: np.ndarray,
    *,
    vertical: bool,
) -> tuple[float, float, float] | None:
    """Fit ``a*x + b*y + c = 0`` via trimmed Huber-like IRLS."""
    n = int(pts_x.size)
    if n < 6:
        return None
    x = pts_y.astype(np.float64) if vertical else pts_x.astype(np.float64)
    y = pts_x.astype(np.float64) if vertical else pts_y.astype(np.float64)
    w = np.ones(n, dtype=np.float64)
    slope = 0.0
    intercept = float(np.median(y))
    for _ in range(4):
        sw = float(np.sum(w))
        if sw <= 1e-6:
            break
        mx = float(np.sum(w * x) / sw)
        my = float(np.sum(w * y) / sw)
        dx = x - mx
        dy = y - my
        denom = float(np.sum(w * dx * dx))
        slope = float(np.sum(w * dx * dy) / denom) if denom > 1e-6 else 0.0
        intercept = my - slope * mx
        res = np.abs(y - (slope * x + intercept))
        mad = max(1.5, 1.4826 * float(np.median(res)))
        w = 1.0 / np.maximum(1.0, res / (2.0 * mad))
    if vertical:
        # px = slope * py + intercept  =>  1*px - slope*py - intercept = 0
        return (1.0, -slope, -intercept)
    # py = slope * px + intercept  =>  -slope*px + 1*py - intercept = 0
    return (-slope, 1.0, -intercept)


def _intersect_lines(
    l1: tuple[float, float, float],
    l2: tuple[float, float, float],
) -> tuple[float, float] | None:
    a1, b1, c1 = l1
    a2, b2, c2 = l2
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-6:
        return None
    x = (b1 * c2 - b2 * c1) / det
    y = (c1 * a2 - c2 * a1) / det
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return (x, y)


def detect_folio_quad(image: Image.Image) -> dict[str, Any]:
    """Detect a brighter page folio quadrilateral surrounded by dark desk/scanner margin."""
    orig_w, orig_h = image.size
    if orig_w < 80 or orig_h < 80:
        return {"detected": False, "corners": [], "keystone_ratio": 0.0, "area_ratio": 1.0}

    gray = image.convert("L") if image.mode != "L" else image
    scale = min(1.0, 560.0 / float(max(orig_w, orig_h)))
    sw = max(32, int(round(orig_w * scale)))
    sh = max(32, int(round(orig_h * scale)))
    work = gray.resize((sw, sh), Image.Resampling.BILINEAR) if (sw, sh) != (orig_w, orig_h) else gray
    lum = np.asarray(work, dtype=np.float32)

    border_m = max(2, int(round(0.03 * min(sw, sh))))
    border_px = np.concatenate(
        [
            lum[:border_m, :].ravel(),
            lum[-border_m:, :].ravel(),
            lum[:, :border_m].ravel(),
            lum[:, -border_m:].ravel(),
        ]
    )
    interior = lum[int(0.18 * sh) : int(0.82 * sh), int(0.18 * sw) : int(0.82 * sw)]
    bg_p85 = float(np.percentile(interior, 85.0))
    border_p25 = float(np.percentile(border_px, 25.0))
    if bg_p85 - border_p25 < 42.0:
        return {"detected": False, "corners": [], "keystone_ratio": 0.0, "area_ratio": 1.0}

    thr = border_p25 + 0.42 * (bg_p85 - border_p25)
    mask_img = Image.fromarray(np.where(lum >= thr, 255, 0).astype(np.uint8), mode="L")
    # Morphological closing on small mask to fill marginal ink gaps along page edges
    closed = mask_img.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))
    mask = np.asarray(closed, dtype=np.uint8) > 127
    area_ratio = float(np.mean(mask))
    if area_ratio < 0.25 or area_ratio > 0.94:
        return {"detected": False, "corners": [], "keystone_ratio": 0.0, "area_ratio": round(area_ratio, 4)}

    top_xs: list[float] = []
    top_ys: list[float] = []
    bot_xs: list[float] = []
    bot_ys: list[float] = []
    col_step = max(1, sw // 64)
    for x in range(int(0.08 * sw), int(0.92 * sw), col_step):
        ys = np.flatnonzero(mask[:, x])
        if ys.size >= max(8, int(0.20 * sh)):
            top_xs.append(float(x))
            top_ys.append(float(ys[0]))
            bot_xs.append(float(x))
            bot_ys.append(float(ys[-1]))

    left_xs: list[float] = []
    left_ys: list[float] = []
    right_xs: list[float] = []
    right_ys: list[float] = []
    row_step = max(1, sh // 64)
    for y in range(int(0.08 * sh), int(0.92 * sh), row_step):
        xs = np.flatnonzero(mask[y, :])
        if xs.size >= max(8, int(0.20 * sw)):
            left_xs.append(float(xs[0]))
            left_ys.append(float(y))
            right_xs.append(float(xs[-1]))
            right_ys.append(float(y))

    l_top = _fit_robust_line(np.asarray(top_xs), np.asarray(top_ys), vertical=False)
    l_bot = _fit_robust_line(np.asarray(bot_xs), np.asarray(bot_ys), vertical=False)
    l_left = _fit_robust_line(np.asarray(left_xs), np.asarray(left_ys), vertical=True)
    l_right = _fit_robust_line(np.asarray(right_xs), np.asarray(right_ys), vertical=True)
    if None in (l_top, l_bot, l_left, l_right):
        return {"detected": False, "corners": [], "keystone_ratio": 0.0, "area_ratio": round(area_ratio, 4)}

    tl = _intersect_lines(l_top, l_left)      # type: ignore[arg-type]
    tr = _intersect_lines(l_top, l_right)     # type: ignore[arg-type]
    br = _intersect_lines(l_bot, l_right)     # type: ignore[arg-type]
    bl = _intersect_lines(l_bot, l_left)      # type: ignore[arg-type]
    if None in (tl, tr, br, bl):
        return {"detected": False, "corners": [], "keystone_ratio": 0.0, "area_ratio": round(area_ratio, 4)}

    sx = float(orig_w) / float(sw)
    sy = float(orig_h) / float(sh)
    corners = [
        [round(float(tl[0]) * sx, 1), round(float(tl[1]) * sy, 1)],  # type: ignore[index]
        [round(float(tr[0]) * sx, 1), round(float(tr[1]) * sy, 1)],  # type: ignore[index]
        [round(float(br[0]) * sx, 1), round(float(br[1]) * sy, 1)],  # type: ignore[index]
        [round(float(bl[0]) * sx, 1), round(float(bl[1]) * sy, 1)],  # type: ignore[index]
    ]

    for cx, cy in corners:
        if cx < -0.15 * orig_w or cx > 1.15 * orig_w or cy < -0.15 * orig_h or cy > 1.15 * orig_h:
            return {"detected": False, "corners": [], "keystone_ratio": 0.0, "area_ratio": round(area_ratio, 4)}

    w_top = math.hypot(corners[1][0] - corners[0][0], corners[1][1] - corners[0][1])
    w_bot = math.hypot(corners[2][0] - corners[3][0], corners[2][1] - corners[3][1])
    h_left = math.hypot(corners[3][0] - corners[0][0], corners[3][1] - corners[0][1])
    h_right = math.hypot(corners[2][0] - corners[1][0], corners[2][1] - corners[1][1])
    if min(w_top, w_bot) < 0.25 * orig_w or min(h_left, h_right) < 0.25 * orig_h:
        return {"detected": False, "corners": [], "keystone_ratio": 0.0, "area_ratio": round(area_ratio, 4)}

    keystone_ratio = max(
        abs(w_top - w_bot) / max(w_top, w_bot, 1.0),
        abs(h_left - h_right) / max(h_left, h_right, 1.0),
    )
    edge_curve = refine_curved_folio_edges(mask, orig_w, orig_h)
    return {
        "detected": True,
        "corners": corners,
        "keystone_ratio": round(float(keystone_ratio), 4),
        "area_ratio": round(area_ratio, 4),
        "curved_edges": bool(edge_curve["curved_edges"]),
        "top_bow_px": round(float(edge_curve["top_bow_px"]), 2),
        "bot_bow_px": round(float(edge_curve["bot_bow_px"]), 2),
        "edge_anchors": edge_curve["edge_anchors"],
    }


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    order = np.argsort(values)
    v_s = values[order]
    w_s = weights[order]
    cum = np.cumsum(w_s)
    cutoff = 0.5 * float(cum[-1])
    idx = int(np.searchsorted(cum, cutoff))
    idx = max(0, min(len(v_s) - 1, idx))
    return float(v_s[idx])


def _page_baselines(page: Page | None) -> list[TextLine]:
    if page is None:
        return []
    out: list[TextLine] = []
    for reg in page.regions:
        if reg.region_type in {"ornament", "separator", "drop-capital"}:
            continue
        for ln in reg.lines:
            if len(ln.baseline) >= 2:
                out.append(ln)
    return out


def _try_fit_bspline_from_page(
    work: Image.Image,
    page: Page | None,
    poly_coeffs: Sequence[float],
    *,
    edge_anchors: Sequence[tuple[float, float, float, float, float]] | None = None,
) -> tuple[BSplineField | None, dict[str, Any]]:
    """Fit a 2D B-spline field from baselines or Path B ridges, optionally compensating gutter compression."""
    w, h = work.size
    lines = _page_baselines(page)
    rich_lines = [
        ln
        for ln in lines
        if len(ln.baseline) >= 3
        and (max(p[0] for p in ln.baseline) - min(p[0] for p in ln.baseline)) >= 0.20 * float(w)
    ]

    xs_list: list[float] = []
    mids_list: list[float] = []
    dys_list: list[float] = []
    wts_list: list[float] = []
    ridges_for_gutter: list[list[tuple[float, float]]] | None = None

    if len(rich_lines) >= 4:
        anchor_source = "baselines"
        for ln in rich_lines:
            y_mid = float(np.median([p[1] for p in ln.baseline]))
            for p in ln.baseline:
                xs_list.append(float(p[0]))
                mids_list.append(y_mid)
                dys_list.append(float(p[1]) - y_mid)
                wts_list.append(1.0)
    else:
        ridge_res = trace_text_ridges_path_b(work)
        if not ridge_res.get("ok") or not ridge_res.get("anchors"):
            return None, {
                "attempted": False,
                "reason": "insufficient_baselines_and_ridges",
                "rich_lines": len(rich_lines),
                "ridge_count": int(ridge_res.get("ridge_count", 0)),
            }
        anchor_source = "path_b_ridges"
        ridges_for_gutter = ridge_res.get("ridges")
        for ax, ay, _, ady, aw in ridge_res["anchors"]:
            xs_list.append(float(ax))
            mids_list.append(float(ay))
            dys_list.append(float(ady))
            wts_list.append(float(aw))

    cx = 0.5 * float(w - 1)
    cy = 0.5 * float(h - 1)
    hx = max(1.0, 0.5 * float(w - 1))
    hy = max(1.0, 0.5 * float(h - 1))

    xs_arr = np.asarray(xs_list, dtype=np.float64)
    mids_arr = np.asarray(mids_list, dtype=np.float64)
    dys_arr = np.asarray(dys_list, dtype=np.float64)

    u = (xs_arr - cx) / hx
    v = (mids_arr - cy) / hy
    a_u, b_u = _eval_warp_ab(u, poly_coeffs)
    dy_poly = a_u + b_u * v
    poly_rms = float(np.sqrt(np.mean((dy_poly - dys_arr) ** 2)))

    gutter_info = estimate_gutter_compression(work, page=page, ridges=ridges_for_gutter)
    gutter_detected = bool(gutter_info.get("detected"))
    gutter_summary = {
        "detected": gutter_detected,
        "side": str(gutter_info.get("side", "none")),
        "ratio": round(float(gutter_info.get("ratio", 1.0)), 4),
        "confidence": round(float(gutter_info.get("confidence", 0.0)), 3),
    }

    fit_xs = list(xs_list)
    fit_ys = list(mids_list)
    fit_dys = list(dys_list)
    fit_wts = list(wts_list)
    used_curved_edges = bool(edge_anchors)
    if edge_anchors:
        for ex, ey, _, edy, ew in edge_anchors:
            fit_xs.append(float(ex))
            fit_ys.append(float(ey))
            fit_dys.append(float(edy))
            fit_wts.append(float(ew))

    dxs_arr = eval_gutter_dx(np.asarray(fit_xs, dtype=np.float64), np.asarray(fit_ys, dtype=np.float64), gutter_info)
    anchors = [
        (float(x), float(m), float(dx), float(dy), float(wt))
        for x, m, dx, dy, wt in zip(fit_xs, fit_ys, dxs_arr.tolist(), fit_dys, fit_wts)
    ]
    field, fit_info = fit_bspline_displacement_field(anchors, w, h)
    if field is None or not fit_info.get("ok"):
        return None, {
            "attempted": True,
            "accepted": False,
            "anchor_source": anchor_source,
            "gutter_compression": gutter_summary,
            "used_curved_edges": used_curved_edges,
            "poly_rms_px": round(poly_rms, 3),
            **fit_info,
        }

    _, pred_y = eval_bspline_points(xs_arr, mids_arr, field)
    dy_bspline_rms = float(np.sqrt(np.mean((pred_y - mids_arr - dys_arr) ** 2)))
    accept = (
        dy_bspline_rms <= max(poly_rms * 1.05, poly_rms + 0.3)
        if gutter_detected
        else (dy_bspline_rms < 0.85 * poly_rms and (poly_rms - dy_bspline_rms) >= 0.4)
    )
    if accept:
        return field, {
            "attempted": True,
            "accepted": True,
            "anchor_source": anchor_source,
            "gutter_compression": gutter_summary,
            "used_curved_edges": used_curved_edges,
            "poly_rms_px": round(poly_rms, 3),
            "dy_bspline_rms_px": round(dy_bspline_rms, 3),
            **fit_info,
        }
    return None, {
        "attempted": True,
        "accepted": False,
        "reason": "insufficient_gain_over_poly",
        "anchor_source": anchor_source,
        "gutter_compression": gutter_summary,
        "used_curved_edges": used_curved_edges,
        "poly_rms_px": round(poly_rms, 3),
        "bspline_rms_px": round(dy_bspline_rms, 3),
    }


def estimate_page_skew(
    image: Image.Image,
    page: Page | None = None,
) -> tuple[float, float]:
    """Estimate dominant global page skew in degrees (positive = slopes down-right)."""
    orig_w, orig_h = image.size
    lines = _page_baselines(page)
    angles: list[float] = []
    weights: list[float] = []
    min_span = 0.20 * float(max(1, orig_w))
    for ln in lines:
        pts = sorted(ln.baseline, key=lambda p: p[0])
        dx = float(pts[-1][0] - pts[0][0])
        if dx < min_span:
            continue
        xs = np.asarray([float(p[0]) for p in pts], dtype=np.float64)
        ys = np.asarray([float(p[1]) for p in pts], dtype=np.float64)
        mx = float(np.mean(xs))
        my = float(np.mean(ys))
        denom = float(np.sum((xs - mx) ** 2))
        if denom <= 1e-6:
            continue
        slope = float(np.sum((xs - mx) * (ys - my)) / denom)
        ang = math.degrees(math.atan(slope))
        if abs(ang) <= 12.0:
            angles.append(ang)
            weights.append(dx)

    if len(angles) >= 4:
        med_ang = _weighted_median(np.asarray(angles, dtype=np.float64), np.asarray(weights, dtype=np.float64))
        spread = float(np.std(angles)) if len(angles) >= 3 else 0.0
        conf = float(np.clip(0.95 - 0.12 * spread, 0.45, 0.99))
        return round(med_ang, 3), round(conf, 3)

    if orig_w < 32 or orig_h < 32:
        return 0.0, 0.0

    gray = image.convert("L") if image.mode != "L" else image
    scale = min(1.0, 480.0 / float(max(orig_w, orig_h)))
    sw = max(32, int(round(orig_w * scale)))
    sh = max(32, int(round(orig_h * scale)))
    small = gray.resize((sw, sh), Image.Resampling.BILINEAR) if (sw, sh) != (orig_w, orig_h) else gray
    arr = np.asarray(small, dtype=np.float32)

    # Crop outer 6% margin to avoid scanner borders / gutter edges biasing projection variance
    y0, y1 = int(0.06 * sh), max(int(0.06 * sh) + 8, int(0.94 * sh))
    x0, x1 = int(0.06 * sw), max(int(0.06 * sw) + 8, int(0.94 * sw))
    patch = arr[y0:y1, x0:x1]

    row_bg = np.percentile(patch, 85.0, axis=1, keepdims=True)
    ink = np.maximum(0.0, row_bg - patch)
    ink_thr = max(12.0, 0.25 * float(np.percentile(ink, 98.0)))
    if float(np.percentile(ink, 98.0)) < 16.0:
        return 0.0, 0.0
    ink_u8 = np.clip(np.where(ink >= ink_thr, ink, 0.0), 0, 255).astype(np.uint8)
    ink_pil = Image.fromarray(ink_u8, mode="L")

    def _score_angle(deg: float) -> float:
        rot = ink_pil.rotate(deg, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=0)
        r_arr = np.asarray(rot, dtype=np.float32)
        proj = np.sum(r_arr, axis=1)
        diff = np.diff(proj)
        return float(np.sum(diff * diff))

    coarse = np.arange(-8.0, 8.01, 0.5, dtype=np.float64)
    scores = np.asarray([_score_angle(float(a)) for a in coarse], dtype=np.float64)
    best_idx = int(np.argmax(scores))
    best_coarse = float(coarse[best_idx])

    fine = np.arange(best_coarse - 0.5, best_coarse + 0.51, 0.1, dtype=np.float64)
    fine_scores = np.asarray([_score_angle(float(a)) for a in fine], dtype=np.float64)
    best_fine_idx = int(np.argmax(fine_scores))
    best_ang = float(fine[best_fine_idx])

    med_score = float(np.median(scores))
    peak_score = float(fine_scores[best_fine_idx])
    snr = (peak_score - med_score) / max(1e-6, med_score)
    conf = float(np.clip(snr / 0.85, 0.0, 0.96))
    if conf < 0.22:
        return 0.0, round(conf, 3)
    return round(best_ang, 3), round(conf, 3)


def _fit_surface_ridge(
    u_pts: np.ndarray,
    v_pts: np.ndarray,
    dy_pts: np.ndarray,
    weights: np.ndarray,
) -> list[float]:
    """Fit 6-parameter 2D polynomial surface delta_y(u, v) with nuisance intercepts and ridge regularization."""
    u1 = u_pts
    u2 = u1 * u1
    u3 = u2 * u1
    ones = np.ones_like(u1)
    design = np.column_stack([ones, v_pts, u1, v_pts * u1, u2, v_pts * u2, u3, v_pts * u3]).astype(np.float64)
    w = np.maximum(1e-4, weights.astype(np.float64))
    wd = design * w[:, np.newaxis]
    ata = design.T @ wd
    atb = wd.T @ dy_pts.astype(np.float64)
    # Nuisance offsets [1, v] get light penalty; cubic and v-varying terms stronger so paper surface never ripples
    reg = np.diag([0.05, 0.25, 1.5, 4.5, 1.0, 4.5, 3.5, 7.5])
    try:
        sol = np.linalg.solve(ata + reg, atb)
    except np.linalg.LinAlgError:
        return [0.0] * 6
    if not np.all(np.isfinite(sol)):
        return [0.0] * 6
    return [float(x) for x in sol[2:8].tolist()]


def estimate_baseline_curl_field(
    image: Image.Image,
    page: Page | None = None,
) -> dict[str, Any]:
    """Estimate smooth vertical line-curl distortion field ``delta_y(u, v)`` in original pixel units."""
    orig_w, orig_h = image.size
    empty = {
        "max_curl_px": 0.0,
        "mean_curl_px": 0.0,
        "left_curl_px": 0.0,
        "right_curl_px": 0.0,
        "poly_coeffs": [0.0] * 6,
        "source": "none",
    }
    if orig_w < 64 or orig_h < 64:
        return empty

    # Path A: direct baseline residuals when rich neural baselines are available
    lines = _page_baselines(page)
    rich_lines = [ln for ln in lines if len(ln.baseline) >= 3 and (ln.baseline[-1][0] - ln.baseline[0][0]) >= 0.22 * orig_w]
    if len(rich_lines) >= 5:
        hx = max(1.0, 0.5 * float(orig_w - 1))
        hy = max(1.0, 0.5 * float(orig_h - 1))
        cx = 0.5 * float(orig_w - 1)
        cy = 0.5 * float(orig_h - 1)
        u_list: list[float] = []
        v_list: list[float] = []
        dy_list: list[float] = []
        w_list: list[float] = []
        for ln in rich_lines:
            pts = sorted(ln.baseline, key=lambda p: p[0])
            xs = np.asarray([float(p[0]) for p in pts], dtype=np.float64)
            ys = np.asarray([float(p[1]) for p in pts], dtype=np.float64)
            # Remove residual global tilt/offset of this line around its center so surface captures curvature + differential warp
            y_mid = float(np.median(ys))
            # If global deskew already happened, y_mid shift removes line's own row Y; subtract tiny linear drift only if tiny
            res_y = ys - y_mid
            for x_v, y_v, dy_v in zip(xs.tolist(), ys.tolist(), res_y.tolist()):
                u_list.append((x_v - cx) / hx)
                v_list.append((y_v - cy) / hy)
                dy_list.append(dy_v)
                w_list.append(1.0)
        if len(u_list) >= 15:
            raw_c = _fit_surface_ridge(
                np.asarray(u_list),
                np.asarray(v_list),
                np.asarray(dy_list),
                np.asarray(w_list),
            )
            coeffs = _clamp_warp_coeffs(raw_c, orig_h)
            return _summarize_curl_coeffs(coeffs, orig_w, orig_h, source="baselines")

    # Path B: image strip cross-correlation (works prior to layout segmentation)
    gray = image.convert("L") if image.mode != "L" else image
    scale = min(1.0, 720.0 / float(max(orig_w, orig_h)))
    sw = max(64, int(round(orig_w * scale)))
    sh = max(64, int(round(orig_h * scale)))
    work = gray.resize((sw, sh), Image.Resampling.BILINEAR) if (sw, sh) != (orig_w, orig_h) else gray
    lum = np.asarray(work, dtype=np.float32)

    bg_small = work.resize((max(16, sw // 6), max(16, sh // 6)), Image.Resampling.BILINEAR)
    bg_small = bg_small.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(2))
    bg = np.asarray(bg_small.resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float32)
    ink = np.maximum(0.0, bg - lum)
    ink_p98 = float(np.percentile(ink, 98.0))
    if ink_p98 < 18.0:
        return empty
    ink = np.where(ink >= max(10.0, 0.22 * ink_p98), ink, 0.0)

    # Vertical gradient accentuates horizontal baseline boundaries
    v_edge = np.abs(np.diff(ink, axis=0, prepend=ink[:1, :]))

    x_a = int(round(0.08 * sw))
    x_b = int(round(0.92 * sw))
    y_a = int(round(0.08 * sh))
    y_b = int(round(0.92 * sh))
    n_strips = 14
    n_bands = 4
    strip_edges = np.linspace(x_a, x_b, n_strips + 1, dtype=np.int32)
    band_edges = np.linspace(y_a, y_b, n_bands + 1, dtype=np.int32)
    max_lag = max(6, min(20, int(round(0.025 * sh))))

    u_all: list[float] = []
    v_all: list[float] = []
    dy_all: list[float] = []
    w_all: list[float] = []
    valid_steps_total = 0

    hx_s = max(1.0, 0.5 * float(sw - 1))
    hy_s = max(1.0, 0.5 * float(sh - 1))
    cx_s = 0.5 * float(sw - 1)
    cy_s = 0.5 * float(sh - 1)
    inv_scale_y = float(orig_h) / float(sh)

    for b_idx in range(n_bands):
        by0 = int(band_edges[b_idx])
        by1 = int(band_edges[b_idx + 1])
        if by1 - by0 <= max_lag * 2 + 8:
            continue
        profs: list[np.ndarray] = []
        strip_xs: list[float] = []
        strip_ok: list[bool] = []
        for s_idx in range(n_strips):
            sx0 = int(strip_edges[s_idx])
            sx1 = int(strip_edges[s_idx + 1])
            sub = v_edge[by0:by1, sx0:sx1]
            prof = np.mean(sub, axis=1)
            energy = float(np.std(prof))
            profs.append(prof - float(np.mean(prof)))
            strip_xs.append(0.5 * float(sx0 + sx1))
            strip_ok.append(energy >= max(0.8, 0.03 * ink_p98))

        cum_y = [0.0]
        cum_conf = [1.0 if strip_ok[0] else 0.0]
        band_steps = 0
        for s_idx in range(n_strips - 1):
            if not (strip_ok[s_idx] and strip_ok[s_idx + 1]):
                cum_y.append(cum_y[-1])
                cum_conf.append(0.0)
                continue
            p_a = profs[s_idx][max_lag:-max_lag]
            norm_a = float(np.linalg.norm(p_a))
            if norm_a <= 1e-6:
                cum_y.append(cum_y[-1])
                cum_conf.append(0.0)
                continue
            best_lag = 0
            best_corr = -1.0
            corr_by_lag: dict[int, float] = {}
            for lag in range(-max_lag, max_lag + 1):
                p_b = profs[s_idx + 1][max_lag + lag : len(profs[s_idx + 1]) - max_lag + lag]
                norm_b = float(np.linalg.norm(p_b))
                if norm_b <= 1e-6:
                    continue
                corr = float(np.dot(p_a, p_b) / (norm_a * norm_b))
                corr_by_lag[lag] = corr
                if corr > best_corr:
                    best_corr = corr
                    best_lag = lag
            if best_corr >= 0.50:
                # Positive lag means strip[s+1] pattern sits `best_lag` px lower than strip[s].
                # Clamp step noise so sparse bands cannot random-walk across rows.
                frac = 0.0
                if (best_lag - 1) in corr_by_lag and (best_lag + 1) in corr_by_lag:
                    c_m = corr_by_lag[best_lag - 1]
                    c_p = corr_by_lag[best_lag + 1]
                    denom = c_m - 2.0 * best_corr + c_p
                    if denom < -1e-6:
                        frac = float(np.clip(0.5 * (c_m - c_p) / denom, -0.5, 0.5))
                step_dy = (float(best_lag) + frac) if abs(best_lag) <= 3 else 0.0
                cum_y.append(cum_y[-1] + step_dy)
                cum_conf.append(best_corr)
                band_steps += 1
                valid_steps_total += 1
            else:
                cum_y.append(cum_y[-1])
                cum_conf.append(0.0)

        if band_steps < 3:
            continue
        arr_y = np.asarray(cum_y, dtype=np.float64)
        arr_c = np.asarray(cum_conf, dtype=np.float64)
        valid_mask = arr_c > 0.1
        if int(np.sum(valid_mask)) < 4:
            continue
        # Remove linear endpoint trend across valid strips so flat tilted pages do not look curved
        xs_valid = np.asarray(strip_xs, dtype=np.float64)[valid_mask]
        ys_valid = arr_y[valid_mask]
        if xs_valid.size >= 2 and (xs_valid[-1] - xs_valid[0]) > 1.0:
            x_n = (xs_valid - xs_valid[0]) / (xs_valid[-1] - xs_valid[0])
            slope_b = float(ys_valid[-1] - ys_valid[0])
            xs_all_n = (np.asarray(strip_xs, dtype=np.float64) - xs_valid[0]) / (xs_valid[-1] - xs_valid[0])
            arr_y = arr_y - slope_b * xs_all_n
        band_mean = float(np.mean(arr_y[valid_mask]))
        v_val = (0.5 * float(by0 + by1) - cy_s) / hy_s
        for x_s, y_rel, c_val in zip(strip_xs, (arr_y - band_mean).tolist(), arr_c.tolist()):
            if c_val <= 0.1:
                continue
            u_all.append((x_s - cx_s) / hx_s)
            v_all.append(v_val)
            dy_all.append(y_rel * inv_scale_y)
            w_all.append(c_val)

    if valid_steps_total < 6 or len(u_all) < 8:
        return empty

    raw_c = _fit_surface_ridge(
        np.asarray(u_all),
        np.asarray(v_all),
        np.asarray(dy_all),
        np.asarray(w_all),
    )
    coeffs = _clamp_warp_coeffs(raw_c, orig_h)
    return _summarize_curl_coeffs(coeffs, orig_w, orig_h, source="strips")


def _summarize_curl_coeffs(
    coeffs: list[float],
    orig_w: int,
    orig_h: int,
    *,
    source: str,
) -> dict[str, Any]:
    us = np.linspace(-0.88, 0.88, 37, dtype=np.float64)
    vs = np.linspace(-0.75, 0.75, 5, dtype=np.float64)
    deviations: list[float] = []
    left_devs: list[float] = []
    right_devs: list[float] = []
    for v in vs.tolist():
        a_u, b_u = _eval_warp_ab(us, coeffs)
        vals = a_u + b_u * v
        span = float(np.max(vals) - np.min(vals))
        deviations.append(span)
        mid = len(vals) // 2
        left_devs.append(float(np.max(np.abs(vals[: mid + 1] - vals[mid]))))
        right_devs.append(float(np.max(np.abs(vals[mid:] - vals[mid]))))

    max_curl = float(max(deviations)) if deviations else 0.0
    mean_curl = float(sum(deviations) / max(1, len(deviations)))
    left_curl = float(max(left_devs)) if left_devs else 0.0
    right_curl = float(max(right_devs)) if right_devs else 0.0
    return {
        "max_curl_px": round(max_curl, 2),
        "mean_curl_px": round(mean_curl, 2),
        "left_curl_px": round(left_curl, 2),
        "right_curl_px": round(right_curl, 2),
        "poly_coeffs": [round(float(c), 4) for c in coeffs],
        "source": source,
    }


def _detect_spine_shadow(image: Image.Image) -> tuple[str, float]:
    """Measure paper luminance drop near left and right gutter edges relative to page center."""
    gray = image.convert("L") if image.mode != "L" else image
    w, h = gray.size
    scale = min(1.0, 400.0 / float(max(1, w, h)))
    sw = max(24, int(round(w * scale)))
    sh = max(24, int(round(h * scale)))
    work = gray.resize((sw, sh), Image.Resampling.BILINEAR) if (sw, sh) != (w, h) else gray
    lum = np.asarray(work, dtype=np.float32)

    y0, y1 = int(0.12 * sh), max(int(0.12 * sh) + 4, int(0.88 * sh))
    mid = lum[y0:y1, int(0.32 * sw) : int(0.68 * sw)]
    left = lum[y0:y1, int(0.02 * sw) : max(int(0.02 * sw) + 2, int(0.16 * sw))]
    right = lum[y0:y1, min(sw - 2, int(0.84 * sw)) : int(0.98 * sw)]

    # Use 80th percentile to capture paper brightness while ignoring ink lines
    mid_p = float(np.percentile(mid, 80.0))
    left_p = float(np.percentile(left, 80.0))
    right_p = float(np.percentile(right, 80.0))

    drop_l = max(0.0, mid_p - left_p)
    drop_r = max(0.0, mid_p - right_p)
    if drop_l >= 22.0 and drop_r >= 22.0:
        return "both", round(max(drop_l, drop_r), 1)
    if drop_l >= 22.0 and drop_l >= drop_r:
        return "left", round(drop_l, 1)
    if drop_r >= 22.0:
        return "right", round(drop_r, 1)
    return "none", round(max(drop_l, drop_r), 1)


def analyze_page_geometry(
    image: Image.Image,
    page: Page | None = None,
) -> dict[str, Any]:
    """Analyze skew, curve/spine curl, perspective keystoning, spine shadow, and bleed-through."""
    w, h = image.size
    quad = detect_folio_quad(image)
    skew_deg, skew_conf = estimate_page_skew(image, page=page)
    curl = estimate_baseline_curl_field(image, page=page)
    deg = assess_page_degradation(image)
    shadow_side, shadow_drop = _detect_spine_shadow(image)

    keystone = float(quad.get("keystone_ratio") or 0.0) if quad.get("detected") else 0.0
    max_curl = float(curl.get("max_curl_px") or 0.0)
    bleed_fraction = float(deg.get("bleed_fraction") or 0.0)

    needs_perspective = bool(quad.get("detected") and keystone >= 0.045)
    needs_deskew = bool(abs(skew_deg) >= 0.45 and skew_conf >= 0.30)
    curl_gate = max(3.5, 0.0022 * float(h)) if curl.get("source") == "baselines" else max(7.5, 0.0045 * float(h))
    needs_dewarp = bool(max_curl >= curl_gate)
    bleed_thr = compute_bleed_threshold(
        has_cinnabar=bool(deg.get("has_cinnabar")),
        edge_sharpness=float(deg.get("edge_sharpness") or 0.0),
        ink_contrast=float(deg.get("ink_contrast") or 0.0),
    )
    needs_cleanup = bool(shadow_drop >= 24.0 or bleed_fraction >= bleed_thr)

    actions: list[str] = []
    if needs_perspective:
        actions.append("perspective")
    if needs_deskew:
        actions.append("deskew")
    if needs_dewarp:
        actions.append("dewarp")
    if needs_cleanup:
        actions.append("cleanup")

    score = (
        (2 if needs_perspective else 0)
        + (2 if abs(skew_deg) >= 1.8 and needs_deskew else (1 if needs_deskew else 0))
        + (2 if max_curl >= max(10.0, 0.006 * float(h)) else (1 if needs_dewarp else 0))
        + (1 if needs_cleanup else 0)
    )
    if score == 0:
        severity: Literal["clean", "mild", "moderate", "severe"] = "clean"
    elif score == 1:
        severity = "mild"
    elif score <= 3:
        severity = "moderate"
    else:
        severity = "severe"

    return {
        "width": w,
        "height": h,
        "skew_deg": skew_deg,
        "skew_conf": skew_conf,
        "max_curl_px": curl["max_curl_px"],
        "mean_curl_px": curl["mean_curl_px"],
        "left_curl_px": curl["left_curl_px"],
        "right_curl_px": curl["right_curl_px"],
        "curl_source": curl["source"],
        "poly_coeffs": curl["poly_coeffs"],
        "keystone_ratio": round(keystone, 4),
        "folio_quad": quad,
        "spine_shadow_side": shadow_side,
        "spine_shadow_drop": shadow_drop,
        "bleed_fraction": round(bleed_fraction, 4),
        "bg_unevenness": deg.get("bg_unevenness", 0.0),
        "needs_perspective": needs_perspective,
        "needs_deskew": needs_deskew,
        "needs_dewarp": needs_dewarp,
        "needs_cleanup": needs_cleanup,
        "recommended_actions": actions,
        "severity": severity,
    }


def apply_geometry_transform_to_image(
    image: Image.Image,
    transform: PageGeometryTransform,
) -> Image.Image:
    """Apply an existing ``PageGeometryTransform`` cleanly to an arbitrary aligned image."""
    work = image.convert("RGB") if image.mode != "RGB" else image.copy()
    paper_rgb = _estimate_paper_rgb(work)

    if transform.homography is not None:
        try:
            fwd_h = np.asarray(transform.homography, dtype=np.float64)
            inv_h = np.linalg.inv(fwd_h)
            dst_w = int(transform.persp_w or transform.out_w)
            dst_h = int(transform.persp_h or transform.out_h)
            if dst_w > 0 and dst_h > 0:
                work = _warp_homography_rgb(work, inv_h, dst_w, dst_h, paper_rgb)
        except np.linalg.LinAlgError:
            pass

    if abs(float(transform.deskew_deg)) > 1e-6:
        work = work.rotate(
            float(transform.deskew_deg),
            resample=Image.Resampling.BILINEAR,
            expand=False,
            fillcolor=paper_rgb,
        )

    if transform.bspline_field is not None:
        work = warp_rgb_bspline(work, BSplineField.from_dict(transform.bspline_field), paper_rgb)
    elif any(abs(c) >= 1e-4 for c in transform.poly_coeffs):
        work = _warp_vertical_poly_rgb(work, transform.poly_coeffs, paper_rgb)

    return work


def _validate_and_order_manual_quad(
    manual_quad: Sequence[Sequence[float]],
    width: int,
    height: int,
) -> list[list[float]]:
    """Validate 4 user-supplied corners and order them clockwise as TL, TR, BR, BL."""
    if len(manual_quad) != 4:
        raise ValueError("manual_quad must contain exactly 4 [x, y] points")
    pts: list[tuple[float, float]] = []
    min_x, max_x = -0.1 * float(width), 1.1 * float(width)
    min_y, max_y = -0.1 * float(height), 1.1 * float(height)
    for item in manual_quad:
        if len(item) != 2:
            raise ValueError("Each manual_quad point must be a [x, y] pair")
        x = float(item[0])
        y = float(item[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("manual_quad coordinates must be finite numbers")
        if x < min_x or x > max_x or y < min_y or y > max_y:
            raise ValueError("manual_quad point is outside valid page bounds")
        pts.append((x, y))

    # Split into top 2 and bottom 2 by Y, then left/right by X for canonical TL, TR, BR, BL
    by_y = sorted(pts, key=lambda p: (p[1], p[0]))
    top = sorted(by_y[:2], key=lambda p: p[0])
    bot = sorted(by_y[2:], key=lambda p: p[0])
    ordered = [top[0], top[1], bot[1], bot[0]]

    for i in range(4):
        p0 = ordered[i]
        p1 = ordered[(i + 1) % 4]
        if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 32.0:
            raise ValueError("manual_quad edges must each be at least 32 px long")

    # Shoelace area and strict convexity check
    area2 = 0.0
    cross_signs: list[float] = []
    for i in range(4):
        p0 = ordered[i]
        p1 = ordered[(i + 1) % 4]
        p2 = ordered[(i + 2) % 4]
        area2 += p0[0] * p1[1] - p1[0] * p0[1]
        dx1, dy1 = p1[0] - p0[0], p1[1] - p0[1]
        dx2, dy2 = p2[0] - p1[0], p2[1] - p1[1]
        cross_signs.append(dx1 * dy2 - dy1 * dx2)

    area = 0.5 * abs(area2)
    if area < 0.04 * float(width * height):
        raise ValueError("manual_quad area is too small")
    if not (all(c > 1e-6 for c in cross_signs) or all(c < -1e-6 for c in cross_signs)):
        raise ValueError("manual_quad must form a strictly convex quadrilateral")

    return [[round(x, 2), round(y, 2)] for x, y in ordered]


def dewarp_page_image(
    image: Image.Image,
    *,
    mode: Literal["auto", "force"] = "auto",
    page: Page | None = None,
    deskew: bool = True,
    dewarp: bool = True,
    perspective: bool = True,
    cleanup_shadows: bool = False,
    suppress_bleedthrough: bool = False,
    allow_bspline: bool = True,
    separate_cleanup_layer: bool = False,
    manual_quad: Sequence[Sequence[float]] | None = None,
) -> tuple[Image.Image, PageGeometryTransform, dict[str, Any]]:
    """Rectify perspective, skew, line curvature, and optional gutter shadows / bleed-through."""
    if mode not in ("auto", "force"):
        raise ValueError(f"Unsupported geometry mode: {mode!r}")

    rgb = image.convert("RGB") if image.mode != "RGB" else image
    orig_w, orig_h = rgb.size
    paper_rgb = _estimate_paper_rgb(rgb)

    diag_before = analyze_page_geometry(rgb, page=page)

    cleanup_report: dict[str, Any] = {}
    cleaned_raw: Image.Image | None = None
    if cleanup_shadows or suppress_bleedthrough:
        from typolith.engines.preprocess import clean_page_bleedthrough_and_shadows

        cand_cleaned, c_rep = clean_page_bleedthrough_and_shadows(
            rgb,
            remove_spine_shadow=cleanup_shadows,
            suppress_bleedthrough=suppress_bleedthrough,
            preserve_cinnabar=True,
        )
        cleanup_report = c_rep
        if c_rep.get("applied"):
            cleaned_raw = cand_cleaned

    work = rgb.copy()
    applied_ops: list[str] = []

    h_list: list[list[float]] | None = None
    persp_w = orig_w
    persp_h = orig_h
    quad = diag_before["folio_quad"]
    ordered_manual_quad: list[list[float]] | None = (
        _validate_and_order_manual_quad(manual_quad, orig_w, orig_h)
        if manual_quad is not None
        else None
    )
    do_persp = bool(
        ordered_manual_quad is not None
        or (
            perspective
            and quad.get("detected")
            and (float(quad.get("keystone_ratio") or 0.0) >= (0.045 if mode == "auto" else 0.015))
        )
    )
    if do_persp:
        corners = ordered_manual_quad if ordered_manual_quad is not None else quad["corners"]
        tl, tr, br, bl = corners
        dst_w = max(64, int(round(0.5 * (math.hypot(tr[0] - tl[0], tr[1] - tl[1]) + math.hypot(br[0] - bl[0], br[1] - bl[1])))))
        dst_h = max(64, int(round(0.5 * (math.hypot(bl[0] - tl[0], bl[1] - tl[1]) + math.hypot(br[0] - tr[0], br[1] - tr[1])))))
        dst_pts = [(0.0, 0.0), (float(dst_w - 1), 0.0), (float(dst_w - 1), float(dst_h - 1)), (0.0, float(dst_h - 1))]
        src_pts = [(float(p[0]), float(p[1])) for p in corners]
        fwd_h = _solve_homography(src_pts, dst_pts)
        inv_h = _solve_homography(dst_pts, src_pts)
        if fwd_h is not None and inv_h is not None:
            work = _warp_homography_rgb(work, inv_h, dst_w, dst_h, paper_rgb)
            h_list = fwd_h.tolist()
            persp_w, persp_h = dst_w, dst_h
            applied_ops.append("perspective")

    # Estimate skew on perspective-corrected work image when perspective ran
    if "perspective" in applied_ops:
        eff_skew, eff_skew_conf = estimate_page_skew(work, page=None)
    else:
        eff_skew, eff_skew_conf = float(diag_before["skew_deg"]), float(diag_before["skew_conf"])

    skew_thresh = 0.45 if mode == "auto" else 0.15
    applied_deskew = 0.0
    if deskew and abs(eff_skew) >= skew_thresh and eff_skew_conf >= 0.25:
        work = work.rotate(
            eff_skew,
            resample=Image.Resampling.BILINEAR,
            expand=False,
            fillcolor=paper_rgb,
        )
        applied_deskew = float(eff_skew)
        applied_ops.append("deskew")

    # Estimate residual curl after deskew/perspective so rotation isn't conflated with curvature
    curl_source_page: Page | None = page
    if applied_ops or mode == "force":
        if "perspective" in applied_ops or "deskew" in applied_ops:
            remapped_preview = (
                remap_page_geometry(
                    page,
                    PageGeometryTransform(
                        orig_w=orig_w,
                        orig_h=orig_h,
                        out_w=persp_w,
                        out_h=persp_h,
                        homography=h_list,
                        persp_w=persp_w,
                        persp_h=persp_h,
                        deskew_deg=applied_deskew,
                    ),
                )
                if page is not None
                else None
            )
            curl_info = estimate_baseline_curl_field(work, page=remapped_preview)
            curl_source_page = remapped_preview
        else:
            curl_info = {
                "max_curl_px": diag_before["max_curl_px"],
                "poly_coeffs": diag_before["poly_coeffs"],
                "source": diag_before.get("curl_source", "strips"),
            }
    else:
        curl_info = {
            "max_curl_px": diag_before["max_curl_px"],
            "poly_coeffs": diag_before["poly_coeffs"],
            "source": diag_before.get("curl_source", "strips"),
        }

    is_baseline_curl = curl_info.get("source") == "baselines"
    curl_thresh = (
        (max(3.5, 0.0022 * float(persp_h)) if is_baseline_curl else max(7.5, 0.0045 * float(persp_h)))
        if mode == "auto"
        else 1.2
    )
    applied_coeffs = [0.0] * 6
    applied_bspline: dict[str, Any] | None = None
    dewarp_model = "none"
    bspline_info: dict[str, Any] = {"attempted": False}
    if dewarp and float(curl_info["max_curl_px"]) >= curl_thresh:
        cand_coeffs = _clamp_warp_coeffs(curl_info["poly_coeffs"], persp_h)
        bspline_field: BSplineField | None = None
        if allow_bspline:
            edge_anchors = (
                quad.get("edge_anchors")
                if ("perspective" not in applied_ops and "deskew" not in applied_ops)
                else None
            )
            bspline_field, bspline_info = _try_fit_bspline_from_page(
                work,
                curl_source_page,
                cand_coeffs,
                edge_anchors=edge_anchors,
            )
        if bspline_field is not None:
            work = warp_rgb_bspline(work, bspline_field, paper_rgb)
            applied_bspline = bspline_field.to_dict()
            applied_coeffs = [0.0] * 6
            applied_ops.append("dewarp")
            dewarp_model = "bspline"
        elif any(abs(c) >= 1e-4 for c in cand_coeffs):
            applied_coeffs = cand_coeffs
            work = _warp_vertical_poly_rgb(work, applied_coeffs, paper_rgb)
            applied_ops.append("dewarp")
            dewarp_model = "poly"

    geo_ops = list(applied_ops)
    geo_transform = PageGeometryTransform(
        orig_w=orig_w,
        orig_h=orig_h,
        out_w=work.width,
        out_h=work.height,
        homography=h_list,
        persp_w=persp_w,
        persp_h=persp_h,
        deskew_deg=applied_deskew,
        poly_coeffs=applied_coeffs,
        applied_ops=geo_ops,
        bspline_field=applied_bspline,
    )

    cleaned_warped: Image.Image | None = None
    if cleaned_raw is not None:
        if cleanup_report.get("shadow_removed"):
            applied_ops.append("spine_shadow")
        if cleanup_report.get("bleed_suppressed"):
            applied_ops.append("bleedthrough")
        cleaned_warped = apply_geometry_transform_to_image(cleaned_raw, geo_transform) if geo_ops else cleaned_raw
        if not separate_cleanup_layer:
            work = cleaned_warped

    transform = PageGeometryTransform(
        orig_w=orig_w,
        orig_h=orig_h,
        out_w=work.width,
        out_h=work.height,
        homography=h_list,
        persp_w=persp_w,
        persp_h=persp_h,
        deskew_deg=applied_deskew,
        poly_coeffs=applied_coeffs,
        applied_ops=applied_ops,
        bspline_field=applied_bspline,
    )

    if not applied_ops:
        report = {
            "applied": False,
            "applied_ops": [],
            "before": diag_before,
            "after": diag_before,
            "cleanup": cleanup_report,
            "dewarp_model": dewarp_model,
            "bspline_info": bspline_info,
            "manual_quad": ordered_manual_quad,
        }
        return rgb.copy(), transform, report

    remapped_after = remap_page_geometry(page, transform) if page is not None else None
    diag_source = cleaned_warped if (cleaned_warped is not None and separate_cleanup_layer) else work
    diag_after = analyze_page_geometry(diag_source, page=remapped_after)
    report: dict[str, Any] = {
        "applied": True,
        "applied_ops": applied_ops,
        "before": diag_before,
        "after": diag_after,
        "cleanup": cleanup_report,
        "dewarp_model": dewarp_model,
        "bspline_info": bspline_info,
        "manual_quad": ordered_manual_quad,
    }
    if separate_cleanup_layer and cleaned_warped is not None:
        report["enhanced_image"] = cleaned_warped
    return work, transform, report


def _is_degenerate_poly(pts: Sequence[Point]) -> bool:
    if len(pts) < 3:
        return True
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return max(xs) <= min(xs) and max(ys) <= min(ys)


def remap_page_geometry(
    page: Page,
    transform: PageGeometryTransform,
    *,
    inverse: bool = False,
) -> Page:
    """Return a copy of ``page`` with all region and line coordinates remapped by ``transform``.

    With ``inverse=True`` the coordinates are mapped from the rectified folio back into the
    archival scan space (page size becomes ``orig_w`` x ``orig_h``).
    """
    map_pts = transform.map_points_inverse if inverse else transform.map_points_forward
    has_nonlinear = (transform.bspline_field is not None) or any(
        abs(c) >= 1e-4 for c in transform.poly_coeffs
    )
    densify = not inverse and has_nonlinear
    new_regions: list[TextRegion] = []
    for reg in page.regions:
        new_lines: list[TextLine] = []
        for ln in reg.lines:
            poly_src = (
                densify_polyline(ln.polygon, max_step_px=32.0, closed=True)
                if densify and ln.polygon
                else ln.polygon
            )
            raw_src = (
                densify_polyline(ln.raw_polygon, max_step_px=32.0, closed=True)
                if densify and ln.raw_polygon
                else ln.raw_polygon
            )
            new_bl = map_pts(ln.baseline) if ln.baseline else []
            new_poly = map_pts(poly_src) if poly_src else []
            new_raw = map_pts(raw_src) if raw_src else None
            new_lines.append(
                ln.model_copy(
                    update={
                        "baseline": new_bl,
                        "polygon": new_poly,
                        "raw_polygon": new_raw,
                    }
                )
            )
        reg_poly_src = (
            densify_polyline(reg.polygon, max_step_px=32.0, closed=True)
            if densify and reg.polygon
            else reg.polygon
        )
        new_reg_poly = map_pts(reg_poly_src) if reg_poly_src else []
        if not new_reg_poly or _is_degenerate_poly(new_reg_poly):
            pts = [pt for ln in new_lines for pt in (ln.polygon or ln.baseline)]
            if pts:
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                new_reg_poly = [
                    (min(xs), min(ys)),
                    (max(xs), min(ys)),
                    (max(xs), max(ys)),
                    (min(xs), max(ys)),
                ]
        new_regions.append(
            reg.model_copy(
                update={
                    "polygon": new_reg_poly,
                    "lines": new_lines,
                }
            )
        )

    return page.model_copy(
        update={
            "width": transform.orig_w if inverse else transform.out_w,
            "height": transform.orig_h if inverse else transform.out_h,
            "regions": new_regions,
        }
    )
