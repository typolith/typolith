"""Pure-NumPy cubic B-spline displacement geometry for 2D page warps."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from PIL import Image

_DEG = 3


@dataclass
class BSplineField:
    """Rectified-to-source cubic B-spline displacement field."""

    width: int
    height: int
    grid_x: int = 6
    grid_y: int = 10
    degree: int = 3
    ctrl_dx: list[list[float]] = field(default_factory=list)
    ctrl_dy: list[list[float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly representation."""
        return {
            "width": int(self.width),
            "height": int(self.height),
            "grid_x": int(self.grid_x),
            "grid_y": int(self.grid_y),
            "degree": int(self.degree),
            "ctrl_dx": [[float(v) for v in r] for r in (self.ctrl_dx or [])],
            "ctrl_dy": [[float(v) for v in r] for r in (self.ctrl_dy or [])],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BSplineField":
        """Build from a dict, validating control-matrix shapes."""
        try:
            width = int(data["width"])
            height = int(data["height"])
            gx = int(data.get("grid_x", 6))
            gy = int(data.get("grid_y", 10))
            deg = int(data.get("degree", 3))
            dx = [[float(v) for v in r] for r in data["ctrl_dx"]]
            dy = [[float(v) for v in r] for r in data["ctrl_dy"]]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("invalid BSplineField data") from exc
        for m in (dx, dy):
            if len(m) != gy or any(len(r) != gx for r in m):
                raise ValueError("control matrix shape must be (grid_y, grid_x)")
        return cls(width, height, gx, gy, deg, dx, dy)


def clamped_uniform_knots(n_ctrl: int, degree: int = _DEG) -> np.ndarray:
    """Return a clamped uniform knot vector on [0, 1]."""
    if n_ctrl <= degree or degree < 1:
        raise ValueError("require n_ctrl > degree >= 1")
    inner = np.linspace(0.0, 1.0, n_ctrl - degree + 1)[1:-1]
    return np.concatenate(
        (np.zeros(degree + 1), inner, np.ones(degree + 1))
    ).astype(np.float64)


def _all_basis(t, knots, degree, last):
    t = np.asarray(t, dtype=np.float64).ravel()
    n0 = len(knots) - 1
    n = np.zeros((n0, t.size))
    for i in range(n0):
        lo, hi = knots[i], knots[i + 1]
        if hi > lo:
            n[i] = (t >= lo) & (t < hi)
    m = t >= 1.0
    if np.any(m) and 0 <= last < n0:
        n[:, m] = 0.0
        n[last, m] = 1.0
    for d in range(1, degree + 1):
        nxt = np.zeros((n0 - d, t.size))
        for i in range(n0 - d):
            a = knots[i + d] - knots[i]
            if a > 0.0:
                nxt[i] += (t - knots[i]) / a * n[i]
            b = knots[i + d + 1] - knots[i + 1]
            if b > 0.0:
                nxt[i] += (knots[i + d + 1] - t) / b * n[i + 1]
        n = nxt
    return n.T


def bspline_basis_matrix(t, n_ctrl, degree=_DEG) -> np.ndarray:
    """Clamped B-spline basis matrix of shape (len(t), n_ctrl)."""
    knots = clamped_uniform_knots(n_ctrl, degree)
    tt = np.clip(np.asarray(t, dtype=np.float64).ravel(), 0.0, 1.0)
    return _all_basis(tt, knots, degree, n_ctrl - 1).astype(np.float64)


def bspline_basis_deriv_matrix(t, n_ctrl, degree=_DEG) -> np.ndarray:
    """Analytic first derivative dB_i/dt of the clamped basis."""
    knots = clamped_uniform_knots(n_ctrl, degree)
    tt = np.clip(np.asarray(t, dtype=np.float64).ravel(), 0.0, 1.0)
    low = _all_basis(tt, knots, degree - 1, n_ctrl - 1)
    out = np.zeros((tt.size, n_ctrl))
    for i in range(n_ctrl):
        a = knots[i + degree] - knots[i]
        if a > 0.0:
            out[:, i] += degree * low[:, i] / a
        b = knots[i + degree + 1] - knots[i + 1]
        if b > 0.0:
            out[:, i] -= degree * low[:, i + 1] / b
    return out


def _ctrl(field):
    dx = np.asarray(field.ctrl_dx, dtype=np.float64)
    dy = np.asarray(field.ctrl_dy, dtype=np.float64)
    return dx, dy


def _vals(field, u, v):
    dx, dy = _ctrl(field)
    bx = bspline_basis_matrix(u, field.grid_x, field.degree)
    by = bspline_basis_matrix(v, field.grid_y, field.degree)
    return bx, by, dx, dy


def _uv(field, xs, ys):
    w = max(1.0, float(field.width - 1))
    h = max(1.0, float(field.height - 1))
    return np.clip(xs / w, 0.0, 1.0).ravel(), np.clip(ys / h, 0.0, 1.0).ravel()


def eval_bspline_points(xs, ys, field):
    """Map rectified coordinates to source coordinates."""
    xa = np.asarray(xs, dtype=np.float64)
    ya = np.asarray(ys, dtype=np.float64)
    shape = xa.shape
    u, v = _uv(field, xa, ya)
    bx, by, dx, dy = _vals(field, u, v)
    ddx = np.einsum("nr,rc,nc->n", by, dx, bx)
    ddy = np.einsum("nr,rc,nc->n", by, dy, bx)
    return xa + ddx.reshape(shape), ya + ddy.reshape(shape)


def eval_bspline_jacobian_grid(field, nx=33, ny=49):
    """Evaluate Jacobian and displacement stats on a uniform grid."""
    nx, ny = max(1, int(nx)), max(1, int(ny))
    gx = np.linspace(0.0, max(0.0, float(field.width - 1)), nx)
    gy = np.linspace(0.0, max(0.0, float(field.height - 1)), ny)
    xx, yy = np.meshgrid(gx, gy)
    u, v = _uv(field, xx, yy)
    dx, dy = _ctrl(field)
    bx = bspline_basis_matrix(u, field.grid_x, field.degree)
    by = bspline_basis_matrix(v, field.grid_y, field.degree)
    dbx = bspline_basis_deriv_matrix(u, field.grid_x, field.degree)
    dby = bspline_basis_deriv_matrix(v, field.grid_y, field.degree)
    dxu = np.einsum("nr,rc,nc->n", by, dx, dbx).reshape(ny, nx)
    dxv = np.einsum("nr,rc,nc->n", dby, dx, bx).reshape(ny, nx)
    dyu = np.einsum("nr,rc,nc->n", by, dy, dbx).reshape(ny, nx)
    dyv = np.einsum("nr,rc,nc->n", dby, dy, bx).reshape(ny, nx)
    du = 1.0 / max(1.0, float(field.width - 1))
    dv = 1.0 / max(1.0, float(field.height - 1))
    j11 = 1.0 + dxu * du
    j12 = dxv * dv
    j21 = dyu * du
    j22 = 1.0 + dyv * dv
    det = j11 * j22 - j12 * j21
    sx, sy = eval_bspline_points(xx, yy, field)
    bw = max(1.0, float(field.width))
    bh = max(1.0, float(field.height))
    drift = max(
        float(np.max(np.abs(sx[:, 0])) / bw),
        float(np.max(np.abs(sx[:, -1] - (field.width - 1))) / bw),
        float(np.max(np.abs(sy[0, :])) / bh),
        float(np.max(np.abs(sy[-1, :] - (field.height - 1))) / bh),
    )
    return {
        "min_jacobian": float(np.min(det)),
        "max_jacobian": float(np.max(det)),
        "max_abs_dx": float(np.max(np.abs(sx - xx))),
        "max_abs_dy": float(np.max(np.abs(sy - yy))),
        "max_border_drift_ratio": float(drift),
    }


def invert_bspline_points(src_xs, src_ys, field, *, max_iter=12, tol_px=0.05):
    """Numerically invert the displacement map from source to rectified space."""
    sx = np.asarray(src_xs, dtype=np.float64)
    sy = np.asarray(src_ys, dtype=np.float64)
    shape = sx.shape
    sx, sy = sx.ravel(), sy.ravel()
    x, y = sx.copy(), sy.copy()
    dx, dy = _ctrl(field)
    wi = 1.0 / max(1.0, float(field.width - 1))
    hi = 1.0 / max(1.0, float(field.height - 1))
    trust = 0.25 * max(float(field.width), float(field.height))

    def ev(xv, yv):
        u = np.clip(xv * wi, 0.0, 1.0)
        v = np.clip(yv * hi, 0.0, 1.0)
        bx = bspline_basis_matrix(u, field.grid_x, field.degree)
        by = bspline_basis_matrix(v, field.grid_y, field.degree)
        dbx = bspline_basis_deriv_matrix(u, field.grid_x, field.degree)
        dby = bspline_basis_deriv_matrix(v, field.grid_y, field.degree)
        dxv_ = np.einsum("nr,rc,nc->n", by, dx, bx)
        dyv_ = np.einsum("nr,rc,nc->n", by, dy, bx)
        dxu = np.einsum("nr,rc,nc->n", by, dx, dbx)
        dxw = np.einsum("nr,rc,nc->n", dby, dx, bx)
        dyu = np.einsum("nr,rc,nc->n", by, dy, dbx)
        dyw = np.einsum("nr,rc,nc->n", dby, dy, bx)
        return dxv_, dyv_, dxu, dxw, dyu, dyw

    for _ in range(max(0, int(max_iter))):
        ddx, ddy, dxu, dxv, dyu, dyv = ev(x, y)
        rx = x + ddx - sx
        ry = y + ddy - sy
        active = np.maximum(np.abs(rx), np.abs(ry)) > tol_px
        if not np.any(active):
            break
        idx = np.nonzero(active)[0]
        j11 = 1.0 + dxu[idx] * wi
        j12 = dxv[idx] * hi
        j21 = dyu[idx] * wi
        j22 = 1.0 + dyv[idx] * hi
        det = j11 * j22 - j12 * j21
        sxp = np.empty(idx.size)
        syp = np.empty(idx.size)
        rxi, ryi = rx[idx], ry[idx]
        good = np.abs(det) >= 1e-3
        sxp[good] = (-rxi[good] * j22[good] + j12[good] * ryi[good]) / det[good]
        syp[good] = (-j11[good] * ryi[good] + j21[good] * rxi[good]) / det[good]
        sxp[~good] = -rxi[~good]
        syp[~good] = -ryi[~good]
        norm = np.hypot(sxp, syp)
        big = norm > trust
        if np.any(big):
            sxp[big] *= trust / norm[big]
            syp[big] *= trust / norm[big]
        cur = np.hypot(rxi, ryi)
        pending = np.ones(idx.size, dtype=bool)
        for alpha in (1.0, 0.5, 0.25):
            pi = np.nonzero(pending)[0]
            if pi.size == 0:
                break
            tx = x[idx[pi]] + alpha * sxp[pi]
            ty = y[idx[pi]] + alpha * syp[pi]
            tdx, tdy, *_ = ev(tx, ty)
            trx = tx + tdx - sx[idx[pi]]
            try_ = ty + tdy - sy[idx[pi]]
            ok = np.hypot(trx, try_) <= cur[pi] + 1e-12
            if np.any(ok):
                sel = idx[pi[ok]]
                x[sel] = tx[ok]
                y[sel] = ty[ok]
                pending[pi[ok]] = False
        pi = np.nonzero(pending)[0]
        if pi.size:
            x[idx[pi]] += 0.25 * sxp[pi]
            y[idx[pi]] += 0.25 * syp[pi]
    return x.reshape(shape), y.reshape(shape)


def validate_bspline_field(
    field,
    *,
    min_jacobian=0.35,
    max_jacobian=2.8,
    max_roundtrip_px=0.75,
    max_border_drift_ratio=0.12,
):
    """Validate dimensions, finiteness, Jacobian, drift, and round-trip."""
    if int(field.width) < 4 or int(field.height) < 4:
        return False, "invalid_dimensions", {}
    dx, dy = _ctrl(field)
    if not (np.all(np.isfinite(dx)) and np.all(np.isfinite(dy))):
        return False, "non_finite", {}
    stats = eval_bspline_jacobian_grid(field)
    if stats["min_jacobian"] < min_jacobian:
        return False, "jacobian_below_min", stats
    if stats["max_jacobian"] > max_jacobian:
        return False, "jacobian_above_max", stats
    if stats["max_border_drift_ratio"] > max_border_drift_ratio:
        return False, "border_drift_exceeded", stats
    gx = np.linspace(0.0, max(0.0, float(field.width - 1)), 17)
    gy = np.linspace(0.0, max(0.0, float(field.height - 1)), 25)
    xx, yy = np.meshgrid(gx, gy)
    px, py = eval_bspline_points(xx, yy, field)
    rx, ry = invert_bspline_points(px, py, field)
    err = float(np.max(np.hypot(rx - xx, ry - yy)))
    stats["max_roundtrip_err"] = err
    if err > max_roundtrip_px:
        return False, "roundtrip_error_exceeded", stats
    return True, "ok", stats


def _diff_matrices(grid_x, grid_y):
    n = grid_x * grid_y
    r1, r2 = [], []
    for r in range(grid_y):
        for c in range(grid_x - 1):
            row = np.zeros(n)
            row[r * grid_x + c] = -1.0
            row[r * grid_x + c + 1] = 1.0
            r1.append(row)
    for r in range(grid_y - 1):
        for c in range(grid_x):
            row = np.zeros(n)
            row[r * grid_x + c] = -1.0
            row[(r + 1) * grid_x + c] = 1.0
            r1.append(row)
    for r in range(grid_y):
        for c in range(grid_x - 2):
            row = np.zeros(n)
            row[r * grid_x + c] = 1.0
            row[r * grid_x + c + 1] = -2.0
            row[r * grid_x + c + 2] = 1.0
            r2.append(row)
    for r in range(grid_y - 2):
        for c in range(grid_x):
            row = np.zeros(n)
            row[r * grid_x + c] = 1.0
            row[(r + 1) * grid_x + c] = -2.0
            row[(r + 2) * grid_x + c] = 1.0
            r2.append(row)
    d1 = np.asarray(r1) if r1 else np.zeros((0, n))
    d2 = np.asarray(r2) if r2 else np.zeros((0, n))
    return d1, d2


def fit_bspline_displacement_field(
    anchors,
    width,
    height,
    *,
    grid_x=6,
    grid_y=10,
    min_anchors=24,
    min_x_span_ratio=0.45,
    min_y_span_ratio=0.35,
    reg_d1=0.005,
    reg_d2=0.02,
    max_dx_ratio=0.06,
    max_dy_ratio=0.08,
):
    """Fit a regularized cubic B-spline displacement field to anchors."""
    arr = np.asarray(anchors, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 5:
        return None, {"ok": False, "reason": "insufficient_anchors", "count": 0}
    keep = np.all(np.isfinite(arr), axis=1) & (arr[:, 4] > 0.0)
    valid = arr[keep]
    count = int(valid.shape[0])
    if count < min_anchors:
        return None, {"ok": False, "reason": "insufficient_anchors", "count": count}
    x, y = valid[:, 0], valid[:, 1]
    xs = float(np.max(x) - np.min(x)) / float(max(1, width - 1))
    ys = float(np.max(y) - np.min(y)) / float(max(1, height - 1))
    if xs < min_x_span_ratio or ys < min_y_span_ratio:
        return None, {
            "ok": False,
            "reason": "insufficient_support",
            "count": count,
            "x_span_ratio": xs,
            "y_span_ratio": ys,
        }
    u = np.clip(x / max(1.0, float(width - 1)), 0.0, 1.0)
    v = np.clip(y / max(1.0, float(height - 1)), 0.0, 1.0)
    bx = bspline_basis_matrix(u, grid_x, 3)
    by = bspline_basis_matrix(v, grid_y, 3)
    design = (by[:, :, None] * bx[:, None, :]).reshape(count, grid_y * grid_x)
    wts = valid[:, 4]
    weighted = design * wts[:, None]
    d1, d2 = _diff_matrices(grid_x, grid_y)
    normal = weighted.T @ design
    norm_scale = max(1e-6, float(np.sum(wts)) / float(grid_y * grid_x))
    normal += norm_scale * (reg_d1 * (d1.T @ d1) + reg_d2 * (d2.T @ d2))
    normal += 1e-6 * norm_scale * np.eye(grid_y * grid_x)
    sol_dx = np.linalg.solve(normal, weighted.T @ valid[:, 2])
    sol_dy = np.linalg.solve(normal, weighted.T @ valid[:, 3])
    sol_dx = np.clip(sol_dx, -max_dx_ratio * width, max_dx_ratio * width)
    sol_dy = np.clip(sol_dy, -max_dy_ratio * height, max_dy_ratio * height)
    field = BSplineField(
        int(width), int(height), int(grid_x), int(grid_y), 3,
        sol_dx.reshape(grid_y, grid_x).tolist(),
        sol_dy.reshape(grid_y, grid_x).tolist(),
    )
    ok, reason, stats = validate_bspline_field(field)
    if not ok:
        return None, {"ok": False, "reason": reason, "stats": stats}
    px, py = eval_bspline_points(x, y, field)
    err2 = (px - x - valid[:, 2]) ** 2 + (py - y - valid[:, 3]) ** 2
    rms = float(np.sqrt(np.mean(err2)))
    wrms = float(np.sqrt(np.average(err2, weights=wts)))
    return field, {
        "ok": True,
        "reason": "ok",
        "rms_px": rms,
        "weighted_rms_px": wrms,
        "anchor_count": count,
        "stats": stats,
    }


def warp_rgb_bspline(image, field, fill_rgb, *, strip_rows=256):
    """Resample an RGB image with strip-based bilinear B-spline warping."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    if field.width != image.width or field.height != image.height:
        raise ValueError("field dimensions must match image dimensions")
    w, h = image.size
    src = np.asarray(image, dtype=np.uint8)
    out = np.empty((h, w, 3), dtype=np.uint8)
    fill = np.asarray(fill_rgb, dtype=np.uint8)
    step = max(1, int(strip_rows))
    for y0 in range(0, h, step):
        y1 = min(h, y0 + step)
        gy, gx = np.mgrid[y0:y1, 0:w]
        gxf = gx.astype(np.float64)
        gyf = gy.astype(np.float64)
        sx, sy = eval_bspline_points(gxf, gyf, field)
        valid = (sx >= 0.0) & (sx <= w - 1) & (sy >= 0.0) & (sy <= h - 1)
        x0 = np.clip(np.floor(sx).astype(np.int64), 0, w - 1)
        y0i = np.clip(np.floor(sy).astype(np.int64), 0, h - 1)
        x1 = np.clip(x0 + 1, 0, w - 1)
        y1i = np.clip(y0i + 1, 0, h - 1)
        wx = (sx - x0)[..., None]
        wy = (sy - y0i)[..., None]
        p00 = src[y0i, x0].astype(np.float64)
        p10 = src[y0i, x1].astype(np.float64)
        p01 = src[y1i, x0].astype(np.float64)
        p11 = src[y1i, x1].astype(np.float64)
        val = (
            p00 * (1.0 - wx) * (1.0 - wy)
            + p10 * wx * (1.0 - wy)
            + p01 * (1.0 - wx) * wy
            + p11 * wx * wy
        )
        block = np.clip(np.rint(val), 0, 255).astype(np.uint8)
        block[~valid] = fill
        out[y0:y1] = block
    return Image.fromarray(out, mode="RGB")


def densify_polyline(points, *, max_step_px=32.0, closed=False):
    """Densify a polyline so each segment is at most max_step_px long."""
    pts = [(int(p[0]), int(p[1])) for p in points]
    if len(pts) < 2:
        return pts
    pairs = list(zip(pts, pts[1:]))
    if closed:
        pairs.append((pts[-1], pts[0]))
    out = [pts[0]]
    max_step = max(1e-6, float(max_step_px))
    for a, b in pairs:
        dist = float(np.hypot(b[0] - a[0], b[1] - a[1]))
        steps = max(1, int(np.ceil(dist / max_step)))
        for k in range(1, steps + 1):
            t = k / steps
            nx = int(round(a[0] + (b[0] - a[0]) * t))
            ny = int(round(a[1] + (b[1] - a[1]) * t))
            if (nx, ny) != out[-1]:
                out.append((nx, ny))
    if closed and len(out) > 1 and out[-1] == out[0]:
        out.pop()
    return out
