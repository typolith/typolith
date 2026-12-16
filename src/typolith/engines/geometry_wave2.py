"""Wave-2 geometry helpers: text ridgelines, gutter compression, folio edges."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageFilter

from typolith.ir.models import TextLine

_MIN_DIM = 64
_MIN_BACKGROUND = 18.0


def _to_gray(image: Image.Image) -> Image.Image:
    return image if image.mode == "L" else image.convert("L")


def _background(gray: Image.Image) -> np.ndarray:
    """Fast paper background estimate via max filtering."""
    small = gray.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(2))
    return np.asarray(small.resize(gray.size, Image.BILINEAR), dtype=np.float64)


def _ink(gray: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    lum = np.asarray(gray, dtype=np.float64)
    bg = _background(gray)
    return np.maximum(0.0, bg - lum), lum


def _downscale(gray: Image.Image, max_dim: int) -> tuple[Image.Image, int, int]:
    w, h = gray.size
    scale = min(1.0, float(max_dim) / float(max(1, max(w, h))))
    sw = max(_MIN_DIM, int(round(w * scale)))
    sh = max(_MIN_DIM, int(round(h * scale)))
    return gray.resize((sw, sh), Image.BILINEAR), sw, sh


def _box_smooth_rows(arr: np.ndarray, width: int) -> np.ndarray:
    """Horizontal sliding-window mean, implemented with cumulative sums."""
    width = max(1, int(width))
    if width % 2 == 0:
        width += 1
    if width <= 1:
        return arr
    half = width // 2
    padded = np.pad(arr, ((0, 0), (half, half)), mode="edge")
    cum = np.cumsum(padded, axis=1)
    cum = np.concatenate((np.zeros((cum.shape[0], 1)), cum), axis=1)
    return (cum[:, width:] - cum[:, :-width]) / float(width)


def _station_peaks(prof, y_lo, y_hi, min_sep):
    """Local 1D peaks of a vertical ink profile with greedy NMS."""
    y_lo = max(2, int(y_lo))
    y_hi = min(int(prof.size) - 2, int(y_hi))
    if y_hi - y_lo < 3:
        return []
    seg = prof[y_lo:y_hi]
    p95 = float(np.percentile(seg, 95.0))
    thr = max(max(3.0, 0.15 * p95), max(2.0, 0.18 * float(seg.max())))
    cands = []
    for i in range(2, seg.size - 2):
        v = float(seg[i])
        if v < thr or v <= 0.0:
            continue
        if v < float(seg[i - 2:i + 3].max()):
            continue
        if v < float(seg[i - 1]) or v < float(seg[i + 1]):
            continue
        cands.append((v, i + y_lo))
    cands.sort(key=lambda c: (-c[0], c[1]))
    chosen: list[tuple[float, int]] = []
    for v, y in cands:
        if all(abs(y - yy) >= min_sep for _, yy in chosen):
            chosen.append((v, y))
    chosen.sort(key=lambda c: c[1])
    return chosen


def _ridge_tracks(peaks, n_st, step_max):
    """Track ridges left-to-right, tolerating up to one skipped station."""
    tracks: list[dict[str, Any]] = []
    finished: list[dict[str, Any]] = []
    for k in range(n_st):
        pk = peaks[k]
        taken: set[int] = set()
        alive: list[dict[str, Any]] = []
        for tr in tracks:
            gap = k - tr["last"]
            if gap > 2:
                finished.append(tr)
                continue
            if gap < 1:
                alive.append(tr)
                continue
            pred = tr["pts"][-1][1]
            if len(tr["pts"]) >= 2:
                (k1, y1, _), (k2, y2, _) = tr["pts"][-2], tr["pts"][-1]
                pred += (y2 - y1) / float(max(1, k2 - k1)) * gap
            limit = float(step_max) * gap
            best, best_cost = None, None
            for j, (v, y) in enumerate(pk):
                if j in taken:
                    continue
                d = abs(y - pred)
                if d > limit:
                    continue
                cost = d - 0.1 * min(v, 20.0)
                if best_cost is None or cost < best_cost:
                    best, best_cost = j, cost
            if best is None:
                alive.append(tr)
                continue
            taken.add(best)
            tr["pts"].append((k, pk[best][1], pk[best][0]))
            tr["last"] = k
            alive.append(tr)
        for j, (v, y) in enumerate(pk):
            if j not in taken:
                alive.append({"pts": [(k, y, v)], "last": k})
        tracks = alive
    return finished + tracks


def trace_text_ridges_path_b(
    image: Image.Image, *, max_dim: int = 720, min_ridges: int = 4
) -> dict[str, Any]:
    """Trace text ridgelines directly from a raw page image."""
    empty = {"ok": False, "ridges": [], "anchors": [], "max_curl_px": 0.0, "ridge_count": 0}
    ow, oh = image.size
    if ow < _MIN_DIM or oh < _MIN_DIM:
        return empty
    gray = _to_gray(image)
    small, sw, sh = _downscale(gray, max_dim)
    ink, _ = _ink(small)
    p98 = float(np.percentile(ink, 98.0))
    if p98 < _MIN_BACKGROUND:
        return empty
    ink = np.where(ink < max(10.0, 0.22 * p98), 0.0, ink)
    ink = _box_smooth_rows(ink, max(5, sw // 44))
    n_st = 14
    xs_st = np.linspace(0.08 * sw, 0.92 * sw, n_st)
    half_win = max(3, sw // 56) // 2
    min_sep = max(6, sh // 65)
    step_max = max(6, int(round(0.022 * sh)))
    peaks = []
    for xk in xs_st:
        c = int(round(xk))
        x0, x1 = max(0, c - half_win), min(sw, c + half_win + 1)
        prof = ink[:, x0:x1].mean(axis=1) if x1 > x0 else np.zeros(sh)
        peaks.append(_station_peaks(prof, 0.04 * sh, 0.96 * sh, min_sep))
    raw = []
    for tr in _ridge_tracks(peaks, n_st, step_max):
        pts = tr["pts"]
        if len(pts) < 5:
            continue
        xr = np.array([xs_st[p[0]] for p in pts], dtype=np.float64)
        yr = np.array([p[1] for p in pts], dtype=np.float64)
        cf = np.array([p[2] for p in pts], dtype=np.float64)
        if float(xr.max() - xr.min()) < 0.30 * sw:
            continue
        raw.append((xr, yr, cf))
    if not raw:
        return empty
    if len(raw) >= 4:
        slopes = np.array([np.polyfit(xr, yr, 1)[0] for xr, yr, _ in raw])
        med = float(np.median(slopes))
        mad = float(np.median(np.abs(slopes - med)))
        lim = max(0.04, 3.0 * mad)
        raw = [r for r, s in zip(raw, slopes) if abs(float(s) - med) <= lim]
    if len(raw) < max(1, int(min_ridges)):
        return empty
    sx_scale = float(ow) / float(sw)
    sy_scale = float(oh) / float(sh)
    conf_ref = max(1e-6, float(np.percentile(np.concatenate([c for _, _, c in raw]), 95.0)))
    ridges, curls, weights = [], [], []
    for xr, yr, cf in raw:
        xo, yo = xr * sx_scale, yr * sy_scale
        ridges.append([(float(a), float(b)) for a, b in zip(xo, yo)])
        if xo.size >= 2:
            slope, icept = np.polyfit(xo, yo, 1)
            resid = yo - (slope * xo + icept)
        else:
            resid = np.zeros_like(yo)
        curls.append(float(resid.max() - resid.min()))
        weights.append(float(np.clip(float(np.mean(cf)) / conf_ref, 0.5, 1.0)))
    max_curl = (
        float(np.percentile(curls, 85.0)) if len(curls) >= 4 else float(np.max(curls))
    )
    anchors = []
    for ridge, w in zip(ridges, weights):
        xs_r = np.array([p[0] for p in ridge])
        ys_r = np.array([p[1] for p in ridge])
        y_mid = float(np.median(ys_r))
        pts = list(zip(xs_r.tolist(), ys_r.tolist()))
        if len(pts) < 6:
            extra = [
                (0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]))
                for a, b in zip(pts, pts[1:])
            ]
            pts = sorted(pts + extra)
        for xv, yv in pts:
            anchors.append((float(xv), y_mid, 0.0, float(yv - y_mid), float(w)))
    return {
        "ok": True,
        "ridges": ridges,
        "anchors": anchors,
        "max_curl_px": round(float(max_curl), 2),
        "ridge_count": len(ridges),
    }


def eval_gutter_dx(
    xs: np.ndarray | Sequence[float],
    ys: np.ndarray | Sequence[float],
    gutter_info: dict[str, Any],
) -> np.ndarray:
    """Analytic horizontal gutter displacement dx(x)."""
    x_arr = np.asarray(xs, dtype=np.float64)
    out = np.zeros_like(x_arr)
    if not gutter_info or not gutter_info.get("detected"):
        return out
    side = str(gutter_info.get("side", "none"))
    if side not in ("left", "right"):
        return out
    w = float(max(1, int(gutter_info.get("width", 1))))
    ratio = float(np.clip(float(gutter_info.get("ratio", 1.0)), 0.72, 0.88))
    half_w = 0.5 * w
    amp = (1.0 - ratio) * half_w / 3.0
    if side == "left":
        t = np.clip(x_arr / half_w, 0.0, 1.0)
        return amp * ((1.0 - t) ** 3)
    t = np.clip((w - x_arr) / half_w, 0.0, 1.0)
    out = -amp * ((1.0 - t) ** 3)
    return out


def _run_stride(grad: np.ndarray) -> float:
    spikes = np.abs(grad)
    strides = []
    for r in range(spikes.shape[0]):
        row = spikes[r]
        idx = np.nonzero(row >= float(row.mean() + row.std()))[0]
        if idx.size < 3:
            continue
        keep = [int(idx[0])]
        for v in idx[1:]:
            if int(v) - keep[-1] > 1:
                keep.append(int(v))
        if len(keep) >= 3:
            strides.append(float(np.median(np.diff(keep))))
    return float(np.median(strides)) if strides else 0.0


def _zone_pitch(patch: np.ndarray, sw: int) -> float:
    """Horizontal stroke/character pitch from averaged autocorrelation."""
    if patch.size == 0 or patch.shape[0] < 3 or patch.shape[1] < 8:
        return 0.0
    rows = patch.mean(axis=1)
    if float(rows.mean()) <= 0.0:
        return 0.0
    active = rows >= 0.20 * float(rows.mean())
    sub = patch[active]
    if sub.shape[0] < 3:
        return 0.0
    grad = np.diff(sub, axis=1)
    n = grad.shape[1]
    if n < 8:
        return 0.0
    grad = grad - grad.mean(axis=1, keepdims=True)
    max_lag = int(min(n - 2, max(12, patch.shape[1] // 2)))
    if max_lag < 6:
        return 0.0
    spec = np.fft.rfft(grad, 2 * n, axis=1)
    corr = np.fft.irfft(spec * np.conj(spec), axis=1)[:, : max_lag + 1]
    den = corr[:, 0].copy()
    den[den <= 1e-12] = 1.0
    ac = (corr / den[:, None]).mean(axis=0)
    lo = max(3, sw // 180)
    hi = min(max_lag - 1, max(12, sw // 28))
    for tau in range(max(1, lo), hi + 1):
        if ac[tau] > ac[tau - 1] and ac[tau] >= ac[tau + 1] and ac[tau] >= 0.20:
            denom = float(ac[tau - 1] - 2.0 * ac[tau] + ac[tau + 1])
            off = 0.0
            if abs(denom) > 1e-9:
                off = 0.5 * float(ac[tau - 1] - ac[tau + 1]) / denom
            off = float(np.clip(off, -1.0, 1.0))
            return float(tau) + off
    return _run_stride(grad)


def estimate_gutter_compression(
    image: Image.Image,
    *,
    page: Page | None = None,
    ridges: Sequence[Sequence[tuple[float, float]]] | None = None,
) -> dict[str, Any]:
    """Detect inner-margin compression from horizontal stroke pitch ratios."""
    ow, oh = image.size
    result: dict[str, Any] = {
        "detected": False,
        "side": "none",
        "ratio": 1.0,
        "confidence": 0.0,
        "width": int(ow),
        "left_ratio": None,
        "right_ratio": None,
        "dx_anchors": [],
    }
    if ow < 120 or oh < 120:
        return result
    gray = _to_gray(image)
    small, sw, sh = _downscale(gray, 900)
    ink, _ = _ink(small)
    p98 = float(np.percentile(ink, 98.0))
    if p98 < 12.0:
        return result
    ink = np.where(ink < max(12.0, 0.24 * p98), 0.0, ink)
    bands = np.linspace(0.10 * sh, 0.90 * sh, 5)
    zones = {
        "left": (0.06, 0.28),
        "center": (0.36, 0.64),
        "right": (0.72, 0.94),
    }
    pitches = []
    for b in range(4):
        y0, y1 = int(round(bands[b])), int(round(bands[b + 1]))
        row = {}
        for name, (f0, f1) in zones.items():
            x0, x1 = int(round(f0 * sw)), int(round(f1 * sw))
            row[name] = _zone_pitch(ink[y0:y1, x0:x1], sw)
        pitches.append(row)
    left_ratios, right_ratios = [], []
    for row in pitches:
        centre = row["center"]
        if centre <= 0.0:
            continue
        if row["left"] > 0.0:
            left_ratios.append(row["left"] / centre)
        if row["right"] > 0.0:
            right_ratios.append(row["right"] / centre)
    best = None
    for side, cand, opp in (
        ("left", left_ratios, right_ratios),
        ("right", right_ratios, left_ratios),
    ):
        if len(cand) < 3 or len(opp) < 2:
            continue
        med = float(np.median(cand))
        agree = float(np.mean([float(r) <= 0.91 for r in cand]))
        opp_med = float(np.median(opp))
        if med > 0.86 or agree < 0.70 or (opp_med - med) < 0.08:
            continue
        score = opp_med - med
        if best is None or score > best[0]:
            best = (score, side, med, agree)
    result["left_ratio"] = float(np.median(left_ratios)) if left_ratios else None
    result["right_ratio"] = float(np.median(right_ratios)) if right_ratios else None
    if best is None:
        return result
    _, side, med, agree = best
    ratio = float(np.clip(med, 0.72, 0.88))
    conf = float(np.clip(0.5 * (0.92 - med) / 0.20 + 0.5 * agree, 0.0, 1.0))
    info = {"detected": True, "side": side, "ratio": ratio, "width": int(ow)}
    anchors = []
    for gy in np.linspace(0.12 * oh, 0.88 * oh, 5):
        for gx in np.linspace(0.06 * ow, 0.94 * ow, 7):
            d = float(eval_gutter_dx(np.array([gx]), np.array([gy]), info)[0])
            anchors.append((float(gx), float(gy), d, 0.0, 1.0))
    result.update(
        {
            "detected": True,
            "side": side,
            "ratio": ratio,
            "confidence": conf,
            "dx_anchors": anchors,
        }
    )
    return result


def _quad_trim(x: np.ndarray, y: np.ndarray) -> np.ndarray | None:
    if x.size < 6:
        return None
    coef = np.polyfit(x, y, 2)
    resid = y - np.polyval(coef, x)
    mad = float(np.median(np.abs(resid - np.median(resid))))
    keep = np.abs(resid - np.median(resid)) <= max(2.5, 2.5 * mad)
    if int(keep.sum()) >= 6:
        coef = np.polyfit(x[keep], y[keep], 2)
    return coef


def _quad_bow(coef: np.ndarray, x: np.ndarray) -> float:
    x0, x1 = float(x.min()), float(x.max())
    xm = 0.5 * (x0 + x1)
    bow = np.polyval(coef, xm) - 0.5 * (np.polyval(coef, x0) + np.polyval(coef, x1))
    return float(abs(bow))


def _edge_anchors(coef: np.ndarray, orig_w: int, count: int = 12):
    xs = np.linspace(0.10 * orig_w, 0.90 * orig_w, count)
    vals = np.polyval(coef, xs)
    base = float(np.median(vals))
    return [(float(x), base, 0.0, float(v - base), 0.35) for x, v in zip(xs, vals)]


def refine_curved_folio_edges(
    mask: np.ndarray, orig_w: int, orig_h: int
) -> dict[str, Any]:
    """Fit quadratic folio edges and emit anchors when the page is curved."""
    out = {"curved_edges": False, "top_bow_px": 0.0, "bot_bow_px": 0.0, "edge_anchors": []}
    m = np.asarray(mask)
    if m.ndim != 2 or m.size == 0:
        return out
    m = m.astype(bool)
    sh, sw = m.shape
    step = max(1, sw // 64)
    min_rows = max(8, int(0.20 * sh))
    xs, tops, bots = [], [], []
    for c in range(int(0.10 * sw), int(0.90 * sw) + 1, step):
        ys = np.nonzero(m[:, c])[0]
        if ys.size < min_rows:
            continue
        xs.append(float(c))
        tops.append(float(ys[0]))
        bots.append(float(ys[-1]))
    if len(xs) < 8:
        return out
    sx = float(orig_w) / float(sw)
    sy = float(orig_h) / float(sh)
    gx = np.asarray(xs) * sx
    if float(gx.max() - gx.min()) < 0.60 * float(orig_w):
        return out
    top = np.asarray(tops) * sy
    bot = np.asarray(bots) * sy
    ct = _quad_trim(gx, top)
    cb = _quad_trim(gx, bot)
    if ct is None or cb is None:
        return out
    top_bow = _quad_bow(ct, gx)
    bot_bow = _quad_bow(cb, gx)
    out["top_bow_px"] = float(top_bow)
    out["bot_bow_px"] = float(bot_bow)
    thresh = max(6.0, 0.005 * float(orig_h))
    if max(top_bow, bot_bow) < thresh:
        return out
    anchors = []
    if top_bow >= thresh:
        anchors.extend(_edge_anchors(ct, orig_w))
    if bot_bow >= thresh:
        anchors.extend(_edge_anchors(cb, orig_w))
    out["curved_edges"] = True
    out["edge_anchors"] = anchors
    return out


def _bbox(points) -> tuple[float, float, float, float] | None:
    if not points:
        return None
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
        return None
    return (
        float(arr[:, 0].min()),
        float(arr[:, 1].min()),
        float(arr[:, 0].max()),
        float(arr[:, 1].max()),
    )


def compute_neighbor_bounded_pad_x(
    line: TextLine,
    all_lines: Sequence[TextLine],
    image_w: int,
    *,
    min_pad_x: int = 6,
    height_ratio: float = 0.18,
    max_pad_x: int = 24,
    neighbor_gap_ratio: float = 0.40,
    separator_boxes: Sequence[tuple[int, int, int, int]] | None = None,
) -> tuple[int, int]:
    """Horizontal padding bounded by neighbouring lines, vertical separators, and image edges."""
    bb = _bbox(line.polygon or line.baseline)
    if bb is None:
        return (0, 0)
    x0, y0, x1, y1 = bb
    line_h = max(1.0, y1 - y0 + 1.0)
    base_pad = int(min(max_pad_x, max(min_pad_x, round(height_ratio * line_h))))
    pad_left = base_pad
    pad_right = base_pad
    for other in all_lines:
        if getattr(other, "id", None) == getattr(line, "id", None):
            continue
        ob = _bbox(other.polygon or other.baseline)
        if ob is None:
            continue
        ox0, oy0, ox1, oy1 = ob
        other_h = max(1.0, oy1 - oy0 + 1.0)
        v_ov = min(y1, oy1) - max(y0, oy0) + 1.0
        if v_ov < 0.25 * min(line_h, other_h):
            continue
        if ox1 <= x0:
            gap = x0 - ox1
            allowed = min(gap, 1) if gap <= 2 else max(
                2, int(math.floor(neighbor_gap_ratio * gap))
            )
            pad_left = min(pad_left, int(allowed))
        elif ox0 >= x1:
            gap = ox0 - x1
            allowed = min(gap, 1) if gap <= 2 else max(
                2, int(math.floor(neighbor_gap_ratio * gap))
            )
            pad_right = min(pad_right, int(allowed))
    if separator_boxes:
        for sx0, sy0, sx1, sy1 in separator_boxes:
            v_ov = min(y1, float(sy1)) - max(y0, float(sy0)) + 1.0
            if v_ov < 0.25 * line_h:
                continue
            if sx1 <= x0:
                pad_left = min(pad_left, max(0, int(x0 - sx1) - 2))
            elif sx0 >= x1:
                pad_right = min(pad_right, max(0, int(sx0 - x1) - 2))
    pad_left = min(pad_left, max(0, int(x0)))
    pad_right = min(pad_right, max(0, int(image_w - 1 - x1)))
    return (int(pad_left), int(pad_right))
