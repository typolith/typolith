from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from PIL import Image


def _uint8_lt_threshold(arr: np.ndarray, thr: float) -> np.ndarray:
    """Exact equivalent of ``arr < thr`` without promoting uint8 arrays to float64."""
    if arr.dtype != np.uint8:
        return arr < thr
    i_thr = int(math.ceil(thr))
    if i_thr <= 0:
        return np.zeros(arr.shape, dtype=bool)
    if i_thr >= 256:
        return np.ones(arr.shape, dtype=bool)
    return arr < np.uint8(i_thr)


def _fast_uint8_percentile(arr: np.ndarray, q: float) -> float:
    """Exact linear-interpolated percentile for uint8 arrays via 256-bin histogram."""
    if arr.dtype != np.uint8 or arr.size == 0:
        return float(np.percentile(arr, q))
    n = int(arr.size)
    if n == 1:
        return float(arr.flat[0])
    if arr.ndim == 2 and arr.flags.c_contiguous:
        counts: Sequence[int] = Image.fromarray(arr, mode="L").histogram()
    elif arr.ndim == 2:
        counts = Image.fromarray(np.ascontiguousarray(arr), mode="L").histogram()
    else:
        counts = np.bincount(np.ravel(arr), minlength=256).tolist()
    pos = (float(q) / 100.0) * float(n - 1)
    lo = int(np.floor(pos))
    hi = int(np.ceil(pos))
    target_lo = lo + 1
    target_hi = hi + 1
    acc = 0
    v_lo = 255
    v_hi = 255
    found_lo = False
    for val, c in enumerate(counts):
        acc += c
        if not found_lo and acc >= target_lo:
            v_lo = val
            found_lo = True
            if lo == hi:
                return float(v_lo)
        if acc >= target_hi:
            v_hi = val
            break
    if v_lo == v_hi:
        return float(v_lo)
    return float(v_lo) + (pos - float(lo)) * float(v_hi - v_lo)


def _longest_true_run(ok: np.ndarray) -> tuple[int, int]:
    """Return (start, end) of longest contiguous True run; earliest tie wins."""
    if not ok.any():
        return (0, 0)
    padded = np.empty(ok.size + 2, dtype=np.bool_)
    padded[0] = False
    padded[1:-1] = ok
    padded[-1] = False
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:])
    best_i = int(np.argmax(ends - starts))
    return (int(starts[best_i]), int(ends[best_i]))


def _bbox_from_points(pts: Any) -> tuple[int, int, int, int] | None:
    if not pts:
        return None
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    return int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))


def detect_virtual_column_gutters(
    page_gray: np.ndarray,
    p_base: np.ndarray,
    scale_x: float,
    scale_y: float,
    out_stride: int,
    existing_vert_seps_grid: Sequence[tuple[int, int, int, int]],
    paper_p88: float | None = None,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]], list[dict[str, float]]]:
    empty = (np.zeros_like(p_base, dtype=bool), [], [])
    if page_gray.ndim != 2:
        return empty
    orig_h, orig_w = page_gray.shape[:2]
    if orig_w < 400 or orig_h < 400:
        return empty
    gh, gw = p_base.shape[:2]
    for sx0, sy0, sx1, sy1 in existing_vert_seps_grid:
        mid = 0.5 * (sx0 + sx1)
        if 0.32 * gw <= mid <= 0.68 * gw and (sy1 - sy0 + 1) >= 0.35 * gh:
            return empty

    mask = p_base >= 0.35
    if not mask.any():
        return empty
    ys, xs = np.nonzero(mask)
    fx = out_stride / max(1e-6, scale_x)
    fy = out_stride / max(1e-6, scale_y)
    tx0 = int(round(float(xs.min()) * fx))
    tx1 = int(round(float(xs.max()) * fx))
    ty0 = int(round(float(ys.min()) * fy))
    ty1 = int(round(float(ys.max()) * fy))
    tx0, tx1 = max(0, tx0), min(orig_w, tx1)
    ty0, ty1 = max(0, ty0), min(orig_h, ty1)
    if tx1 - tx0 < 0.45 * orig_w or ty1 - ty0 < 0.30 * orig_h:
        return empty

    ds = 2 if max(orig_w, orig_h) > 1600 else 1
    gray = page_gray[::ds, ::ds] if ds == 2 else page_gray
    gx0, gx1 = tx0 // ds, max(tx0 // ds + 1, tx1 // ds)
    gy0, gy1 = ty0 // ds, max(ty0 // ds + 1, ty1 // ds)
    gx0, gx1 = max(0, gx0), min(gray.shape[1], gx1)
    gy0, gy1 = max(0, gy0), min(gray.shape[0], gy1)
    if gx1 - gx0 < 8 or gy1 - gy0 < 8:
        return empty
    gray_block = gray[gy0:gy1, gx0:gx1]
    p88 = _fast_uint8_percentile(page_gray, 88.0) if paper_p88 is None else float(paper_p88)
    block_bg = max(_fast_uint8_percentile(gray_block, 92.0), p88)
    dark = _uint8_lt_threshold(gray_block, min(205.0, block_bg * 0.80))

    block_w = float(gx1 - gx0)
    block_h = float(gy1 - gy0)
    w_strip = max(5, int(round(0.006 * orig_w / ds)))
    hw = max(1, w_strip // 2)
    cx_lo = gx0 + 0.38 * block_w
    cx_hi = gx0 + 0.62 * block_w
    cx_step = max(2, w_strip // 2)
    cxs = np.arange(cx_lo, cx_hi + 1e-6, cx_step)
    dxs = np.linspace(-0.015 * orig_w / ds, 0.015 * orig_w / ds, 11)
    y_mid = 0.5 * (gy0 + gy1)
    rows = np.arange(gy0, gy1)
    n_rows = rows.size
    if n_rows < 8 or cxs.size == 0:
        return empty
    rel_y = (rows - y_mid) / max(1.0, block_h)
    k = min(15, n_rows)
    kernel = np.ones(k, dtype=np.float64) / float(k)

    candidates: list[tuple[float, float, float, float, float, int, int]] = []
    dark_w = dark.shape[1]
    max_x_local = dark_w - 1
    strip_w = 2 * hw + 1
    frac_lut = np.arange(strip_w + 1, dtype=np.float64) / float(strip_w)
    clean_idxs = np.flatnonzero(frac_lut < 0.02)
    max_clean_count = int(clean_idxs[-1]) if clean_idxs.size > 0 else -1
    flank_outer = max(4 * w_strip, int(round(0.14 * block_w)))
    min_span_rows = 0.50 * block_h

    rel_abs_max = float(np.abs(rel_y).max())
    dx_abs_max = float(np.abs(dxs).max())
    min_xi = int(np.floor(float(cxs.min()) - dx_abs_max * rel_abs_max)) - 1 - gx0
    max_xi = int(np.ceil(float(cxs.max()) + dx_abs_max * rel_abs_max)) + 1 - gx0
    j_min = min_xi - hw
    j_max = max_xi + hw
    pad_l = max(0, -j_min)
    pad_r = max(0, j_max - max_x_local)
    if pad_l or pad_r:
        padded_dark = np.pad(dark, ((0, 0), (pad_l, pad_r)), mode="edge")
    else:
        padded_dark = dark
    p_cs = np.empty((n_rows, padded_dark.shape[1] + 1), dtype=np.int32)
    p_cs[:, 0] = 0
    np.cumsum(padded_dark, axis=1, dtype=np.int32, out=p_cs[:, 1:])

    span_x = max_xi - min_xi + 1
    a0 = j_min + pad_l
    strip_counts = p_cs[:, a0 + strip_w : a0 + strip_w + span_x] - p_cs[:, a0 : a0 + span_x]
    if strip_w <= 255:
        strip_counts = strip_counts.astype(np.uint8, copy=False)
    raw_cs = p_cs[:, pad_l : pad_l + dark_w + 1] - p_cs[:, pad_l : pad_l + 1]
    row_idx_1d = np.arange(n_rows)
    cx_round_i = np.rint(cxs).astype(np.int64) - gx0
    lh_bs = np.maximum(0, cx_round_i - w_strip)
    rh_as = np.minimum(dark_w, cx_round_i + w_strip)
    cxs_off = cxs - float(gx0 + min_xi)
    row_flat_col = (row_idx_1d * span_x)[:, None]
    strip_flat = strip_counts.ravel()
    min_clean_rows = 0.60 * float(n_rows)

    for dx in dxs:
        dx_f = float(dx)
        xi_off = np.rint(cxs_off + (dx_f * rel_y)[:, None]).astype(np.int64)
        sc_mat = strip_flat[row_flat_col + xi_off]
        if max_clean_count < 0:
            continue
        if max_clean_count == 0:
            clean_counts = (sc_mat == 0).sum(axis=0, dtype=np.int32)
        else:
            clean_counts = (sc_mat <= max_clean_count).sum(axis=0, dtype=np.int32)
        valid_js = np.flatnonzero(clean_counts >= min_clean_rows)
        if valid_js.size == 0:
            continue
        for j_np in valid_js:
            j = int(j_np)
            cx = float(cxs[j])
            lh_b = int(lh_bs[j])
            rh_a = int(rh_as[j])
            if lh_b <= 0 or rh_a >= dark_w:
                continue
            frac = frac_lut[sc_mat[:, j]]
            sm = np.convolve(frac, kernel, mode="same")
            s0, s1 = _longest_true_run(sm < 0.04)
            span_n = s1 - s0
            if span_n < min_span_rows:
                continue
            s_rows = row_idx_1d[s0:s1]
            s_xi = xi_off[s0:s1, j] + min_xi
            l_lo = np.clip(s_xi - flank_outer, 0, max_x_local)
            l_hi = np.clip(s_xi - w_strip - 1, 0, max_x_local) + 1
            if float((raw_cs[s_rows, l_hi] - raw_cs[s_rows, l_lo] > 0).sum()) / span_n < 0.25:
                continue
            r_lo = np.clip(s_xi + w_strip, 0, max_x_local)
            r_hi = np.clip(s_xi + flank_outer - 1, 0, max_x_local) + 1
            if float((raw_cs[s_rows, r_hi] - raw_cs[s_rows, r_lo] > 0).sum()) / span_n < 0.25:
                continue
            lh = float((raw_cs[s0:s1, lh_b] > 0).mean())
            rh = float((raw_cs[s0:s1, dark_w] - raw_cs[s0:s1, rh_a] > 0).mean())
            if lh < 0.28 or rh < 0.28:
                continue
            span_frac = float(span_n) / max(1.0, block_h)
            clean_full = float(clean_counts[j]) / float(n_rows)
            mean_frac = float(frac[s0:s1].mean())
            candidates.append((span_frac, clean_full, mean_frac, cx, dx_f, int(s0), int(s1)))
    if not candidates:
        return empty
    candidates.sort(key=lambda c: (c[3], c[4]))

    best_span = max(c[0] for c in candidates)
    span_tier = [c for c in candidates if c[0] >= best_span - 0.04]
    best_clean = max(c[1] for c in span_tier)
    clean_tier = [c for c in span_tier if c[1] >= best_clean - 0.03]
    best_mean = min(c[2] for c in clean_tier)
    valley_cands = [c for c in clean_tier if c[2] <= best_mean + 0.005]
    by_dx: dict[float, list[tuple[float, float, float, float, float, int, int]]] = {}
    for c in valley_cands:
        by_dx.setdefault(c[4], []).append(c)

    best_run: list[tuple[float, float, float, float, float, int, int]] | None = None
    best_run_score: tuple[int, float, float, float, float] | None = None
    for dx_val, group in by_dx.items():
        g_sorted = sorted(group, key=lambda c: c[3])
        runs: list[list[tuple[float, float, float, float, float, int, int]]] = []
        cur = [g_sorted[0]]
        for c in g_sorted[1:]:
            if c[3] - cur[-1][3] <= cx_step * 1.5:
                cur.append(c)
            else:
                runs.append(cur)
                cur = [c]
        runs.append(cur)
        for R in runs:
            run_len = len(R)
            run_mid_cx = 0.5 * (R[0][3] + R[-1][3])
            run_best_span = max(c[0] for c in R)
            run_min_mean = min(c[2] for c in R)
            score = (
                run_len,
                round(run_best_span, 3),
                -abs(dx_val),
                -round(run_min_mean, 4),
                -abs(run_mid_cx - (gx0 + 0.5 * block_w)),
            )
            if best_run_score is None or score > best_run_score:
                best_run_score = score
                best_run = R
    if best_run is None:
        return empty

    if len(best_run) % 2 == 1:
        mid = best_run[len(best_run) // 2]
        cx, dx, s0, s1 = mid[3], mid[4], mid[5], mid[6]
    else:
        a = best_run[len(best_run) // 2 - 1]
        b = best_run[len(best_run) // 2]
        cx = 0.5 * (a[3] + b[3])
        dx = a[4]
        s0, s1 = (
            (max(a[5], b[5]), min(a[6], b[6]))
            if min(a[6], b[6]) > max(a[5], b[5])
            else (a[5], a[6])
        )
    gy0_px = float(gy0 + s0) * ds
    gy1_px = float(gy0 + s1) * ds
    x_top = (cx + dx * ((gy0 + s0 - y_mid) / max(1.0, block_h))) * ds
    x_bot = (cx + dx * ((gy0 + s1 - y_mid) / max(1.0, block_h))) * ds

    v_barrier = np.zeros_like(p_base, dtype=bool)
    gy0_grid = max(0, min(gh - 1, int(round(gy0_px * scale_y / out_stride))))
    gy1_grid = max(gy0_grid, min(gh - 1, int(round(gy1_px * scale_y / out_stride))))
    gx_list: list[int] = []
    for gy in range(gy0_grid, gy1_grid + 1):
        t = (gy - gy0_grid) / max(1.0, float(gy1_grid - gy0_grid))
        x_orig = x_top + t * (x_bot - x_top)
        gx_row = max(0, min(gw - 1, int(round(x_orig * scale_x / out_stride))))
        v_barrier[gy, max(0, gx_row - 1) : min(gw, gx_row + 2)] = True
        gx_list.append(gx_row)
    gx_min = max(0, min(gx_list) - 1)
    gx_max = min(gw - 1, max(gx_list) + 1)
    v_seps_grid = [(gx_min, gy0_grid, gx_max, gy1_grid)]
    v_gutters_orig = [
        {
            "x_top": float(x_top),
            "y_top": float(gy0_px),
            "x_bot": float(x_bot),
            "y_bot": float(gy1_px),
            "half_w": 0.5 * float(w_strip * ds),
        }
    ]
    return v_barrier, v_seps_grid, v_gutters_orig


def detect_ink_vertical_rule_barrier(
    page_gray: np.ndarray,
    p_base: np.ndarray,
    scale_x: float,
    scale_y: float,
    out_stride: int,
    paper_p88: float | None = None,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]], list[dict[str, float]]]:
    empty = (np.zeros_like(p_base, dtype=bool), [], [])
    if page_gray.ndim != 2:
        return empty
    orig_h, orig_w = page_gray.shape[:2]
    if orig_w < 400 or orig_h < 400:
        return empty
    gh, gw = p_base.shape[:2]
    mask = p_base >= 0.35
    if not mask.any():
        return empty
    ys, xs = np.nonzero(mask)
    fx = out_stride / max(1e-6, scale_x)
    fy = out_stride / max(1e-6, scale_y)
    tx0 = int(round(float(xs.min()) * fx))
    tx1 = int(round(float(xs.max()) * fx))
    ty0 = int(round(float(ys.min()) * fy))
    ty1 = int(round(float(ys.max()) * fy))
    tx0, tx1 = max(0, tx0), min(orig_w, tx1)
    ty0, ty1 = max(0, ty0), min(orig_h, ty1)
    if tx1 - tx0 < 0.45 * orig_w or ty1 - ty0 < 0.30 * orig_h:
        return empty

    ds = 2 if max(orig_w, orig_h) > 1600 else 1
    gray = page_gray[::ds, ::ds] if ds == 2 else page_gray
    gx0, gx1 = tx0 // ds, max(tx0 // ds + 1, tx1 // ds)
    gy0, gy1 = ty0 // ds, max(ty0 // ds + 1, ty1 // ds)
    gx0, gx1 = max(0, gx0), min(gray.shape[1], gx1)
    gy0, gy1 = max(0, gy0), min(gray.shape[0], gy1)
    if gx1 - gx0 < 8 or gy1 - gy0 < 8:
        return empty
    gray_block = gray[gy0:gy1, gx0:gx1]
    p88 = _fast_uint8_percentile(page_gray, 88.0) if paper_p88 is None else float(paper_p88)
    block_bg = max(_fast_uint8_percentile(gray_block, 92.0), p88)
    dark = _uint8_lt_threshold(gray_block, min(200.0, block_bg * 0.78))

    block_w = float(gx1 - gx0)
    block_h = float(gy1 - gy0)
    n_rows = gy1 - gy0
    if n_rows < 8:
        return empty
    max_x_local = dark.shape[1] - 1
    y_mid = 0.5 * (gy0 + gy1)
    rows = np.arange(gy0, gy1)
    rel_y = (rows - y_mid) / max(1.0, block_h)
    row_idx = np.arange(n_rows)[:, None]
    wx0 = max(6, int(round(0.35 * block_w)))
    wx1 = min(dark.shape[1] - 6, int(round(0.65 * block_w)))
    if wx1 <= wx0:
        return empty
    cols = np.arange(wx0, wx1 + 1)
    dxs = np.linspace(-0.015 * orig_w / ds, 0.015 * orig_w / ds, 11)
    best_peak = -1.0
    best_col = 0
    best_dx = 0.0
    for dx in dxs:
        shift = np.rint(dx * rel_y).astype(np.int64)[:, None]
        col_means = dark[row_idx, np.clip(cols[None, :] + shift, 0, max_x_local)].mean(axis=0)
        idx = int(np.argmax(col_means))
        peak = float(col_means[idx])
        if peak > best_peak:
            best_peak = peak
            best_col = int(cols[idx])
            best_dx = float(dx)
    if best_peak < 0.55:
        return empty

    shift_best = np.rint(best_dx * rel_y).astype(np.int64)
    rx0 = rx1 = best_col
    while rx0 - 1 >= 0 and float(dark[np.arange(n_rows), np.clip(rx0 - 1 + shift_best, 0, max_x_local)].mean()) >= 0.35:
        rx0 -= 1
    while rx1 + 1 <= max_x_local and float(dark[np.arange(n_rows), np.clip(rx1 + 1 + shift_best, 0, max_x_local)].mean()) >= 0.35:
        rx1 += 1
    rule_w = rx1 - rx0 + 1
    if rule_w < 1 or rule_w > max(8, int(round(0.008 * orig_w / ds))):
        return empty

    rx_cols = np.arange(rx0, rx1 + 1)[None, :]
    rule_act = dark[row_idx, np.clip(rx_cols + shift_best[:, None], 0, max_x_local)].any(axis=1).astype(np.float64)
    k = min(15, n_rows)
    kernel = np.ones(k, dtype=np.float64) / float(k)
    sm = np.convolve(rule_act, kernel, mode="same")
    s0, s1 = _longest_true_run(sm >= 0.30)
    if s1 - s0 < 0.45 * block_h:
        return empty

    s_rows = np.arange(s0, s1)[:, None]
    s_shift = shift_best[s0:s1, None]
    flank_near = max(1, 2 // ds)
    flank_far = max(5, 10 // ds)
    left_cols = np.arange(max(0, rx0 - flank_far), max(0, rx0 - flank_near))
    right_cols = np.arange(min(dark.shape[1], rx1 + flank_near), min(dark.shape[1], rx1 + flank_far))
    for flank_cols in (left_cols, right_cols):
        if flank_cols.size == 0:
            continue
        if float(dark[s_rows, np.clip(flank_cols[None, :] + s_shift, 0, max_x_local)].mean()) > 0.18:
            return empty

    text_pad = max(4, 8 // ds)
    lh_a, lh_b = 0, max(0, rx0 - text_pad)
    rh_a, rh_b = min(dark.shape[1], rx1 + text_pad), dark.shape[1]
    if lh_b <= lh_a or rh_b <= rh_a:
        return empty
    if float(dark[s0:s1, lh_a:lh_b].any(axis=1).mean()) < 0.25:
        return empty
    if float(dark[s0:s1, rh_a:rh_b].any(axis=1).mean()) < 0.25:
        return empty

    cx = gx0 + 0.5 * float(rx0 + rx1)
    gy0_px = float(gy0 + s0) * ds
    gy1_px = float(gy0 + s1) * ds
    x_top = (cx + best_dx * ((gy0 + s0 - y_mid) / max(1.0, block_h))) * ds
    x_bot = (cx + best_dx * ((gy0 + s1 - y_mid) / max(1.0, block_h))) * ds

    r_barrier = np.zeros_like(p_base, dtype=bool)
    gy0_grid = max(0, min(gh - 1, int(round(gy0_px * scale_y / out_stride))))
    gy1_grid = max(gy0_grid, min(gh - 1, int(round(gy1_px * scale_y / out_stride))))
    gx_list: list[int] = []
    for gy in range(gy0_grid, gy1_grid + 1):
        t = (gy - gy0_grid) / max(1.0, float(gy1_grid - gy0_grid))
        x_orig = x_top + t * (x_bot - x_top)
        gx_row = max(0, min(gw - 1, int(round(x_orig * scale_x / out_stride))))
        r_barrier[gy, max(0, gx_row - 1) : min(gw, gx_row + 2)] = True
        gx_list.append(gx_row)
    gx_min = max(0, min(gx_list) - 1)
    gx_max = min(gw - 1, max(gx_list) + 1)
    r_seps_grid = [(gx_min, gy0_grid, gx_max, gy1_grid)]
    r_gutters_orig = [
        {
            "x_top": float(x_top),
            "y_top": float(gy0_px),
            "x_bot": float(x_bot),
            "y_bot": float(gy1_px),
            "half_w": 0.5 * float((rx1 - rx0 + 1) * ds),
            "is_ink_rule": 1.0,
        }
    ]
    return r_barrier, r_seps_grid, r_gutters_orig


def split_pre_lines_at_virtual_gutters(
    pre_lines: list[dict[str, Any]],
    gutters_orig: Sequence[dict[str, float]],
    page_gray: np.ndarray,
    orig_w: int,
    paper_p88: float | None = None,
) -> list[dict[str, Any]]:
    if not gutters_orig or not pre_lines or page_gray.ndim != 2:
        return pre_lines
    cached_p88: float | None = float(paper_p88) if paper_p88 is not None else None
    next_idx = max(int(pl["idx"]) for pl in pre_lines) + 1
    out: list[dict[str, Any]] = []
    for pl in pre_lines:
        it = pl.get("it") or {}
        if it.get("region_type") in ("ornament", "separator", "table"):
            out.append(pl)
            continue
        y_med = float(pl["y_med"])
        gutter = None
        for g in gutters_orig:
            if g["y_top"] <= y_med <= g["y_bot"]:
                gutter = g
                break
        if gutter is None:
            out.append(pl)
            continue
        gx = gutter["x_top"] + (gutter["x_bot"] - gutter["x_top"]) * (
            y_med - gutter["y_top"]
        ) / max(1.0, gutter["y_bot"] - gutter["y_top"])
        margin = max(16.0, 0.015 * orig_w)
        if not (pl["x0"] < gx - margin and pl["x1"] > gx + margin):
            out.append(pl)
            continue
        if float(gutter.get("is_ink_rule", 0.0)) > 0.5:
            cut_x = int(max(pl["x0"] + 12, min(pl["x1"] - 12, round(gx))))
        else:
            sx0 = max(pl["x0"] + 12, int(round(gx - 0.03 * orig_w)))
            sx1 = min(pl["x1"] - 12, int(round(gx + 0.03 * orig_w)))
            if sx1 <= sx0:
                out.append(pl)
                continue
            r_avg = float(np.mean(pl["roofs_sm"])) if pl["roofs_sm"] else 0.0
            d_avg = float(np.mean(pl["descs_sm"])) if pl["descs_sm"] else 0.0
            y_lo = max(0, int(y_med - r_avg))
            y_hi = min(page_gray.shape[0], int(y_med + d_avg) + 1)
            if y_hi <= y_lo:
                out.append(pl)
                continue
            band = page_gray[y_lo:y_hi, sx0 : sx1 + 1]
            if cached_p88 is None:
                cached_p88 = _fast_uint8_percentile(page_gray, 88.0)
            bg = cached_p88
            weights = np.maximum(0.0, bg - band.astype(np.float64)).sum(axis=0)
            if not np.any(weights > 0):
                weights = (band < bg * 0.80).sum(axis=0).astype(np.float64)
            cols = np.arange(sx0, sx1 + 1)
            min_w = float(weights.min())
            cand = cols[weights <= min_w + 1e-9]
            cut_x = int(cand[np.argmin(np.abs(cand - gx))])

        bl = list(pl["bl_orig"])
        roofs = list(pl["roofs_sm"])
        descs = list(pl["descs_sm"])
        if len(bl) != len(roofs) or len(bl) != len(descs) or len(bl) < 2:
            out.append(pl)
            continue

        def _interp(xq: float) -> tuple[float, float, float] | None:
            for i in range(len(bl) - 1):
                xa, ya = bl[i]
                xb, yb = bl[i + 1]
                if xa <= xq <= xb and xb > xa:
                    t = (xq - xa) / (xb - xa)
                    return (
                        ya + t * (yb - ya),
                        roofs[i] + t * (roofs[i + 1] - roofs[i]),
                        descs[i] + t * (descs[i + 1] - descs[i]),
                    )
            return None

        left_bl = [(x, y) for x, y in bl if x <= cut_x - 2]
        left_r = [r for (x, _), r in zip(bl, roofs) if x <= cut_x - 2]
        left_d = [d for (x, _), d in zip(bl, descs) if x <= cut_x - 2]
        right_bl = [(x, y) for x, y in bl if x >= cut_x + 2]
        right_r = [r for (x, _), r in zip(bl, roofs) if x >= cut_x + 2]
        right_d = [d for (x, _), d in zip(bl, descs) if x >= cut_x + 2]
        li = _interp(float(cut_x - 2))
        ri = _interp(float(cut_x + 2))
        if li is not None:
            left_bl.append((cut_x - 2, int(round(li[0]))))
            left_r.append(li[1])
            left_d.append(li[2])
        if ri is not None:
            right_bl = [(cut_x + 2, int(round(ri[0])))] + right_bl
            right_r = [ri[1]] + right_r
            right_d = [ri[2]] + right_d
        if len(left_bl) < 2 or len(right_bl) < 2:
            out.append(pl)
            continue
        lx0, lx1 = left_bl[0][0], left_bl[-1][0]
        rx0, rx1 = right_bl[0][0], right_bl[-1][0]
        if (lx1 - lx0) < 12 or (rx1 - rx0) < 12:
            out.append(pl)
            continue

        def _mk(idx: int, blp: list[tuple[int, int]], rp: list[float], dp: list[float]) -> dict[str, Any]:
            x0, x1 = blp[0][0], blp[-1][0]
            new_it = dict(it)
            if "x0" in new_it and "x1" in new_it:
                old_span = max(1, int(pl["x1"]) - int(pl["x0"]))
                new_it["x0"] = int(round(int(it["x0"]) + (x0 - int(pl["x0"])) * (int(it["x1"]) - int(it["x0"])) / old_span))
                new_it["x1"] = int(round(int(it["x0"]) + (x1 - int(pl["x0"])) * (int(it["x1"]) - int(it["x0"])) / old_span))
            return {
                "idx": idx,
                "it": new_it,
                "bl_orig": blp,
                "roofs_sm": rp,
                "descs_sm": dp,
                "x0": x0,
                "x1": x1,
                "y_med": float(np.mean([y for _, y in blp])),
            }

        out.append(_mk(int(pl["idx"]), left_bl, left_r, left_d))
        out.append(_mk(next_idx, right_bl, right_r, right_d))
        next_idx += 1
    return out


def detect_ink_vertical_rules(
    rgb_image: Image.Image,
    lines: Sequence[Any],
    paper_p88: float | None = None,
) -> list[tuple[int, int, int, int]]:
    gray = np.asarray(rgb_image.convert("L"), dtype=np.uint8)
    if gray.ndim != 2:
        return []
    orig_h, orig_w = gray.shape[:2]
    if orig_w < 400 or orig_h < 400 or len(lines) < 12:
        return []
    boxes: list[tuple[int, int, int, int]] = []
    for ln in lines:
        pts = getattr(ln, "polygon", None) or getattr(ln, "baseline", None)
        bb = _bbox_from_points(pts)
        if bb is not None:
            boxes.append(bb)
    if len(boxes) < 12:
        return []
    xs0 = np.array([b[0] for b in boxes], dtype=np.float64)
    xs1 = np.array([b[2] for b in boxes], dtype=np.float64)
    ys0 = np.array([b[1] for b in boxes], dtype=np.float64)
    ys1 = np.array([b[3] for b in boxes], dtype=np.float64)

    best_split = None
    best_score = -1
    for x_split in np.linspace(0.35 * orig_w, 0.65 * orig_w, 31):
        n_left = int((xs1 <= x_split + 0.02 * orig_w).sum())
        n_right = int((xs0 >= x_split - 0.02 * orig_w).sum())
        if n_left >= 5 and n_right >= 5:
            score = min(n_left, n_right)
            if score > best_score:
                best_score = score
                best_split = float(x_split)
    if best_split is None:
        return []
    sel = (xs1 <= best_split + 0.02 * orig_w) | (xs0 >= best_split - 0.02 * orig_w)
    y_top = int(max(0, ys0[sel].min()))
    y_bot = int(min(orig_h, ys1[sel].max()))
    if y_bot - y_top < 0.25 * orig_h:
        return []
    bg = _fast_uint8_percentile(gray, 88.0) if paper_p88 is None else float(paper_p88)
    ink_thr = min(200.0, bg * 0.78)
    n_rows = y_bot - y_top
    if n_rows < 8:
        return []
    wx0 = max(12, int(best_split - 0.06 * orig_w))
    wx1 = min(orig_w - 12, int(best_split + 0.06 * orig_w))
    if wx1 <= wx0:
        return []
    rows = np.arange(y_top, y_bot)
    row_idx = np.arange(n_rows)
    y_mid = 0.5 * (y_top + y_bot)
    span = max(1.0, float(y_bot - y_top))
    rel_y = (rows - y_mid) / span
    dxs = np.linspace(-0.015 * orig_w, 0.015 * orig_w, 11)
    max_shift_pad = int(math.ceil(0.015 * orig_w * float(np.abs(rel_y).max()))) + 2
    scan_x0 = max(0, wx0 - max_shift_pad)
    scan_x1 = min(orig_w, wx1 + max_shift_pad + 1)
    dark_scan = np.ascontiguousarray(_uint8_lt_threshold(gray[y_top:y_bot, scan_x0:scan_x1], ink_thr))
    scan_w = scan_x1 - scan_x0
    dark_cs = np.empty((n_rows + 1, scan_w), dtype=np.int32)
    dark_cs[0] = 0
    np.cumsum(dark_scan, axis=0, dtype=np.int32, out=dark_cs[1:])
    cols = np.arange(wx0, wx1 + 1, dtype=np.int64)
    n_cols = cols.size
    best_count = -1
    best_dx = 0.0
    best_x = 0
    for dx in dxs:
        dx_f = float(dx)
        f = dx_f * rel_y
        shift = np.round(f).astype(np.int64)
        half_rows = np.flatnonzero(np.mod(f, 1.0) == 0.5)
        col_sums = np.zeros(n_cols, dtype=np.int32)
        if half_rows.size == 0:
            if n_rows == 1:
                xi = np.clip(cols + int(shift[0]), 0, orig_w - 1) - scan_x0
                col_sums += dark_scan[0, xi]
            else:
                chg = np.flatnonzero(shift[1:] != shift[:-1]) + 1
                bounds = np.empty(chg.size + 2, dtype=np.int64)
                bounds[0] = 0
                bounds[1:-1] = chg
                bounds[-1] = n_rows
                for bi in range(bounds.size - 1):
                    r0 = int(bounds[bi])
                    r1 = int(bounds[bi + 1])
                    s = int(shift[r0])
                    c0 = wx0 + s - scan_x0
                    c1 = wx1 + s + 1 - scan_x0
                    if c0 >= 0 and c1 <= scan_w:
                        col_sums += dark_cs[r1, c0:c1] - dark_cs[r0, c0:c1]
                    else:
                        xi = np.clip(cols + s, 0, orig_w - 1) - scan_x0
                        col_sums += dark_cs[r1, xi] - dark_cs[r0, xi]
        else:
            half_mask = np.zeros(n_rows, dtype=np.bool_)
            half_mask[half_rows] = True
            non_half = ~half_mask
            if non_half.any():
                nh_rows = row_idx[non_half]
                nh_shift = shift[non_half]
                for s_val in np.unique(nh_shift):
                    s = int(s_val)
                    sub_r = nh_rows[nh_shift == s_val]
                    c0 = wx0 + s - scan_x0
                    c1 = wx1 + s + 1 - scan_x0
                    if c0 >= 0 and c1 <= scan_w:
                        col_sums += dark_scan[sub_r, c0:c1].sum(axis=0, dtype=np.int32)
                    else:
                        xi = np.clip(cols + s, 0, orig_w - 1) - scan_x0
                        col_sums += dark_scan[sub_r[:, None], xi[None, :]].sum(axis=0, dtype=np.int32)
            for hr in half_rows.tolist():
                xi = np.clip(np.round(cols + f[hr]).astype(np.int64), 0, orig_w - 1) - scan_x0
                col_sums += dark_scan[hr, xi]
        idx = int(np.argmax(col_sums))
        cnt = int(col_sums[idx])
        if cnt > best_count:
            best_count = cnt
            best_dx = dx_f
            best_x = int(cols[idx])
    best_peak = float(best_count) / float(n_rows)
    if best_peak < 0.55:
        return []
    max_rule_w = max(12, int(0.008 * orig_w))
    rx_pad = max_rule_w + max_shift_pad + 12
    rx_lo_win = max(0, best_x - rx_pad)
    rx_hi_win = min(orig_w, best_x + rx_pad + 1)
    dark_local = _uint8_lt_threshold(gray[y_top:y_bot, rx_lo_win:rx_hi_win], ink_thr)
    rx0 = rx1 = best_x
    while rx0 - 1 >= 0:
        xq = rx0 - 1 + best_dx * rel_y
        xqi = np.clip(np.round(xq).astype(int), 0, orig_w - 1)
        if int(xqi.min()) < rx_lo_win or int(xqi.max()) >= rx_hi_win:
            break
        if float(dark_local[row_idx, xqi - rx_lo_win].mean()) >= 0.35:
            rx0 -= 1
            if rx1 - rx0 + 1 > max_rule_w:
                return []
        else:
            break
    while rx1 + 1 < orig_w:
        xq = rx1 + 1 + best_dx * rel_y
        xqi = np.clip(np.round(xq).astype(int), 0, orig_w - 1)
        if int(xqi.min()) < rx_lo_win or int(xqi.max()) >= rx_hi_win:
            break
        if float(dark_local[row_idx, xqi - rx_lo_win].mean()) >= 0.35:
            rx1 += 1
            if rx1 - rx0 + 1 > max_rule_w:
                return []
        else:
            break
    rule_w = rx1 - rx0 + 1
    if rule_w < 1 or rule_w > max_rule_w:
        return []
    for a, b in ((max(0, rx0 - 10), max(0, rx0 - 2)), (min(orig_w, rx1 + 2), min(orig_w, rx1 + 10))):
        if b <= a:
            continue
        f_cols = np.arange(a, b)
        xq = f_cols[None, :] + best_dx * rel_y[:, None]
        xqi = np.clip(np.round(xq).astype(int), 0, orig_w - 1)
        if int(xqi.min()) >= rx_lo_win and int(xqi.max()) < rx_hi_win:
            if float(dark_local[row_idx[:, None], xqi - rx_lo_win].mean()) > 0.18:
                return []
        else:
            if float(_uint8_lt_threshold(gray[y_top:y_bot, :][row_idx[:, None], xqi], ink_thr).mean()) > 0.18:
                return []
    min_rx0 = int(min(rx0, rx0 + best_dx * ((y_top - y_mid) / span), rx0 + best_dx * ((y_bot - y_mid) / span)))
    max_rx1 = int(max(rx1, rx1 + best_dx * ((y_top - y_mid) / span), rx1 + best_dx * ((y_bot - y_mid) / span)))
    return [(max(0, min_rx0), y_top, min(orig_w, max_rx1), y_bot)]


def extract_vertical_separator_boxes(
    regions: Sequence[Any], page_w: int, page_h: int
) -> list[tuple[int, int, int, int]]:
    out: list[tuple[int, int, int, int]] = []
    for r in regions:
        if getattr(r, "region_type", "") != "separator":
            continue
        bb = _bbox_from_points(getattr(r, "polygon", None))
        if bb is None:
            continue
        x0, y0, x1, y1 = bb
        bw = x1 - x0
        bh = y1 - y0
        if bh > bw * 2.5 and bh >= 0.15 * page_h and bw <= 0.06 * page_w:
            out.append((x0, y0, x1, y1))
    return sorted(out)


def erase_vertical_separators(
    rgb_image: Image.Image,
    separator_boxes: Sequence[tuple[int, int, int, int]],
    *,
    margin_px: int = 2,
) -> Image.Image:
    if not separator_boxes:
        return rgb_image
    arr = np.array(rgb_image.convert("RGB"), dtype=np.uint8, copy=True)
    H, W = arr.shape[:2]
    modified = False
    for sx0, sy0, sx1, sy1 in separator_boxes:
        sx0, sx1 = max(0, min(W, sx0)), max(0, min(W, sx1))
        sy0, sy1 = max(0, min(H, sy0)), max(0, min(H, sy1))
        bh = sy1 - sy0
        bw = sx1 - sx0
        if bh <= bw * 2.5 or bw > 0.06 * W or bh < 16:
            continue
        for y0 in range(sy0, sy1, 128):
            y1 = min(sy1, y0 + 128)
            if y1 <= y0:
                continue
            wx0 = max(0, sx0 - 6)
            wx1 = min(W, sx1 + 6)
            if wx1 <= wx0:
                continue
            flank_parts = []
            la, lb = max(0, wx0 - 16), max(0, wx0 - 4)
            ra, rb = min(W, wx1 + 4), min(W, wx1 + 16)
            if lb > la:
                flank_parts.append(arr[y0:y1, la:lb].reshape(-1, 3))
            if rb > ra:
                flank_parts.append(arr[y0:y1, ra:rb].reshape(-1, 3))
            if flank_parts:
                flank_px = np.concatenate(flank_parts, axis=0)
            else:
                flank_px = arr[y0:y1, wx0:wx1].reshape(-1, 3)
            if flank_px.size == 0:
                continue
            paper_rgb = np.round(np.percentile(flank_px, 80.0, axis=0)).astype(np.uint8)
            paper_lum = 0.299 * float(paper_rgb[0]) + 0.587 * float(paper_rgb[1]) + 0.114 * float(paper_rgb[2])
            strip = arr[y0:y1, wx0:wx1].astype(np.float64)
            strip_gray = 0.299 * strip[:, :, 0] + 0.587 * strip[:, :, 1] + 0.114 * strip[:, :, 2]
            col_frac = (strip_gray < min(205.0, paper_lum * 0.80)).mean(axis=0)
            if col_frac.size == 0 or float(col_frac.max()) < 0.35:
                continue
            peak = int(np.argmax(col_frac))
            local_rx0 = local_rx1 = peak
            while local_rx0 - 1 >= 0 and col_frac[local_rx0 - 1] >= 0.35:
                local_rx0 -= 1
            while local_rx1 + 1 < col_frac.size and col_frac[local_rx1 + 1] >= 0.35:
                local_rx1 += 1
            rule_w = local_rx1 - local_rx0 + 1
            if rule_w > max(14, int(0.01 * W)):
                continue
            pad = min(14, rule_w + margin_px)
            ex0 = max(0, wx0 + local_rx0 - pad)
            ex1 = min(W, wx0 + local_rx1 + pad + 1)
            if ex1 <= ex0:
                continue
            arr[y0:y1, ex0:ex1] = paper_rgb
            modified = True
    if not modified:
        return rgb_image
    return Image.fromarray(arr, mode="RGB")


def filter_bleedthrough_ghost_lines(
    built_lines: list[dict[str, Any]],
    page_gray: np.ndarray,
    *,
    min_contrast_ratio: float = 0.35,
    max_ghost_abs_contrast: float = 55.0,
) -> list[dict[str, Any]]:
    if len(built_lines) < 8 or page_gray.ndim != 2:
        return built_lines
    H, W = page_gray.shape[:2]
    contrasts: list[float | None] = []
    for ln in built_lines:
        bb = _bbox_from_points(ln.get("polygon") or ln.get("baseline"))
        if bb is None:
            contrasts.append(None)
            continue
        x0, y0, x1, y1 = bb
        x0, x1 = max(0, min(W, x0)), max(0, min(W, x1))
        y0, y1 = max(0, min(H, y0)), max(0, min(H, y1))
        if x1 <= x0 or y1 <= y0:
            contrasts.append(None)
            continue
        raw_patch = page_gray[y0:y1, x0:x1]
        local_bg = _fast_uint8_percentile(raw_patch, 85.0)
        patch = raw_patch.astype(np.float64)
        contrasts.append(float(np.percentile(np.maximum(0.0, local_bg - patch), 97.5)))
    valid = [c for c in contrasts if c is not None]
    if not valid:
        return built_lines
    page_med = float(np.median(valid))
    if page_med < 45.0:
        return built_lines
    kept: list[dict[str, Any]] = []
    for ln, c in zip(built_lines, contrasts):
        if c is None:
            kept.append(ln)
            continue
        if (
            c < min_contrast_ratio * page_med
            and c < max_ghost_abs_contrast
            and float(ln.get("rubric_ratio", 0.0)) < 0.20
            and str(ln.get("region_type", "")) not in ("drop-capital", "page-number")
        ):
            continue
        kept.append(ln)
    return kept
