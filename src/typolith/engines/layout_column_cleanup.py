from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from PIL import Image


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
    block_bg = max(float(np.percentile(gray_block, 92.0)), float(np.percentile(page_gray, 88.0)))
    dark = gray_block < min(205.0, block_bg * 0.80)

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
    if n_rows < 8:
        return empty
    rel_y = (rows - y_mid) / max(1.0, block_h)
    row_idx = np.arange(n_rows)[:, None]
    offsets = np.arange(-hw, hw + 1)[None, :]
    k = min(15, n_rows)
    kernel = np.ones(k, dtype=np.float64) / float(k)

    candidates: list[tuple[float, float, float, float, float, int, int]] = []
    max_x_local = dark.shape[1] - 1
    for cx in cxs:
        for dx in dxs:
            xc = cx + dx * rel_y
            xi_local = np.rint(xc).astype(np.int64) - gx0
            strip_x = np.clip(xi_local[:, None] + offsets, 0, max_x_local)
            frac = dark[row_idx, strip_x].mean(axis=1)
            if float((frac < 0.02).mean()) < 0.60:
                continue
            sm = np.convolve(frac, kernel, mode="same")
            ok = sm < 0.04
            best_span = (0, 0)
            start = -1
            for i in range(n_rows):
                if ok[i]:
                    if start < 0:
                        start = i
                elif start >= 0:
                    if i - start > best_span[1] - best_span[0]:
                        best_span = (start, i)
                    start = -1
            if start >= 0 and n_rows - start > best_span[1] - best_span[0]:
                best_span = (start, n_rows)
            s0, s1 = best_span
            if s1 - s0 < 0.50 * block_h:
                continue
            s_rows = np.arange(s0, s1)[:, None]
            s_xi = xi_local[s0:s1, None]
            flank_outer = max(4 * w_strip, int(round(0.14 * block_w)))
            left_band = dark[s_rows, np.clip(s_xi + np.arange(-flank_outer, -w_strip)[None, :], 0, max_x_local)]
            right_band = dark[s_rows, np.clip(s_xi + np.arange(w_strip, flank_outer)[None, :], 0, max_x_local)]
            span_n = max(1, s1 - s0)
            if float(left_band.any(axis=1).sum()) / span_n < 0.25 or float(right_band.any(axis=1).sum()) / span_n < 0.25:
                continue
            lh_a, lh_b = 0, max(0, int(round(cx)) - w_strip - gx0)
            rh_a, rh_b = min(dark.shape[1], int(round(cx)) + w_strip - gx0), dark.shape[1]
            if lh_b <= lh_a or rh_b <= rh_a:
                continue
            lh = float(dark[s0:s1, lh_a:lh_b].any(axis=1).mean())
            rh = float(dark[s0:s1, rh_a:rh_b].any(axis=1).mean())
            if lh < 0.28 or rh < 0.28:
                continue
            span_frac = float(s1 - s0) / max(1.0, block_h)
            clean_full = float((frac < 0.02).mean())
            mean_frac = float(frac[s0:s1].mean())
            candidates.append((span_frac, clean_full, mean_frac, float(cx), float(dx), int(s0), int(s1)))
    if not candidates:
        return empty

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
    block_bg = max(float(np.percentile(gray_block, 92.0)), float(np.percentile(page_gray, 88.0)))
    dark = gray_block < min(200.0, block_bg * 0.78)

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
    ok = sm >= 0.30
    s0 = s1 = 0
    start = -1
    for i in range(n_rows):
        if ok[i]:
            if start < 0:
                start = i
        elif start >= 0:
            if i - start > s1 - s0:
                s0, s1 = start, i
            start = -1
    if start >= 0 and n_rows - start > s1 - s0:
        s0, s1 = start, n_rows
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
) -> list[dict[str, Any]]:
    if not gutters_orig or not pre_lines or page_gray.ndim != 2:
        return pre_lines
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
            bg = float(np.percentile(page_gray, 88.0))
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


def detect_ink_vertical_rules(rgb_image: Image.Image, lines: Sequence[Any]) -> list[tuple[int, int, int, int]]:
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
    bg = float(np.percentile(gray, 88.0))
    ink_thr = min(200.0, bg * 0.78)
    dark = gray[y_top:y_bot, :] < ink_thr
    n_rows = dark.shape[0]
    if n_rows < 8:
        return []
    wx0 = max(12, int(best_split - 0.06 * orig_w))
    wx1 = min(orig_w - 12, int(best_split + 0.06 * orig_w))
    if wx1 <= wx0:
        return []
    rows = np.arange(y_top, y_bot)
    y_mid = 0.5 * (y_top + y_bot)
    span = max(1.0, float(y_bot - y_top))
    best_peak = -1.0
    best_dx = 0.0
    best_x = 0
    for dx in np.linspace(-0.015 * orig_w, 0.015 * orig_w, 11):
        for x in range(wx0, wx1 + 1):
            xc = x + dx * ((rows - y_mid) / span)
            xi = np.clip(np.round(xc).astype(int), 0, orig_w - 1)
            frac = float(dark[np.arange(n_rows), xi].mean())
            if frac > best_peak:
                best_peak = frac
                best_dx = float(dx)
                best_x = x
    if best_peak < 0.55:
        return []
    xc = best_x + best_dx * ((rows - y_mid) / span)
    xi = np.clip(np.round(xc).astype(int), 0, orig_w - 1)
    col_frac = dark[np.arange(n_rows), xi]
    rx0 = rx1 = best_x
    while rx0 - 1 >= 0:
        xq = rx0 - 1 + best_dx * ((rows - y_mid) / span)
        xqi = np.clip(np.round(xq).astype(int), 0, orig_w - 1)
        if float(dark[np.arange(n_rows), xqi].mean()) >= 0.35:
            rx0 -= 1
        else:
            break
    while rx1 + 1 < orig_w:
        xq = rx1 + 1 + best_dx * ((rows - y_mid) / span)
        xqi = np.clip(np.round(xq).astype(int), 0, orig_w - 1)
        if float(dark[np.arange(n_rows), xqi].mean()) >= 0.35:
            rx1 += 1
        else:
            break
    rule_w = rx1 - rx0 + 1
    if rule_w < 1 or rule_w > max(12, int(0.008 * orig_w)):
        return []
    for a, b in ((max(0, rx0 - 10), max(0, rx0 - 2)), (min(orig_w, rx1 + 2), min(orig_w, rx1 + 10))):
        if b <= a:
            continue
        cols = np.arange(a, b)
        xq = cols[None, :] + best_dx * ((rows[:, None] - y_mid) / span)
        xqi = np.clip(np.round(xq).astype(int), 0, orig_w - 1)
        if float(dark[np.arange(n_rows)[:, None], xqi].mean()) > 0.18:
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
        patch = page_gray[y0:y1, x0:x1].astype(np.float64)
        local_bg = float(np.percentile(patch, 85.0))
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
