from __future__ import annotations

import time
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

import typolith.engines.layout_onnx as layout_onnx
from typolith.engines.layout_column_cleanup import (
    _bbox_from_points,
    _fast_uint8_percentile,
    detect_ink_vertical_rule_barrier,
    detect_ink_vertical_rules,
    detect_virtual_column_gutters,
    split_pre_lines_at_virtual_gutters,
)
from typolith.engines.layout_onnx import (
    _connected_components_2d_python,
    connected_components_2d,
    vectorize_layout,
)


def _ref_detect_virtual_column_gutters(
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

    best_span_f = max(c[0] for c in candidates)
    span_tier = [c for c in candidates if c[0] >= best_span_f - 0.04]
    best_clean = max(c[1] for c in span_tier)
    clean_tier = [c for c in span_tier if c[1] >= best_clean - 0.03]
    best_mean = min(c[2] for c in clean_tier)
    valley_cands = [c for c in clean_tier if c[2] <= best_mean + 0.005]
    by_dx: dict[float, list[tuple[float, float, float, float, float, int, int]]] = {}
    for c in valley_cands:
        by_dx.setdefault(c[4], []).append(c)

    best_run = None
    best_run_score = None
    for dx_val, group in by_dx.items():
        g_sorted = sorted(group, key=lambda c: c[3])
        runs = []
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


def _ref_detect_ink_vertical_rules(
    rgb_image: Image.Image, lines: Sequence[Any]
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


def _canonical_partition(labels: np.ndarray) -> np.ndarray:
    """Remap positive labels in first-seen raster order for order-independent equality."""
    flat = labels.ravel()
    out = np.zeros_like(flat, dtype=np.int32)
    mapping: dict[int, int] = {}
    nxt = 1
    for idx in np.flatnonzero(flat):
        lbl = int(flat[idx])
        c = mapping.get(lbl)
        if c is None:
            c = nxt
            mapping[lbl] = c
            nxt += 1
        out[idx] = c
    return out.reshape(labels.shape)


def _make_synthetic_page(
    w: int,
    h: int,
    *,
    two_col: bool,
    with_rule: bool = False,
    dx: float = 0.0,
    gutter_w: int = 44,
    cx_frac: float = 0.5,
    noise_sigma: float = 0.0,
    margin_noise: bool = False,
    seed: int = 0,
    out_stride: int = 4,
) -> tuple[np.ndarray, np.ndarray, list[SimpleNamespace]]:
    rng = np.random.default_rng(seed)
    page = np.full((h, w), 240, dtype=np.uint8)
    if noise_sigma > 0:
        page = np.clip(page.astype(np.float32) + rng.normal(0.0, noise_sigma, size=page.shape), 0, 255).astype(
            np.uint8
        )
    if margin_noise:
        page[:, : max(4, w // 40)] = rng.integers(30, 180, size=(h, max(4, w // 40)), dtype=np.uint8)
        page[:, -max(4, w // 40) :] = rng.integers(30, 180, size=(h, max(4, w // 40)), dtype=np.uint8)
        page[: max(4, h // 50), :] = rng.integers(30, 180, size=(max(4, h // 50), w), dtype=np.uint8)

    gh = h // out_stride
    gw = w // out_stride
    p_base = np.zeros((gh, gw), dtype=np.float32)
    cx = w * cx_frac
    y_mid = h / 2.0
    margin_x = int(0.08 * w)
    y_start = int(0.09 * h)
    y_end = int(0.91 * h)
    step = max(24, int(0.025 * h))
    ink_h = max(8, step // 2)
    lines: list[SimpleNamespace] = []

    for y in range(y_start, y_end, step):
        gy0 = y // out_stride
        gy1 = min(gh, (y + max(4, ink_h // 2)) // out_stride + 1)
        if not two_col:
            page[y : y + ink_h, margin_x : w - margin_x] = 35
            p_base[gy0:gy1, margin_x // out_stride : (w - margin_x) // out_stride] = 0.9
            lines.append(
                SimpleNamespace(
                    polygon=[
                        (margin_x, y),
                        (w - margin_x, y),
                        (w - margin_x, y + ink_h),
                        (margin_x, y + ink_h),
                    ]
                )
            )
        else:
            gx = cx + dx * ((y - y_mid) / h)
            g0 = int(round(gx - gutter_w / 2.0))
            g1 = int(round(gx + gutter_w / 2.0))
            if margin_x < g0:
                page[y : y + ink_h, margin_x:g0] = 35
                p_base[gy0:gy1, margin_x // out_stride : max(margin_x // out_stride + 1, g0 // out_stride)] = 0.9
                lines.append(
                    SimpleNamespace(polygon=[(margin_x, y), (g0, y), (g0, y + ink_h), (margin_x, y + ink_h)])
                )
            if g1 < w - margin_x:
                page[y : y + ink_h, g1 : w - margin_x] = 35
                p_base[gy0:gy1, g1 // out_stride : (w - margin_x) // out_stride] = 0.9
                lines.append(
                    SimpleNamespace(
                        polygon=[(g1, y), (w - margin_x, y), (w - margin_x, y + ink_h), (g1, y + ink_h)]
                    )
                )

    if with_rule and two_col:
        rule_half = max(1, int(round(w * 0.0012)))
        for y in range(y_start - 10, min(h, y_end + 10)):
            rx = int(round(cx + dx * ((y - y_mid) / h)))
            page[y, max(0, rx - rule_half) : min(w, rx + rule_half + 1)] = 25

    return page, p_base, lines


def test_fast_uint8_percentile_exact_equivalence() -> None:
    rng = np.random.default_rng(42)
    cases: list[np.ndarray] = [
        np.array([42], dtype=np.uint8),
        np.array([10, 20], dtype=np.uint8),
        np.array([5, 5, 5, 5], dtype=np.uint8),
        np.arange(256, dtype=np.uint8),
        rng.integers(0, 256, size=(137, 251), dtype=np.uint8),
        rng.integers(0, 256, size=(1000, 800), dtype=np.uint8)[::2, ::2],  # non-contiguous
        rng.normal(200.0, 25.0, size=(50, 50)).astype(np.float32),  # non-uint8 fallback
        np.array([], dtype=np.uint8),
    ]
    for arr in cases:
        if arr.size == 0:
            continue
        for q in (0.0, 5.0, 25.0, 50.0, 80.0, 85.0, 88.0, 92.0, 97.5, 100.0):
            got = _fast_uint8_percentile(arr, q)
            ref = float(np.percentile(arr, q))
            assert got == pytest.approx(ref, abs=1e-12), f"mismatch for shape={arr.shape}, dtype={arr.dtype}, q={q}"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"w": 2400, "h": 3200, "two_col": False},
        {"w": 2400, "h": 3200, "two_col": True, "dx": 0.0, "gutter_w": 56},
        {"w": 2400, "h": 3200, "two_col": True, "dx": 22.0, "gutter_w": 56},
        {"w": 2400, "h": 3200, "two_col": True, "dx": -18.0, "gutter_w": 72, "cx_frac": 0.46},
        {"w": 2400, "h": 3200, "two_col": True, "dx": 10.0, "gutter_w": 56, "noise_sigma": 6.0, "margin_noise": True},
        {"w": 2400, "h": 3200, "two_col": True, "with_rule": True, "dx": 0.0, "gutter_w": 52},
        {"w": 1000, "h": 1200, "two_col": True, "dx": 14.0, "gutter_w": 28},
        {"w": 1000, "h": 1200, "two_col": True, "dx": 0.0, "gutter_w": 28},
        {"w": 400, "h": 400, "two_col": True, "dx": 0.0, "gutter_w": 24},
        {"w": 300, "h": 300, "two_col": True, "dx": 0.0, "gutter_w": 20},
    ],
)
def test_detect_virtual_column_gutters_equivalence(kwargs: dict[str, Any]) -> None:
    page, p_base, _ = _make_synthetic_page(**kwargs)
    ref_bar, ref_seps, ref_gutters = _ref_detect_virtual_column_gutters(page, p_base, 1.0, 1.0, 4, [])
    opt_bar, opt_seps, opt_gutters = detect_virtual_column_gutters(page, p_base, 1.0, 1.0, 4, [])
    assert np.array_equal(opt_bar, ref_bar)
    assert opt_seps == ref_seps
    assert opt_gutters == ref_gutters

    p88 = _fast_uint8_percentile(page, 88.0)
    opt_bar2, opt_seps2, opt_gutters2 = detect_virtual_column_gutters(
        page, p_base, 1.0, 1.0, 4, [], paper_p88=p88
    )
    assert np.array_equal(opt_bar2, ref_bar)
    assert opt_seps2 == ref_seps
    assert opt_gutters2 == ref_gutters


def test_detect_virtual_column_gutters_blank_and_touching_ink() -> None:
    blank = np.full((2400, 1800), 245, dtype=np.uint8)
    p_base_empty = np.zeros((600, 450), dtype=np.float32)
    assert detect_virtual_column_gutters(blank, p_base_empty, 1.0, 1.0, 4, [])[1] == []

    # Touching ink across gutter intermittently
    page, p_base, _ = _make_synthetic_page(w=1200, h=1600, two_col=True, dx=8.0, gutter_w=32, seed=7)
    for y in range(300, 1300, 200):
        page[y : y + 4, 580:620] = 30
    ref_bar, ref_seps, ref_gutters = _ref_detect_virtual_column_gutters(page, p_base, 1.0, 1.0, 4, [])
    opt_bar, opt_seps, opt_gutters = detect_virtual_column_gutters(page, p_base, 1.0, 1.0, 4, [])
    assert np.array_equal(opt_bar, ref_bar)
    assert opt_seps == ref_seps
    assert opt_gutters == ref_gutters


@pytest.mark.parametrize(
    "kwargs",
    [
        {"w": 2400, "h": 3200, "two_col": False},
        {"w": 2400, "h": 3200, "two_col": True, "with_rule": False, "dx": 0.0, "gutter_w": 56},
        {"w": 2400, "h": 3200, "two_col": True, "with_rule": True, "dx": 0.0, "gutter_w": 56},
        {"w": 2400, "h": 3200, "two_col": True, "with_rule": True, "dx": 18.0, "gutter_w": 56},
        {"w": 2400, "h": 3200, "two_col": True, "with_rule": True, "dx": -15.0, "gutter_w": 56, "noise_sigma": 5.0},
        {"w": 1000, "h": 1200, "two_col": True, "with_rule": True, "dx": 0.0, "gutter_w": 28},
        {"w": 1000, "h": 1200, "two_col": True, "with_rule": True, "dx": 8.0, "gutter_w": 28},
        {"w": 1000, "h": 1200, "two_col": True, "with_rule": True, "dx": 15.0, "gutter_w": 28},
    ],
)
def test_detect_ink_vertical_rules_equivalence(kwargs: dict[str, Any]) -> None:
    page, _, lines = _make_synthetic_page(**kwargs)
    rgb = Image.fromarray(np.stack([page] * 3, axis=-1), mode="RGB")
    ref = _ref_detect_ink_vertical_rules(rgb, lines)
    opt = detect_ink_vertical_rules(rgb, lines)
    assert opt == ref

    p88 = _fast_uint8_percentile(page, 88.0)
    opt2 = detect_ink_vertical_rules(rgb, lines, paper_p88=p88)
    assert opt2 == ref


def test_detect_ink_vertical_rules_exact_half_integer_rounding() -> None:
    # Force dx * rel_y to hit exact .5 values across odd and even x coordinates.
    w, h = 1000, 1200
    page = np.full((h, w), 242, dtype=np.uint8)
    lines: list[SimpleNamespace] = []
    y_top, y_bot = 100, 1100
    span = float(y_bot - y_top)
    y_mid = 0.5 * (y_top + y_bot)
    dx = 15.0  # 0.015 * 1000
    base_x = 501  # odd integer
    for y in range(y_top, y_bot):
        rx = int(round(base_x + dx * ((y - y_mid) / span)))
        page[y, rx - 1 : rx + 2] = 25
    for y in range(y_top, y_bot, 60):
        page[y : y + 10, 80:460] = 35
        page[y : y + 10, 540:920] = 35
        lines.append(SimpleNamespace(polygon=[(80, y), (460, y), (460, y + 10), (80, y + 10)]))
        lines.append(SimpleNamespace(polygon=[(540, y), (920, y), (920, y + 10), (540, y + 10)]))
    rgb = Image.fromarray(np.stack([page] * 3, axis=-1), mode="RGB")
    assert detect_ink_vertical_rules(rgb, lines) == _ref_detect_ink_vertical_rules(rgb, lines)


def test_connected_components_2d_equivalence_and_cv2_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(123)
    masks: list[np.ndarray] = [
        np.zeros((16, 20), dtype=bool),
        np.zeros((0, 0), dtype=bool),
        np.array([[1]], dtype=bool),
        np.array([[1, 0, 1], [0, 1, 0], [1, 0, 1]], dtype=bool),  # 8-connected diagonal
        np.array(
            [
                [1, 0, 0, 0, 1],
                [1, 0, 1, 0, 1],
                [1, 1, 1, 1, 1],
            ],
            dtype=bool,
        ),  # U-shape
        rng.random((256, 256)) > 0.72,
        np.array([[256, 0, 2], [0, 0, 0]], dtype=np.int32),  # 256 must stay nonzero
    ]

    for m in masks:
        ref_lbl, ref_n = _connected_components_2d_python(m)
        got_lbl, got_n = connected_components_2d(m)
        assert got_n == ref_n
        assert got_lbl.dtype == np.int32
        assert got_lbl.shape == m.shape
        assert np.array_equal(_canonical_partition(got_lbl), _canonical_partition(ref_lbl))

    # Verify OpenCV dispatch contract even if cv2 is absent in local venv.
    calls: list[tuple[np.ndarray, int, int]] = []

    class _FakeCv2:
        CV_32S = 4

        @staticmethod
        def connectedComponents(image: np.ndarray, connectivity: int = 8, ltype: int = 4) -> tuple[int, np.ndarray]:
            calls.append((image.copy(), connectivity, ltype))
            labels, n_cc = _connected_components_2d_python(image != 0)
            return n_cc + 1, labels

    monkeypatch.setattr(layout_onnx, "_cv2", _FakeCv2)
    sample = np.array([[256, 0, 1], [0, 1, 0]], dtype=np.int32)
    lbl, n_cc = connected_components_2d(sample)
    assert len(calls) == 1
    arg_img, arg_conn, arg_ltype = calls[0]
    assert arg_img.dtype == np.uint8
    assert arg_img.flags.c_contiguous
    assert arg_conn == 8
    assert arg_ltype == _FakeCv2.CV_32S
    assert arg_img[0, 0] == 1
    assert n_cc == 1
    assert lbl.dtype == np.int32


def test_vectorize_layout_computes_paper_p88_once(monkeypatch: pytest.MonkeyPatch) -> None:
    page, p_base, _ = _make_synthetic_page(w=1000, h=1200, two_col=True, dx=8.0, gutter_w=32)
    gh, gw = p_base.shape
    line_probs = np.zeros((4, gh, gw), dtype=np.float32)
    line_probs[0] = p_base
    geom_pred = np.full((2, gh, gw), 0.25, dtype=np.float32)
    region_probs = np.zeros((12, gh, gw), dtype=np.float32)
    region_probs[0] = p_base
    region_probs[11] = 1.0

    p88_calls = 0
    orig_fn = layout_onnx._fast_uint8_percentile

    def _counting_pct(arr: np.ndarray, q: float) -> float:
        nonlocal p88_calls
        if q == 88.0 and arr.shape == page.shape:
            p88_calls += 1
        return orig_fn(arr, q)

    monkeypatch.setattr(layout_onnx, "_fast_uint8_percentile", _counting_pct)
    vec = vectorize_layout(line_probs, geom_pred, region_probs, 1000, 1200, 1.0, 1.0, page_gray=page)
    assert p88_calls == 1
    assert len(vec["lines"]) > 0

    # Ensure cleanup functions with explicit paper_p88 match default None.
    p88 = orig_fn(page, 88.0)
    r1 = detect_ink_vertical_rule_barrier(page, p_base, 1.0, 1.0, 4)
    r2 = detect_ink_vertical_rule_barrier(page, p_base, 1.0, 1.0, 4, paper_p88=p88)
    assert np.array_equal(r1[0], r2[0]) and r1[1:] == r2[1:]

    gutters = [{"x_top": 500.0, "y_top": 100.0, "x_bot": 500.0, "y_bot": 1100.0, "half_w": 8.0}]
    pl = [
        {
            "idx": 0,
            "it": {"region_type": "text", "x0": 80, "x1": 920},
            "bl_orig": [(x, 600) for x in range(80, 921, 20)],
            "roofs_sm": [10.0] * 43,
            "descs_sm": [4.0] * 43,
            "x0": 80,
            "x1": 920,
            "y_med": 600.0,
        }
    ]
    assert split_pre_lines_at_virtual_gutters(pl, gutters, page, 1000) == split_pre_lines_at_virtual_gutters(
        pl, gutters, page, 1000, paper_p88=p88
    )


def test_local_speedup_benchmarks() -> None:
    page_2c, p_base_2c, _ = _make_synthetic_page(
        w=2400, h=3200, two_col=True, dx=18.0, gutter_w=56, noise_sigma=6.0, seed=1
    )
    page_rule, _, lines_rule = _make_synthetic_page(
        w=2400, h=3200, two_col=True, with_rule=True, dx=14.0, gutter_w=56, noise_sigma=6.0, seed=2
    )
    rgb_rule = Image.fromarray(np.stack([page_rule] * 3, axis=-1), mode="RGB")

    # Warmup
    _ = _fast_uint8_percentile(page_2c, 88.0)
    _ = float(np.percentile(page_2c, 88.0))

    # 1. detect_virtual_column_gutters (with and without precomputed paper_p88)
    t0 = time.perf_counter()
    ref_g = _ref_detect_virtual_column_gutters(page_2c, p_base_2c, 1.0, 1.0, 4, [])
    t_ref_g = (time.perf_counter() - t0) * 1000.0

    reps = 5
    p88_2c = _fast_uint8_percentile(page_2c, 88.0)
    t0 = time.perf_counter()
    for _ in range(reps):
        opt_g = detect_virtual_column_gutters(page_2c, p_base_2c, 1.0, 1.0, 4, [], paper_p88=p88_2c)
    t_opt_g = (time.perf_counter() - t0) * 1000.0 / reps
    assert np.array_equal(opt_g[0], ref_g[0]) and opt_g[1:] == ref_g[1:]

    t0 = time.perf_counter()
    for _ in range(reps):
        detect_virtual_column_gutters(page_2c, p_base_2c, 1.0, 1.0, 4, [])
    t_opt_g_nop88 = (time.perf_counter() - t0) * 1000.0 / reps

    # 2. detect_ink_vertical_rules (with and without precomputed paper_p88)
    t0 = time.perf_counter()
    ref_r = _ref_detect_ink_vertical_rules(rgb_rule, lines_rule)
    t_ref_r = (time.perf_counter() - t0) * 1000.0

    p88_r = _fast_uint8_percentile(page_rule, 88.0)
    t0 = time.perf_counter()
    for _ in range(reps):
        opt_r = detect_ink_vertical_rules(rgb_rule, lines_rule, paper_p88=p88_r)
    t_opt_r = (time.perf_counter() - t0) * 1000.0 / reps
    assert opt_r == ref_r

    t0 = time.perf_counter()
    for _ in range(reps):
        detect_ink_vertical_rules(rgb_rule, lines_rule)
    t_opt_r_nop88 = (time.perf_counter() - t0) * 1000.0 / reps

    # 3. _fast_uint8_percentile on noisy 2400x3200 (7.68M px, realistic scan distribution)
    t0 = time.perf_counter()
    for _ in range(reps):
        ref_p = float(np.percentile(page_2c, 88.0))
    t_ref_p = (time.perf_counter() - t0) * 1000.0 / reps

    t0 = time.perf_counter()
    for _ in range(reps):
        opt_p = _fast_uint8_percentile(page_2c, 88.0)
    t_opt_p = (time.perf_counter() - t0) * 1000.0 / reps
    assert opt_p == ref_p

    # 4. connected_components_2d on 800x600 grid
    cc_mask = p_base_2c >= 0.35
    t0 = time.perf_counter()
    for _ in range(reps):
        _connected_components_2d_python(cc_mask)
    t_ref_cc = (time.perf_counter() - t0) * 1000.0 / reps

    t0 = time.perf_counter()
    for _ in range(reps):
        connected_components_2d(cc_mask)
    t_opt_cc = (time.perf_counter() - t0) * 1000.0 / reps

    cv2_status = "enabled" if layout_onnx._cv2 is not None else "unavailable (python fallback)"
    print(
        f"\n[benchmark 2400x3200 noisy realistic scan]\n"
        f"  detect_virtual_column_gutters (p88 cached): {t_ref_g:.1f} ms -> {t_opt_g:.2f} ms ({t_ref_g / max(1e-6, t_opt_g):.1f}x)\n"
        f"  detect_virtual_column_gutters (no p88):     {t_ref_g:.1f} ms -> {t_opt_g_nop88:.2f} ms ({t_ref_g / max(1e-6, t_opt_g_nop88):.1f}x)\n"
        f"  detect_ink_vertical_rules (p88 cached):     {t_ref_r:.1f} ms -> {t_opt_r:.2f} ms ({t_ref_r / max(1e-6, t_opt_r):.1f}x)\n"
        f"  detect_ink_vertical_rules (no p88):         {t_ref_r:.1f} ms -> {t_opt_r_nop88:.2f} ms ({t_ref_r / max(1e-6, t_opt_r_nop88):.1f}x)\n"
        f"  _fast_uint8_percentile(p88, 7.68M px):      {t_ref_p:.1f} ms -> {t_opt_p:.2f} ms ({t_ref_p / max(1e-6, t_opt_p):.1f}x)\n"
        f"  connected_components_2d (800x600):          {t_ref_cc:.2f} ms -> {t_opt_cc:.2f} ms ({t_ref_cc / max(1e-6, t_opt_cc):.1f}x) [cv2: {cv2_status}]"
    )
    assert t_opt_g < t_ref_g
    assert t_opt_r < t_ref_r
    assert t_opt_p < t_ref_p
