"""Line geometry normalization (raise_top) and cinnabar rubrication span detection."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from typolith.ir.models import ColorSpan, Point, TextLine


def interpolate_baseline(baseline: list[Point], x: float) -> float:
    """Linearly interpolate baseline Y at horizontal coordinate ``x``."""
    pts = sorted(baseline, key=lambda p: p[0])
    if x <= pts[0][0]:
        return float(pts[0][1])
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x <= x1:
            dx = max(float(x1 - x0), 1e-9)
            return float(y0) + float(y1 - y0) * (x - float(x0)) / dx
    return float(pts[-1][1])


def _baseline_stats(baseline: list[Point]) -> tuple[float, int, int] | None:
    if not baseline:
        return None
    xs = [p[0] for p in baseline]
    ys = [p[1] for p in baseline]
    return (float(np.median(ys)), int(min(xs)), int(max(xs)))


def _closest_prev_dy(
    ordered: list[tuple[int, float, int, int]],
    pos: int,
) -> float | None:
    _, by, x0, x1 = ordered[pos]
    best_overlap_dy: float | None = None
    best_any_dy: float | None = None
    for j in range(pos - 1, -1, -1):
        _, py, px0, px1 = ordered[j]
        dy = by - py
        if dy < 8.0:
            continue
        if best_any_dy is None:
            best_any_dy = dy
        if min(x1, px1) >= max(x0, px0):
            best_overlap_dy = dy
            break
    return best_overlap_dy if best_overlap_dy is not None else best_any_dy


def estimate_line_pitch_px(baselines: list[list[Point]]) -> float | None:
    """Estimate median vertical line spacing (pitch) from a list of baselines."""
    items: list[tuple[int, float, int, int]] = []
    for idx, bl in enumerate(baselines):
        st = _baseline_stats(bl)
        if st is not None:
            items.append((idx, st[0], st[1], st[2]))
    if len(items) < 2:
        return None

    ordered = sorted(items, key=lambda it: (it[1], it[2]))
    diffs: list[float] = []
    for pos in range(1, len(ordered)):
        dy = _closest_prev_dy(ordered, pos)
        if dy is not None and dy >= 8.0:
            diffs.append(dy)
    if not diffs:
        return None
    return float(np.median(diffs))


def compute_adaptive_raise_top(
    baselines: list[list[Point]],
    max_raise_top_px: int = 52,
    pitch_ratio: float = 0.78,
    min_raise_top_px: int = 12,
    fallback_pitch_px: float | None = None,
) -> list[int]:
    """Compute per-line raise_top caps from local line pitch while keeping max_raise_top_px ceiling."""
    if not baselines:
        return []
    if max_raise_top_px <= 0:
        return [0] * len(baselines)

    items: list[tuple[int, float, int, int]] = []
    for idx, bl in enumerate(baselines):
        st = _baseline_stats(bl)
        if st is not None:
            items.append((idx, st[0], st[1], st[2]))

    region_pitch = estimate_line_pitch_px(baselines)
    if region_pitch is None:
        region_pitch = fallback_pitch_px

    floor_px = min(min_raise_top_px, max_raise_top_px)
    if region_pitch is not None:
        region_cap = min(max_raise_top_px, max(floor_px, int(round(pitch_ratio * region_pitch))))
    else:
        region_cap = max_raise_top_px

    caps = [region_cap] * len(baselines)
    if len(items) < 2:
        return caps

    ordered = sorted(items, key=lambda it: (it[1], it[2]))
    max_local_dy = 1.5 * region_pitch if region_pitch is not None else 200.0
    for pos in range(1, len(ordered)):
        orig_idx = ordered[pos][0]
        dy = _closest_prev_dy(ordered, pos)
        if dy is not None and 8.0 <= dy <= max_local_dy:
            local_cap = max(floor_px, int(round(pitch_ratio * dy)))
            caps[orig_idx] = min(region_cap, local_cap)
        else:
            caps[orig_idx] = region_cap
    return caps


def raise_polygon_top(
    polygon: list[Point],
    baseline: list[Point],
    min_above_baseline_px: int = 52,
    image_height: int | None = None,
) -> list[Point]:
    """Ensure polygon top stays at least ``min_above_baseline_px`` above the baseline.

    Historical scripts with stacked titlos, superscripts, and breathing marks
    regularly lose accents when polygon roofs hug letter x-heights too closely.
    Vertices at or below the baseline are preserved untouched so descenders remain
    intact.
    """
    if not polygon or min_above_baseline_px <= 0:
        return list(polygon)

    max_y = (image_height - 1) if (image_height is not None and image_height > 0) else None
    raised: list[Point] = []

    if baseline:
        for x, y in polygon:
            by = interpolate_baseline(baseline, float(x))
            ny = float(y)
            if ny < by and ny > by - min_above_baseline_px:
                ny = max(0.0, by - float(min_above_baseline_px))
            yi = max(0, int(round(ny)))
            if max_y is not None:
                yi = min(max_y, yi)
            raised.append((int(x), yi))
        return raised

    mid_y = (min(y for _, y in polygon) + max(y for _, y in polygon)) / 2.0
    shift = min(min_above_baseline_px, 16)
    for x, y in polygon:
        yi = max(0, y - shift) if y < mid_y else y
        if max_y is not None:
            yi = min(max_y, yi)
        raised.append((int(x), int(yi)))
    return raised


def is_rubric_mask(rgb: np.ndarray) -> np.ndarray:
    """Return a boolean HxW mask of cinnabar / red-ink pixels in an uint8 RGB image."""
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)
    # Require red excess relative to darkness so warm/sepia black ink never counts as cinnabar.
    min_diff = np.minimum(r - g, r - b)
    darkness = np.maximum(np.int16(40), np.int16(240) - np.minimum(g, b))
    bright_red = (r > 130) & (g < 145) & (b < 145) & ((r - g) > 45) & ((r - b) > 40) & (min_diff * 4 >= darkness)
    shaded_red = (r > 105) & (g < 120) & (b < 120) & ((r - g) > 38) & ((r - b) > 34) & (min_diff * 4 >= darkness)
    # Faded rose-cinnabar in weathered scans: R dominates G while B stays near G (unlike yellow/sepia where R-B >> R-G).
    rose_cinnabar = (
        (r > 95)
        & ((r - g) >= 13)
        & ((r - b) >= 8)
        & ((r - b) <= (r - g) + 2)
        & (darkness >= 45)
        & (darkness <= 185)
    )
    return bright_red | shaded_red | rose_cinnabar


def snap_span_to_words(
    text: str,
    s_off: int,
    e_off: int,
    *,
    require_match: bool = False,
) -> tuple[int, int] | None:
    """Expand a span covering >=50% of a token's alphanumeric chars to clean word boundaries."""
    matched: list[tuple[int, int]] = []
    for match in re.finditer(r"\S+", text):
        w0, w1 = match.span()
        while w0 < w1 and unicodedata.category(text[w0]).startswith("P"):
            w0 += 1
        while w1 > w0 and unicodedata.category(text[w1 - 1]).startswith("P"):
            w1 -= 1
        if w1 <= w0:
            continue
        core = text[w0:w1]
        alnum_total = sum(1 for ch in core if unicodedata.category(ch)[:1] in ("L", "N"))
        if alnum_total == 0:
            continue
        ov0 = max(w0, s_off)
        ov1 = min(w1, e_off)
        if ov1 <= ov0:
            continue
        alnum_ov = sum(1 for ch in text[ov0:ov1] if unicodedata.category(ch)[:1] in ("L", "N"))
        if alnum_ov >= 1 and (float(alnum_ov) / float(alnum_total)) >= 0.5:
            matched.append((w0, w1))

    if matched:
        return matched[0][0], matched[-1][1]
    return None if require_match else (s_off, e_off)


def _merge_x_runs(runs: list[tuple[int, int]], max_gap: int = 6, min_width: int = 4) -> list[tuple[int, int]]:
    if not runs:
        return []
    merged: list[tuple[int, int]] = [runs[0]]
    for x0, x1 in runs[1:]:
        prev0, prev1 = merged[-1]
        if x0 - prev1 <= max_gap:
            merged[-1] = (prev0, max(prev1, x1))
        else:
            merged.append((x0, x1))
    return [(x0, x1) for x0, x1 in merged if (x1 - x0 + 1) >= min_width]


def _word_boundaries(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start: int | None = None
    for idx, ch in enumerate(text):
        if ch.isspace():
            if start is not None:
                spans.append((start, idx))
                start = None
        elif start is None:
            start = idx
    if start is not None:
        spans.append((start, len(text)))
    return spans


def detect_rubric_spans(
    image_rgb: np.ndarray,
    line: TextLine,
    color_hex: str = "#B22222",
    min_red_ratio: float = 0.45,
    min_run_px: int = 4,
) -> list[ColorSpan]:
    """Detect inline cinnabar rubrication spans within a single TextLine without splitting it."""
    if not line.text:
        return []

    h, w = image_rgb.shape[:2]
    pts = line.polygon or line.baseline
    if not pts:
        return []

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0 = max(0, min(xs))
    y0 = max(0, min(ys))
    x1 = min(w, max(xs) + 1)
    y1 = min(h, max(ys) + 1)
    cw, ch = x1 - x0, y1 - y0
    if cw <= 0 or ch <= 0:
        return []

    crop = image_rgb[y0:y1, x0:x1]
    if len(line.polygon) >= 3:
        mask_img = Image.new("L", (cw, ch), 0)
        shifted = [(px - x0, py - y0) for px, py in line.polygon]
        ImageDraw.Draw(mask_img).polygon(shifted, fill=255)
        poly_mask = np.asarray(mask_img, dtype=bool)
    else:
        poly_mask = np.ones((ch, cw), dtype=bool)

    red = is_rubric_mask(crop) & poly_mask
    r = crop[:, :, 0].astype(np.int16)
    g = crop[:, :, 1].astype(np.int16)
    b = crop[:, :, 2].astype(np.int16)
    rose_halo = ((r - g) >= 9) & ((r - b) >= 6) & ((r - b) <= (r - g) + 4)
    min_ch = np.minimum(r, np.minimum(g, b))
    dark = (min_ch < 145) & (~red) & (~rose_halo) & poly_mask

    red_col = red.sum(axis=0).astype(np.float32)
    ink_col = (red | dark).sum(axis=0).astype(np.float32)
    ink_xs = np.flatnonzero(ink_col > 0)
    if len(ink_xs) == 0:
        return []

    ink_left = int(ink_xs[0])
    ink_right = int(ink_xs[-1])
    ink_span = max(1, ink_right - ink_left + 1)

    kernel = np.ones(5, dtype=np.float32)
    red_smooth = np.convolve(red_col, kernel, mode="same")
    ink_smooth = np.convolve(ink_col, kernel, mode="same")
    col_is_red = (ink_smooth > 0) & ((red_smooth / np.maximum(ink_smooth, 1e-6)) >= min_red_ratio)

    raw_runs: list[tuple[int, int]] = []
    run_start: int | None = None
    for x in range(cw):
        if col_is_red[x]:
            if run_start is None:
                run_start = x
        elif run_start is not None:
            raw_runs.append((run_start, x - 1))
            run_start = None
    if run_start is not None:
        raw_runs.append((run_start, cw - 1))

    runs = _merge_x_runs(raw_runs, max_gap=6, min_width=min_run_px)
    if not runs:
        return []

    text_len = len(line.text)
    words = _word_boundaries(line.text)
    char_intervals: list[tuple[int, int]] = []

    for rx0, rx1 in runs:
        frac0 = max(0.0, min(1.0, (rx0 - ink_left) / float(ink_span)))
        frac1 = max(0.0, min(1.0, (rx1 - ink_left + 1) / float(ink_span)))
        c0 = max(0, min(text_len - 1, int(round(frac0 * text_len))))
        c1 = max(c0 + 1, min(text_len, int(round(frac1 * text_len))))

        if words:
            w0_start, w0_end = words[0]
            word0_px = (w0_end - w0_start) / float(max(1, text_len)) * ink_span
            run_px = rx1 - rx0 + 1
            is_single_initial = (
                rx0 <= ink_left + 6
                and run_px < 0.35 * max(1.0, word0_px)
                and (w0_end - w0_start) > 1
            )
            if is_single_initial:
                c0, c1 = w0_start, w0_start + 1
            else:
                snapped = [
                    (ws, we)
                    for ws, we in words
                    if min(c1, we) - max(c0, ws) > 0
                ]
                if snapped:
                    c0 = snapped[0][0]
                    c1 = snapped[-1][1]
                    snapped_px = (c1 - c0) / float(max(1, text_len)) * ink_span
                    if len(snapped) == 1 and run_px < 0.35 * max(1.0, snapped_px):
                        continue

        char_intervals.append((c0, c1))

    if not char_intervals:
        return []
    char_intervals.sort()
    merged_chars: list[tuple[int, int]] = [char_intervals[0]]
    for c0, c1 in char_intervals[1:]:
        p0, p1 = merged_chars[-1]
        if c0 <= p1 + 1:
            merged_chars[-1] = (p0, max(p1, c1))
        else:
            merged_chars.append((c0, c1))

    return coalesce_color_spans(
        [
            ColorSpan(offset=c0, length=c1 - c0, color=color_hex, kind="rubric")
            for c0, c1 in merged_chars
            if c1 > c0
        ],
        text=line.text,
    )


CANONICAL_SPAN_COLORS: dict[str, str] = {
    "rubric": "#B22222",
    "superscript": "#5B4B8A",
    "bold": "#111111",
    "italic": "#333333",
    "spaced": "#4A3A28",
    "cs": "#6B4F2A",
    "greek": "#2B5B84",
    "latin": "#3D5A80",
}


def coalesce_color_spans(spans: list[ColorSpan], text: str | None = None) -> list[ColorSpan]:
    """Merge overlapping, touching, or punctuation-bridged spans of identical kind."""
    if not spans:
        return []

    max_len = len(text) if text is not None else None
    cleaned: list[ColorSpan] = []
    for sp in spans:
        s0 = max(0, int(sp.offset))
        length = max(0, int(sp.length))
        if length <= 0:
            continue
        s1 = s0 + length
        if max_len is not None:
            if s0 >= max_len:
                continue
            s1 = min(max_len, s1)
        if s1 <= s0:
            continue
        col = str(sp.color or "").strip() or CANONICAL_SPAN_COLORS.get(sp.kind, "#333333")
        cleaned.append(ColorSpan(offset=s0, length=s1 - s0, color=col, kind=sp.kind))

    if not cleaned:
        return []

    by_kind: dict[str, list[ColorSpan]] = {}
    for sp in cleaned:
        by_kind.setdefault(sp.kind, []).append(sp)

    merged: list[ColorSpan] = []
    for kind, group in by_kind.items():
        group.sort(key=lambda item: (item.offset, -item.length))
        acc: list[ColorSpan] = []
        for sp in group:
            s0 = sp.offset
            s1 = sp.offset + sp.length
            if not acc:
                acc.append(sp)
                continue
            prev = acc[-1]
            p0 = prev.offset
            p1 = prev.offset + prev.length
            should_merge = s0 <= p1
            if not should_merge and text is not None and kind == "rubric" and (s0 - p1) <= 3:
                gap = text[p1:s0]
                if not any(ch.isalnum() for ch in gap):
                    should_merge = True
            if should_merge:
                u1 = max(p1, s1)
                acc[-1] = ColorSpan(
                    offset=p0,
                    length=u1 - p0,
                    color=prev.color,
                    kind=prev.kind,
                )
            else:
                acc.append(sp)
        merged.extend(acc)

    merged.sort(key=lambda item: (item.offset, item.kind))
    return merged


def _line_span_stats(ln: TextLine) -> tuple[float, int, int] | None:
    pts = ln.baseline or ln.polygon or ln.raw_polygon
    if not pts:
        return None
    xs = [int(p[0]) for p in pts]
    ys = [float(p[1]) for p in (ln.baseline or pts)]
    return (float(np.median(ys)), min(xs), max(xs))


def _find_x_neighbors(
    items: list[dict[str, Any]],
    pos: int,
    *,
    min_dy: float = 18.0,
    min_overlap_ratio: float = 0.20,
    min_neighbor_width_ratio: float = 0.28,
    min_neighbor_width_px: int = 60,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Find the vertically-above and vertically-below horizontally-overlapping line entries."""
    cur = items[pos]
    cx0 = cur["x0"]
    cx1 = cur["x1"]
    cw = max(1, cx1 - cx0 + 1)
    min_nb_w = max(int(min_neighbor_width_px), int(round(float(min_neighbor_width_ratio) * cw)))

    prev_nb: dict[str, Any] | None = None
    for j in range(pos - 1, -1, -1):
        cand = items[j]
        dy = cur["by"] - cand["by"]
        nb_w = max(1, cand["x1"] - cand["x0"] + 1)
        if dy < min_dy or nb_w < min_nb_w:
            continue
        ov = min(cx1, cand["x1"]) - max(cx0, cand["x0"]) + 1
        if ov >= min_overlap_ratio * min(cw, nb_w):
            prev_nb = cand
            break

    next_nb: dict[str, Any] | None = None
    for j in range(pos + 1, len(items)):
        cand = items[j]
        dy = cand["by"] - cur["by"]
        nb_w = max(1, cand["x1"] - cand["x0"] + 1)
        if dy < min_dy or nb_w < min_nb_w:
            continue
        ov = min(cx1, cand["x1"]) - max(cx0, cand["x0"]) + 1
        if ov >= min_overlap_ratio * min(cw, nb_w):
            next_nb = cand
            break

    return prev_nb, next_nb


def _estimate_robust_pitch(items: list[dict[str, Any]], fallback_pitch_px: float) -> float:
    """Estimate page pitch from main (wide) lines, ignoring short interline fragments."""
    if len(items) < 2:
        return float(fallback_pitch_px)
    p85_w = float(np.percentile([it["x1"] - it["x0"] + 1 for it in items], 85))
    min_main_w = max(60, int(round(0.28 * p85_w)))
    main_items = [it for it in items if (it["x1"] - it["x0"] + 1) >= min_main_w]
    pool = main_items if len(main_items) >= 2 else items
    pitch = estimate_line_pitch_px([it["ln"].baseline for it in pool if it["ln"].baseline])
    if pitch is not None and pitch >= 16.0:
        return float(pitch)
    all_pitch = estimate_line_pitch_px([it["ln"].baseline for it in items if it["ln"].baseline])
    return float(all_pitch) if all_pitch is not None else float(fallback_pitch_px)


def compute_neighbor_aware_polygons(
    lines: list[TextLine],
    image_height: int,
    *,
    top_pitch_ratio: float = 0.92,
    max_raise_top_px: int = 128,
    min_raise_top_px: int = 18,
    prev_baseline_guard: float = 0.08,
    next_baseline_guard: float = 0.65,
    min_descender_ratio: float = 0.18,
    min_descender_px: int = 4,
    fallback_pitch_px: float = 75.0,
) -> list[dict[str, Any]]:
    """Bound per-line polygon roofs/floors against vertical page neighbors' baselines."""
    if not lines:
        return []

    items: list[dict[str, Any]] = []
    for idx, ln in enumerate(lines):
        st = _line_span_stats(ln)
        if st is None:
            continue
        items.append({"idx": idx, "ln": ln, "by": st[0], "x0": st[1], "x1": st[2]})

    page_pitch = _estimate_robust_pitch(items, fallback_pitch_px)
    eff_max_raise = max(int(max_raise_top_px), int(round(1.15 * page_pitch)))
    min_neighbor_dy = max(18.0, 0.52 * page_pitch)

    ordered = sorted(items, key=lambda it: (it["by"], it["x0"]))
    max_y = max(0, image_height - 1) if image_height > 0 else None

    by_idx: dict[int, dict[str, Any]] = {}
    for pos, cur in enumerate(ordered):
        ln = cur["ln"]
        prev_nb, next_nb = _find_x_neighbors(ordered, pos, min_dy=min_neighbor_dy)

        dy_above = (cur["by"] - prev_nb["by"]) if prev_nb is not None else page_pitch
        if dy_above > 2.2 * page_pitch:
            dy_above = page_pitch
        dy_below = (next_nb["by"] - cur["by"]) if next_nb is not None else page_pitch
        if dy_below > 2.2 * page_pitch:
            dy_below = page_pitch

        cap_above = min(int(eff_max_raise), max(int(min_raise_top_px), int(round(top_pitch_ratio * dy_above))))

        raw_poly = list(ln.raw_polygon or ln.polygon or [])
        raised = raise_polygon_top(raw_poly, ln.baseline, min_above_baseline_px=cap_above, image_height=image_height)

        cur_bl = ln.baseline or []
        prev_bl = (prev_nb["ln"].baseline or []) if prev_nb is not None else []
        next_bl = (next_nb["ln"].baseline or []) if next_nb is not None else []
        prev_x0 = (prev_nb["x0"] - 24) if prev_nb is not None else 0
        prev_x1 = (prev_nb["x1"] + 24) if prev_nb is not None else 0
        next_x0 = (next_nb["x0"] - 24) if next_nb is not None else 0
        next_x1 = (next_nb["x1"] + 24) if next_nb is not None else 0

        min_body_above = max(float(min_raise_top_px), 0.62 * float(min(dy_above, page_pitch)))
        desc_floor = max(int(min_descender_px), int(round(min_descender_ratio * dy_below)))

        bounded: list[Point] = []
        for x, y in raised:
            ny = float(y)
            if cur_bl:
                cby = interpolate_baseline(cur_bl, float(x))
                if ny < cby and prev_bl and prev_x0 <= x <= prev_x1:
                    pby = interpolate_baseline(prev_bl, float(x))
                    top_guard = min(pby + float(prev_baseline_guard) * float(dy_above), cby - min_body_above)
                    if ny < top_guard:
                        ny = top_guard
                elif ny >= cby and next_bl and next_x0 <= x <= next_x1:
                    nby = interpolate_baseline(next_bl, float(x))
                    bot_limit = max(nby - float(next_baseline_guard) * float(dy_below), cby + float(desc_floor))
                    if ny > bot_limit:
                        ny = bot_limit
            yi = max(0, int(round(ny)))
            if max_y is not None:
                yi = min(max_y, yi)
            bounded.append((int(x), yi))

        by_idx[cur["idx"]] = {
            "polygon": bounded,
            "cap_above": int(cap_above),
            "dy_above": round(float(dy_above), 2),
            "dy_below": round(float(dy_below), 2),
            "page_pitch": round(page_pitch, 2),
        }

    result: list[dict[str, Any]] = []
    for idx, ln in enumerate(lines):
        info = by_idx.get(idx)
        if info is None:
            info = {
                "polygon": list(ln.polygon),
                "cap_above": int(min_raise_top_px),
                "dy_above": round(page_pitch, 2),
                "dy_below": round(page_pitch, 2),
                "page_pitch": round(page_pitch, 2),
            }
        result.append(info)
    return result
