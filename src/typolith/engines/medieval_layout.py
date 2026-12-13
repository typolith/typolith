"""Medieval and historical Slavonic page layout analysis (drop-capitals, vyaz, parallel columns)."""

from __future__ import annotations

import csv
import io
import statistics
import unicodedata
from typing import Any

import numpy as np
from PIL import Image

from typolith.engines.geometry import is_rubric_mask
from typolith.ir.models import Page, Point, TextLine, TextRegion
from typolith.proofread.links import link_page_notes
from typolith.proofread.tables import detect_implicit_tables, extract_page_tables

_CU_DISTINCT = frozenset("ѣѡѿꙋѹѧѩѫѭѯѱѕѻꙍѥꙗ\u0483\u0486\u0482")
_VYAZ_MIN_STROKE_DENSITY = 1.2
_BODY_TYPES = frozenset({"paragraph", "heading", "table", "other"})
_ANCHOR_VERSE_RE_STR = r"^\s*(?:(\d{1,3})[.)]|([а-я]\u0483)[.)]?)(?:\s|$)"


def _box_from_pts(pts: list[Point]) -> tuple[int, int, int, int] | None:
    if not pts:
        return None
    xs = [int(p[0]) for p in pts]
    ys = [int(p[1]) for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def _line_box(ln: TextLine) -> tuple[int, int, int, int] | None:
    return _box_from_pts(ln.polygon or ln.baseline)


def _region_box(reg: TextRegion) -> tuple[int, int, int, int] | None:
    pts = list(reg.polygon or [])
    for ln in reg.lines:
        pts.extend(ln.polygon or ln.baseline or [])
    return _box_from_pts(pts)


def _median_body_line_height(page: Page) -> float:
    heights: list[float] = []
    for reg in page.regions:
        if reg.region_type != "paragraph":
            continue
        for ln in reg.lines:
            bb = _line_box(ln)
            if bb is not None and bb[3] - bb[1] >= 6:
                heights.append(float(bb[3] - bb[1]))
    return float(statistics.median(heights)) if heights else 28.0


def _crop_visual_features(
    image: Image.Image | None,
    bbox: tuple[int, int, int, int],
) -> dict[str, float]:
    if image is None:
        return {"ink_ratio": 0.25, "rubric_ratio": 0.0, "is_rubric": False, "stroke_density": 0.0}
    w, h = image.size
    x0 = max(0, min(w - 1, bbox[0]))
    y0 = max(0, min(h - 1, bbox[1]))
    x1 = max(x0 + 1, min(w, bbox[2]))
    y1 = max(y0 + 1, min(h, bbox[3]))
    crop = image.crop((x0, y0, x1, y1)).convert("RGB")
    arr = np.asarray(crop, dtype=np.uint8)
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    paper = float(np.percentile(lum, 86.0))
    ink = (paper - lum) >= max(18.0, 0.22 * max(40.0, paper - float(np.percentile(lum, 5.0))))
    rub = is_rubric_mask(arr)
    fg = ink | rub
    fg_cnt = int(np.sum(fg))
    ink_ratio = float(fg_cnt) / float(max(1, fg.size))
    rubric_ratio = float(np.sum(rub)) / float(max(1, fg_cnt))
    # Horizontal ink transitions normalized by crop height and width measure dense vertical bars (vyaz)
    transitions = np.abs(np.diff(fg.astype(np.int8), axis=1))
    mid_y = fg.shape[0] // 2
    band_lo = max(0, mid_y - max(2, fg.shape[0] // 5))
    band_hi = min(fg.shape[0], mid_y + max(2, fg.shape[0] // 5) + 1)
    mean_crossings = float(np.mean(np.sum(transitions[band_lo:band_hi], axis=1)))
    stroke_density = mean_crossings / max(1.0, float(fg.shape[1]) / float(max(1, fg.shape[0])))
    return {
        "ink_ratio": round(ink_ratio, 4),
        "rubric_ratio": round(rubric_ratio, 4),
        "is_rubric": bool(rubric_ratio >= 0.28 and int(np.sum(rub)) >= 12),
        "stroke_density": round(stroke_density, 3),
    }


def _foreground_row_fraction(
    image: Image.Image | None,
    bbox: tuple[int, int, int, int],
) -> float:
    """Fraction of rows inside ``bbox`` that contain ink or rubric strokes (1.0 without an image)."""
    if image is None:
        return 1.0
    w, h = image.size
    x0 = max(0, min(w - 1, bbox[0]))
    y0 = max(0, min(h - 1, bbox[1]))
    x1 = max(x0 + 1, min(w, bbox[2]))
    y1 = max(y0 + 1, min(h, bbox[3]))
    arr = np.asarray(image.crop((x0, y0, x1, y1)).convert("RGB"), dtype=np.uint8)
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    paper = float(np.percentile(lum, 86.0))
    ink = (paper - lum) >= max(18.0, 0.22 * max(40.0, paper - float(np.percentile(lum, 5.0))))
    fg = ink | is_rubric_mask(arr)
    min_px = max(1, int(round(0.03 * fg.shape[1])))
    return float(np.mean(np.sum(fg, axis=1) >= min_px))


def detect_and_bind_drop_capitals(
    page: Page,
    image: Image.Image | None = None,
) -> list[dict[str, Any]]:
    """Detect drop-capitals from explicit regions or indented paragraph notches and bind to host lines."""
    med_h = _median_body_line_height(page)
    para_regions = [
        reg
        for reg in sorted(page.regions, key=lambda r: r.reading_order)
        if reg.region_type == "paragraph" and reg.lines
    ]

    # Collect per-region line geometry
    para_lines_info: list[tuple[TextRegion, list[tuple[TextLine, tuple[int, int, int, int]]]]] = []
    for reg in para_regions:
        entries: list[tuple[TextLine, tuple[int, int, int, int]]] = []
        for ln in sorted(reg.lines, key=lambda item: item.reading_order):
            bb = _line_box(ln)
            if bb is not None:
                entries.append((ln, bb))
        if entries:
            para_lines_info.append((reg, entries))

    bindings: list[dict[str, Any]] = []
    claimed_boxes: list[tuple[int, int, int, int]] = []

    def _overlaps_claimed(bx: tuple[int, int, int, int]) -> bool:
        for cx0, cy0, cx1, cy1 in claimed_boxes:
            ix = max(0, min(bx[2], cx1) - max(bx[0], cx0))
            iy = max(0, min(bx[3], cy1) - max(bx[1], cy0))
            if ix * iy > 0.35 * max(1, (bx[2] - bx[0]) * (bx[3] - bx[1])):
                return True
        return False

    # 1. Explicit drop-capital regions (and compact square/tall ornament candidates abutting paragraph notches)
    explicit_regs = [
        reg
        for reg in sorted(page.regions, key=lambda r: r.reading_order)
        if reg.region_type in {"drop-capital", "ornament"}
    ]
    for reg in explicit_regs:
        rbb = _region_box(reg)
        if rbb is None:
            continue
        rw = rbb[2] - rbb[0]
        rh = rbb[3] - rbb[1]
        if rw < 14 or rh < 14:
            continue
        if reg.region_type == "ornament":
            # Only consider compact square/tall initials (not wide headpieces or narrow column dividers)
            aspect = rw / float(max(1, rh))
            if (
                rw > 0.25 * float(page.width or 1000)
                or rh < 1.45 * med_h
                or rw < 0.85 * med_h
                or aspect < 0.45
                or aspect > 1.85
            ):
                continue

        # Find indented or vertically adjacent host paragraph lines to the right of this initial
        best_host: tuple[
            TextRegion,
            list[tuple[TextLine, tuple[int, int, int, int]]],
            list[tuple[TextLine, tuple[int, int, int, int]]],
        ] | None = None
        best_dist = float("inf")
        for preg, entries in para_lines_info:
            overlapping = [
                (ln, lbb)
                for ln, lbb in entries
                if min(rbb[3], lbb[3]) >= max(rbb[1], lbb[1]) - 0.35 * med_h
                and lbb[0] >= rbb[2] - int(round(0.35 * rw))
            ]
            if not overlapping:
                continue
            dx = abs(overlapping[0][1][0] - rbb[2])
            if reg.region_type == "ornament" and dx > max(2.2 * med_h, 1.2 * rw):
                continue
            if dx < best_dist:
                best_dist = float(dx)
                best_host = (preg, entries, overlapping)

        if reg.region_type == "ornament" and best_host is None:
            continue

        vis = _crop_visual_features(image, rbb)
        if reg.region_type == "ornament" and best_host is not None:
            _preg, host_entries, ov_lines = best_host
            ov_ids = {ln.id for ln, _ in ov_lines}
            non_ov = [(ln, lbb) for ln, lbb in host_entries if ln.id not in ov_ids]
            ov_x0 = float(np.median([lbb[0] for _, lbb in ov_lines]))
            has_notch_return = any(
                lbb[0] <= rbb[0] + 0.55 * rw and lbb[0] <= ov_x0 - max(0.55 * med_h, 0.35 * rw)
                for _, lbb in non_ov
            )
            if not has_notch_return:
                if not (
                    len(ov_lines) >= 2
                    and abs(ov_lines[0][1][0] - rbb[2]) <= 1.2 * med_h
                    and (vis["is_rubric"] or vis["ink_ratio"] >= 0.14)
                ):
                    continue

        rec_letter = " ".join((ln.text or "").strip() for ln in reg.lines if (ln.text or "").strip()).strip()
        if best_host is not None:
            preg, _host_entries, ov_lines = best_host
            host_ln = ov_lines[0][0]
            host_txt = unicodedata.normalize("NFC", host_ln.text or "").strip()
            bindings.append(
                {
                    "id": f"dc_{len(bindings) + 1}",
                    "source": "explicit_region" if reg.region_type == "drop-capital" else "ornament_notch",
                    "region_id": reg.id,
                    "bbox": [rbb[0], rbb[1], rbb[2], rbb[3]],
                    "is_rubric": vis["is_rubric"],
                    "rubric_ratio": vis["rubric_ratio"],
                    "recognized_letter": rec_letter,
                    "host_region_id": preg.id,
                    "host_line_id": host_ln.id,
                    "indented_line_ids": [ln.id for ln, _ in ov_lines],
                    "span_lines": len(ov_lines),
                    "host_excerpt": host_txt[:60],
                }
            )
            claimed_boxes.append(rbb)
        elif reg.region_type == "drop-capital":
            bindings.append(
                {
                    "id": f"dc_{len(bindings) + 1}",
                    "source": "explicit_region",
                    "region_id": reg.id,
                    "bbox": [rbb[0], rbb[1], rbb[2], rbb[3]],
                    "is_rubric": vis["is_rubric"],
                    "rubric_ratio": vis["rubric_ratio"],
                    "recognized_letter": rec_letter,
                    "host_region_id": None,
                    "host_line_id": None,
                    "indented_line_ids": [],
                    "span_lines": max(1, int(round(rh / max(8.0, med_h)))),
                    "host_excerpt": "",
                }
            )
            claimed_boxes.append(rbb)

    # 2. Geometric notch detector inside paragraphs (catches drop-capitals missed by segmentation)
    for preg, entries in para_lines_info:
        if len(entries) < 3:
            continue
        all_x0 = [bb[0] for _ln, bb in entries]
        base_x0 = int(round(float(np.percentile(all_x0, 20.0))))
        min_indent = max(int(round(1.10 * med_h)), 22)

        # Dictionary-style hanging indents (many indented lines outside the paragraph-opening
        # run) are not initial notches. The leading run itself is what a real initial produces,
        # so it is not counted towards the 40 % limit.
        indented_flags = [(x0 - base_x0) >= min_indent for x0 in all_x0]
        leading_run = 0
        while leading_run < len(indented_flags) and indented_flags[leading_run]:
            leading_run += 1
        if (sum(indented_flags) - leading_run) >= 0.40 * len(entries):
            continue

        idx = 0
        while idx < len(entries):
            run_end = idx
            while run_end < len(entries) and (entries[run_end][1][0] - base_x0) >= min_indent:
                run_end += 1
            run_len = run_end - idx
            # Must sit above un-indented body lines of the same column to distinguish centered blocks
            has_unindented_below = run_end < len(entries)
            if 2 <= run_len <= 6 and has_unindented_below:
                sub = entries[idx:run_end]
                # A real initial opens its paragraph (or follows a clear vertical gap).
                gap_above = float("inf") if idx == 0 else float(sub[0][1][1] - entries[idx - 1][1][3])
                x0s = [lbb[0] for _ln, lbb in sub]
                aligned_edge = (max(x0s) - min(x0s)) <= 0.6 * med_h
                nx0 = max(0, base_x0 - 4)
                nx1 = min(lbb[0] for _ln, lbb in sub) - 2
                ny0 = min(lbb[1] for _ln, lbb in sub)
                ny1 = max(lbb[3] for _ln, lbb in sub)
                if (
                    (idx == 0 or gap_above >= 1.55 * med_h)
                    and aligned_edge
                    and nx1 > nx0 + 12
                    and ny1 > ny0 + 16
                ):
                    notch_box = (nx0, ny0, nx1, ny1)
                    if not _overlaps_claimed(notch_box):
                        vis = _crop_visual_features(image, notch_box)
                        visual_ok = image is None or (
                            (vis["ink_ratio"] >= 0.08 or vis["is_rubric"])
                            and _foreground_row_fraction(image, notch_box) >= 0.50
                        )
                        if visual_ok:
                            host_ln = sub[0][0]
                            host_txt = unicodedata.normalize("NFC", host_ln.text or "").strip()
                            bindings.append(
                                {
                                    "id": f"dc_{len(bindings) + 1}",
                                    "source": "paragraph_notch",
                                    "region_id": None,
                                    "bbox": [notch_box[0], notch_box[1], notch_box[2], notch_box[3]],
                                    "is_rubric": vis["is_rubric"],
                                    "rubric_ratio": vis["rubric_ratio"],
                                    "recognized_letter": "",
                                    "host_region_id": preg.id,
                                    "host_line_id": host_ln.id,
                                    "indented_line_ids": [ln.id for ln, _ in sub],
                                    "span_lines": run_len,
                                    "host_excerpt": host_txt[:60],
                                }
                            )
                            claimed_boxes.append(notch_box)
            idx = max(idx + 1, run_end)

    return bindings


def apply_drop_capital_bindings(
    page: Page,
    bindings: list[dict[str, Any]],
) -> tuple[Page, int]:
    """Promote ornament-notch regions to ``drop-capital`` and create missing drop-capital regions."""
    existing_ids = {r.id for r in page.regions}
    next_idx = len(page.regions) + 1
    promoted_region_ids: set[str] = set()
    new_regions: list[TextRegion] = []
    changed = 0

    for item in bindings:
        rid = item.get("region_id")
        if rid and item.get("source") == "ornament_notch":
            promoted_region_ids.add(str(rid))
        elif rid is None and item.get("source") == "paragraph_notch":
            bx = item.get("bbox")
            if isinstance(bx, list) and len(bx) == 4:
                x0, y0, x1, y1 = (int(v) for v in bx)
                new_id = f"r_dc_{next_idx}"
                while new_id in existing_ids:
                    next_idx += 1
                    new_id = f"r_dc_{next_idx}"
                existing_ids.add(new_id)
                new_regions.append(
                    TextRegion(
                        id=new_id,
                        reading_order=len(page.regions) + len(new_regions),
                        region_type="drop-capital",
                        polygon=[(x0, y0), (x1, y0), (x1, y1), (x0, y1)],
                        lines=[],
                    )
                )
                changed += 1

    updated_regions: list[TextRegion] = []
    for reg in page.regions:
        if reg.id in promoted_region_ids and reg.region_type != "drop-capital":
            updated_regions.append(reg.model_copy(update={"region_type": "drop-capital"}))
            changed += 1
        else:
            updated_regions.append(reg)

    updated_regions.extend(new_regions)
    return page.model_copy(update={"regions": updated_regions}), changed


def detect_vyaz_headings(
    page: Page,
    image: Image.Image | None = None,
) -> list[dict[str, Any]]:
    """Detect tall calligraphic Slavonic vyaz heading bands across heading, ornament, and paragraph lines."""
    med_h = _median_body_line_height(page)
    page_w = float(page.width or 1000)
    candidates: list[dict[str, Any]] = []

    def _eval_box(
        *,
        region_id: str,
        line_id: str | None,
        region_type: str,
        bbox: tuple[int, int, int, int],
        text: str,
    ) -> None:
        bw = max(1, bbox[2] - bbox[0])
        bh = max(1, bbox[3] - bbox[1])
        h_ratio = float(bh) / max(8.0, med_h)
        aspect = float(bw) / float(bh)
        w_frac = float(bw) / max(1.0, page_w)
        if not (1.45 <= h_ratio <= 6.0):
            return
        if not (1.5 <= aspect <= 22.0) or w_frac < 0.20:
            return
        vis = _crop_visual_features(image, bbox)
        # An ordinary black double/merged body line is not a vyaz heading: inside body regions
        # a vyaz band must be visibly rubricated (cinnabar).
        if region_type in {"paragraph", "other"} and not vis["is_rubric"]:
            return
        score = 0.0
        if region_type in {"heading", "ornament"}:
            score += 0.30
        if h_ratio >= 1.75:
            score += 0.25
        if vis["is_rubric"]:
            score += 0.25
        # ``stroke_density`` is horizontal ink crossings per row normalized by line aspect: about
        # 2.5-5 for real text lines, <1 for blank or ornament-only crops.
        if vis["stroke_density"] >= _VYAZ_MIN_STROKE_DENSITY or (image is None and h_ratio >= 1.75):
            score += 0.20
        score = min(1.0, score)
        if score < 0.45:
            return
        candidates.append(
            {
                "region_id": region_id,
                "line_id": line_id,
                "region_type": region_type,
                "bbox": [bbox[0], bbox[1], bbox[2], bbox[3]],
                "height_ratio": round(h_ratio, 2),
                "aspect_ratio": round(aspect, 2),
                "is_rubric": vis["is_rubric"],
                "rubric_ratio": vis["rubric_ratio"],
                "vyaz_score": round(score, 3),
                "text": unicodedata.normalize("NFC", text or "").strip(),
                "suggested_type": "heading",
            }
        )

    for reg in sorted(page.regions, key=lambda r: r.reading_order):
        if reg.region_type == "ornament":
            rbb = _region_box(reg)
            if rbb is not None:
                _eval_box(
                    region_id=reg.id,
                    line_id=None,
                    region_type=reg.region_type,
                    bbox=rbb,
                    text="",
                )
        elif reg.region_type in {"heading", "paragraph", "other"}:
            for ln in reg.lines:
                lbb = _line_box(ln)
                if lbb is not None:
                    _eval_box(
                        region_id=reg.id,
                        line_id=ln.id,
                        region_type=reg.region_type,
                        bbox=lbb,
                        text=ln.text,
                    )

    candidates.sort(key=lambda item: (-float(item["vyaz_score"]), item["bbox"][1]))
    return candidates


def _detect_line_script_hint(text: str) -> str:
    txt = unicodedata.normalize("NFC", text or "")
    cu_hits = sum(1 for ch in txt if ch.lower() in _CU_DISTINCT)
    cyr_hits = 0
    lat_hits = 0
    grk_hits = 0
    for ch in txt:
        cp = ord(ch)
        if 0x0400 <= cp <= 0x052F or 0xA640 <= cp <= 0xA69F:
            cyr_hits += 1
        elif (0x0041 <= cp <= 0x007A) or (0x00C0 <= cp <= 0x024F):
            lat_hits += 1
        elif (0x0370 <= cp <= 0x03FF) or (0x1F00 <= cp <= 0x1FFF):
            grk_hits += 1
    if grk_hits >= max(3, cyr_hits + lat_hits):
        return "greek"
    if lat_hits >= max(3, cyr_hits + grk_hits):
        return "latin"
    if cu_hits >= 2:
        return "cu-synodal"
    if cyr_hits >= 2:
        return "cyrillic"
    return "unknown"


def _extract_verse_anchor(text: str) -> str | None:
    import re

    m = re.match(_ANCHOR_VERSE_RE_STR, unicodedata.normalize("NFC", text or ""))
    if not m:
        return None
    raw = (m.group(1) or m.group(2) or "").strip()
    return raw.rstrip(".)").lower() or None


def detect_and_align_parallel_columns(page: Page) -> dict[str, Any]:
    """Detect column tracks and align bilingual or parallel commentary columns row by row."""
    body_lines: list[tuple[str, TextLine, tuple[int, int, int, int]]] = []
    for reg in page.regions:
        if reg.region_type not in _BODY_TYPES:
            continue
        for ln in reg.lines:
            if not unicodedata.normalize("NFC", ln.text or "").strip():
                continue
            bb = _line_box(ln)
            if bb is not None:
                body_lines.append((reg.id, ln, bb))

    if len(body_lines) < 4:
        return {
            "page_id": page.id,
            "mode": "single",
            "columns_count": 1,
            "column_bounds": [],
            "column_scripts": [],
            "aligned_rows": [],
        }

    x_min = min(bb[0] for _, _, bb in body_lines)
    x_max = max(bb[2] for _, _, bb in body_lines)
    span_w = max(1, x_max - x_min)

    # Narrow-width occupancy bins find clean inter-column vertical gutters
    occ = np.zeros(span_w, dtype=np.int32)
    narrow_cnt = 0
    for _, _, bb in body_lines:
        bw = bb[2] - bb[0]
        if bw < 0.62 * float(span_w):
            narrow_cnt += 1
            occ[max(0, bb[0] - x_min) : min(span_w, bb[2] - x_min)] += 1

    splits: list[float] = []
    if narrow_cnt >= 4:
        gx0 = int(0.18 * span_w)
        gx1 = int(0.82 * span_w)
        min_gap = max(10, int(round(0.018 * span_w)))
        run_s: int | None = None
        for gx in range(gx0, gx1):
            if occ[gx] == 0:
                if run_s is None:
                    run_s = gx
            elif run_s is not None:
                if gx - run_s >= min_gap:
                    sx = float(x_min) + 0.5 * float(run_s + gx - 1)
                    l_cnt = sum(1 for _, _, bb in body_lines if bb[2] <= sx + 4)
                    r_cnt = sum(1 for _, _, bb in body_lines if bb[0] >= sx - 4)
                    if l_cnt >= 2 and r_cnt >= 2 and (not splits or sx - splits[-1] > 0.14 * span_w):
                        splits.append(sx)
                run_s = None
        if run_s is not None and gx1 - run_s >= min_gap:
            sx = float(x_min) + 0.5 * float(run_s + gx1 - 1)
            l_cnt = sum(1 for _, _, bb in body_lines if bb[2] <= sx + 4)
            r_cnt = sum(1 for _, _, bb in body_lines if bb[0] >= sx - 4)
            if l_cnt >= 2 and r_cnt >= 2 and (not splits or sx - splits[-1] > 0.14 * span_w):
                splits.append(sx)

    if not splits:
        return {
            "page_id": page.id,
            "mode": "single",
            "columns_count": 1,
            "column_bounds": [[int(x_min), int(x_max)]],
            "column_scripts": [_detect_line_script_hint(" ".join(ln.text for _, ln, _ in body_lines))],
            "aligned_rows": [],
        }

    num_cols = len(splits) + 1
    col_items: list[list[tuple[str, TextLine, tuple[int, int, int, int]]]] = [[] for _ in range(num_cols)]
    for rid, ln, bb in body_lines:
        # Exclude spanning headings crossing split boundaries
        if any(bb[0] < sx - 12 and bb[2] > sx + 12 for sx in splits):
            continue
        cx = 0.5 * float(bb[0] + bb[2])
        c_idx = 0
        while c_idx < len(splits) and cx >= splits[c_idx]:
            c_idx += 1
        col_items[c_idx].append((rid, ln, bb))

    non_empty_cols = [c for c in col_items if c]
    if len(non_empty_cols) < 2:
        return {
            "page_id": page.id,
            "mode": "single",
            "columns_count": 1,
            "column_bounds": [[int(x_min), int(x_max)]],
            "column_scripts": [],
            "aligned_rows": [],
        }

    col_bounds = [
        [min(bb[0] for _, _, bb in col), max(bb[2] for _, _, bb in col)]
        for col in col_items
        if col
    ]
    col_scripts = [
        _detect_line_script_hint(" ".join(ln.text for _, ln, _ in col))
        for col in col_items
        if col
    ]

    for col in non_empty_cols:
        col.sort(key=lambda item: (0.5 * (item[2][1] + item[2][3]), item[2][0]))

    # Measure script divergence + vertical Y-sync + shared verse anchors
    distinct_scripts = {s for s in col_scripts if s != "unknown"}
    script_divergent = len(distinct_scripts) >= 2

    heights = [float(bb[3] - bb[1]) for col in non_empty_cols for _, _, bb in col if bb[3] > bb[1]]
    med_h = float(statistics.median(heights)) if heights else 24.0

    # Cluster across all columns by shared vertical bands / anchor markers
    all_tagged = [
        (c_idx, rid, ln, bb, _extract_verse_anchor(ln.text))
        for c_idx, col in enumerate(non_empty_cols)
        for rid, ln, bb in col
    ]
    all_tagged.sort(key=lambda it: (0.5 * (it[3][1] + it[3][3]), it[0]))

    row_bands: list[dict[str, Any]] = []
    max_band_h = 2.2 * med_h
    for c_idx, rid, ln, bb, anchor in all_tagged:
        cy = 0.5 * float(bb[1] + bb[3])
        placed = False
        if anchor is not None:
            for band in reversed(row_bands):
                if abs(band["y_anchor"] - cy) <= 2.4 * med_h and band["anchors"].get(c_idx) is None:
                    if anchor in band["anchors"].values():
                        band["items"][c_idx].append((rid, ln, bb))
                        band["y_top"] = min(band["y_top"], bb[1])
                        band["y_bot"] = max(band["y_bot"], bb[3])
                        band["anchors"][c_idx] = anchor
                        placed = True
                        break
        if not placed and row_bands:
            prev = row_bands[-1]
            # Merge into the active band only when it sits on the band's fixed anchor line (or
            # overlaps its anchor box substantially) and the band stays at most ~2 lines tall;
            # merely touching boxes must not chain consecutive rows into one band.
            a_top, a_bot = prev["anchor_box"]
            ov = max(0, min(bb[3], a_bot) - max(bb[1], a_top))
            min_h = max(1.0, float(min(bb[3] - bb[1], a_bot - a_top)))
            near_anchor = abs(cy - prev["y_anchor"]) <= 0.72 * med_h or ov >= 0.5 * min_h
            new_h = max(prev["y_bot"], bb[3]) - min(prev["y_top"], bb[1])
            col_busy = bool(prev["items"][c_idx])
            same_line = abs(cy - prev["y_anchor"]) <= 0.45 * med_h
            if near_anchor and new_h <= max_band_h and (not col_busy or same_line):
                prev["items"][c_idx].append((rid, ln, bb))
                prev["y_top"] = min(prev["y_top"], bb[1])
                prev["y_bot"] = max(prev["y_bot"], bb[3])
                if anchor is not None:
                    prev["anchors"][c_idx] = anchor
                placed = True
        if not placed:
            row_bands.append(
                {
                    "y_top": bb[1],
                    "y_bot": bb[3],
                    "y_anchor": cy,
                    "anchor_box": (bb[1], bb[3]),
                    "items": [[] for _ in range(len(non_empty_cols))],
                    "anchors": ({c_idx: anchor} if anchor is not None else {}),
                }
            )
            row_bands[-1]["items"][c_idx].append((rid, ln, bb))

    # Count rows populated across >=2 columns vs single-column orphan rows
    aligned_pairs = sum(1 for b in row_bands if sum(1 for lst in b["items"] if lst) >= 2)
    sync_ratio = float(aligned_pairs) / float(max(1, len(row_bands)))
    anchor_matches = sum(
        1
        for b in row_bands
        if len(b["anchors"]) >= 2 and len(set(b["anchors"].values())) < len(b["anchors"])
    )

    # Plain two-column running text also has well-synchronized rows, so row sync alone is not
    # evidence of parallel (bilingual/commentary) columns.
    is_parallel = bool(script_divergent or anchor_matches >= 2)
    mode = "parallel" if is_parallel else "flowing"

    aligned_rows: list[dict[str, Any]] = []
    for r_idx, band in enumerate(row_bands):
        cols_out: list[dict[str, Any]] = []
        for c_idx, entries in enumerate(band["items"]):
            entries_sorted = sorted(entries, key=lambda it: (it[2][1], it[2][0]))
            cols_out.append(
                {
                    "col_index": c_idx,
                    "script": col_scripts[c_idx],
                    "region_ids": list(dict.fromkeys(it[0] for it in entries_sorted)),
                    "line_ids": [it[1].id for it in entries_sorted],
                    "text": " ".join(unicodedata.normalize("NFC", it[1].text or "").strip() for it in entries_sorted).strip(),
                }
            )
        anchors_vals = list(band["anchors"].values())
        aligned_rows.append(
            {
                "row_index": r_idx,
                "y_top": int(band["y_top"]),
                "y_bottom": int(band["y_bot"]),
                "anchor_marker": anchors_vals[0] if anchors_vals else None,
                "columns": cols_out,
            }
        )

    return {
        "page_id": page.id,
        "mode": mode,
        "columns_count": len(non_empty_cols),
        "column_bounds": col_bounds,
        "column_scripts": col_scripts,
        "sync_ratio": round(sync_ratio, 3),
        "script_divergent": script_divergent,
        "aligned_rows": aligned_rows,
    }


def format_parallel_markdown(report: dict[str, Any]) -> str:
    """Render aligned parallel columns as a GitHub-Flavored Markdown table."""
    rows = report.get("aligned_rows") or []
    ncols = int(report.get("columns_count") or 0)
    if not rows or ncols < 2:
        return ""
    scripts = report.get("column_scripts") or [f"Col {i + 1}" for i in range(ncols)]
    headers = [f"Колонка {i + 1} ({scripts[i]})" for i in range(ncols)]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * ncols) + " |",
    ]
    for r in rows:
        cells = [
            str(c.get("text") or "").replace("|", "\\|").replace("\n", " ").strip()
            for c in (r.get("columns") or [])
        ]
        while len(cells) < ncols:
            cells.append("")
        lines.append("| " + " | ".join(cells[:ncols]) + " |")
    return "\n".join(lines)


def format_parallel_tsv(report: dict[str, Any]) -> str:
    """Render aligned parallel columns as TSV."""
    rows = report.get("aligned_rows") or []
    ncols = int(report.get("columns_count") or 0)
    if not rows or ncols < 2:
        return ""
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter="\t")
    for r in rows:
        cells = [str(c.get("text") or "").replace("\n", " ").strip() for c in (r.get("columns") or [])]
        while len(cells) < ncols:
            cells.append("")
        writer.writerow(cells[:ncols])
    return buf.getvalue()


def analyze_medieval_page(
    page: Page,
    image: Image.Image | None = None,
) -> dict[str, Any]:
    """Run unified medieval layout analysis on a page (drop-capitals, vyaz, parallel columns, tables, notes)."""
    drop_capitals = detect_and_bind_drop_capitals(page, image=image)
    vyaz_headings = detect_vyaz_headings(page, image=image)
    parallel_columns = detect_and_align_parallel_columns(page)
    tables_rep = extract_page_tables(page, image=image)
    implicit_tables = detect_implicit_tables(page, image=image)
    note_links = link_page_notes(page)

    return {
        "page_id": page.id,
        "drop_capitals": drop_capitals,
        "vyaz_headings": vyaz_headings,
        "parallel_columns": parallel_columns,
        "tables": tables_rep["tables"],
        "implicit_tables": implicit_tables,
        "note_links": note_links,
        "summary": {
            "drop_capitals_count": len(drop_capitals),
            "vyaz_headings_count": len(vyaz_headings),
            "column_mode": parallel_columns["mode"],
            "columns_count": parallel_columns["columns_count"],
            "tables_count": tables_rep["tables_count"],
            "implicit_tables_count": len(implicit_tables),
            "marginalia_count": note_links["stats"]["marginalia_total"],
            "footnotes_count": note_links["stats"]["footnotes_total"],
        },
    }
