"""Independent missed-text and volume completeness checks for Typolith."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from typolith.engines.geometry import estimate_line_pitch_px, is_rubric_mask
from typolith.ir.models import Page, TextLine, TextRegion

_CYRILLIC_ORDER = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
_DECOR_TYPES = {"ornament", "separator"}
_BODY_EXCLUDE = {"header", "page-number", "marginalia", "ornament", "separator", "footnote"}
_HEADWORD_RE = re.compile(
    r"[А-Яа-яЁёІіѢѣѲѳѴѵЅѕѮѯѰѱѠѡѦѧѪѫ][А-Яа-яЁёІіѢѣѲѳѴѵЅѕѮѯѰѱѠѡѦѧѪѫ\-]{0,40}"
)
_PREREFORM_HEADWORD_MAP = {
    "і": "и",
    "ѣ": "е",
    "ѳ": "ф",
    "ѵ": "и",
    "ѕ": "з",
    "ѯ": "к",
    "ѱ": "п",
    "ѡ": "о",
    "ѧ": "я",
    "ѫ": "у",
}


def _card_id(page_id: str, kind: str, bbox: list[int]) -> str:
    x0, y0, x1, y1 = [int(v) for v in bbox]
    raw = f"{page_id}:{kind}:{x0 // 8}:{y0 // 8}:{x1 // 8}:{y1 // 8}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def _rect_poly(x0: int, y0: int, x1: int, y1: int) -> list[list[int]]:
    return [[int(x0), int(y0)], [int(x1), int(y0)], [int(x1), int(y1)], [int(x0), int(y1)]]


def _make_card(
    page_id: str,
    kind: str,
    severity: str,
    bbox: list[int],
    *,
    target_line_id: str | None = None,
    suggested_polygon: list[list[int]] | None = None,
    reason: str = "",
    ink_pixels: int = 0,
    is_cinnabar: bool = False,
    repeat_group_id: str | None = None,
    repeat_pages_count: int = 1,
    status: str = "open",
    note: str = "",
) -> dict[str, Any]:
    x0, y0, x1, y1 = [int(v) for v in bbox]
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    bbox = [x0, y0, x1, y1]
    return {
        "card_id": _card_id(page_id, kind, bbox),
        "page_id": page_id,
        "kind": kind,
        "severity": severity,
        "bbox": bbox,
        "target_line_id": target_line_id,
        "suggested_polygon": suggested_polygon or _rect_poly(x0, y0, x1, y1),
        "reason": reason,
        "ink_pixels": int(ink_pixels),
        "is_cinnabar": bool(is_cinnabar),
        "repeat_group_id": repeat_group_id,
        "repeat_pages_count": int(repeat_pages_count),
        "status": status,
        "note": str(note),
    }


def _points_bbox(points: list[Any]) -> tuple[int, int, int, int] | None:
    if not points:
        return None
    xs = [int(p[0]) for p in points]
    ys = [int(p[1]) for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def _line_bbox(ln: TextLine) -> tuple[int, int, int, int] | None:
    return _points_bbox(ln.polygon or ln.raw_polygon or ln.baseline)


def _region_bbox(region: TextRegion) -> tuple[int, int, int, int] | None:
    bb = _points_bbox(region.polygon)
    if bb is not None:
        return bb
    for ln in region.lines:
        bb = _line_bbox(ln)
        if bb is not None:
            return bb
    return None


def _clip_bbox(bb: tuple[int, int, int, int], w: int, h: int) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = bb
    return max(0, x0), max(0, y0), min(w - 1, x1), min(h - 1, y1)


def _expand_bbox(bb: tuple[int, int, int, int], px: int, py: int, w: int, h: int) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = bb
    return _clip_bbox((x0 - px, y0 - py, x1 + px, y1 + py), w, h)


def _mask_from_boxes(shape: tuple[int, int], boxes: list[tuple[int, int, int, int]]) -> np.ndarray:
    h, w = shape
    img = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(img)
    for x0, y0, x1, y1 in boxes:
        draw.rectangle([max(0, x0), max(0, y0), min(w - 1, x1), min(h - 1, y1)], fill=255)
    return np.asarray(img, dtype=bool)


def _iou(a: list[int], b: list[int]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix1 - ix0 + 1), max(0, iy1 - iy0 + 1)
    inter = float(iw * ih)
    area = float((a[2] - a[0] + 1) * (a[3] - a[1] + 1) + (b[2] - b[0] + 1) * (b[3] - b[1] + 1) - inter)
    return inter / area if area > 0 else 0.0


def _same_band_merge(a: list[int], b: list[int]) -> bool:
    ha, hb = a[3] - a[1] + 1, b[3] - b[1] + 1
    ov = max(0, min(a[3], b[3]) - max(a[1], b[1]) + 1)
    if ov < 0.5 * min(ha, hb):
        return False
    gap = max(a[0], b[0]) - min(a[2], b[2])
    return gap <= 18


def _dedupe_components(components: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for comp in sorted(components, key=lambda c: (c["bbox"][1], c["bbox"][0])):
        placed = False
        for prev in merged:
            if _iou(prev["bbox"], comp["bbox"]) > 0.4 or _same_band_merge(prev["bbox"], comp["bbox"]):
                a, b = prev["bbox"], comp["bbox"]
                prev["bbox"] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                prev["ink_pixels"] += int(comp["ink_pixels"])
                prev["is_cinnabar"] = bool(prev["is_cinnabar"] or comp["is_cinnabar"])
                placed = True
                break
        if not placed:
            merged.append(dict(comp))
    return merged


def _find_components(
    mask: np.ndarray,
    cin_mask: np.ndarray,
    *,
    downsample: int,
    filter_size: int,
    min_w: int,
    min_h: int,
    min_ink: int,
) -> list[dict[str, Any]]:
    h, w = mask.shape
    if not mask.any():
        return []
    img = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
    dilated = img.filter(ImageFilter.MaxFilter(filter_size))
    dw, dh = max(1, w // downsample), max(1, h // downsample)
    small = np.asarray(dilated.resize((dw, dh), Image.Resampling.BOX)) > 12
    active = {(int(y), int(x)) for y, x in np.argwhere(small)}
    seen: set[tuple[int, int]] = set()
    scale_x = w / float(dw)
    scale_y = h / float(dh)
    out: list[dict[str, Any]] = []
    for start in list(active):
        if start in seen:
            continue
        stack = [start]
        seen.add(start)
        cells: list[tuple[int, int]] = []
        while stack:
            y, x = stack.pop()
            cells.append((y, x))
            for nb in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if nb in active and nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        miny = max(0, int(min(c[0] for c in cells) * scale_y) - 1)
        maxy = min(h, int((max(c[0] for c in cells) + 1) * scale_y) + 2)
        minx = max(0, int(min(c[1] for c in cells) * scale_x) - 1)
        maxx = min(w, int((max(c[1] for c in cells) + 1) * scale_x) + 2)
        sub = mask[miny:maxy, minx:maxx]
        ys, xs = np.nonzero(sub)
        if len(xs) == 0:
            continue
        tx0, ty0 = minx + int(xs.min()), miny + int(ys.min())
        tx1, ty1 = minx + int(xs.max()), miny + int(ys.max())
        bw, bh = tx1 - tx0 + 1, ty1 - ty0 + 1
        if bw < min_w or bh < min_h or bh > 0.45 * h:
            continue
        ink = int(len(xs))
        cin_ink = int(cin_mask[ty0:ty1 + 1, tx0:tx1 + 1].sum())
        is_cin = cin_ink >= max(6, int(0.15 * ink))
        if ink < (22 if is_cin else min_ink):
            continue
        out.append({"bbox": [tx0, ty0, tx1, ty1], "ink_pixels": ink, "is_cinnabar": is_cin})
    return out


def _hairline_or_border(comp: dict[str, Any], shape: tuple[int, int]) -> bool:
    x0, y0, x1, y1 = comp["bbox"]
    h, w = shape
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    ink = int(comp["ink_pixels"])
    touches = x0 <= 2 or y0 <= 2 or x1 >= w - 3 or y1 >= h - 3
    if touches and min(bw, bh) <= 3 and ink < 25:
        return True
    fill = ink / float(max(1, bw * bh))
    return touches and fill > 0.94 and min(bw, bh) <= 2


def _kind_for_component(comp: dict[str, Any], shape: tuple[int, int]) -> str:
    if comp["is_cinnabar"]:
        return "cinnabar"
    h, w = shape
    x0, y0, x1, y1 = comp["bbox"]
    bw = x1 - x0 + 1
    if (x0 <= 0.08 * w or x1 >= 0.92 * w) and bw <= 0.30 * w:
        return "marginalia"
    return "missed_line"


def _body_lines(page: Page) -> list[tuple[TextLine, str]]:
    out: list[tuple[TextLine, str]] = []
    for region in page.regions:
        if region.region_type in _BODY_EXCLUDE:
            continue
        for ln in region.lines:
            if ln.text.strip():
                out.append((ln, region.region_type))
    return out


def _base_word(word: str) -> str:
    norm = unicodedata.normalize("NFD", word)
    stripped = "".join(ch for ch in norm if not unicodedata.combining(ch)).lower()
    return "".join(_PREREFORM_HEADWORD_MAP.get(ch, ch) for ch in stripped)


def _first_headword(page: Page) -> tuple[str, TextLine] | None:
    fallback: tuple[str, TextLine] | None = None
    for ln, _ in _body_lines(page):
        words = list(_HEADWORD_RE.finditer(ln.text))
        for m in words:
            word = m.group(0)
            if fallback is None:
                fallback = (word, ln)
            bold = any(sp.kind == "bold" and sp.offset <= m.start() < sp.offset + sp.length for sp in ln.styles)
            if word[:1].isupper() or bold:
                return word, ln
    return fallback


def _last_bold_headword(page: Page) -> tuple[str, TextLine] | None:
    for ln, _ in reversed(_body_lines(page)):
        for m in reversed(list(_HEADWORD_RE.finditer(ln.text))):
            bold = any(sp.kind == "bold" and sp.offset <= m.start() < sp.offset + sp.length for sp in ln.styles)
            if bold:
                return m.group(0), ln
    return None


def _terminal_punct(text: str) -> bool:
    return bool(re.search(r"[.!?:;—)]\s*$", text or ""))


def detect_page_missed_text(
    page: Page,
    image: Image.Image,
    *,
    decisions: dict[str, dict] | None = None,
) -> list[dict[str, Any]]:
    """Detect missed lines, cinnabar, empty blocks, baseline gaps, and clipped edges on one page."""
    arr = np.asarray(image.convert("RGB"))
    h, w = arr.shape[:2]
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    paper = float(np.percentile(lum, 86))
    p5 = float(np.percentile(lum, 5))
    thr = max(20.0, 0.24 * max(40.0, paper - p5))
    dark_ink = (paper - lum) >= thr
    r = arr[:, :, 0].astype(np.int16)
    g = arr[:, :, 1].astype(np.int16)
    b = arr[:, :, 2].astype(np.int16)
    red_excess = (r - np.maximum(g, b) >= 22) & (r >= 75) & ((paper - lum) >= 12.0)
    cin_mask = is_rubric_mask(arr) | red_excess
    fg = dark_ink | cin_mask

    recognized_boxes: list[tuple[int, int, int, int]] = []
    for region in page.regions:
        if region.region_type in _DECOR_TYPES:
            bb = _region_bbox(region)
            if bb is not None:
                recognized_boxes.append(_expand_bbox(bb, 4, 4, w, h))
        for ln in region.lines:
            if ln.text.strip():
                bb = _line_bbox(ln)
                if bb is not None:
                    recognized_boxes.append(_expand_bbox(bb, 4, 4, w, h))

    recognized = _mask_from_boxes((h, w), recognized_boxes)
    residual = fg & ~recognized
    components = _find_components(
        residual, cin_mask, downsample=4, filter_size=9, min_w=28, min_h=10, min_ink=35
    )
    components = [c for c in components if not _hairline_or_border(c, (h, w))]
    covered = _mask_from_boxes((h, w), [_expand_bbox(tuple(c["bbox"]), 2, 2, w, h) for c in components])
    residual2 = residual & ~covered
    components += _find_components(
        residual2, cin_mask, downsample=2, filter_size=5, min_w=14, min_h=9, min_ink=18
    )
    components = _dedupe_components([c for c in components if not _hairline_or_border(c, (h, w))])

    cards: list[dict[str, Any]] = []
    for comp in components:
        kind = _kind_for_component(comp, (h, w))
        ink = int(comp["ink_pixels"])
        sev = "high" if ink >= 450 else ("medium" if ink >= 90 else "low")
        cards.append(
            _make_card(
                page.id,
                kind,
                sev,
                comp["bbox"],
                reason=f"Unrecognized {kind.replace('_', ' ')} ink outside segmented text.",
                ink_pixels=ink,
                is_cinnabar=bool(comp["is_cinnabar"]),
            )
        )

    for region in page.regions:
        if region.region_type in _DECOR_TYPES:
            continue
        region_bb = _region_bbox(region)
        if not region.lines and region_bb is not None:
            x0, y0, x1, y1 = _clip_bbox(region_bb, w, h)
            ink = int(fg[y0:y1 + 1, x0:x1 + 1].sum())
            if ink >= 40:
                cards.append(
                    _make_card(
                        page.id, "empty_block", "medium", [x0, y0, x1, y1],
                        reason="Empty text region contains visible ink.",
                        ink_pixels=ink,
                    )
                )
        for ln in region.lines:
            if ln.text.strip():
                continue
            bb = _line_bbox(ln) or region_bb
            if bb is None:
                continue
            x0, y0, x1, y1 = _clip_bbox(bb, w, h)
            if y1 <= y0:
                y0, y1 = max(0, y0 - 5), min(h - 1, y1 + 5)
            ink = int(fg[y0:y1 + 1, x0:x1 + 1].sum())
            if ink >= 20:
                cards.append(
                    _make_card(
                        page.id, "empty_block", "medium", [x0, y0, x1, y1],
                        target_line_id=ln.id,
                        reason="Line has no recognized text but contains ink.",
                        ink_pixels=ink,
                    )
                )

    body = sorted(_body_lines(page), key=lambda item: sum(p[1] for p in (item[0].baseline or item[0].polygon or [(0, 0)])) / max(1, len(item[0].baseline or item[0].polygon or [(0, 0)])))
    pitch = estimate_line_pitch_px([ln.baseline for ln, _ in body if ln.baseline]) or 28.0
    for (prev_ln, _), (next_ln, _) in zip(body, body[1:]):
        pb, nb = _line_bbox(prev_ln), _line_bbox(next_ln)
        if pb is None or nb is None:
            continue
        pcy = (pb[1] + pb[3]) / 2.0
        ncy = (nb[1] + nb[3]) / 2.0
        dy = ncy - pcy
        if dy <= 1.75 * pitch:
            continue
        ox0, ox1 = max(pb[0], nb[0]), min(pb[2], nb[2])
        if ox1 <= ox0:
            continue
        gy0 = max(0, int(pcy + 0.35 * pitch))
        gy1 = min(h - 1, int(ncy - 0.35 * pitch))
        if gy1 <= gy0:
            continue
        ink = int(residual[gy0:gy1 + 1, ox0:ox1 + 1].sum())
        if ink < 30:
            continue
        cards.append(
            _make_card(
                page.id, "baseline_gap", "high", [ox0, gy0, ox1, gy1],
                target_line_id=prev_ln.id,
                reason=f"Unrecognized ink in baseline gap ({ink} px, pitch {pitch:.1f}px).",
                ink_pixels=ink,
            )
        )

    for ln, _ in _body_lines(page):
        bb = _line_bbox(ln)
        if bb is None:
            continue
        x0, y0, x1, y1 = bb
        if y1 - y0 < 4:
            y0, y1 = max(0, y0 - 6), min(h - 1, y1 + 6)
        left0, left1 = max(0, x0 - 20), max(0, x0 - 2)
        right0, right1 = min(w, x1 + 3), min(w, x1 + 23)
        left_extent = right_extent = None
        if left1 > left0:
            strip = fg[y0:y1 + 1, left0:left1]
            cols = strip.sum(axis=0)
            nz = np.flatnonzero(cols >= 2)
            if len(nz) and (x0 - 2 - (left0 + int(nz[0]))) >= 6 and int(strip.sum()) >= 18:
                left_extent = left0 + int(nz[0])
        if right1 > right0:
            strip = fg[y0:y1 + 1, right0:right1]
            cols = strip.sum(axis=0)
            nz = np.flatnonzero(cols >= 2)
            if len(nz) and ((right0 + int(nz[-1])) - (x1 + 2)) >= 6 and int(strip.sum()) >= 18:
                right_extent = right0 + int(nz[-1])
        dense = int(fg[y0:y1 + 1, max(0, x0):min(w, x1 + 1)].sum()) >= 25
        touches = (x0 <= 2 or x1 >= w - 3) and dense
        if left_extent is None and right_extent is None and not touches:
            continue
        nx0 = min(x0, left_extent) if left_extent is not None else x0
        nx1 = max(x1, right_extent) if right_extent is not None else x1
        box = [max(0, nx0 - 1), y0, min(w - 1, nx1 + 1), y1]
        cards.append(
            _make_card(
                page.id, "clipped_edge", "medium", box,
                target_line_id=ln.id,
                suggested_polygon=_rect_poly(box[0], box[1], box[2], box[3]),
                reason="Ink extends beyond the recognized line polygon / image edge.",
                ink_pixels=int(fg[box[1]:box[3] + 1, box[0]:box[2] + 1].sum()),
            )
        )

    if decisions:
        for card in cards:
            decision = decisions.get(card["card_id"])
            status = decision.get("status") if isinstance(decision, dict) else decision
            if status:
                card["status"] = str(status)
            if isinstance(decision, dict) and decision.get("note"):
                card["note"] = str(decision.get("note") or "")
            else:
                card.setdefault("note", "")

    # Populate nearest neighbor line for optional "expand" action on disconnected components.
    all_lines_boxes = [
        (ln.id, _line_bbox(ln))
        for region in page.regions
        for ln in region.lines
        if ln.text.strip() and _line_bbox(ln) is not None
    ]
    for card in cards:
        if card.get("target_line_id") is not None:
            card.setdefault("expand_polygon", card["suggested_polygon"])
            continue
        cx0, cy0, cx1, cy1 = card["bbox"]
        best_dist = 1e9
        best_pair: tuple[str, tuple[int, int, int, int]] | None = None
        for lid, lbb in all_lines_boxes:
            assert lbb is not None
            lx0, ly0, lx1, ly1 = lbb
            y_ov = max(0, min(cy1, ly1) - max(cy0, ly0))
            x_ov = max(0, min(cx1, lx1) - max(cx0, lx0))
            dx = max(0, max(cx0, lx0) - min(cx1, lx1))
            dy = max(0, max(cy0, ly0) - min(cy1, ly1))
            if (y_ov >= 6 and dx <= 60) or (x_ov >= 20 and dy <= 16):
                dist = dx + dy
                if dist < best_dist:
                    best_dist = dist
                    best_pair = (lid, lbb)
        if best_pair is not None:
            lid, lbb = best_pair
            card["target_line_id"] = lid
            card["expand_polygon"] = _rect_poly(
                min(cx0, lbb[0]),
                min(cy0, lbb[1]),
                max(cx1, lbb[2]),
                max(cy1, lbb[3]),
            )

    cards.sort(key=lambda c: (c["bbox"][1], c["bbox"][0], c["kind"], c["card_id"]))
    return cards


def _card_norm(card: dict[str, Any], page: Page) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = card["bbox"]
    w, h = max(1, page.width), max(1, page.height)
    return (
        (x0 + x1) / 2.0 / w,
        (y0 + y1) / 2.0 / h,
        (x1 - x0 + 1) / float(w),
        (y1 - y0 + 1) / float(h),
    )


def _decorative_repeat_candidate(card: dict[str, Any], page: Page) -> bool:
    if card["kind"] == "marginalia" or card["kind"] in {"dict_cross_page", "dict_chain_break"}:
        return False
    x0, y0, x1, y1 = card["bbox"]
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    w, h = max(1, page.width), max(1, page.height)
    top_bottom = ((y0 + y1) / 2.0 <= 0.14 * h or (y0 + y1) / 2.0 >= 0.86 * h) and bw >= 0.22 * w
    border_like = (bw >= 0.45 * w and bh <= 0.13 * h) or (bh >= 0.45 * h and bw <= 0.13 * w)
    return top_bottom or border_like


def detect_project_missed_text(
    project_pages_and_images: list[tuple[Page, Image.Image | None]],
    *,
    is_dictionary: bool = False,
    decisions: dict[str, dict] | None = None,
) -> dict[str, Any]:
    """Run per-page missed-text detection plus dictionary continuity and repeat-frame grouping."""
    pages = [p for p, _ in project_pages_and_images]
    cards: list[dict[str, Any]] = []
    for page, image in project_pages_and_images:
        if image is not None:
            cards.extend(detect_page_missed_text(page, image, decisions=decisions))

    page_by_id = {p.id: p for p in pages}
    auto_dict = is_dictionary or any(
        any(sp.kind == "bold" for ln in r.lines for sp in ln.styles)
        for p in pages for r in p.regions
    )
    if auto_dict or len(pages) >= 3:
        for idx in range(1, len(pages)):
            prev, cur = pages[idx - 1], pages[idx]
            prev_body, cur_body = _body_lines(prev), _body_lines(cur)
            if prev_body and cur_body:
                last_text = prev_body[-1][0].text.strip()
                first_line = cur_body[0][0]
                first_text = first_line.text.lstrip()
                if (
                    len(last_text) >= 15
                    and not _terminal_punct(last_text)
                    and first_text
                    and first_text[0].islower()
                ):
                    bb = _line_bbox(first_line)
                    if bb is not None:
                        box = _clip_bbox(bb, cur.width, cur.height)
                        cards.append(
                            _make_card(
                                cur.id, "dict_cross_page", "high", list(box),
                                target_line_id=first_line.id,
                                reason="Dictionary article appears to continue from the previous page.",
                            )
                        )
            if auto_dict:
                prev_word = _last_bold_headword(prev) or _first_headword(prev)
                cur_word = _first_headword(cur)
                if prev_word and cur_word:
                    pch, cch = _base_word(prev_word[0])[:1], _base_word(cur_word[0])[:1]
                    if pch in _CYRILLIC_ORDER and cch in _CYRILLIC_ORDER:
                        if _CYRILLIC_ORDER.index(cch) < _CYRILLIC_ORDER.index(pch):
                            bb = _line_bbox(cur_word[1])
                            if bb is not None:
                                box = _clip_bbox(bb, cur.width, cur.height)
                                cards.append(
                                    _make_card(
                                        cur.id, "dict_chain_break", "high", list(box),
                                        target_line_id=cur_word[1].id,
                                        reason=f"Headword order jumps backwards: {prev_word[0]} -> {cur_word[0]}.",
                                    )
                                )

    groups: list[list[tuple[dict[str, Any], Page]]] = []
    used: set[int] = set()
    for i, card in enumerate(cards):
        if i in used:
            continue
        page = page_by_id.get(card["page_id"])
        if page is None or not _decorative_repeat_candidate(card, page):
            continue
        norm = _card_norm(card, page)
        group = [(card, page)]
        used.add(i)
        seen_pages = {page.id}
        for j in range(i + 1, len(cards)):
            if j in used:
                continue
            other = cards[j]
            op = page_by_id.get(other["page_id"])
            if op is None or op.id in seen_pages or not _decorative_repeat_candidate(other, op):
                continue
            onorm = _card_norm(other, op)
            if all(abs(norm[k] - onorm[k]) <= 0.045 for k in range(4)):
                group.append((other, op))
                used.add(j)
                seen_pages.add(op.id)
        if len(seen_pages) >= 3:
            groups.append(group)

    for gidx, group in enumerate(groups):
        rgid = f"rg_{gidx:03d}"
        for card, _ in group:
            card["repeat_group_id"] = rgid
            card["repeat_pages_count"] = len({p.id for _, p in group})

    if decisions:
        for card in cards:
            decision = decisions.get(card["card_id"])
            status = decision.get("status") if isinstance(decision, dict) else decision
            if status:
                card["status"] = str(status)
            if isinstance(decision, dict) and decision.get("note"):
                card["note"] = str(decision.get("note") or "")
            else:
                card.setdefault("note", "")

    pages_count = len(pages)
    total_lines = sum(len(r.lines) for p in pages for r in p.regions)
    verified_lines = sum(1 for p in pages for r in p.regions for ln in r.lines if ln.status == "verified")
    by_kind: dict[str, int] = {}
    by_status: dict[str, int] = {}
    for card in cards:
        by_kind[card["kind"]] = by_kind.get(card["kind"], 0) + 1
        by_status[card["status"]] = by_status.get(card["status"], 0) + 1
    report = {
        "cards": cards,
        "pages_count": pages_count,
        "total_lines": total_lines,
        "verified_lines": verified_lines,
        "is_dictionary": auto_dict or is_dictionary,
        "summary": {"cards_total": len(cards), "by_kind": by_kind, "by_status": by_status},
    }
    report["completeness"] = compute_volume_completeness_from_report(report)
    return report


def _decisions_path(project: Any) -> Path:
    root = Path(getattr(project, "root", Path(".")))
    return root / "models" / "missed_text_decisions.json"


def load_decisions(project: Any) -> dict[str, dict]:
    """Load persisted missed-text card decisions for a project."""
    path = _decisions_path(project)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def save_decisions(project: Any, decisions: dict[str, dict]) -> Path:
    """Persist missed-text card decisions, creating the project models directory."""
    path = _decisions_path(project)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(decisions, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _resolve_status(action: str) -> str:
    return {"add_line": "add_line", "expand": "expand", "graphics": "graphics", "exclude": "excluded", "unclear": "unclear"}[action]


def apply_missed_text_action(
    project: Any,
    *,
    card: dict[str, Any],
    action: Literal["add_line", "expand", "graphics", "exclude", "unclear"],
    apply_to_group: bool = False,
    all_cards: list[dict] | None = None,
    ocr_fn: Callable | None = None,
    note: str = "",
) -> dict[str, Any]:
    """Apply a UI action to a missed-text card and persist the decision."""
    status = _resolve_status(action)
    page_id = str(card["page_id"])
    targets = [card]
    if apply_to_group and action in {"graphics", "exclude", "unclear"} and card.get("repeat_group_id") and all_cards:
        targets = [c for c in all_cards if c.get("repeat_group_id") == card["repeat_group_id"]]

    new_line_id: str | None = None
    if action == "add_line":
        poly = [tuple(p) for p in card["suggested_polygon"]]
        new_line = project.add_line(page_id=page_id, polygon=poly, text="")
        if isinstance(new_line, dict):
            new_line_id = new_line.get("id")
        else:
            new_line_id = getattr(new_line, "id", None)
        if ocr_fn is not None and new_line_id:
            ocr_fn(page_id, new_line_id)
    elif action == "expand":
        target_id = card.get("target_line_id")
        if target_id:
            poly_raw = card.get("expand_polygon") or card["suggested_polygon"]
            poly = [tuple(p) for p in poly_raw]
            project.update_line_geometry(page_id=page_id, line_id=target_id, polygon=poly)
            if ocr_fn is not None:
                ocr_fn(page_id, target_id)

    decisions = load_decisions(project)
    note_text = str(note).strip()
    for target in targets:
        target["status"] = status
        target["note"] = note_text
        decisions[str(target["card_id"])] = {
            "status": status,
            "action": action,
            "page_id": target["page_id"],
            "note": note_text,
        }
    save_decisions(project, decisions)
    return {
        "card_id": card["card_id"],
        "status": status,
        "affected": [t["card_id"] for t in targets],
        "target_line_id": new_line_id or card.get("target_line_id"),
    }


def compute_volume_completeness(
    pages_count: int,
    total_lines: int,
    verified_lines: int,
    cards: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute volume-level handover completeness from cards and line counts."""
    open_missed_count = sum(1 for c in cards if c.get("status") == "open")
    unclear_count = sum(1 for c in cards if c.get("status") == "unclear")
    resolved_count = sum(1 for c in cards if c.get("status") in {"add_line", "expand"})
    graphics_count = sum(1 for c in cards if c.get("status") == "graphics")
    excluded_count = sum(1 for c in cards if c.get("status") == "excluded")
    lines_total = max(0, int(total_lines))
    completeness_pct = round(
        100.0 * lines_total / max(1, lines_total + open_missed_count + unclear_count), 2
    )
    verified_coverage_pct = round(
        100.0 * int(verified_lines) / max(1, lines_total + open_missed_count + unclear_count), 2
    )
    exclusions = [
        {
            "card_id": c.get("card_id"),
            "page_id": c.get("page_id"),
            "kind": c.get("kind"),
            "status": c.get("status"),
            "bbox": list(c.get("bbox") or []),
            "reason": str(c.get("reason") or ""),
            "note": str(c.get("note") or ""),
        }
        for c in sorted(
            (c for c in cards if c.get("status") in {"excluded", "graphics", "unclear"}),
            key=lambda c: (str(c.get("page_id") or ""), str(c.get("card_id") or "")),
        )
    ]
    return {
        "pages_total": int(pages_count),
        "lines_total": lines_total,
        "verified_lines": int(verified_lines),
        "open_missed_count": open_missed_count,
        "unclear_count": unclear_count,
        "resolved_count": resolved_count,
        "graphics_count": graphics_count,
        "excluded_count": excluded_count,
        "completeness_pct": completeness_pct,
        "verified_coverage_pct": verified_coverage_pct,
        "exclusions": exclusions,
        "ready_for_handover": open_missed_count == 0 and unclear_count == 0,
    }


def compute_volume_completeness_from_report(report: dict[str, Any]) -> dict[str, Any]:
    """Convenience wrapper for computing completeness from a project detection report."""
    return compute_volume_completeness(
        int(report.get("pages_count", report.get("pages_total", 0))),
        int(report.get("total_lines", report.get("lines_total", 0))),
        int(report.get("verified_lines", 0)),
        list(report.get("cards", [])),
    )
