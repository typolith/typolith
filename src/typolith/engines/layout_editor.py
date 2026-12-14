"""Manual layout editor preserving proofread text."""

from __future__ import annotations

from typing import Any

from typolith.ir.models import Page, Point, TextLine, TextRegion

VALID_REGION_TYPES = (
    "paragraph",
    "heading",
    "header",
    "page-number",
    "marginalia",
    "footnote",
    "drop-capital",
    "ornament",
    "table",
    "separator",
    "catchword",
    "other",
)


def _clamp_points(points: list[tuple[int, int]], width: int, height: int) -> list[Point]:
    """Clamp points to page bounds as integer pairs."""
    return [
        (max(0, min(width, int(x))), max(0, min(height, int(y))))
        for x, y in points
    ]


def _bbox(points: list[Point]) -> tuple[int, int, int, int] | None:
    """Return (x0, y0, x1, y1) for points, or None when empty."""
    if not points:
        return None
    xs = [int(p[0]) for p in points]
    ys = [int(p[1]) for p in points]
    return (min(xs), min(ys), max(xs), max(ys))


def _line_bbox(line: TextLine) -> tuple[int, int, int, int] | None:
    """Line bounding box from polygon, falling back to baseline."""
    box = _bbox(line.polygon)
    if box is not None:
        return box
    return _bbox(line.baseline)


def _iou(
    a: tuple[int, int, int, int] | None,
    b: tuple[int, int, int, int] | None,
) -> float:
    """Intersection over union of two bounding boxes."""
    if a is None or b is None:
        return 0.0
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = float(iw * ih)
    area_a = float(max(0, a[2] - a[0]) * max(0, a[3] - a[1]))
    area_b = float(max(0, b[2] - b[0]) * max(0, b[3] - b[1]))
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def _overlap_area(
    a: tuple[int, int, int, int] | None,
    b: tuple[int, int, int, int] | None,
) -> float:
    """Area of intersection between two bounding boxes."""
    if a is None or b is None:
        return 0.0
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return float(iw * ih)


def _anchor_y(line: TextLine, box: tuple[int, int, int, int]) -> float:
    """Vertical anchor from baseline points or box center."""
    if line.baseline:
        return sum(int(p[1]) for p in line.baseline) / len(line.baseline)
    return (box[1] + box[3]) / 2.0


def _line_match_score(old_line: TextLine, new_line: TextLine) -> float:
    """Score line similarity from IoU, horizontal overlap, and vertical proximity."""
    old_box = _line_bbox(old_line)
    new_box = _line_bbox(new_line)
    if old_box is None or new_box is None:
        return 0.0
    iou = _iou(old_box, new_box)
    old_w = max(1, old_box[2] - old_box[0])
    new_w = max(1, new_box[2] - new_box[0])
    x_overlap = max(0, min(old_box[2], new_box[2]) - max(old_box[0], new_box[0]))
    h_overlap = x_overlap / max(1, min(old_w, new_w))
    old_h = max(1, old_box[3] - old_box[1])
    new_h = max(1, new_box[3] - new_box[1])
    v_dist = abs(_anchor_y(old_line, old_box) - _anchor_y(new_line, new_box))
    v_prox = max(0.0, 1.0 - v_dist / max(1.0, float(max(old_h, new_h))))
    return 0.55 * iou + 0.15 * h_overlap + 0.30 * v_prox


def _region_bbox(region: TextRegion) -> tuple[int, int, int, int] | None:
    """Region bounding box from polygon, falling back to its lines."""
    box = _bbox(region.polygon)
    if box is not None:
        return box
    pts = [p for ln in region.lines for p in (ln.polygon or ln.baseline)]
    return _bbox(pts)


def _unique_region_id(base: str, existing: set[str]) -> str:
    """Return a region id not present in existing."""
    if base not in existing:
        return base
    candidate = f"{base}_preserved"
    suffix = 1
    while candidate in existing:
        suffix += 1
        candidate = f"{base}_preserved_{suffix}"
    return candidate


def _transfer_text_fields(old_line: TextLine, new_line: TextLine) -> None:
    """Copy proofread text fields from old line onto new line."""
    new_line.text = old_line.text
    new_line.status = old_line.status
    new_line.conf = old_line.conf
    new_line.hypotheses = [h.model_copy(deep=True) for h in old_line.hypotheses]
    new_line.styles = [s.model_copy(deep=True) for s in old_line.styles]
    new_line.lexical_edits = [e.model_copy(deep=True) for e in old_line.lexical_edits]
    new_line.review_spans = [r.model_copy(deep=True) for r in old_line.review_spans]
    new_line.char_positions = (
        list(old_line.char_positions) if old_line.char_positions is not None else None
    )
    new_line.baseline_ocr = old_line.baseline_ocr
    new_line.last_edit_origin = old_line.last_edit_origin


def match_lines_preserve_text(
    old_page: Page,
    new_regions: list[TextRegion],
    *,
    protect_verified: bool = True,
    iou_threshold: float = 0.20,
) -> tuple[list[TextRegion], dict[str, Any]]:
    """Match new layout lines to old text and preserve verified edits."""
    merged_regions = [region.model_copy(deep=True) for region in new_regions]

    old_lines: list[tuple[TextLine, TextRegion]] = []
    for region in old_page.regions:
        for line in region.lines:
            if (
                line.text.strip() != ""
                or line.status == "verified"
                or line.last_edit_origin == "user"
            ):
                old_lines.append((line, region))

    new_refs: list[tuple[int, int]] = []
    for ri, region in enumerate(merged_regions):
        for li in range(len(region.lines)):
            new_refs.append((ri, li))

    scores: list[tuple[float, int, int]] = []
    for oi, (old_line, _old_region) in enumerate(old_lines):
        for ni, (ri, li) in enumerate(new_refs):
            new_line = merged_regions[ri].lines[li]
            score = _line_match_score(old_line, new_line)
            if score >= iou_threshold:
                scores.append((score, oi, ni))
    scores.sort(key=lambda item: item[0], reverse=True)

    used_old: set[int] = set()
    used_new: set[int] = set()
    matched_lines = 0
    preserved_verified_lines = 0
    preserved_edited_lines = 0

    for _score, oi, ni in scores:
        if oi in used_old or ni in used_new:
            continue
        used_old.add(oi)
        used_new.add(ni)
        old_line = old_lines[oi][0]
        ri, li = new_refs[ni]
        _transfer_text_fields(old_line, merged_regions[ri].lines[li])
        matched_lines += 1
        if old_line.status == "verified":
            preserved_verified_lines += 1
        if old_line.last_edit_origin == "user":
            preserved_edited_lines += 1

    preserved_unmatched_verified = 0
    for oi, (old_line, old_region) in enumerate(old_lines):
        if oi in used_old:
            continue
        is_verified = old_line.status == "verified"
        is_edited = old_line.last_edit_origin == "user"
        if not (is_verified or is_edited):
            continue
        if not protect_verified:
            continue
        clone = old_line.model_copy(deep=True)
        old_box = _region_bbox(old_region)
        best_region: TextRegion | None = None
        best_overlap = 0.0
        for region in merged_regions:
            overlap = _overlap_area(old_box, _region_bbox(region))
            if overlap > best_overlap:
                best_overlap = overlap
                best_region = region
        if best_region is not None:
            best_region.lines.append(clone)
        else:
            existing_ids = {region.id for region in merged_regions}
            preserved_region = TextRegion(
                id=_unique_region_id(old_region.id or "preserved", existing_ids),
                reading_order=len(merged_regions),
                region_type=old_region.region_type,
                polygon=list(old_region.polygon),
                lines=[clone],
            )
            merged_regions.append(preserved_region)
        preserved_unmatched_verified += 1
        if is_verified:
            preserved_verified_lines += 1
        if is_edited:
            preserved_edited_lines += 1

    line_index = 0
    for ri, region in enumerate(merged_regions):
        region.reading_order = ri
        for line in region.lines:
            line.reading_order = line_index
            line_index += 1

    summary = {
        "matched_lines": matched_lines,
        "preserved_verified_lines": preserved_verified_lines,
        "preserved_edited_lines": preserved_edited_lines,
        "preserved_unmatched_verified": preserved_unmatched_verified,
    }
    return merged_regions, summary


def _fill_empty_region_polygons(regions: list[TextRegion], width: int, height: int) -> None:
    """Set region polygons to line bounds only when currently empty."""
    for region in regions:
        if region.polygon:
            continue
        pts = [p for line in region.lines for p in (line.polygon or line.baseline)]
        box = _bbox(pts)
        if box is None:
            continue
        x0, y0, x1, y1 = box
        region.polygon = _clamp_points(
            [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], width, height
        )


def apply_layout_patch(
    page: Page,
    *,
    region_updates: list[dict[str, Any]] | None = None,
    line_updates: list[dict[str, Any]] | None = None,
    region_order: list[str] | None = None,
    line_order: list[str] | None = None,
) -> tuple[Page, dict[str, Any]]:
    """Apply geometry, type, membership, and order updates without touching text."""
    before_snapshot = {
        line.id: (
            line.text,
            line.status,
            line.conf,
            line.baseline_ocr,
            line.last_edit_origin,
            len(line.hypotheses),
        )
        for region in page.regions
        for line in region.lines
    }

    patched = page.model_copy(deep=True)
    width, height = patched.width, patched.height
    region_by_id = {region.id: region for region in patched.regions}
    line_index: dict[str, tuple[TextRegion, TextLine]] = {}
    for region in patched.regions:
        for line in region.lines:
            line_index[line.id] = (region, line)

    updated_regions = 0
    for update in region_updates or []:
        region_id = update["region_id"]
        if region_id not in region_by_id:
            raise KeyError(region_id)
        region = region_by_id[region_id]
        polygon = update.get("polygon")
        if polygon is not None:
            if len(polygon) < 3:
                raise ValueError("region polygon requires at least 3 points")
            region.polygon = _clamp_points(polygon, width, height)
        region_type = update.get("region_type")
        if region_type is not None:
            if region_type not in VALID_REGION_TYPES:
                raise ValueError(f"invalid region_type: {region_type}")
            region.region_type = region_type
        updated_regions += 1

    updated_lines = 0
    for update in line_updates or []:
        line_id = update["line_id"]
        if line_id not in line_index:
            raise KeyError(line_id)
        source_region, line = line_index[line_id]
        polygon = update.get("polygon")
        if polygon is not None:
            if len(polygon) < 3:
                raise ValueError("line polygon requires at least 3 points")
            line.polygon = _clamp_points(polygon, width, height)
        baseline = update.get("baseline")
        if baseline is not None:
            if len(baseline) < 2:
                raise ValueError("line baseline requires at least 2 points")
            line.baseline = _clamp_points(baseline, width, height)
        target_region_id = update.get("region_id")
        if target_region_id is not None:
            if target_region_id not in region_by_id:
                raise KeyError(target_region_id)
            target_region = region_by_id[target_region_id]
            if target_region is not source_region:
                source_region.lines = [
                    existing for existing in source_region.lines if existing.id != line_id
                ]
                target_region.lines.append(line)
                line_index[line_id] = (target_region, line)
        updated_lines += 1

    if region_order is not None:
        if len(set(region_order)) != len(region_order):
            raise ValueError("duplicate region_id in region_order")
        for region_id in region_order:
            if region_id not in region_by_id:
                raise ValueError(f"unknown region_id: {region_id}")
        specified = set(region_order)
        ordered_regions = [region_by_id[rid] for rid in region_order]
        ordered_regions.extend(
            region for region in patched.regions if region.id not in specified
        )
        for index, region in enumerate(ordered_regions):
            region.reading_order = index
        patched.regions = ordered_regions

    if line_order is not None:
        if len(set(line_order)) != len(line_order):
            raise ValueError("duplicate line_id in line_order")
        ordered_regions = sorted(patched.regions, key=lambda region: region.reading_order)
        line_by_id = {
            line.id: line for region in ordered_regions for line in region.lines
        }
        for line_id in line_order:
            if line_id not in line_by_id:
                raise ValueError(f"unknown line_id: {line_id}")
        requested = set(line_order)
        all_ids = [
            line.id for region in ordered_regions for line in region.lines
        ]
        remaining = [line_id for line_id in all_ids if line_id not in requested]
        final_ids = list(line_order) + remaining
        capacities = [len(region.lines) for region in ordered_regions]
        cursor = 0
        for region, capacity in zip(ordered_regions, capacities):
            region.lines = [
                line_by_id[line_id]
                for line_id in final_ids[cursor : cursor + capacity]
            ]
            cursor += capacity

    ordered_regions = sorted(patched.regions, key=lambda region: region.reading_order)
    line_number = 0
    for region_number, region in enumerate(ordered_regions):
        region.reading_order = region_number
        for line in region.lines:
            line.reading_order = line_number
            line_number += 1
    _fill_empty_region_polygons(ordered_regions, width, height)
    patched.regions = ordered_regions

    after_snapshot = {
        line.id: (
            line.text,
            line.status,
            line.conf,
            line.baseline_ocr,
            line.last_edit_origin,
            len(line.hypotheses),
        )
        for region in patched.regions
        for line in region.lines
    }
    if after_snapshot != before_snapshot:
        raise RuntimeError("layout patch altered proofread text metadata")

    verified_lines_intact = sum(
        1 for value in after_snapshot.values() if value[1] == "verified"
    )
    summary = {
        "updated_regions": updated_regions,
        "updated_lines": updated_lines,
        "regions_reordered": region_order is not None,
        "lines_reordered": line_order is not None,
        "verified_lines_intact": verified_lines_intact,
        "total_lines_intact": len(after_snapshot),
    }
    return patched, summary
