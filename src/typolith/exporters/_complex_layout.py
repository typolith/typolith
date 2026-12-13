"""Stitch helpers for complex medieval layouts used by exporters."""

from __future__ import annotations

import json
import unicodedata
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from typolith.engines.dewarp import PageGeometryTransform
from typolith.engines.geometry_bspline import densify_polyline
from typolith.engines.medieval_layout import (
    detect_and_align_parallel_columns,
    detect_and_bind_drop_capitals,
)
from typolith.ir.models import Page, Point, TextRegion

if TYPE_CHECKING:
    from typolith.storage.project import TypolithProject


def is_catchword_region(region: TextRegion) -> bool:
    """Return True when a region is tagged as a catchword, before or after the literal update."""
    return str(getattr(region, "region_type", "")) == "catchword"


def build_dropcap_stitches(page: Page) -> dict[str, Any]:
    """Return drop-capital stitch metadata keyed by host line and host region."""
    bindings = detect_and_bind_drop_capitals(page)
    reg_by_id = {r.id: r for r in page.regions}

    absorbed_region_ids: set[str] = set()
    by_host_line: dict[str, dict[str, Any]] = {}
    by_host_region: dict[str, dict[str, Any]] = {}

    for b in bindings:
        letter = unicodedata.normalize("NFC", str(b.get("recognized_letter") or "")).strip()
        dc_reg_id = b.get("region_id")
        host_reg_id = b.get("host_region_id")
        host_line_id = b.get("host_line_id")
        if not letter or not dc_reg_id or not host_reg_id or not host_line_id:
            continue
        if str(dc_reg_id) == str(host_reg_id):
            continue

        dc_reg = reg_by_id.get(str(dc_reg_id))
        dc_styles: list[Any] = []
        if dc_reg is not None:
            for dl in sorted(dc_reg.lines, key=lambda item: item.reading_order):
                if (dl.text or "").strip():
                    dc_styles = list(dl.styles)
                    break

        is_rubric = bool(b.get("is_rubric")) or any(sp.kind == "rubric" for sp in dc_styles)
        if str(host_line_id) in by_host_line:
            continue

        absorbed_region_ids.add(str(dc_reg_id))
        info = {
            "letter": letter,
            "dropcap_region_id": str(dc_reg_id),
            "host_region_id": str(host_reg_id),
            "host_line_id": str(host_line_id),
            "is_rubric": is_rubric,
            "styles": dc_styles,
        }
        by_host_line[str(host_line_id)] = info

        if str(host_reg_id) not in by_host_region:
            host_reg = reg_by_id.get(str(host_reg_id))
            first_host_line_id: str | None = None
            if host_reg is not None:
                for hl in sorted(host_reg.lines, key=lambda item: item.reading_order):
                    if (hl.text or "").strip():
                        first_host_line_id = hl.id
                        break
            if first_host_line_id is None or first_host_line_id == str(host_line_id):
                by_host_region[str(host_reg_id)] = info

    return {
        "absorbed_region_ids": absorbed_region_ids,
        "by_host_line": by_host_line,
        "by_host_region": by_host_region,
    }


def stitch_dropcap_plain(letter: str, host_text: str) -> str:
    """Stitch a dropped initial directly onto the host continuation with no extra space."""
    ch = (letter or "").strip()
    tail = (host_text or "").lstrip()
    return f"{ch}{tail}"


def extract_parallel_layout(page: Page) -> dict[str, Any] | None:
    """Return parallel-column stitch metadata for a page, or ``None`` when not parallel."""
    non_table_regions = [r for r in page.regions if r.region_type != "table"]
    if not non_table_regions:
        return None
    report = detect_and_align_parallel_columns(page.model_copy(update={"regions": non_table_regions}))
    if report.get("mode") != "parallel":
        return None
    if int(report.get("columns_count") or 0) < 2:
        return None
    rows = report.get("aligned_rows") or []
    if not rows:
        return None

    consumed_region_ids: set[str] = set()
    consumed_line_ids: set[str] = set()
    for row in rows:
        for col in row.get("columns") or []:
            for rid in col.get("region_ids") or []:
                consumed_region_ids.add(str(rid))
            for lid in col.get("line_ids") or []:
                consumed_line_ids.add(str(lid))

    first_region_id: str | None = None
    for reg in sorted(page.regions, key=lambda r: r.reading_order):
        if reg.id in consumed_region_ids:
            first_region_id = reg.id
            break
    if first_region_id is None:
        return None

    return {
        "columns_count": int(report["columns_count"]),
        "column_bounds": list(report.get("column_bounds") or []),
        "column_scripts": list(report.get("column_scripts") or []),
        "aligned_rows": list(report["aligned_rows"]),
        "consumed_region_ids": consumed_region_ids,
        "consumed_line_ids": consumed_line_ids,
        "first_region_id": first_region_id,
    }


def load_page_archival_transform(
    project: TypolithProject,
    page_id: str,
) -> tuple[PageGeometryTransform | None, dict[str, Any] | None]:
    """Load a saved archival geometry transform and its metadata for a page."""
    meta_path = project.geometry_backup_dir / f"{page_id}.meta.json"
    if not meta_path.is_file():
        return (None, None)
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return (None, None)
    if not isinstance(meta, dict) or not isinstance(meta.get("transform"), dict):
        return (None, None)
    try:
        transform = PageGeometryTransform.from_dict(meta["transform"])
    except (KeyError, TypeError, ValueError):
        return (None, None)
    return (transform, meta)


def map_points_to_archival(
    points: Sequence[Point],
    transform: PageGeometryTransform | None,
    *,
    closed: bool = True,
) -> list[Point]:
    """Map rectified points back to archival coordinates, densifying curved boundaries."""
    if not points:
        return []
    if transform is None:
        return [(int(p[0]), int(p[1])) for p in points]

    has_nonlinear = transform.bspline_field is not None or any(
        abs(float(c)) >= 1e-4 for c in (transform.poly_coeffs or [])
    )
    pts = [(int(p[0]), int(p[1])) for p in points]
    if has_nonlinear and len(pts) >= 2:
        pts = densify_polyline(pts, max_step_px=24.0, closed=closed)
    return transform.map_points_inverse(pts, clamp=True)


__all__ = [
    "build_dropcap_stitches",
    "extract_parallel_layout",
    "is_catchword_region",
    "load_page_archival_transform",
    "map_points_to_archival",
    "stitch_dropcap_plain",
]
