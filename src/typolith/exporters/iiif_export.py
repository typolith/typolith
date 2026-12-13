"""IIIF Presentation 3 annotation export with optional archival coordinates."""

from __future__ import annotations

import json
import os
import unicodedata
from pathlib import Path
from typing import TYPE_CHECKING, Any

from typolith.exporters._complex_layout import (
    load_page_archival_transform,
    map_points_to_archival,
)
from typolith.ir.models import Page

if TYPE_CHECKING:
    from typolith.storage.project import TypolithProject


def _load_page(project: TypolithProject, page_id: str) -> Page:
    """Load a page IR from the project using whichever reader the project exposes."""
    for name in ("load_page", "read_page", "get_page"):
        fn = getattr(project, name, None)
        if callable(fn):
            page = fn(page_id)
            if page is not None:
                return page
    raise KeyError(f"Page not found: {page_id}")


def export_iiif_annotations(
    project: TypolithProject,
    out_path: Path,
    page_ids: list[str] | None = None,
    *,
    archival_coords: bool = True,
    base_uri: str = "https://typolith.local/iiif",
) -> dict[str, Any]:
    """Export per-line W3C annotations as a IIIF Presentation 3 collection."""
    targets = list(page_ids) if page_ids is not None else list(project.manifest.pages)
    if not targets:
        raise ValueError("No pages to export")

    base = base_uri.rstrip("/")
    annotation_pages: list[dict[str, Any]] = []
    total_annos = 0
    archival_pages = 0

    for page_id in targets:
        page = _load_page(project, page_id)
        transform, _meta = (
            load_page_archival_transform(project, page.id) if archival_coords else (None, None)
        )
        coord_space = "archival" if transform is not None else "rectified"
        canvas_w = int(transform.orig_w) if transform is not None else int(page.width)
        canvas_h = int(transform.orig_h) if transform is not None else int(page.height)
        if transform is not None:
            archival_pages += 1
        canvas_uri = f"{base}/canvas/{page.id}"

        annos: list[dict[str, Any]] = []
        for region in sorted(page.regions, key=lambda r: r.reading_order):
            for line in sorted(region.lines, key=lambda ln: ln.reading_order):
                pts = line.polygon or line.baseline
                if not pts:
                    continue
                mapped_pts = map_points_to_archival(pts, transform, closed=bool(line.polygon))
                if not mapped_pts:
                    continue
                xs = [int(p[0]) for p in mapped_pts]
                ys = [int(p[1]) for p in mapped_pts]
                x0, y0 = min(xs), min(ys)
                x1, y1 = max(xs), max(ys)
                bw = max(1, x1 - x0)
                bh = max(1, y1 - y0)
                svg_pts = " ".join(f"{px},{py}" for px, py in mapped_pts)
                annos.append(
                    {
                        "id": f"{canvas_uri}/anno/{page.id}_{line.id}",
                        "type": "Annotation",
                        "motivation": "supplementing",
                        "region_type": region.region_type,
                        "body": {
                            "type": "TextualBody",
                            "value": unicodedata.normalize("NFC", line.text or ""),
                            "format": "text/plain",
                        },
                        "target": {
                            "type": "SpecificResource",
                            "source": canvas_uri,
                            "selector": [
                                {
                                    "type": "FragmentSelector",
                                    "conformsTo": "http://www.w3.org/TR/media-frags/",
                                    "value": f"xywh={x0},{y0},{bw},{bh}",
                                },
                                {
                                    "type": "SvgSelector",
                                    "value": (
                                        f'<svg xmlns="http://www.w3.org/2000/svg">'
                                        f'<polygon points="{svg_pts}"/></svg>'
                                    ),
                                },
                            ],
                        },
                    }
                )

        total_annos += len(annos)
        annotation_pages.append(
            {
                "id": f"{canvas_uri}/annopage",
                "type": "AnnotationPage",
                "page_id": page.id,
                "coordinate_space": coord_space,
                "canvas_width": canvas_w,
                "canvas_height": canvas_h,
                "items": annos,
            }
        )

    doc = {
        "@context": [
            "http://iiif.io/api/presentation/3/context.json",
            "http://www.w3.org/ns/anno.jsonld",
        ],
        "id": f"{base}/{project.manifest.name}/annotations.json",
        "type": "Collection",
        "label": {"en": [project.manifest.name]},
        "items": annotation_pages,
    }

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, out)

    return {
        "format": "iiif",
        "pages": len(targets),
        "annotations": total_annos,
        "archival_pages": archival_pages,
        "out_path": str(out),
    }


__all__ = ["export_iiif_annotations"]
