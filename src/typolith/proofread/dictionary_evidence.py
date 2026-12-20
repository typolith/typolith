"""Evidence extraction and citation sigil parsing for dictionary entries."""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Mapping, Sequence

from typolith.ir.models import Page, TextLine

_GREEK_RE = re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF]+(?:[ \t]+[\u0370-\u03FF\u1F00-\u1FFF]+)*")
_LATIN_RE = re.compile(
    r"(?:лат\.|lat\.|ср\.\s*лат\.|л\.)\s*([A-Za-z][A-Za-z \-]*)", re.IGNORECASE
)
_ROMAN_RE = re.compile(r"^[IVXLCDM]+$")
_ABBREVS = {
    "cf", "adj", "adv", "gen", "dat", "acc", "nom", "voc", "abl", "loc", "inst",
    "sg", "pl", "du", "m", "f", "n", "v", "s", "p", "pp", "ibid", "id", "etc",
    "vol", "tom", "ed", "op", "cit", "vid", "sub", "s.v", "sv", "l", "c", "col",
    "fol", "ms", "mss", "nb", "ex", "viz", "ca", "no", "nr", "gr", "grc", "lat",
    "slav", "st", "fr", "de", "en", "ru", "pl", "cs", "indec", "indecl", "subst",
    "verb", "part", "prep", "praep", "conj", "pron",
}
_LOCUS_COMMA_RE = re.compile(r",\s*(?=[0-9IVXLCDM])")
_LOCUS_SPACE_RE = re.compile(r"\s+(?=\d)")
_SIGIL_CLEAN_RE = re.compile(r"[^a-z0-9._-]+")


def compute_bbox_px(
    polygon: Sequence[Sequence[int | float]] | None,
    baseline: Sequence[Sequence[int | float]] | None,
) -> list[int] | None:
    points = polygon if polygon else baseline
    if not points:
        return None
    xs = [int(p[0]) for p in points]
    ys = [int(p[1]) for p in points]
    return [min(xs), min(ys), max(xs), max(ys)]


def normalize_bbox(
    bbox_px: Sequence[int | float] | None, width: int, height: int
) -> list[float] | None:
    if bbox_px is None or width <= 0 or height <= 0:
        return None
    x0, y0, x1, y1 = bbox_px
    return [
        round(max(0.0, min(1.0, x0 / width)), 6),
        round(max(0.0, min(1.0, y0 / height)), 6),
        round(max(0.0, min(1.0, x1 / width)), 6),
        round(max(0.0, min(1.0, y1 / height)), 6),
    ]


def _clean_id_part(value: str | None) -> str:
    cleaned = _SIGIL_CLEAN_RE.sub("", str(value or "").strip().lower())
    return cleaned or "dict"


def build_canonical_id(
    entry_id: str, *, dict_id: str | None = None, volume: str | None = None
) -> str:
    clean_dict = _clean_id_part(dict_id)
    clean_vol = _clean_id_part(volume) if volume else ""
    if volume:
        return f"{clean_dict}:{clean_vol}:{entry_id}"
    return f"{clean_dict}:{entry_id}"


def render_url_template(
    template: str | None, *, page_id: str, image_filename: str, index: int
) -> str | None:
    if not template:
        return None
    return template.format(
        page_id=page_id, image_filename=image_filename, index=index
    )


def extract_entry_evidence(
    line_records: Sequence[tuple[str, str, TextLine]],
    pages_by_id: Mapping[str, Page],
    *,
    include_polygons: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    entry_lines: list[dict[str, Any]] = []
    boxes: dict[tuple[str, str], dict[str, Any]] = {}
    order: list[tuple[str, str]] = []
    for page_id, region_id, ln in line_records:
        page = pages_by_id.get(page_id)
        width = page.width if page else 0
        height = page.height if page else 0
        bbox_px = compute_bbox_px(ln.polygon, ln.baseline)
        bbox_norm = normalize_bbox(bbox_px, width, height)
        item: dict[str, Any] = {
            "page_id": page_id,
            "region_id": region_id,
            "line_id": ln.id,
            "bbox_px": bbox_px,
            "bbox_norm": bbox_norm,
            "conf": ln.conf,
            "status": ln.status,
        }
        if include_polygons:
            item["polygon"] = [[int(p[0]), int(p[1])] for p in ln.polygon]
            item["baseline"] = [[int(p[0]), int(p[1])] for p in ln.baseline]
        entry_lines.append(item)

        if bbox_px is None:
            continue
        key = (page_id, region_id)
        if key not in boxes:
            boxes[key] = {"page_id": page_id, "region_id": region_id, "bbox": list(bbox_px)}
            order.append(key)
        else:
            cur = boxes[key]["bbox"]
            boxes[key]["bbox"] = [
                min(cur[0], bbox_px[0]),
                min(cur[1], bbox_px[1]),
                max(cur[2], bbox_px[2]),
                max(cur[3], bbox_px[3]),
            ]

    entry_boxes: list[dict[str, Any]] = []
    for key in order:
        b = boxes[key]
        page = pages_by_id.get(b["page_id"])
        width = page.width if page else 0
        height = page.height if page else 0
        entry_boxes.append(
            {
                "page_id": b["page_id"],
                "region_id": b["region_id"],
                "bbox_px": b["bbox"],
                "bbox_norm": normalize_bbox(b["bbox"], width, height),
            }
        )
    return entry_boxes, entry_lines


def _is_valid_parallel(text: str) -> bool:
    text = text.strip(" .,;:-()")
    if not text:
        return False
    if _ROMAN_RE.match(text):
        return False
    letters = [ch for ch in text if ch.isalpha()]
    if len(letters) < 2:
        return False
    stripped = text.lower().strip(" .")
    if stripped in _ABBREVS or stripped.rstrip(".") in _ABBREVS:
        return False
    return True


def extract_parallels(text: str) -> list[dict[str, str]]:
    if not text:
        return []
    out: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def add(lang: str, raw: str) -> None:
        cleaned = re.sub(r"\s+", " ", raw).strip(" .,;:-()")
        if not _is_valid_parallel(cleaned):
            return
        key = (lang, cleaned.casefold())
        if key in seen:
            return
        seen.add(key)
        out.append({"lang": lang, "text": cleaned})

    for match in _LATIN_RE.finditer(text):
        add("lat", match.group(1))
    for match in _GREEK_RE.finditer(text):
        span = match.group(0)
        for part in re.split(r"[,;/]", span):
            add("grc", part)
    return out


def _split_sigil(raw: str) -> tuple[str, str]:
    m = _LOCUS_COMMA_RE.search(raw)
    if m:
        return raw[: m.start()], raw[m.start() + 1 :]
    m = _LOCUS_SPACE_RE.search(raw)
    if m:
        return raw[: m.start()], raw[m.start() :]
    return raw, ""


def parse_citation_sigil(
    sigil_raw: str | None, sigla_map: Mapping[str, Any] | None = None
) -> dict[str, str | None]:
    empty = {"sigil_raw": None, "sigil_key": None, "locus": None, "sigil_resolved": None}
    if not sigil_raw or not sigil_raw.strip():
        return empty
    raw = unicodedata.normalize("NFC", sigil_raw).strip()
    sigil_part, locus_part = _split_sigil(raw)
    sigil_key = re.sub(
        r"\s+", " ", unicodedata.normalize("NFC", sigil_part.strip(" ,;"))).casefold().strip()
    locus = locus_part.strip() or None
    resolved: str | None = None
    if sigla_map and sigil_key:
        val = sigla_map.get(sigil_key)
        if val is None:
            for k, v in sigla_map.items():
                if str(k).casefold().rstrip(".") == sigil_key.rstrip("."):
                    val = v
                    break
        if isinstance(val, Mapping):
            resolved = val.get("canonical") or val.get("title") or val.get("name")
        elif isinstance(val, str):
            resolved = val
    return {
        "sigil_raw": raw,
        "sigil_key": sigil_key or None,
        "locus": locus,
        "sigil_resolved": resolved,
    }


def build_pages_metadata(
    pages: Sequence[Page],
    *,
    source_url_template: str | None = None,
    source_iiif_url_template: str | None = None,
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for p in sorted(pages, key=lambda pg: pg.index):
        result.append(
            {
                "page_id": p.id,
                "index": p.index,
                "image_filename": p.image_filename,
                "width": p.width,
                "height": p.height,
                "source_url": render_url_template(
                    source_url_template,
                    page_id=p.id,
                    image_filename=p.image_filename,
                    index=p.index,
                ),
                "source_iiif_url": render_url_template(
                    source_iiif_url_template,
                    page_id=p.id,
                    image_filename=p.image_filename,
                    index=p.index,
                ),
            }
        )
    return result


def enrich_entries_with_evidence(
    entries: Sequence[dict[str, Any]],
    pages: Sequence[Page],
    *,
    dict_id: str | None = None,
    volume: str | None = None,
    include_polygons: bool = False,
    sigla_map: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    pages_by_id: dict[str, Page] = {p.id: p for p in pages}
    lines_by_key: dict[tuple[str, str, str], TextLine] = {}
    lines_by_pl: dict[tuple[str, str], tuple[str, TextLine]] = {}
    for p in pages:
        for region in p.regions:
            for ln in region.lines:
                lines_by_key[(p.id, region.id, ln.id)] = ln
                lines_by_pl.setdefault((p.id, ln.id), (region.id, ln))

    enriched: list[dict[str, Any]] = []
    for entry in entries:
        item = dict(entry)
        line_records: list[tuple[str, str, TextLine]] = []
        for lid in entry.get("line_ids") or []:
            if isinstance(lid, Mapping):
                pid = str(lid.get("page_id") or "")
                lid_val = str(lid.get("line_id") or "")
            else:
                pid = str(entry.get("page_id") or "")
                lid_val = str(lid)
            if not pid or not lid_val:
                continue
            ln = lines_by_key.get((pid, entry.get("region_id") or "", lid_val))
            rid = str(entry.get("region_id") or "")
            if ln is None:
                found = lines_by_pl.get((pid, lid_val))
                if found:
                    rid, ln = found
            if ln is not None:
                line_records.append((pid, rid, ln))
        entry_boxes, entry_lines = extract_entry_evidence(
            line_records, pages_by_id, include_polygons=include_polygons
        )
        item["canonical_id"] = build_canonical_id(
            str(entry.get("id") or ""), dict_id=dict_id, volume=volume
        )
        item["volume"] = str(volume) if volume is not None else None
        item["entry_boxes"] = entry_boxes
        item["entry_lines"] = entry_lines
        item["parallels"] = extract_parallels(entry.get("raw_text") or "")

        senses = []
        for s in entry.get("senses") or []:
            s_copy = dict(s)
            cits = []
            for c in s.get("citations") or []:
                c_copy = dict(c)
                c_copy.update(parse_citation_sigil(c.get("source"), sigla_map))
                cits.append(c_copy)
            s_copy["citations"] = cits
            senses.append(s_copy)
        item["senses"] = senses
        enriched.append(item)
    return enriched
