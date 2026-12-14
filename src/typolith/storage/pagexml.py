"""Lossless PAGE XML 2019-07-15 serializer and parser for Typolith Document IR."""

from __future__ import annotations

from datetime import datetime, timezone
import math
import os
import re
import tempfile
import unicodedata
from pathlib import Path
from typing import Iterable
from urllib.parse import quote, unquote

from lxml import etree

from typolith.ir.models import (
    ColorSpan,
    EditOrigin,
    Hypothesis,
    LexicalEdit,
    LineStatus,
    Page,
    PageStatus,
    Point,
    RegionType,
    ReviewSpan,
    TextLine,
    TextRegion,
)

PAGE_NS = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15"
XSI_NS = "http://www.w3.org/2001/XMLSchema-instance"
SCHEMA_LOC = f"{PAGE_NS} {PAGE_NS}/pagecontent.xsd"

_CUSTOM_BLOCK_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*\{([^}]*)\}")
_VALID_LINE_STATUSES: set[str] = {"ok", "low_conf", "disagree", "verified"}
_VALID_PAGE_STATUSES: set[str] = {"new", "segmented", "ocr", "verified"}
_VALID_REGION_TYPES: set[str] = {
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
}
_PAGEXML_TEXT_TYPES: frozenset[str] = frozenset(
    {
        "paragraph",
        "heading",
        "header",
        "page-number",
        "marginalia",
        "footnote",
        "drop-capital",
        "catchword",
        "other",
    }
)
_VALID_SPAN_KINDS: set[str] = {"rubric", "bold", "italic", "cs", "spaced", "greek", "latin", "superscript"}
_VALID_LEXICAL_EDIT_SOURCES: set[str] = {"lexicon", "doc_prior", "lm"}
_VALID_REVIEW_SEVERITIES: set[str] = {"letter", "minor"}
_VALID_REVIEW_STRATA: set[str] = {"A", "B"}
_VALID_EDIT_ORIGINS: set[str] = {"user", "live", "canon", "lexicon", "quick", "ocr"}


_ILLEGAL_XML_CHARS_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F-\x84\x86-\x9F]")
_XML_ID_BAD_CHARS_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _sanitize_xml_text(text: str) -> str:
    """Strip characters that are illegal or discouraged in XML 1.0 documents."""
    return _ILLEGAL_XML_CHARS_RE.sub("", text)


def _safe_ncname(raw: str, prefix: str = "id") -> str:
    cleaned = _XML_ID_BAD_CHARS_RE.sub("_", _sanitize_xml_text(raw or "").strip())
    if not cleaned:
        return prefix
    if not (cleaned[0].isalpha() or cleaned[0] == "_"):
        return f"{prefix}_{cleaned}"
    return cleaned


def _unique_ir_id(candidate: str, seen: set[str]) -> str:
    base = candidate or "item"
    if base not in seen:
        seen.add(base)
        return base
    idx = 2
    while f"{base}_{idx}" in seen:
        idx += 1
    unique = f"{base}_{idx}"
    seen.add(unique)
    return unique


def _parse_dim(raw: str | None, default: int = 1) -> int:
    if raw is None:
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(val):
        return default
    return max(1, int(round(val)))


def _tag(name: str) -> str:
    return f"{{{PAGE_NS}}}{name}"


def _encode_points(points: Iterable[Point]) -> str:
    return " ".join(f"{max(0, int(x))},{max(0, int(y))}" for x, y in points)


def _decode_points(raw: str | None) -> list[Point]:
    if not raw:
        return []
    pts: list[Point] = []
    for token in raw.strip().split():
        parts = token.split(",")
        if len(parts) != 2:
            continue
        x_s, y_s = parts
        try:
            fx = float(x_s)
            fy = float(y_s)
        except ValueError:
            continue
        if not (math.isfinite(fx) and math.isfinite(fy)):
            continue
        pts.append((int(round(fx)), int(round(fy))))
    return pts


def _parse_custom_attr(raw: str | None) -> list[tuple[str, dict[str, str]]]:
    """Parse Transkribus/PAGE-style custom blocks `name {k:v; k2:v2;}`."""
    if not raw:
        return []
    blocks: list[tuple[str, dict[str, str]]] = []
    for match in _CUSTOM_BLOCK_RE.finditer(raw):
        name = match.group(1)
        body = match.group(2)
        kv: dict[str, str] = {}
        for part in body.split(";"):
            part = part.strip()
            if not part or ":" not in part:
                continue
            k, v = part.split(":", 1)
            kv[k.strip()] = v.strip()
        blocks.append((name, kv))
    return blocks


def _format_custom_attr(blocks: list[tuple[str, dict[str, str]]]) -> str:
    parts = []
    for name, kv in blocks:
        inner = " ".join(f"{k}:{v};" for k, v in kv.items())
        parts.append(f"{name} {{{inner}}}")
    return " ".join(parts)


def _sync_hypotheses(line: TextLine) -> list[Hypothesis]:
    """Ensure active text is reflected in index=0 and keep optical/vlm/manual hypotheses."""
    others = [h for h in line.hypotheses if h.source != "active"]
    active_text = unicodedata.normalize("NFC", line.text)
    active = Hypothesis(source="active", text=active_text, conf=line.conf)
    return [active, *others]


def _encode_line_custom(line: TextLine) -> str:
    blocks: list[tuple[str, dict[str, str]]] = [
        ("readingOrder", {"index": str(line.reading_order)}),
        ("typolith_status", {"state": line.status}),
    ]
    if line.last_edit_origin is not None:
        blocks.append(("typolith_edit_origin", {"value": line.last_edit_origin}))
    if line.raw_polygon:
        blocks.append(("typolith_raw_coords", {"points": _encode_points(line.raw_polygon)}))
    norm_len = len(unicodedata.normalize("NFC", line.text))
    if line.char_positions and norm_len > 0 and len(line.char_positions) == norm_len:
        encoded_pos = ",".join(
            f"{max(0.0, min(1.0, float(v))):.3f}" for v in line.char_positions
        )
        blocks.append(("typolith_char_pos", {"x": encoded_pos}))
    for span in line.styles:
        style_kv: dict[str, str] = {
            "offset": str(span.offset),
            "length": str(span.length),
            "kind": span.kind,
        }
        if span.kind == "rubric":
            style_kv["color"] = span.color
        elif span.kind == "bold":
            style_kv["bold"] = "true"
        elif span.kind == "italic":
            style_kv["italic"] = "true"
        elif span.kind == "spaced":
            style_kv["letterSpaced"] = "true"
        elif span.kind == "superscript":
            style_kv["superscript"] = "true"
        blocks.append(("textStyle", style_kv))
    for edit in line.lexical_edits:
        blocks.append(
            (
                "typolith_lex_edit",
                {
                    "offset": str(edit.offset),
                    "length": str(edit.length),
                    "orig": quote(edit.original, safe=""),
                    "repl": quote(edit.replacement, safe=""),
                    "src": edit.source,
                    "vdelta": f"{float(edit.visual_delta):.4f}",
                    "gain": f"{float(edit.score_gain):.4f}",
                },
            )
        )
    for rspan in line.review_spans:
        r_kv: dict[str, str] = {
            "offset": str(rspan.offset),
            "length": str(rspan.length),
            "sev": rspan.severity,
            "risk": f"{float(rspan.risk):.4f}",
            "stratum": rspan.stratum,
        }
        if rspan.candidates:
            r_kv["cands"] = ",".join(quote(c, safe="") for c in rspan.candidates[:4])
        blocks.append(("typolith_review_span", r_kv))
    return _format_custom_attr(blocks)


def write_page_xml(page: Page, path: Path) -> None:
    """Atomically write a Page IR to canonical PAGE XML 2019-07-15."""
    nsmap = {None: PAGE_NS, "xsi": XSI_NS}
    root = etree.Element(_tag("PcGts"), nsmap=nsmap)
    root.set(f"{{{XSI_NS}}}schemaLocation", SCHEMA_LOC)

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    meta = etree.SubElement(root, _tag("Metadata"))
    creator = etree.SubElement(meta, _tag("Creator"))
    creator.text = "Typolith"
    created_el = etree.SubElement(meta, _tag("Created"))
    created_el.text = now_iso
    last_change_el = etree.SubElement(meta, _tag("LastChange"))
    last_change_el.text = now_iso

    page_el = etree.SubElement(
        root,
        _tag("Page"),
        imageFilename=_sanitize_xml_text(page.image_filename),
        imageWidth=str(page.width),
        imageHeight=str(page.height),
        custom=_format_custom_attr([("typolith_page_status", {"state": page.status})]),
    )

    regions = sorted(page.regions, key=lambda r: r.reading_order)
    if regions:
        ro_el = etree.SubElement(page_el, _tag("ReadingOrder"))
        og_el = etree.SubElement(ro_el, _tag("OrderedGroup"), id=_safe_ncname(f"ro_{page.id}", "ro"))
        for idx, region in enumerate(regions):
            etree.SubElement(
                og_el,
                _tag("RegionRefIndexed"),
                index=str(idx),
                regionRef=_sanitize_xml_text(region.id),
            )

    for region in regions:
        reg_blocks: list[tuple[str, dict[str, str]]] = [
            ("readingOrder", {"index": str(region.reading_order)}),
        ]
        if region.region_type in _PAGEXML_TEXT_TYPES:
            xml_rtype = region.region_type
        else:
            xml_rtype = "other"
            reg_blocks.append(("structure", {"type": region.region_type}))
        reg_custom = _format_custom_attr(reg_blocks)
        reg_el = etree.SubElement(
            page_el,
            _tag("TextRegion"),
            id=_sanitize_xml_text(region.id),
            type=_sanitize_xml_text(xml_rtype),
            custom=reg_custom,
        )
        if region.polygon:
            etree.SubElement(reg_el, _tag("Coords"), points=_encode_points(region.polygon))

        for line in sorted(region.lines, key=lambda ln: ln.reading_order):
            tl_el = etree.SubElement(
                reg_el,
                _tag("TextLine"),
                id=_sanitize_xml_text(line.id),
                custom=_sanitize_xml_text(_encode_line_custom(line)),
            )
            if line.polygon:
                etree.SubElement(tl_el, _tag("Coords"), points=_encode_points(line.polygon))
            if line.baseline:
                etree.SubElement(tl_el, _tag("Baseline"), points=_encode_points(line.baseline))

            hyps = _sync_hypotheses(line)
            for h_idx, hyp in enumerate(hyps):
                te_attrs = {"index": str(h_idx)}
                if hyp.conf is not None:
                    clamped_conf = max(0.0, min(1.0, float(hyp.conf)))
                    te_attrs["conf"] = f"{clamped_conf:.4f}"
                if hyp.source != "active" or hyp.model_id:
                    comment_parts = [f"source={hyp.source}"]
                    if hyp.model_id:
                        comment_parts.append(f"model={_sanitize_xml_text(hyp.model_id)}")
                    te_attrs["comments"] = _sanitize_xml_text(";".join(comment_parts))
                te_el = etree.SubElement(tl_el, _tag("TextEquiv"), **te_attrs)
                u_el = etree.SubElement(te_el, _tag("Unicode"))
                u_el.text = _sanitize_xml_text(unicodedata.normalize("NFC", hyp.text))

            if line.baseline_ocr is not None:
                ocr_te = etree.SubElement(
                    tl_el,
                    _tag("TextEquiv"),
                    index=str(len(hyps)),
                    comments="source=baseline_ocr",
                )
                ocr_u = etree.SubElement(ocr_te, _tag("Unicode"))
                ocr_u.text = _sanitize_xml_text(unicodedata.normalize("NFC", line.baseline_ocr))

    xml_bytes = etree.tostring(
        root,
        encoding="utf-8",
        xml_declaration=True,
        pretty_print=True,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as tf:
            tmp_path = Path(tf.name)
            tf.write(xml_bytes)
            tf.flush()
            os.fsync(tf.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _parse_textequiv_comments(comments: str | None) -> tuple[str | None, str | None]:
    if not comments:
        return None, None
    source: str | None = None
    model_id: str | None = None
    for part in comments.split(";"):
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        if k.strip() == "source":
            source = v.strip()
        elif k.strip() == "model":
            model_id = v.strip()
    return source, model_id


def read_page_xml(path: Path, page_id: str | None = None, index: int = 0) -> Page:
    """Parse a PAGE XML 2019-07-15 file into Typolith Document IR."""
    parser = etree.XMLParser(resolve_entities=False, no_network=True)
    tree = etree.parse(str(path), parser=parser)
    root = tree.getroot()
    page_el = root.find(f".//{_tag('Page')}")
    if page_el is None:
        # Fallback for PAGE XML files with an older namespace
        page_el = root.find(".//{*}Page")
    if page_el is None:
        raise ValueError(f"Missing <Page> element in {path}")

    resolved_id = page_id or path.stem
    image_filename = page_el.get("imageFilename") or f"{resolved_id}.png"
    width = _parse_dim(page_el.get("imageWidth"), 1)
    height = _parse_dim(page_el.get("imageHeight"), 1)

    page_status: PageStatus = "new"
    for name, kv in _parse_custom_attr(page_el.get("custom")):
        if name == "typolith_page_status" and kv.get("state") in _VALID_PAGE_STATUSES:
            page_status = kv["state"]  # type: ignore[assignment]

    region_order_map: dict[str, int] = {}
    ro_el = page_el.find("{*}ReadingOrder")
    if ro_el is not None:
        for ref_el in ro_el.findall(".//{*}RegionRefIndexed"):
            ref_id = ref_el.get("regionRef")
            idx_val = ref_el.get("index")
            if ref_id and idx_val is not None:
                try:
                    region_order_map[ref_id] = int(idx_val)
                except ValueError:
                    pass

    regions: list[TextRegion] = []
    seen_reg_ids: set[str] = set()
    seen_line_ids: set[str] = set()
    for r_idx, reg_el in enumerate(page_el.findall(".//{*}TextRegion")):
        direct_lines = reg_el.findall("{*}TextLine")
        has_nested_regions = reg_el.find("{*}TextRegion") is not None
        if has_nested_regions and not direct_lines:
            continue

        raw_reg_id = reg_el.get("id") or f"{resolved_id}_r{r_idx + 1}"
        reg_id = _unique_ir_id(raw_reg_id, seen_reg_ids)
        raw_rtype = reg_el.get("type") or "paragraph"
        rtype: RegionType = raw_rtype if raw_rtype in _VALID_REGION_TYPES else "other"  # type: ignore[assignment]
        reg_order = region_order_map.get(raw_reg_id, len(regions))
        for name, kv in _parse_custom_attr(reg_el.get("custom")):
            if name == "readingOrder" and "index" in kv:
                try:
                    reg_order = int(kv["index"])
                except ValueError:
                    pass
            elif name == "structure" and "type" in kv:
                struct_type = kv["type"].strip()
                if (raw_rtype == "other" or not reg_el.get("type")) and struct_type in _VALID_REGION_TYPES:
                    rtype = struct_type  # type: ignore[assignment]

        reg_coords_el = reg_el.find("{*}Coords")
        reg_poly = _decode_points(reg_coords_el.get("points") if reg_coords_el is not None else None)

        lines: list[TextLine] = []
        for l_idx, tl_el in enumerate(direct_lines):
            raw_line_id = tl_el.get("id") or f"{resolved_id}_l{len(seen_line_ids) + 1}"
            line_id = _unique_ir_id(raw_line_id, seen_line_ids)
            line_order = l_idx
            line_status: LineStatus = "ok"
            raw_poly: list[Point] | None = None
            parsed_char_pos: list[float] | None = None
            styles: list[ColorSpan] = []
            lexical_edits: list[LexicalEdit] = []
            review_spans: list[ReviewSpan] = []
            last_edit_origin: EditOrigin | None = None
            baseline_ocr: str | None = None

            for name, kv in _parse_custom_attr(tl_el.get("custom")):
                if name == "readingOrder" and "index" in kv:
                    try:
                        line_order = int(kv["index"])
                    except ValueError:
                        pass
                elif name == "typolith_status" and kv.get("state") in _VALID_LINE_STATUSES:
                    line_status = kv["state"]  # type: ignore[assignment]
                elif name == "typolith_edit_origin":
                    raw_origin = kv.get("value", "")
                    if raw_origin in _VALID_EDIT_ORIGINS:
                        last_edit_origin = raw_origin  # type: ignore[assignment]
                elif name == "typolith_raw_coords" and "points" in kv:
                    raw_poly = _decode_points(kv["points"])
                elif name == "typolith_char_pos" and kv.get("x"):
                    vals: list[float] = []
                    valid_vals = True
                    for tok in kv["x"].split(","):
                        tok = tok.strip()
                        if not tok:
                            continue
                        try:
                            vals.append(max(0.0, min(1.0, float(tok))))
                        except ValueError:
                            valid_vals = False
                            break
                    if valid_vals and vals:
                        parsed_char_pos = vals
                elif name == "textStyle":
                    try:
                        offset = int(kv.get("offset", "0"))
                        length = int(kv.get("length", "0"))
                    except ValueError:
                        continue
                    if length > 0:
                        raw_kind = kv.get("kind")
                        if raw_kind in _VALID_SPAN_KINDS:
                            kind = raw_kind
                            default_col = "#5B4B8A" if raw_kind == "superscript" else "#B22222"
                            color = kv.get("color", default_col)
                        elif kv.get("italic", "").lower() == "true":
                            kind = "italic"
                            color = kv.get("color", "#333333")
                        elif kv.get("bold", "").lower() == "true":
                            kind = "bold"
                            color = kv.get("color", "#111111")
                        elif kv.get("letterSpaced", "").lower() == "true":
                            kind = "spaced"
                            color = kv.get("color", "#4A3A28")
                        elif kv.get("superscript", "").lower() == "true":
                            kind = "superscript"
                            color = kv.get("color", "#5B4B8A")
                        elif "color" in kv:
                            kind = "rubric"
                            color = kv["color"]
                        else:
                            continue
                        styles.append(
                            ColorSpan(
                                offset=offset,
                                length=length,
                                color=color,
                                kind=kind,  # type: ignore[arg-type]
                            )
                        )
                elif name == "typolith_lex_edit":
                    try:
                        ed_offset = int(kv.get("offset", "-1"))
                        ed_length = int(kv.get("length", "0"))
                        ed_orig = unquote(kv.get("orig", ""))
                        ed_repl = unquote(kv.get("repl", ""))
                        ed_src = kv.get("src", "lexicon")
                        if ed_src not in _VALID_LEXICAL_EDIT_SOURCES:
                            ed_src = "lexicon"
                        ed_vdelta = float(kv.get("vdelta", "0.0"))
                        ed_gain = float(kv.get("gain", "0.0"))
                        if ed_offset >= 0 and ed_length > 0:
                            lexical_edits.append(
                                LexicalEdit(
                                    offset=ed_offset,
                                    length=ed_length,
                                    original=ed_orig,
                                    replacement=ed_repl,
                                    source=ed_src,  # type: ignore[arg-type]
                                    visual_delta=ed_vdelta,
                                    score_gain=ed_gain,
                                )
                            )
                    except (TypeError, ValueError):
                        pass
                elif name == "typolith_review_span":
                    try:
                        rs_offset = int(kv.get("offset", "-1"))
                        rs_length = int(kv.get("length", "0"))
                        rs_sev = kv.get("sev", "letter")
                        if rs_sev not in _VALID_REVIEW_SEVERITIES:
                            rs_sev = "letter"
                        rs_risk = max(0.0, float(kv.get("risk", "0.0")))
                        rs_stratum = kv.get("stratum", "A")
                        if rs_stratum not in _VALID_REVIEW_STRATA:
                            rs_stratum = "A"
                        raw_cands = kv.get("cands", "")
                        rs_cands = [unquote(tok) for tok in raw_cands.split(",") if tok]
                        if rs_offset >= 0 and rs_length > 0:
                            review_spans.append(
                                ReviewSpan(
                                    offset=rs_offset,
                                    length=rs_length,
                                    severity=rs_sev,  # type: ignore[arg-type]
                                    risk=rs_risk,
                                    stratum=rs_stratum,  # type: ignore[arg-type]
                                    candidates=rs_cands,
                                )
                            )
                    except (TypeError, ValueError):
                        pass

            coords_el = tl_el.find("{*}Coords")
            poly = _decode_points(coords_el.get("points") if coords_el is not None else None)
            base_el = tl_el.find("{*}Baseline")
            baseline = _decode_points(base_el.get("points") if base_el is not None else None)

            def _te_sort_key(el: etree._Element) -> int:
                raw_idx = el.get("index")
                if raw_idx is None:
                    return 0
                try:
                    return int(raw_idx)
                except ValueError:
                    return 0

            te_els = sorted(
                tl_el.findall("{*}TextEquiv"),
                key=_te_sort_key,
            )
            active_text = ""
            active_conf: float | None = None
            hyps: list[Hypothesis] = []
            for pos, te_el in enumerate(te_els):
                u_el = te_el.find("{*}Unicode")
                txt = unicodedata.normalize("NFC", (u_el.text or "") if u_el is not None else "")
                conf_raw = te_el.get("conf")
                conf: float | None = None
                if conf_raw is not None:
                    try:
                        conf = float(conf_raw)
                    except ValueError:
                        conf = None
                raw_te_index = te_el.get("index")
                try:
                    te_index = int(raw_te_index) if raw_te_index is not None else pos
                except ValueError:
                    te_index = pos
                src_hint, model_id = _parse_textequiv_comments(te_el.get("comments"))
                if src_hint == "baseline_ocr":
                    baseline_ocr = txt
                    continue
                if te_el.get("index") is None and src_hint is None:
                    source = "active" if pos == 0 else "manual"
                elif te_index == 0 and src_hint is None:
                    source = "active"
                elif src_hint in {"active", "optical", "optical_alt", "vlm", "manual"}:
                    source = src_hint
                elif te_index == 1:
                    source = "optical"
                elif te_index == 2:
                    source = "vlm"
                else:
                    source = "manual"
                hyps.append(Hypothesis(source=source, text=txt, conf=conf, model_id=model_id))  # type: ignore[arg-type]
                if te_el.get("index") == "0" or (te_el.get("index") is None and pos == 0) or pos == 0:
                    if not active_text or te_el.get("index") == "0":
                        active_text = txt
                        active_conf = conf

            valid_char_pos = (
                parsed_char_pos
                if parsed_char_pos is not None and active_text and len(parsed_char_pos) == len(active_text)
                else None
            )
            lines.append(
                TextLine(
                    id=line_id,
                    reading_order=line_order,
                    baseline=baseline,
                    polygon=poly,
                    raw_polygon=raw_poly,
                    text=active_text,
                    conf=active_conf,
                    status=line_status,
                    hypotheses=hyps,
                    styles=styles,
                    lexical_edits=lexical_edits,
                    review_spans=review_spans,
                    char_positions=valid_char_pos,
                    baseline_ocr=baseline_ocr,
                    last_edit_origin=last_edit_origin,
                )
            )

        lines.sort(key=lambda ln: ln.reading_order)
        regions.append(
            TextRegion(
                id=reg_id,
                reading_order=reg_order,
                region_type=rtype,
                polygon=reg_poly,
                lines=lines,
            )
        )

    regions.sort(key=lambda rg: rg.reading_order)
    return Page(
        id=resolved_id,
        index=index,
        image_filename=image_filename,
        width=width,
        height=height,
        regions=regions,
        status=page_status,
    )
