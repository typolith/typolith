"""TEI P5 XML and TEI Lex-0 exporters with <facsimile> zones and inline styles."""

from __future__ import annotations

import os
import re
import tempfile
import unicodedata
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lxml import etree

from typolith.ir.models import ColorSpan, TextLine
from typolith.proofread.dictionary import parse_dictionary_entries
from typolith.proofread.dictionary_engine import (
    detect_apparatus_line_ids,
    detect_dictionary_headwords_advanced,
)
from typolith.proofread.dictionary_overrides import resolve_effective_dictionary_options
from typolith.proofread.dictionary_xrefs import build_xref_lookup, resolve_dictionary_xrefs

from ._complex_layout import (
    build_dropcap_stitches,
    extract_parallel_layout,
    is_catchword_region,
    load_page_archival_transform,
    map_points_to_archival,
)
from ._text import filter_spans_for_profile, normalize_text_and_spans
from typolith.proofread.structure import (
    build_book_vocabulary,
    build_dehyphenated_book,
    detect_dictionary_headwords,
    join_region_lines_dehyphenated,
)

if TYPE_CHECKING:
    from typolith.storage.project import TypolithProject

TEI_NS = "http://www.tei-c.org/ns/1.0"
XML_NS = "http://www.w3.org/XML/1998/namespace"
_CANONICAL_SPAN_ORDER = ("rubric", "bold", "italic", "spaced", "superscript", "cs", "greek", "latin")
_CANONICAL_RANK = {kind: idx for idx, kind in enumerate(_CANONICAL_SPAN_ORDER)}


_XML_ILLEGAL_RE = re.compile(
    r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F-\x84\x86-\x9F\ud800-\udfff\ufffe\uffff]"
)


def _xs(val: object) -> str:
    """Strip characters that are illegal in XML 1.0 (dirty OCR control chars)."""
    return _XML_ILLEGAL_RE.sub("", str(val))


_NCNAME_BAD_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_xml_id(prefix: str, raw: str, used: set[str]) -> str:
    """Build a unique valid XML NCName identifier from prefix and raw id."""
    clean_prefix = _NCNAME_BAD_RE.sub("_", _xs(prefix)) or "id"
    if not (clean_prefix[0].isalpha() or clean_prefix[0] == "_"):
        clean_prefix = f"x_{clean_prefix}"
    cleaned = _NCNAME_BAD_RE.sub("_", _xs(raw))
    if not cleaned:
        cleaned = "x"
    base = f"{clean_prefix}_{cleaned}"
    cand = base
    suffix = 2
    while cand in used:
        cand = f"{base}_{suffix}"
        suffix += 1
    used.add(cand)
    return cand


def _tei(name: str) -> str:
    return f"{{{TEI_NS}}}{name}"


def _atomic_write_xml(root: etree._Element, out_path: Path) -> None:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    xml_bytes = etree.tostring(root, encoding="utf-8", xml_declaration=True, pretty_print=True)
    with tempfile.NamedTemporaryFile(
        dir=out.parent, prefix=f".{out.name}.", suffix=".tmp", delete=False
    ) as tf:
        tmp_path = Path(tf.name)
    try:
        tmp_path.write_bytes(xml_bytes)
        os.replace(tmp_path, out)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _append_text_segment(
    container: etree._Element,
    prev_el: etree._Element | None,
    chunk: str,
) -> None:
    if not chunk:
        return
    if prev_el is None:
        container.text = (container.text or "") + chunk
    else:
        prev_el.tail = (prev_el.tail or "") + chunk


def _strip_xml_illegal_with_spans(
    text: str,
    styles: list[ColorSpan],
) -> tuple[str, list[ColorSpan]]:
    if not _XML_ILLEGAL_RE.search(text):
        return text, styles
    pos = [0] * (len(text) + 1)
    kept: list[str] = []
    out_len = 0
    for idx, ch in enumerate(text):
        if _XML_ILLEGAL_RE.match(ch):
            pos[idx + 1] = out_len
        else:
            kept.append(ch)
            out_len += 1
            pos[idx + 1] = out_len
    remapped: list[ColorSpan] = []
    n = len(text)
    for sp in styles:
        s = pos[max(0, min(n, sp.offset))]
        e = pos[max(0, min(n, sp.offset + sp.length))]
        if e > s:
            remapped.append(ColorSpan(offset=s, length=e - s, color=sp.color, kind=sp.kind))
    return "".join(kept), remapped


def _append_styled_segments(
    container: etree._Element,
    text: str,
    styles: list[ColorSpan],
    *,
    after_el: etree._Element | None = None,
    script_profile: str = "",
) -> etree._Element | None:
    """Append styled text with safe splitting across overlapping ``ColorSpan`` ranges."""
    filtered_styles = filter_spans_for_profile(styles, script_profile)
    nfc_text, norm_styles = normalize_text_and_spans(text, filtered_styles)
    norm_text, norm_styles = _strip_xml_illegal_with_spans(nfc_text, norm_styles)
    if not norm_text:
        return after_el

    valid: list[tuple[int, int, str]] = []
    n = len(norm_text)
    for sp in norm_styles:
        s = max(0, sp.offset)
        e = min(n, sp.offset + sp.length)
        if e > s:
            valid.append((s, e, sp.kind))

    if not valid:
        _append_text_segment(container, after_el, norm_text)
        return after_el

    boundaries = sorted({0, n, *(s for s, _e, _k in valid), *(e for _s, e, _k in valid)})
    segments: list[tuple[int, int, tuple[str, ...]]] = []
    for idx in range(len(boundaries) - 1):
        a, b = boundaries[idx], boundaries[idx + 1]
        if b <= a:
            continue
        active_set = {k for s, e, k in valid if s <= a and e >= b}
        kinds = tuple(
            sorted(active_set, key=lambda k: (_CANONICAL_RANK.get(k, 100), k))
        )
        if segments and segments[-1][2] == kinds:
            prev_a, _prev_b, _ = segments[-1]
            segments[-1] = (prev_a, b, kinds)
        else:
            segments.append((a, b, kinds))

    prev_el = after_el
    for a, b, kinds in segments:
        chunk = norm_text[a:b]
        if not chunk:
            continue
        if not kinds:
            _append_text_segment(container, prev_el, chunk)
        else:
            hi = etree.Element(_tei("hi"), rend=" ".join(kinds))
            hi.text = chunk
            if prev_el is None:
                container.append(hi)
            else:
                container.insert(container.index(prev_el) + 1, hi)
            prev_el = hi
    return prev_el


def _append_line_content(
    parent: etree._Element,
    line: TextLine,
    *,
    script_profile: str = "",
) -> None:
    container = parent.getparent()
    if container is None:
        return
    _append_styled_segments(
        container,
        line.text,
        line.styles,
        after_el=parent,
        script_profile=script_profile,
    )


def _slice_styles(styles: list[ColorSpan], start: int, end: int) -> list[ColorSpan]:
    out: list[ColorSpan] = []
    for sp in styles:
        s = max(start, sp.offset)
        e = min(end, sp.offset + sp.length)
        if e > s:
            out.append(
                ColorSpan(
                    offset=s - start,
                    length=e - s,
                    color=sp.color,
                    kind=sp.kind,
                )
            )
    return out


def _build_tei_root(
    project: TypolithProject,
    page_count: int,
    *,
    encoding_note: str | None = None,
) -> tuple[etree._Element, etree._Element, etree._Element]:
    root = etree.Element(_tei("TEI"), nsmap={None: TEI_NS})
    header = etree.SubElement(root, _tei("teiHeader"))
    file_desc = etree.SubElement(header, _tei("fileDesc"))
    title_stmt = etree.SubElement(file_desc, _tei("titleStmt"))
    title_el = etree.SubElement(title_stmt, _tei("title"))
    title_el.text = _xs(project.manifest.name)
    pub_stmt = etree.SubElement(file_desc, _tei("publicationStmt"))
    pub_p = etree.SubElement(pub_stmt, _tei("p"))
    pub_p.text = _xs(f"Exported by Typolith (script_profile={project.manifest.script_profile}).")
    src_desc = etree.SubElement(file_desc, _tei("sourceDesc"))
    src_p = etree.SubElement(src_desc, _tei("p"))
    src_p.text = f"Pages: {page_count}"

    if encoding_note:
        enc_desc = etree.SubElement(header, _tei("encodingDesc"))
        proj_desc = etree.SubElement(enc_desc, _tei("projectDesc"))
        proj_p = etree.SubElement(proj_desc, _tei("p"))
        proj_p.text = _xs(encoding_note)

    facsimile = etree.SubElement(root, _tei("facsimile"))
    text_el = etree.SubElement(root, _tei("text"))
    body = etree.SubElement(text_el, _tei("body"))
    return root, facsimile, body


def _add_page_surface_zones(
    facsimile: etree._Element,
    page: Any,
    *,
    used_ids: set[str] | None = None,
    project: TypolithProject | None = None,
    archival_coords: bool = True,
) -> tuple[str, dict[int, str], dict[str, str]]:
    used = used_ids if used_ids is not None else set()
    transform = None
    meta: dict[str, Any] | None = None
    if project is not None and archival_coords:
        transform, meta = load_page_archival_transform(project, page.id)

    facs_page_id = _safe_xml_id("facs", page.id, used)
    surf_attrs: dict[str, str] = {
        "ulx": "0",
        "uly": "0",
        "lrx": str(transform.orig_w if transform is not None else page.width),
        "lry": str(transform.orig_h if transform is not None else page.height),
    }
    if transform is not None:
        surf_attrs["type"] = "archival"
    surface = etree.SubElement(facsimile, _tei("surface"), **surf_attrs)
    surface.set(f"{{{XML_NS}}}id", facs_page_id)
    backup_img = meta.get("backup_image") if isinstance(meta, dict) else None
    graphic_url = (
        f".geometry_originals/{backup_img}"
        if transform is not None and isinstance(backup_img, str) and backup_img
        else f"pages/{page.image_filename}"
    )
    etree.SubElement(surface, _tei("graphic"), url=_xs(graphic_url))

    zone_by_line_obj: dict[int, str] = {}
    zone_by_line_id: dict[str, str] = {}
    for region in sorted(page.regions, key=lambda r: r.reading_order):
        for line in sorted(region.lines, key=lambda ln: ln.reading_order):
            pts = line.polygon or line.baseline
            if pts:
                mapped_pts = (
                    map_points_to_archival(pts, transform, closed=bool(line.polygon))
                    if transform is not None
                    else pts
                )
                zone_id = _safe_xml_id(facs_page_id, line.id, used)
                zone = etree.SubElement(
                    surface,
                    _tei("zone"),
                    points=" ".join(f"{max(0, int(x))},{max(0, int(y))}" for x, y in mapped_pts),
                )
                zone.set(f"{{{XML_NS}}}id", zone_id)
                zone_by_line_obj[id(line)] = zone_id
                zone_by_line_id.setdefault(line.id, zone_id)
    return facs_page_id, zone_by_line_obj, zone_by_line_id


def export_tei_xml(
    project: TypolithProject,
    out_path: Path,
    page_ids: list[str] | None = None,
    *,
    dehyphenate: bool = False,
    archival_coords: bool = True,
) -> dict[str, int]:
    """Export project pages, zones, and transcriptions as a TEI P5 XML document."""
    targets = page_ids if page_ids is not None else list(project.manifest.pages)
    if not targets:
        raise ValueError("No pages to export")

    root, facsimile, body = _build_tei_root(project, len(targets))

    pages = [project.get_page(pid) for pid in targets]
    dehyph_by_page_reg: dict[tuple[str, str], dict[str, Any]] = {}
    if dehyphenate:
        bw, bh = build_book_vocabulary(project)
        dehyph_book = build_dehyphenated_book(
            pages,
            book_words=bw,
            book_hyphenated=bh,
            join_across_pages=True,
            join_across_columns=True,
        )
        for p_entry in dehyph_book["pages"]:
            for reg_entry in p_entry["regions"]:
                dehyph_by_page_reg[(p_entry["page_id"], reg_entry["region_id"])] = reg_entry

    from typolith.proofread.links import link_page_notes
    from typolith.proofread.tables import reconstruct_table_region

    total_lines = 0
    script_profile = project.manifest.script_profile
    used_xml_ids: set[str] = set()
    for page in pages:
        facs_page_id, zone_by_line_obj, zone_by_line_id = _add_page_surface_zones(
            facsimile,
            page,
            used_ids=used_xml_ids,
            project=project,
            archival_coords=archival_coords,
        )

        div = etree.SubElement(body, _tei("div"), type="page", n=_xs(page.id))
        etree.SubElement(div, _tei("pb"), n=_xs(page.id), facs=f"#{facs_page_id}")

        dc_stitches = build_dropcap_stitches(page)
        absorbed_dc = dc_stitches["absorbed_region_ids"]
        dc_by_line = dc_stitches["by_host_line"]
        dc_by_region = dc_stitches["by_host_region"]

        parallel_info = extract_parallel_layout(page)
        parallel_line_cols: dict[str, tuple[int, int]] = {}
        if parallel_info is not None:
            for row in parallel_info["aligned_rows"]:
                r_idx = int(row["row_index"])
                for col in row["columns"]:
                    c_idx = int(col["col_index"])
                    for lid in col.get("line_ids") or []:
                        parallel_line_cols[str(lid)] = (r_idx, c_idx)
        seg_ids_by_row: dict[int, dict[int, list[str]]] = {}

        has_notes = any(r.region_type in {"footnote", "marginalia"} for r in page.regions)
        fn_by_reg: dict[str, dict[str, Any]] = {}
        mg_by_reg: dict[str, dict[str, Any]] = {}
        if has_notes:
            note_links = link_page_notes(page)
            for fn in note_links["footnotes"]:
                fn_by_reg.setdefault(str(fn["footnote_region_id"]), fn)
            for mg in note_links["marginalia"]:
                mg_by_reg[str(mg["marginalia_region_id"])] = mg

        def _append_dc_initial(container: etree._Element, after_el: etree._Element | None, dc_info: dict[str, Any]) -> etree._Element:
            rend = "rubric initial" if dc_info.get("is_rubric") else "initial"
            hi = etree.Element(_tei("hi"), rend=rend)
            hi.text = _xs(dc_info["letter"])
            if after_el is None:
                container.append(hi)
            else:
                container.insert(container.index(after_el) + 1, hi)
            return hi

        for region in sorted(page.regions, key=lambda r: r.reading_order):
            if region.id in absorbed_dc:
                continue
            sorted_lines = sorted(region.lines, key=lambda ln: ln.reading_order)
            total_lines += len(sorted_lines)
            if is_catchword_region(region):
                catch_txt = " ".join(
                    unicodedata.normalize("NFC", ln.text or "").strip()
                    for ln in sorted_lines
                    if (ln.text or "").strip()
                )
                if catch_txt:
                    fw = etree.SubElement(div, _tei("fw"), type="catch", n=_xs(region.id))
                    fw.text = _xs(catch_txt)
                continue
            if region.region_type == "table":
                tbl = reconstruct_table_region(region, page_id=page.id)
                if tbl["rows_count"] > 0:
                    tbl_el = etree.SubElement(div, _tei("table"), n=_xs(region.id))
                    for row_item in tbl["rows"]:
                        row_role = "label" if row_item["is_header"] else "data"
                        row_el = etree.SubElement(tbl_el, _tei("row"), role=row_role)
                        for cell in row_item["cells"]:
                            cell_attrs: dict[str, str] = {}
                            if int(cell.get("colspan") or 1) > 1:
                                cell_attrs["cols"] = str(int(cell["colspan"]))
                            cell_el = etree.SubElement(row_el, _tei("cell"), **cell_attrs)
                            cell_el.text = _xs(cell.get("text") or "")
                    continue
            if region.region_type == "footnote":
                fn_info = fn_by_reg.get(region.id)
                note_attrs: dict[str, str] = {"place": "foot", "n": _xs(region.id)}
                if fn_info and fn_info.get("marker"):
                    note_attrs["n"] = _xs(fn_info["marker"])
                if fn_info and fn_info.get("anchor_line_id"):
                    anchor_zid = zone_by_line_id.get(str(fn_info["anchor_line_id"]))
                    if anchor_zid:
                        note_attrs["corresp"] = f"#{anchor_zid}"
                ab = etree.SubElement(div, _tei("note"), **note_attrs)
            elif region.region_type == "marginalia":
                mg_info = mg_by_reg.get(region.id)
                side = str(mg_info["side"]) if mg_info else "left"
                note_attrs = {"place": f"margin-{_xs(side)}", "n": _xs(region.id)}
                if mg_info and mg_info.get("anchor_line_id"):
                    anchor_zid = zone_by_line_id.get(str(mg_info["anchor_line_id"]))
                    if anchor_zid:
                        note_attrs["corresp"] = f"#{anchor_zid}"
                ab = etree.SubElement(div, _tei("note"), **note_attrs)
            else:
                ab = etree.SubElement(div, _tei("ab"), type=_xs(region.region_type), n=_xs(region.id))

            use_dehyph_block = dehyphenate and not (
                parallel_info is not None and region.id in parallel_info["consumed_region_ids"]
            )
            if use_dehyph_block:
                joined = dehyph_by_page_reg.get((page.id, region.id))
                if joined and joined["text"]:
                    dc_info = dc_by_region.get(region.id)
                    raw_txt = str(joined["text"])
                    raw_styles = [ColorSpan(**sp) for sp in joined["styles"]]
                    after_el: etree._Element | None = None
                    if dc_info is not None:
                        after_el = _append_dc_initial(ab, None, dc_info)
                        lead = len(raw_txt) - len(raw_txt.lstrip())
                        raw_txt = raw_txt[lead:]
                        if lead > 0 and raw_styles:
                            raw_styles = _slice_styles(raw_styles, lead, lead + len(raw_txt))
                    _append_styled_segments(
                        ab,
                        raw_txt,
                        raw_styles,
                        after_el=after_el,
                        script_profile=script_profile,
                    )
            else:
                prev_el: etree._Element | None = None
                for line in sorted_lines:
                    lb_attrs = {"n": _xs(line.id)}
                    zone_id = zone_by_line_obj.get(id(line))
                    if zone_id:
                        lb_attrs["facs"] = f"#{zone_id}"
                    lb = etree.Element(_tei("lb"), **lb_attrs)
                    if prev_el is None:
                        ab.append(lb)
                    else:
                        ab.insert(ab.index(prev_el) + 1, lb)

                    dc_info = dc_by_line.get(line.id)
                    raw_txt = line.text
                    raw_styles = list(line.styles)
                    if dc_info is not None:
                        lead = len(raw_txt) - len(raw_txt.lstrip())
                        raw_txt = raw_txt[lead:]
                        if lead > 0 and raw_styles:
                            raw_styles = _slice_styles(raw_styles, lead, lead + len(raw_txt))

                    col_key = parallel_line_cols.get(line.id)
                    if col_key is not None:
                        seg_id = _safe_xml_id("seg", f"{page.id}_{line.id}", used_xml_ids)
                        seg_el = etree.Element(_tei("seg"))
                        seg_el.set(f"{{{XML_NS}}}id", seg_id)
                        ab.insert(ab.index(lb) + 1, seg_el)
                        seg_after: etree._Element | None = None
                        if dc_info is not None:
                            seg_after = _append_dc_initial(seg_el, None, dc_info)
                        _append_styled_segments(
                            seg_el,
                            raw_txt,
                            raw_styles,
                            after_el=seg_after,
                            script_profile=script_profile,
                        )
                        seg_ids_by_row.setdefault(col_key[0], {}).setdefault(col_key[1], []).append(seg_id)
                        prev_el = seg_el
                    else:
                        after_el = lb
                        if dc_info is not None:
                            after_el = _append_dc_initial(ab, lb, dc_info)
                        res_el = _append_styled_segments(
                            ab,
                            raw_txt,
                            raw_styles,
                            after_el=after_el,
                            script_profile=script_profile,
                        )
                        prev_el = res_el if res_el is not None else after_el

        if parallel_info is not None and seg_ids_by_row:
            ncols = int(parallel_info["columns_count"])
            targ_func = " ".join(f"col{i + 1}" for i in range(ncols))
            link_grp = etree.SubElement(div, _tei("linkGrp"), type="parallel", targFunc=targ_func)
            for r_idx in sorted(seg_ids_by_row):
                col_map = seg_ids_by_row[r_idx]
                targets_row = [f"#{col_map[c][0]}" for c in sorted(col_map) if col_map[c]]
                if len(targets_row) >= 2:
                    etree.SubElement(link_grp, _tei("link"), target=" ".join(targets_row))

    _atomic_write_xml(root, out_path)
    return {"pages": len(targets), "lines": total_lines}


def export_tei_lex0(
    project: TypolithProject,
    out_path: Path,
    page_ids: list[str] | None = None,
    *,
    alphabet_profile: str | None = None,
    dehyphenate: bool = False,
    layout_mode: str | None = None,
    exclude_apparatus: bool | None = None,
) -> dict[str, int]:
    """Export a dictionary project in TEI Lex-0 structured ``<entry>`` markup."""
    targets = page_ids if page_ids is not None else list(project.manifest.pages)
    if not targets:
        raise ValueError("No pages to export")

    opts = resolve_effective_dictionary_options(
        project,
        alphabet_profile=alphabet_profile,
        layout_mode=layout_mode,
        exclude_apparatus=exclude_apparatus,
    )
    eff_alpha = str(opts["alphabet_profile"])
    eff_layout = str(opts["layout_mode"])
    eff_exclude = bool(opts["exclude_apparatus"])
    force_set: set[tuple[str, str]] = opts["force_headwords"]
    suppress_set: set[tuple[str, str]] = opts["suppress_headwords"]

    pages = [project.get_page(pid) for pid in targets]
    script_profile = project.manifest.script_profile
    bw, bh = build_book_vocabulary(project) if dehyphenate else (None, None)
    headwords, _line_flags = detect_dictionary_headwords_advanced(
        pages,
        alphabet_profile=eff_alpha,
        script_profile=script_profile,
        layout_mode=eff_layout,
        exclude_apparatus=eff_exclude,
        force_headwords=force_set,
        suppress_headwords=suppress_set,
    )
    hw_by_line = {(h["page_id"], h["line_id"]): h for h in headwords}
    apparatus_keys = detect_apparatus_line_ids(pages) if eff_exclude else set()
    parsed_dict = parse_dictionary_entries(
        pages,
        alphabet_profile=eff_alpha,
        script_profile=script_profile,
        dehyphenate=dehyphenate,
        book_words=bw,
        book_hyphenated=bh,
        layout_mode=eff_layout,
        exclude_apparatus=eff_exclude,
        force_headwords=force_set,
        suppress_headwords=suppress_set,
    )
    parsed_by_line = {(e["page_id"], e["line_id"]): e for e in parsed_dict["entries"]}

    root, facsimile, body = _build_tei_root(
        project,
        len(pages),
        encoding_note=(
            f"TEI Lex-0 dictionary encoding exported by Typolith "
            f"(script_profile={project.manifest.script_profile})."
        ),
    )

    used_xml_ids: set[str] = set()
    page_facs_map: dict[str, str] = {}
    line_zone_by_obj: dict[int, str] = {}
    line_zone_by_key: dict[tuple[str, str], str] = {}
    for page in pages:
        fp_id, z_obj, z_lid = _add_page_surface_zones(facsimile, page, used_ids=used_xml_ids)
        page_facs_map[page.id] = fp_id
        line_zone_by_obj.update(z_obj)
        for lid, zid in z_lid.items():
            line_zone_by_key[(page.id, lid)] = zid

    front_div: etree._Element | None = None
    cur_sense: etree._Element | None = None
    skip_sense_flush = False
    entry_count = 0
    total_lines = 0
    last_pb_container: etree._Element | None = None
    last_pb_page_id: str | None = None
    xml_id_by_parsed_id: dict[str, str] = {}
    pending_xref_els: list[tuple[etree._Element, str, str, str]] = []

    def _ensure_front() -> etree._Element:
        nonlocal front_div
        if front_div is None:
            front_div = etree.SubElement(body, _tei("div"), type="front")
        return front_div

    def _emit_pb_if_needed(container: etree._Element, page_id: str) -> etree._Element | None:
        nonlocal last_pb_container, last_pb_page_id
        if last_pb_container is container and last_pb_page_id == page_id:
            return None
        fp_id = page_facs_map.get(page_id)
        pb_attrs: dict[str, str] = {"n": _xs(page_id)}
        if fp_id:
            pb_attrs["facs"] = f"#{fp_id}"
        pb = etree.SubElement(container, _tei("pb"), **pb_attrs)
        last_pb_container = container
        last_pb_page_id = page_id
        return pb

    def _flush_lines_slice(
        container: etree._Element,
        page_id: str,
        reg_id: str,
        reg_type: str,
        lines_slice: list[TextLine],
    ) -> None:
        if not lines_slice:
            return
        _emit_pb_if_needed(container, page_id)
        if dehyphenate:
            joined = join_region_lines_dehyphenated(
                lines_slice,
                region_id=reg_id,
                region_type=reg_type,
                book_words=bw,
                book_hyphenated=bh,
            )
            if joined["text"]:
                holder_tag = "ab" if container is front_div else "seg"
                holder = etree.SubElement(container, _tei(holder_tag))
                _append_styled_segments(
                    holder,
                    joined["text"],
                    [ColorSpan(**sp) for sp in joined["styles"]],
                    script_profile=script_profile,
                )
        else:
            block = etree.SubElement(container, _tei("ab"), type=_xs(reg_type), n=_xs(reg_id)) if container is front_div else container
            prev_el: etree._Element | None = block[-1] if len(block) > 0 else None
            for ln in lines_slice:
                if not unicodedata.normalize("NFC", ln.text).strip():
                    continue
                lb_attrs: dict[str, str] = {"n": _xs(ln.id)}
                zid = line_zone_by_obj.get(id(ln)) or line_zone_by_key.get((page_id, ln.id))
                if zid:
                    lb_attrs["facs"] = f"#{zid}"
                lb = etree.Element(_tei("lb"), **lb_attrs)
                if prev_el is None:
                    block.append(lb)
                else:
                    block.insert(block.index(prev_el) + 1, lb)
                res_el = _append_styled_segments(
                    block,
                    ln.text,
                    ln.styles,
                    after_el=lb,
                    script_profile=script_profile,
                )
                prev_el = res_el if res_el is not None else lb

    for page in pages:
        for reg in sorted(page.regions, key=lambda r: r.reading_order):
            sorted_lines = sorted(reg.lines, key=lambda ln: ln.reading_order)
            total_lines += len(sorted_lines)
            if reg.region_type in {"ornament", "separator"}:
                continue
            if reg.region_type in {"header", "page-number"}:
                fw_type = "header" if reg.region_type == "header" else "pageNum"
                target = cur_sense if cur_sense is not None else _ensure_front()
                _emit_pb_if_needed(target, page.id)
                fw_text = " ".join(
                    unicodedata.normalize("NFC", ln.text).strip()
                    for ln in sorted_lines
                    if ln.text.strip()
                )
                if fw_text:
                    fw = etree.SubElement(target, _tei("fw"), type=fw_type)
                    fw.text = _xs(fw_text)
                continue

            pending: list[TextLine] = []
            for ln in sorted_lines:
                if (page.id, ln.id) in apparatus_keys:
                    continue
                hw = hw_by_line.get((page.id, ln.id))
                if hw is None:
                    pending.append(ln)
                    continue

                if pending:
                    if not skip_sense_flush:
                        target = cur_sense if cur_sense is not None else _ensure_front()
                        _flush_lines_slice(target, page.id, reg.id, reg.region_type, pending)
                    pending = []

                entry_count += 1
                parsed_entry = parsed_by_line.get((page.id, ln.id))
                if parsed_entry and str(parsed_entry.get("id") or "").startswith("e_"):
                    entry_id = _safe_xml_id("e", str(parsed_entry["id"])[2:], used_xml_ids)
                else:
                    entry_id = _safe_xml_id("entry", f"{entry_count:04d}", used_xml_ids)
                nfc_line, norm_styles = normalize_text_and_spans(
                    ln.text,
                    filter_spans_for_profile(ln.styles, script_profile),
                )
                norm_line, norm_styles = _strip_xml_illegal_with_spans(nfc_line, norm_styles)
                hw_text = _xs(unicodedata.normalize("NFC", str(hw["headword"])))
                lstrip_len = len(norm_line) - len(norm_line.lstrip())
                pos = norm_line.find(hw_text, lstrip_len)
                if pos < 0:
                    pos = lstrip_len
                lemma_end = min(len(norm_line), pos + len(hw_text))

                entry_attrs: dict[str, str] = {"n": hw_text}
                entry_zid = line_zone_by_obj.get(id(ln)) or line_zone_by_key.get((page.id, ln.id))
                if entry_zid:
                    entry_attrs["facs"] = f"#{entry_zid}"
                entry_el = etree.SubElement(
                    body,
                    _tei("entry"),
                    **entry_attrs,
                )
                entry_el.set(f"{{{XML_NS}}}id", entry_id)

                form_el = etree.SubElement(entry_el, _tei("form"), type="lemma")
                orth_el = etree.SubElement(form_el, _tei("orth"))
                _append_styled_segments(
                    orth_el,
                    norm_line[pos:lemma_end] or hw_text,
                    _slice_styles(norm_styles, pos, lemma_end),
                    script_profile=script_profile,
                )

                if parsed_entry:
                    xml_id_by_parsed_id[str(parsed_entry["id"])] = entry_id
                    for var_text in parsed_entry["variants"]:
                        var_form = etree.SubElement(entry_el, _tei("form"), type="variant")
                        var_orth = etree.SubElement(var_form, _tei("orth"))
                        var_orth.text = _xs(var_text)
                    if parsed_entry["grammar_labels"]:
                        gram_grp = etree.SubElement(entry_el, _tei("gramGrp"))
                        for lbl in parsed_entry["grammar_labels"]:
                            gram_el = etree.SubElement(gram_grp, _tei("gram"))
                            gram_el.text = _xs(lbl)

                multi_senses = parsed_entry["senses"] if parsed_entry and len(parsed_entry["senses"]) >= 2 else []
                if multi_senses:
                    skip_sense_flush = True
                    for s_idx, s_item in enumerate(multi_senses, start=1):
                        sense_el = etree.SubElement(
                            entry_el,
                            _tei("sense"),
                            n=_xs(s_item["index"]),
                        )
                        sense_el.set(f"{{{XML_NS}}}id", f"{entry_id}_s{s_idx}")
                        if s_idx == 1:
                            _emit_pb_if_needed(sense_el, page.id)
                            cur_sense = sense_el
                        def_el = etree.SubElement(sense_el, _tei("def"))
                        def_el.text = _xs(s_item["definition"])
                        for cit_item in s_item["citations"]:
                            cit_el = etree.SubElement(sense_el, _tei("cit"), type="example")
                            if cit_item.get("quote"):
                                q_el = etree.SubElement(cit_el, _tei("quote"))
                                q_el.text = _xs(cit_item["quote"])
                            if cit_item.get("source"):
                                bibl_el = etree.SubElement(cit_el, _tei("bibl"))
                                bibl_el.text = _xs(cit_item["source"])
                else:
                    skip_sense_flush = False
                    sense_el = etree.SubElement(entry_el, _tei("sense"))
                    sense_el.set(f"{{{XML_NS}}}id", f"{entry_id}_s1")
                    cur_sense = sense_el
                    _emit_pb_if_needed(sense_el, page.id)

                    rest_text = norm_line[lemma_end:].lstrip()
                    if rest_text:
                        rest_offset = len(norm_line) - len(rest_text)
                        rest_line = TextLine(
                            id=ln.id,
                            reading_order=ln.reading_order,
                            baseline=ln.baseline,
                            polygon=ln.polygon,
                            text=rest_text,
                            styles=_slice_styles(norm_styles, rest_offset, len(norm_line)),
                        )
                        pending.append(rest_line)

                if parsed_entry:
                    parsed_entry_id = str(parsed_entry["id"])
                    for xr_item in parsed_entry["cross_refs"]:
                        xr_el = etree.SubElement(entry_el, _tei("xr"), type="related")
                        lbl_el = etree.SubElement(xr_el, _tei("lbl"))
                        lbl_el.text = _xs(xr_item["marker"])
                        ref_el = etree.SubElement(xr_el, _tei("ref"))
                        ref_el.text = _xs(xr_item["target"])
                        pending_xref_els.append(
                            (
                                ref_el,
                                parsed_entry_id,
                                str(xr_item["marker"]).strip(),
                                str(xr_item["target"]).strip(),
                            )
                        )

            if pending:
                if not skip_sense_flush:
                    target = cur_sense if cur_sense is not None else _ensure_front()
                    _flush_lines_slice(target, page.id, reg.id, reg.region_type, pending)

    xref_graph = resolve_dictionary_xrefs(parsed_dict["entries"])
    xref_lookup = build_xref_lookup(xref_graph)
    for ref_el, src_id, marker_val, target_val in pending_xref_els:
        info = xref_lookup.get((src_id, marker_val, target_val))
        if info and info.get("match_kind") != "self":
            target_xml_id = xml_id_by_parsed_id.get(str(info["target_entry_id"]))
            if target_xml_id:
                ref_el.set("target", f"#{target_xml_id}")

    _atomic_write_xml(root, out_path)
    return {
        "pages": len(pages),
        "lines": total_lines,
        "entries": entry_count,
        "resolved_cross_refs": int(xref_graph["summary"]["resolved_count"]),
        "broken_cross_refs": int(xref_graph["summary"]["broken_count"]),
    }
