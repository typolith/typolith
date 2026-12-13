"""DOCX exporter preserving headings, inline rubrication colors, and historical fonts."""

from __future__ import annotations

import os
import re
import unicodedata
from pathlib import Path
from typing import TYPE_CHECKING

from ._complex_layout import (
    build_dropcap_stitches,
    extract_parallel_layout,
    is_catchword_region,
)
from ._text import (
    filter_spans_for_profile,
    is_church_slavonic_profile,
    is_civil_historical_profile,
    normalize_text_and_spans,
)

if TYPE_CHECKING:
    from typolith.ir.models import ColorSpan, TextLine
    from typolith.storage.project import TypolithProject

_CS_EXCLUSIVE_RE = re.compile(
    r"[\u0460\u0461\u0464-\u0471\u0476-\u0489\u1C80-\u1C8F\u2DE0-\u2DFF\uA640-\uA69F\uFE2E\uFE2F]"
)
_GREEK_RE = re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF]")
_WS_SPLIT_RE = re.compile(r"(\s+)")
_XML_ILLEGAL_RE = re.compile(
    r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F-\x84\x86-\x9F\ud800-\udfff\ufffe\uffff]"
)


def _xs(val: object) -> str:
    """Strip characters that are illegal in XML 1.0 (dirty OCR control chars)."""
    return _XML_ILLEGAL_RE.sub("", str(val))


def _strip_xml_illegal_with_spans(
    text: str,
    styles: list[ColorSpan],
) -> tuple[str, list[ColorSpan]]:
    from typolith.ir.models import ColorSpan as _ColorSpan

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
            remapped.append(_ColorSpan(offset=s, length=e - s, color=sp.color, kind=sp.kind))
    return "".join(kept), remapped


def _parse_hex_rgb(color: str) -> tuple[int, int, int]:
    cleaned = color.strip().lstrip("#")
    if len(cleaned) == 6:
        try:
            return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))
        except ValueError:
            pass
    return (0xB2, 0x22, 0x22)


def _resolve_chunk_font(
    chunk: str,
    default_font: str | None,
    active_kinds: set[str],
    *,
    allow_cs_switch: bool = True,
) -> str | None:
    if "greek" in active_kinds or _GREEK_RE.search(chunk):
        return "Noto Serif"
    if allow_cs_switch and ("cs" in active_kinds or _CS_EXCLUSIVE_RE.search(chunk)):
        return "Ponomar Unicode"
    return default_font or "Noto Serif"


def _set_run_font(run: object, font_name: str) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    run.font.name = font_name  # type: ignore[attr-defined]
    rpr = run._element.get_or_add_rPr()  # type: ignore[attr-defined]
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), font_name)


def _set_run_spaced(run: object, val: int = 24) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    rpr = run._element.get_or_add_rPr()  # type: ignore[attr-defined]
    spacing = rpr.find(qn("w:spacing"))
    if spacing is None:
        spacing = OxmlElement("w:spacing")
        rpr.append(spacing)
    spacing.set(qn("w:val"), str(val))


def _add_shaped_runs(
    paragraph: object,
    chunk: str,
    *,
    default_font: str | None,
    active_kinds: set[str],
    is_bold: bool,
    is_italic: bool,
    is_spaced: bool,
    rubric_rgb: tuple[int, int, int] | None,
    is_superscript: bool = False,
    allow_cs_switch: bool = True,
) -> None:
    from docx.shared import RGBColor

    # Split into word/whitespace runs unless explicit cs/greek span locks the whole chunk
    if (allow_cs_switch and "cs" in active_kinds) or "greek" in active_kinds:
        tokens = [chunk]
    else:
        tokens = [tok for tok in _WS_SPLIT_RE.split(chunk) if tok]

    grouped: list[tuple[str, str | None]] = []
    for tok in tokens:
        if tok.isspace():
            if grouped:
                prev_txt, prev_font = grouped[-1]
                grouped[-1] = (prev_txt + tok, prev_font)
            else:
                grouped.append(
                    (tok, _resolve_chunk_font(tok, default_font, active_kinds, allow_cs_switch=allow_cs_switch))
                )
            continue
        chosen_font = _resolve_chunk_font(
            tok, default_font, active_kinds, allow_cs_switch=allow_cs_switch
        )
        if grouped and grouped[-1][1] == chosen_font:
            prev_txt, prev_font = grouped[-1]
            grouped[-1] = (prev_txt + tok, prev_font)
        else:
            grouped.append((tok, chosen_font))

    for run_text, chosen_font in grouped:
        run = paragraph.add_run(run_text)  # type: ignore[attr-defined]
        if chosen_font:
            _set_run_font(run, chosen_font)
        if is_bold:
            run.bold = True
        if is_italic:
            run.italic = True
        if is_spaced:
            _set_run_spaced(run)
        if is_superscript:
            run.font.superscript = True
        if rubric_rgb is not None:
            r, g, bl = rubric_rgb
            run.font.color.rgb = RGBColor(r, g, bl)


def _append_styled_line(
    paragraph: object,
    line: TextLine,
    font_name: str | None,
    *,
    script_profile: str = "",
) -> None:
    filtered_styles = filter_spans_for_profile(line.styles, script_profile)
    text, norm_styles = normalize_text_and_spans(line.text, filtered_styles)
    text, norm_styles = _strip_xml_illegal_with_spans(text, norm_styles)
    allow_cs_switch = not is_civil_historical_profile(script_profile)
    n = len(text)
    if not text:
        return
    if not norm_styles:
        _add_shaped_runs(
            paragraph,
            text,
            default_font=font_name,
            active_kinds=set(),
            is_bold=False,
            is_italic=False,
            is_spaced=False,
            rubric_rgb=None,
            allow_cs_switch=allow_cs_switch,
        )
        return

    boundaries = {0, n}
    valid: list[ColorSpan] = []
    for sp in norm_styles:
        start = max(0, min(n, sp.offset))
        end = max(start, min(n, sp.offset + sp.length))
        if end > start:
            boundaries.add(start)
            boundaries.add(end)
            valid.append(sp)

    pts = sorted(boundaries)
    for a, b in zip(pts, pts[1:]):
        chunk = text[a:b]
        active = [sp for sp in valid if sp.offset <= a and (sp.offset + sp.length) >= b]
        kinds = {sp.kind for sp in active}
        rubric_sp = next((sp for sp in active if sp.kind == "rubric"), None)
        _add_shaped_runs(
            paragraph,
            chunk,
            default_font=font_name,
            active_kinds=kinds,
            is_bold="bold" in kinds,
            is_italic="italic" in kinds,
            is_spaced="spaced" in kinds,
            rubric_rgb=_parse_hex_rgb(rubric_sp.color) if rubric_sp is not None else None,
            is_superscript="superscript" in kinds,
            allow_cs_switch=allow_cs_switch,
        )


def _append_dropcap_prefix(paragraph: object, dc_info: dict[str, Any], font_name: str | None) -> None:
    from docx.shared import RGBColor

    active_kinds = {"cs"} if any(sp.kind == "cs" for sp in (dc_info.get("styles") or [])) else set()
    chosen_font = _resolve_chunk_font(str(dc_info["letter"]), font_name, active_kinds, allow_cs_switch=True)
    run = paragraph.add_run(str(dc_info["letter"]))  # type: ignore[attr-defined]
    if chosen_font:
        _set_run_font(run, chosen_font)
    run.bold = True
    if dc_info.get("is_rubric"):
        run.font.color.rgb = RGBColor(0xB2, 0x22, 0x22)


def _strip_line_leading_ws(line: TextLine) -> TextLine:
    from typolith.ir.models import ColorSpan as _ColorSpan

    raw = line.text or ""
    lead = len(raw) - len(raw.lstrip())
    if lead <= 0:
        return line
    shifted = [
        _ColorSpan(
            offset=max(0, sp.offset - lead),
            length=min(len(raw), sp.offset + sp.length) - max(lead, sp.offset),
            color=sp.color,
            kind=sp.kind,
        )
        for sp in line.styles
        if min(len(raw), sp.offset + sp.length) > max(lead, sp.offset)
    ]
    return line.model_copy(update={"text": raw[lead:], "styles": shifted})


def export_docx(
    project: TypolithProject,
    out_docx: Path,
    page_ids: list[str] | None = None,
    dehyphenate: bool = False,
) -> dict[str, int | str]:
    """Export project pages into a Microsoft Word `.docx` document."""
    try:
        from docx import Document
    except ImportError as exc:
        raise RuntimeError(
            "python-docx is not installed. Install with `pip install 'typolith[docx]'`."
        ) from exc

    from docx.shared import Pt, RGBColor
    from typolith.proofread.links import link_page_notes
    from typolith.proofread.structure import build_book_vocabulary, build_dehyphenated_book
    from typolith.proofread.tables import reconstruct_table_region

    targets = list(page_ids) if page_ids is not None else list(project.manifest.pages)
    out = Path(out_docx)
    out.parent.mkdir(parents=True, exist_ok=True)

    script_profile = project.manifest.script_profile
    font_name = (
        "Ponomar Unicode"
        if is_church_slavonic_profile(script_profile)
        else "Noto Serif"
    )
    doc = Document()
    doc.add_heading(_xs(project.manifest.name), level=0)

    exported_lines = 0
    joins_merged = 0
    cross_page_joins = 0
    pages = [project.get_page(pid) for pid in targets]

    def _style_note_paragraph(para: object, reg_type: str, side: str = "left") -> None:
        if reg_type == "footnote":
            for r in para.runs:  # type: ignore[attr-defined]
                if r.font.size is None:
                    r.font.size = Pt(9)
                if r.font.color.rgb is None:
                    r.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
        elif reg_type == "marginalia":
            prefix = "[←] " if side == "left" else "[→] "
            first_run = para.runs[0] if getattr(para, "runs", None) else None  # type: ignore[attr-defined]
            if first_run is not None:
                first_run.text = prefix + first_run.text
            for r in para.runs:  # type: ignore[attr-defined]
                r.italic = True
                if r.font.size is None:
                    r.font.size = Pt(9.5)
                if r.font.color.rgb is None:
                    r.font.color.rgb = RGBColor(0x4A, 0x44, 0x3D)

    def _add_docx_table(src_reg) -> None:
        tbl_data = reconstruct_table_region(src_reg)
        rows_data = tbl_data.get("rows") or []
        num_cols = int(tbl_data.get("cols_count") or 0)
        if not rows_data or num_cols <= 0:
            return
        tbl = doc.add_table(rows=len(rows_data), cols=num_cols)
        try:
            tbl.style = "Table Grid"
        except (KeyError, ValueError):
            pass
        for r_idx, row_item in enumerate(rows_data):
            row_cells = tbl.rows[r_idx].cells
            is_header = bool(row_item.get("is_header"))
            for cell_item in row_item.get("cells") or []:
                c0 = int(cell_item.get("col") or 0)
                span = max(1, int(cell_item.get("colspan") or 1))
                if c0 >= num_cols:
                    continue
                target_cell = row_cells[c0]
                if span > 1 and c0 + span - 1 < num_cols:
                    target_cell = target_cell.merge(row_cells[c0 + span - 1])
                para = target_cell.paragraphs[0]
                para.text = ""
                txt = _xs(unicodedata.normalize("NFC", str(cell_item.get("text") or "")))
                if txt:
                    run = para.add_run(txt)
                    _set_run_font(run, font_name or "Noto Serif")
                    if is_header:
                        run.bold = True

    def _add_docx_parallel_table(parallel_info: dict[str, Any]) -> None:
        rows_data = parallel_info.get("aligned_rows") or []
        num_cols = int(parallel_info.get("columns_count") or 0)
        if not rows_data or num_cols < 2:
            return
        scripts = parallel_info.get("column_scripts") or [f"Col {i + 1}" for i in range(num_cols)]
        tbl = doc.add_table(rows=len(rows_data) + 1, cols=num_cols)
        try:
            tbl.style = "Table Grid"
        except (KeyError, ValueError):
            pass
        for c_idx in range(num_cols):
            para = tbl.rows[0].cells[c_idx].paragraphs[0]
            para.text = ""
            sc = str(scripts[c_idx]) if c_idx < len(scripts) else script_profile
            run = para.add_run(f"Колонка {c_idx + 1} ({sc})")
            _set_run_font(run, font_name or "Noto Serif")
            run.bold = True
        for r_idx, row_item in enumerate(rows_data, start=1):
            cols = row_item.get("columns") or []
            for c_idx in range(num_cols):
                para = tbl.rows[r_idx].cells[c_idx].paragraphs[0]
                para.text = ""
                col = cols[c_idx] if c_idx < len(cols) else {}
                txt = _xs(unicodedata.normalize("NFC", str(col.get("text") or "")))
                if txt:
                    sc = str(col.get("script") or (scripts[c_idx] if c_idx < len(scripts) else ""))
                    kinds = {"cs"} if sc == "cu" else set()
                    _add_shaped_runs(
                        para,
                        txt,
                        default_font="Ponomar Unicode" if sc == "cu" else (font_name or "Noto Serif"),
                        active_kinds=kinds,
                        is_bold=False,
                        is_italic=False,
                        is_spaced=False,
                        rubric_rgb=None,
                        allow_cs_switch=True,
                    )

    if dehyphenate:
        bw, bh = build_book_vocabulary(project)
        dehyph_book = build_dehyphenated_book(
            pages,
            book_words=bw,
            book_hyphenated=bh,
            join_across_pages=True,
            join_across_columns=True,
        )
        joins_merged = int(dehyph_book["total_joins"])
        cross_page_joins = len(dehyph_book["cross_page_joins"])
        dehyph_by_page = {p["page_id"]: p for p in dehyph_book["pages"]}

        for page in pages:
            doc.add_heading(_xs(page.id), level=1)
            dc_stitches = build_dropcap_stitches(page)
            absorbed_dc = dc_stitches["absorbed_region_ids"]
            dc_by_region = dc_stitches["by_host_region"]
            parallel_info = extract_parallel_layout(page)
            parallel_done = False

            marg_sides: dict[str, str] = {}
            if any(r.region_type == "marginalia" for r in page.regions):
                links = link_page_notes(page)
                marg_sides = {str(mg["marginalia_region_id"]): str(mg["side"]) for mg in links["marginalia"]}
            reg_by_id = {r.id: r for r in page.regions}
            p_entry = dehyph_by_page.get(page.id, {"regions": []})
            for reg_entry in p_entry["regions"]:
                rid = reg_entry["region_id"]
                rtype = reg_entry["region_type"]
                if rid in absorbed_dc or rtype == "catchword":
                    continue
                if parallel_info is not None and rid in parallel_info["consumed_region_ids"]:
                    if rid == parallel_info["first_region_id"] and not parallel_done:
                        _add_docx_parallel_table(parallel_info)
                        parallel_done = True
                    continue
                if rtype == "table":
                    src_reg = reg_by_id.get(rid)
                    if src_reg is not None:
                        _add_docx_table(src_reg)
                    continue
                merged_line = reg_entry["merged_line"]
                if not merged_line.text.strip():
                    continue
                if rtype == "heading":
                    para = doc.add_heading("", level=2)
                else:
                    para = doc.add_paragraph()
                dc_info = dc_by_region.get(rid)
                if dc_info is not None:
                    _append_dropcap_prefix(para, dc_info, font_name)
                    merged_line = _strip_line_leading_ws(merged_line)
                _append_styled_line(para, merged_line, font_name=font_name, script_profile=script_profile)
                if rtype in {"footnote", "marginalia"}:
                    _style_note_paragraph(
                        para,
                        rtype,
                        marg_sides.get(rid, "left"),
                    )
            exported_lines += sum(
                1
                for reg in page.regions
                if not is_catchword_region(reg) and reg.id not in absorbed_dc
                for ln in reg.lines
                if ln.text.strip()
            )
    else:
        for page in pages:
            doc.add_heading(_xs(page.id), level=1)
            dc_stitches = build_dropcap_stitches(page)
            absorbed_dc = dc_stitches["absorbed_region_ids"]
            dc_by_line = dc_stitches["by_host_line"]
            parallel_info = extract_parallel_layout(page)
            parallel_done = False

            marg_sides = {}
            if any(r.region_type == "marginalia" for r in page.regions):
                links = link_page_notes(page)
                marg_sides = {str(mg["marginalia_region_id"]): str(mg["side"]) for mg in links["marginalia"]}
            for region in sorted(page.regions, key=lambda r: r.reading_order):
                if region.id in absorbed_dc or is_catchword_region(region):
                    continue
                sorted_lines = sorted(region.lines, key=lambda ln: ln.reading_order)
                non_empty = [ln for ln in sorted_lines if ln.text.strip()]
                if not non_empty:
                    continue
                if parallel_info is not None and region.id in parallel_info["consumed_region_ids"]:
                    if region.id == parallel_info["first_region_id"] and not parallel_done:
                        _add_docx_parallel_table(parallel_info)
                        parallel_done = True
                    exported_lines += len(non_empty)
                    continue
                if region.region_type == "table":
                    _add_docx_table(region)
                    exported_lines += len(non_empty)
                    continue
                if region.region_type == "heading":
                    para = doc.add_heading("", level=2)
                else:
                    para = doc.add_paragraph()
                for idx, ln in enumerate(non_empty):
                    if idx > 0:
                        para.add_run("\n" if region.region_type != "heading" else " ")
                    dc_info = dc_by_line.get(ln.id)
                    if dc_info is not None:
                        _append_dropcap_prefix(para, dc_info, font_name)
                        ln = _strip_line_leading_ws(ln)
                    _append_styled_line(para, ln, font_name=font_name, script_profile=script_profile)
                    exported_lines += 1
                if region.region_type in {"footnote", "marginalia"}:
                    _style_note_paragraph(
                        para,
                        region.region_type,
                        marg_sides.get(region.id, "left"),
                    )

    tmp = out.with_name(f".{out.name}.tmp")
    try:
        doc.save(str(tmp))
        os.replace(tmp, out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    res: dict[str, int | str] = {"pages": len(targets), "lines": exported_lines, "out_path": str(out)}
    if dehyphenate:
        res["joins_merged"] = joins_merged
        res["cross_page_joins"] = cross_page_joins
    return res
