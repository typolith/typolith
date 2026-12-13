"""Markdown exporter preserving page boundaries, regions, and inline rubrication/styles."""

from __future__ import annotations

import html
import os
import re
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typolith.ir.models import ColorSpan, TextLine
    from typolith.storage.project import TypolithProject

from ._complex_layout import build_dropcap_stitches, extract_parallel_layout, is_catchword_region


def format_line_markdown(line: TextLine, include_rubric_html: bool = True) -> str:
    """Render a TextLine to Markdown with inline rubrication/bold/italic spans."""
    text = line.text
    if not text or not line.styles:
        return text

    n = len(text)
    boundaries = {0, n}
    valid_spans: list[ColorSpan] = []
    for sp in line.styles:
        start = max(0, min(n, sp.offset))
        end = max(start, min(n, sp.offset + sp.length))
        if end > start:
            boundaries.add(start)
            boundaries.add(end)
            valid_spans.append(sp)

    if not valid_spans:
        return text

    pts = sorted(boundaries)
    out: list[str] = []
    for a, b in zip(pts, pts[1:]):
        chunk = text[a:b]
        active = [sp for sp in valid_spans if sp.offset <= a and (sp.offset + sp.length) >= b]
        kinds = {sp.kind for sp in active}
        if "bold" in kinds or "italic" in kinds or (include_rubric_html and "superscript" in kinds):
            lead = len(chunk) - len(chunk.lstrip())
            trail = len(chunk) - len(chunk.rstrip())
            core = chunk[lead : len(chunk) - trail if trail else len(chunk)]
            if core:
                if "bold" in kinds:
                    core = f"**{core}**"
                if "italic" in kinds:
                    core = f"*{core}*"
                if include_rubric_html and "superscript" in kinds:
                    core = f"<sup>{core}</sup>"
                chunk = (
                    chunk[:lead]
                    + core
                    + (chunk[len(chunk) - trail :] if trail else "")
                )
        if include_rubric_html and "rubric" in kinds:
            rubric_color = next((sp.color for sp in active if sp.kind == "rubric"), "#B22222")
            chunk = f'<span style="color:{html.escape(rubric_color, quote=True)}">{chunk}</span>'
        out.append(chunk)
    return "".join(out)


def _render_line_with_footnote_refs(
    line: TextLine,
    callout_refs: list[tuple[int, int, str]],
    *,
    include_rubric_html: bool,
) -> str:
    if not callout_refs or not line.text:
        return format_line_markdown(line, include_rubric_html=include_rubric_html)
    from typolith.ir.models import ColorSpan as _CS
    from typolith.ir.models import TextLine as _TL

    # Split text outside matched footnote markers and preserve inline styles on remaining slices
    sorted_refs = sorted(callout_refs, key=lambda item: item[0])
    parts: list[str] = []
    pos = 0
    for s, e, ref_id in sorted_refs:
        if s < pos:
            continue
        if s > pos:
            seg_styles = [
                _CS(
                    offset=max(0, sp.offset - pos),
                    length=min(s, sp.offset + sp.length) - max(pos, sp.offset),
                    color=sp.color,
                    kind=sp.kind,
                )
                for sp in line.styles
                if min(s, sp.offset + sp.length) > max(pos, sp.offset)
            ]
            parts.append(
                format_line_markdown(
                    _TL(id=line.id, reading_order=line.reading_order, text=line.text[pos:s], styles=seg_styles),
                    include_rubric_html=include_rubric_html,
                )
            )
        parts.append(f"[^{ref_id}]")
        pos = e
    if pos < len(line.text):
        seg_styles = [
            _CS(
                offset=max(0, sp.offset - pos),
                length=min(len(line.text), sp.offset + sp.length) - max(pos, sp.offset),
                color=sp.color,
                kind=sp.kind,
            )
            for sp in line.styles
            if min(len(line.text), sp.offset + sp.length) > max(pos, sp.offset)
        ]
        parts.append(
            format_line_markdown(
                _TL(id=line.id, reading_order=line.reading_order, text=line.text[pos:], styles=seg_styles),
                include_rubric_html=include_rubric_html,
            )
        )
    return "".join(parts)


def _dropcap_md_prefix(dc_info: dict, *, include_rubric_html: bool) -> str:
    ch = str(dc_info.get("letter") or "").strip()
    if include_rubric_html and dc_info.get("is_rubric"):
        return f'<span style="color:#B22222">{html.escape(ch, quote=False)}</span>'
    return ch


def _strip_md_line_ws(line: TextLine) -> TextLine:
    from typolith.ir.models import ColorSpan as _CS

    raw = line.text or ""
    lead = len(raw) - len(raw.lstrip())
    if lead <= 0:
        return line
    shifted = [
        _CS(
            offset=max(0, sp.offset - lead),
            length=min(len(raw), sp.offset + sp.length) - max(lead, sp.offset),
            color=sp.color,
            kind=sp.kind,
        )
        for sp in line.styles
        if min(len(raw), sp.offset + sp.length) > max(lead, sp.offset)
    ]
    return line.model_copy(update={"text": raw[lead:], "styles": shifted})


def export_markdown(
    project: TypolithProject,
    out_md: Path,
    page_ids: list[str] | None = None,
    include_rubric_html: bool = True,
    dehyphenate: bool = False,
) -> dict[str, int | str]:
    """Export project pages to a structured Markdown document."""
    from typolith.engines.medieval_layout import format_parallel_markdown
    from typolith.proofread.links import link_page_notes
    from typolith.proofread.structure import build_book_vocabulary, build_dehyphenated_book
    from typolith.proofread.tables import format_table_markdown, reconstruct_table_region

    targets = list(page_ids) if page_ids is not None else list(project.manifest.pages)
    out = Path(out_md)
    out.parent.mkdir(parents=True, exist_ok=True)

    sections: list[str] = [f"# {project.manifest.name}", ""]
    exported_lines = 0
    joins_merged = 0
    cross_page_joins = 0
    pages = [project.get_page(pid) for pid in targets]

    def _page_note_maps(page) -> tuple[dict[str, list[tuple[int, int, str]]], dict[str, str], list[tuple[str, str]], dict[str, str]]:
        has_notes_regions = any(r.region_type in {"footnote", "marginalia"} for r in page.regions)
        if not has_notes_regions:
            return {}, {}, [], {}
        links = link_page_notes(page)
        callouts_by_line: dict[str, list[tuple[int, int, str]]] = {}
        matched_fn_lines: dict[str, str] = {}
        fn_defs: list[tuple[str, str]] = []
        for idx, fn in enumerate(links["footnotes"], start=1):
            if fn["matched"] and fn.get("anchor_line_id"):
                safe_pid = re.sub(r"[^A-Za-z0-9_-]+", "_", str(page.id)).strip("_") or "p"
                ref_id = f"fn-{safe_pid}-{idx}"
                callouts_by_line.setdefault(str(fn["anchor_line_id"]), []).append(
                    (int(fn["anchor_offset"]), int(fn["anchor_offset"]) + int(fn["anchor_length"]), ref_id)
                )
                for flid in fn.get("footnote_line_ids", []):
                    matched_fn_lines[str(flid)] = ref_id
                fn_defs.append((ref_id, str(fn["text"])))
        marg_side_by_reg = {
            str(mg["marginalia_region_id"]): str(mg["side"]) for mg in links["marginalia"]
        }
        return callouts_by_line, matched_fn_lines, fn_defs, marg_side_by_reg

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
            sections.append(f"## {page.id}")
            sections.append("")
            dc_stitches = build_dropcap_stitches(page)
            absorbed_dc = dc_stitches["absorbed_region_ids"]
            dc_by_region = dc_stitches["by_host_region"]
            dc_by_line = dc_stitches["by_host_line"]
            parallel_info = extract_parallel_layout(page)
            parallel_done = False

            callouts_by_line, matched_fn_lines, fn_defs, marg_side_by_reg = _page_note_maps(page)
            p_entry = dehyph_by_page.get(page.id, {"regions": []})
            reg_by_id = {r.id: r for r in page.regions}
            for reg_entry in p_entry["regions"]:
                reg_id = reg_entry["region_id"]
                reg_type = reg_entry["region_type"]
                src_reg = reg_by_id.get(reg_id)
                if reg_id in absorbed_dc or reg_type == "catchword":
                    continue
                if parallel_info is not None and reg_id in parallel_info["consumed_region_ids"]:
                    if reg_id == parallel_info["first_region_id"] and not parallel_done:
                        par_md = format_parallel_markdown(parallel_info)
                        if par_md:
                            sections.append(par_md)
                            sections.append("")
                        parallel_done = True
                    continue
                if reg_type == "table" and src_reg is not None:
                    tbl_md = format_table_markdown(reconstruct_table_region(src_reg, page_id=page.id))
                    if tbl_md:
                        sections.append(tbl_md)
                        sections.append("")
                    continue
                if reg_type == "footnote" and src_reg and src_reg.lines and all(ln.id in matched_fn_lines for ln in src_reg.lines):
                    continue
                if src_reg is not None and any(ln.id in callouts_by_line for ln in src_reg.lines):
                    lines_out = []
                    for line in sorted(src_reg.lines, key=lambda ln: ln.reading_order):
                        if reg_type == "footnote" and line.id in matched_fn_lines:
                            continue
                        dc_info = dc_by_line.get(line.id)
                        work_ln = _strip_md_line_ws(line) if dc_info is not None else line
                        rendered_ln = _render_line_with_footnote_refs(
                            work_ln,
                            callouts_by_line.get(line.id, []),
                            include_rubric_html=include_rubric_html,
                        )
                        if dc_info is not None:
                            rendered_ln = _dropcap_md_prefix(dc_info, include_rubric_html=include_rubric_html) + rendered_ln
                        if rendered_ln.strip():
                            lines_out.append(rendered_ln)
                    if lines_out:
                        if reg_type == "heading":
                            sections.append(f"### {' '.join(lines_out)}")
                        elif reg_type == "marginalia":
                            side = marg_side_by_reg.get(reg_id, "left")
                            side_tag = "Margin L" if side == "left" else "Margin R"
                            sections.append(f"> *{side_tag}:* {' '.join(lines_out)}")
                        else:
                            sections.append("\n".join(lines_out))
                        sections.append("")
                    continue
                merged_line = reg_entry["merged_line"]
                if merged_line.text.strip():
                    dc_info = dc_by_region.get(reg_id)
                    work_merged = _strip_md_line_ws(merged_line) if dc_info is not None else merged_line
                    rendered = format_line_markdown(
                        work_merged, include_rubric_html=include_rubric_html
                    )
                    if dc_info is not None:
                        rendered = _dropcap_md_prefix(dc_info, include_rubric_html=include_rubric_html) + rendered
                    if reg_type == "heading":
                        sections.append(f"### {rendered}")
                    elif reg_type == "marginalia":
                        side = marg_side_by_reg.get(reg_id, "left")
                        side_tag = "Margin L" if side == "left" else "Margin R"
                        sections.append(f"> *{side_tag}:* {rendered}")
                    else:
                        sections.append(rendered)
                    sections.append("")
            for ref_id, fn_txt in fn_defs:
                sections.append(f"[^{ref_id}]: {fn_txt}")
            if fn_defs:
                sections.append("")
            exported_lines += sum(
                1
                for reg in page.regions
                if not is_catchword_region(reg) and reg.id not in absorbed_dc
                for ln in reg.lines
                if ln.text.strip()
            )
    else:
        for page in pages:
            sections.append(f"## {page.id}")
            sections.append("")
            dc_stitches = build_dropcap_stitches(page)
            absorbed_dc = dc_stitches["absorbed_region_ids"]
            dc_by_line = dc_stitches["by_host_line"]
            parallel_info = extract_parallel_layout(page)
            parallel_done = False

            callouts_by_line, matched_fn_lines, fn_defs, marg_side_by_reg = _page_note_maps(page)
            for region in sorted(page.regions, key=lambda r: r.reading_order):
                if region.id in absorbed_dc or is_catchword_region(region):
                    continue
                if parallel_info is not None and region.id in parallel_info["consumed_region_ids"]:
                    if region.id == parallel_info["first_region_id"] and not parallel_done:
                        par_md = format_parallel_markdown(parallel_info)
                        if par_md:
                            sections.append(par_md)
                            sections.append("")
                        parallel_done = True
                    exported_lines += sum(1 for ln in region.lines if ln.text.strip())
                    continue
                if region.region_type == "table":
                    tbl_md = format_table_markdown(reconstruct_table_region(region, page_id=page.id))
                    if tbl_md:
                        sections.append(tbl_md)
                        sections.append("")
                    exported_lines += sum(1 for ln in region.lines if ln.text.strip())
                    continue
                sorted_lines = sorted(region.lines, key=lambda ln: ln.reading_order)
                lines_out = []
                for line in sorted_lines:
                    if region.region_type == "footnote" and line.id in matched_fn_lines:
                        exported_lines += 1
                        continue
                    dc_info = dc_by_line.get(line.id)
                    work_ln = _strip_md_line_ws(line) if dc_info is not None else line
                    rendered = _render_line_with_footnote_refs(
                        work_ln,
                        callouts_by_line.get(line.id, []),
                        include_rubric_html=include_rubric_html,
                    )
                    if dc_info is not None:
                        rendered = _dropcap_md_prefix(dc_info, include_rubric_html=include_rubric_html) + rendered
                    if rendered.strip():
                        lines_out.append(rendered)
                        exported_lines += 1
                if lines_out:
                    if region.region_type == "heading":
                        sections.append(f"### {' '.join(lines_out)}")
                    elif region.region_type == "marginalia":
                        side = marg_side_by_reg.get(region.id, "left")
                        side_tag = "Margin L" if side == "left" else "Margin R"
                        sections.append(f"> *{side_tag}:* {' '.join(lines_out)}")
                    else:
                        sections.append("\n".join(lines_out))
                    sections.append("")
            for ref_id, fn_txt in fn_defs:
                sections.append(f"[^{ref_id}]: {fn_txt}")
            if fn_defs:
                sections.append("")

    text_out = "\n".join(sections).rstrip() + "\n"
    with tempfile.NamedTemporaryFile(
        dir=out.parent, prefix=f".{out.name}.", suffix=".tmp", delete=False
    ) as tf:
        tmp_path = Path(tf.name)
    try:
        tmp_path.write_text(text_out, encoding="utf-8")
        os.replace(tmp_path, out)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    res: dict[str, int | str] = {"pages": len(targets), "lines": exported_lines, "out_path": str(out)}
    if dehyphenate:
        res["joins_merged"] = joins_merged
        res["cross_page_joins"] = cross_page_joins
    return res
