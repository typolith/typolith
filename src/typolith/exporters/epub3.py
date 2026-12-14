"""Standalone EPUB 3.3 exporter (stdlib only).

Produces a reflowable e-book from a Typolith project: semantic XHTML5 chapters
split on heading regions, a navigation document with table of contents and page
list (print page breaks), footnote and marginalia linking, reconstructed tables,
optional structured dictionary entries and an optionally embedded font.
"""

from __future__ import annotations

import html
import os
import re
import tempfile
import unicodedata
import uuid
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from typolith.ir.models import ColorSpan, Page, TextRegion
from typolith.proofread.links import link_page_notes
from typolith.proofread.structure import build_book_vocabulary, build_dehyphenated_book
from typolith.proofread.tables import extract_page_tables

from ._complex_layout import build_dropcap_stitches, extract_parallel_layout, is_catchword_region
from ._text import (
    filter_spans_for_profile,
    is_church_slavonic_profile,
    is_civil_historical_profile,
    normalize_text_and_spans,
    remap_intervals_to_nfc,
)

if TYPE_CHECKING:
    from typolith.storage.project import TypolithProject

XHTML_NS = "http://www.w3.org/1999/xhtml"
EPUB_NS = "http://www.idpf.org/2007/ops"
FALLBACK_PAGES_PER_CHAPTER = 20
FONT_FILE = "PonomarUnicode.ttf"
CIVIL_FONT_FILE = "NotoSerif-Regular.ttf"
CIVIL_ITALIC_FONT_FILE = "NotoSerif-Italic.ttf"

_INVALID_XML_RE = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff\ud800-\udfff]")
_REF_ATTR_RE = re.compile(r' href="\x00ref:([^\x00]*)\x00"')
_ID_RE = re.compile(r' id="([^"]+)"')
_SPAN_ORDER = ("rubric", "bold", "italic", "spaced", "superscript", "cs", "greek", "latin")
_SPAN_LANG = {"cs": "cu", "greek": "el", "latin": "la"}
_SKIP_TYPES = frozenset({"header", "page-number", "footnote", "catchword"})


# --------------------------------------------------------------------------- helpers


def _clean(text: str) -> str:
    """Replace characters illegal in XML 1.0 with spaces (length preserving)."""
    return _INVALID_XML_RE.sub(" ", text or "")


def _esc(text: str) -> str:
    return html.escape(_clean(text), quote=False)


def _attr(text: str) -> str:
    return html.escape(_clean(text), quote=True)


def _safe_id(raw: str) -> str:
    out = re.sub(r"[^A-Za-z0-9_.-]", "_", raw or "")
    return out or "x"


def _safe_xml_id(raw: str, prefix: str = "x") -> str:
    out = _safe_id(raw)
    if not (out[0].isalpha() or out[0] == "_"):
        return f"{prefix}-{out}"
    return out


def _ref(target_id: str) -> str:
    return f"\x00ref:{target_id}\x00"


def _plain(text: str) -> str:
    return re.sub(r"\s+", " ", _clean(text)).strip()


def language_for_profile(script_profile: str) -> str:
    """Map a Typolith script profile to a BCP 47 language tag."""
    p = (script_profile or "").lower()
    if p.startswith(("cu", "church")) or "synodal" in p or "slav" in p:
        return "cu"
    if p.startswith("be") or "belarus" in p:
        return "be"
    if p.startswith(("el", "grc")) or "greek" in p or "polytonic" in p:
        return "el"
    if p.startswith("la") or "latin" in p:
        return "la"
    if p.startswith("en") or "english" in p:
        return "en"
    if p.startswith("ru") or "1918" in p or "russian" in p:
        return "ru"
    return "und"


def _font_paths(script_profile: str = "cu-synodal", *, include_cs_font: bool = False) -> list[Path]:
    fonts_dir = Path(__file__).resolve().parents[1] / "fonts"
    names: list[str] = []
    if is_church_slavonic_profile(script_profile):
        names.extend([FONT_FILE, CIVIL_FONT_FILE])
    elif is_civil_historical_profile(script_profile):
        names.extend([CIVIL_FONT_FILE, CIVIL_ITALIC_FONT_FILE])
    else:
        names.extend([CIVIL_FONT_FILE, CIVIL_ITALIC_FONT_FILE])
        low_prof = (script_profile or "").lower()
        if include_cs_font or low_prof.startswith("en") or "english" in low_prof:
            names.append(FONT_FILE)
    out = [fonts_dir / fn for fn in names if (fonts_dir / fn).is_file()]
    if not out and (fonts_dir / FONT_FILE).is_file():
        out.append(fonts_dir / FONT_FILE)
    return out


def _font_path(script_profile: str = "cu-synodal") -> Path | None:
    paths = _font_paths(script_profile)
    return paths[0] if paths else None


@dataclass
class _Anchor:
    offset: int
    length: int
    href_id: str
    own_id: str


def _render_text(
    text: str,
    spans: list[ColorSpan],
    anchors: list[_Anchor] | None = None,
    *,
    script_profile: str = "",
) -> str:
    """Render text with inline spans as well-nested XHTML (never overlapping tags)."""
    text = _clean(text)
    anchors = anchors or []
    filtered_spans = filter_spans_for_profile(spans, script_profile)
    nfc_text, norm_spans = normalize_text_and_spans(text, filtered_spans)
    if anchors and text != nfc_text:
        _, mapped_anchors = remap_intervals_to_nfc(
            text, [(an.offset, an.offset + an.length) for an in anchors]
        )
        anchors = [
            _Anchor(s, e - s, an.href_id, an.own_id)
            for an, (s, e) in zip(anchors, mapped_anchors)
            if e > s
        ]
    text = nfc_text
    spans = norm_spans
    n = len(text)
    if n == 0:
        return ""
    valid_spans = []
    for sp in spans:
        a, b = max(0, sp.offset), min(n, sp.offset + sp.length)
        if b > a and sp.kind in _SPAN_ORDER:
            valid_spans.append((a, b, sp.kind))
    valid_anchors = []
    for an in anchors:
        a, b = max(0, an.offset), min(n, an.offset + an.length)
        if b > a:
            valid_anchors.append((a, b, an))
    points = {0, n}
    for a, b, _ in valid_spans:
        points.update((a, b))
    for a, b, _ in valid_anchors:
        points.update((a, b))
    bounds = sorted(points)

    groups: list[list[Any]] = []  # [start, end, kinds, anchor_index]
    for start, end in zip(bounds, bounds[1:]):
        kinds = tuple(k for k in _SPAN_ORDER if any(a <= start and end <= b and kk == k for a, b, kk in valid_spans))
        aidx = next((i for i, (a, b, _) in enumerate(valid_anchors) if a <= start and end <= b), -1)
        if groups and groups[-1][2] == kinds and groups[-1][3] == aidx:
            groups[-1][1] = end
        else:
            groups.append([start, end, kinds, aidx])

    out: list[str] = []
    open_anchor = -1
    for gi, (start, end, kinds, aidx) in enumerate(groups):
        if aidx != open_anchor:
            an = valid_anchors[aidx][2]
            out.append(
                f'<a epub:type="noteref" role="doc-noteref" id="{_attr(an.own_id)}" '
                f'href="{_ref(an.href_id)}">'
            )
            open_anchor = aidx
        piece = html.escape(text[start:end], quote=False)
        if kinds:
            cls = " ".join(kinds)
            lang = next((_SPAN_LANG[k] for k in kinds if k in _SPAN_LANG), None)
            lang_attr = f' lang="{lang}" xml:lang="{lang}"' if lang else ""
            piece = f'<span class="{cls}"{lang_attr}>{piece}</span>'
        out.append(piece)
        next_aidx = groups[gi + 1][3] if gi + 1 < len(groups) else -1
        if open_anchor != -1 and next_aidx != open_anchor:
            out.append("</a>")
            open_anchor = -1
    return "".join(out)


# --------------------------------------------------------------------------- builder


@dataclass
class _Chapter:
    title: str | None = None
    body: list[str] = field(default_factory=list)
    has_content: bool = False
    has_heading: bool = False
    page_count: int = 0
    first_label: str = ""
    last_label: str = ""
    filename: str = ""


class _Builder:
    def __init__(self, name: str, lang: str, include_pagebreaks: bool, fallback_split: bool) -> None:
        self.name = name
        self.lang = lang
        self.include_pagebreaks = include_pagebreaks
        self.fallback_split = fallback_split
        self.chapters: list[_Chapter] = [_Chapter()]
        self.pagebreaks: list[tuple[str, str]] = []  # (anchor id, label)
        self.pending_pagebreak: tuple[str, str] | None = None
        self.cur_label = ""
        self._used_ids: set[str] = set()

    def alloc_id(self, candidate: str) -> str:
        base = candidate or "x"
        if base not in self._used_ids:
            self._used_ids.add(base)
            return base
        idx = 2
        while f"{base}_{idx}" in self._used_ids:
            idx += 1
        uid = f"{base}_{idx}"
        self._used_ids.add(uid)
        return uid

    @property
    def cur(self) -> _Chapter:
        return self.chapters[-1]

    def new_chapter(self, title: str | None = None) -> None:
        self.chapters.append(_Chapter(title=title))

    def start_page(self, page_id: str, label: str) -> None:
        self.cur_label = label
        if self.fallback_split and self.cur.page_count >= FALLBACK_PAGES_PER_CHAPTER:
            self.new_chapter()
        self.cur.page_count += 1
        if not self.cur.first_label:
            self.cur.first_label = label
        self.cur.last_label = label
        self.pending_pagebreak = (self.alloc_id(f"page-{_safe_id(page_id)}"), label)

    def flush_pagebreak(self) -> None:
        if self.pending_pagebreak is None:
            return
        pid, label = self.pending_pagebreak
        self.pending_pagebreak = None
        if not self.include_pagebreaks:
            return
        self.cur.body.append(
            f'<span epub:type="pagebreak" role="doc-pagebreak" id="{pid}" '
            f'title="{_attr(label)}" aria-label="{_attr(label)}"></span>'
        )
        self.pagebreaks.append((pid, label))

    def add_block(self, markup: str) -> None:
        self.flush_pagebreak()
        self.cur.body.append(markup)
        self.cur.has_content = True

    def add_heading(self, inner: str, plain: str, hid: str) -> None:
        if self.cur.has_content:
            self.new_chapter()
            if not self.cur.first_label:
                self.cur.first_label = self.cur_label
                self.cur.last_label = self.cur_label
                self.cur.page_count = 1
        self.flush_pagebreak()
        level = 2 if self.cur.has_heading else 1
        if not self.cur.has_heading:
            self.cur.title = plain or None
        self.cur.has_heading = True
        self.cur.body.append(f'<h{level} id="{_attr(hid)}">{inner}</h{level}>')


def _page_label(page: Page, ordinal: int) -> str:
    for reg in page.regions:
        if reg.region_type == "page-number":
            txt = _plain(" ".join(ln.text for ln in reg.lines))
            if txt:
                return txt
    return str(ordinal)


def _region_lines(reg: TextRegion):
    return [ln for ln in sorted(reg.lines, key=lambda x: x.reading_order) if (ln.text or "").strip()]


def _line_mode_html(
    reg: TextRegion,
    anchors_by_line: dict[str, list[_Anchor]],
    *,
    script_profile: str = "",
) -> tuple[str, str]:
    parts: list[str] = []
    plains: list[str] = []
    for ln in _region_lines(reg):
        parts.append(
            _render_text(
                ln.text,
                ln.styles,
                anchors_by_line.get(ln.id),
                script_profile=script_profile,
            )
        )
        plains.append(unicodedata.normalize("NFC", ln.text))
    return " ".join(parts), _plain(" ".join(plains))


def _strip_line_leading_ws(line):
    text = line.text or ""
    lead = len(text) - len(text.lstrip())
    if lead <= 0:
        return line
    shifted = [
        ColorSpan(
            offset=max(0, sp.offset - lead),
            length=min(len(text), sp.offset + sp.length) - max(lead, sp.offset),
            color=sp.color,
            kind=sp.kind,
        )
        for sp in line.styles
        if min(len(text), sp.offset + sp.length) > max(lead, sp.offset)
    ]
    return line.model_copy(update={"text": text[lead:], "styles": shifted})


def _render_parallel_columns(parallel_info: dict[str, Any], pid_safe: str, script_profile: str = "") -> str:
    rows = parallel_info.get("aligned_rows") or []
    ncols = int(parallel_info.get("columns_count") or 0)
    scripts = parallel_info.get("column_scripts") or [f"Col {i + 1}" for i in range(ncols)]
    head_cells = "".join(
        f'<th scope="col">{_esc(f"Col {i + 1} ({scripts[i] if i < len(scripts) else script_profile})")}</th>'
        for i in range(ncols)
    )
    body_rows: list[str] = []
    for row in rows:
        cols = row.get("columns") or []
        tds: list[str] = []
        for idx in range(ncols):
            col = cols[idx] if idx < len(cols) else {}
            sc = str(col.get("script") or (scripts[idx] if idx < len(scripts) else ""))
            txt = str(col.get("text") or "")
            if sc == "cu":
                tds.append(f'<td class="cs" lang="cu" xml:lang="cu">{_esc(txt)}</td>')
            else:
                tds.append(f"<td>{_esc(txt)}</td>")
        body_rows.append("<tr>" + "".join(tds) + "</tr>")
    return (
        f'<table class="parallel-columns" id="{_attr(pid_safe)}">'
        f"<thead><tr>{head_cells}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody></table>"
    )


def _flow_html(
    page: Page,
    reg: TextRegion,
    dehyph: dict[tuple[str, str], dict[str, Any]],
    anchors_by_line: dict[str, list[_Anchor]],
    *,
    script_profile: str = "",
) -> tuple[str, str]:
    has_anchor = any(ln.id in anchors_by_line for ln in reg.lines)
    entry = dehyph.get((page.id, reg.id))
    if entry is not None and not has_anchor:
        spans = [ColorSpan(**sp) for sp in entry["styles"]]
        return (
            _render_text(entry["text"], spans, script_profile=script_profile),
            _plain(unicodedata.normalize("NFC", entry["text"])),
        )
    return _line_mode_html(reg, anchors_by_line, script_profile=script_profile)


def _render_table(table: dict[str, Any], tid: str) -> str:
    rows = table.get("rows") or []
    head: list[str] = []
    body: list[str] = []
    in_head = True
    for row in rows:
        is_header = bool(row.get("is_header"))
        if not is_header:
            in_head = False
        tag = "th" if is_header else "td"
        cells = []
        for cell in row.get("cells") or []:
            span = int(cell.get("colspan") or 1)
            span_attr = f' colspan="{span}"' if span > 1 else ""
            scope = ' scope="col"' if tag == "th" and in_head else ""
            cells.append(f"<{tag}{scope}{span_attr}>{_esc(str(cell.get('text') or ''))}</{tag}>")
        line = "<tr>" + "".join(cells) + "</tr>"
        (head if (is_header and in_head) else body).append(line)
    parts = [f'<table class="table" id="{_attr(tid)}">']
    if head:
        parts.append("<thead>" + "".join(head) + "</thead>")
    parts.append("<tbody>" + "".join(body) + "</tbody></table>")
    return "".join(parts)


def _render_page(
    b: _Builder,
    page: Page,
    ordinal: int,
    dehyph: dict[tuple[str, str], dict[str, Any]],
    stats: dict[str, int],
    *,
    script_profile: str = "",
) -> None:
    label = _page_label(page, ordinal)
    b.start_page(page.id, label)
    pid = _safe_id(page.id)

    has_notes = any(r.region_type in {"footnote", "marginalia"} for r in page.regions)
    links = link_page_notes(page) if has_notes else {"footnotes": [], "marginalia": []}
    footnotes = links["footnotes"]
    marg_by_region = {m["marginalia_region_id"]: m for m in links["marginalia"]}

    anchors_by_line: dict[str, list[_Anchor]] = {}
    emitted_fnrefs: set[str] = set()
    fn_pair_by_idx: dict[int, tuple[str, str]] = {}
    for i, fn in enumerate(footnotes, start=1):
        fn_id = b.alloc_id(f"fn-{pid}-{i}")
        fnref_id = b.alloc_id(f"fnref-{pid}-{i}")
        fn_pair_by_idx[i] = (fn_id, fnref_id)
        if not fn.get("matched") or fn.get("anchor_offset") is None:
            continue
        lst = anchors_by_line.setdefault(fn["anchor_line_id"], [])
        off, ln_ = int(fn["anchor_offset"]), int(fn["anchor_length"] or 1)
        if any(off < a.offset + a.length and a.offset < off + ln_ for a in lst):
            continue
        lst.append(_Anchor(off, ln_, fn_id, fnref_id))
        emitted_fnrefs.add(fnref_id)

    tables = {t["region_id"]: t for t in extract_page_tables(page)["tables"]} if any(
        r.region_type == "table" for r in page.regions
    ) else {}

    sorted_regions = sorted(page.regions, key=lambda r: r.reading_order)
    reg_id_map = {reg.id: b.alloc_id(f"r-{pid}-{_safe_id(reg.id)}") for reg in sorted_regions}

    dc_stitches = build_dropcap_stitches(page)
    absorbed_dc = dc_stitches["absorbed_region_ids"]
    dc_by_region = dc_stitches["by_host_region"]
    parallel_info = extract_parallel_layout(page)
    parallel_done = False

    dropcap: str | None = None
    for reg in sorted_regions:
        rt = reg.region_type
        if rt in _SKIP_TYPES or is_catchword_region(reg) or reg.id in absorbed_dc:
            continue
        rid = reg_id_map[reg.id]
        if parallel_info is not None and reg.id in parallel_info["consumed_region_ids"]:
            if reg.id == parallel_info["first_region_id"] and not parallel_done:
                b.add_block(_render_parallel_columns(parallel_info, f"par-{rid}", script_profile=script_profile))
                for cr in sorted_regions:
                    if cr.id in parallel_info["consumed_region_ids"]:
                        stats["lines"] += len(_region_lines(cr))
                parallel_done = True
            continue
        if rt == "separator":
            b.add_block(f'<hr class="separator" id="{_attr(rid)}"/>')
            continue
        if rt == "table":
            tbl = tables.get(reg.id)
            if tbl is not None:
                b.add_block(_render_table(tbl, rid))
                stats["tables"] += 1
                continue
        dc_info = dc_by_region.get(reg.id)
        if dc_info is not None:
            norm_lines = [
                _strip_line_leading_ws(ln) if ln.id == dc_info["host_line_id"] else ln
                for ln in reg.lines
            ]
            work_reg = reg.model_copy(update={"lines": norm_lines})
            work_dehyph = dict(dehyph)
            entry = work_dehyph.get((page.id, reg.id))
            if entry is not None:
                raw_t = str(entry["text"])
                lead = len(raw_t) - len(raw_t.lstrip())
                if lead > 0:
                    entry = {
                        **entry,
                        "text": raw_t[lead:],
                        "styles": [
                            {
                                **sp,
                                "offset": max(0, int(sp["offset"]) - lead),
                                "length": min(len(raw_t), int(sp["offset"]) + int(sp["length"]))
                                - max(lead, int(sp["offset"])),
                            }
                            for sp in entry.get("styles") or []
                            if min(len(raw_t), int(sp["offset"]) + int(sp["length"]))
                            > max(lead, int(sp["offset"]))
                        ],
                    }
                    work_dehyph[(page.id, reg.id)] = entry
            inner, plain = _flow_html(
                page, work_reg, work_dehyph, anchors_by_line, script_profile=script_profile
            )
        else:
            inner, plain = _flow_html(
                page, reg, dehyph, anchors_by_line, script_profile=script_profile
            )
        if not plain:
            continue
        stats["lines"] += len(_region_lines(reg))
        if rt == "drop-capital":
            dropcap = inner
            continue
        if dc_info is not None:
            inner = f'<span class="dropcap">{_esc(dc_info["letter"])}</span>{inner}'
        elif dropcap is not None and rt in {"paragraph", "heading", "other"}:
            inner = f'<span class="dropcap">{dropcap}</span>{inner}'
            dropcap = None
        if rt == "heading":
            b.add_heading(inner, plain, rid)
        elif rt == "marginalia":
            m = marg_by_region.get(reg.id)
            side = (m or {}).get("side", "left")
            back = ""
            if m and m.get("matched") and m.get("anchor_region_id"):
                target = reg_id_map.get(
                    m["anchor_region_id"], f"r-{pid}-{_safe_id(m['anchor_region_id'])}"
                )
                back = f' <a class="backref" epub:type="backlink" href="{_ref(target)}">\u2191</a>'
            b.add_block(
                f'<aside class="marginalia side-{side}" epub:type="annotation" id="{_attr(rid)}">'
                f"<p>{inner}{back}</p></aside>"
            )
            stats["marginalia"] += 1
        elif rt == "ornament":
            b.add_block(f'<p class="ornament" id="{_attr(rid)}">{inner}</p>')
        else:
            cls = "" if rt == "paragraph" else f' class="{_safe_id(rt)}"'
            b.add_block(f'<p{cls} id="{_attr(rid)}">{inner}</p>')
    if dropcap is not None:
        b.add_block(f'<p class="dropcap-only"><span class="dropcap">{dropcap}</span></p>')

    for i, fn in enumerate(footnotes, start=1):
        text = _esc(fn.get("text") or "")
        if not text.strip():
            continue
        fn_id, fnref_id = fn_pair_by_idx[i]
        back = ""
        if fnref_id in emitted_fnrefs:
            back = f'<a class="backref" epub:type="backlink" href="{_ref(fnref_id)}">\u2191</a> '
        b.add_block(
            f'<aside class="footnote" epub:type="footnote" role="doc-footnote" id="{_attr(fn_id)}">'
            f"<p>{back}{text}</p></aside>"
        )
        stats["footnotes"] += 1
    b.flush_pagebreak()


def _first_letter(headword: str) -> str:
    for ch in unicodedata.normalize("NFD", headword or ""):
        if ch.isalpha():
            return unicodedata.normalize("NFC", ch).upper()
    return "#"


def _norm_target(text: str) -> str:
    try:
        from typolith.proofread.dictionary import _norm_key

        return str(_norm_key(text))
    except Exception:  # pragma: no cover - defensive
        return unicodedata.normalize("NFC", text).lower()


def _slice_entry_spans(raw_styles: list[ColorSpan], start: int, end: int) -> list[ColorSpan]:
    out: list[ColorSpan] = []
    for sp in raw_styles:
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


def _render_entry(
    entry: dict[str, Any],
    by_key: dict[str, str],
    *,
    script_profile: str = "",
) -> str:
    eid = _safe_xml_id(entry["id"], "e")
    parts = [f'<article class="entry" id="{eid}">']
    parts.append(f'<h2 class="headword">{_esc(entry["headword"])}</h2>')
    if entry.get("variants"):
        parts.append(f'<p class="variants">{_esc(", ".join(entry["variants"]))}</p>')
    if entry.get("grammar_labels"):
        labels = " ".join(f'<abbr class="gram">{_esc(g)}</abbr>' for g in entry["grammar_labels"])
        parts.append(f'<p class="grammar">{labels}</p>')
    if entry.get("is_cross_ref_only"):
        refs = entry.get("cross_refs") or []
        links = []
        for r in refs:
            target = by_key.get(_norm_target(r["target"]))
            tgt = (
                f'<a href="{_ref(target)}">{_esc(r["target"])}</a>' if target else f"<i>{_esc(r['target'])}</i>"
            )
            links.append(f'<span class="xref-marker">{_esc(r["marker"])}</span> {tgt}')
        parts.append(f'<p class="xref">{"; ".join(links)}</p>')
    else:
        raw_text = str(entry.get("raw_text") or "")
        raw_styles = [
            sp if isinstance(sp, ColorSpan) else ColorSpan(**sp)
            for sp in (entry.get("raw_styles") or [])
        ]
        search_from = 0
        for sense in entry.get("senses") or []:
            idx = str(sense.get("index", ""))
            no = f'<span class="sense-no">{_esc(idx)}</span> ' if idx and idx != "0" else ""
            defn = str(sense.get("definition") or "")
            defn_html = _esc(defn)
            if defn and raw_styles and raw_text:
                pos = raw_text.find(defn, search_from)
                if pos >= 0:
                    sense_spans = _slice_entry_spans(raw_styles, pos, pos + len(defn))
                    search_from = pos + len(defn)
                    if sense_spans:
                        defn_html = _render_text(defn, sense_spans, script_profile=script_profile)
            parts.append(f'<p class="sense">{no}{defn_html}</p>')
        refs = entry.get("cross_refs") or []
        if refs:
            links = []
            for r in refs:
                target = by_key.get(_norm_target(r["target"]))
                tgt = (
                    f'<a href="{_ref(target)}">{_esc(r["target"])}</a>'
                    if target
                    else f"<i>{_esc(r['target'])}</i>"
                )
                links.append(f'<span class="xref-marker">{_esc(r["marker"])}</span> {tgt}')
            parts.append(f'<p class="xref">{"; ".join(links)}</p>')
    parts.append("</article>")
    return "".join(parts)


def _render_dictionary(
    b: _Builder,
    pages: list[Page],
    labels: list[str],
    parsed: dict[str, Any],
    stats: dict[str, int],
    *,
    script_profile: str = "",
) -> None:
    entries = parsed["entries"]
    by_key: dict[str, str] = {}
    for e in entries:
        by_key.setdefault(str(e["normalized_headword"]), _safe_xml_id(e["id"], "e"))
    page_pos = {p.id: i for i, p in enumerate(pages)}
    next_page = 0
    letter: str | None = None

    def start_up_to(idx: int) -> None:
        nonlocal next_page
        while next_page <= idx and next_page < len(pages):
            b.flush_pagebreak()
            b.start_page(pages[next_page].id, labels[next_page])
            next_page += 1

    for e in entries:
        start_up_to(page_pos.get(e["page_id"], next_page))
        lt = _first_letter(e["headword"])
        if lt != letter:
            letter = lt
            if b.cur.has_content:
                b.new_chapter()
                b.cur.first_label = b.cur_label
                b.cur.last_label = b.cur_label
                b.cur.page_count = 1
            b.flush_pagebreak()
            b.cur.title = lt
            b.cur.has_heading = True
            b.cur.body.append(f'<h1 class="letter">{_esc(lt)}</h1>')
        b.add_block(_render_entry(e, by_key, script_profile=script_profile))
        stats["entries"] += 1
    start_up_to(len(pages) - 1)
    b.flush_pagebreak()


# --------------------------------------------------------------------------- documents


def _css(embed_fonts: list[Path] | bool, script_profile: str = "cu-synodal") -> str:
    if isinstance(embed_fonts, bool):
        embed_list = _font_paths(script_profile) if embed_fonts else []
    else:
        embed_list = list(embed_fonts)
    embedded_names = {p.name for p in embed_list}
    faces: list[str] = []
    if FONT_FILE in embedded_names:
        faces.append(
            '@font-face {\n  font-family: "Ponomar Unicode";\n'
            '  src: url("../fonts/PonomarUnicode.ttf") format("truetype");\n'
            "  font-weight: normal;\n  font-style: normal;\n}\n"
        )
    if CIVIL_FONT_FILE in embedded_names:
        faces.append(
            '@font-face {\n  font-family: "Noto Serif";\n'
            '  src: url("../fonts/NotoSerif-Regular.ttf") format("truetype");\n'
            "  font-weight: 400 700;\n  font-style: normal;\n}\n"
        )
    if CIVIL_ITALIC_FONT_FILE in embedded_names:
        faces.append(
            '@font-face {\n  font-family: "Noto Serif";\n'
            '  src: url("../fonts/NotoSerif-Italic.ttf") format("truetype");\n'
            "  font-weight: 400 700;\n  font-style: italic;\n}\n"
        )
    font_face = "".join(faces)

    if is_church_slavonic_profile(script_profile) and FONT_FILE in embedded_names:
        body_font = '"Ponomar Unicode", "Noto Serif", Georgia, "Times New Roman", serif'
    elif CIVIL_FONT_FILE in embedded_names:
        if FONT_FILE in embedded_names:
            body_font = '"Noto Serif", "Ponomar Unicode", Georgia, "Times New Roman", serif'
        else:
            body_font = '"Noto Serif", Georgia, "Times New Roman", serif'
    else:
        body_font = 'Georgia, "Times New Roman", serif'

    if is_civil_historical_profile(script_profile):
        cs_rule = ".cs { font-family: inherit; }\n"
    elif FONT_FILE in embedded_names:
        cs_rule = f'.cs {{ font-family: "Ponomar Unicode", {body_font}; }}\n'
    else:
        cs_rule = ".cs { font-family: inherit; }\n"
    return (
        f"{font_face}"
        f"body {{ font-family: {body_font}; line-height: 1.5; margin: 0 5%; }}\n"
        "h1, h2 { font-weight: bold; line-height: 1.25; margin: 1.2em 0 0.6em; }\n"
        "h1 { font-size: 1.6em; text-align: center; }\n"
        "h2 { font-size: 1.25em; }\n"
        "p { margin: 0 0 0.7em; text-align: justify; text-indent: 1em; }\n"
        "p.ornament { text-align: center; text-indent: 0; }\n"
        ".rubric { color: #b02a20; }\n"
        ".bold { font-weight: bold; }\n"
        ".italic { font-style: italic; }\n"
        ".spaced { letter-spacing: 0.12em; }\n"
        ".superscript { vertical-align: super; font-size: 0.75em; line-height: 0; }\n"
        f"{cs_rule}"
        ".dropcap { float: left; font-size: 3em; line-height: 0.85; padding-right: 0.08em; color: #b02a20; }\n"
        ".marginalia { margin: 0.6em 0 0.6em 1.5em; padding-left: 0.6em; border-left: 2px solid #b02a20;"
        " font-size: 0.85em; font-style: italic; }\n"
        ".marginalia p { text-indent: 0; margin: 0; }\n"
        ".footnote { margin: 0.4em 0; font-size: 0.85em; border-top: 1px dotted #888; padding-top: 0.2em; }\n"
        ".footnote p { text-indent: 0; margin: 0; }\n"
        ".backref { text-decoration: none; }\n"
        "a[epub|type~=\"noteref\"] { text-decoration: none; }\n"
        "hr.separator { border: 0; border-top: 1px solid #888; margin: 1em 20%; }\n"
        "table.table { border-collapse: collapse; width: 100%; margin: 1em 0; font-size: 0.9em; }\n"
        "table.table th, table.table td { border: 1px solid #999; padding: 0.25em 0.5em; vertical-align: top; }\n"
        "table.table th { background: #eee; font-weight: bold; }\n"
        "table.parallel-columns { border-collapse: collapse; width: 100%; margin: 1em 0; font-size: 0.92em; }\n"
        "table.parallel-columns th, table.parallel-columns td { border: 1px solid #bbb; padding: 0.35em 0.55em; vertical-align: top; width: 50%; }\n"
        "table.parallel-columns th { background: #f3efe6; font-weight: bold; text-align: left; }\n"
        "article.entry { margin: 0 0 0.8em; }\n"
        "article.entry p { text-indent: 0; margin: 0 0 0.2em; }\n"
        ".headword { font-size: 1.1em; font-weight: bold; margin: 0.8em 0 0.2em; }\n"
        ".variants { font-style: italic; }\n"
        ".gram { font-style: italic; text-decoration: none; }\n"
        ".sense-no { font-weight: bold; }\n"
        ".xref-marker { font-style: italic; }\n"
    )


def _chapter_xhtml(title: str, body: str, lang: str, idx: int) -> str:
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n<!DOCTYPE html>\n'
        f'<html xmlns="{XHTML_NS}" xmlns:epub="{EPUB_NS}" lang="{lang}" xml:lang="{lang}">\n'
        f'<head><meta charset="utf-8"/><title>{_esc(title)}</title>'
        '<link rel="stylesheet" type="text/css" href="styles/book.css"/></head>\n'
        f'<body><section epub:type="chapter" role="doc-chapter" id="chapter-{idx:03d}">\n'
        + "\n".join(body.split("\n"))
        + "\n</section></body></html>\n"
    )


def _nav_xhtml(
    title: str,
    lang: str,
    chapters: list[_Chapter],
    pagebreak_files: list[tuple[str, str, str]],
) -> str:
    toc = "\n".join(
        f'<li><a href="{c.filename}">{_esc(c.title or "")}</a></li>' for c in chapters
    )
    out = [
        '<?xml version="1.0" encoding="utf-8"?>\n<!DOCTYPE html>\n'
        f'<html xmlns="{XHTML_NS}" xmlns:epub="{EPUB_NS}" lang="{lang}" xml:lang="{lang}">\n'
        f'<head><meta charset="utf-8"/><title>{_esc(title)}</title></head>\n<body>\n'
        f'<nav epub:type="toc" id="toc" role="doc-toc"><h1>{_esc(title)}</h1>\n<ol>\n{toc}\n</ol></nav>\n'
    ]
    if pagebreak_files:
        items = "\n".join(
            f'<li><a href="{fn}#{pid}">{_esc(label)}</a></li>' for fn, pid, label in pagebreak_files
        )
        out.append(
            f'<nav epub:type="page-list" id="page-list" hidden="hidden"><ol>\n{items}\n</ol></nav>\n'
        )
    out.append(
        '<nav epub:type="landmarks" id="landmarks" hidden="hidden"><ol>'
        f'<li><a epub:type="bodymatter" href="{chapters[0].filename}">{_esc(title)}</a></li>'
        "</ol></nav>\n</body></html>\n"
    )
    return "".join(out)


def _opf(
    identifier: str,
    title: str,
    lang: str,
    chapters: list[_Chapter],
    font_names: list[str] | str | None,
) -> str:
    modified = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    items = [
        '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>',
        '<item id="css" href="styles/book.css" media-type="text/css"/>',
    ]
    for i, c in enumerate(chapters, start=1):
        items.append(f'<item id="chap_{i:03d}" href="{c.filename}" media-type="application/xhtml+xml"/>')
    if isinstance(font_names, str):
        f_list = [font_names] if font_names else []
    else:
        f_list = list(font_names or [])
    for fi, fn in enumerate(f_list):
        fid = "font_main" if fi == 0 else f"font_{fi}"
        items.append(f'<item id="{fid}" href="fonts/{fn}" media-type="font/ttf"/>')
    spine = "\n".join(f'<itemref idref="chap_{i:03d}"/>' for i in range(1, len(chapters) + 1))
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="book-id" '
        f'xml:lang="{lang}">\n'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">\n'
        f'<dc:identifier id="book-id">{_esc(identifier)}</dc:identifier>\n'
        f"<dc:title>{_esc(title)}</dc:title>\n"
        f"<dc:language>{lang}</dc:language>\n"
        "<dc:creator>Typolith</dc:creator>\n"
        f'<meta property="dcterms:modified">{modified}</meta>\n'
        "</metadata>\n<manifest>\n" + "\n".join(items) + "\n</manifest>\n"
        f"<spine>\n{spine}\n</spine>\n</package>\n"
    )


_CONTAINER_XML = (
    '<?xml version="1.0" encoding="utf-8"?>\n'
    '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">\n'
    '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>'
    "</rootfiles>\n</container>\n"
)


# --------------------------------------------------------------------------- public API


def export_epub3(
    project: TypolithProject,
    out_path: Path,
    page_ids: list[str] | None = None,
    *,
    dehyphenate: bool = True,
    embed_fonts: bool = True,
    include_pagebreaks: bool = True,
    dictionary_mode: bool = False,
) -> dict[str, Any]:
    """Export selected (or all) pages as a valid EPUB 3.3 file and return summary stats."""
    targets = list(page_ids) if page_ids is not None else list(project.manifest.pages)
    pages = sorted((project.get_page(pid) for pid in targets), key=lambda p: p.index)
    name = project.manifest.name or "Typolith"
    lang = language_for_profile(project.manifest.script_profile)
    labels = [_page_label(p, i) for i, p in enumerate(pages, start=1)]

    bw = bh = None
    if pages and (dehyphenate or dictionary_mode):
        bw, bh = build_book_vocabulary(project)

    dehyph: dict[tuple[str, str], dict[str, Any]] = {}
    if dehyphenate and pages:
        book = build_dehyphenated_book(pages, book_words=bw, book_hyphenated=bh)
        for pe in book["pages"]:
            for r in pe["regions"]:
                dehyph[(pe["page_id"], r["region_id"])] = r

    fallback_split = not any(
        r.region_type == "heading" and _region_lines(r) for p in pages for r in p.regions
    )
    builder = _Builder(name, lang, include_pagebreaks, fallback_split and not dictionary_mode)
    stats = {"lines": 0, "tables": 0, "footnotes": 0, "marginalia": 0, "entries": 0}

    parsed: dict[str, Any] | None = None
    if dictionary_mode and pages:
        from typolith.proofread.dictionary import parse_dictionary_entries

        parsed = parse_dictionary_entries(
            pages,
            script_profile=project.manifest.script_profile,
            dehyphenate=dehyphenate,
            book_words=bw,
            book_hyphenated=bh,
            include_styles=True,
        )
    if parsed is not None and parsed["entries"]:
        _render_dictionary(
            builder,
            pages,
            labels,
            parsed,
            stats,
            script_profile=project.manifest.script_profile,
        )
    else:
        for i, page in enumerate(pages):
            _render_page(
                builder,
                page,
                i + 1,
                dehyph,
                stats,
                script_profile=project.manifest.script_profile,
            )

    # Finalise chapters.
    chapters = builder.chapters
    if len(chapters) > 1 and not chapters[0].has_content and not chapters[0].has_heading:
        # leading chapter holding only a page break is merged forward
        lead = chapters.pop(0)
        chapters[0].body[:0] = lead.body
        if lead.first_label:
            chapters[0].first_label = lead.first_label
    if not pages or not any(c.body for c in chapters):
        chapters = [_Chapter(title=name, body=[f"<h1>{_esc(name)}</h1>"])]
    for i, c in enumerate(chapters, start=1):
        c.filename = f"chap_{i:03d}.xhtml"
        if not c.title:
            if i == 1 and len(chapters) > 1 and not fallback_split:
                c.title = name
            elif c.first_label and c.last_label and c.first_label != c.last_label:
                c.title = f"{c.first_label}\u2013{c.last_label}"
            else:
                c.title = c.first_label or name

    ids_to_file: dict[str, str] = {}
    for c in chapters:
        for m in _ID_RE.finditer("\n".join(c.body)):
            ids_to_file.setdefault(m.group(1), c.filename)

    def _resolve(m: re.Match[str]) -> str:
        tid = m.group(1)
        fn = ids_to_file.get(tid)
        return f' href="{fn}#{tid}"' if fn else ""

    pagebreak_files: list[tuple[str, str, str]] = []
    chapter_docs: list[bytes] = []
    for i, c in enumerate(chapters, start=1):
        body = _REF_ATTR_RE.sub(_resolve, "\n".join(c.body))
        for m in re.finditer(r'<span epub:type="pagebreak"[^>]* id="([^"]+)" title="([^"]*)"', body):
            pagebreak_files.append((c.filename, m.group(1), html.unescape(m.group(2))))
        chapter_docs.append(_chapter_xhtml(c.title or name, body, lang, i).encode("utf-8"))

    has_cs_span = (
        not is_civil_historical_profile(project.manifest.script_profile)
        and not is_church_slavonic_profile(project.manifest.script_profile)
        and any(re.search(rb'class="[^"]*\bcs\b', doc_b) for doc_b in chapter_docs)
    )
    fonts_to_embed = _font_paths(project.manifest.script_profile, include_cs_font=has_cs_span) if embed_fonts else []
    identifier = "urn:uuid:" + str(uuid.uuid5(uuid.NAMESPACE_URL, name + "|" + "|".join(p.id for p in pages)))
    opf = _opf(identifier, name, lang, chapters, [fp.name for fp in fonts_to_embed])
    nav = _nav_xhtml(name, lang, chapters, pagebreak_files if include_pagebreaks else [])

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out.parent, prefix=f".{out.name}.", suffix=".tmp", delete=False) as tf:
        tmp_path = Path(tf.name)
    try:
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(zipfile.ZipInfo("mimetype"), b"application/epub+zip", compress_type=zipfile.ZIP_STORED)
            zf.writestr("META-INF/container.xml", _CONTAINER_XML.encode("utf-8"))
            zf.writestr("OEBPS/content.opf", opf.encode("utf-8"))
            zf.writestr("OEBPS/nav.xhtml", nav.encode("utf-8"))
            zf.writestr(
                "OEBPS/styles/book.css",
                _css(fonts_to_embed, project.manifest.script_profile).encode("utf-8"),
            )
            for c, doc in zip(chapters, chapter_docs):
                zf.writestr(f"OEBPS/{c.filename}", doc)
            for fp in fonts_to_embed:
                zf.writestr(f"OEBPS/fonts/{fp.name}", fp.read_bytes(), compress_type=zipfile.ZIP_STORED)
        os.replace(tmp_path, out)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return {
        "pages": len(pages),
        "chapters": len(chapters),
        "lines": stats["lines"],
        "tables": stats["tables"],
        "footnotes": stats["footnotes"],
        "marginalia": stats["marginalia"],
        "entries": stats["entries"],
        "pagebreaks": len(pagebreak_files) if include_pagebreaks else 0,
        "language": lang,
        "font_embedded": bool(fonts_to_embed),
        "identifier": identifier,
        "bytes": out.stat().st_size,
    }
