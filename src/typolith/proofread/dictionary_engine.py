"""Geometry-aware dictionary layout detection, collation blocks, and QA checks."""

from __future__ import annotations

import bisect
import re
import statistics
import unicodedata
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from typolith.ir.models import Page, TextLine
from typolith.proofread.structure import (
    _ENTRY_PUNCT,
    _GRAMMAR_ABBREV_RE,
    _ROMAN_NUMERALS,
    _VARIANT_HEADWORDS_RE,
    _first_token_span,
    _is_letter,
    _is_upper_token,
    _lnds_indices,
    _should_join_hyphen,
    _strip_combining,
    alphabet_sort_key,
    detect_dictionary_headwords,
    resolve_alphabet_profile,
)

if TYPE_CHECKING:
    from typolith.storage.project import TypolithProject

VALID_LAYOUT_MODES = ("auto", "hanging", "hanging_fit", "indent", "numbered")
VALID_NUMBERING_MODES = ("auto", "page", "column")

_SKIP_REGION_TYPES = frozenset({"header", "page-number", "footnote", "ornament", "separator"})
_NUMBER_PREFIX_RE = re.compile(r"^\s*(?:\d{1,5}[.)]|\[\d{1,5}\])\s+")
_APPARATUS_LINE_RE = re.compile(
    r"^\s*(?:\d+\)|\*+\)|[†‡]|[\u03b1-\u03c9]\)|(?:v\.l\.|cod\.|codd\.|ms\.|mss\.|var\.|вар\.|ср\.)\s)",
    re.IGNORECASE,
)
_APPARATUS_SENSE_OR_CF_RE = re.compile(r"^\s*(?:\d+\)|ср\.\s)", re.IGNORECASE)
_SUPPLEMENT_HEADING_RE = re.compile(
    r"(?:дополнен|прибавлен|приложен|addenda|supplement|corrigenda|поправк)",
    re.IGNORECASE,
)
_INT_TOKEN_RE = re.compile(r"^\s*(\d{1,5})(?:\s*[—–\-/,.\s]+\s*(\d{1,5}))?\s*$")


def _line_box(line: TextLine) -> tuple[float, float, float, float] | None:
    """Return (x0, y0, x1, y1) from polygon or baseline."""
    pts = line.polygon or line.baseline
    if not pts:
        return None
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def _is_greek_word(text: str) -> bool:
    for ch in text:
        if _is_letter(ch):
            return "GREEK" in unicodedata.name(ch, "")
    return False


def compute_line_ink_x0(gray_arr: np.ndarray, bbox: Sequence[int]) -> int:
    """Estimate left ink edge of a text line using its middle vertical band."""
    if len(bbox) < 4:
        return int(bbox[0]) if bbox else 0
    x0, y0, x1, y1 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
    if gray_arr.ndim < 2 or gray_arr.size == 0:
        return x0
    h, w = gray_arr.shape[:2]
    x0c, x1c = max(0, x0), min(w, x1)
    y0c, y1c = max(0, y0), min(h, y1)
    if x1c <= x0c or y1c <= y0c:
        return x0
    dy = y1c - y0c
    ym0 = y0c + int(dy * 0.22)
    ym1 = y1c - int(dy * 0.22)
    if ym1 <= ym0:
        ym0, ym1 = y0c, y1c
    patch = gray_arr[ym0:ym1, x0c:x1c]
    bg = float(np.percentile(patch, 90))
    thr = min(195.0, bg - 35.0)
    col_cnt = (patch < thr).sum(axis=0)
    min_px = max(2, int((ym1 - ym0) * 0.14))
    hits = np.flatnonzero(col_cnt >= min_px)
    if len(hits) == 0:
        hits = np.flatnonzero(col_cnt >= 1)
    if len(hits) == 0:
        return x0

    i = 0
    start = int(hits[0])
    while i < len(hits):
        s_run = int(hits[i])
        j = i
        while j + 1 < len(hits) and hits[j + 1] <= hits[j] + 2:
            j += 1
        e_run = int(hits[j])
        if (e_run - s_run + 1) <= 2 and j + 1 < len(hits) and (int(hits[j + 1]) - e_run) >= 12:
            i = j + 1
            continue
        start = s_run
        break
    ix0 = x0c + start
    return x0 if ix0 >= x1 else ix0


def fit_column_margin_offsets(
    xs: Sequence[float],
    ys: Sequence[float],
    x1s: Sequence[float],
    line_height: float,
    *,
    gap_lh: float = 0.55,
) -> list[float]:
    """Fit sloped left margin + hanging continuation line and return offsets in line-height units."""
    if len(xs) <= 1 or line_height <= 0.0:
        return [0.0] * len(xs)

    my = sum(ys) / len(ys)
    gap = gap_lh * line_height
    band_px = 0.11 * line_height
    n_steps = int(round(0.016 / 0.002))

    pts = [(float(x), float(y)) for x, y, x1 in zip(xs, ys, x1s) if (x1 - x) >= 2.0 * line_height]
    if len(pts) < 2 or len(xs) >= 30:
        pts = [(float(x), float(y)) for x, y in zip(xs, ys)]

    best: tuple[tuple[int, int, float], float, float] | None = None
    for k in range(-n_steps, n_steps + 1):
        b = k * 0.002
        z_vals = sorted(x - b * (y - my) for x, y in pts)
        candidates = z_vals + [z - gap for z in z_vals]
        for a in candidates:
            s_margin = bisect.bisect_right(z_vals, a + band_px) - bisect.bisect_left(z_vals, a - band_px)
            s_cont = bisect.bisect_right(z_vals, a + gap + band_px) - bisect.bisect_left(
                z_vals, a + gap - band_px
            )
            score = (s_margin + s_cont, -abs(k), -a)
            if best is None or score > best[0]:
                best = (score, a, b)

    assert best is not None
    a0, slope = best[1], best[2]
    has_margin_line = any(
        -0.15 * line_height <= x - (a0 + slope * (y - my)) <= 0.20 * line_height for x, y in zip(xs, ys)
    )
    if not has_margin_line:
        e_sorted = sorted(float(v) for v in x1s)
        top = e_sorted[max(0, int(len(e_sorted) * 0.9) - 1)]
        tight_ratio = sum(1 for e in e_sorted if e >= top - line_height) / len(e_sorted)
        deeper_count = sum(
            1 for x, y in zip(xs, ys) if x - (a0 + gap + slope * (y - my)) >= 0.35 * line_height
        )
        if tight_ratio < 0.55 or deeper_count >= 2:
            a0 += gap

    return [(float(x) - (a0 + slope * (float(y) - my))) / line_height for x, y in zip(xs, ys)]


def detect_apparatus_line_ids(pages: list[Page]) -> set[tuple[str, str]]:
    """Identify footnote and unlabelled bottom critical-apparatus lines to exclude."""
    flagged: set[tuple[str, str]] = set()
    for page in pages:
        body_heights: list[float] = []
        for reg in page.regions:
            if reg.region_type == "footnote":
                for ln in reg.lines:
                    flagged.add((page.id, ln.id))
                continue
            if reg.region_type in _SKIP_REGION_TYPES:
                continue
            for ln in reg.lines:
                if not unicodedata.normalize("NFC", ln.text).strip():
                    continue
                box = _line_box(ln)
                if box is not None and (box[3] - box[1]) > 1.0:
                    body_heights.append(box[3] - box[1])

        body_lh = statistics.median(body_heights) if body_heights else 24.0
        cutoff_y = 0.78 * float(page.height) if page.height > 0 else float("inf")

        for reg in page.regions:
            if reg.region_type in _SKIP_REGION_TYPES:
                continue
            lines = [
                ln
                for ln in sorted(reg.lines, key=lambda item: item.reading_order)
                if unicodedata.normalize("NFC", ln.text).strip()
            ]
            if not lines:
                continue

            boxes = [_line_box(ln) for ln in lines]
            # (a) Contiguous bottom tail after large gap with smaller font height
            gap_tail_start: int | None = None
            for idx in range(1, len(lines)):
                cur_b, prev_b = boxes[idx], boxes[idx - 1]
                if cur_b is None or prev_b is None:
                    continue
                if cur_b[1] >= cutoff_y and (cur_b[1] - prev_b[3]) >= 1.35 * body_lh:
                    tail_hs = [
                        (boxes[j][3] - boxes[j][1])
                        for j in range(idx, len(lines))
                        if boxes[j] is not None and (boxes[j][3] - boxes[j][1]) > 1.0
                    ]
                    if tail_hs and statistics.median(tail_hs) <= 0.78 * body_lh:
                        gap_tail_start = idx
                        break
            if gap_tail_start is not None:
                for ln in lines[gap_tail_start:]:
                    flagged.add((page.id, ln.id))

            # (b) Bottom contiguous marker tail (e.g. '1) ...', 'v.l. ...')
            # Numbered sense prefixes ('1)') and cross-refs ('ср.') in normal body font height are
            # dictionary sense continuations, so require reduced type size for them.
            idx = len(lines) - 1
            while idx >= 0:
                box = boxes[idx]
                txt = unicodedata.normalize("NFC", lines[idx].text).strip()
                in_bottom = True if box is None else (box[1] >= cutoff_y)
                is_small = box is not None and (box[3] - box[1]) <= 0.85 * body_lh
                if in_bottom and _APPARATUS_LINE_RE.match(txt) and (not _APPARATUS_SENSE_OR_CF_RE.match(txt) or is_small):
                    flagged.add((page.id, lines[idx].id))
                    idx -= 1
                else:
                    break
    return flagged


def _filter_apparatus_pages(pages: list[Page], excluded_ids: set[tuple[str, str]]) -> list[Page]:
    if not excluded_ids:
        return pages
    out: list[Page] = []
    for page in pages:
        new_regs = []
        for reg in page.regions:
            kept = [ln for ln in reg.lines if (page.id, ln.id) not in excluded_ids]
            new_regs.append(reg.model_copy(update={"lines": kept}))
        out.append(page.model_copy(update={"regions": new_regs}))
    return out


def _line_features(
    raw: str,
    trimmed: str,
    ln: TextLine,
    tok: str,
    tok_start: int,
    tok_end: int,
    *,
    style_tok_start: int | None = None,
    style_tok_end: int | None = None,
) -> dict[str, bool]:
    after_tok = trimmed[tok_end:]
    rest = after_tok.lstrip()
    first_after = after_tok[:1]
    rest_char = rest[:1]
    lstrip_offset = len(raw) - len(raw.lstrip())
    st0 = tok_start if style_tok_start is None else style_tok_start
    st1 = tok_end if style_tok_end is None else style_tok_end
    has_styled_lead = any(
        sp.kind in {"bold", "rubric", "spaced"}
        and sp.offset <= lstrip_offset + st0 + 1
        and (sp.offset + sp.length) >= (lstrip_offset + st1)
        for sp in ln.styles
    )
    has_entry_punct = (first_after in _ENTRY_PUNCT) or (rest_char in _ENTRY_PUNCT)
    has_grammar = bool(first_after in {"", ",", " ", "\t"} and _GRAMMAR_ABBREV_RE.match(rest))
    if not has_grammar:
        m_var = _VARIANT_HEADWORDS_RE.match(after_tok)
        if m_var:
            has_grammar = bool(_GRAMMAR_ABBREV_RE.match(after_tok[m_var.end() :].lstrip()))
    is_dash_def = bool(re.match(r"^\s+[—–-]\s+", after_tok))
    return {
        "styled": has_styled_lead,
        "punct": has_entry_punct,
        "grammar": has_grammar,
        "dash_def": is_dash_def,
    }


def _make_entry(
    page: Page,
    reg_id: str,
    ln: TextLine,
    tok: str,
    plain_tok: str,
    method: str,
    trimmed: str,
    sort_key: tuple[int, ...],
    margin_offset: float | None,
) -> dict[str, Any]:
    return {
        "page_id": page.id,
        "page_index": page.index,
        "region_id": reg_id,
        "line_id": ln.id,
        "reading_order": ln.reading_order,
        "headword": tok,
        "normalized": plain_tok,
        "method": method,
        "line_text": trimmed,
        "sort_key": list(sort_key),
        "out_of_order": False,
        "margin_offset": round(margin_offset, 3) if margin_offset is not None else None,
    }


def _force_entry_from_line(
    page: Page,
    reg_id: str,
    ln: TextLine,
    resolved: str,
    script_profile: str,
    margin_offset: float | None,
) -> dict[str, Any]:
    """Create a manual headword entry from any non-empty line."""
    trimmed = unicodedata.normalize("NFC", ln.text).strip()
    tok_info = _first_token_span(trimmed)
    if tok_info is not None:
        tok = tok_info[0]
    else:
        raw_first = trimmed.split()[0] if trimmed.split() else trimmed
        tok = raw_first.strip(".,;:!?()[]«»„“—–-\"'") or raw_first
    plain_tok = _strip_combining(tok).lower()
    sk = alphabet_sort_key(tok, resolved, script_profile=script_profile) or (0,)
    entry = _make_entry(
        page, reg_id, ln, tok, plain_tok, "manual_split", trimmed, sk, margin_offset
    )
    entry["manual_override"] = "forced"
    return entry


def detect_dictionary_headwords_advanced(
    pages: list[Page],
    *,
    alphabet_profile: str = "auto",
    script_profile: str = "cu-synodal",
    layout_mode: str = "auto",
    exclude_apparatus: bool = True,
    ink_x0_map: Mapping[tuple[str, str], float] | None = None,
    force_headwords: set[tuple[str, str]] | None = None,
    suppress_headwords: set[tuple[str, str]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Detect dictionary headwords with sloped margin fitting, mode selection, and suspect flags."""
    if layout_mode not in VALID_LAYOUT_MODES:
        raise ValueError(
            f"Unknown layout mode '{layout_mode}'. Expected one of: {', '.join(VALID_LAYOUT_MODES)}"
        )
    resolved = resolve_alphabet_profile(alphabet_profile, script_profile=script_profile)
    apparatus_ids = detect_apparatus_line_ids(pages) if exclude_apparatus else set()
    suppress_set = set(suppress_headwords or ())
    force_set = set(force_headwords or ()) - suppress_set
    ordered_pages = sorted(pages, key=lambda p: p.index)

    # Fast backward-compatible path for unpositioned or legacy-like auto regions
    entries: list[dict[str, Any]] = []
    line_flags: list[dict[str, Any]] = []

    for page in ordered_pages:
        for reg in sorted(page.regions, key=lambda r: r.reading_order):
            if reg.region_type in _SKIP_REGION_TYPES:
                continue
            lines = [
                ln
                for ln in sorted(reg.lines, key=lambda item: item.reading_order)
                if unicodedata.normalize("NFC", ln.text).strip()
                and ((page.id, ln.id) not in apparatus_ids or (page.id, ln.id) in force_set)
            ]
            if not lines:
                continue

            geom: list[tuple[float, float, float, float] | None] = []
            heights: list[float] = []
            for ln in lines:
                box = _line_box(ln)
                ink_x = ink_x0_map.get((page.id, ln.id)) if ink_x0_map else None
                if box is not None:
                    x0 = float(ink_x) if ink_x is not None else box[0]
                    y_mid = 0.5 * (box[1] + box[3])
                    x1 = box[2]
                    h = (box[3] - box[1]) if (ln.polygon and (box[3] - box[1]) > 4.0) else 24.0
                    if ln.polygon and (box[3] - box[1]) > 4.0:
                        heights.append(box[3] - box[1])
                    geom.append((x0, y_mid, x1, h))
                elif ink_x is not None:
                    geom.append((float(ink_x), 0.0, float(ink_x) + 120.0, 24.0))
                else:
                    geom.append(None)

            lh = float(statistics.median(heights)) if heights else 24.0
            pos_indices = [i for i, g in enumerate(geom) if g is not None]
            offsets_by_idx: dict[int, float] = {}
            if len(pos_indices) >= 2:
                pxs = [geom[i][0] for i in pos_indices if geom[i] is not None]
                pys = [geom[i][1] for i in pos_indices if geom[i] is not None]
                px1s = [geom[i][2] for i in pos_indices if geom[i] is not None]
                if layout_mode in {"hanging_fit", "auto"}:
                    fits = fit_column_margin_offsets(pxs, pys, px1s, lh)
                    for idx, off in zip(pos_indices, fits):
                        offsets_by_idx[idx] = off
                else:
                    min_x = min(pxs)
                    med_x = statistics.median(pxs)
                    ref_x = med_x if layout_mode == "hanging" else min_x
                    for idx in pos_indices:
                        offsets_by_idx[idx] = (geom[idx][0] - ref_x) / lh  # type: ignore[index]

            # Decide mode for this region
            eff_mode = layout_mode
            if layout_mode == "auto":
                fit_vals = list(offsets_by_idx.values())
                xs_pos = [geom[i][0] for i in pos_indices if geom[i] is not None]
                margin_head_hits = 0
                indent_head_hits = 0
                for idx, off in offsets_by_idx.items():
                    t_str = unicodedata.normalize("NFC", lines[idx].text).strip()
                    t_inf = _first_token_span(t_str)
                    if not t_inf:
                        continue
                    t_tok, t_s, t_e = t_inf
                    f_line = _line_features(unicodedata.normalize("NFC", lines[idx].text), t_str, lines[idx], t_tok, t_s, t_e)
                    is_sig = _is_upper_token(t_tok) or f_line["styled"] or f_line["grammar"]
                    if is_sig:
                        if off <= 0.28:
                            margin_head_hits += 1
                        elif off > 0.30:
                            indent_head_hits += 1
                is_bimodal = (
                    len(pos_indices) >= 5
                    and sum(1 for o in fit_vals if -0.25 <= o <= 0.28) >= 2
                    and sum(1 for o in fit_vals if 0.32 <= o <= 0.95) >= 2
                    and (max(xs_pos) - min(xs_pos)) >= 0.35 * lh
                    and margin_head_hits >= 2
                    and margin_head_hits > indent_head_hits
                )
                eff_mode = "hanging_fit" if is_bimodal else "legacy"

            if eff_mode == "legacy":
                single_reg_page = Page(
                    id=page.id,
                    index=page.index,
                    image_filename=page.image_filename,
                    width=page.width,
                    height=page.height,
                    regions=[reg.model_copy(update={"lines": lines})],
                    status=page.status,
                )
                legacy_hits = detect_dictionary_headwords(
                    [single_reg_page],
                    alphabet_profile=resolved,
                    script_profile=script_profile,
                )
                legacy_by_id = {str(h["line_id"]): h for h in legacy_hits}
                prev_trimmed = ""
                for idx, ln in enumerate(lines):
                    key = (page.id, ln.id)
                    trimmed = unicodedata.normalize("NFC", ln.text).strip()
                    wrapped = bool(prev_trimmed and _should_join_hyphen(prev_trimmed, trimmed)[0])
                    prev_trimmed = trimmed
                    if key in suppress_set:
                        continue
                    is_forced = key in force_set
                    hit = legacy_by_id.get(ln.id)
                    if hit is not None:
                        hit["margin_offset"] = (
                            round(offsets_by_idx[idx], 3) if idx in offsets_by_idx else None
                        )
                        if is_forced:
                            hit["manual_override"] = "forced"
                        entries.append(hit)
                        continue
                    if is_forced:
                        entries.append(
                            _force_entry_from_line(
                                page, reg.id, ln, resolved, script_profile, offsets_by_idx.get(idx)
                            )
                        )
                        continue
                    if wrapped or resolved != "greek-polytonic":
                        continue
                    tok_info = _first_token_span(trimmed)
                    if tok_info is None:
                        continue
                    tok, t_start, t_end = tok_info
                    plain_tok = _strip_combining(tok).lower()
                    if not _is_greek_word(tok) or plain_tok in _ROMAN_NUMERALS:
                        continue
                    feat = _line_features(unicodedata.normalize("NFC", ln.text), trimmed, ln, tok, t_start, t_end)
                    if feat["styled"] or feat["punct"] or feat["grammar"]:
                        sk = alphabet_sort_key(tok, resolved, script_profile=script_profile)
                        if sk:
                            entries.append(
                                _make_entry(
                                    page, reg.id, ln, tok, plain_tok, "greek_lead", trimmed, sk,
                                    offsets_by_idx.get(idx),
                                )
                            )
                continue

            # Explicit/bimodal modes
            prev_trimmed = ""
            for idx, ln in enumerate(lines):
                key = (page.id, ln.id)
                raw = unicodedata.normalize("NFC", ln.text)
                trimmed = raw.strip()
                wrapped = bool(prev_trimmed and _should_join_hyphen(prev_trimmed, trimmed)[0])
                prev_trimmed = trimmed
                if key in suppress_set:
                    continue
                is_forced = key in force_set
                off = offsets_by_idx.get(idx)
                if wrapped:
                    if is_forced:
                        entries.append(
                            _force_entry_from_line(
                                page, reg.id, ln, resolved, script_profile, off
                            )
                        )
                    continue

                scan_text = trimmed
                num_stripped = False
                if eff_mode == "numbered":
                    m_num = _NUMBER_PREFIX_RE.match(trimmed)
                    if not m_num:
                        if is_forced:
                            entries.append(
                                _force_entry_from_line(
                                    page, reg.id, ln, resolved, script_profile, off
                                )
                            )
                        continue
                    scan_text = trimmed[m_num.end() :]
                    num_stripped = True

                tok_info = _first_token_span(scan_text)
                if tok_info is None:
                    if is_forced:
                        entries.append(
                            _force_entry_from_line(
                                page, reg.id, ln, resolved, script_profile, off
                            )
                        )
                    continue
                tok, t_start, t_end = tok_info
                plain_tok = _strip_combining(tok).lower()
                if plain_tok in _ROMAN_NUMERALS:
                    if is_forced:
                        entries.append(
                            _force_entry_from_line(
                                page, reg.id, ln, resolved, script_profile, off
                            )
                        )
                    continue

                # Skip multi-word all-caps headers (>4 all-caps words)
                words = [w for w in re.split(r"\s+", scan_text) if any(_is_letter(c) for c in w)]
                if len(words) > 4 and sum(1 for w in words if _is_upper_token(w)) >= 5:
                    if is_forced:
                        entries.append(
                            _force_entry_from_line(
                                page, reg.id, ln, resolved, script_profile, off
                            )
                        )
                    continue

                prefix_len = len(trimmed) - len(scan_text)
                feat = _line_features(
                    raw,
                    scan_text,
                    ln,
                    tok,
                    t_start,
                    t_end,
                    style_tok_start=prefix_len + t_start,
                    style_tok_end=prefix_len + t_end,
                )
                sk = alphabet_sort_key(tok, resolved, script_profile=script_profile)
                if not sk:
                    if is_forced:
                        entries.append(
                            _force_entry_from_line(
                                page, reg.id, ln, resolved, script_profile, off
                            )
                        )
                    continue

                is_greek_valid = resolved == "greek-polytonic" and _is_greek_word(tok) and (
                    feat["styled"] or feat["punct"] or feat["grammar"]
                )
                looks_upper_or_styled = _is_upper_token(tok) or tok[0].isupper() or feat["styled"]
                has_lexical_cue = _is_upper_token(tok) or feat["styled"] or feat["punct"] or feat["grammar"] or is_greek_valid
                accepted = False
                method = eff_mode

                if eff_mode == "numbered":
                    accepted = True
                    method = "numbered"
                elif eff_mode == "indent":
                    if off is not None and off >= 0.35 and looks_upper_or_styled:
                        accepted = True
                        method = "first_line_indent"
                elif eff_mode == "hanging":
                    if (off is not None and off <= 0.15 and (looks_upper_or_styled or is_greek_valid)) or (
                        off is None and has_lexical_cue
                    ):
                        accepted = True
                        method = "hanging_indent"
                elif eff_mode == "hanging_fit":
                    if (off is not None and off <= 0.30 and (looks_upper_or_styled or is_greek_valid)) or (
                        off is None and has_lexical_cue
                    ):
                        accepted = True
                        method = "hanging_fit"

                if accepted or is_forced:
                    entry = _make_entry(
                        page,
                        reg.id,
                        ln,
                        tok,
                        plain_tok,
                        method if accepted else "manual_split",
                        trimmed,
                        sk,
                        off,
                    )
                    if is_forced:
                        entry["manual_override"] = "forced"
                    entries.append(entry)
                    if accepted and eff_mode == "hanging_fit" and off is not None and off < -0.80:
                        line_flags.append(
                            {
                                "page_id": page.id,
                                "region_id": reg.id,
                                "line_id": ln.id,
                                "kind": "far_left",
                                "margin_offset": round(off, 3),
                                "text": trimmed,
                            }
                        )
                elif eff_mode == "hanging_fit" and off is not None:
                    strong_head = (_is_upper_token(tok) and (feat["punct"] or feat["grammar"])) or (
                        feat["styled"] and feat["grammar"]
                    )
                    if off > 0.30 and strong_head:
                        line_flags.append(
                            {
                                "page_id": page.id,
                                "region_id": reg.id,
                                "line_id": ln.id,
                                "kind": "indent_head",
                                "margin_offset": round(off, 3),
                                "text": trimmed,
                            }
                        )
                    elif off <= 0.25 and tok[0].islower() and not feat["styled"] and not is_greek_valid:
                        line_flags.append(
                            {
                                "page_id": page.id,
                                "region_id": reg.id,
                                "line_id": ln.id,
                                "kind": "flush_low",
                                "margin_offset": round(off, 3),
                                "text": trimmed,
                            }
                        )

    return entries, line_flags


def _build_block_anomalies(
    entries: list[dict[str, Any]],
    block_indices: list[int],
    keep: set[int],
) -> tuple[list[dict[str, Any]], int]:
    """Classify non-LNDS items inside a single alphabet block."""
    keys = [tuple(entries[i]["sort_key"]) for i in block_indices]
    pos_map = {orig_i: pos for pos, orig_i in enumerate(block_indices)}
    out_positions = [pos for pos in range(len(block_indices)) if pos not in keep]
    for pos in out_positions:
        entries[block_indices[pos]]["out_of_order"] = True

    def _nearest(start_pos: int, step: int) -> str | None:
        j = start_pos + step
        while 0 <= j < len(block_indices):
            if j in keep:
                return str(entries[block_indices[j]]["headword"])
            j += step
        return None

    anomalies: list[dict[str, Any]] = []
    col_swaps = 0
    k = 0
    while k < len(out_positions):
        run = [out_positions[k]]
        while (
            k + 1 < len(out_positions)
            and out_positions[k + 1] == run[-1] + 1
            and entries[block_indices[out_positions[k + 1]]]["page_id"]
            == entries[block_indices[run[0]]]["page_id"]
        ):
            k += 1
            run.append(out_positions[k])

        is_col_swap = len(run) >= 2 and all(keys[a] <= keys[b] for a, b in zip(run, run[1:]))
        if is_col_swap:
            col_swaps += len(run)

        for pos in run:
            e = entries[block_indices[pos]]
            anomalies.append(
                {
                    "kind": "column_order_swap" if is_col_swap else "out_of_order",
                    "block_index": e.get("block_index", 0),
                    "page_id": e["page_id"],
                    "line_id": e["line_id"],
                    "region_id": e["region_id"],
                    "headword": e["headword"],
                    "line_text": e["line_text"],
                    "method": e["method"],
                    "prev_headword": _nearest(pos, -1),
                    "next_headword": _nearest(pos, 1),
                }
            )
        k += 1

    # Duplicate exact consecutive headwords inside block (ignoring numbered homonyms I, II, 1, 2... or ¹/²)
    _HOMONYM_LEAD_RE = re.compile(r"^(?:[\u00B2\u00B3\u00B9\u2070\u2074-\u2079]+|\d+[.)])")
    for pos in range(1, len(block_indices)):
        cur = entries[block_indices[pos]]
        prev = entries[block_indices[pos - 1]]
        if cur["normalized"] == prev["normalized"]:
            cur_lt = cur["line_text"]
            prev_lt = prev["line_text"]
            if _HOMONYM_LEAD_RE.match(cur_lt) or _HOMONYM_LEAD_RE.match(prev_lt):
                continue
            hw_pos = cur_lt.find(cur["headword"])
            after = (cur_lt[hw_pos + len(cur["headword"]) :] if hw_pos >= 0 else cur_lt).lstrip(" ,.")
            if re.match(r"^(?:[1-9]|I|II|III|IV)\b", after):
                continue
            nxt = entries[block_indices[pos + 1]]["headword"] if pos + 1 < len(block_indices) else None
            anomalies.append(
                {
                    "kind": "duplicate_headword",
                    "block_index": cur.get("block_index", 0),
                    "page_id": cur["page_id"],
                    "line_id": cur["line_id"],
                    "region_id": cur["region_id"],
                    "headword": cur["headword"],
                    "line_text": cur["line_text"],
                    "method": cur["method"],
                    "prev_headword": prev["headword"],
                    "next_headword": nxt,
                }
            )
    _ = pos_map
    return anomalies, col_swaps


def segment_alphabet_blocks(
    entries: list[dict[str, Any]],
    *,
    allow_multi_alphabet: bool = True,
    page_headings: Mapping[str, list[str]] | None = None,
    min_block_run: int = 4,
) -> dict[str, Any]:
    """Split dictionary entries into main and supplement alphabet blocks and run per-block LNDS."""
    for e in entries:
        e["out_of_order"] = False
        e["block_index"] = 0

    if not entries:
        return {
            "blocks": [],
            "block_count": 0,
            "overall_lnds_pct": 100.0,
            "anomaly_count": 0,
            "column_swap_suspects": 0,
            "anomalies": [],
        }

    keys = [tuple(int(v) for v in e["sort_key"]) for e in entries]
    split_starts: list[tuple[int, str | None]] = [(0, None)]
    if allow_multi_alphabet and len(entries) >= 2:
        last_split = 0
        for i in range(1, len(entries)):
            if not keys[i] or not keys[i - 1]:
                continue
            drop = keys[i - 1][0] - keys[i][0]
            if drop < 5:
                continue
            pid = str(entries[i]["page_id"])
            headings = (page_headings or {}).get(pid, [])
            matched_heading = next((h for h in headings if _SUPPLEMENT_HEADING_RE.search(h)), None)

            should_split = False
            if matched_heading is not None:
                should_split = True
            elif (len(entries) - i) >= min_block_run and (i - last_split) >= min_block_run:
                look_end = min(len(entries), i + max(min_block_run, 6))
                sub_keys = keys[i:look_end]
                lnds_ratio = len(_lnds_indices(sub_keys)) / len(sub_keys)
                recovers_soon = any(
                    keys[j][0] >= keys[i - 1][0] for j in range(i, min(len(entries), i + min_block_run))
                )
                if lnds_ratio >= 0.75 and not recovers_soon:
                    should_split = True

            if should_split:
                split_starts.append((i, matched_heading))
                last_split = i

    blocks: list[dict[str, Any]] = []
    all_anomalies: list[dict[str, Any]] = []
    total_lnds = 0
    total_col_swaps = 0

    for b_idx, (start_i, heading) in enumerate(split_starts):
        end_i = split_starts[b_idx + 1][0] if b_idx + 1 < len(split_starts) else len(entries)
        idxs = list(range(start_i, end_i))
        for i in idxs:
            entries[i]["block_index"] = b_idx
        sub_keys = [keys[i] for i in idxs]
        keep = _lnds_indices(sub_keys)
        lnds_cnt = len(keep)
        total_lnds += lnds_cnt
        anoms, swaps = _build_block_anomalies(entries, idxs, keep)
        all_anomalies.extend(anoms)
        total_col_swaps += swaps
        blocks.append(
            {
                "block_index": b_idx,
                "kind": "main" if b_idx == 0 else "supplement",
                "heading": heading,
                "entry_count": len(idxs),
                "lnds_count": lnds_cnt,
                "lnds_pct": round(100.0 * lnds_cnt / len(idxs), 2),
                "start_headword": entries[idxs[0]]["headword"],
                "end_headword": entries[idxs[-1]]["headword"],
                "page_start": entries[idxs[0]]["page_id"],
                "page_end": entries[idxs[-1]]["page_id"],
            }
        )

    return {
        "blocks": blocks,
        "block_count": len(blocks),
        "overall_lnds_pct": round(100.0 * total_lnds / len(entries), 2),
        "anomaly_count": len(all_anomalies),
        "column_swap_suspects": total_col_swaps,
        "anomalies": all_anomalies,
    }


def _extract_page_numbers(page: Page) -> list[int]:
    top_cut = 0.12 * float(page.height) if page.height > 0 else 0.0
    candidates: list[tuple[float, list[int]]] = []
    for reg in page.regions:
        is_header_type = reg.region_type in {"page-number", "header"}
        for ln in reg.lines:
            txt = unicodedata.normalize("NFC", ln.text).strip()
            if not txt:
                continue
            box = _line_box(ln)
            in_top = True if box is None or top_cut == 0.0 else (box[1] <= top_cut)
            if not (is_header_type or in_top):
                continue
            m = _INT_TOKEN_RE.match(txt)
            if not m:
                continue
            nums = [int(m.group(1))]
            if m.group(2) is not None:
                nums.append(int(m.group(2)))
            if any(n < 1 or n > 20000 for n in nums):
                continue
            x_key = box[0] if box is not None else float(ln.reading_order)
            candidates.append((x_key, nums))

    if not candidates:
        return []
    candidates.sort(key=lambda item: item[0])
    flat: list[int] = []
    for _, nums in candidates:
        flat.extend(nums)
    return flat[:2] if len(flat) > 2 else flat


def audit_numbering_continuity(pages: list[Page], *, numbering_mode: str = "auto") -> dict[str, Any]:
    """Audit continuous page or Sreznevsky-style column numbering across pages."""
    if numbering_mode not in VALID_NUMBERING_MODES:
        raise ValueError(
            f"Unknown numbering mode '{numbering_mode}'. Expected one of: {', '.join(VALID_NUMBERING_MODES)}"
        )
    ordered = sorted(pages, key=lambda p: p.index)
    raw_per_page: list[tuple[Page, list[int]]] = [(p, _extract_page_numbers(p)) for p in ordered]

    # Filter isolated publication years unless surrounding pages are in that same range
    all_nums = [n for _, ns in raw_per_page for n in ns]
    per_page: list[tuple[Page, list[int]]] = []
    for p, ns in raw_per_page:
        kept: list[int] = []
        for n in ns:
            if 1800 <= n <= 2030:
                nearby = sum(1 for other in all_nums if other != n and abs(other - n) <= 10)
                if nearby == 0:
                    continue
            kept.append(n)
        if kept:
            per_page.append((p, sorted(kept) if len(kept) == 2 and kept[1] == kept[0] + 1 else kept))

    detected_mode = numbering_mode
    if numbering_mode == "auto":
        pair_pages = sum(1 for _, ns in per_page if len(ns) == 2 and ns[1] > ns[0])
        single_vals = [ns[0] for _, ns in per_page if len(ns) == 1]
        step2_cnt = sum(1 for a, b in zip(single_vals, single_vals[1:]) if b - a == 2)
        if (per_page and (pair_pages / len(per_page)) >= 0.40) or (
            len(single_vals) >= 3 and step2_cnt / max(1, len(single_vals) - 1) >= 0.50
        ):
            detected_mode = "column"
        else:
            detected_mode = "page"

    seq: list[tuple[str, int]] = []
    for p, ns in per_page:
        if detected_mode == "page" and len(ns) >= 2:
            seq.append((p.id, ns[0]))
        else:
            for n in ns:
                seq.append((p.id, n))

    missing: list[int] = []
    missing_trunc = 0
    duplicates: list[dict[str, Any]] = []
    reversals: list[dict[str, Any]] = []
    gaps: list[dict[str, Any]] = []

    for i in range(1, len(seq)):
        prev_pid, prev_n = seq[i - 1]
        cur_pid, cur_n = seq[i]
        if cur_n == prev_n:
            duplicates.append({"number": cur_n, "page_id": cur_pid, "prev_page_id": prev_pid})
        elif cur_n < prev_n:
            reversals.append({"prev": prev_n, "cur": cur_n, "page_id": cur_pid, "prev_page_id": prev_pid})
        elif cur_n > prev_n + 1:
            gap_size = cur_n - prev_n - 1
            gaps.append(
                {
                    "from": prev_n + 1,
                    "to": cur_n - 1,
                    "count": gap_size,
                    "after_page_id": prev_pid,
                    "before_page_id": cur_pid,
                }
            )
            for m in range(prev_n + 1, cur_n):
                if len(missing) < 200:
                    missing.append(m)
                else:
                    missing_trunc += 1

    obs_nums = [n for _, n in seq]
    return {
        "requested_mode": numbering_mode,
        "detected_mode": detected_mode,
        "numbered_pages": len(per_page),
        "observed_range": [min(obs_nums), max(obs_nums)] if obs_nums else None,
        "missing_numbers": missing,
        "missing_truncated": missing_trunc,
        "duplicate_numbers": duplicates,
        "reversals": reversals,
        "gaps": gaps,
        "issue_count": len(duplicates) + len(reversals) + len(gaps),
    }


def audit_page_line_counts(pages: list[Page]) -> dict[str, Any]:
    """Detect empty pages or unexpectedly low body line counts (e.g. cropped margins)."""
    ordered = sorted(pages, key=lambda p: p.index)
    counts: list[tuple[Page, int]] = []
    for p in ordered:
        cnt = sum(
            1
            for reg in p.regions
            if reg.region_type not in {"header", "page-number", "ornament", "separator"}
            for ln in reg.lines
            if unicodedata.normalize("NFC", ln.text).strip()
        )
        counts.append((p, cnt))

    non_empty = [c for _, c in counts if c > 0]
    median_lines = int(statistics.median(non_empty)) if non_empty else 0
    low_threshold = max(3, int(0.45 * median_lines)) if median_lines > 0 else 0

    empty_pages: list[str] = []
    low_line_pages: list[str] = []
    issues: list[dict[str, Any]] = []

    for idx, (p, cnt) in enumerate(counts):
        if cnt == 0:
            empty_pages.append(p.id)
            issues.append({"kind": "empty_page", "page_id": p.id, "line_count": 0, "median": median_lines})
        elif len(counts) >= 4 and 0 < idx < len(counts) - 1 and cnt < low_threshold:
            low_line_pages.append(p.id)
            issues.append(
                {"kind": "low_line_count", "page_id": p.id, "line_count": cnt, "median": median_lines}
            )

    return {
        "total_pages": len(ordered),
        "median_lines": median_lines,
        "empty_pages": empty_pages,
        "low_line_pages": low_line_pages,
        "issues": issues,
        "issue_count": len(issues),
    }


def audit_dictionary_quality(
    project_or_pages: TypolithProject | list[Page],
    *,
    alphabet_profile: str | None = None,
    script_profile: str | None = None,
    layout_mode: str | None = None,
    numbering_mode: str | None = None,
    allow_multi_alphabet: bool | None = None,
    exclude_apparatus: bool | None = None,
    limit_entries: int = 300,
) -> dict[str, Any]:
    """Run unified dictionary QA: headword geometry, multi-alphabet LNDS, numbering, line counts."""
    from typolith.proofread.dictionary_overrides import resolve_effective_dictionary_options

    if hasattr(project_or_pages, "get_page"):
        pages = [project_or_pages.get_page(pid) for pid in project_or_pages.manifest.pages]
        effective_script = script_profile or project_or_pages.manifest.script_profile
        opts = resolve_effective_dictionary_options(
            project_or_pages,
            alphabet_profile=alphabet_profile,
            layout_mode=layout_mode,
            numbering_mode=numbering_mode,
            exclude_apparatus=exclude_apparatus,
            allow_multi_alphabet=allow_multi_alphabet,
        )
    else:
        pages = list(project_or_pages)
        effective_script = script_profile or "cu-synodal"
        opts = resolve_effective_dictionary_options(
            None,
            alphabet_profile=alphabet_profile,
            layout_mode=layout_mode,
            numbering_mode=numbering_mode,
            exclude_apparatus=exclude_apparatus,
            allow_multi_alphabet=allow_multi_alphabet,
        )

    eff_alpha = str(opts["alphabet_profile"])
    eff_layout = str(opts["layout_mode"])
    eff_numbering = str(opts["numbering_mode"])
    eff_multi = bool(opts["allow_multi_alphabet"])
    eff_exclude = bool(opts["exclude_apparatus"])
    force_set: set[tuple[str, str]] = opts["force_headwords"]
    suppress_set: set[tuple[str, str]] = opts["suppress_headwords"]

    ordered_pages = sorted(pages, key=lambda p: p.index)
    resolved = resolve_alphabet_profile(eff_alpha, script_profile=effective_script)
    apparatus_count = len(detect_apparatus_line_ids(ordered_pages)) if eff_exclude else 0

    page_headings: dict[str, list[str]] = {}
    for p in ordered_pages:
        hs = [
            unicodedata.normalize("NFC", ln.text).strip()
            for reg in p.regions
            if reg.region_type in {"heading", "header"}
            for ln in reg.lines
            if unicodedata.normalize("NFC", ln.text).strip()
        ]
        if hs:
            page_headings[p.id] = hs

    entries, line_flags = detect_dictionary_headwords_advanced(
        ordered_pages,
        alphabet_profile=resolved,
        script_profile=effective_script,
        layout_mode=eff_layout,
        exclude_apparatus=eff_exclude,
        force_headwords=force_set,
        suppress_headwords=suppress_set,
    )
    block_res = segment_alphabet_blocks(
        entries,
        allow_multi_alphabet=eff_multi,
        page_headings=page_headings,
    )
    numbering_res = audit_numbering_continuity(ordered_pages, numbering_mode=eff_numbering)
    line_count_res = audit_page_line_counts(ordered_pages)

    shown_entries = entries[:limit_entries]
    return {
        "alphabet_profile": eff_alpha,
        "resolved_profile": resolved,
        "layout_mode": eff_layout,
        "numbering_mode": eff_numbering,
        "settings": {
            "alphabet_profile": eff_alpha,
            "layout_mode": eff_layout,
            "numbering_mode": eff_numbering,
            "exclude_apparatus": eff_exclude,
            "allow_multi_alphabet": eff_multi,
        },
        "override_counts": {
            "forced": len(force_set),
            "suppressed": len(suppress_set),
        },
        "forced_keys": sorted([p, l] for p, l in force_set),
        "suppressed_keys": sorted([p, l] for p, l in suppress_set),
        "total_pages": len(ordered_pages),
        "total_headwords": len(entries),
        "overall_lnds_pct": block_res["overall_lnds_pct"],
        "block_count": block_res["block_count"],
        "blocks": block_res["blocks"],
        "anomaly_count": block_res["anomaly_count"],
        "column_swap_suspects": block_res["column_swap_suspects"],
        "anomalies": block_res["anomalies"][:limit_entries],
        "line_flag_count": len(line_flags),
        "line_flags": line_flags[:limit_entries],
        "apparatus_lines_excluded": apparatus_count,
        "numbering": numbering_res,
        "page_line_counts": line_count_res,
        "truncated_entries": max(0, len(entries) - len(shown_entries)),
        "entries": shown_entries,
    }
