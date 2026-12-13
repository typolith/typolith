"""Risk-ranked Quick Review proofreading queue and rapid resolution."""

from __future__ import annotations

import difflib
import unicodedata
from collections import Counter, defaultdict
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import quote

from typolith.ir.models import Hypothesis
from typolith.ir.utn41 import normalize_utn41
from typolith.proofread.clusters import (
    _has_broken_diacritic,
    _script_kinds,
    estimate_word_crop_box,
    tokenize_words,
    word_skeleton,
)
from typolith.proofread.edit_journal import begin_journal_op, snapshot_line_full
from typolith.proofread.live_book_safety import record_keep_as_is

if TYPE_CHECKING:
    from typolith.storage.project import TypolithProject


def _diff_word_candidates(base_text: str, alt_text: str) -> dict[str, list[str]]:
    """Map word forms in `base_text` to differing word forms in `alt_text`."""
    base_toks = [tok for tok, _s, _e in tokenize_words(base_text)]
    alt_toks = [tok for tok, _s, _e in tokenize_words(alt_text)]
    out: dict[str, list[str]] = defaultdict(list)
    if not base_toks or not alt_toks:
        return out
    sm = difflib.SequenceMatcher(a=base_toks, b=alt_toks, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "replace":
            continue
        if (i2 - i1) == 1 and (j2 - j1) == 1:
            bw, aw = base_toks[i1], alt_toks[j1]
            if bw != aw and aw not in out[bw]:
                out[bw].append(aw)
        else:
            for bw in base_toks[i1:i2]:
                skel_b = word_skeleton(bw)
                for aw in alt_toks[j1:j2]:
                    if aw != bw and aw not in out[bw] and word_skeleton(aw) == skel_b:
                        out[bw].append(aw)
    return out


def _estimate_err_chars(word: str, risk: float) -> float:
    return max(0.05, float(risk) * min(3.0, max(1.0, float(len(word)) * 0.35)))


def build_quick_review_queue(
    project: TypolithProject,
    *,
    target_cer_pct: float = 0.05,
    include_minor: bool = False,
    include_verified: bool = False,
    group_identical: bool = True,
    max_items: int = 300,
) -> dict[str, Any]:
    """Build a risk-ranked proofreading queue targeting a residual CER threshold."""
    target_cer = max(0.01, min(5.0, float(target_cer_pct)))
    pages = [project.get_page(pid) for pid in project.manifest.pages]

    word_counts: Counter[str] = Counter()
    verified_counts: Counter[str] = Counter()
    skel_to_words: dict[str, set[str]] = defaultdict(set)
    total_words = 0
    total_chars = 0

    for page in pages:
        for reg in sorted(page.regions, key=lambda r: r.reading_order):
            for ln in sorted(reg.lines, key=lambda item: item.reading_order):
                if not ln.text:
                    continue
                norm_text = unicodedata.normalize("NFC", ln.text)
                total_chars += len(norm_text)
                for tok, _s, _e in tokenize_words(norm_text):
                    total_words += 1
                    word_counts[tok] += 1
                    if ln.status == "verified":
                        verified_counts[tok] += 1
                    skel = word_skeleton(tok)
                    if skel and not skel.isdigit():
                        skel_to_words[skel].add(tok)

    raw_occs: list[dict[str, Any]] = []
    seen_occ_keys: set[tuple[str, str, int, int]] = set()

    for page in pages:
        for reg in sorted(page.regions, key=lambda r: r.reading_order):
            for ln in sorted(reg.lines, key=lambda item: item.reading_order):
                if not ln.text:
                    continue
                if ln.status == "verified" and not include_verified:
                    continue
                norm_text = unicodedata.normalize("NFC", ln.text)

                if ln.review_spans:
                    for span_idx, sp in enumerate(ln.review_spans):
                        if sp.severity == "minor" and not include_minor:
                            continue
                        s_off = max(0, int(sp.offset))
                        e_off = min(len(norm_text), s_off + int(sp.length))
                        if e_off <= s_off:
                            continue
                        slice_w = norm_text[s_off:e_off].strip()
                        if not slice_w:
                            continue
                        key = (page.id, ln.id, s_off, e_off)
                        if key in seen_occ_keys:
                            continue
                        seen_occ_keys.add(key)

                        raw_risk = float(sp.risk or 0.0)
                        risk = (
                            min(1.0, max(0.01, raw_risk))
                            if raw_risk > 0.0
                            else (0.35 if sp.severity == "letter" else 0.12)
                        )
                        cands: list[str] = []
                        for c in sp.candidates or []:
                            nc = unicodedata.normalize("NFC", str(c or "").strip())
                            if nc and nc != slice_w and nc not in cands:
                                cands.append(nc)
                        skel = word_skeleton(slice_w)
                        if len(cands) < 3 and skel:
                            book_alts = sorted(
                                (
                                    w
                                    for w in skel_to_words.get(skel, ())
                                    if w != slice_w
                                    and (word_counts[w] > word_counts[slice_w] or verified_counts[w] > 0)
                                ),
                                key=lambda w: (-(verified_counts[w] > 0), -word_counts[w], w),
                            )
                            for ba in book_alts:
                                if ba not in cands:
                                    cands.append(ba)
                                if len(cands) >= 3:
                                    break

                        box = estimate_word_crop_box(
                            ln, s_off, e_off, page_width=page.width, page_height=page.height
                        )
                        q_pid = quote(page.id, safe="")
                        q_lid = quote(ln.id, safe="")
                        raw_occs.append(
                            {
                                "word": slice_w,
                                "candidates": cands[:3],
                                "page_id": page.id,
                                "page_index": page.index,
                                "line_id": ln.id,
                                "text": norm_text,
                                "start": s_off,
                                "end": e_off,
                                "conf": ln.conf,
                                "status": ln.status,
                                "severity": sp.severity,
                                "risk": round(risk, 4),
                                "est_err_chars": _estimate_err_chars(slice_w, risk),
                                "span_index": span_idx,
                                "crop_box": list(box) if box is not None else None,
                                "word_crop_url": f"/api/pages/{q_pid}/lines/{q_lid}/word-crop?start={s_off}&end={e_off}",
                            }
                        )
                elif ln.status in ("disagree", "low_conf"):
                    alt_map: dict[str, list[str]] = defaultdict(list)
                    for hyp in ln.hypotheses:
                        if hyp.source in ("vlm", "optical_alt") and hyp.text:
                            for bw, alts in _diff_word_candidates(norm_text, hyp.text).items():
                                for a in alts:
                                    if a not in alt_map[bw]:
                                        alt_map[bw].append(a)
                    base_line_risk = max(0.15, min(0.95, 1.0 - float(ln.conf if ln.conf is not None else 0.5)))
                    line_toks = tokenize_words(norm_text)
                    added_for_line = 0
                    for tok, s_off, e_off in line_toks:
                        scripts = _script_kinds(tok)
                        is_mixed = "cyrillic" in scripts and ("latin" in scripts or "greek" in scripts)
                        is_broken = _has_broken_diacritic(tok)
                        skel = word_skeleton(tok)
                        book_alts = sorted(
                            (
                                w
                                for w in skel_to_words.get(skel, ())
                                if w != tok
                                and (word_counts[w] >= max(2, word_counts[tok] * 2) or verified_counts[w] > 0)
                            ),
                            key=lambda w: (-(verified_counts[w] > 0), -word_counts[w], w),
                        )
                        cands = list(alt_map.get(tok, ()))
                        for ba in book_alts:
                            if ba not in cands:
                                cands.append(ba)
                        is_rare = word_counts[tok] == 1 and total_words >= 20
                        if not (cands or is_mixed or is_broken or is_rare or len(line_toks) <= 2):
                            continue
                        key = (page.id, ln.id, s_off, e_off)
                        if key in seen_occ_keys:
                            continue
                        seen_occ_keys.add(key)
                        tok_risk = base_line_risk
                        if cands or is_mixed or is_broken:
                            tok_risk = max(tok_risk, 0.55)
                        box = estimate_word_crop_box(
                            ln, s_off, e_off, page_width=page.width, page_height=page.height
                        )
                        q_pid = quote(page.id, safe="")
                        q_lid = quote(ln.id, safe="")
                        raw_occs.append(
                            {
                                "word": tok,
                                "candidates": cands[:3],
                                "page_id": page.id,
                                "page_index": page.index,
                                "line_id": ln.id,
                                "text": norm_text,
                                "start": s_off,
                                "end": e_off,
                                "conf": ln.conf,
                                "status": ln.status,
                                "severity": "letter",
                                "risk": round(tok_risk, 4),
                                "est_err_chars": _estimate_err_chars(tok, tok_risk),
                                "span_index": None,
                                "crop_box": list(box) if box is not None else None,
                                "word_crop_url": f"/api/pages/{q_pid}/lines/{q_lid}/word-crop?start={s_off}&end={e_off}",
                            }
                        )
                        added_for_line += 1
                    if added_for_line == 0 and line_toks:
                        tok, s_off, e_off = max(line_toks, key=lambda item: len(item[0]))
                        key = (page.id, ln.id, s_off, e_off)
                        if key not in seen_occ_keys:
                            seen_occ_keys.add(key)
                            box = estimate_word_crop_box(
                                ln, s_off, e_off, page_width=page.width, page_height=page.height
                            )
                            q_pid = quote(page.id, safe="")
                            q_lid = quote(ln.id, safe="")
                            raw_occs.append(
                                {
                                    "word": tok,
                                    "candidates": [],
                                    "page_id": page.id,
                                    "page_index": page.index,
                                    "line_id": ln.id,
                                    "text": norm_text,
                                    "start": s_off,
                                    "end": e_off,
                                    "conf": ln.conf,
                                    "status": ln.status,
                                    "severity": "letter",
                                    "risk": round(base_line_risk, 4),
                                    "est_err_chars": _estimate_err_chars(tok, base_line_risk),
                                    "span_index": None,
                                    "crop_box": list(box) if box is not None else None,
                                    "word_crop_url": f"/api/pages/{q_pid}/lines/{q_lid}/word-crop?start={s_off}&end={e_off}",
                                }
                            )

    items: list[dict[str, Any]] = []
    if group_identical:
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for occ in raw_occs:
            top_cand = occ["candidates"][0] if occ["candidates"] else ""
            grouped[(occ["word"], top_cand)].append(occ)
        for idx_g, ((word, _), occs) in enumerate(grouped.items()):
            merged_cands: list[str] = []
            for o in occs:
                for c in o["candidates"]:
                    if c != word and c not in merged_cands:
                        merged_cands.append(c)
                        if len(merged_cands) >= 3:
                            break
                if len(merged_cands) >= 3:
                    break
            occs_sorted = sorted(
                occs,
                key=lambda o: (-float(o["risk"]), int(o["page_index"]), o["line_id"], int(o["start"])),
            )
            max_risk = max(float(o["risk"]) for o in occs_sorted)
            total_risk = sum(float(o["risk"]) for o in occs_sorted)
            total_err_chars = sum(float(o["est_err_chars"]) for o in occs_sorted)
            sev = "letter" if any(o["severity"] == "letter" for o in occs_sorted) else "minor"
            items.append(
                {
                    "item_id": f"grp:{idx_g}:{word}",
                    "word": word,
                    "candidates": merged_cands,
                    "severity": sev,
                    "max_risk": round(max_risk, 4),
                    "total_risk": round(total_risk, 4),
                    "est_err_chars": round(total_err_chars, 3),
                    "occurrences_count": len(occs_sorted),
                    "book_count": int(word_counts.get(word, len(occs_sorted))),
                    "occurrences": occs_sorted[:24],
                }
            )
    else:
        for idx_u, occ in enumerate(raw_occs):
            items.append(
                {
                    "item_id": f"occ:{idx_u}:{occ['page_id']}:{occ['line_id']}:{occ['start']}",
                    "word": occ["word"],
                    "candidates": list(occ["candidates"]),
                    "severity": occ["severity"],
                    "max_risk": occ["risk"],
                    "total_risk": occ["risk"],
                    "est_err_chars": round(float(occ["est_err_chars"]), 3),
                    "occurrences_count": 1,
                    "book_count": int(word_counts.get(occ["word"], 1)),
                    "occurrences": [occ],
                }
            )

    items.sort(
        key=lambda it: (
            0 if it["severity"] == "letter" else 1,
            -float(it["est_err_chars"]),
            -float(it["max_risk"]),
            -int(it["occurrences_count"]),
            it["word"],
        )
    )

    denom_chars = max(1, total_chars)
    sum_all_err = sum(float(it["est_err_chars"]) for it in items)
    cer_before = round(100.0 * sum_all_err / float(denom_chars), 3)

    residual_err = sum_all_err
    budget_items = 0
    budget_occurrences = 0
    in_budget = residual_err > 0.0 and (100.0 * residual_err / float(denom_chars)) > target_cer
    for it in items:
        cur_pct = 100.0 * max(0.0, residual_err) / float(denom_chars)
        is_req = in_budget and cur_pct > target_cer
        it["in_target_budget"] = is_req
        if is_req:
            budget_items += 1
            budget_occurrences += int(it["occurrences_count"])
            residual_err = max(0.0, residual_err - float(it["est_err_chars"]))
            if (100.0 * residual_err / float(denom_chars)) <= target_cer:
                in_budget = False

    cer_after = round(100.0 * max(0.0, residual_err) / float(denom_chars), 3)
    cap = max(1, int(max_items))
    shown = items[:cap]

    return {
        "target_cer_pct": target_cer,
        "total_words": total_words,
        "total_chars": total_chars,
        "total_risky_occurrences": len(raw_occs),
        "risky_share_pct": round(100.0 * len(raw_occs) / float(max(1, total_words)), 2),
        "budget_items": budget_items,
        "budget_occurrences": budget_occurrences,
        "budget_share_pct": round(100.0 * budget_occurrences / float(max(1, total_words)), 2),
        "estimated_cer_before_pct": cer_before,
        "estimated_cer_after_pct": cer_after,
        "target_achievable": cer_after <= (target_cer + 1e-6),
        "total_items": len(items),
        "shown_items": len(shown),
        "omitted_items": max(0, len(items) - len(shown)),
        "items": shown,
    }


def resolve_quick_review_item(
    project: TypolithProject,
    *,
    action: Literal["replace", "keep"],
    word: str,
    replacement: str | None = None,
    targets: list[dict[str, Any]] | None = None,
    apply_book_wide: bool = False,
    mark_verified: bool = False,
    normalize_utn41_flag: bool = True,
) -> dict[str, Any]:
    """Resolve one Quick Review word item (`replace` or `keep`) across targeted or book-wide lines."""
    from typolith.storage.project import _shift_spans_after_replace

    norm_word = unicodedata.normalize("NFC", str(word or ""))
    if not norm_word:
        raise ValueError("word cannot be empty")
    if action not in ("replace", "keep"):
        raise ValueError(f"Unsupported quick_review action: {action}")

    norm_repl: str | None = None
    if action == "replace":
        raw_repl = str(replacement or "")
        if not raw_repl.strip():
            raise ValueError("replacement is required for replace action")
        norm_repl = (
            normalize_utn41(raw_repl, compose_nfc=True)
            if normalize_utn41_flag
            else unicodedata.normalize("NFC", raw_repl)
        )

    targets_by_page: dict[str, dict[str, list[tuple[int, int] | None]]] | None = None
    if not apply_book_wide and targets is not None:
        known_pages = set(project.manifest.pages)
        targets_by_page = {}
        for t in targets:
            pid = str(t.get("page_id") or "")
            lid = str(t.get("line_id") or "")
            if not pid or not lid:
                continue
            if pid not in known_pages:
                raise KeyError(f"Unknown page_id: {pid}")
            off: tuple[int, int] | None = None
            s_raw = t.get("start")
            e_raw = t.get("end")
            if s_raw is not None and e_raw is not None:
                off = (int(s_raw), int(e_raw))
            targets_by_page.setdefault(pid, {}).setdefault(lid, []).append(off)

    if action == "keep":
        skipped_verified = 0
        lines_changed = 0
        spans_resolved = 0
        pages_changed = 0
        op_id: str | None = None
        kept_line_refs: list[tuple[str, str]] = []
        with project._lock:
            journal_entries: list[dict[str, Any]] = []
            dirty_pages: list[Any] = []
            page_ids = (
                list(targets_by_page.keys())
                if targets_by_page is not None
                else list(project.manifest.pages)
            )
            for pid in page_ids:
                page = project.get_page(pid)
                allow_lines = targets_by_page[pid] if targets_by_page is not None else None
                page_dirty = False
                for reg in page.regions:
                    for ln in reg.lines:
                        if allow_lines is not None and ln.id not in allow_lines:
                            continue
                        if not ln.text:
                            continue
                        cur_text = unicodedata.normalize("NFC", ln.text)
                        req_offsets = allow_lines.get(ln.id) if allow_lines is not None else None
                        has_explicit = req_offsets is not None and any(
                            off is not None for off in req_offsets
                        )
                        drop_indices: set[int] = set()
                        if has_explicit:
                            for idx_sp, sp in enumerate(ln.review_spans):
                                if sp.length <= 0:
                                    continue
                                sp_s = sp.offset
                                sp_e = sp.offset + sp.length
                                for off in req_offsets:
                                    if off is None:
                                        continue
                                    s_req, e_req = off
                                    if sp_s < e_req and sp_e > s_req:
                                        drop_indices.add(idx_sp)
                                        break
                        else:
                            for idx_sp, sp in enumerate(ln.review_spans):
                                if (
                                    0 <= sp.offset
                                    and sp.length > 0
                                    and sp.offset + sp.length <= len(cur_text)
                                    and cur_text[sp.offset : sp.offset + sp.length] == norm_word
                                ):
                                    drop_indices.add(idx_sp)
                        is_candidate = (
                            has_explicit
                            or bool(drop_indices)
                            or any(
                                unicodedata.normalize("NFC", tok) == norm_word
                                for tok, _s, _e in tokenize_words(cur_text)
                            )
                        )
                        if not is_candidate:
                            continue
                        if ln.status == "verified":
                            skipped_verified += 1
                            continue
                        keep_spans = [
                            sp for i, sp in enumerate(ln.review_spans) if i not in drop_indices
                        ]
                        cleared = len(drop_indices)
                        new_status = ln.status
                        changed = cleared > 0
                        if mark_verified:
                            if ln.status != "verified":
                                new_status = "verified"
                                changed = True
                            if keep_spans:
                                cleared += len(keep_spans)
                                keep_spans = []
                                changed = True
                        elif ln.status in ("low_conf", "disagree") and not keep_spans:
                            new_status = "ok"
                            changed = True
                        kept_line_refs.append((page.id, ln.id))
                        if not changed:
                            continue
                        journal_entries.append(
                            snapshot_line_full(
                                page.id, ln, after_text=unicodedata.normalize("NFC", ln.text)
                            )
                        )
                        ln.review_spans = keep_spans
                        ln.status = new_status
                        ln.last_edit_origin = "quick"
                        spans_resolved += cleared
                        lines_changed += 1
                        page_dirty = True
                if page_dirty:
                    dirty_pages.append(page)
            if journal_entries:
                op_id = begin_journal_op(
                    project,
                    origin="quick",
                    entries=journal_entries,
                    label=f"quick_review:keep:{norm_word}",
                )
            for page in dirty_pages:
                project.save_page(page)
                pages_changed += 1
        for pid, lid in kept_line_refs:
            record_keep_as_is(
                project,
                page_id=pid,
                line_id=lid,
                original=norm_word,
                replacement="",
                reason="quick_review_keep",
            )
        return {
            "action": "keep",
            "word": norm_word,
            "replacement": None,
            "pages_changed": pages_changed,
            "lines_changed": lines_changed,
            "spans_resolved": spans_resolved,
            "skipped_verified": skipped_verified,
            "op_id": op_id,
            "stats": project.index.get_stats(),
        }

    assert norm_repl is not None
    page_ids = (
        list(targets_by_page.keys())
        if targets_by_page is not None
        else list(project.manifest.pages)
    )

    pages_changed = 0
    lines_changed = 0
    spans_resolved = 0
    skipped_verified = 0
    op_id: str | None = None

    with project._lock:
        journal_entries: list[dict[str, Any]] = []
        dirty_pages: list[Any] = []
        for pid in page_ids:
            page = project.get_page(pid)
            allow_lines = targets_by_page[pid] if targets_by_page is not None else None
            page_dirty = False
            for reg in page.regions:
                for ln in reg.lines:
                    if allow_lines is not None and ln.id not in allow_lines:
                        continue
                    if not ln.text:
                        continue
                    cur_text = unicodedata.normalize("NFC", ln.text)
                    cur_styles = list(ln.styles)
                    cur_spans = list(ln.review_spans)
                    req_offsets = allow_lines.get(ln.id) if allow_lines is not None else None
                    has_explicit = req_offsets is not None and any(
                        off is not None for off in req_offsets
                    )

                    occ_hits: list[tuple[int, int, int | None]] = []
                    if has_explicit:
                        for off in req_offsets:
                            if off is None:
                                continue
                            s_req, e_req = off
                            if not (0 <= s_req < e_req <= len(cur_text)):
                                continue
                            if cur_text[s_req:e_req] != norm_word:
                                continue
                            drop_idx: int | None = None
                            for idx_sp, sp in enumerate(cur_spans):
                                if sp.offset < e_req and sp.offset + sp.length > s_req:
                                    drop_idx = idx_sp
                                    break
                            occ_hits.append((s_req, e_req, drop_idx))
                    else:
                        for idx_sp, sp in enumerate(cur_spans):
                            if (
                                0 <= sp.offset
                                and sp.length > 0
                                and sp.offset + sp.length <= len(cur_text)
                                and cur_text[sp.offset : sp.offset + sp.length] == norm_word
                            ):
                                occ_hits.append((sp.offset, sp.offset + sp.length, idx_sp))
                        for tok, s_off, e_off in tokenize_words(cur_text):
                            if unicodedata.normalize("NFC", tok) == norm_word:
                                if not any(
                                    hs == s_off and he == e_off for hs, he, _ in occ_hits
                                ):
                                    occ_hits.append((s_off, e_off, None))

                    if not occ_hits:
                        continue

                    occ_hits.sort(key=lambda x: x[0], reverse=True)
                    filtered_hits: list[tuple[int, int, int | None]] = []
                    last_start = len(cur_text) + 1
                    for s_off, e_off, sp_idx in occ_hits:
                        if e_off <= last_start:
                            filtered_hits.append((s_off, e_off, sp_idx))
                            last_start = s_off
                    occ_hits = filtered_hits
                    if not occ_hits:
                        continue

                    if ln.status == "verified":
                        skipped_verified += 1
                        continue

                    buf = cur_text
                    new_styles = cur_styles
                    new_spans = cur_spans
                    for start, end, _sp_idx in occ_hits:
                        buf = buf[:start] + norm_repl + buf[end:]
                        new_styles, new_spans = _shift_spans_after_replace(
                            new_styles,
                            new_spans,
                            start=start,
                            end=end,
                            replacement_len=len(norm_repl),
                            drop_span_idx=-1,
                        )
                        spans_resolved += 1

                    new_text = unicodedata.normalize("NFC", buf)
                    journal_entries.append(
                        snapshot_line_full(page.id, ln, after_text=new_text)
                    )
                    if ln.baseline_ocr is None:
                        ln.baseline_ocr = cur_text
                    ln.last_edit_origin = "quick"
                    ln.hypotheses = [h for h in ln.hypotheses if h.source != "manual"] + [
                        Hypothesis(source="manual", text=new_text, conf=1.0, model_id=None)
                    ]
                    ln.text = new_text
                    ln.styles = new_styles
                    ln.review_spans = new_spans
                    if mark_verified:
                        ln.status = "verified"
                        ln.review_spans = []
                    elif not ln.review_spans and ln.status in ("low_conf", "disagree"):
                        ln.status = "ok"
                    lines_changed += 1
                    page_dirty = True

            if page_dirty:
                dirty_pages.append(page)

        if journal_entries:
            op_id = begin_journal_op(
                project,
                origin="quick",
                entries=journal_entries,
                label=f"quick_review:replace:{norm_word}",
            )
        for page in dirty_pages:
            project.save_page(page)
            pages_changed += 1

    return {
        "action": "replace",
        "word": norm_word,
        "replacement": norm_repl,
        "pages_changed": pages_changed,
        "lines_changed": lines_changed,
        "spans_resolved": spans_resolved,
        "skipped_verified": skipped_verified,
        "op_id": op_id,
        "stats": project.index.get_stats(),
    }
