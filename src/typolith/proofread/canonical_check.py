"""Canonical reference text alignment and 3-way scholarly diff (OCR typos vs orthography vs variants)."""

from __future__ import annotations

import difflib
import json
import os
import re
import tempfile
import time
import unicodedata
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping
from urllib.parse import quote

from typolith.ir.models import LexicalEdit
from typolith.ir.utn41 import normalize_utn41
from typolith.proofread.clusters import (
    _weighted_ocr_distance,
    estimate_word_crop_box,
    tokenize_words,
    word_skeleton,
)
from typolith.proofread.edit_journal import (
    begin_journal_op,
    capture_page_fingerprints,
    find_stale_pages,
    list_journal_ops,
    snapshot_line_full,
)
from typolith.proofread.live_book import (
    _collect_line_ocr_candidates,
    _line_has_overlapping_review_span,
    _undo_path,
    load_pass1_cache,
)
from typolith.proofread.structure import _should_join_hyphen

if TYPE_CHECKING:
    from typolith.storage.project import TypolithProject

_SKIP_REGION_TYPES = frozenset({"header", "page-number", "marginalia", "footnote", "ornament", "separator"})
_PUNCT_STRIP_RE = re.compile(r"^[\W_]+|[\W_]+$", re.UNICODE)


def _canon_key(token: str) -> str:
    """Orthographic-tolerant alignment key (strips diacritics, trailing hard sign, historical equivalents)."""
    sk = word_skeleton(token)
    if not sk:
        stripped = _PUNCT_STRIP_RE.sub("", unicodedata.normalize("NFC", token).casefold())
        return stripped
    if len(sk) > 1 and sk.endswith("ъ"):
        sk = sk[:-1]
    return sk


@dataclass
class _BookTokenRef:
    token: str
    key: str
    page_id: str
    page_index: int
    line_id: str
    start: int
    end: int
    line_text: str
    line_conf: float | None
    line_status: str
    in_review_span: bool
    ocr_candidates: list[str]
    is_hyphenated: bool
    word_crop_url: str
    line_crop_url: str


def _extract_book_tokens(
    project: TypolithProject,
    *,
    page_ids: list[str] | None = None,
    include_non_body: bool = False,
) -> tuple[list[_BookTokenRef], Counter[str]]:
    pass1_cache = load_pass1_cache(project)
    target_ids = list(page_ids) if page_ids is not None else list(project.manifest.pages)
    known = set(project.manifest.pages)
    for pid in target_ids:
        if pid not in known:
            raise KeyError(f"Unknown page_id: {pid}")

    refs: list[_BookTokenRef] = []
    book_counts: Counter[str] = Counter()

    # Keep track of last token in the same page+region for line-break hyphen rejoining
    prev_ctx: tuple[str, str, str, int] | None = None

    for pid in target_ids:
        page = project.get_page(pid)
        q_pid = quote(page.id, safe="")
        for reg in sorted(page.regions, key=lambda r: r.reading_order):
            if not include_non_body and reg.region_type in _SKIP_REGION_TYPES:
                prev_ctx = None
                continue
            for ln in sorted(reg.lines, key=lambda item: item.reading_order):
                if not ln.text or not ln.text.strip():
                    continue
                norm_text = unicodedata.normalize("NFC", ln.text)
                toks = tokenize_words(norm_text)
                if not toks:
                    continue
                trimmed = norm_text.strip()
                word_alts, _ = _collect_line_ocr_candidates(ln, page.id, pass1_cache)
                q_lid = quote(ln.id, safe="")

                joined_start_idx = 0
                if prev_ctx is not None and prev_ctx[0] == page.id and prev_ctx[1] == reg.id:
                    should_j, keep_h, lw, rw, _ = _should_join_hyphen(prev_ctx[2], trimmed)
                    if should_j:
                        prev_ref_idx = prev_ctx[3]
                        prev_ref = refs[prev_ref_idx]
                        merged = (
                            f"{lw}-{rw}"
                            if keep_h
                            else unicodedata.normalize("NFC", f"{lw}{rw}")
                        )
                        prev_ref.token = merged
                        prev_ref.key = _canon_key(merged)
                        prev_ref.is_hyphenated = True
                        prev_ref.in_review_span = prev_ref.in_review_span or _line_has_overlapping_review_span(
                            ln, toks[0][1], toks[0][2]
                        )
                        joined_start_idx = 1

                for idx_tok in range(joined_start_idx, len(toks)):
                    tok, s_off, e_off = toks[idx_tok]
                    book_counts[tok] += 1
                    key = _canon_key(tok)
                    in_span = _line_has_overlapping_review_span(ln, s_off, e_off)
                    cands = sorted(word_alts.get(tok, set()))
                    refs.append(
                        _BookTokenRef(
                            token=tok,
                            key=key,
                            page_id=page.id,
                            page_index=page.index,
                            line_id=ln.id,
                            start=s_off,
                            end=e_off,
                            line_text=norm_text,
                            line_conf=float(ln.conf) if ln.conf is not None else None,
                            line_status=ln.status,
                            in_review_span=in_span,
                            ocr_candidates=cands,
                            is_hyphenated=False,
                            word_crop_url=f"/api/pages/{q_pid}/lines/{q_lid}/word-crop?start={s_off}&end={e_off}",
                            line_crop_url=f"/api/pages/{q_pid}/lines/{q_lid}/crop",
                        )
                    )
                if refs:
                    prev_ctx = (page.id, reg.id, trimmed, len(refs) - 1)

    return refs, book_counts


def _locate_canonical_window(
    book_keys: list[str],
    canon_keys: list[str],
) -> tuple[int, int]:
    """Find best-matching contiguous slice in ``canon_keys`` when canonical corpus is much longer."""
    n_book = len(book_keys)
    n_canon = len(canon_keys)
    if n_book < 6 or n_canon <= int(n_book * 1.45):
        return 0, n_canon

    # Inverted index of 3-gram alignment keys in canonical text
    canon_3g: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for j in range(0, n_canon - 2):
        k3 = (canon_keys[j], canon_keys[j + 1], canon_keys[j + 2])
        if len(canon_3g[k3]) < 64:
            canon_3g[k3].append(j)

    offset_votes: Counter[int] = Counter()
    for i in range(0, n_book - 2):
        k3 = (book_keys[i], book_keys[i + 1], book_keys[i + 2])
        hits = canon_3g.get(k3)
        if not hits:
            continue
        for j in hits:
            bucket = ((j - i) // 16) * 16
            offset_votes[bucket] += 1

    if not offset_votes:
        return 0, n_canon

    best_offset, _ = offset_votes.most_common(1)[0]
    margin = max(40, int(0.30 * n_book))
    win_start = max(0, best_offset - margin)
    win_end = min(n_canon, max(win_start + n_book + margin, best_offset + n_book + margin))
    return win_start, win_end


def check_book_against_canonical(
    project: TypolithProject,
    *,
    canonical_text: str,
    page_ids: list[str] | None = None,
    include_non_body: bool = False,
) -> dict[str, Any]:
    """Align book text against canonical reference and separate OCR typos, orthography, and variants."""
    t0 = time.perf_counter()
    target_ids = list(page_ids) if page_ids is not None else list(project.manifest.pages)
    report_id = f"canon_{uuid.uuid4().hex[:12]}"
    raw_canon = unicodedata.normalize("NFC", str(canonical_text or "")).strip()
    if not raw_canon:
        raise ValueError("Canonical reference text cannot be empty")

    canon_tokens = [tok for tok, _s, _e in tokenize_words(raw_canon)]
    if not canon_tokens:
        raise ValueError("Canonical reference text contains no recognizable word tokens")

    book_refs, book_counts = _extract_book_tokens(
        project,
        page_ids=page_ids,
        include_non_body=include_non_body,
    )
    if not book_refs:
        raise ValueError("Project has no recognized text tokens in the selected scope")

    book_keys = [r.key for r in book_refs]
    canon_keys_all = [_canon_key(tok) for tok in canon_tokens]
    win_start, win_end = _locate_canonical_window(book_keys, canon_keys_all)
    canon_slice = canon_tokens[win_start:win_end]
    canon_keys = canon_keys_all[win_start:win_end]

    sm = difflib.SequenceMatcher(a=book_keys, b=canon_keys, autojunk=False)
    items: list[dict[str, Any]] = []
    exact_matches = 0
    matched_tokens = 0
    counts = {"ocr_typo": 0, "ortho_variant": 0, "textual_variant": 0}

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for bi, ci in zip(range(i1, i2), range(j1, j2)):
                matched_tokens += 1
                ref = book_refs[bi]
                ctok = canon_slice[ci]
                if unicodedata.normalize("NFC", ref.token) == unicodedata.normalize("NFC", ctok):
                    exact_matches += 1
                    continue
                c_sk = word_skeleton(ctok)
                b_sk = word_skeleton(ref.token)
                in_cands = any(
                    unicodedata.normalize("NFC", c) == unicodedata.normalize("NFC", ctok)
                    or (c_sk and word_skeleton(c) == c_sk)
                    for c in ref.ocr_candidates
                )
                if in_cands:
                    cat = "ocr_typo"
                    reason = "Каноническая форма есть среди вариантов распознавания"
                    conf_val = 0.94
                else:
                    cat = "ortho_variant"
                    reason = "Совпадает основа слова — разница только в орфографии или диакритике издания"
                    conf_val = 0.90

                counts[cat] += 1
                items.append(
                    _format_diff_item(
                        idx=len(items),
                        category=cat,
                        op="replace",
                        ref=ref,
                        canon_word=ctok,
                        canon_index=win_start + ci,
                        reason=reason,
                        confidence=conf_val,
                        in_ocr_candidates=in_cands,
                        distance=0.0 if b_sk == c_sk else 0.25,
                        equal_key=True,
                    )
                )
        elif tag == "replace":
            n_b = i2 - i1
            n_c = j2 - j1
            if n_b == n_c and n_b <= 3:
                for bi, ci in zip(range(i1, i2), range(j1, j2)):
                    matched_tokens += 1
                    ref = book_refs[bi]
                    ctok = canon_slice[ci]
                    b_sk = word_skeleton(ref.token)
                    c_sk = word_skeleton(ctok)
                    dist = _weighted_ocr_distance(b_sk, c_sk, max_cost=2.0)
                    in_cands = any(
                        unicodedata.normalize("NFC", c) == unicodedata.normalize("NFC", ctok)
                        or (c_sk and word_skeleton(c) == c_sk)
                        for c in ref.ocr_candidates
                    )
                    is_flagged = bool(
                        ref.in_review_span
                        or ref.line_status in ("disagree", "low_conf")
                        or (ref.line_conf is not None and ref.line_conf < 0.88)
                    )
                    if in_cands:
                        cat = "ocr_typo"
                        reason = "Каноническое слово есть в альтернативных вариантах распознавания"
                        conf_val = 0.95
                    elif is_flagged and dist <= 1.55:
                        cat = "ocr_typo"
                        reason = f"Спорная строка OCR и графическая близость (dist={dist:.1f})"
                        conf_val = 0.86 if dist <= 1.0 else 0.76
                    else:
                        cat = "textual_variant"
                        reason = "Уверенная лексическая замена — вероятно текстологическое разночтение"
                        conf_val = 0.88

                    counts[cat] += 1
                    items.append(
                        _format_diff_item(
                            idx=len(items),
                            category=cat,
                            op="replace",
                            ref=ref,
                            canon_word=ctok,
                            canon_index=win_start + ci,
                            reason=reason,
                            confidence=conf_val,
                            in_ocr_candidates=in_cands,
                            distance=round(dist, 2),
                        )
                    )
            elif n_b == 1 and n_c == 2 and _canon_key(book_refs[i1].token) == _canon_key(canon_slice[j1] + canon_slice[j1 + 1]):
                matched_tokens += 1
                ref = book_refs[i1]
                canon_phrase = " ".join(canon_slice[j1:j2])
                counts["ortho_variant"] += 1
                items.append(
                    _format_diff_item(
                        idx=len(items),
                        category="ortho_variant",
                        op="replace_phrase",
                        ref=ref,
                        canon_word=canon_phrase,
                        canon_index=win_start + j1,
                        reason="Разрыв слова пробелом или переносом в эталонном тексте",
                        confidence=0.90,
                        in_ocr_candidates=False,
                        distance=0.0,
                        book_phrase_override=ref.token,
                    )
                )
            elif n_b == 2 and n_c == 1 and _canon_key(book_refs[i1].token + book_refs[i1 + 1].token) == _canon_key(canon_slice[j1]):
                matched_tokens += 2
                ref = book_refs[i1]
                book_phrase = " ".join(r.token for r in book_refs[i1:i2])
                canon_tok = canon_slice[j1]
                counts["ortho_variant"] += 1
                items.append(
                    _format_diff_item(
                        idx=len(items),
                        category="ortho_variant",
                        op="replace_phrase",
                        ref=ref,
                        canon_word=canon_tok,
                        canon_index=win_start + j1,
                        reason="Разрыв слова на две части по сравнению с эталоном",
                        confidence=0.90,
                        in_ocr_candidates=False,
                        distance=0.0,
                        book_phrase_override=book_phrase,
                    )
                )
            else:
                # Unequal-length block: genuine textual variant / phrase omission or addition
                anchor_ref = book_refs[i1]
                book_phrase = " ".join(r.token for r in book_refs[i1:i2])
                canon_phrase = " ".join(canon_slice[j1:j2])
                counts["textual_variant"] += 1
                items.append(
                    _format_diff_item(
                        idx=len(items),
                        category="textual_variant",
                        op="replace_phrase",
                        ref=anchor_ref,
                        canon_word=canon_phrase,
                        canon_index=win_start + j1,
                        reason="Несовпадение длины фразы — вероятное текстологическое разночтение или пропуск",
                        confidence=0.85,
                        in_ocr_candidates=False,
                        distance=None,
                        book_phrase_override=book_phrase,
                    )
                )
        elif tag == "delete":
            anchor_ref = book_refs[i1]
            book_phrase = " ".join(r.token for r in book_refs[i1:i2])
            counts["textual_variant"] += 1
            items.append(
                _format_diff_item(
                    idx=len(items),
                    category="textual_variant",
                    op="book_only",
                    ref=anchor_ref,
                    canon_word="",
                    canon_index=win_start + j1,
                    reason="Слова присутствуют в книге, но отсутствуют в каноническом тексте",
                    confidence=0.84,
                    in_ocr_candidates=False,
                    distance=None,
                    book_phrase_override=book_phrase,
                )
            )
        elif tag == "insert":
            if (i1 == 0 and win_start > 0) or (i1 == len(book_refs) and win_end < len(canon_tokens)):
                continue
            anchor_idx = min(len(book_refs) - 1, max(0, i1))
            anchor_ref = book_refs[anchor_idx]
            canon_phrase = " ".join(canon_slice[j1:j2])
            counts["textual_variant"] += 1
            items.append(
                _format_diff_item(
                    idx=len(items),
                    category="textual_variant",
                    op="canon_only",
                    ref=anchor_ref,
                    canon_word=canon_phrase,
                    canon_index=win_start + j1,
                    reason="Фрагмент есть в каноническом тексте, но пропущен в книге",
                    confidence=0.84,
                    in_ocr_candidates=False,
                    distance=None,
                    book_phrase_override="",
                )
            )

    coverage_pct = round(100.0 * matched_tokens / float(max(1, len(book_refs))), 2)
    page_fingerprints = capture_page_fingerprints(project, target_ids)
    result = {
        "report_id": report_id,
        "page_fingerprints": page_fingerprints,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "book_tokens": len(book_refs),
        "canonical_tokens": len(canon_tokens),
        "window_start": win_start,
        "window_end": win_end,
        "matched_tokens": matched_tokens,
        "exact_matches": exact_matches,
        "alignment_coverage_pct": coverage_pct,
        "counts": counts,
        "items": items,
    }
    _save_canonical_report(project, result)
    return result


def _format_diff_item(
    *,
    idx: int,
    category: str,
    op: str,
    ref: _BookTokenRef,
    canon_word: str,
    canon_index: int,
    reason: str,
    confidence: float,
    in_ocr_candidates: bool,
    distance: float | None,
    equal_key: bool = False,
    book_phrase_override: str | None = None,
) -> dict[str, Any]:
    book_word = ref.token if book_phrase_override is None else book_phrase_override
    can_apply = bool(
        category == "ocr_typo"
        and op == "replace"
        and not equal_key
        and book_phrase_override is None
        and canon_word
        and not ref.is_hyphenated
        and ref.line_status != "verified"
    )
    return {
        "item_id": f"canon:{idx}:{ref.page_id}:{ref.line_id}:{ref.start}",
        "category": category,
        "op": op,
        "page_id": ref.page_id,
        "page_index": ref.page_index,
        "line_id": ref.line_id,
        "start": ref.start,
        "end": ref.end,
        "book_word": book_word,
        "canonical_word": canon_word,
        "line_text": ref.line_text,
        "line_status": ref.line_status,
        "line_conf": ref.line_conf,
        "in_ocr_candidates": in_ocr_candidates,
        "ocr_candidates": ref.ocr_candidates[:4],
        "ocr_distance": distance,
        "confidence": round(confidence, 3),
        "reason": reason,
        "can_apply": can_apply,
        "is_hyphenated": ref.is_hyphenated,
        "canon_index": canon_index,
        "word_crop_url": ref.word_crop_url,
        "line_crop_url": ref.line_crop_url,
    }


def canonical_report_path(project: TypolithProject) -> Path:
    return project.root / "models" / "last_canonical_report.json"


def _save_canonical_report(project: TypolithProject, payload: Mapping[str, Any]) -> None:
    path = canonical_report_path(project)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=".canonical_report_",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_name = fh.name
            json.dump(payload, fh, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
        tmp_name = None
    finally:
        if tmp_name is not None:
            try:
                Path(tmp_name).unlink()
            except OSError:
                pass


def load_last_canonical_report(project: TypolithProject) -> dict[str, Any] | None:
    path = canonical_report_path(project)
    if not path.is_file():
        return None
    payload: Any = None
    try:
        with path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
    except (OSError, json.JSONDecodeError):
        payload = None
    if not isinstance(payload, dict):
        try:
            os.replace(path, path.with_name(f"{path.name}.corrupt"))
        except OSError:
            pass
        return None
    return payload


def apply_canonical_ocr_fixes(
    project: TypolithProject,
    *,
    item_ids: list[str] | None = None,
    report_id: str | None = None,
    fixes: list[Mapping[str, Any]] | None = None,
    expected_fingerprints: Mapping[str, Mapping[str, Any]] | None = None,
    normalize_utn41_flag: bool = True,
) -> dict[str, Any]:
    """Apply server-authorized ``ocr_typo`` fixes selected from the last canonical report."""
    from typolith.storage.project import _shift_spans_after_replace

    with project._lock:
        undo_available = bool(
            list_journal_ops(project, limit=1, include_rolled_back=False)
        ) or _undo_path(project).is_file()
        requested_ids = list(item_ids or [])
        requested_fixes = list(fixes or [])
        if not requested_ids and not requested_fixes:
            return {
                "applied_fixes": 0,
                "pages_changed": 0,
                "lines_changed": 0,
                "skipped_verified": 0,
                "skipped_stale": 0,
                "skipped_disallowed": 0,
                "op_id": None,
                "undo_available": undo_available,
                "stats": project.index.get_stats(),
            }

        last_report = load_last_canonical_report(project)
        if report_id is not None and (
            last_report is None or last_report.get("report_id") != report_id
        ):
            raise ValueError(f"stale_report: {report_id}")

        by_id: dict[str, Mapping[str, Any]] = {}
        by_sig: dict[tuple[str, str, int, int, str, str], Mapping[str, Any]] = {}
        for it in (last_report or {}).get("items") or []:
            if it.get("can_apply") is not True:
                continue
            item_id = it.get("item_id")
            if item_id is not None:
                by_id[str(item_id)] = it
            try:
                sig = (
                    str(it["page_id"]),
                    str(it["line_id"]),
                    int(it["start"]),
                    int(it["end"]),
                    unicodedata.normalize("NFC", str(it.get("book_word") or "")),
                    unicodedata.normalize("NFC", str(it.get("canonical_word") or "")),
                )
            except (KeyError, TypeError, ValueError):
                continue
            by_sig[sig] = it

        known_pages = set(project.manifest.pages)
        skipped_stale = 0
        skipped_disallowed = 0
        by_page_line: dict[str, dict[str, list[Mapping[str, Any]]]] = defaultdict(
            lambda: defaultdict(list)
        )

        if requested_ids:
            for iid in requested_ids:
                auth = by_id.get(str(iid))
                if auth is None:
                    skipped_stale += 1
                    skipped_disallowed += 1
                    continue
                pid = str(auth.get("page_id") or "")
                lid = str(auth.get("line_id") or "")
                if pid not in known_pages:
                    raise KeyError(f"Unknown page_id: {pid}")
                by_page_line[pid][lid].append(auth)
        elif requested_fixes:
            for fx in requested_fixes:
                pid = str(fx.get("page_id") or "")
                lid = str(fx.get("line_id") or "")
                if pid not in known_pages:
                    raise KeyError(f"Unknown page_id: {pid}")
                s_off = int(fx.get("start", -1))
                e_off = int(fx.get("end", -1))
                exp = unicodedata.normalize(
                    "NFC", str(fx.get("expected_original") or fx.get("book_word") or "")
                )
                repl = unicodedata.normalize(
                    "NFC", str(fx.get("replacement") or fx.get("canonical_word") or "")
                )
                auth = by_sig.get((pid, lid, s_off, e_off, exp, repl))
                if auth is None:
                    skipped_stale += 1
                    skipped_disallowed += 1
                    continue
                by_page_line[pid][lid].append(auth)

        if expected_fingerprints is not None and by_page_line:
            subset_fp = {
                pid: expected_fingerprints[pid]
                for pid in by_page_line
                if pid in expected_fingerprints
            }
            stale_pages = find_stale_pages(project, subset_fp) if subset_fp else []
            if stale_pages:
                raise ValueError(f"stale_pages: {', '.join(stale_pages)}")

        journal_entries: list[dict[str, Any]] = []
        dirty_pages: list[Any] = []
        pages_changed = 0
        lines_changed = 0
        applied_fixes = 0
        skipped_verified = 0

        for pid, line_map in by_page_line.items():
            page = project.get_page(pid)
            page_dirty = False
            for reg in page.regions:
                for ln in reg.lines:
                    line_fixes = line_map.get(ln.id)
                    if not line_fixes:
                        continue
                    if ln.status == "verified":
                        skipped_verified += len(line_fixes)
                        continue
                    norm_text = unicodedata.normalize("NFC", ln.text or "")
                    desc = sorted(
                        line_fixes,
                        key=lambda x: (int(x["start"]), int(x["end"])),
                        reverse=True,
                    )
                    valid: list[tuple[int, int, str, str]] = []
                    last_start = len(norm_text) + 1
                    for fx in desc:
                        s_off = int(fx["start"])
                        e_off = int(fx["end"])
                        expected = unicodedata.normalize(
                            "NFC",
                            str(fx.get("expected_original") or fx.get("book_word") or ""),
                        )
                        repl_raw = str(
                            fx.get("replacement") or fx.get("canonical_word") or ""
                        )
                        if not repl_raw:
                            skipped_stale += 1
                            continue
                        if s_off < 0 or e_off > len(norm_text) or e_off > last_start:
                            skipped_stale += 1
                            continue
                        if norm_text[s_off:e_off] != expected:
                            skipped_stale += 1
                            continue
                        valid.append((s_off, e_off, expected, repl_raw))
                        last_start = s_off

                    if not valid:
                        continue

                    buf = norm_text
                    cur_styles = list(ln.styles)
                    cur_reviews = list(ln.review_spans)
                    cur_edits = list(ln.lexical_edits)
                    for s_off, e_off, expected, repl_raw in valid:
                        repl = (
                            normalize_utn41(repl_raw, compose_nfc=True)
                            if normalize_utn41_flag
                            else unicodedata.normalize("NFC", repl_raw)
                        )
                        buf = buf[:s_off] + repl + buf[e_off:]
                        cur_styles, cur_reviews = _shift_spans_after_replace(
                            cur_styles,
                            cur_reviews,
                            start=s_off,
                            end=e_off,
                            replacement_len=len(repl),
                            drop_span_idx=-1,
                        )
                        cur_edits.append(
                            LexicalEdit(
                                offset=s_off,
                                length=max(1, len(repl)),
                                original=expected,
                                replacement=repl,
                                source="lexicon",
                                visual_delta=0.0,
                                score_gain=0.0,
                            )
                        )
                        applied_fixes += 1

                    new_text = unicodedata.normalize("NFC", buf)
                    journal_entries.append(snapshot_line_full(page.id, ln, after_text=new_text))
                    if ln.baseline_ocr is None:
                        ln.baseline_ocr = norm_text
                    ln.last_edit_origin = "canon"
                    ln.text = new_text
                    ln.styles = cur_styles
                    ln.review_spans = cur_reviews
                    ln.lexical_edits = cur_edits
                    page_dirty = True
                    lines_changed += 1

            if page_dirty:
                dirty_pages.append(page)

        op_id: str | None = None
        if journal_entries:
            op_id = begin_journal_op(
                project,
                origin="canon",
                entries=journal_entries,
                label="canonical_apply",
            )
            for page in dirty_pages:
                project.save_page(page)
            pages_changed = len(dirty_pages)

        return {
            "applied_fixes": applied_fixes,
            "pages_changed": pages_changed,
            "lines_changed": lines_changed,
            "skipped_verified": skipped_verified,
            "skipped_stale": skipped_stale,
            "skipped_disallowed": skipped_disallowed,
            "op_id": op_id,
            "undo_available": bool(
                list_journal_ops(project, limit=1, include_rolled_back=False)
            ) or _undo_path(project).is_file(),
            "stats": project.index.get_stats(),
        }


def export_canonical_apparatus(report: Mapping[str, Any], *, fmt: str = "markdown") -> str:
    """Format canonical comparison report (primarily textual variants & summary) as markdown, tsv, or json."""
    if fmt == "json":
        return json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    items = list(report.get("items") or [])
    if fmt == "tsv":
        lines = ["category\top\tpage_id\tline_id\tbook_word\tcanonical_word\treason"]
        for it in items:
            row = [
                str(it.get("category") or ""),
                str(it.get("op") or ""),
                str(it.get("page_id") or ""),
                str(it.get("line_id") or ""),
                str(it.get("book_word") or "").replace("\t", " "),
                str(it.get("canonical_word") or "").replace("\t", " "),
                str(it.get("reason") or "").replace("\t", " "),
            ]
            lines.append("\t".join(row))
        return "\n".join(lines) + "\n"

    # Default markdown apparatus
    c = report.get("counts") or {}
    out = [
        "# Сверка с каноническим текстом",
        "",
        f"- Токенов книги: {report.get('book_tokens', 0)} (совпадение выравнивания: {report.get('alignment_coverage_pct', 0)}%)",
        f"- Вероятные опечатки OCR: {c.get('ocr_typo', 0)}",
        f"- Орфографические варианты издания: {c.get('ortho_variant', 0)}",
        f"- Текстологические разночтения: {c.get('textual_variant', 0)}",
        "",
        "## Текстологические разночтения",
        "",
        "| Страница | Строка | В книге | В каноне | Пояснение |",
        "|---|---|---|---|---|",
    ]
    variants = [it for it in items if it.get("category") == "textual_variant"]
    if not variants:
        out.append("| — | — | — | — | Разночтения не обнаружены |")
    else:
        for it in variants:
            bw = str(it.get("book_word") or "∅")
            cw = str(it.get("canonical_word") or "∅")
            out.append(
                f"| `{it.get('page_id', '')}` | `{it.get('line_id', '')}` | {bw} | {cw} | {it.get('reason', '')} |"
            )
    return "\n".join(out) + "\n"
