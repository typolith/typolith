"""Zero-ONNX whole-book live recalculation and anomaly detection from user corrections."""

from __future__ import annotations

import datetime
import difflib
import gzip
import json
import math
import os
import tempfile
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Mapping
from urllib.parse import quote

from typolith.engines.book_m7_arbiter import (
    PUNCT_STRIP,
    detect_book_cyrillic_dominant,
    digit_letter_mix_penalty,
    script_homoglyph_penalty,
)
from typolith.engines.decoder import CharNgramLM, compute_structural_penalty
from typolith.ir.models import ColorSpan, Hypothesis, LexicalEdit, ReviewSpan
from typolith.ir.utn41 import normalize_utn41
from typolith.proofread.book_adapt import _adjust_styles_for_replacement, _atomic_write_json
from typolith.proofread.clusters import (
    _OCR_CONFUSION_SET,
    _weighted_ocr_distance,
    analyze_word_clusters,
    estimate_word_crop_box,
    tokenize_words,
    word_skeleton,
)
from typolith.proofread.edit_journal import (
    begin_journal_op,
    capture_page_fingerprints,
    find_stale_pages,
    get_latest_line_origins,
    list_journal_ops,
    rollback_journal_op,
    snapshot_line_full,
)
from typolith.proofread.live_book_safety import (
    check_homograph_guard,
    compute_rejected_words,
    evaluate_word_rule_stats,
    load_keep_as_is_signals,
    make_proposal_id,
)

if TYPE_CHECKING:
    from typolith.storage.project import TypolithProject

PASS1_CACHE_FILENAME = "book.pass1_cache.json.gz"
LIVE_RECALC_UNDO_FILENAME = "book.live_recalc_undo.json"
FONT_PROFILE_FILENAME = "book.font_profile.json"
VALID_RECALC_TIERS = ("user_word_rule", "lattice_rescore", "font_confusion_lexicon")

_CACHE_FIELDS = (
    "cascade_pred",
    "tea_pred",
    "stu_pred",
    "skep_pred",
    "tea_mean_conf",
    "tea_min_char_conf",
    "conf",
    "status",
)


def _pass1_cache_path(project: TypolithProject) -> Path:
    return project.root / "models" / PASS1_CACHE_FILENAME


def _undo_path(project: TypolithProject) -> Path:
    return project.root / "models" / LIVE_RECALC_UNDO_FILENAME


def _has_undo_available(project: TypolithProject) -> bool:
    has_journal = any(
        op.get("origin") != "user"
        for op in list_journal_ops(project, limit=25, include_rolled_back=False)
    )
    return has_journal or _undo_path(project).is_file()


def _font_profile_path(project: TypolithProject) -> Path:
    return project.root / "models" / FONT_PROFILE_FILENAME


_CYR_VOWELS = frozenset("аеиоуыэюяѣіѵѡѧѫѩѭѥ")


def _base_letters(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFD", text) if unicodedata.combining(ch) == 0)


def _drops_titlo(src: str, dst: str) -> bool:
    return ("\u0483" in unicodedata.normalize("NFD", src)) and ("\u0483" not in unicodedata.normalize("NFD", dst))


def _is_final_base_vowel_swap(word_nfd: str, pos: int, src_s: str, dst_s: str) -> bool:
    if len(src_s) != 1 or len(dst_s) != 1:
        return False
    if src_s.casefold() not in _CYR_VOWELS or dst_s.casefold() not in _CYR_VOWELS:
        return False
    tail = word_nfd[pos + len(src_s) :]
    return all(unicodedata.combining(ch) != 0 for ch in tail)


def _preserves_case(src: str, dst: str) -> bool:
    b_src = _base_letters(src)
    b_dst = _base_letters(dst)
    c_src = next((ch for ch in b_src if ch.isalpha()), "")
    c_dst = next((ch for ch in b_dst if ch.isalpha()), "")
    if c_src and c_dst and (c_src.isupper() != c_dst.isupper()):
        return False
    return True


def _is_pure_acute_grave_swap(src: str, dst: str) -> bool:
    nfc_src = unicodedata.normalize("NFC", src)
    nfc_dst = unicodedata.normalize("NFC", dst)
    if nfc_src == nfc_dst:
        return False
    s_stripped = "".join(ch for ch in unicodedata.normalize("NFD", src) if ch not in ("\u0301", "\u0300"))
    d_stripped = "".join(ch for ch in unicodedata.normalize("NFD", dst) if ch not in ("\u0301", "\u0300"))
    return s_stripped == d_stripped


def _is_visually_plausible_alt(cur_word: str, alt_word: str) -> bool:
    c_sk = word_skeleton(cur_word)
    a_sk = word_skeleton(alt_word)
    if c_sk and c_sk == a_sk:
        return True
    b_cur = _base_letters(cur_word).casefold()
    b_alt = _base_letters(alt_word).casefold()
    if not b_cur or not b_alt:
        return False
    min_len = min(len(b_cur), len(b_alt))
    max_len = max(len(b_cur), len(b_alt))
    if max_len / float(max(1, min_len)) > 1.55:
        return False
    if abs(len(b_cur) - len(b_alt)) > 2:
        return False
    dist = _weighted_ocr_distance(c_sk or b_cur, a_sk or b_alt, max_cost=2.0)
    if dist > min(1.5, 0.42 * float(max(max_len, 1))):
        return False
    if min_len <= 3:
        if set(b_cur) & set(b_alt):
            return True
        if len(b_cur) == 1 and len(b_alt) == 1 and (b_cur, b_alt) in _OCR_CONFUSION_SET:
            return True
        for c1 in b_cur:
            for c2 in b_alt:
                if (c1, c2) in _OCR_CONFUSION_SET:
                    return True
        return False
    return True


def _compact_pass1_record(rec: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in _CACHE_FIELDS:
        if key in rec and rec[key] is not None:
            out[key] = rec[key]
    return out


def load_pass1_cache(project: TypolithProject) -> dict[str, dict[str, Any]]:
    """Load persisted Pass-1 multi-model candidate cache keyed by ``page_id::line_id``."""
    cache_path = _pass1_cache_path(project)
    if not cache_path.is_file():
        return {}
    try:
        with gzip.open(cache_path, "rt", encoding="utf-8") as fh:
            raw = json.load(fh)
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    records = raw.get("records") if "records" in raw else raw
    if not isinstance(records, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for k, v in records.items():
        if isinstance(v, Mapping):
            out[str(k)] = _compact_pass1_record(v)
    return out


def save_pass1_cache(
    project: TypolithProject,
    page_id: str,
    records_by_line_id: Mapping[str, Mapping[str, Any]],
) -> int:
    """Merge compact Pass-1 candidate records for ``page_id`` into ``book.pass1_cache.json.gz``."""
    if not records_by_line_id:
        return 0
    existing = load_pass1_cache(project)
    prefix = f"{page_id}::"
    merged = {k: v for k, v in existing.items() if not k.startswith(prefix)}
    added = 0
    for lid, rec in records_by_line_id.items():
        compact = _compact_pass1_record(rec)
        if compact:
            merged[f"{page_id}::{lid}"] = compact
            added += 1
    if not merged:
        return 0

    cache_path = _pass1_cache_path(project)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "records": merged,
    }
    with tempfile.NamedTemporaryFile(
        dir=cache_path.parent, prefix=f".{cache_path.name}.", suffix=".tmp", delete=False
    ) as tf:
        tmp_path = Path(tf.name)
    try:
        with gzip.open(tmp_path, "wt", encoding="utf-8") as gz:
            json.dump(payload, gz, ensure_ascii=False, separators=(",", ":"))
        os.replace(tmp_path, cache_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return added


def invalidate_pass1_cache_page(project: TypolithProject, page_id: str) -> int:
    """Atomically drop every Pass-1 cache record of ``page_id`` (e.g. after its geometry changed).

    Returns the number of removed records (``0`` when the cache file is absent or has none).
    """
    cache_path = _pass1_cache_path(project)
    if not cache_path.is_file():
        return 0
    existing = load_pass1_cache(project)
    prefix = f"{page_id}::"
    kept = {k: v for k, v in existing.items() if not k.startswith(prefix)}
    removed = len(existing) - len(kept)
    if removed == 0:
        return 0
    payload = {
        "version": 1,
        "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "records": kept,
    }
    with tempfile.NamedTemporaryFile(
        dir=cache_path.parent, prefix=f".{cache_path.name}.", suffix=".tmp", delete=False
    ) as tf:
        tmp_path = Path(tf.name)
    try:
        with gzip.open(tmp_path, "wt", encoding="utf-8") as gz:
            json.dump(payload, gz, ensure_ascii=False, separators=(",", ":"))
        os.replace(tmp_path, cache_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return removed


def _extract_char_edits_nfd(src: str, dst: str) -> list[tuple[str, str, bool]]:
    """Extract compact character/diacritic edit operations between NFC tokens ``src`` and ``dst``."""
    s_nfd = unicodedata.normalize("NFD", src)
    d_nfd = unicodedata.normalize("NFD", dst)
    if s_nfd == d_nfd:
        return []
    sm = difflib.SequenceMatcher(a=s_nfd, b=d_nfd, autojunk=False)
    ops: list[tuple[str, str, bool]] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        s_sub = s_nfd[i1:i2]
        d_sub = d_nfd[j1:j2]
        if len(s_sub) > 2 or len(d_sub) > 2:
            continue
        is_comb = all(unicodedata.combining(ch) != 0 for ch in (s_sub + d_sub) if ch)
        ops.append((s_sub, d_sub, is_comb))
    return ops


def _find_optical_baseline_text(line: Any) -> str | None:
    base = getattr(line, "baseline_ocr", None)
    if isinstance(base, str) and base.strip():
        return unicodedata.normalize("NFC", base)
    for hyp in getattr(line, "hypotheses", ()) or ():
        if getattr(hyp, "source", None) == "optical" and str(getattr(hyp, "text", "") or "").strip():
            return unicodedata.normalize("NFC", str(hyp.text))
    return None


def _collect_line_ocr_candidates_detailed(
    line: Any,
    page_id: str,
    pass1_cache: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, set[str]], list[str], dict[tuple[str, str], set[str]], bool]:
    """Collect visually plausible OCR word candidates with candidate sources and teacher-agreement flag."""
    norm_text = unicodedata.normalize("NFC", str(getattr(line, "text", "") or ""))
    line_toks = tokenize_words(norm_text)
    tok_set = {tok for tok, _s, _e in line_toks}
    by_word: dict[str, set[str]] = defaultdict(set)
    cand_sources: dict[tuple[str, str], set[str]] = defaultdict(set)
    line_alts: list[str] = []
    line_alt_sources: dict[str, set[str]] = defaultdict(set)

    for sp in getattr(line, "review_spans", ()) or ():
        s_off = max(0, int(sp.offset))
        e_off = min(len(norm_text), s_off + int(sp.length))
        slice_w = norm_text[s_off:e_off].strip()
        if not slice_w:
            continue
        for cand in getattr(sp, "candidates", ()) or ():
            nc = unicodedata.normalize("NFC", str(cand or "")).strip()
            if nc and nc != slice_w and _is_visually_plausible_alt(slice_w, nc):
                by_word[slice_w].add(nc)
                cand_sources[(slice_w, nc)].add("review_span")

    for hyp in getattr(line, "hypotheses", ()) or ():
        src = getattr(hyp, "source", None)
        if src in ("optical_alt", "vlm", "optical") and getattr(hyp, "text", ""):
            ht = unicodedata.normalize("NFC", str(hyp.text))
            if ht and ht != norm_text:
                if ht not in line_alts:
                    line_alts.append(ht)
                tag = "vlm" if src == "vlm" else ("optical" if src == "optical" else "alt")
                line_alt_sources[ht].add(tag)

    rec = pass1_cache.get(f"{page_id}::{getattr(line, 'id', '')}")
    teacher_agrees_with_current = False
    if rec:
        tea_raw = str(rec.get("tea_pred") or "").strip()
        if tea_raw and unicodedata.normalize("NFC", tea_raw) == norm_text:
            teacher_agrees_with_current = True
        for k, tag in (
            ("tea_pred", "teacher"),
            ("stu_pred", "student"),
            ("skep_pred", "skeptic"),
            ("cascade_pred", "cascade"),
        ):
            raw_alt = str(rec.get(k) or "").strip()
            if raw_alt:
                alt = unicodedata.normalize("NFC", raw_alt)
                if alt != norm_text:
                    if alt not in line_alts:
                        line_alts.append(alt)
                    line_alt_sources[alt].add(tag)

    for alt_line in line_alts:
        alt_toks = [tok for tok, _s, _e in tokenize_words(alt_line)]
        cur_tok_strs = [tok for tok, _s, _e in line_toks]
        if not cur_tok_strs or not alt_toks:
            continue
        srcs = line_alt_sources.get(alt_line, {"alt"})
        sm = difflib.SequenceMatcher(a=cur_tok_strs, b=alt_toks, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag != "replace":
                continue
            if (i2 - i1) == 1 and (j2 - j1) == 1:
                cw, aw = cur_tok_strs[i1], alt_toks[j1]
                if cw != aw and _is_visually_plausible_alt(cw, aw):
                    by_word[cw].add(aw)
                    cand_sources[(cw, aw)].update(srcs)
            else:
                for cw in cur_tok_strs[i1:i2]:
                    for aw in alt_toks[j1:j2]:
                        if cw != aw and _is_visually_plausible_alt(cw, aw):
                            by_word[cw].add(aw)
                            cand_sources[(cw, aw)].update(srcs)

    filtered = {w: alts for w, alts in by_word.items() if w in tok_set and alts}
    filtered_sources = {
        (w, a): srcs for (w, a), srcs in cand_sources.items() if w in filtered and a in filtered[w]
    }
    return filtered, line_alts, filtered_sources, teacher_agrees_with_current


def _collect_line_ocr_candidates(
    line: Any,
    page_id: str,
    pass1_cache: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, set[str]], list[str]]:
    """Collect known OCR alternative whole-word candidates per current word in ``line``."""
    filtered, line_alts, _srcs, _tea_ok = _collect_line_ocr_candidates_detailed(line, page_id, pass1_cache)
    return filtered, line_alts


def _is_clean_candidate(cand: str, anchor: str, book_cyr: bool) -> bool:
    if not cand or cand == anchor:
        return False
    if compute_structural_penalty(cand) > compute_structural_penalty(anchor):
        return False
    if script_homoglyph_penalty(cand, book_cyr) > script_homoglyph_penalty(anchor, book_cyr):
        return False
    if digit_letter_mix_penalty(cand, anchor) > 0.0:
        return False
    return True


def _local_window_score(
    lm: CharNgramLM | None,
    line_text: str,
    start: int,
    end: int,
    replacement: str,
    score_cache: dict[str, float],
) -> tuple[float, float]:
    if lm is None:
        return 0.0, 0.0
    left = line_text[max(0, start - 8) : start]
    right = line_text[end : min(len(line_text), end + 8)]
    s_before = left + line_text[start:end] + right
    s_after = left + replacement + right
    sb = score_cache.get(s_before)
    if sb is None:
        sb = float(lm.score_text(s_before))
        score_cache[s_before] = sb
    sa = score_cache.get(s_after)
    if sa is None:
        sa = float(lm.score_text(s_after))
        score_cache[s_after] = sa
    return sb, sa


def _summarize_attached_profile(raw: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not raw or not isinstance(raw, Mapping):
        return None
    return {
        "name": str(raw.get("name") or raw.get("source_book") or "Профиль"),
        "source_book": str(raw.get("source_book") or ""),
        "script_profile": str(raw.get("script_profile") or ""),
        "word_rules_count": len(raw.get("word_rules") or []),
        "char_confusions_count": len(raw.get("char_confusions") or []),
        "confirmed_words_count": len(raw.get("confirmed_words") or {}),
        "attached_at": str(raw.get("attached_at") or ""),
    }


def load_attached_typography_profile(project: TypolithProject) -> dict[str, Any] | None:
    """Load validated cross-book typography profile attached to ``project``, or None."""
    ppath = _font_profile_path(project)
    if not ppath.is_file():
        return None
    try:
        raw = json.loads(ppath.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(raw, dict):
        return None
    if raw.get("format") not in (None, "typolith_font_profile"):
        return None
    return raw


def _extract_local_book_signals(
    project: TypolithProject,
    *,
    pages: list[Any] | None = None,
    pass1_cache: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Extract raw whole-book correction signals purely from local project edits."""
    loaded_pages = list(pages) if pages is not None else [project.get_page(pid) for pid in project.manifest.pages]
    cache = dict(pass1_cache) if pass1_cache is not None else load_pass1_cache(project)
    journal_origins = get_latest_line_origins(project)
    keep_as_is = load_keep_as_is_signals(project)

    verified_lines = 0
    edited_lines = 0
    unchanged_counts: Counter[str] = Counter()
    repl_counts: Counter[tuple[str, str]] = Counter()
    examples_by_pair: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)

    verified_vocab: Counter[str] = Counter()
    user_confirmed_words: Counter[str] = Counter()
    book_vocab: Counter[str] = Counter()
    lm_texts: list[str] = []
    char_confusion_counts: Counter[tuple[str, str, bool]] = Counter()
    char_confusion_examples: dict[tuple[str, str, bool], list[dict[str, str]]] = defaultdict(list)
    nfd_kept_substrings: Counter[str] = Counter()

    lines_meta_for_script: list[dict[str, Any]] = []

    for page in loaded_pages:
        for reg in sorted(page.regions, key=lambda r: r.reading_order):
            for ln in sorted(reg.lines, key=lambda item: item.reading_order):
                if not ln.text or not ln.text.strip():
                    continue
                norm_cur = unicodedata.normalize("NFC", ln.text)
                lines_meta_for_script.append({"text": norm_cur, "conf": ln.conf})

                opt_text = _find_optical_baseline_text(ln)
                is_verified = ln.status == "verified"
                eff_origin = getattr(ln, "last_edit_origin", None) or journal_origins.get((page.id, ln.id))
                is_auto_origin = eff_origin in {"live", "canon", "lexicon", "quick"}
                is_edited = bool(opt_text is not None and norm_cur != opt_text and not is_auto_origin)
                if is_verified:
                    verified_lines += 1
                if is_edited:
                    edited_lines += 1

                cur_toks = [tok for tok, _s, _e in tokenize_words(norm_cur)]

                if is_verified or is_edited:
                    # Verified lines and active user-corrected lines anchor both confirmed words and live LM
                    lm_weight_rep = 2 if (is_verified and is_edited) else 1
                    if len(norm_cur.strip()) >= 6:
                        for _ in range(lm_weight_rep):
                            lm_texts.append(norm_cur.strip())
                    if is_verified:
                        for tok in cur_toks:
                            verified_vocab[tok] += 1
                            user_confirmed_words[tok] += 1
                            book_vocab[tok] += 2

                    if opt_text is not None:
                        opt_toks = [tok for tok, _s, _e in tokenize_words(opt_text)]
                        sm = difflib.SequenceMatcher(a=opt_toks, b=cur_toks, autojunk=False)
                        for tag, i1, i2, j1, j2 in sm.get_opcodes():
                            if tag == "equal":
                                for tok in opt_toks[i1:i2]:
                                    unchanged_counts[tok] += 1
                                    user_confirmed_words[tok] += 1
                                    nfd_tok = unicodedata.normalize("NFD", tok)
                                    for ch in nfd_tok:
                                        nfd_kept_substrings[ch] += 1
                            elif tag == "replace" and (i2 - i1) == (j2 - j1):
                                for src, dst in zip(opt_toks[i1:i2], cur_toks[j1:j2]):
                                    if src == dst or len(src) < 1 or len(dst) < 1:
                                        continue
                                    pair = (src, dst)
                                    repl_counts[pair] += 1
                                    user_confirmed_words[dst] += 1
                                    book_vocab[dst] += 2
                                    ex = examples_by_pair[pair]
                                    if len(ex) < 5:
                                        ex.append({"page_id": page.id, "line_id": ln.id})
                                    for s_sub, d_sub, is_comb in _extract_char_edits_nfd(src, dst):
                                        if not s_sub and not d_sub:
                                            continue
                                        ckey = (s_sub, d_sub, is_comb)
                                        char_confusion_counts[ckey] += 1
                                        cex = char_confusion_examples[ckey]
                                        if len(cex) < 4:
                                            cex.append({"src": src, "dst": dst})
                elif ln.status == "ok":
                    conf_val = float(ln.conf) if ln.conf is not None else 0.0
                    if conf_val >= 0.88:
                        for tok in cur_toks:
                            if len(tok) >= 2 and compute_structural_penalty(tok) <= 0.0:
                                book_vocab[tok] += 1
                        if conf_val >= 0.90 and len(norm_cur.strip()) >= 6:
                            lm_texts.append(norm_cur.strip())

    return {
        "pages": loaded_pages,
        "pass1_cache": cache,
        "verified_lines": verified_lines,
        "edited_lines": edited_lines,
        "unchanged_counts": unchanged_counts,
        "repl_counts": repl_counts,
        "examples_by_pair": examples_by_pair,
        "verified_vocab": verified_vocab,
        "keep_as_is": keep_as_is,
        "user_confirmed_words": user_confirmed_words,
        "book_vocab": book_vocab,
        "lm_texts": lm_texts,
        "char_confusion_counts": char_confusion_counts,
        "char_confusion_examples": char_confusion_examples,
        "nfd_kept_substrings": nfd_kept_substrings,
        "lines_meta_for_script": lines_meta_for_script,
    }


def _finalize_signals_from_raw(raw: dict[str, Any]) -> dict[str, Any]:
    unchanged_counts: Counter[str] = raw["unchanged_counts"]
    repl_counts: Counter[tuple[str, str]] = raw["repl_counts"]
    examples_by_pair: dict[tuple[str, str], list[dict[str, str]]] = raw["examples_by_pair"]
    verified_vocab: Counter[str] = raw.get("verified_vocab") or Counter()
    keep_as_is: dict[str, Any] = raw.get("keep_as_is") or {}
    dismissed_by_pair = keep_as_is.get("by_pair") or Counter()
    dismissed_by_orig = keep_as_is.get("by_original") or Counter()
    user_confirmed_words: Counter[str] = raw["user_confirmed_words"]
    book_vocab: Counter[str] = raw["book_vocab"]
    lm_texts: list[str] = raw["lm_texts"]
    char_confusion_counts: Counter[tuple[str, str, bool]] = raw["char_confusion_counts"]
    char_confusion_examples: dict[tuple[str, str, bool], list[dict[str, str]]] = raw["char_confusion_examples"]
    nfd_kept_substrings: Counter[str] = raw["nfd_kept_substrings"]

    repl_by_src: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for (src, dst), cnt in repl_counts.items():
        repl_by_src[src].append((dst, cnt))

    word_rules: list[dict[str, Any]] = []
    for src, cands in repl_by_src.items():
        cands.sort(key=lambda it: (-it[1], it[0]))
        best_dst, best_cnt = cands[0]
        total_repl = sum(c for _d, c in cands)
        kept = int(unchanged_counts.get(src, 0))
        dismissed_cnt = int(dismissed_by_pair.get((src, best_dst), 0))
        seen = kept + total_repl
        if seen <= 0:
            continue
        precision = best_cnt / float(seen)
        st = evaluate_word_rule_stats(best_cnt, kept, dismissed_cnt)
        word_rules.append(
            {
                "src": src,
                "dst": best_dst,
                "count": best_cnt,
                "unchanged_count": kept,
                "dismissed_count": dismissed_cnt,
                "precision": round(precision, 4),
                "wilson_lb": st["wilson_lb"],
                "beta_lb": st["beta_lb"],
                "is_strong": st["is_strong"],
                "examples": examples_by_pair[(src, best_dst)],
            }
        )
    word_rules.sort(key=lambda r: (-r["count"], -r["wilson_lb"], -r["precision"], r["src"]))

    user_rejected_words = compute_rejected_words(
        word_rules,
        verified_vocab=verified_vocab,
        dismissed_by_src=dismissed_by_orig,
    )

    char_confusions: list[dict[str, Any]] = []
    for (s_sub, d_sub, is_comb), cnt in char_confusion_counts.most_common():
        if not is_comb and (not s_sub or not d_sub):
            continue
        if cnt < 2:
            continue
        kept_ch = int(nfd_kept_substrings.get(s_sub, 0)) if len(s_sub) == 1 else 0
        is_known_pair = (
            len(s_sub) == 1
            and len(d_sub) == 1
            and (s_sub.lower(), d_sub.lower()) in _OCR_CONFUSION_SET
        )
        rel_conf = min(0.96, 0.65 + 0.08 * min(4, cnt) + (0.06 if is_known_pair else 0.0))
        char_confusions.append(
            {
                "src": s_sub,
                "dst": d_sub,
                "is_combining": bool(is_comb),
                "count": int(cnt),
                "kept_count": kept_ch,
                "confidence": round(rel_conf, 3),
                "examples": char_confusion_examples[(s_sub, d_sub, is_comb)],
            }
        )
        if len(char_confusions) >= 48:
            break

    live_lm: CharNgramLM | None = None
    if len(lm_texts) >= 6:
        min_c = 1 if len(lm_texts) < 60 else 2
        live_lm = CharNgramLM.train_from_texts(
            lm_texts,
            order=5,
            min_count=min_c,
            backoff_alpha=0.4,
            normalize_unicode="NFC",
        )

    book_cyr = detect_book_cyrillic_dominant(raw["lines_meta_for_script"])
    return {
        "pages": raw["pages"],
        "pass1_cache": raw["pass1_cache"],
        "verified_lines": raw["verified_lines"],
        "edited_lines": raw["edited_lines"],
        "word_rules": word_rules,
        "char_confusions": char_confusions,
        "verified_vocab": verified_vocab,
        "keep_as_is": keep_as_is,
        "user_confirmed_words": user_confirmed_words,
        "book_vocab": book_vocab,
        "user_rejected_words": user_rejected_words,
        "live_lm": live_lm,
        "book_cyrillic_dominant": book_cyr,
        "attached_profile": raw.get("attached_profile"),
    }


def extract_book_correction_signals(
    project: TypolithProject,
    *,
    pages: list[Any] | None = None,
    pass1_cache: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Extract whole-book word rules, font character confusions, vocabulary, live LM, and attached profile."""
    raw = _extract_local_book_signals(project, pages=pages, pass1_cache=pass1_cache)
    attached = load_attached_typography_profile(project)
    raw["attached_profile"] = _summarize_attached_profile(attached)

    imported_rejected: list[str] = []
    if attached is not None:
        unchanged_counts: Counter[str] = raw["unchanged_counts"]
        repl_counts: Counter[tuple[str, str]] = raw["repl_counts"]
        user_confirmed_words: Counter[str] = raw["user_confirmed_words"]
        book_vocab: Counter[str] = raw["book_vocab"]
        char_confusion_counts: Counter[tuple[str, str, bool]] = raw["char_confusion_counts"]
        char_confusion_examples = raw["char_confusion_examples"]
        examples_by_pair = raw["examples_by_pair"]

        for r in attached.get("word_rules") or []:
            if not isinstance(r, Mapping):
                continue
            src = unicodedata.normalize("NFC", str(r.get("src") or "").strip())
            dst = unicodedata.normalize("NFC", str(r.get("dst") or "").strip())
            cnt = int(r.get("count") or 0)
            prec = float(r.get("precision") or 0.0)
            if not src or not dst or src == dst or prec < 0.90 or cnt < 2:
                continue
            # Local unchanged evidence in current book vetoes cross-book word rules
            if unchanged_counts.get(src, 0) > 0:
                continue
            repl_counts[(src, dst)] += min(2, cnt)
            if not examples_by_pair[(src, dst)]:
                examples_by_pair[(src, dst)].append({"page_id": "profile", "line_id": str(attached.get("name") or "imported")})

        for c in attached.get("char_confusions") or []:
            if not isinstance(c, Mapping):
                continue
            s_sub = str(c.get("src") or "")
            d_sub = str(c.get("dst") or "")
            is_comb = bool(c.get("is_combining"))
            cnt = int(c.get("count") or 0)
            if not is_comb and (not s_sub or not d_sub):
                continue
            if (not s_sub and not d_sub) or cnt < 3:
                continue
            ckey = (s_sub, d_sub, is_comb)
            char_confusion_counts[ckey] += min(3, cnt)
            if not char_confusion_examples[ckey] and isinstance(c.get("examples"), list):
                char_confusion_examples[ckey].extend(
                    {"src": str(ex.get("src") or ""), "dst": str(ex.get("dst") or "")}
                    for ex in c["examples"][:2]
                    if isinstance(ex, Mapping)
                )

        confirmed_map = attached.get("confirmed_words")
        if isinstance(confirmed_map, Mapping):
            for word, w_cnt in confirmed_map.items():
                nw = unicodedata.normalize("NFC", str(word or "").strip())
                if not nw:
                    continue
                book_vocab[nw] += 1

        for rw in attached.get("rejected_words") or []:
            nrw = unicodedata.normalize("NFC", str(rw or "").strip())
            if nrw and unchanged_counts.get(nrw, 0) == 0:
                imported_rejected.append(nrw)

    sig = _finalize_signals_from_raw(raw)
    if imported_rejected:
        sig["user_rejected_words"].update(imported_rejected)
    return sig


def export_typography_profile(
    project: TypolithProject,
    *,
    name: str | None = None,
) -> dict[str, Any]:
    """Export transferable book font confusions, word rules, and confirmed vocabulary."""
    raw = _extract_local_book_signals(project)
    sig = _finalize_signals_from_raw(raw)
    word_rules = [
        {
            "src": r["src"],
            "dst": r["dst"],
            "count": int(r["count"]),
            "precision": float(r["precision"]),
        }
        for r in sig["word_rules"]
        if r["precision"] >= 0.85 and r["count"] >= 1
    ][:500]
    char_confusions = [
        {
            "src": c["src"],
            "dst": c["dst"],
            "is_combining": bool(c["is_combining"]),
            "count": int(c["count"]),
            "confidence": float(c["confidence"]),
            "examples": list(c.get("examples") or [])[:2],
        }
        for c in sig["char_confusions"][:48]
    ]
    confirmed_words = {
        word: int(cnt)
        for word, cnt in sig["user_confirmed_words"].most_common(1500)
        if word and cnt >= 1
    }
    rejected_words = sorted(sig["user_rejected_words"])[:500]
    profile_name = (name or "").strip() or project.manifest.name
    return {
        "version": 1,
        "format": "typolith_font_profile",
        "name": profile_name,
        "source_book": project.manifest.name,
        "script_profile": project.manifest.script_profile,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "verified_lines": int(sig["verified_lines"]),
        "edited_lines": int(sig["edited_lines"]),
        "word_rules": word_rules,
        "char_confusions": char_confusions,
        "confirmed_words": confirmed_words,
        "rejected_words": rejected_words,
    }


def attach_typography_profile(
    project: TypolithProject,
    profile_data: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate and attach a transferable typography profile to ``project``."""
    if not isinstance(profile_data, Mapping):
        raise ValueError("Typography profile must be a JSON object")
    if profile_data.get("format") not in (None, "typolith_font_profile"):
        raise ValueError("Unsupported typography profile format")

    word_rules: list[dict[str, Any]] = []
    for item in profile_data.get("word_rules") or []:
        if not isinstance(item, Mapping):
            continue
        src = unicodedata.normalize("NFC", str(item.get("src") or "").strip())
        dst = unicodedata.normalize("NFC", str(item.get("dst") or "").strip())
        if not src or not dst or src == dst:
            continue
        word_rules.append(
            {
                "src": src,
                "dst": dst,
                "count": max(1, int(item.get("count") or 1)),
                "precision": float(item.get("precision") or 1.0),
            }
        )
        if len(word_rules) >= 500:
            break

    char_confusions: list[dict[str, Any]] = []
    for item in profile_data.get("char_confusions") or []:
        if not isinstance(item, Mapping):
            continue
        src_s = str(item.get("src") or "")
        dst_s = str(item.get("dst") or "")
        is_comb = bool(item.get("is_combining"))
        if not src_s and not dst_s:
            continue
        if not is_comb and (not src_s or not dst_s):
            continue
        char_confusions.append(
            {
                "src": src_s,
                "dst": dst_s,
                "is_combining": is_comb,
                "count": max(1, int(item.get("count") or 1)),
                "confidence": float(item.get("confidence") or 0.8),
                "examples": list(item.get("examples") or [])[:2],
            }
        )
        if len(char_confusions) >= 48:
            break

    raw_confirmed = profile_data.get("confirmed_words") or {}
    if not isinstance(raw_confirmed, Mapping):
        raise ValueError("confirmed_words must be a mapping")
    confirmed_words: dict[str, int] = {}
    for w, c in raw_confirmed.items():
        nw = unicodedata.normalize("NFC", str(w or "").strip())
        if nw:
            confirmed_words[nw] = max(1, int(c or 1))
        if len(confirmed_words) >= 1500:
            break

    rejected_words = [
        unicodedata.normalize("NFC", str(w or "").strip())
        for w in (profile_data.get("rejected_words") or [])
        if str(w or "").strip()
    ][:500]

    if not word_rules and not char_confusions and not confirmed_words:
        raise ValueError("Typography profile contains no usable rules or vocabulary")

    payload = {
        "version": 1,
        "format": "typolith_font_profile",
        "name": str(profile_data.get("name") or profile_data.get("source_book") or "Профиль").strip(),
        "source_book": str(profile_data.get("source_book") or "").strip(),
        "script_profile": str(profile_data.get("script_profile") or "").strip(),
        "created_at": str(profile_data.get("created_at") or ""),
        "attached_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "word_rules": word_rules,
        "char_confusions": char_confusions,
        "confirmed_words": confirmed_words,
        "rejected_words": rejected_words,
    }
    _atomic_write_json(_font_profile_path(project), payload)
    return {
        "attached_profile": _summarize_attached_profile(payload),
    }


def clear_typography_profile(project: TypolithProject) -> dict[str, Any]:
    """Detach any persisted cross-book typography profile from ``project``."""
    ppath = _font_profile_path(project)
    if ppath.is_file():
        ppath.unlink()
    return {"attached_profile": None}


def _generate_confusion_candidates(
    word: str,
    char_confusions: list[dict[str, Any]],
    confirmed: Counter[str],
    book_vocab: Counter[str],
) -> list[tuple[str, dict[str, Any]]]:
    """Apply 1 learned font character confusion in NFD and check against book vocabulary."""
    nfc_word = unicodedata.normalize("NFC", word)
    cur_voc = book_vocab.get(nfc_word, 0)
    base_len = len(_base_letters(nfc_word))
    w_nfd = unicodedata.normalize("NFD", nfc_word)
    seen: set[str] = {nfc_word}
    out: list[tuple[str, dict[str, Any]]] = []

    def _vocab_ok(cand: str, is_comb: bool) -> bool:
        c_conf = confirmed.get(cand, 0)
        c_voc = book_vocab.get(cand, 0)
        if is_comb:
            return c_conf >= 2 or (c_voc >= 8 and cur_voc <= 1)
        return c_conf >= 1 or (c_voc >= 5 and c_voc >= 3 * max(1, cur_voc))

    for conf in char_confusions:
        if int(conf.get("count", 0)) < 2:
            continue
        src_s = str(conf["src"])
        dst_s = str(conf["dst"])
        is_comb = bool(conf.get("is_combining"))
        if not is_comb and (not src_s or not dst_s):
            continue
        if {src_s, dst_s} == {"\u0301", "\u0300"}:
            continue
        if not is_comb and base_len < 3:
            continue

        if not src_s:
            for idx in range(1, len(w_nfd) + 1):
                cand = unicodedata.normalize("NFC", w_nfd[:idx] + dst_s + w_nfd[idx:])
                if (
                    cand not in seen
                    and _preserves_case(nfc_word, cand)
                    and not _drops_titlo(nfc_word, cand)
                    and not _is_pure_acute_grave_swap(nfc_word, cand)
                    and _vocab_ok(cand, is_comb)
                ):
                    seen.add(cand)
                    out.append((cand, conf))
            continue

        start_pos = 0
        while True:
            pos = w_nfd.find(src_s, start_pos)
            if pos < 0:
                break
            if not is_comb and _is_final_base_vowel_swap(w_nfd, pos, src_s, dst_s):
                start_pos = pos + 1
                continue
            cand = unicodedata.normalize("NFC", w_nfd[:pos] + dst_s + w_nfd[pos + len(src_s) :])
            if (
                cand not in seen
                and _preserves_case(nfc_word, cand)
                and not _drops_titlo(nfc_word, cand)
                and not _is_pure_acute_grave_swap(nfc_word, cand)
                and _vocab_ok(cand, is_comb)
            ):
                seen.add(cand)
                out.append((cand, conf))
            start_pos = pos + 1
    return out


def _line_has_overlapping_review_span(line: Any, start: int, end: int) -> bool:
    for sp in getattr(line, "review_spans", ()) or ():
        s0 = int(sp.offset)
        e0 = s0 + int(sp.length)
        if s0 < end and e0 > start:
            return True
    return False


def preview_live_book_recalc(
    project: TypolithProject,
    *,
    min_confidence: float = 0.72,
    max_proposals: int = 400,
    include_tiers: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Re-evaluate unverified lines in memory using accumulated user edits and cached candidates."""
    t0 = time.perf_counter()
    sig = extract_book_correction_signals(project)
    pages = sig["pages"]
    cache = sig["pass1_cache"]
    word_rules: list[dict[str, Any]] = sig["word_rules"]
    char_confusions: list[dict[str, Any]] = sig["char_confusions"]
    confirmed: Counter[str] = sig["user_confirmed_words"]
    verified_vocab: Counter[str] = sig.get("verified_vocab") or Counter()
    keep_as_is: dict[str, Any] = sig.get("keep_as_is") or {}
    dismissed_keys: set[tuple[str, str, str, str]] = keep_as_is.get("dismissed_keys") or set()
    book_vocab: Counter[str] = sig["book_vocab"]
    rejected: set[str] = sig["user_rejected_words"]
    live_lm: CharNgramLM | None = sig["live_lm"]
    book_cyr: bool = bool(sig["book_cyrillic_dominant"])

    allowed_tiers = set(include_tiers) if include_tiers is not None else set(VALID_RECALC_TIERS)
    strong_word_rules = {
        r["src"]: r
        for r in word_rules
        if (
            bool(r.get("is_strong"))
            or (
                r["count"] >= 2
                and r["unchanged_count"] == 0
                and r.get("dismissed_count", 0) == 0
                and float(r.get("beta_lb", 0.0)) >= 0.40
                and r["precision"] >= 0.85
            )
        )
    }
    single_word_rules = {
        r["src"]: r
        for r in word_rules
        if r["count"] == 1 and r["unchanged_count"] == 0 and r.get("dismissed_count", 0) == 0
    }
    confusion_pair_map: dict[tuple[str, str], dict[str, Any]] = {
        (c["src"], c["dst"]): c for c in char_confusions
    }

    lm_cache: dict[str, float] = {}
    proposals: list[dict[str, Any]] = []

    for page in pages:
        for reg in sorted(page.regions, key=lambda r: r.reading_order):
            for ln in sorted(reg.lines, key=lambda item: item.reading_order):
                if ln.status == "verified" or not ln.text:
                    continue
                norm_text = unicodedata.normalize("NFC", ln.text)
                toks = tokenize_words(norm_text)
                if not toks:
                    continue
                word_alts, _line_alts, cand_sources, teacher_agrees_with_current = (
                    _collect_line_ocr_candidates_detailed(ln, page.id, cache)
                )
                line_flagged = ln.status in ("disagree", "low_conf")

                for tok, start, end in toks:
                    if len(tok) < 2 and tok not in strong_word_rules:
                        continue
                    in_span = _line_has_overlapping_review_span(ln, start, end)
                    tok_alts = word_alts.get(tok, set())
                    best_prop: dict[str, Any] | None = None

                    # Tier 1: Direct learned word replacement rule
                    if "user_word_rule" in allowed_tiers:
                        rule = strong_word_rules.get(tok)
                        weak_supported = (
                            single_word_rules.get(tok)
                            if (single_word_rules.get(tok) and single_word_rules[tok]["dst"] in tok_alts)
                            else None
                        )
                        chosen_rule = rule or weak_supported
                        if chosen_rule is not None:
                            repl = str(chosen_rule["dst"])
                            if _is_clean_candidate(repl, tok, book_cyr):
                                w_lb = float(chosen_rule.get("wilson_lb", 0.0))
                                conf_score = min(
                                    0.98,
                                    0.76
                                    + 0.22 * w_lb
                                    + (0.04 if repl in tok_alts else 0.0),
                                )
                                best_prop = {
                                    "tier": "user_word_rule",
                                    "replacement": repl,
                                    "reason_code": "user_rule_in_candidates" if repl in tok_alts else "user_word_rule",
                                    "reason_detail": f"Правка подтверждена {chosen_rule['count']}× (точность {round(float(chosen_rule['precision']) * 100)}%)",
                                    "confidence": round(conf_score, 3),
                                    "score_gain": round(1.5 + 0.5 * min(4, int(chosen_rule["count"])), 3),
                                }

                    # Tier 2: Lattice / Pass-1 candidate rescoring under live signals
                    if best_prop is None and "lattice_rescore" in allowed_tiers and tok_alts:
                        cur_conf = confirmed.get(tok, 0)
                        cur_voc = book_vocab.get(tok, 0)
                        best_alt_sc = 0.0
                        best_alt_cand: str | None = None
                        best_alt_meta: dict[str, Any] | None = None
                        for cand in sorted(tok_alts):
                            if not _is_clean_candidate(cand, tok, book_cyr):
                                continue
                            if (
                                not _preserves_case(tok, cand)
                                or _drops_titlo(tok, cand)
                                or _is_pure_acute_grave_swap(tok, cand)
                            ):
                                continue
                            srcs = cand_sources.get((tok, cand), set())
                            strong_source = bool(srcs & {"review_span", "teacher", "vlm"})
                            cand_conf = confirmed.get(cand, 0)
                            cand_voc = book_vocab.get(cand, 0)
                            if cand_conf == 0 and cand_voc < 2:
                                continue
                            sb, sa = _local_window_score(live_lm, norm_text, start, end, cand, lm_cache)
                            lm_delta = max(-1.5, min(2.0, 0.25 * (sa - sb)))
                            vocab_delta = 0.38 * (math.log1p(cand_voc) - math.log1p(cur_voc))
                            conf_bonus = 0.75 if (cand_conf >= 1 and cur_conf == 0) else 0.0
                            rej_bonus = 0.65 if tok in rejected else 0.0
                            char_ops = _extract_char_edits_nfd(tok, cand)
                            matched_confs = [
                                confusion_pair_map[(s_s, d_s)]
                                for s_s, d_s, _ in char_ops
                                if (s_s, d_s) in confusion_pair_map
                            ]
                            if (
                                teacher_agrees_with_current
                                and not strong_source
                                and tok not in rejected
                                and not (cand_conf >= 1 and cur_conf == 0 and cand_voc >= 3 and cur_voc == 0)
                            ):
                                continue
                            conf_char_bonus = 0.45 * min(2, len(matched_confs))
                            defect_fix = 0.85 * max(
                                0.0,
                                (compute_structural_penalty(tok) - compute_structural_penalty(cand))
                                + (script_homoglyph_penalty(tok, book_cyr) - script_homoglyph_penalty(cand, book_cyr)),
                            )
                            total_sc = lm_delta + vocab_delta + conf_bonus + rej_bonus + conf_char_bonus + defect_fix
                            strong_backing = (
                                (cand_conf >= 1 and cur_conf == 0)
                                or (cand_voc >= 3 and cur_voc <= 1)
                                or matched_confs
                                or tok in rejected
                            )
                            if not (line_flagged or in_span or (cand_conf >= 1 and cand_voc >= 3)):
                                continue
                            if total_sc >= 0.65 and strong_backing and total_sc > best_alt_sc:
                                best_alt_sc = total_sc
                                best_alt_cand = cand
                                best_alt_meta = {
                                    "cand_conf": cand_conf,
                                    "cand_voc": cand_voc,
                                    "matched_confs": matched_confs,
                                    "lm_delta": round(lm_delta, 3),
                                }

                        if best_alt_cand is not None and best_alt_meta is not None:
                            conf_v = min(0.95, 0.74 + 0.08 * min(2.5, best_alt_sc))
                            if best_alt_meta["matched_confs"]:
                                c0 = best_alt_meta["matched_confs"][0]
                                detail = f"Вариант распознавания + ошибка шрифта {c0['src']}→{c0['dst']} ({c0['count']}×)"
                                rcode = "lattice_plus_font_confusion"
                            elif best_alt_meta["cand_conf"] >= 1:
                                detail = f"Вариант распознавания подтверждён вами в книге ({best_alt_meta['cand_conf']}×)"
                                rcode = "lattice_plus_user_vocab"
                            else:
                                detail = f"Вариант распознавания поддержан словарём книги ({best_alt_meta['cand_voc']}×)"
                                rcode = "lattice_plus_book_vocab"
                            best_prop = {
                                "tier": "lattice_rescore",
                                "replacement": best_alt_cand,
                                "reason_code": rcode,
                                "reason_detail": detail,
                                "confidence": round(conf_v, 3),
                                "score_gain": round(best_alt_sc, 3),
                            }

                    # Tier 3: Learned systematic font character confusion backed by confirmed/frequent book lexicon
                    if (
                        best_prop is None
                        and "font_confusion_lexicon" in allowed_tiers
                        and char_confusions
                        and len(tok) >= 3
                        and confirmed.get(tok, 0) == 0
                        and book_vocab.get(tok, 0) <= 2
                    ):
                        cands = _generate_confusion_candidates(tok, char_confusions, confirmed, book_vocab)
                        best_fc_sc = 0.0
                        best_fc_cand: str | None = None
                        best_fc_conf: dict[str, Any] | None = None
                        for cand, cmeta in cands:
                            if not _is_clean_candidate(cand, tok, book_cyr):
                                continue
                            cand_conf = confirmed.get(cand, 0)
                            cand_voc = book_vocab.get(cand, 0)
                            sb, sa = _local_window_score(live_lm, norm_text, start, end, cand, lm_cache)
                            lm_delta = 0.25 * (sa - sb)
                            same_skel = bool(word_skeleton(tok) and word_skeleton(tok) == word_skeleton(cand))
                            if lm_delta < -0.15 and not same_skel:
                                continue
                            gain = (
                                0.55 * min(2, int(cmeta["count"]))
                                + 0.45 * math.log1p(cand_voc)
                                + (0.65 if cand_conf >= 1 else 0.0)
                                + max(0.0, lm_delta)
                            )
                            if gain > best_fc_sc:
                                best_fc_sc = gain
                                best_fc_cand = cand
                                best_fc_conf = cmeta

                        if best_fc_cand is not None and best_fc_conf is not None and best_fc_sc >= 1.15:
                            conf_v = min(0.92, 0.70 + 0.07 * min(3.0, best_fc_sc))
                            best_prop = {
                                "tier": "font_confusion_lexicon",
                                "replacement": best_fc_cand,
                                "reason_code": "font_confusion_lexicon",
                                "reason_detail": (
                                    f"Системная ошибка шрифта {best_fc_conf['src']}→{best_fc_conf['dst']} "
                                    f"({best_fc_conf['count']}×); «{best_fc_cand}» есть в книге ({book_vocab.get(best_fc_cand, 0)}×)"
                                ),
                                "confidence": round(conf_v, 3),
                                "score_gain": round(best_fc_sc, 3),
                            }

                    if best_prop is None or float(best_prop["confidence"]) < float(min_confidence):
                        continue

                    repl = str(best_prop["replacement"])
                    if (page.id, ln.id, tok, repl) in dismissed_keys:
                        continue
                    blocked, _guard_reason = check_homograph_guard(
                        tok,
                        repl,
                        verified_vocab=verified_vocab,
                        context_verified=False,
                    )
                    if blocked:
                        continue
                    line_after = unicodedata.normalize("NFC", norm_text[:start] + repl + norm_text[end:])
                    if line_after == norm_text:
                        continue
                    box = estimate_word_crop_box(
                        ln, start, end, page_width=page.width, page_height=page.height
                    )
                    q_pid = quote(page.id, safe="")
                    q_lid = quote(ln.id, safe="")
                    prop_id = make_proposal_id(page.id, ln.id, start, end, tok, repl, norm_text)
                    proposals.append(
                        {
                            "proposal_id": prop_id,
                            "page_id": page.id,
                            "page_index": page.index,
                            "line_id": ln.id,
                            "start": start,
                            "end": end,
                            "original": tok,
                            "replacement": repl,
                            "line_before": norm_text,
                            "line_after": line_after,
                            "tier": best_prop["tier"],
                            "reason_code": best_prop["reason_code"],
                            "reason_detail": best_prop["reason_detail"],
                            "confidence": best_prop["confidence"],
                            "score_gain": best_prop["score_gain"],
                            "in_review_span": in_span,
                            "line_status": ln.status,
                            "crop_box": list(box) if box is not None else None,
                            "word_crop_url": f"/api/pages/{q_pid}/lines/{q_lid}/word-crop?start={start}&end={end}",
                            "line_crop_url": f"/api/pages/{q_pid}/lines/{q_lid}/crop",
                        }
                    )

    tier_rank = {t: i for i, t in enumerate(VALID_RECALC_TIERS)}
    proposals.sort(
        key=lambda p: (
            tier_rank.get(p["tier"], 9),
            -float(p["confidence"]),
            -float(p["score_gain"]),
            int(p["page_index"]),
            p["line_id"],
            int(p["start"]),
        )
    )
    cap = max(1, int(max_proposals))
    shown = proposals[:cap]
    by_tier = {t: sum(1 for p in proposals if p["tier"] == t) for t in VALID_RECALC_TIERS}
    affected_pages = len({p["page_id"] for p in proposals})
    affected_lines = len({(p["page_id"], p["line_id"]) for p in proposals})
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "elapsed_ms": elapsed_ms,
        "summary": {
            "verified_lines": sig["verified_lines"],
            "edited_lines": sig["edited_lines"],
            "word_rules_count": len(word_rules),
            "char_confusions_count": len(char_confusions),
            "pass1_cache_lines": len(cache),
            "proposals_count": len(proposals),
            "affected_pages": affected_pages,
            "affected_lines": affected_lines,
            "undo_available": _has_undo_available(project),
            "attached_profile": sig.get("attached_profile"),
            "by_tier": by_tier,
        },
        "word_rules": word_rules[:30],
        "char_confusions": char_confusions[:20],
        "truncated_proposals": max(0, len(proposals) - len(shown)),
        "page_fingerprints": capture_page_fingerprints(
            project, sorted({str(p["page_id"]) for p in shown})
        ),
        "proposals": shown,
    }


def get_live_intelligence_status(
    project: TypolithProject,
    *,
    min_confidence: float = 0.72,
) -> dict[str, Any]:
    """Return compact Live Book Intelligence status and proposal count."""
    preview = preview_live_book_recalc(
        project,
        min_confidence=min_confidence,
        max_proposals=20,
    )
    return {
        "elapsed_ms": preview["elapsed_ms"],
        **preview["summary"],
        "top_word_rules": preview["word_rules"][:6],
        "top_char_confusions": preview["char_confusions"][:8],
    }


def write_live_undo_snapshot(
    project: TypolithProject,
    entries: list[dict[str, Any]],
    *,
    source: str = "live_recalc",
) -> None:
    """Persist atomic undo snapshot for touched lines before a bulk live edit."""
    payload = {
        "version": 1,
        "source": source,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "lines": entries,
    }
    _atomic_write_json(_undo_path(project), payload)


def snapshot_line_for_undo(page_id: str, ln: Any) -> dict[str, Any]:
    """Capture serializable pre-edit line state for exact 1-click rollback."""
    return {
        "page_id": page_id,
        "line_id": ln.id,
        "text": ln.text,
        "status": ln.status,
        "conf": ln.conf,
        "styles": [s.model_dump() for s in ln.styles],
        "review_spans": [r.model_dump() for r in ln.review_spans],
        "lexical_edits": [le.model_dump() for le in ln.lexical_edits],
        "hypotheses": [h.model_dump() for h in ln.hypotheses],
    }


def apply_live_book_recalc(
    project: TypolithProject,
    *,
    proposal_ids: list[str] | None = None,
    min_confidence: float = 0.72,
    normalize_utn41_flag: bool = True,
    expected_fingerprints: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Apply selected live recalculation proposals atomically with multi-level journal rollback."""
    from typolith.storage.project import _shift_spans_after_replace

    t0 = time.perf_counter()
    with project._lock:
        if expected_fingerprints is not None:
            stale = find_stale_pages(project, expected_fingerprints)
            if stale:
                raise ValueError(f"stale_pages: {', '.join(stale)}")

        preview = preview_live_book_recalc(
            project,
            min_confidence=min_confidence,
            max_proposals=2000,
        )
        all_props = preview["proposals"]
        if proposal_ids is not None:
            wanted = set(proposal_ids)
            chosen = [p for p in all_props if p["proposal_id"] in wanted]
        else:
            chosen = [p for p in all_props if float(p["confidence"]) >= float(min_confidence)]

        if not chosen:
            return {
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "op_id": None,
                "applied_proposals": 0,
                "pages_changed": 0,
                "lines_changed": 0,
                "skipped_verified": 0,
                "undo_available": _has_undo_available(project),
                "stats": project.index.get_stats(),
            }

        by_page_line: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
        for p in chosen:
            by_page_line[str(p["page_id"])][str(p["line_id"])].append(p)

        journal_entries: list[dict[str, Any]] = []
        dirty_pages: list[Any] = []
        lines_changed = 0
        applied_proposals = 0
        skipped_verified = 0

        for pid, line_map in by_page_line.items():
            page = project.get_page(pid)
            page_dirty = False
            for reg in page.regions:
                for ln in reg.lines:
                    props = line_map.get(ln.id)
                    if not props:
                        continue
                    if ln.status == "verified":
                        skipped_verified += len(props)
                        continue
                    norm_text = unicodedata.normalize("NFC", ln.text or "")
                    # Sort descending by start and filter overlapping edits
                    props_desc = sorted(props, key=lambda item: (int(item["start"]), int(item["end"])), reverse=True)
                    non_overlapping: list[dict[str, Any]] = []
                    last_start = len(norm_text) + 1
                    for item in props_desc:
                        s_off = int(item["start"])
                        e_off = int(item["end"])
                        if e_off > last_start or s_off < 0 or e_off > len(norm_text):
                            continue
                        if norm_text[s_off:e_off] != str(item["original"]):
                            continue
                        non_overlapping.append(item)
                        last_start = s_off

                    if not non_overlapping:
                        continue

                    buf = norm_text
                    cur_styles = list(ln.styles)
                    cur_reviews = list(ln.review_spans)
                    new_edits: list[LexicalEdit] = list(ln.lexical_edits)
                    for item in non_overlapping:
                        s_off = int(item["start"])
                        e_off = int(item["end"])
                        raw_repl = str(item["replacement"])
                        repl = (
                            normalize_utn41(raw_repl, compose_nfc=True)
                            if normalize_utn41_flag
                            else unicodedata.normalize("NFC", raw_repl)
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
                        new_edits.append(
                            LexicalEdit(
                                offset=s_off,
                                length=max(1, len(repl)),
                                original=str(item["original"]),
                                replacement=repl,
                                source="doc_prior",
                                visual_delta=float(item.get("score_gain", 0.0)),
                                score_gain=float(item.get("score_gain", 0.0)),
                            )
                        )
                        applied_proposals += 1

                    after_text = unicodedata.normalize("NFC", buf)
                    journal_entries.append(snapshot_line_full(page.id, ln, after_text=after_text))
                    if ln.baseline_ocr is None:
                        ln.baseline_ocr = _find_optical_baseline_text(ln) or norm_text
                    ln.text = after_text
                    ln.last_edit_origin = "live"
                    ln.styles = cur_styles
                    ln.review_spans = cur_reviews
                    ln.lexical_edits = new_edits
                    page_dirty = True
                    lines_changed += 1

            if page_dirty:
                dirty_pages.append(page)

        op_id: str | None = None
        if journal_entries:
            op_id = begin_journal_op(
                project,
                origin="live",
                entries=journal_entries,
                label="live_recalc",
            )
            for page in dirty_pages:
                project.save_page(page)

        return {
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "op_id": op_id,
            "applied_proposals": applied_proposals,
            "pages_changed": len(dirty_pages),
            "lines_changed": lines_changed,
            "skipped_verified": skipped_verified,
            "undo_available": _has_undo_available(project),
            "stats": project.index.get_stats(),
        }


def rollback_live_book_recalc(
    project: TypolithProject,
    *,
    op_id: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Restore pre-edit line snapshots via multi-level edit journal or legacy undo file."""
    active_ops = [
        op
        for op in list_journal_ops(project, limit=50, include_rolled_back=False)
        if op.get("origin") != "user"
    ]
    if op_id is not None or active_ops:
        res = rollback_journal_op(project, op_id=op_id, force=force)
        undo_avail = bool(res["undo_available"]) or _undo_path(project).is_file()
        return {
            "op_id": res["op_id"],
            "origin": res["origin"],
            "pages_restored": len(res["pages_restored"]),
            "restored_page_ids": res["pages_restored"],
            "lines_restored": res["lines_restored"],
            "skipped_modified": res["skipped_modified"],
            "undo_available": undo_avail,
            "stats": res["stats"],
        }

    with project._lock:
        upath = _undo_path(project)
        if not upath.is_file():
            raise FileNotFoundError("No live recalculation snapshot available to roll back")
        raw = json.loads(upath.read_text(encoding="utf-8"))
        entries = raw.get("lines") or []
        by_page: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for ent in entries:
            by_page[str(ent["page_id"])][str(ent["line_id"])] = ent

        pages_restored = 0
        lines_restored = 0
        for pid, line_map in by_page.items():
            if pid not in set(project.manifest.pages):
                continue
            page = project.get_page(pid)
            dirty = False
            for reg in page.regions:
                for ln in reg.lines:
                    snap = line_map.get(ln.id)
                    if snap is None:
                        continue
                    ln.text = unicodedata.normalize("NFC", str(snap.get("text") or ""))
                    ln.status = snap.get("status", ln.status)
                    ln.conf = snap.get("conf", ln.conf)
                    ln.styles = [ColorSpan.model_validate(s) for s in (snap.get("styles") or [])]
                    ln.review_spans = [ReviewSpan.model_validate(r) for r in (snap.get("review_spans") or [])]
                    ln.lexical_edits = [LexicalEdit.model_validate(le) for le in (snap.get("lexical_edits") or [])]
                    ln.hypotheses = [Hypothesis.model_validate(h) for h in (snap.get("hypotheses") or [])]
                    dirty = True
                    lines_restored += 1
            if dirty:
                project.save_page(page)
                pages_restored += 1

        if upath.is_file():
            upath.unlink()

        return {
            "pages_restored": pages_restored,
            "lines_restored": lines_restored,
            "skipped_modified": [],
            "undo_available": False,
            "stats": project.index.get_stats(),
        }


def find_book_anomalies(
    project: TypolithProject,
    *,
    limit: int = 100,
) -> dict[str, Any]:
    """Find likely single-occurrence / rare typos across the whole volume enriched with learned confusions."""
    t0 = time.perf_counter()
    sig = extract_book_correction_signals(project)
    char_confusions: list[dict[str, Any]] = sig["char_confusions"]
    confirmed: Counter[str] = sig["user_confirmed_words"]
    page_sizes = {pid: (0, 0) for pid in project.manifest.pages}
    page_lines_by_key: dict[tuple[str, str], Any] = {}
    for pg in sig["pages"]:
        page_sizes[pg.id] = (pg.width, pg.height)
        for reg in pg.regions:
            for ln in reg.lines:
                page_lines_by_key[(pg.id, ln.id)] = ln

    typo_res = analyze_word_clusters(
        project,
        filter_mode="typos",
        limit=max(250, int(limit) * 3),
        offset=0,
        max_occurrences=12,
    )
    enriched: list[dict[str, Any]] = []
    for cl in typo_res.get("clusters", []):
        word = str(cl["word"])
        fix = str(cl.get("suggested_fix") or "")
        if not fix:
            continue
        if word.casefold() == fix.casefold() or _is_pure_acute_grave_swap(word, fix):
            continue
        edits = _extract_char_edits_nfd(word, fix)
        matched_learned = [
            c
            for c in char_confusions
            if any(s_s == c["src"] and d_s == c["dst"] for s_s, d_s, _ in edits)
        ]
        cl_count = int(cl.get("count") or 0)
        sug_count = int(cl.get("suggested_count") or 0)
        if cl_count >= 5 and not matched_learned and sug_count < 15 * cl_count:
            continue
        boost = 0.06 * min(2, len(matched_learned)) + (0.04 if confirmed.get(fix, 0) > 0 else 0.0)
        priority = min(0.99, float(cl.get("suggestion_confidence") or 0.70) + boost)

        occs_with_crops: list[dict[str, Any]] = []
        for occ in cl.get("occurrences", []):
            pid = str(occ["page_id"])
            lid = str(occ["line_id"])
            s_off = int(occ["start"])
            e_off = int(occ["end"])
            ln_obj = page_lines_by_key.get((pid, lid))
            pw, ph = page_sizes.get(pid, (0, 0))
            box = (
                estimate_word_crop_box(ln_obj, s_off, e_off, page_width=pw, page_height=ph)
                if ln_obj is not None and pw > 0 and ph > 0
                else None
            )
            q_pid = quote(pid, safe="")
            q_lid = quote(lid, safe="")
            occs_with_crops.append(
                {
                    **occ,
                    "crop_box": list(box) if box is not None else None,
                    "word_crop_url": f"/api/pages/{q_pid}/lines/{q_lid}/word-crop?start={s_off}&end={e_off}",
                }
            )

        enriched.append(
            {
                **cl,
                "priority_score": round(priority, 4),
                "matched_font_confusion": (
                    f"{matched_learned[0]['src']}→{matched_learned[0]['dst']} ({matched_learned[0]['count']}×)"
                    if matched_learned
                    else None
                ),
                "confirmed_fix_in_book": int(confirmed.get(fix, 0)),
                "occurrences": occs_with_crops,
            }
        )

    enriched.sort(
        key=lambda x: (
            -float(x["priority_score"]),
            -(int(x.get("suggested_count") or 0)),
            int(x.get("count") or 0),
            x["word"],
        )
    )
    max_res = max(1, int(limit))
    return {
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "total_tokens": typo_res.get("total_tokens", 0),
        "total_matched": len(enriched),
        "anomalies": enriched[:max_res],
    }
