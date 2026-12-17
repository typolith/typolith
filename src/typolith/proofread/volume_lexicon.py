from __future__ import annotations

import difflib
import re
import unicodedata
from collections import defaultdict
from typing import Any, Iterator

_CH = r"[A-Za-z\u00C0-\u024F\u0300-\u036F\u0370-\u03FF\u1F00-\u1FFF\u0400-\u052F\u2DE0-\u2DFF\uA640-\uA69F]"
_ABBREV_RE = re.compile(r"(?<!" + _CH + r")" + _CH + r"{1,12}\.")
_WORD_RE = re.compile(_CH + r"+")
_WS_RE = re.compile(r"\S+")

_ARCHAIC_MAP = {
    "ѣ": ("е", "archaic_yat_modernized"),
    "Ѣ": ("Е", "archaic_yat_modernized"),
    "і": ("и", "archaic_i_modernized"),
    "І": ("И", "archaic_i_modernized"),
    "ѳ": ("ф", "archaic_fita_modernized"),
    "Ѳ": ("Ф", "archaic_fita_modernized"),
    "ѵ": ("и", "archaic_izhitsa_modernized"),
    "Ѵ": ("И", "archaic_izhitsa_modernized"),
}

_TRIM = ".,;:!?»«\"'()[]"


def _build_conf_map():
    pairs = ["пни", "оеса", "тг", "вбр", "шщ", "кнх", "ьъ", "зэ3", "уү", "мн", "ий", "дл"]
    sets = [set(s) for s in pairs]
    ext = []
    for s in sets:
        up = {ch.upper() for ch in s if ch.isalpha()}
        if up and up != s:
            ext.append(up)
    sets.extend(ext)
    sets += [
        {"a", "а"}, {"e", "е"}, {"o", "о"}, {"p", "р"}, {"c", "с"}, {"x", "х"},
        {"i", "і"}, {"y", "у"}, {"k", "к"},
        {"A", "А"}, {"B", "В"}, {"C", "С"}, {"E", "Е"}, {"H", "Н"}, {"K", "К"},
        {"M", "М"}, {"O", "О"}, {"P", "Р"}, {"T", "Т"}, {"X", "Х"},
        {"α", "а"}, {"ο", "о"}, {"ρ", "р"}, {"с", "ϲ"},
    ]
    m = defaultdict(set)
    for grp in sets:
        for ch in grp:
            m[ch] |= (grp - {ch})
    return m


_CONF_MAP = _build_conf_map()


def _is_latin(ch: str) -> bool:
    return ch.isascii() and ch.isalpha()


def _is_cross_script(oc: str, cc: str) -> bool:
    return _is_latin(oc) != _is_latin(cc)


def _check_token(ot: str, ct: str) -> tuple[bool, str, int]:
    sm = difflib.SequenceMatcher(None, ot, ct)
    edits = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        o_chunk = ot[i1:i2]
        c_chunk = ct[j1:j2]
        if tag == "insert":
            if c_chunk == "." and j2 == len(ct):
                continue
            return False, "non_confusable_edit", 0
        if tag == "delete":
            return False, "non_confusable_edit", 0
        if len(o_chunk) != len(c_chunk):
            return False, "non_confusable_edit", 0
        for k, (oc, cc) in enumerate(zip(o_chunk, c_chunk)):
            edits += 1
            if edits > 1:
                return False, "non_confusable_edit", 0
            for a_ch, (m_ch, reason) in _ARCHAIC_MAP.items():
                if oc == a_ch and cc == m_ch:
                    return False, reason, 0
            if oc in "ьъ" and cc in "ьъ":
                if i1 + k >= len(ot) - 1:
                    return False, "non_confusable_edit", 0
            if oc.lower() == cc.lower() and oc != cc:
                if len(ot) <= 2 and not _is_cross_script(oc, cc):
                    return False, "case_only_short_token", 0
            if cc not in _CONF_MAP.get(oc, set()):
                return False, "non_confusable_edit", 0
    return True, "ok", edits


def is_orthography_safe_replacement(orig: str, cand: str) -> tuple[bool, str]:
    orig = unicodedata.normalize("NFC", orig)
    cand = unicodedata.normalize("NFC", cand)
    if not orig or not cand:
        return False, "empty"
    if orig == cand:
        return False, "identical"
    o_toks = orig.split()
    c_toks = cand.split()
    if len(o_toks) != len(c_toks):
        return False, "token_count_mismatch"
    o_core = orig.rstrip(_TRIM)
    c_core = cand.rstrip(_TRIM)
    if o_core and o_core[-1] in "ъЪ" and c_core and c_core[-1] not in "ъЪ":
        return False, "dropped_final_hard_sign"
    o_mn = sum(1 for ch in orig if unicodedata.category(ch) == "Mn")
    c_mn = sum(1 for ch in cand if unicodedata.category(ch) == "Mn")
    if c_mn < o_mn:
        return False, "stripped_diacritics"
    edit_count = 0
    for ot, ct in zip(o_toks, c_toks):
        if ot == ct:
            continue
        ok, reason, edits = _check_token(ot, ct)
        if not ok:
            return False, reason
        edit_count += edits
        if edit_count > 1:
            return False, "non_confusable_edit"
    return True, "ok"


def _iter_pages(project_or_pages: Any) -> Iterator[Any]:
    if hasattr(project_or_pages, "manifest") and hasattr(project_or_pages, "get_page"):
        for pid in project_or_pages.manifest.pages:
            yield project_or_pages.get_page(pid)
    else:
        for page in project_or_pages:
            yield page


def _page_key(page: Any) -> Any:
    return getattr(page, "id", None) or getattr(page, "index", id(page))


def _base_len(s: str) -> int:
    return sum(1 for ch in s if ch.isalpha() and unicodedata.category(ch) != "Mn")


def _iter_lines(page: Any):
    regions = sorted(getattr(page, "regions", []) or [], key=lambda r: getattr(r, "reading_order", 0))
    for region in regions:
        lines = sorted(getattr(region, "lines", []) or [], key=lambda l: getattr(l, "reading_order", 0))
        for ln in lines:
            yield ln


def _ws_tokens(text: str):
    return [(m.start(), m.end(), m.group(0)) for m in _WS_RE.finditer(text)]


def extract_volume_lexicon(project_or_pages: Any, *, min_pages: int = 3, min_count: int = 3,
                           min_conf: float = 0.90, include_verified: bool = True,
                           include_high_conf: bool = True, max_top_items: int = 50) -> dict[str, Any]:
    if min_pages < 1:
        raise ValueError("min_pages must be >= 1")
    if min_count < 1:
        raise ValueError("min_count must be >= 1")
    abbrev_stats: dict[str, dict[str, Any]] = {}
    form_stats: dict[str, dict[str, Any]] = {}

    def _rec(store, tok, pkey, verified, non_line_end=True):
        d = store.get(tok)
        if d is None:
            d = {"token": tok, "count": 0, "pages": set(), "verified": 0, "non_line_end_pages": set()}
            store[tok] = d
        d["count"] += 1
        d["pages"].add(pkey)
        if verified:
            d["verified"] += 1
        if non_line_end:
            d["non_line_end_pages"].add(pkey)

    total_pages = source_lines = verified_lines = high_conf_lines = 0
    for page in _iter_pages(project_or_pages):
        total_pages += 1
        pkey = _page_key(page)
        for ln in _iter_lines(page):
            text = unicodedata.normalize("NFC", getattr(ln, "text", "") or "")
            if not text.strip():
                continue
            status = getattr(ln, "status", "ok")
            conf = getattr(ln, "conf", None)
            is_ver = include_verified and status == "verified"
            is_hc = (include_high_conf and status not in ("disagree", "low_conf")
                     and conf is not None and float(conf) >= min_conf)
            if not (is_ver or is_hc):
                continue
            if is_ver:
                verified_lines += 1
            else:
                high_conf_lines += 1
            source_lines += 1
            s_end = len(text.rstrip())
            ab_matches = list(_ABBREV_RE.finditer(text))
            for m in ab_matches:
                tok = m.group(0)
                bl = _base_len(tok.rstrip("."))
                if bl < 1 or bl > 10:
                    continue
                _rec(abbrev_stats, tok, pkey, is_ver, non_line_end=(m.end() != s_end))
            for a, b in zip(ab_matches, ab_matches[1:]):
                between = text[a.end():b.start()]
                if between == "" or between.strip() != "":
                    continue
                ta, tb = a.group(0), b.group(0)
                if _base_len(ta.rstrip(".")) > 6 or _base_len(tb.rstrip(".")) > 6:
                    continue
                _rec(abbrev_stats, ta + " " + tb, pkey, is_ver, non_line_end=(b.end() != s_end))
            for m in _WORD_RE.finditer(text):
                if m.end() < len(text) and text[m.end()] == ".":
                    continue
                tok = m.group(0)
                if _base_len(tok) < 3:
                    continue
                _rec(form_stats, tok, pkey, is_ver)

    def _finalize(store, is_abbrev):
        items = {}
        for tok, d in store.items():
            pc = len(d["pages"])
            if pc < min_pages or d["count"] < min_count:
                continue
            if is_abbrev and _base_len(tok.rstrip(".")) > 6 and not d["non_line_end_pages"]:
                continue
            items[tok] = {"token": tok, "count": d["count"],
                          "page_count": pc, "verified_count": d["verified"]}
        return items

    abbreviations = _finalize(abbrev_stats, True)
    forms = _finalize(form_stats, False)
    ab_sorted = sorted(abbreviations.values(), key=lambda x: (-x["page_count"], -x["count"], x["token"]))
    form_sorted = sorted(forms.values(), key=lambda x: (-x["page_count"], -x["count"], x["token"]))
    top_ab = ab_sorted[:max_top_items]
    top_forms = form_sorted[:max_top_items]
    return {
        "min_pages": min_pages, "min_count": min_count, "min_conf": min_conf,
        "abbreviations": abbreviations, "forms": forms,
        "top_abbreviations": top_ab, "top_forms": top_forms,
        "total_abbreviations": len(ab_sorted),
        "truncated_abbreviations": max(0, len(ab_sorted) - len(top_ab)),
        "total_forms": len(form_sorted),
        "truncated_forms": max(0, len(form_sorted) - len(top_forms)),
        "stats": {"total_pages": total_pages, "source_lines": source_lines,
                  "verified_lines": verified_lines, "high_conf_lines": high_conf_lines},
    }


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1)))
        prev = cur
    return prev[-1]


def _try_hypothesis(ln, text, is_confirmed):
    hyps = getattr(ln, "hypotheses", None) or []
    text_spans = _ws_tokens(text)
    text_toks = [t for _, _, t in text_spans]
    base_hits = sum(1 for t in text_toks if is_confirmed(t))
    ln_conf = getattr(ln, "conf", None)
    best = None
    best_key = None
    for h in hyps:
        cand = unicodedata.normalize("NFC", getattr(h, "text", "") or "")
        if cand.strip() == text.strip():
            continue
        cand_spans = _ws_tokens(cand)
        cand_toks = [t for _, _, t in cand_spans]
        if len(cand_toks) != len(text_toks):
            continue
        h_conf = getattr(h, "conf", None)
        if h_conf is not None and ln_conf is not None and float(h_conf) < float(ln_conf) - 0.06:
            continue
        delta = sum(1 for t in cand_toks if is_confirmed(t)) - base_hits
        if delta <= 0:
            continue
        changes = []
        ok = True
        for (ts, te, ttk), (cs, ce, ctk) in zip(text_spans, cand_spans):
            if ttk == ctk:
                continue
            safe, _ = is_orthography_safe_replacement(ttk, ctk)
            if not safe:
                ok = False
                break
            changes.append({"offset": ts, "length": te - ts, "from": ttk, "to": ctk})
        if not ok:
            continue
        key = (delta, float(h_conf) if h_conf is not None else 0.0)
        if best_key is None or key > best_key:
            best_key = key
            best = {"after": cand, "reason": "hypothesis_rerank", "changes": changes}
    return best


def _try_repair(ln, text, is_confirmed, repair_targets, global_token_pages, min_conf):
    status = getattr(ln, "status", "ok")
    conf = getattr(ln, "conf", None)
    eligible = status in ("low_conf", "disagree") or (conf is not None and float(conf) < min_conf)
    if not eligible:
        return None
    replacements = []
    for start, end, tok in _ws_tokens(text):
        if is_confirmed(tok):
            continue
        if len(global_token_pages.get(tok, set())) > 1:
            continue
        safe_cands = []
        for target, d in repair_targets:
            if _levenshtein(tok, target) > 1:
                continue
            ok, _ = is_orthography_safe_replacement(tok, target)
            if not ok:
                continue
            safe_cands.append((_levenshtein(tok, target), -d.get("page_count", 0),
                               -d.get("count", 0), target))
        if not safe_cands:
            continue
        safe_cands.sort()
        best_key = safe_cands[0][:3]
        tied = {c[3] for c in safe_cands if c[:3] == best_key}
        if len(tied) != 1:
            continue
        replacements.append((start, end, safe_cands[0][3]))
    if not replacements:
        return None
    new_text = text
    for start, end, target in sorted(replacements, key=lambda x: -x[0]):
        new_text = new_text[:start] + target + new_text[end:]
    changes = [{"offset": s, "length": e - s, "from": text[s:e], "to": t}
               for s, e, t in sorted(replacements, key=lambda x: x[0])]
    return {"after": new_text, "reason": "volume_lexicon_repair", "changes": changes}


def _apply_line_change(ln, before, after, changes):
    change_list = sorted([(c["offset"], c["length"], len(c["to"])) for c in changes],
                         key=lambda x: x[0])

    def map_pos(pos, is_end):
        delta = 0
        for co, cl, tl in change_list:
            if pos <= co:
                return pos + delta
            if pos >= co + cl:
                delta += tl - cl
                continue
            return (co + delta + tl) if is_end else (co + delta)
        return pos + delta

    for attr in ("styles", "review_spans"):
        spans = getattr(ln, attr, None)
        if not spans:
            continue
        kept = []
        for sp in spans:
            off = getattr(sp, "offset", None)
            length = getattr(sp, "length", None)
            if off is None or length is None:
                kept.append(sp)
                continue
            new_off = map_pos(off, False)
            new_end = map_pos(off + length, True)
            if new_end <= new_off:
                continue
            try:
                sp.offset = new_off
                sp.length = new_end - new_off
            except Exception:
                pass
            kept.append(sp)
        try:
            setattr(ln, attr, kept)
        except Exception:
            pass
    ln.text = after


def rescore_volume_candidates(project_or_pages: Any, *, lexicon: dict[str, Any] | None = None,
                              min_pages: int = 3, min_count: int = 3, min_conf: float = 0.90,
                              min_repair_pages: int = 4, max_proposals: int = 200,
                              apply: bool = False) -> dict[str, Any]:
    pages_list = list(_iter_pages(project_or_pages))
    if lexicon is None:
        lexicon = extract_volume_lexicon(pages_list, min_pages=min_pages,
                                         min_count=min_count, min_conf=min_conf)
    abbrev_map = lexicon.get("abbreviations", {})
    form_map = lexicon.get("forms", {})

    global_token_pages: dict[str, set] = defaultdict(set)
    for page in pages_list:
        pkey = _page_key(page)
        for ln in _iter_lines(page):
            text = unicodedata.normalize("NFC", getattr(ln, "text", "") or "")
            for tok in text.split():
                global_token_pages[tok].add(pkey)

    reply_targets = []
    for t, d in abbrev_map.items():
        if d.get("page_count", 0) >= min_repair_pages:
            reply_targets.append((t, d))
    for t, d in form_map.items():
        if d.get("page_count", 0) >= min_repair_pages:
            reply_targets.append((t, d))

    def is_confirmed(tok):
        return tok in abbrev_map or tok in form_map

    proposals = []
    total_proposals = 0
    applied_lines = 0
    applied_pages: set = set()
    skipped_verified = 0

    for page in pages_list:
        pkey = _page_key(page)
        page_dirty = False
        for ln in _iter_lines(page):
            if getattr(ln, "status", "ok") == "verified":
                skipped_verified += 1
                continue
            text = unicodedata.normalize("NFC", getattr(ln, "text", "") or "")
            if not text.strip():
                continue
            proposal = _try_hypothesis(ln, text, is_confirmed)
            if proposal is None:
                proposal = _try_repair(ln, text, is_confirmed, reply_targets,
                                       global_token_pages, min_conf)
            if proposal is None:
                continue
            total_proposals += 1
            prop = {
                "page_id": pkey, "page_index": getattr(page, "index", None),
                "line_id": getattr(ln, "id", None),
                "before": text, "after": proposal["after"],
                "reason": proposal["reason"], "changes": proposal["changes"],
            }
            if len(proposals) < max_proposals:
                proposals.append(prop)
            if apply and hasattr(project_or_pages, "save_page"):
                _apply_line_change(ln, text, proposal["after"], proposal["changes"])
                page_dirty = True
                applied_lines += 1
        if apply and page_dirty and hasattr(project_or_pages, "save_page"):
            project_or_pages.save_page(page)
            applied_pages.add(pkey)

    return {
        "total_proposals": total_proposals,
        "shown_proposals": len(proposals),
        "truncated_proposals": max(0, total_proposals - len(proposals)),
        "applied_lines": applied_lines,
        "applied_pages": len(applied_pages),
        "skipped_verified": skipped_verified,
        "proposals": proposals,
        "lexicon_stats": lexicon.get("stats", {}),
    }
