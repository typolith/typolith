"""Zero-AED shift-invariant multi-CTC book-calibrated arbiter (M7_unified)."""

from __future__ import annotations

import math
import os
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from typolith.engines.cascade_12in1 import (
    decode_ctc_word_metrics,
    encode_text_for_alphabet,
    word_spans,
    word_structural_penalty,
)
from typolith.engines.decoder import (
    BlendedCharLM,
    CharNgramLM,
    _ctc_prefix_beam_from_probs,
    _to_probs_and_log_probs,
    compute_structural_penalty,
)
from typolith.engines.lex_checker import DocumentLexiconPrior

PUNCT_STRIP = ".,;:!?()[]«»\"'’—–-·•"
_LATIN_HOMOGLYPHS_SINGLE = frozenset("ABCEHIKMOPTXaceiopx")
_CIT_MARKERS = {
    "л", "т", "в", "ч", "кн", "стр", "вып", "ст", "г", "восток", "слов",
    "новг", "псков", "дѣян", "пс", "быт", "исх", "мф", "мк", "лк", "ин",
    "рим", "гл", "стх",
}

_NEG_INF = -1e30
_PUNCT_CORE_RE = re.compile(r"[\s.,;:!?()\[\]«»\"'’—–\-·•]+")
_PUNCT_SEQ_RE = re.compile(r"[\(\)\[\]«»:]")
_PUNCT_SEQ2_RE = re.compile(r"[\(\)\[\]«»:\.]")
_ROMAN_NUMERAL_RE = re.compile(r"^[IVXLCDM]+$")

DEFAULT_M7_MIN_LINES = 80
DEFAULT_M7_MIN_CONF_LINES = 50


def _resolve_m7_min_lines(explicit: int | None = None) -> int:
    if explicit is not None:
        return max(0, int(explicit))
    raw = os.environ.get("TYPOLITH_M7_MIN_LINES", "").strip()
    if raw:
        try:
            return max(0, int(raw))
        except ValueError:
            pass
    return DEFAULT_M7_MIN_LINES


def _is_cyrillic_code(code: int) -> bool:
    return (
        (0x0400 <= code <= 0x052F)
        or (0x2DE0 <= code <= 0x2DFF)
        or (0xA640 <= code <= 0xA69F)
        or (0x1C80 <= code <= 0x1C8F)
    )


def _is_latin_code(code: int) -> bool:
    return (
        (0x0041 <= code <= 0x005A)
        or (0x0061 <= code <= 0x007A)
        or (0x00C0 <= code <= 0x024F)
        or (0x1E00 <= code <= 0x1EFF)
    )


def _is_greek_code(code: int) -> bool:
    return (0x0370 <= code <= 0x03FF) or (0x1F00 <= code <= 0x1FFF)


def lev_dist(a: str, b: str, max_dist: int | None = None) -> int:
    """Fast Levenshtein distance with an optional early band cutoff."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if max_dist is not None and abs(la - lb) > max_dist:
        return max_dist + 1
    if la == 0:
        return lb
    if lb == 0:
        return la
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    prev = list(range(la + 1))
    for j in range(1, lb + 1):
        cb = b[j - 1]
        cur = [j]
        row_min = j
        for i in range(1, la + 1):
            cost = 0 if a[i - 1] == cb else 1
            val = min(prev[i] + 1, cur[i - 1] + 1, prev[i - 1] + cost)
            cur.append(val)
            if val < row_min:
                row_min = val
        if max_dist is not None and row_min > max_dist:
            return max_dist + 1
        prev = cur
    return prev[la]


def base_skeleton(word: str) -> str:
    """Strip outer punctuation, NFD-decompose, casefold, and drop combining marks."""
    stripped = (word or "").strip(PUNCT_STRIP)
    return "".join(
        ch
        for ch in unicodedata.normalize("NFD", stripped).casefold()
        if unicodedata.combining(ch) == 0
    )


def _script_counts(text: str) -> tuple[int, int]:
    cyr = 0
    lat = 0
    for ch in text:
        if unicodedata.combining(ch):
            continue
        code = ord(ch)
        if _is_cyrillic_code(code):
            cyr += 1
        elif _is_latin_code(code):
            lat += 1
    return cyr, lat


def _script_counts_3(text: str) -> tuple[int, int, int]:
    cyr = 0
    lat = 0
    grc = 0
    for ch in text:
        if unicodedata.combining(ch):
            continue
        code = ord(ch)
        if _is_cyrillic_code(code):
            cyr += 1
        elif _is_latin_code(code):
            lat += 1
        elif _is_greek_code(code):
            grc += 1
    return cyr, lat, grc


def detect_book_cyrillic_dominant(lines_meta: Sequence[Mapping[str, Any]]) -> bool:
    """Detect automatically from Pass-1 lines whether the book is Cyrillic-dominant."""
    all_cyr = 0
    all_lat = 0
    all_grc = 0
    conf_cyr = 0
    conf_lat = 0
    conf_grc = 0
    for row in lines_meta:
        text = str(row.get("tea_pred") or row.get("cascade_pred") or row.get("text") or "")
        if not text:
            continue
        cyr, lat, grc = _script_counts_3(text)
        all_cyr += cyr
        all_lat += lat
        all_grc += grc
        raw_conf = row.get("tea_mean_conf")
        if raw_conf is None:
            raw_conf = row.get("conf")
        if raw_conf is not None:
            try:
                if float(raw_conf) >= 0.88:
                    conf_cyr += cyr
                    conf_lat += lat
                    conf_grc += grc
            except (TypeError, ValueError):
                pass
    tot_c, tot_l, tot_g = (
        (conf_cyr, conf_lat, conf_grc)
        if (conf_cyr + conf_lat + conf_grc) >= 20
        else (all_cyr, all_lat, all_grc)
    )
    total = tot_c + tot_l + tot_g
    if total < 10:
        return False
    return (tot_c / float(total)) >= 0.70


def _is_roman_citation_numeral(
    clean: str,
    cleaned_tokens: Sequence[str],
    idx: int,
) -> bool:
    """True when a 1-letter uppercase Roman numeral sits beside a citation marker or number."""
    if not (clean.isupper() and _ROMAN_NUMERAL_RE.match(clean)):
        return False
    for ni in (idx - 1, idx + 1):
        if ni < 0 or ni >= len(cleaned_tokens):
            continue
        nbr = cleaned_tokens[ni]
        if not nbr:
            continue
        low = nbr.lower()
        if any("0" <= ch <= "9" for ch in low):
            return True
        if low in _CIT_MARKERS:
            return True
        if len(nbr) >= 2 and _ROMAN_NUMERAL_RE.match(nbr):
            return True
    return False


def script_homoglyph_penalty(text: str, book_cyrillic_dominant: bool) -> float:
    """Count mixed Cyrillic+Latin/Greek tokens or 1-char Latin homoglyphs inside Cyrillic lines."""
    if not book_cyrillic_dominant or not text:
        return 0.0
    line_cyr, line_lat, line_grc = _script_counts_3(text)
    if line_cyr < (line_lat + line_grc) or line_cyr < 1:
        return 0.0
    tokens = text.split()
    cleaned = [t.strip(PUNCT_STRIP) for t in tokens]
    offending = 0
    for idx, raw_tok in enumerate(tokens):
        clean = raw_tok.strip(PUNCT_STRIP)
        if not clean:
            continue
        letters = [ch for ch in clean if not unicodedata.combining(ch) and ch.isalpha()]
        if not letters:
            continue
        has_cyr = any(_is_cyrillic_code(ord(ch)) for ch in letters)
        has_lat = any(_is_latin_code(ord(ch)) for ch in letters)
        has_grc = any(_is_greek_code(ord(ch)) for ch in letters)
        if (int(has_cyr) + int(has_lat) + int(has_grc)) >= 2:
            offending += 1
        elif len(letters) == 1 and letters[0] in _LATIN_HOMOGLYPHS_SINGLE:
            if _is_roman_citation_numeral(clean, cleaned, idx):
                continue
            offending += 1
    return float(offending)


def digit_letter_mix_penalty(cand: str, anchor: str) -> float:
    """Penalize digit-letter confusion/mixing (e.g. 80->в0, 80->ва, 1871->187I) absent in anchor."""
    if not cand or not anchor or cand == anchor:
        return 0.0

    def _token_stats(txt: str) -> tuple[int, bool, bool]:
        mixed = 0
        has_digit = False
        has_letter = False
        for raw_tok in txt.split():
            clean = raw_tok.strip(PUNCT_STRIP)
            if not clean:
                continue
            tok_digit = any("0" <= ch <= "9" for ch in clean)
            tok_letter = any((not unicodedata.combining(ch)) and ch.isalpha() for ch in clean)
            if tok_digit:
                has_digit = True
            if tok_letter:
                has_letter = True
            if tok_digit and tok_letter:
                mixed += 1
        return mixed, has_digit, has_letter

    mixed_c, _c_dig, c_let = _token_stats(cand)
    mixed_a, a_dig, a_let = _token_stats(anchor)
    offending = max(0, mixed_c - mixed_a)
    if a_dig and not a_let and c_let:
        letter_toks = sum(
            1
            for raw_tok in cand.split()
            if any((not unicodedata.combining(ch)) and ch.isalpha() for ch in raw_tok.strip(PUNCT_STRIP))
        )
        offending = max(offending, max(1, letter_toks))
    return float(offending)


def edge_punct_penalty(cand: str, anchor: str) -> float:
    """Penalize spurious drops/flips of boundary/paired punctuation relative to anchor."""
    if not cand or not anchor or cand == anchor:
        return 0.0
    c_norm = unicodedata.normalize("NFC", cand)
    a_norm = unicodedata.normalize("NFC", anchor)
    c_seq = _PUNCT_SEQ_RE.findall(c_norm)
    a_seq = _PUNCT_SEQ_RE.findall(a_norm)
    if c_seq == a_seq:
        c_br = _PUNCT_SEQ2_RE.findall(c_norm)
        a_br = _PUNCT_SEQ2_RE.findall(a_norm)
        if c_br == a_br:
            return 0.0
        core_c = _PUNCT_CORE_RE.sub("", c_norm)
        core_a = _PUNCT_CORE_RE.sub("", a_norm)
        if lev_dist(core_c, core_a, max_dist=2) <= 2:
            return 0.08
        return 0.0

    core_c = _PUNCT_CORE_RE.sub("", c_norm)
    core_a = _PUNCT_CORE_RE.sub("", a_norm)
    if lev_dist(core_c, core_a, max_dist=2) > 2:
        return 0.0

    c_counts = Counter(c_seq)
    a_counts = Counter(a_seq)
    flips = sum(abs(c_counts[p] - a_counts[p]) for p in ("(", ")", "[", "]", "«", "»", ":"))
    if flips == 0 and c_seq != a_seq:
        flips = 1
    return 0.08 * float(flips)


def estimate_book_model_reliability(
    lines_meta: Sequence[Mapping[str, Any]],
    *,
    n_conf_lines: int | None = None,
) -> dict[str, Any]:
    """Estimate Student/Skeptic reliability and adaptive weights purely from Pass 1."""
    rows = list(lines_meta)
    tea_lines = [r for r in rows if r.get("tea_pred")]
    book_cyr = detect_book_cyrillic_dominant(rows)

    if tea_lines:
        n_tea = max(1, len(tea_lines))
        stu_agree = sum(1 for r in tea_lines if r.get("stu_pred") == r.get("tea_pred")) / float(n_tea)
        skep_agree = sum(1 for r in tea_lines if r.get("skep_pred") == r.get("tea_pred")) / float(n_tea)
        mean_tea_conf = sum(float(r.get("tea_mean_conf", 0.0)) for r in tea_lines) / float(n_tea)
        frac_low_conf = sum(1 for r in tea_lines if float(r.get("tea_min_char_conf", 1.0)) < 0.80) / float(n_tea)

        rel_stu = max(0.0, min(1.0, (stu_agree - 0.50) / 0.35))
        rel_skep = max(0.0, min(1.0, (skep_agree - 0.50) / 0.35))
        anchor_mode = "cascade" if max(rel_stu, rel_skep) >= 0.45 else "teacher"

        if n_conf_lines is None:
            n_conf = sum(
                1
                for r in tea_lines
                if len(str(r.get("tea_pred") or "").strip()) >= 6
                and (
                    (
                        r.get("tea_pred") == r.get("stu_pred") == r.get("skep_pred")
                        and float(r.get("tea_min_char_conf", 0.0)) >= 0.88
                    )
                    or (
                        float(r.get("tea_mean_conf", 0.0)) >= 0.92
                        and float(r.get("tea_min_char_conf", 0.0)) >= 0.84
                    )
                )
            )
        else:
            n_conf = int(max(0, n_conf_lines))
    else:
        sub = [r for r in rows if r.get("cascade_pred") or r.get("text")]
        pairs = [
            (str(r.get("stu_pred") or ""), str(r.get("skep_pred") or ""))
            for r in sub
            if r.get("stu_pred") and r.get("skep_pred")
        ]
        if pairs:
            pair_agree = sum(1 for a, b in pairs if a == b) / float(len(pairs))
            rel_stu = max(0.0, min(1.0, (pair_agree - 0.50) / 0.35))
            rel_skep = rel_stu
            stu_agree = pair_agree
            skep_agree = pair_agree
            anchor_mode = "cascade" if rel_stu >= 0.45 else "teacher"
        else:
            stu_agree = 0.0
            skep_agree = 0.0
            rel_stu = 0.0
            rel_skep = 0.0
            anchor_mode = "teacher"

        confs = [float(r.get("conf") or 0.0) for r in sub if r.get("conf") is not None]
        mean_tea_conf = (sum(confs) / float(len(confs))) if confs else 0.0
        frac_low_conf = (
            sum(1 for r in sub if str(r.get("status") or "") in ("disagree", "low_conf")) / float(max(1, len(sub)))
            if sub
            else 0.0
        )
        if n_conf_lines is None:
            n_conf = sum(
                1
                for r in sub
                if len(str(r.get("cascade_pred") or r.get("text") or "").strip()) >= 6
                and (
                    str(r.get("status") or "") == "verified"
                    or (str(r.get("status") or "") == "ok" and float(r.get("conf") or 0.0) >= 0.90)
                )
            )
        else:
            n_conf = int(max(0, n_conf_lines))

    book_lm_weight = 0.40 * (float(n_conf) / (float(n_conf) + 150.0)) if n_conf > 0 else 0.0

    return {
        "stu_agree": round(stu_agree, 4),
        "skep_agree": round(skep_agree, 4),
        "mean_tea_conf": round(mean_tea_conf, 4),
        "frac_low_conf": round(frac_low_conf, 4),
        "rel_stu": round(rel_stu, 4),
        "rel_skep": round(rel_skep, 4),
        "anchor_mode": anchor_mode,
        "n_conf_lines": n_conf,
        "book_lm_weight": round(book_lm_weight, 4),
        "book_cyrillic_dominant": book_cyr,
    }


class BookWordClusters:
    """Book-specific confident lexicon with skeleton and edit-distance neighbor lookup."""

    def __init__(
        self,
        counts: Counter[str],
        doc_prior: DocumentLexiconPrior,
        disable_neighbors: bool = False,
    ) -> None:
        self.counts = Counter(counts)
        self.doc_prior = doc_prior
        self.disable_neighbors = bool(disable_neighbors)
        self._skel_index: dict[str, list[str]] = defaultdict(list)
        self._by_len: dict[int, list[str]] = defaultdict(list)
        for w, cnt in self.counts.most_common():
            if cnt < 2 or word_structural_penalty(w) > 0.0:
                continue
            sk = base_skeleton(w)
            if len(sk) >= 2:
                self._skel_index[sk].append(w)
            self._by_len[len(w)].append(w)

    def count(self, word: str) -> int:
        return int(self.counts.get(word, 0)) + int(self.doc_prior.count(word))

    def neighbors(self, query_word: str, *, max_ed: int = 2, limit: int = 4) -> list[tuple[str, int, bool]]:
        """Return ``(cand_word, count, same_skeleton)`` sorted by quality."""
        if self.disable_neighbors:
            return []
        q_clean = (query_word or "").strip(PUNCT_STRIP)
        if len(q_clean) < 2:
            return []
        if any(_is_latin_code(ord(ch)) or _is_greek_code(ord(ch)) for ch in q_clean):
            return []
        q_is_upper = q_clean.isupper()
        q_skel = base_skeleton(q_clean)
        q_cf = q_clean.casefold()
        seen: set[str] = {query_word, q_clean}
        out: list[tuple[str, int, bool, int]] = []

        if q_skel in self._skel_index:
            for cand in self._skel_index[q_skel]:
                if cand in seen:
                    continue
                if q_is_upper and not cand.isupper():
                    continue
                if unicodedata.normalize("NFC", cand) == unicodedata.normalize("NFC", q_clean):
                    continue
                ed = lev_dist(q_clean, cand, max_dist=3)
                seen.add(cand)
                out.append((cand, self.counts[cand], True, ed))

        ql = len(q_clean)
        for tgt_l in range(max(2, ql - 1), ql + 2):
            for cand in self._by_len.get(tgt_l, ())[:600]:
                if cand in seen:
                    continue
                if q_is_upper and not cand.isupper():
                    continue
                if (
                    ql >= 4
                    and q_clean[0].casefold() != cand[0].casefold()
                    and q_clean[-1].casefold() != cand[-1].casefold()
                ):
                    continue
                ed = lev_dist(q_cf, cand.casefold(), max_dist=max_ed)
                if 1 <= ed <= max_ed:
                    seen.add(cand)
                    out.append((cand, self.counts[cand], False, ed))

        pref = ""
        suff = ""
        for ch in query_word:
            if ch in PUNCT_STRIP:
                pref += ch
            else:
                break
        for ch in reversed(query_word):
            if ch in PUNCT_STRIP:
                suff = ch + suff
            else:
                break

        out.sort(key=lambda it: (not it[2], it[3], -it[1], it[0]))
        final: list[tuple[str, int, bool]] = []
        for cand, cnt, same_sk, _ed in out[:limit]:
            wrapped = f"{pref}{cand}{suff}"
            if wrapped != query_word:
                final.append((wrapped, cnt, same_sk))
        return final


def build_book_lexicon_and_clusters(
    lines_meta: Sequence[Mapping[str, Any]],
    override_texts: Mapping[str, str] | None = None,
    *,
    normalize_unicode: str = "NFC",
    disable_neighbors: bool = False,
) -> tuple[BookWordClusters, CharNgramLM | None]:
    """Build BookWordClusters and BookCharLM purely from confident Pass-1 lines."""
    doc_prior = DocumentLexiconPrior(
        min_word_len=3,
        min_line_conf=0.90,
        min_char_conf=0.84,
        min_count_to_activate=2,
    )
    raw_counts: Counter[str] = Counter()
    lm_texts: list[str] = []

    for row in lines_meta:
        lid = str(row.get("line_id") or "")
        cas_txt = str(row.get("cascade_pred") or row.get("text") or "")
        txt = str(override_texts.get(lid, cas_txt)) if override_texts is not None else cas_txt
        if not txt:
            continue

        tea_txt = str(row.get("tea_pred") or "")
        stu_txt = str(row.get("stu_pred") or "")
        skep_txt = str(row.get("skep_pred") or "")
        if "tea_mean_conf" in row:
            mean_cc = float(row.get("tea_mean_conf") or 0.0)
            min_cc = float(row.get("tea_min_char_conf") or 0.0)
            agreed3 = bool(tea_txt and txt == tea_txt == stu_txt == skep_txt)
            doc_prior.observe_line(txt, mean_cc, min_cc, verified=agreed3)
            weight = 2 if (agreed3 and min_cc >= 0.88) else (1 if mean_cc >= 0.92 and min_cc >= 0.84 else 0)
        else:
            status = str(row.get("status") or "")
            conf = float(row.get("conf") or 0.0)
            is_verified = status == "verified"
            agreed_p1 = bool(
                is_verified
                or (
                    status == "ok"
                    and stu_txt
                    and skep_txt
                    and txt == stu_txt == skep_txt
                    and conf >= 0.90
                )
            )
            eff_cc = 0.99 if is_verified else conf
            doc_prior.observe_line(txt, eff_cc, eff_cc, verified=is_verified)
            if is_verified:
                weight = 2
            elif agreed_p1 or (status == "ok" and conf >= 0.92):
                weight = 1
            else:
                weight = 0

        if override_texts is not None and txt != cas_txt and compute_structural_penalty(txt) <= 0.0:
            weight = max(weight, 1)

        if weight > 0:
            for w, _, _ in word_spans(txt):
                clean = w.strip(PUNCT_STRIP)
                if len(clean) >= 2 and word_structural_penalty(clean) <= 0.0:
                    raw_counts[clean] += weight
            if len(txt.strip()) >= 6:
                lm_texts.append(txt)

    clusters = BookWordClusters(raw_counts, doc_prior, disable_neighbors=disable_neighbors)
    book_lm: CharNgramLM | None = None
    if len(lm_texts) >= 12:
        min_c = 1 if len(lm_texts) < 60 else 2
        book_lm = CharNgramLM.train_from_texts(
            lm_texts,
            order=5,
            min_count=min_c,
            backoff_alpha=0.4,
            normalize_unicode=normalize_unicode,
        )
    return clusters, book_lm


@dataclass
class BookM7Context:
    """Book-level unsupervised calibration, clusters, and 5-gram book LM for M7 arbitration."""

    clusters: BookWordClusters
    book_lm: CharNgramLM | None
    rel_info: dict[str, Any]
    normalize_unicode: str = "NFC"
    active: bool = True
    skip_reason: str = ""


def build_book_m7_context(
    lines_meta: Sequence[Mapping[str, Any]],
    *,
    normalize_unicode: str = "NFC",
    min_lines: int = 0,
    min_conf_lines: int = 0,
    script_profile: str | None = None,
    disable_lexicon_neighbors: bool | None = None,
) -> BookM7Context:
    """Build all M7 book calibration resources from Pass-1 line metadata."""
    rows = list(lines_meta)
    rel_info = estimate_book_model_reliability(rows)
    total_lines = len(rows)
    n_conf = int(rel_info.get("n_conf_lines", 0) or 0)
    eff_min_lines = max(0, int(min_lines))
    eff_min_conf = max(0, int(min_conf_lines))
    eff_disable = bool(disable_lexicon_neighbors) or (
        (script_profile or "").strip().lower()
        in ("acad_dict", "acad-dict", "academic_dict", "academic-dict")
    )
    rel_info["total_lines"] = total_lines
    rel_info["min_lines"] = eff_min_lines
    rel_info["min_conf_lines"] = eff_min_conf
    rel_info["m7_disable_lexicon_neighbors"] = eff_disable

    if eff_min_lines > 0 and total_lines < eff_min_lines:
        rel_info["book_lm_weight"] = 0.0
        rel_info["m7_active"] = False
        empty_clusters = BookWordClusters(
            Counter(), DocumentLexiconPrior(), disable_neighbors=eff_disable
        )
        return BookM7Context(
            clusters=empty_clusters,
            book_lm=None,
            rel_info=rel_info,
            normalize_unicode=normalize_unicode,
            active=False,
            skip_reason="too_few_lines",
        )
    if eff_min_conf > 0 and n_conf < eff_min_conf:
        rel_info["book_lm_weight"] = 0.0
        rel_info["m7_active"] = False
        empty_clusters = BookWordClusters(
            Counter(), DocumentLexiconPrior(), disable_neighbors=eff_disable
        )
        return BookM7Context(
            clusters=empty_clusters,
            book_lm=None,
            rel_info=rel_info,
            normalize_unicode=normalize_unicode,
            active=False,
            skip_reason="too_few_confident_lines",
        )

    clusters, book_lm = build_book_lexicon_and_clusters(
        rows,
        normalize_unicode=normalize_unicode,
        disable_neighbors=eff_disable,
    )
    rel_info["m7_active"] = True
    return BookM7Context(
        clusters=clusters,
        book_lm=book_lm,
        rel_info=rel_info,
        normalize_unicode=normalize_unicode,
        active=True,
        skip_reason="",
    )


def build_book_m7_context_from_pages(
    pages: Sequence[Any],
    *,
    pass1_records: Mapping[str, Mapping[str, Any]] | None = None,
    normalize_unicode: str = "NFC",
    override_book_lm: CharNgramLM | None = None,
    override_book_weight: float | None = None,
    min_lines: int | None = None,
    min_conf_lines: int | None = None,
    script_profile: str | None = None,
    disable_lexicon_neighbors: bool | None = None,
) -> BookM7Context:
    """Build ``BookM7Context`` directly from project ``Page`` objects and optional Pass-1 records."""
    lines_meta: list[dict[str, Any]] = []
    for pg in pages:
        for reg in sorted(getattr(pg, "regions", ()), key=lambda r: getattr(r, "reading_order", 0)):
            for ln in sorted(getattr(reg, "lines", ()), key=lambda item: getattr(item, "reading_order", 0)):
                txt = unicodedata.normalize(normalize_unicode, str(getattr(ln, "text", "") or ""))
                if not txt:
                    continue
                lid = str(getattr(ln, "id", "") or "")
                rec = pass1_records.get(lid) if pass1_records is not None else None
                row: dict[str, Any] = {
                    "line_id": lid,
                    "cascade_pred": txt,
                    "text": txt,
                    "status": str(getattr(ln, "status", "ok") or "ok"),
                    "conf": float(getattr(ln, "conf", 0.0) or 0.0),
                }
                if rec is not None:
                    row.update(rec)
                    row.setdefault("cascade_pred", txt)
                lines_meta.append(row)

    eff_min_lines = 0 if override_book_lm is not None else _resolve_m7_min_lines(min_lines)
    eff_min_conf = 0 if override_book_lm is not None else (
        max(0, int(min_conf_lines))
        if min_conf_lines is not None
        else (0 if eff_min_lines == 0 else min(DEFAULT_M7_MIN_CONF_LINES, eff_min_lines))
    )
    ctx = build_book_m7_context(
        lines_meta,
        normalize_unicode=normalize_unicode,
        min_lines=eff_min_lines,
        min_conf_lines=eff_min_conf,
        script_profile=script_profile,
        disable_lexicon_neighbors=disable_lexicon_neighbors,
    )
    if override_book_lm is not None:
        ctx.book_lm = override_book_lm
        ctx.active = True
        ctx.skip_reason = ""
        ctx.rel_info["m7_active"] = True
        if override_book_weight is not None:
            ctx.rel_info["book_lm_weight"] = round(max(0.0, min(0.50, float(override_book_weight))), 4)
    return ctx


def ctc_sequence_log_prob_batch(
    log_probs: np.ndarray,
    texts: Sequence[str],
    alphabet: Sequence[str],
    *,
    blank_index: int = 0,
    normalize_unicode: str = "NFC",
) -> list[float]:
    """Vectorized exact CTC ``log P(text | log_probs)`` across a batch of candidate texts."""
    arr = np.asarray(log_probs, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[0]
    n_texts = len(texts)
    out = [-1e9] * n_texts
    if n_texts == 0 or arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return out

    t_len, vocab = int(arr.shape[0]), int(arr.shape[1])
    char_to_idx: dict[str, int] = {}
    for idx, ch in enumerate(alphabet):
        if idx != blank_index and ch:
            char_to_idx.setdefault(str(ch), idx)

    encoded: list[list[int] | None] = []
    valid_indices: list[int] = []
    for b_idx, raw in enumerate(texts):
        txt = str(raw or "")
        if not txt:
            encoded.append(None)
            continue
        ids = encode_text_for_alphabet(txt, char_to_idx, norm_mode=normalize_unicode)
        if not ids or any(cid < 0 or cid >= vocab for cid in ids):
            encoded.append(None)
        else:
            encoded.append(ids)
            valid_indices.append(b_idx)

    if not valid_indices:
        return out

    b_cnt = len(valid_indices)
    max_s = max(len(encoded[i]) * 2 + 1 for i in valid_indices)  # type: ignore[arg-type]
    ext = np.full((b_cnt, max_s), blank_index, dtype=np.int64)
    s_lens = np.zeros((b_cnt,), dtype=np.int64)
    skip2 = np.zeros((b_cnt, max_s), dtype=bool)

    for bi, orig_i in enumerate(valid_indices):
        ids = encoded[orig_i]
        assert ids is not None
        sl = len(ids) * 2 + 1
        s_lens[bi] = sl
        ext[bi, 1:sl:2] = ids
        if sl > 2:
            e = ext[bi, :sl]
            skip2[bi, 2:sl] = (e[2:] != blank_index) & (e[2:] != e[:-2])

    pos_mask = np.arange(max_s)[None, :] < s_lens[:, None]
    dp = np.full((b_cnt, max_s), -np.inf, dtype=np.float64)
    dp[:, 0] = arr[0, blank_index]
    has_s1 = s_lens > 1
    dp[has_s1, 1] = arr[0, ext[has_s1, 1]]

    for t in range(1, t_len):
        row = arr[t]
        val = dp.copy()
        if max_s > 1:
            val[:, 1:] = np.logaddexp(val[:, 1:], dp[:, :-1])
        if max_s > 2:
            s2_vals = np.where(skip2[:, 2:], dp[:, :-2], -np.inf)
            val[:, 2:] = np.logaddexp(val[:, 2:], s2_vals)
        dp = np.where(pos_mask, val + row[ext], -np.inf)

    rows_b = np.arange(b_cnt)
    ans = dp[rows_b, s_lens - 1]
    ans = np.where(has_s1, np.logaddexp(ans, dp[rows_b, np.maximum(0, s_lens - 2)]), ans)

    for bi, orig_i in enumerate(valid_indices):
        v = float(ans[bi])
        out[orig_i] = v if math.isfinite(v) else -1e9
    return out


def _build_eff_lm(
    static_lm: CharNgramLM | BlendedCharLM | None,
    book_lm: CharNgramLM | None,
    book_lm_weight: float,
) -> CharNgramLM | BlendedCharLM | None:
    if static_lm is not None and book_lm is not None:
        bw = max(0.0, min(0.50, float(book_lm_weight)))
        return BlendedCharLM(static_lm, book_lm, book_weight=bw) if bw > 0.0 else static_lm
    return book_lm or static_lm


def decode_m3_book_beam(
    logits: np.ndarray | None,
    *,
    alphabet: Sequence[str],
    blank_index: int = 0,
    normalize_unicode: str = "NFC",
    static_lm: CharNgramLM | BlendedCharLM | None = None,
    book_lm: CharNgramLM | None = None,
    clusters: BookWordClusters,
    beam_width: int = 8,
    book_lm_weight: float = 0.25,
    book_cyrillic_dominant: bool = False,
    anchor_text: str | None = None,
    preserve_agreed: bool = False,
    precomputed_beam: Sequence[tuple[str, float]] | None = None,
    precomputed_dec: Mapping[str, Any] | None = None,
) -> str:
    """Beam-decode uncertain lines using adaptive BlendedCharLM + BookLexicon + script/punct guards."""
    if logits is None:
        return anchor_text or ""

    alpha_list = list(alphabet)
    dec = (
        dict(precomputed_dec)
        if precomputed_dec is not None
        else decode_ctc_word_metrics(
            logits,
            alpha_list,
            blank_index=blank_index,
            normalize_unicode=normalize_unicode,
            with_beam=False,
        )
    )
    greedy_txt = str(dec.get("text") or "")
    eff_anchor = anchor_text or greedy_txt
    min_cc = float(dec.get("min_char_conf", 0.0))
    if (
        preserve_agreed
        and eff_anchor
        and min_cc >= 0.90
        and compute_structural_penalty(eff_anchor) <= 0.0
        and script_homoglyph_penalty(eff_anchor, book_cyrillic_dominant) == 0.0
    ):
        return eff_anchor
    if (
        anchor_text is None
        and greedy_txt
        and min_cc >= 0.88
        and compute_structural_penalty(greedy_txt) <= 0.0
    ):
        return greedy_txt

    probs, log_probs = _to_probs_and_log_probs(logits, temperature=1.0)
    if precomputed_beam is not None:
        cands = list(precomputed_beam)[:6]
    else:
        cands = _ctc_prefix_beam_from_probs(
            probs,
            log_probs,
            alpha_list,
            blank_index=blank_index,
            normalize_unicode=normalize_unicode,
            beam_width=beam_width,
            top_k_per_step=8,
        )[:6]
    if not cands:
        return eff_anchor

    extras = [
        extra_txt
        for extra_txt in (eff_anchor, greedy_txt)
        if extra_txt and all(c != extra_txt for c, _ in cands)
    ]
    if extras:
        extra_lps = ctc_sequence_log_prob_batch(
            log_probs,
            extras,
            alpha_list,
            blank_index=blank_index,
            normalize_unicode=normalize_unicode,
        )
        for extra_txt, elp in zip(extras, extra_lps):
            cands.append((extra_txt, elp))

    eff_lm = _build_eff_lm(static_lm, book_lm, book_lm_weight)
    book_cov = min(1.0, float(len(clusters.counts)) / 400.0) if clusters.counts else 0.0

    def _score_cand(txt: str, ctc_lp: float) -> float:
        lm_s = 0.22 * eff_lm.score_text(txt) if eff_lm is not None else 0.0
        words = [w.strip(PUNCT_STRIP) for w, _, _ in word_spans(txt) if len(w.strip(PUNCT_STRIP)) >= 2]
        lex_s = book_cov * sum(
            0.35 * min(2.0, math.log1p(clusters.count(w)))
            for w in words
            if clusters.count(w) >= 2
        )
        pen = 2.0 * compute_structural_penalty(txt)
        pen += 2.5 * script_homoglyph_penalty(txt, book_cyrillic_dominant)
        pen += 2.5 * digit_letter_mix_penalty(txt, eff_anchor)
        pen += 12.0 * edge_punct_penalty(txt, eff_anchor)
        return float(ctc_lp) + lm_s + lex_s - pen

    scored = [(_score_cand(c, lp), c) for c, lp in cands]
    scored.sort(key=lambda x: x[0], reverse=True)
    best_sc, best_txt = scored[0]
    if best_txt == eff_anchor:
        return eff_anchor

    a_pair = [sc for sc, c in scored if c == eff_anchor]
    a_sc = a_pair[0] if a_pair else -1e9
    if best_sc >= a_sc + 0.65:
        return best_txt
    return eff_anchor


def decode_m7_unified_arbiter(
    row: Mapping[str, Any],
    tea_logits: np.ndarray | None,
    stu_logits: np.ndarray | None = None,
    skep_logits: np.ndarray | None = None,
    *,
    alphabet: Sequence[str],
    blank_index: int = 0,
    normalize_unicode: str = "NFC",
    static_lm: CharNgramLM | BlendedCharLM | None = None,
    book_lm: CharNgramLM | None = None,
    clusters: BookWordClusters,
    rel_info: Mapping[str, Any],
    m3_txt: str | None = None,
    precomputed_beam: Sequence[tuple[str, float]] | None = None,
    precomputed_dec: Mapping[str, Any] | None = None,
) -> tuple[str, float]:
    """Zero-AED Shift-Invariant Multi-CTC Book-Calibrated Beam arbiter."""
    alpha_list = list(alphabet)
    cas_txt = str(row.get("cascade_pred") or row.get("text") or "")
    stu_txt = str(row.get("stu_pred") or "")
    skep_txt = str(row.get("skep_pred") or "")

    anchor_mode = str(rel_info.get("anchor_mode", "teacher"))
    rel_stu = float(rel_info.get("rel_stu", 0.0) or 0.0)
    rel_skep = float(rel_info.get("rel_skep", 0.0) or 0.0)
    book_lm_w = float(rel_info.get("book_lm_weight", 0.20) or 0.0)
    book_cyr = bool(rel_info.get("book_cyrillic_dominant", False))

    # Fast disputed-line gating on reliable cascade books
    if anchor_mode == "cascade" and cas_txt and stu_txt == cas_txt == skep_txt:
        fast_min_cc = row.get("tea_min_char_conf")
        dec_cached: dict[str, Any] | None = dict(precomputed_dec) if precomputed_dec is not None else None
        if fast_min_cc is None and dec_cached is not None:
            fast_min_cc = dec_cached.get("min_char_conf")
        if fast_min_cc is None and tea_logits is not None:
            dec_cached = decode_ctc_word_metrics(
                tea_logits,
                alpha_list,
                blank_index=blank_index,
                normalize_unicode=normalize_unicode,
                with_beam=False,
            )
            fast_min_cc = dec_cached.get("min_char_conf", 0.0)
        if fast_min_cc is not None:
            try:
                fast_min_cc_f = float(fast_min_cc)
            except (TypeError, ValueError):
                fast_min_cc_f = 0.0
            if (
                fast_min_cc_f >= 0.85
                and compute_structural_penalty(cas_txt) <= 0.0
                and script_homoglyph_penalty(cas_txt, book_cyr) == 0.0
            ):
                return cas_txt, 0.0
        precomputed_dec = dec_cached

    if tea_logits is None:
        return (m3_txt or cas_txt or str(row.get("tea_pred") or "") or stu_txt or skep_txt), 0.0

    dec = (
        dict(precomputed_dec)
        if precomputed_dec is not None
        else decode_ctc_word_metrics(
            tea_logits,
            alpha_list,
            blank_index=blank_index,
            normalize_unicode=normalize_unicode,
            with_beam=False,
        )
    )
    tea_txt = str(dec.get("text") or "") or str(row.get("tea_pred") or "")
    tea_min_cc = float(dec.get("min_char_conf", row.get("tea_min_char_conf", 0.0) or 0.0))

    if anchor_mode == "teacher":
        if m3_txt is None:
            tea_anchor = tea_txt or cas_txt
            agreed4 = bool(tea_txt and tea_txt == cas_txt == stu_txt == skep_txt)
            m3_txt = decode_m3_book_beam(
                tea_logits,
                alphabet=alpha_list,
                blank_index=blank_index,
                normalize_unicode=normalize_unicode,
                static_lm=static_lm,
                book_lm=book_lm,
                clusters=clusters,
                book_lm_weight=book_lm_w,
                book_cyrillic_dominant=book_cyr,
                anchor_text=tea_anchor,
                preserve_agreed=agreed4,
                precomputed_beam=precomputed_beam,
                precomputed_dec=dec,
            )
        return (m3_txt or tea_txt or cas_txt), 0.0

    anchor_txt = cas_txt or tea_txt
    if not anchor_txt:
        return "", 0.0

    tea_probs, tea_lp = _to_probs_and_log_probs(tea_logits, temperature=1.0)
    if precomputed_beam is not None:
        beam_cands = list(precomputed_beam)
    else:
        beam_cands = _ctc_prefix_beam_from_probs(
            tea_probs,
            tea_lp,
            alpha_list,
            blank_index=blank_index,
            normalize_unicode=normalize_unicode,
            beam_width=10,
            top_k_per_step=8,
        )

    if m3_txt is None:
        agreed4 = bool(tea_txt and tea_txt == cas_txt == stu_txt == skep_txt)
        m3_txt = decode_m3_book_beam(
            tea_logits,
            alphabet=alpha_list,
            blank_index=blank_index,
            normalize_unicode=normalize_unicode,
            static_lm=static_lm,
            book_lm=book_lm,
            clusters=clusters,
            book_lm_weight=book_lm_w,
            book_cyrillic_dominant=book_cyr,
            anchor_text=anchor_txt,
            preserve_agreed=agreed4,
            precomputed_beam=beam_cands[:6],
            precomputed_dec=dec,
        )

    if (
        tea_txt
        and tea_txt == cas_txt == stu_txt == skep_txt == m3_txt
        and tea_min_cc >= 0.90
        and compute_structural_penalty(anchor_txt) <= 0.0
        and script_homoglyph_penalty(anchor_txt, book_cyr) == 0.0
    ):
        return anchor_txt, 0.0

    cand_pool: list[str] = []
    seen_cands: set[str] = set()

    def _add_cand(c: str) -> bool:
        if not c or c in seen_cands:
            return False
        seen_cands.add(c)
        cand_pool.append(c)
        return True

    _add_cand(anchor_txt)
    if m3_txt:
        _add_cand(m3_txt)
    _add_cand(tea_txt)
    max_alt_ed = max(5, int(0.30 * len(anchor_txt)))
    for alt in (stu_txt, skep_txt):
        if alt and lev_dist(anchor_txt, alt) <= max_alt_ed:
            _add_cand(alt)

    for bc, _lp in beam_cands[:8]:
        _add_cand(bc)
        if len(cand_pool) >= 12:
            break

    base_for_words = tea_txt or anchor_txt
    base_words = word_spans(base_for_words)
    tea_confs = dec.get("char_confs") or []
    exact_confs = len(tea_confs) == len(base_for_words)
    for w_str, s_off, e_off in base_words:
        if len(cand_pool) >= 12:
            break
        w_min_cc = (
            float(min(tea_confs[s_off:e_off]))
            if (exact_confs and tea_confs[s_off:e_off])
            else tea_min_cc
        )
        if w_min_cc >= 0.85:
            continue
        for nbr, _cnt, _sk in clusters.neighbors(w_str, max_ed=2, limit=1):
            _add_cand(base_for_words[:s_off] + nbr + base_for_words[e_off:])
            break

    if len(cand_pool) < 2:
        return anchor_txt, 0.0

    tea_clps_list = ctc_sequence_log_prob_batch(
        tea_lp,
        cand_pool,
        alpha_list,
        blank_index=blank_index,
        normalize_unicode=normalize_unicode,
    )
    tea_clps = dict(zip(cand_pool, tea_clps_list))
    core_set = {x for x in (anchor_txt, m3_txt, cas_txt, tea_txt) if x and x in tea_clps}
    anc_tea_lp = tea_clps[anchor_txt]
    filtered = [c for c in cand_pool if c in core_set or tea_clps[c] >= anc_tea_lp - 4.5]
    if len(filtered) < 2:
        return anchor_txt, 0.0

    stu_clps: dict[str, float] | None = None
    if rel_stu > 0.15 and stu_logits is not None:
        _, stu_lp = _to_probs_and_log_probs(stu_logits, temperature=1.0)
        stu_vals = ctc_sequence_log_prob_batch(
            stu_lp,
            filtered,
            alpha_list,
            blank_index=blank_index,
            normalize_unicode=normalize_unicode,
        )
        stu_clps = dict(zip(filtered, stu_vals))

    skep_clps: dict[str, float] | None = None
    if rel_skep > 0.15 and skep_logits is not None:
        _, skep_lp = _to_probs_and_log_probs(skep_logits, temperature=1.0)
        skep_vals = ctc_sequence_log_prob_batch(
            skep_lp,
            filtered,
            alpha_list,
            blank_index=blank_index,
            normalize_unicode=normalize_unicode,
        )
        skep_clps = dict(zip(filtered, skep_vals))

    eff_lm = _build_eff_lm(static_lm, book_lm, book_lm_w)
    w_stu = 0.30 * rel_stu
    w_skep = 0.40 * rel_skep
    book_cov = min(1.0, float(len(clusters.counts)) / 400.0) if clusters.counts else 0.0

    scored: list[tuple[float, str]] = []
    for c in filtered:
        ctc_s = (
            tea_clps[c]
            + (w_stu * stu_clps[c] if stu_clps is not None else 0.0)
            + (w_skep * skep_clps[c] if skep_clps is not None else 0.0)
        )
        lm_s = 0.22 * eff_lm.score_text(c) if eff_lm is not None else 0.0
        words = [w.strip(PUNCT_STRIP) for w, _, _ in word_spans(c) if len(w.strip(PUNCT_STRIP)) >= 2]
        lex_s = book_cov * sum(
            0.35 * min(2.0, math.log1p(clusters.count(w)))
            for w in words
            if clusters.count(w) >= 2
        )
        pen = (
            2.0 * compute_structural_penalty(c)
            + 2.5 * script_homoglyph_penalty(c, book_cyr)
            + 2.5 * digit_letter_mix_penalty(c, anchor_txt)
            + 12.0 * edge_punct_penalty(c, anchor_txt)
        )
        scored.append((float(ctc_s) + lm_s + lex_s - pen, c))

    scored.sort(key=lambda it: it[0], reverse=True)
    best_sc, best_txt = scored[0]
    if best_txt == anchor_txt:
        return anchor_txt, 0.0

    anchor_sc = next(sc for sc, c in scored if c == anchor_txt)
    anchor_bad = (compute_structural_penalty(anchor_txt) > 0.0) or (
        script_homoglyph_penalty(anchor_txt, book_cyr) > 0.0
    )
    best_clean = (
        compute_structural_penalty(best_txt) <= 0.0
        and script_homoglyph_penalty(best_txt, book_cyr) <= 0.0
        and digit_letter_mix_penalty(best_txt, anchor_txt) <= 0.0
    )
    req_margin = 0.25 if (anchor_bad and best_clean) else 0.65 * (1.0 + w_stu + w_skep)
    margin = float(best_sc - anchor_sc)
    if margin >= req_margin:
        return best_txt, margin
    return anchor_txt, 0.0
