"""Visual + lexical N-best checker and book-adaptive document prior for Typolith OCR."""

from __future__ import annotations

import gzip
import hashlib
import math
import re
import threading
import unicodedata
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Iterable, Sequence

from typolith.engines.decoder import CharNgramLM, BlendedCharLM, compute_structural_penalty
from typolith.ir.models import Hypothesis, LexicalEdit, LexicalEditSource, Page, TextLine

_WORD_SPAN_RE = re.compile(r"[^\W\d_]+", flags=re.UNICODE)
_LEXICON_CACHE_MAX = 16
_LEXICON_CACHE: "OrderedDict[tuple[str, int, int], CompactLexicon]" = OrderedDict()
_LEXICON_CACHE_LOCK = threading.Lock()


class _WordSpan:
    """Lightweight match-like wrapper for a Unicode-aware word span."""

    __slots__ = ("_text", "_start", "_end")

    def __init__(self, text: str, start: int, end: int) -> None:
        self._text = text
        self._start = start
        self._end = end

    def group(self, index: int = 0) -> str:
        if index != 0:
            raise IndexError("only group 0 is supported")
        return self._text[self._start : self._end]

    def start(self) -> int:
        return self._start

    def end(self) -> int:
        return self._end


def _iter_word_spans(text: str) -> list[_WordSpan]:
    """Scan ``text`` into word spans, keeping combining marks attached to their base."""
    spans: list[_WordSpan] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch.isalpha() and unicodedata.category(ch) not in ("Mn", "Me"):
            start = i
            i += 1
            while i < n:
                ch2 = text[i]
                if ch2.isalpha() or unicodedata.category(ch2) in ("Mn", "Me"):
                    i += 1
                else:
                    break
            spans.append(_WordSpan(text, start, i))
        else:
            i += 1
    return spans


def _levenshtein(a: str, b: str, max_dist: int | None = None) -> int:
    """Compute Levenshtein edit distance with an optional early cutoff."""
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
        ch_b = b[j - 1]
        cur = [j]
        row_min = j
        for i in range(1, la + 1):
            cost = 0 if a[i - 1] == ch_b else 1
            val = min(prev[i] + 1, cur[i - 1] + 1, prev[i - 1] + cost)
            cur.append(val)
            if val < row_min:
                row_min = val
        if max_dist is not None and row_min > max_dist:
            return max_dist + 1
        prev = cur
    return prev[la]


def _combining_marks_count(word: str) -> int:
    nfd = unicodedata.normalize("NFD", word)
    return sum(1 for ch in nfd if unicodedata.category(ch) == "Mn")


def _match_casing(orig: str, replacement: str) -> str:
    """Preserve obvious title/upper casing of ``orig`` when the candidate dropped it."""
    if not orig or not replacement:
        return replacement
    if orig.isupper() and not replacement.isupper():
        return replacement.upper()
    if orig[:1].isupper() and orig[1:].islower() and not replacement[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


class CompactLexicon:
    """Compact case-folded word frequency table for visually grounded post-checking."""

    def __init__(self, counts: dict[str, int] | None = None) -> None:
        self._counts: dict[str, int] = {}
        self._total: int = 0
        if counts:
            for raw_word, freq in counts.items():
                w = unicodedata.normalize("NFC", str(raw_word)).strip().casefold()
                f = int(freq)
                if w and f > 0:
                    self._counts[w] = self._counts.get(w, 0) + f
            self._total = sum(self._counts.values())
        self._denom = float(max(100, self._total)) + 0.5 * float(max(1000, len(self._counts)))

    @classmethod
    def from_counts(cls, counts: dict[str, int]) -> "CompactLexicon":
        return cls(counts)

    @classmethod
    def from_texts(cls, texts: Iterable[str], *, min_word_len: int = 2) -> "CompactLexicon":
        ctr: Counter[str] = Counter()
        for line in texts:
            norm = unicodedata.normalize("NFC", str(line))
            for m in _iter_word_spans(norm):
                w = unicodedata.normalize("NFC", m.group(0)).strip().casefold()
                base_len = sum(1 for c in w if unicodedata.category(c) not in ("Mn", "Me"))
                if base_len >= min_word_len:
                    ctr[w] += 1
        return cls(dict(ctr))

    def frequency(self, word: str) -> int:
        key = unicodedata.normalize("NFC", word).strip().casefold()
        return self._counts.get(key, 0)

    def contains(self, word: str) -> bool:
        return self.frequency(word) > 0

    def log_prior(self, word: str) -> float:
        freq = self.frequency(word)
        return math.log((float(freq) + 0.5) / self._denom)

    def save(self, path: Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"{word}\t{freq}\n"
            for word, freq in sorted(self._counts.items(), key=lambda kv: (-kv[1], kv[0]))
        ]
        body = "".join(lines)
        if out.name.endswith(".gz"):
            with gzip.open(out, "wt", encoding="utf-8") as fh:
                fh.write(body)
        else:
            out.write_text(body, encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: Path) -> "CompactLexicon":
        resolved = Path(path).resolve()
        st = resolved.stat()
        key = (str(resolved), st.st_mtime_ns, st.st_size)
        with _LEXICON_CACHE_LOCK:
            hit = _LEXICON_CACHE.get(key)
            if hit is not None:
                _LEXICON_CACHE.move_to_end(key)
                return hit

        counts: dict[str, int] = {}
        opener = gzip.open if resolved.name.endswith(".gz") else open
        with opener(resolved, "rt", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                word = unicodedata.normalize("NFC", parts[0]).strip().casefold()
                try:
                    freq = int(parts[1])
                except ValueError:
                    continue
                if word and freq > 0:
                    counts[word] = counts.get(word, 0) + freq
        lex = cls(counts)
        with _LEXICON_CACHE_LOCK:
            _LEXICON_CACHE[key] = lex
            _LEXICON_CACHE.move_to_end(key)
            while len(_LEXICON_CACHE) > _LEXICON_CACHE_MAX:
                _LEXICON_CACHE.popitem(last=False)
        return lex


class DocumentLexiconPrior:
    """Zero-weight session lexicon accumulating high-confidence words within the current book."""

    def __init__(
        self,
        *,
        min_word_len: int = 3,
        min_line_conf: float = 0.94,
        min_char_conf: float = 0.85,
        min_count_to_activate: int = 2,
    ) -> None:
        self.min_word_len = max(2, int(min_word_len))
        self.min_line_conf = float(min_line_conf)
        self.min_char_conf = float(min_char_conf)
        self.min_count_to_activate = max(1, int(min_count_to_activate))
        self._counts: Counter[str] = Counter()
        self._lock = threading.RLock()

    def observe_line(
        self,
        text: str,
        mean_conf: float,
        min_char_conf: float,
        *,
        verified: bool = False,
    ) -> None:
        if not text:
            return
        if not verified and (
            mean_conf < self.min_line_conf or min_char_conf < self.min_char_conf
        ):
            return
        norm = unicodedata.normalize("NFC", text)
        weight = 2 if verified else 1
        words: list[str] = []
        for m in _iter_word_spans(norm):
            w = m.group(0)
            if len(w) < self.min_word_len:
                continue
            if compute_structural_penalty(w) > 0.0:
                continue
            words.append(w.casefold())
        if not words:
            return
        with self._lock:
            for w in words:
                self._counts[w] += weight

    def observe_page(self, page: Page) -> None:
        for reg in page.regions:
            for ln in reg.lines:
                if ln.status == "verified" and ln.text:
                    self.observe_line(ln.text, 1.0, 1.0, verified=True)

    def count(self, word: str) -> int:
        key = unicodedata.normalize("NFC", word).strip().casefold()
        with self._lock:
            return int(self._counts.get(key, 0))

    def bonus(self, word: str) -> float:
        cnt = self.count(word)
        if cnt < self.min_count_to_activate:
            return 0.0
        return min(2.4, 1.25 * math.log1p(float(cnt)))


class VisualLexicalChecker:
    """Visually grounded N-best checker combining CTC candidates, lexicon, LM, and document prior."""

    def __init__(
        self,
        *,
        lexicon: CompactLexicon | None = None,
        char_lm: CharNgramLM | BlendedCharLM | None = None,
        doc_prior: DocumentLexiconPrior | None = None,
        uncertain_char_conf: float = 0.82,
        max_visual_drop: float = 2.2,
        min_score_gain: float = 1.2,
        max_edit_distance: int = 2,
        lexicon_weight: float = 0.45,
        lm_weight: float = 0.25,
    ) -> None:
        self.lexicon = lexicon
        self.char_lm = char_lm
        self.doc_prior = doc_prior
        self.uncertain_char_conf = float(uncertain_char_conf)
        self.max_visual_drop = float(max_visual_drop)
        self.min_score_gain = float(min_score_gain)
        self.max_edit_distance = max(1, int(max_edit_distance))
        self.lexicon_weight = float(lexicon_weight)
        self.lm_weight = float(lm_weight)

    def _word_lex_score(self, word: str) -> float:
        if self.lexicon is None:
            return 0.0
        return self.lexicon_weight * self.lexicon.log_prior(word)

    def _word_doc_score(self, word: str) -> float:
        if self.doc_prior is None:
            return 0.0
        return self.doc_prior.bonus(word)

    def _word_lm_score(self, left_ctx: str, word: str, right_ctx: str) -> float:
        if self.char_lm is None or self.lm_weight <= 0.0:
            return 0.0
        snippet = f"{left_ctx[-6:]}{word}{right_ctx[:6]}"
        return self.lm_weight * self.char_lm.score_text(snippet)

    def check_line(
        self,
        base_text: str,
        char_confs: Sequence[float] | None,
        candidates: Sequence[tuple[str, float]],
    ) -> tuple[str, list[LexicalEdit]]:
        """Evaluate uncertain word spans against CTC N-best candidates and return updated text + edits."""
        if not base_text or len(candidates) < 2:
            return base_text, []

        norm_base = unicodedata.normalize("NFC", base_text)
        has_confs = char_confs is not None and len(char_confs) == len(norm_base)
        base_penalty = compute_structural_penalty(norm_base)
        if has_confs and base_penalty <= 0.0:
            if all(float(c) >= self.uncertain_char_conf for c in char_confs):  # type: ignore[arg-type]
                return norm_base, []

        word_matches = _iter_word_spans(norm_base)
        if not word_matches:
            return norm_base, []
        base_words = [m.group(0) for m in word_matches]

        best_base_lp = None
        for c_txt, c_lp in candidates:
            if unicodedata.normalize("NFC", c_txt) == norm_base:
                lp_f = float(c_lp)
                if best_base_lp is None or lp_f > best_base_lp:
                    best_base_lp = lp_f
        if best_base_lp is None:
            best_base_lp = float(candidates[0][1])

        # Collect visually grounded alternatives strictly from CTC N-best lattice
        import difflib

        word_alts: list[dict[str, float]] = [{} for _ in base_words]
        span_alts: dict[tuple[int, int], dict[str, float]] = {}
        for cand_text, cand_lp in candidates:
            norm_cand = unicodedata.normalize("NFC", cand_text)
            if norm_cand == norm_base:
                continue
            vis_delta = float(cand_lp) - float(best_base_lp)
            if vis_delta < -self.max_visual_drop:
                continue
            cand_words = [m.group(0) for m in _iter_word_spans(norm_cand)]
            if not cand_words:
                continue
            if len(base_words) == 1 and len(cand_words) == 1:
                alt = cand_words[0]
                if alt != base_words[0]:
                    prev = word_alts[0].get(alt)
                    if prev is None or vis_delta > prev:
                        word_alts[0][alt] = vis_delta
                continue

            sm = difflib.SequenceMatcher(a=base_words, b=cand_words, autojunk=False)
            for tag, i1, i2, j1, j2 in sm.get_opcodes():
                if tag == "replace" and (i2 - i1) == (j2 - j1):
                    for k in range(i2 - i1):
                        bw_idx = i1 + k
                        alt = cand_words[j1 + k]
                        if alt != base_words[bw_idx]:
                            prev = word_alts[bw_idx].get(alt)
                            if prev is None or vis_delta > prev:
                                word_alts[bw_idx][alt] = vis_delta
                elif tag == "replace" and (i2 - i1) == 1 and (j2 - j1) == 2:
                    joined = cand_words[j1] + cand_words[j1 + 1]
                    if _levenshtein(base_words[i1].casefold(), joined.casefold(), 1) <= 1:
                        alt_span = f"{cand_words[j1]} {cand_words[j1 + 1]}"
                        bucket = span_alts.setdefault((i1, i2), {})
                        prev = bucket.get(alt_span)
                        if prev is None or vis_delta > prev:
                            bucket[alt_span] = vis_delta
                elif tag == "replace" and (i2 - i1) == 2 and (j2 - j1) == 1:
                    gap = norm_base[word_matches[i1].end() : word_matches[i1 + 1].start()]
                    if gap.strip() == "":
                        joined = base_words[i1] + base_words[i1 + 1]
                        if _levenshtein(joined.casefold(), cand_words[j1].casefold(), 1) <= 1:
                            alt_span = cand_words[j1]
                            bucket = span_alts.setdefault((i1, i2), {})
                            prev = bucket.get(alt_span)
                            if prev is None or vis_delta > prev:
                                bucket[alt_span] = vis_delta

        if not any(word_alts) and not span_alts:
            return norm_base, []

        # Span replacements map (start_word_idx, end_word_idx) -> (replacement_str, src, vis_delta, gain)
        chosen_spans: dict[tuple[int, int], tuple[str, LexicalEditSource, float, float]] = {}
        used_word_indices: set[int] = set()

        for (i1, i2), alts in span_alts.items():
            if not alts or any(idx in used_word_indices for idx in range(i1, i2)):
                continue
            orig_span = norm_base[word_matches[i1].start() : word_matches[i2 - 1].end()]
            span_start = word_matches[i1].start()
            span_end = word_matches[i2 - 1].end()
            orig_parts = [base_words[idx] for idx in range(i1, i2)]
            if any(len(w) < 2 for w in orig_parts):
                continue
            orig_penalty = compute_structural_penalty(orig_span)
            is_uncertain = orig_penalty > 0.0 or not has_confs or any(
                float(char_confs[pos]) < self.uncertain_char_conf  # type: ignore[index]
                for pos in range(span_start, span_end)
            )
            if not is_uncertain:
                continue

            left_ctx = norm_base[max(0, span_start - 8) : span_start]
            right_ctx = norm_base[span_end : min(len(norm_base), span_end + 8)]
            orig_lex = sum(self._word_lex_score(w) for w in orig_parts)
            orig_doc = sum(self._word_doc_score(w) for w in orig_parts)
            orig_lm = self._word_lm_score(left_ctx, orig_span, right_ctx)

            best_span: tuple[str, LexicalEditSource, float, float] | None = None
            for alt_raw, vis_delta in alts.items():
                alt_parts = alt_raw.split()
                if not alt_parts or any(len(w) < 2 for w in alt_parts):
                    continue
                alt_matched = [_match_casing(orig_parts[min(k, len(orig_parts) - 1)], ap) for k, ap in enumerate(alt_parts)]
                alt_str = " ".join(alt_matched)
                if alt_str == orig_span:
                    continue
                lex_ok = all(self.lexicon is not None and self.lexicon.frequency(w) > 0 for w in alt_matched)
                doc_ok = all(self.doc_prior is not None and self.doc_prior.bonus(w) > 0.0 for w in alt_matched)
                if not (lex_ok or doc_ok):
                    continue

                lex_delta = sum(self._word_lex_score(w) for w in alt_matched) - orig_lex
                doc_delta = sum(self._word_doc_score(w) for w in alt_matched) - orig_doc
                lm_delta = self._word_lm_score(left_ctx, alt_str, right_ctx) - orig_lm
                pen_delta = orig_penalty - compute_structural_penalty(alt_str)

                evidence_sum = max(0.0, lex_delta) + max(0.0, doc_delta) + max(0.0, lm_delta) + max(0.0, pen_delta)
                if evidence_sum <= 0.25:
                    continue
                gain = float(vis_delta) + lex_delta + doc_delta + lm_delta + pen_delta
                if gain < self.min_score_gain:
                    continue

                if doc_delta >= lex_delta and doc_delta >= lm_delta and doc_delta > 0.0:
                    src: LexicalEditSource = "doc_prior"
                elif lex_delta >= lm_delta and lex_delta > 0.0:
                    src = "lexicon"
                else:
                    src = "lm"

                if best_span is None or gain > best_span[3]:
                    best_span = (alt_str, src, float(vis_delta), float(gain))

            if best_span is not None:
                chosen_spans[(i1, i2)] = best_span
                used_word_indices.update(range(i1, i2))

        for w_idx, m in enumerate(word_matches):
            if w_idx in used_word_indices:
                continue
            alts = word_alts[w_idx]
            if not alts:
                continue
            orig_word = m.group(0)
            if len(orig_word) < 2:
                continue
            w_start, w_end = m.start(), m.end()
            orig_penalty = compute_structural_penalty(orig_word)
            is_uncertain = orig_penalty > 0.0
            if not is_uncertain and has_confs:
                is_uncertain = any(
                    float(char_confs[pos]) < self.uncertain_char_conf  # type: ignore[index]
                    for pos in range(w_start, w_end)
                )
            elif not has_confs:
                is_uncertain = True
            if not is_uncertain:
                continue

            left_ctx = norm_base[max(0, w_start - 8) : w_start]
            right_ctx = norm_base[w_end : min(len(norm_base), w_end + 8)]

            orig_lex = self._word_lex_score(orig_word)
            orig_doc = self._word_doc_score(orig_word)
            orig_lm = self._word_lm_score(left_ctx, orig_word, right_ctx)
            orig_marks = _combining_marks_count(orig_word)
            orig_freq = self.lexicon.frequency(orig_word) if self.lexicon is not None else 0

            best_choice: tuple[str, LexicalEditSource, float, float] | None = None
            for alt_raw, vis_delta in alts.items():
                alt = _match_casing(orig_word, alt_raw)
                if alt == orig_word:
                    continue
                if len(orig_word) == 2:
                    strong_lex = self.lexicon is not None and self.lexicon.frequency(alt) >= 10
                    strong_doc = self.doc_prior is not None and self.doc_prior.bonus(alt) > 0.5
                    if not (strong_lex or strong_doc):
                        continue
                if _levenshtein(orig_word.casefold(), alt.casefold(), self.max_edit_distance) > self.max_edit_distance:
                    continue
                alt_marks = _combining_marks_count(alt)
                if alt_marks < orig_marks:
                    doc_ok = self.doc_prior is not None and self.doc_prior.bonus(alt) > 0.5
                    lex_ok = self.lexicon is not None and self.lexicon.frequency(alt) > 0 and orig_freq == 0
                    if not (vis_delta > -0.3 and (doc_ok or lex_ok)):
                        continue

                lex_delta = self._word_lex_score(alt) - orig_lex
                doc_delta = self._word_doc_score(alt) - orig_doc
                lm_delta = self._word_lm_score(left_ctx, alt, right_ctx) - orig_lm
                pen_delta = orig_penalty - compute_structural_penalty(alt)

                # Must have positive lexical/doc/LM/structural signal to override CTC top-1
                evidence_sum = max(0.0, lex_delta) + max(0.0, doc_delta) + max(0.0, lm_delta) + max(0.0, pen_delta)
                if evidence_sum <= 0.25:
                    continue

                gain = float(vis_delta) + lex_delta + doc_delta + lm_delta + pen_delta
                if gain < self.min_score_gain:
                    continue

                if doc_delta >= lex_delta and doc_delta >= lm_delta and doc_delta > 0.0:
                    src = "doc_prior"
                elif lex_delta >= lm_delta and lex_delta > 0.0:
                    src = "lexicon"
                else:
                    src = "lm"

                if best_choice is None or gain > best_choice[3]:
                    best_choice = (alt, src, float(vis_delta), float(gain))

            if best_choice is not None:
                chosen_spans[(w_idx, w_idx + 1)] = best_choice
                used_word_indices.add(w_idx)

        if not chosen_spans:
            return norm_base, []

        span_by_start = {start_idx: (end_idx, repl_info) for (start_idx, end_idx), repl_info in chosen_spans.items()}
        out_parts: list[str] = []
        edits: list[LexicalEdit] = []
        cursor = 0
        out_len = 0
        w_idx = 0
        while w_idx < len(word_matches):
            m = word_matches[w_idx]
            w_start = m.start()
            if w_start > cursor:
                gap = norm_base[cursor:w_start]
                out_parts.append(gap)
                out_len += len(gap)
            if w_idx in span_by_start:
                end_idx, (repl, src, vis_delta, gain) = span_by_start[w_idx]
                span_end = word_matches[end_idx - 1].end()
                orig_span = norm_base[w_start:span_end]
                edits.append(
                    LexicalEdit(
                        offset=out_len,
                        length=len(repl),
                        original=orig_span,
                        replacement=repl,
                        source=src,
                        visual_delta=round(vis_delta, 4),
                        score_gain=round(gain, 4),
                    )
                )
                out_parts.append(repl)
                out_len += len(repl)
                cursor = span_end
                w_idx = end_idx
            else:
                orig_word = m.group(0)
                out_parts.append(orig_word)
                out_len += len(orig_word)
                cursor = m.end()
                w_idx += 1

        if cursor < len(norm_base):
            out_parts.append(norm_base[cursor:])

        new_text = unicodedata.normalize("NFC", "".join(out_parts))
        return new_text, edits


def revert_lexical_edit(line: TextLine, edit_index: int | None = None) -> TextLine:
    """Revert either a single lexical checker edit or all lexical edits on a TextLine."""
    updated = line.model_copy(deep=True)
    if edit_index is None:
        raw_hyp: Hypothesis | None = None
        for h in updated.hypotheses:
            if h.source == "optical_alt" and h.model_id and h.model_id.endswith(":optical_raw"):
                raw_hyp = h
                break
        if raw_hyp is not None:
            updated.text = raw_hyp.text
            if raw_hyp.conf is not None:
                updated.conf = raw_hyp.conf
            updated.hypotheses = [
                h
                for h in updated.hypotheses
                if not (h.source == "optical_alt" and h.model_id and h.model_id.endswith(":optical_raw"))
            ]
        elif updated.lexical_edits:
            cur = updated.text
            for ed in sorted(updated.lexical_edits, key=lambda e: e.offset, reverse=True):
                end = ed.offset + ed.length
                if 0 <= ed.offset <= end <= len(cur) and cur[ed.offset:end] == ed.replacement:
                    cur = cur[: ed.offset] + ed.original + cur[end:]
            updated.text = unicodedata.normalize("NFC", cur)
        updated.lexical_edits = []
        return updated

    if edit_index < 0 or edit_index >= len(updated.lexical_edits):
        raise IndexError(f"Lexical edit index out of range: {edit_index}")

    ed = updated.lexical_edits[edit_index]
    cur = updated.text
    end = ed.offset + ed.length
    if not (0 <= ed.offset <= end <= len(cur)) or cur[ed.offset:end] != ed.replacement:
        raise ValueError(
            f"Cannot revert lexical edit at {ed.offset}:{end}; expected {ed.replacement!r}, got {cur[ed.offset:end]!r}"
        )

    delta = len(ed.original) - len(ed.replacement)
    updated.text = unicodedata.normalize("NFC", cur[: ed.offset] + ed.original + cur[end:])
    remaining: list[LexicalEdit] = []
    for idx, other in enumerate(updated.lexical_edits):
        if idx == edit_index:
            continue
        adj = other.model_copy(deep=True)
        if adj.offset > ed.offset:
            adj.offset = max(0, adj.offset + delta)
        remaining.append(adj)
    updated.lexical_edits = remaining
    return updated
