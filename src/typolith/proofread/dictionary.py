"""Structured dictionary entry parser (headwords, variants, grammar labels, senses, citations, cross-refs)."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from typolith.ir.models import ColorSpan, Page, TextLine
from typolith.ir.text import normalize_text_and_spans
from typolith.proofread.dictionary_engine import (
    detect_apparatus_line_ids,
    detect_dictionary_headwords_advanced,
)
from typolith.proofread.dictionary_overrides import resolve_effective_dictionary_options
from typolith.proofread.structure import (
    _BREAK_HYPHENS,
    _is_letter,
    _strip_combining,
    build_book_vocabulary,
    join_region_lines_dehyphenated,
    resolve_alphabet_profile,
)

if TYPE_CHECKING:
    from typolith.storage.project import TypolithProject

_SKIP_REGION_TYPES = frozenset({"header", "page-number", "footnote", "ornament", "separator"})

_GRAMMAR_LABELS = frozenset(
    {
        "м.",
        "ж.",
        "ср.",
        "с.",
        "мн.",
        "ед.",
        "дв.",
        "гл.",
        "д.",
        "возвр.",
        "стр.",
        "прил.",
        "нар.",
        "нареч.",
        "предл.",
        "союз.",
        "межд.",
        "мест.",
        "числ.",
        "прич.",
        "деепр.",
        "несов.",
        "сов.",
        "безл.",
        "стар.",
        "церк.",
        "ц.-сл.",
        "церк.-слав.",
        "слав.",
        "прост.",
        "обл.",
        "перен.",
        "устар.",
        "книжн.",
        "разг.",
        "бран.",
        "наз.",
        "прым.",
        "прысл.",
        "дзеясл.",
        "займ.",
        "ліч.",
        "прыназ.",
        "злуч.",
        "часц.",
        "выкл.",
        "пабочн.",
        "ім.",
        "род.",
        "дат.",
        "він.",
        "твор.",
        "нескл.",
        "безас.",
        "іст.",
        "гіст.",
        "дзс.",
        "перан.",
        "месн.",
        "меск.",
        "адз.",
        "зб.",
        "абл.",
        "уст.",
        "разм.",
        "кніжн.",
        "царк.",
        # Latin & Ancient Greek grammatical labels
        "f.",
        "m.",
        "n.",
        "adj.",
        "adv.",
        "prep.",
        "praep.",
        "conj.",
        "pron.",
        "part.",
        "v.",
        "verb.",
        "subst.",
        "gen.",
        "dat.",
        "acc.",
        "nom.",
        "pl.",
        "sg.",
        "indecl.",
        "ἀρσ.",
        "θηλ.",
        "οὐδ.",
        "ἐπίθ.",
        "ἐπίρ.",
        "ῥῆμ.",
        "πρόθ.",
        "σύνδ.",
        "ἀντ.",
        "πληθ.",
        "ἑν.",
    }
)

_CROSS_REF_MARKERS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "то же, что",
        re.compile(
            r"(?<![^\W\d_])(то\s+же,?\s+что(?:\s+и)?)\s+([^\s,;:.!?()«»„“]+)",
            re.IGNORECASE | re.UNICODE,
        ),
    ),
    (
        "тое, што і",
        re.compile(
            r"(?<![^\W\d_])(тое,?\s+што\s+(?:і|и)|тое\s+ж,?\s+што(?:\s+і|и)?)\s+([^\s,;:.!?()«»„“]+)",
            re.IGNORECASE | re.UNICODE,
        ),
    ),
    (
        "т. ж.",
        re.compile(
            r"(?<![^\W\d_])(т\.\s*ж\.)\s+([^\s,;:.!?()«»„“]+)",
            re.IGNORECASE | re.UNICODE,
        ),
    ),
    (
        "см.",
        re.compile(
            r"(?<![^\W\d_])(см\.|смотри)\s+([^\s,;:.!?()«»„“]+)",
            re.IGNORECASE | re.UNICODE,
        ),
    ),
    (
        "параўн.",
        re.compile(
            r"(?<![^\W\d_])(параўн\.)\s+([^\s,;:.!?()«»„“]+)",
            re.IGNORECASE | re.UNICODE,
        ),
    ),
    (
        "ср.",
        re.compile(
            r"(?<![^\W\d_])(ср\.)\s+([^\s,;:.!?()«»„“]+)",
            re.IGNORECASE | re.UNICODE,
        ),
    ),
    (
        "гл.",
        re.compile(
            r"(?<![^\W\d_])(гл\.)\s+([^\s,;:.!?()«»„“]+)",
            re.IGNORECASE | re.UNICODE,
        ),
    ),
    (
        "cf.",
        re.compile(
            r"(?<![^\W\d_])(cf\.|vid\.|s\.v\.)\s+([^\s,;:.!?()«»„“]+)",
            re.IGNORECASE | re.UNICODE,
        ),
    ),
    (
        "πβ.",
        re.compile(
            r"(?<![^\W\d_])(πβ\.|ἰδ\.|ὅρ\.)\s+([^\s,;:.!?()«»„“]+)",
            re.IGNORECASE | re.UNICODE,
        ),
    ),
)

_SENSE_SPLIT_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s.;:—–-]))"
    r"(?:"
    r"(?P<arab>[1-9]\d?)[.)](?=\s)"
    r"|(?P<roman>(?:[XХ]{1,3}(?:[IІ][XХ]|[IІ]V|V?[IІ]{0,3})?|[IІ][XХ]|[IІ]V|V[IІ]{0,3}|[IІ]{1,3}))\.(?=\s)"
    r"|(?P<sep>\|\||◆|◊)"
    r")"
)

_QUOTE_RE = re.compile(r"(?:«([^»]+)»|„([^“]+)“)")
_PAREN_SIGIL_RE = re.compile(r"\(([^()]{2,120})\)")
_LEADING_GRAM_RE = re.compile(r"^([^\s,;()]+)(?:[\s,;]+|$)")
_LEADING_VARIANT_RE = re.compile(
    r"^\s*,\s*([^\s,;:.!?()«»„“]+(?:\s*[-–]\s*[^\s,;:.!?()«»„“]+)?)"
)


def _norm_key(text: str) -> str:
    return _strip_combining(unicodedata.normalize("NFC", text)).lower().strip()


def _is_grammar_token(tok: str) -> bool:
    norm = _norm_key(tok)
    if norm in _GRAMMAR_LABELS:
        return True
    if not norm.endswith(".") and f"{norm}." in _GRAMMAR_LABELS:
        # Match bare abbreviations only when followed by dot or already complete
        return norm in {"союз", "прил", "гл", "нар", "наз", "прым", "прысл"}
    return False


def _canonical_grammar_label(tok: str) -> str:
    norm = _norm_key(tok)
    if not norm.endswith(".") and f"{norm}." in _GRAMMAR_LABELS:
        return f"{norm}."
    return norm


def _match_grammar_token_at(text: str, *, allow_crossref_ambig: bool = True) -> tuple[str, int] | None:
    stripped = text.lstrip(" \t,;")
    lead_len = len(text) - len(stripped)
    if not stripped:
        return None
    m = _LEADING_GRAM_RE.match(stripped)
    if not m:
        return None
    raw_tok = m.group(1)
    norm_tok = _canonical_grammar_label(raw_tok)
    if not _is_grammar_token(raw_tok):
        return None

    # Disambiguate "гл. <target>" (Belarusian "гляди" = see) from "гл. д." (verb)
    after = stripped[len(raw_tok) :]
    if norm_tok == "гл.":
        if allow_crossref_ambig:
            next_m = _LEADING_GRAM_RE.match(after.lstrip(" \t,;"))
            if next_m and _is_grammar_token(next_m.group(1)):
                return norm_tok, lead_len + len(raw_tok)
            if after.lstrip().startswith(("(", ",")) or not after.strip():
                return norm_tok, lead_len + len(raw_tok)
            return None

    # Disambiguate "ср. БЛАГОСТЬ" (compare) from "ср." (neuter gender)
    if norm_tok == "ср." and allow_crossref_ambig:
        after_l = after.lstrip(" \t")
        if raw_tok[:1].isupper() and after_l and after_l[:1].isupper():
            return None

    return norm_tok, lead_len + len(raw_tok)


def _extract_variants_and_grammar(
    after_headword: str,
    *,
    resolved_profile: str,
) -> tuple[list[str], list[str], str]:
    """Parse morphological/spelling variants and leading grammar/register labels."""
    variants: list[str] = []
    grammar_labels: list[str] = []
    cur = after_headword

    # 1. Collect comma-separated variant tokens directly after the headword
    while len(variants) < 5:
        m_var = _LEADING_VARIANT_RE.match(cur)
        if not m_var:
            break
        cand = unicodedata.normalize("NFC", m_var.group(1).strip())
        if _is_grammar_token(cand):
            break
        if not any(_is_letter(ch) for ch in cand):
            break
        rest = cur[m_var.end() :]
        rest_l = rest.lstrip()
        has_more_comma = rest_l.startswith(",")
        has_grammar_next = _match_grammar_token_at(
            rest, allow_crossref_ambig=(resolved_profile != "cu-synodal")
        ) is not None
        # Variant is followed either by another comma, or by a grammar label, or hyphen/paren
        if has_more_comma or has_grammar_next:
            variants.append(cand)
            cur = rest
            continue
        break

    # 2. Collect chain of grammar & register abbreviations (e.g. "с. ж.", "прил. стар.")
    cur = cur.lstrip(" \t,")
    for _ in range(8):
        # Stop if a cross-ref marker ("гл." in Belarusian, "см.", "ср." before capital lemma) starts immediately
        if grammar_labels and _norm_key(cur[:6]).startswith(("см.", "ср.", "пара")):
            nxt = cur.split(None, 2)
            if len(nxt) >= 2 and _norm_key(nxt[0]) == "ср." and nxt[1][:1].isupper():
                break
        matched = _match_grammar_token_at(
            cur,
            allow_crossref_ambig=True,
        )
        if matched is None:
            break
        label, consumed = matched
        grammar_labels.append(label)
        cur = cur[consumed:].lstrip(" \t,")

    return variants, grammar_labels, cur.strip()


def _outside_parens_intervals(text: str) -> list[tuple[int, int]]:
    """Return index intervals that are outside parentheses and quote spans."""
    spans: list[tuple[int, int]] = []
    depth = 0
    in_quote: str | None = None
    seg_start: int | None = 0
    for idx, ch in enumerate(text):
        if in_quote is None:
            if ch in {"(", "«", "„"}:
                if depth == 0 and seg_start is not None:
                    spans.append((seg_start, idx))
                    seg_start = None
                if ch == "(":
                    depth += 1
                else:
                    in_quote = "»" if ch == "«" else "“"
            elif ch == ")" and depth > 0:
                depth -= 1
                if depth == 0 and seg_start is None:
                    seg_start = idx + 1
        else:
            if ch == in_quote:
                in_quote = None
                if depth == 0 and seg_start is None:
                    seg_start = idx + 1
    if depth == 0 and in_quote is None and seg_start is not None and seg_start <= len(text):
        spans.append((seg_start, len(text)))
    return spans


def _is_probable_sigil(inner: str) -> bool:
    txt = inner.strip()
    if len(txt) < 2:
        return False
    has_digit = any(ch.isdigit() for ch in txt)
    has_abbr_dot = "." in txt and any(_is_letter(ch) for ch in txt)
    has_roman_comma = bool(re.search(r"\b[IVXLCDM]{1,6}\b\s*,", txt))
    return has_digit or has_abbr_dot or has_roman_comma


def _extract_citations(sense_text: str) -> list[dict[str, str | None]]:
    """Extract quoted examples and parenthetical scholarly source sigils from a sense."""
    citations: list[dict[str, str | None]] = []
    claimed_sigil_spans: set[tuple[int, int]] = set()

    for m in _QUOTE_RE.finditer(sense_text):
        quote = unicodedata.normalize("NFC", (m.group(1) or m.group(2) or "")).strip()
        if not quote:
            continue
        source: str | None = None
        tail = sense_text[m.end() :]
        m_sig = re.match(r"^\s*\(([^()]{2,120})\)", tail)
        if m_sig and _is_probable_sigil(m_sig.group(1)):
            source = unicodedata.normalize("NFC", m_sig.group(1)).strip()
            s0 = m.end() + m_sig.start(1) - 1
            s1 = m.end() + m_sig.end()
            claimed_sigil_spans.add((s0, s1))
        citations.append({"quote": quote, "source": source})

    for m in _PAREN_SIGIL_RE.finditer(sense_text):
        span = (m.start(), m.end())
        if any(not (span[1] <= cs or span[0] >= ce) for cs, ce in claimed_sigil_spans):
            continue
        inner = unicodedata.normalize("NFC", m.group(1)).strip()
        if not _is_probable_sigil(inner):
            continue
        prefix = sense_text[: m.start()].rstrip()
        # Take clause after the last sentence/clause boundary as context quote
        last_sep = max(prefix.rfind("."), prefix.rfind(";"), prefix.rfind(":"))
        snippet = prefix[last_sep + 1 :].strip(" \t—–-")
        citations.append({"quote": snippet, "source": inner})

    return citations


def _split_senses(body_text: str) -> list[dict[str, Any]]:
    """Split an entry body into numbered/delimited senses with definitions and citations."""
    clean = body_text.strip()
    if not clean:
        return [{"index": "1", "definition": "", "citations": [], "raw_text": ""}]

    outside = _outside_parens_intervals(clean)

    def _is_outside(pos: int) -> bool:
        return any(a <= pos < b for a, b in outside)

    splits: list[tuple[int, int, str]] = []
    for m in _SENSE_SPLIT_RE.finditer(clean):
        if not _is_outside(m.start()):
            continue
        sep_tok = m.group("sep")
        marker_label = (
            m.group("arab")
            or m.group("roman")
            or (sep_tok if sep_tok == "◊" else "||")
        )
        splits.append((m.start(), m.end(), marker_label))

    # Ignore stray single Roman numeral inside prose unless followed by another or at start
    if len(splits) == 1 and splits[0][2] not in {"||", "◊", "1", "I"} and splits[0][0] > 0:
        splits = []

    if not splits:
        return [
            {
                "index": "1",
                "definition": clean,
                "citations": _extract_citations(clean),
                "raw_text": clean,
            }
        ]

    senses_out: list[dict[str, Any]] = []
    first_start = splits[0][0]
    if first_start > 0:
        lead_chunk = clean[:first_start].strip(" \t;")
        if lead_chunk and any(_is_letter(ch) for ch in lead_chunk):
            senses_out.append(
                {
                    "index": "0",
                    "definition": lead_chunk,
                    "citations": _extract_citations(lead_chunk),
                    "raw_text": lead_chunk,
                }
            )

    seq_num = 1
    for idx, (_ms, me, label) in enumerate(splits):
        end_pos = splits[idx + 1][0] if idx + 1 < len(splits) else len(clean)
        chunk = clean[me:end_pos].strip()
        if not chunk:
            continue
        if label == "||":
            sense_idx = str(seq_num)
            seq_num += 1
        elif label == "◊":
            sense_idx = "◊"
        else:
            sense_idx = label
            if label.isdigit():
                seq_num = int(label) + 1
        senses_out.append(
            {
                "index": sense_idx,
                "definition": chunk,
                "citations": _extract_citations(chunk),
                "raw_text": clean[splits[idx][0] : end_pos].strip(),
            }
        )

    if not senses_out:
        return [
            {
                "index": "1",
                "definition": clean,
                "citations": _extract_citations(clean),
                "raw_text": clean,
            }
        ]
    return senses_out


def _extract_cross_refs(
    body_text: str,
    *,
    resolved_profile: str,
    grammar_labels: list[str],
) -> tuple[list[dict[str, str]], bool]:
    """Detect cross-reference targets and whether the entry is purely a cross-reference."""
    refs: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    outside = _outside_parens_intervals(body_text)

    for canonical_marker, pat in _CROSS_REF_MARKERS:
        # "гл." is grammar (verb) when not in Belarusian unless it stands cleanly at start/alone
        if canonical_marker == "гл." and resolved_profile not in {"belarusian-hist"}:
            # Allow "гл." in other profiles only if it sits right at body start followed by non-grammar word & short entry
            if grammar_labels:
                continue
        for m in pat.finditer(body_text):
            if not any(a <= m.start() < b for a, b in outside):
                continue
            target_raw = unicodedata.normalize("NFC", m.group(2)).strip(" \t.,;:!?()[]«»„“—–-")
            if not target_raw or not any(_is_letter(ch) for ch in target_raw):
                continue
            if canonical_marker == "гл." and _is_grammar_token(target_raw):
                continue
            if canonical_marker == "ср." and _is_grammar_token(target_raw):
                continue
            marker_str = unicodedata.normalize("NFC", m.group(1)).strip()
            key = (marker_str.lower(), _norm_key(target_raw))
            if key not in seen:
                seen.add(key)
                refs.append({"marker": marker_str, "target": target_raw})

    is_only = False
    if refs and body_text:
        # Consider cross-ref-only if removing the cross-ref phrase & punctuation leaves no prose definition
        remainder = body_text
        for _, pat in _CROSS_REF_MARKERS:
            remainder = pat.sub("", remainder)
        remainder = remainder.strip(" \t.,;:!?—–-()")
        if not any(_is_letter(ch) for ch in remainder):
            is_only = True

    return refs, is_only


def _join_entry_lines_with_styles(
    lines: list[TextLine],
    *,
    region_id: str,
    dehyphenate: bool,
    book_words: Mapping[str, int] | None,
    book_hyphenated: Mapping[str, int] | None,
) -> tuple[str, list[ColorSpan]]:
    if not lines:
        return "", []
    norm_lines: list[TextLine] = []
    for ln in lines:
        nt, ns = normalize_text_and_spans(ln.text, ln.styles)
        norm_lines.append(
            TextLine(
                id=ln.id,
                reading_order=ln.reading_order,
                baseline=ln.baseline,
                polygon=ln.polygon,
                text=nt,
                styles=ns,
            )
        )
    if dehyphenate:
        joined = join_region_lines_dehyphenated(
            norm_lines,
            region_id=region_id,
            region_type="paragraph",
            book_words=book_words,
            book_hyphenated=book_hyphenated,
        )
        raw_text = unicodedata.normalize("NFC", str(joined["text"])).strip()
        raw_styles = [
            sp if isinstance(sp, ColorSpan) else ColorSpan(**sp)
            for sp in joined.get("styles", [])
        ]
        return raw_text, raw_styles

    parts: list[str] = []
    spans: list[ColorSpan] = []
    cur_len = 0
    for ln in norm_lines:
        stripped_leading = ln.text.lstrip()
        lead_off = len(ln.text) - len(stripped_leading)
        trimmed = stripped_leading.rstrip()
        if not trimmed:
            continue
        if parts:
            parts.append(" ")
            cur_len += 1
        seg_end = lead_off + len(trimmed)
        for sp in ln.styles:
            s = max(lead_off, sp.offset)
            e = min(seg_end, sp.offset + sp.length)
            if e > s:
                spans.append(
                    ColorSpan(
                        offset=cur_len + (s - lead_off),
                        length=e - s,
                        color=sp.color,
                        kind=sp.kind,
                    )
                )
        parts.append(trimmed)
        cur_len += len(trimmed)
    return "".join(parts), spans


def _join_entry_lines(
    lines: list[TextLine],
    *,
    region_id: str,
    dehyphenate: bool,
    book_words: Mapping[str, int] | None,
    book_hyphenated: Mapping[str, int] | None,
) -> str:
    text, _styles = _join_entry_lines_with_styles(
        lines,
        region_id=region_id,
        dehyphenate=dehyphenate,
        book_words=book_words,
        book_hyphenated=book_hyphenated,
    )
    return text


def make_stable_entry_id(
    page_id: str,
    line_id: str,
    *,
    used: set[str] | None = None,
    fallback_seq: int = 1,
) -> str:
    """Build a deterministic XML-safe entry ID from anchor ``(page_id, line_id)``."""
    pid = str(page_id or "").strip()
    lid = str(line_id or "").strip()
    if pid and lid:
        digest = hashlib.sha1(f"{pid}\x00{lid}".encode("utf-8")).hexdigest()[:10]
        base = f"e_{digest}"
    else:
        base = f"entry_{int(fallback_seq):04d}"
    if used is None:
        return base
    cand = base
    suffix = 2
    while cand in used:
        cand = f"{base}_{suffix}"
        suffix += 1
    used.add(cand)
    return cand


def _build_parsed_entry(
    seq: int,
    headword_info: dict[str, Any],
    line_records: list[tuple[str, str, TextLine]],
    *,
    resolved_profile: str,
    dehyphenate: bool,
    book_words: Mapping[str, int] | None,
    book_hyphenated: Mapping[str, int] | None,
    include_styles: bool = False,
    used_entry_ids: set[str] | None = None,
) -> dict[str, Any]:
    first_page_id, first_reg_id, first_line = line_records[0]
    end_page_id = line_records[-1][0]
    text_lines = [ln for _, _, ln in line_records]

    raw_text, raw_styles = _join_entry_lines_with_styles(
        text_lines,
        region_id=first_reg_id,
        dehyphenate=dehyphenate,
        book_words=book_words,
        book_hyphenated=book_hyphenated,
    )
    headword = unicodedata.normalize("NFC", str(headword_info["headword"]))
    headword_match = headword.rstrip("".join(_BREAK_HYPHENS)) or headword
    hw_pos = raw_text.find(headword_match)
    if hw_pos >= 0:
        end_pos = hw_pos + len(headword_match)
        if end_pos < len(raw_text) and not (
            raw_text[end_pos].isspace() or raw_text[end_pos] in ",.;:!?()[]«»„“—–-\"'"
        ):
            ext_m = re.match(r"[^\s,;:!?()\[\]«»„“]+", raw_text[end_pos:])
            if ext_m:
                end_pos += ext_m.end()
        headword = unicodedata.normalize("NFC", raw_text[hw_pos:end_pos])
        after_hw = raw_text[end_pos:]
    elif raw_text:
        tok_m = re.match(r"^\s*([^\s,;:!?()«»„“]+)", raw_text)
        if tok_m:
            headword = unicodedata.normalize("NFC", tok_m.group(1))
            after_hw = raw_text[tok_m.end() :]
        else:
            after_hw = raw_text
    else:
        after_hw = raw_text
    norm_hw = _norm_key(headword)

    variants, grammar_labels, body_text = _extract_variants_and_grammar(
        after_hw, resolved_profile=resolved_profile
    )
    cross_refs, is_cross_ref_only = _extract_cross_refs(
        body_text,
        resolved_profile=resolved_profile,
        grammar_labels=grammar_labels,
    )
    if is_cross_ref_only:
        senses = [{"index": "1", "definition": body_text, "citations": [], "raw_text": body_text}]
    else:
        senses = _split_senses(body_text)

    # Suppress empty/broken trailing-hyphen noise right before join
    _ = _BREAK_HYPHENS

    entry_pages = list(dict.fromkeys(pid for pid, _rid, _ln in line_records))
    spans_multiple = len(entry_pages) > 1
    stable_id = make_stable_entry_id(
        first_page_id,
        first_line.id,
        used=used_entry_ids,
        fallback_seq=seq,
    )
    entry_dict: dict[str, Any] = {
        "id": stable_id,
        "seq": seq,
        "headword": headword,
        "normalized_headword": norm_hw,
        "method": str(headword_info.get("method") or "entry_pattern"),
        "variants": variants,
        "grammar_labels": grammar_labels,
        "senses": senses,
        "cross_refs": cross_refs,
        "is_cross_ref_only": is_cross_ref_only,
        "page_id": first_page_id,
        "end_page_id": end_page_id,
        "page_ids": entry_pages,
        "spans_multiple_pages": spans_multiple,
        "region_id": first_reg_id,
        "line_id": first_line.id,
        "line_ids": [{"page_id": pid, "line_id": ln.id} for pid, _rid, ln in line_records],
        "lines": [
            {
                "page_id": pid,
                "line_id": ln.id,
                "text": unicodedata.normalize("NFC", ln.text).strip(),
            }
            for pid, _rid, ln in line_records
        ],
        "manual_override": headword_info.get("manual_override"),
        "raw_text": raw_text,
    }
    if include_styles:
        entry_dict["raw_styles"] = [sp.model_dump() for sp in raw_styles]
    return entry_dict


def _detect_page_catchwords(ordered_pages: list[Page]) -> set[tuple[str, str, str]]:
    """Detect bottom-of-page catchword (кустода) lines whose token opens the next page."""
    catchwords: set[tuple[str, str, str]] = set()
    for p_idx in range(len(ordered_pages) - 1):
        cur_p = ordered_pages[p_idx]
        nxt_p = ordered_pages[p_idx + 1]

        nxt_first_tok = ""
        for reg in sorted(nxt_p.regions, key=lambda r: r.reading_order):
            if reg.region_type in _SKIP_REGION_TYPES:
                continue
            for ln in sorted(reg.lines, key=lambda item: item.reading_order):
                txt = unicodedata.normalize("NFC", ln.text or "").strip()
                if txt:
                    nxt_first_tok = _norm_key(txt.split()[0].strip(".,;:!?()[]«»„“—–-"))
                    break
            if nxt_first_tok:
                break
        if len(nxt_first_tok) < 2:
            continue

        body_lines: list[tuple[str, TextLine]] = []
        for reg in sorted(cur_p.regions, key=lambda r: r.reading_order):
            if reg.region_type in _SKIP_REGION_TYPES:
                continue
            for ln in sorted(reg.lines, key=lambda item: item.reading_order):
                if unicodedata.normalize("NFC", ln.text or "").strip():
                    body_lines.append((reg.id, ln))
        if len(body_lines) < 3:
            continue

        last_rid, last_ln = body_lines[-1]
        last_txt = unicodedata.normalize("NFC", last_ln.text or "").strip()
        toks = last_txt.split()
        if 1 <= len(toks) <= 2 and len(last_txt) <= 28:
            cand_norm = _norm_key(toks[0].strip(".,;:!?()[]«»„“—–-"))
            if cand_norm and (cand_norm == nxt_first_tok or (len(cand_norm) >= 3 and nxt_first_tok.startswith(cand_norm))):
                # Verify bottom placement when coordinates exist
                pts = last_ln.polygon or last_ln.baseline
                if pts and cur_p.height > 0:
                    max_y = max(p[1] for p in pts)
                    if max_y < 0.72 * float(cur_p.height):
                        continue
                catchwords.add((cur_p.id, last_rid, last_ln.id))
    return catchwords


def parse_dictionary_entries(
    pages: list[Page],
    *,
    alphabet_profile: str = "auto",
    script_profile: str = "cu-synodal",
    dehyphenate: bool = True,
    book_words: Mapping[str, int] | None = None,
    book_hyphenated: Mapping[str, int] | None = None,
    include_styles: bool = False,
    layout_mode: str = "auto",
    exclude_apparatus: bool = True,
    force_headwords: set[tuple[str, str]] | None = None,
    suppress_headwords: set[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Parse dictionary pages into structured headword/sense/citation entries."""
    ordered_pages = sorted(pages, key=lambda p: p.index)
    resolved = resolve_alphabet_profile(alphabet_profile, script_profile=script_profile)

    if dehyphenate and book_words is None and book_hyphenated is None:
        bw, bh = build_book_vocabulary(ordered_pages)
    else:
        bw, bh = book_words, book_hyphenated

    headwords, _line_flags = detect_dictionary_headwords_advanced(
        ordered_pages,
        alphabet_profile=resolved,
        script_profile=script_profile,
        layout_mode=layout_mode,
        exclude_apparatus=exclude_apparatus,
        force_headwords=force_headwords,
        suppress_headwords=suppress_headwords,
    )
    hw_by_line = {
        (str(h["page_id"]), str(h["region_id"]), str(h["line_id"])): h for h in headwords
    }
    catchword_keys = _detect_page_catchwords(ordered_pages)
    apparatus_keys = detect_apparatus_line_ids(ordered_pages) if exclude_apparatus else set()

    parsed_entries: list[dict[str, Any]] = []
    used_entry_ids: set[str] = set()
    cur_hw: dict[str, Any] | None = None
    cur_lines: list[tuple[str, str, TextLine]] = []

    def _flush() -> None:
        nonlocal cur_hw, cur_lines
        if cur_hw is None or not cur_lines:
            cur_hw = None
            cur_lines = []
            return
        parsed_entries.append(
            _build_parsed_entry(
                len(parsed_entries) + 1,
                cur_hw,
                cur_lines,
                resolved_profile=resolved,
                dehyphenate=dehyphenate,
                book_words=bw,
                book_hyphenated=bh,
                include_styles=include_styles,
                used_entry_ids=used_entry_ids,
            )
        )
        cur_hw = None
        cur_lines = []

    catchwords_stripped = 0
    for page in ordered_pages:
        for reg in sorted(page.regions, key=lambda r: r.reading_order):
            if reg.region_type in _SKIP_REGION_TYPES:
                continue
            for ln in sorted(reg.lines, key=lambda item: item.reading_order):
                if not unicodedata.normalize("NFC", ln.text).strip():
                    continue
                if (page.id, ln.id) in apparatus_keys:
                    continue
                if (page.id, reg.id, ln.id) in catchword_keys:
                    catchwords_stripped += 1
                    continue
                hw = hw_by_line.get((page.id, reg.id, ln.id))
                if hw is not None:
                    _flush()
                    cur_hw = hw
                    cur_lines = [(page.id, reg.id, ln)]
                elif cur_hw is not None:
                    cur_lines.append((page.id, reg.id, ln))
    _flush()
    apparatus_lines_excluded = len(apparatus_keys)

    return {
        "alphabet_profile": resolved,
        "layout_mode": layout_mode,
        "pages_scanned": len(ordered_pages),
        "total_entries": len(parsed_entries),
        "multi_page_entries": sum(1 for e in parsed_entries if e["spans_multiple_pages"]),
        "catchwords_stripped": catchwords_stripped,
        "apparatus_lines_excluded": apparatus_lines_excluded,
        "with_variants": sum(1 for e in parsed_entries if e["variants"]),
        "with_grammar_labels": sum(1 for e in parsed_entries if e["grammar_labels"]),
        "with_multiple_senses": sum(1 for e in parsed_entries if len(e["senses"]) >= 2),
        "with_citations": sum(
            1 for e in parsed_entries if any(s["citations"] for s in e["senses"])
        ),
        "with_cross_refs": sum(1 for e in parsed_entries if e["cross_refs"]),
        "cross_ref_only_count": sum(1 for e in parsed_entries if e["is_cross_ref_only"]),
        "entries": parsed_entries,
    }


def parse_project_dictionary(
    project: TypolithProject,
    *,
    page_ids: list[str] | None = None,
    alphabet_profile: str | None = None,
    dehyphenate: bool = True,
    layout_mode: str | None = None,
    exclude_apparatus: bool | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Parse dictionary entries across all or selected pages of a TypolithProject."""
    opts = resolve_effective_dictionary_options(
        project,
        alphabet_profile=alphabet_profile,
        layout_mode=layout_mode,
        exclude_apparatus=exclude_apparatus,
    )
    targets = page_ids if page_ids is not None else list(project.manifest.pages)
    state_db = getattr(project, "state_db", None)
    cache_key: str | None = None
    if use_cache and state_db is not None and hasattr(state_db, "load_dictionary_cache"):
        from typolith.storage.dictionary_cache import compute_dictionary_cache_key

        cache_key = compute_dictionary_cache_key(
            project,
            targets,
            opts,
            dehyphenate=dehyphenate,
        )
        cached = state_db.load_dictionary_cache(cache_key)
        if cached is not None:
            return cached

    pages = [project.get_page(pid) for pid in targets]
    if dehyphenate:
        bw, bh = build_book_vocabulary(project)
    else:
        bw, bh = None, None
    parsed = parse_dictionary_entries(
        pages,
        alphabet_profile=str(opts["alphabet_profile"]),
        script_profile=project.manifest.script_profile,
        dehyphenate=dehyphenate,
        book_words=bw,
        book_hyphenated=bh,
        layout_mode=str(opts["layout_mode"]),
        exclude_apparatus=bool(opts["exclude_apparatus"]),
        force_headwords=opts["force_headwords"],
        suppress_headwords=opts["suppress_headwords"],
    )
    if (
        use_cache
        and cache_key is not None
        and state_db is not None
        and hasattr(state_db, "save_dictionary_cache")
    ):
        state_db.save_dictionary_cache(
            cache_key,
            options={**opts, "dehyphenate": dehyphenate, "page_ids": targets},
            parsed=parsed,
        )
    return parsed
