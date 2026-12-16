"""Dictionary headword audit, smart non-destructive dehyphenation, and style/script detection."""

from __future__ import annotations

import bisect
import importlib.util
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from typolith.engines.geometry import CANONICAL_SPAN_COLORS, coalesce_color_spans
from typolith.engines.preprocess import crop_masked_line
from typolith.ir.models import ColorSpan, Page, SpanKind, TextLine
from typolith.ir.text import normalize_text_and_spans
from typolith.proofread.style_grammar import apply_book_style_grammar, learn_book_style_grammar

if TYPE_CHECKING:
    from typolith.storage.project import TypolithProject

VALID_ALPHABET_PROFILES = (
    "auto",
    "pre-1918",
    "cu-synodal",
    "sreznevsky",
    "belarusian-hist",
    "modern-ru",
    "greek-polytonic",
)

_BREAK_HYPHENS = frozenset(
    {
        "-",       # ASCII hyphen-minus
        "_",       # Church Slavonic / historical OCR line-break hyphen
        "\u2010",  # hyphen
        "\u2011",  # non-breaking hyphen
        "\u00ad",  # soft hyphen
        "\u00ac",  # not sign (used as line-break hyphen in historical editions)
        "\u2012",  # figure dash
        "\u2013",  # en dash
        "\u2014",  # em dash (joined only when directly attached without preceding space)
        "=",       # historical double-hyphen transliteration
        "\u2e17",  # double oblique hyphen
    }
)

_COMPOUND_PREFIXES = frozenset(
    {
        "кое",
        "кой",
        "обер",
        "оберъ",
        "унтер",
        "унтеръ",
        "вице",
        "штабс",
        "штабсъ",
        "экс",
        "контр",
        "юго",
        "северо",
        "сѣверо",
        "восточно",
        "западно",
        "древне",
        "старо",
        "ново",
        "церковно",
    }
)

_COMPOUND_SUFFIXES = frozenset({"то", "либо", "нибудь", "таки", "ка", "де"})
_FLOW_REGION_TYPES = frozenset({"paragraph"})
_HYPHEN_CHARS_NORM = re.compile(r"[\u2010\u2011]")

_ROMAN_NUMERALS = frozenset(
    {
        "i",
        "ii",
        "iii",
        "iv",
        "v",
        "vi",
        "vii",
        "viii",
        "ix",
        "x",
        "xi",
        "xii",
        "xiii",
        "xiv",
        "xv",
        "xvi",
        "xvii",
        "xviii",
        "xix",
        "xx",
        "xxx",
        "xl",
        "l",
        "lx",
        "xc",
        "c",
    }
)

_GRAMMAR_ABBREV_RE = re.compile(
    r"^(?:м|ж|ср|гл|прил|нар|с|см|мн|ед|несов|сов|безл|межд|предл|союз|част|наз|прым|прысл|дзеясл|займ|ліч|прыназ|злуч|часц|выкл|пабочн|параўн)\."
)
_VARIANT_HEADWORDS_RE = re.compile(r"^(?:,\s*[^\W\d_]+(?:[-–][^\W\d_]+)?){1,4}\s+")
_ENTRY_PUNCT = {",", ".", "—", "–", "-", "(", "="}

# Historical collation ranks (groups sharing primary rank sit at the same index).
_PRE_1918_GROUPS: tuple[tuple[str, ...], ...] = (
    ("а",),
    ("б",),
    ("в",),
    ("г",),
    ("д",),
    ("е", "ё"),
    ("ж",),
    ("з",),
    ("и", "і", "ї", "й"),
    ("к",),
    ("л",),
    ("м",),
    ("н",),
    ("о",),
    ("п",),
    ("р",),
    ("с",),
    ("т",),
    ("у",),
    ("ф",),
    ("х",),
    ("ц",),
    ("ч",),
    ("ш",),
    ("щ",),
    ("ъ",),
    ("ы",),
    ("ь",),
    ("ѣ",),
    ("э",),
    ("ю",),
    ("я",),
    ("ѳ",),
    ("ѵ", "ѷ"),
)

_CU_SYNODAL_GROUPS: tuple[tuple[str, ...], ...] = (
    ("а",),
    ("б",),
    ("в",),
    ("г",),
    ("д",),
    ("е", "ѥ", "є", "ё"),
    ("ж",),
    ("ѕ",),
    ("з",),
    ("и", "і", "ї", "й"),
    ("к",),
    ("л",),
    ("м",),
    ("н",),
    ("о", "ѡ", "ѻ", "ꙍ"),
    ("п",),
    ("р",),
    ("с",),
    ("т",),
    ("у", "ꙋ", "ѹ"),
    ("ф",),
    ("х",),
    ("ѿ",),
    ("ц",),
    ("ч",),
    ("ш",),
    ("щ",),
    ("ъ",),
    ("ы",),
    ("ь",),
    ("ѣ",),
    ("ю",),
    ("я", "ѧ", "ѩ", "ꙗ"),
    ("ѫ",),
    ("ѭ",),
    ("ѯ",),
    ("ѱ",),
    ("ѳ",),
    ("ѵ", "ѷ"),
)

_BELARUSIAN_GROUPS: tuple[tuple[str, ...], ...] = (
    ("а",),
    ("б",),
    ("в",),
    ("г", "ґ"),
    ("д",),
    ("е", "ё", "ѣ"),
    ("ж",),
    ("з",),
    ("и", "і", "ї", "й"),
    ("к",),
    ("л",),
    ("м",),
    ("н",),
    ("о",),
    ("п",),
    ("р",),
    ("с",),
    ("т",),
    ("у", "ў"),
    ("ф",),
    ("х",),
    ("ц",),
    ("ч",),
    ("ш",),
    ("ы",),
    ("ь",),
    ("э",),
    ("ю",),
    ("я",),
)

_MODERN_RU_GROUPS: tuple[tuple[str, ...], ...] = (
    ("а",),
    ("б",),
    ("в",),
    ("г",),
    ("д",),
    ("е", "ё"),
    ("ж",),
    ("з",),
    ("и",),
    ("й",),
    ("к",),
    ("л",),
    ("м",),
    ("н",),
    ("о",),
    ("п",),
    ("р",),
    ("с",),
    ("т",),
    ("у",),
    ("ф",),
    ("х",),
    ("ц",),
    ("ч",),
    ("ш",),
    ("щ",),
    ("ъ",),
    ("ы",),
    ("ь",),
    ("э",),
    ("ю",),
    ("я",),
)


_GREEK_POLYTONIC_GROUPS: tuple[tuple[str, ...], ...] = (
    ("α",),
    ("β", "ϐ"),
    ("γ",),
    ("δ",),
    ("ε", "ϵ"),
    ("ζ",),
    ("η",),
    ("θ", "ϑ"),
    ("ι", "ι"),
    ("κ", "ϰ"),
    ("λ",),
    ("μ",),
    ("ν",),
    ("ξ",),
    ("ο",),
    ("π", "ϖ"),
    ("ρ", "ϱ"),
    ("σ", "ς", "ϲ"),
    ("τ",),
    ("υ",),
    ("φ", "ϕ"),
    ("χ",),
    ("ψ",),
    ("ω",),
)


def _build_rank_map(groups: tuple[tuple[str, ...], ...]) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for rank, chars in enumerate(groups, start=1):
        for ch in chars:
            mapping[ch] = rank
    return mapping


_RANK_MAPS: dict[str, dict[str, int]] = {
    "pre-1918": _build_rank_map(_PRE_1918_GROUPS),
    "cu-synodal": _build_rank_map(_CU_SYNODAL_GROUPS),
    "sreznevsky": _build_rank_map(_CU_SYNODAL_GROUPS),
    "belarusian-hist": _build_rank_map(_BELARUSIAN_GROUPS),
    "modern-ru": _build_rank_map(_MODERN_RU_GROUPS),
    "greek-polytonic": _build_rank_map(_GREEK_POLYTONIC_GROUPS),
}

_SPACED_LETTERS_RE = re.compile(
    r"(?<![^\W\d_])(?:[^\W\d_][\u0300-\u036f\u0483-\u0489]* ){2,}[^\W\d_][\u0300-\u036f\u0483-\u0489]*(?![^\W\d_])"
)

_CS_PRE1918_IGNORED = frozenset({"ѣ", "Ѣ", "і", "І", "ї", "Ї", "ѳ", "Ѳ", "ѵ", "Ѵ", "ѷ", "Ѷ"})
_CS_DISTINCT_CHARS = frozenset(
    {
        "ѡ",
        "Ѡ",
        "ѿ",
        "Ѿ",
        "ꙋ",
        "Ꙋ",
        "ѹ",
        "Ѹ",
        "ѧ",
        "Ѧ",
        "ѩ",
        "Ѩ",
        "ѫ",
        "Ѫ",
        "ѭ",
        "Ѭ",
        "ѯ",
        "Ѯ",
        "ѱ",
        "Ѱ",
        "ѕ",
        "Ѕ",
        "ѻ",
        "Ѻ",
        "ꙍ",
        "Ꙍ",
        "ѥ",
        "Ѥ",
        "ꙗ",
        "Ꙗ",
        "є",
        "Є",
        "\u0483",
        "\u0486",
    }
)


_CYRILLIC_SUPERSCRIPT_MAP: dict[str, str] = {
    "\u2de0": "б",
    "\u2de1": "в",
    "\u2de2": "г",
    "\u2de3": "д",
    "\u2de4": "ж",
    "\u2de5": "з",
    "\u2de6": "к",
    "\u2de7": "л",
    "\u2de8": "м",
    "\u2de9": "н",
    "\u2dea": "о",
    "\u2deb": "п",
    "\u2dec": "р",
    "\u2ded": "с",
    "\u2dee": "т",
    "\u2def": "х",
    "\u2df0": "ц",
    "\u2df1": "ч",
    "\u2df2": "ш",
    "\u2df3": "щ",
    "\u2df4": "ѳ",
    "\u2df5": "ст",
    "\u2df6": "а",
    "\u2df7": "е",
    "\u2df8": "ꙋ",
    "\u2df9": "у",
    "\u2dfa": "ѣ",
    "\u2dfb": "ю",
    "\u2dfc": "я",
    "\u2dfd": "ѧ",
    "\u2dfe": "ѫ",
    "\u2dff": "ѩ",
}
_PRESERVE_INTEGRAL_DIACRITIC_CYR = frozenset({"й", "Й", "ў", "Ў", "ї", "Ї", "ѷ", "Ѷ", "ё", "Ё"})


def _strip_combining(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _collation_plain_text(word: str) -> str:
    """Normalize text for alphabetical collation while keeping й/ў/ї/ѷ and superscripts."""
    nfc = unicodedata.normalize("NFC", word)
    out: list[str] = []
    for ch in nfc:
        sup = _CYRILLIC_SUPERSCRIPT_MAP.get(ch)
        if sup is not None:
            out.append(sup)
            continue
        if ch in _PRESERVE_INTEGRAL_DIACRITIC_CYR:
            out.append(ch)
            continue
        decomp = unicodedata.normalize("NFKD", ch)
        for sub in decomp:
            if unicodedata.category(sub) != "Mn":
                out.append(sub)
    return "".join(out).lower()


def _is_letter_or_mark(ch: str) -> bool:
    cat = unicodedata.category(ch)
    return cat[0] == "L" or cat in ("Mn", "Mc", "Me")


def _is_letter(ch: str) -> bool:
    return unicodedata.category(ch)[0] == "L"


def _is_upper_token(word: str) -> bool:
    cased = [c for c in word if _is_letter(c) and (c.isupper() or c.islower())]
    return len(cased) >= 2 and all(c.isupper() for c in cased)


def _first_letter(text: str) -> str | None:
    for ch in text:
        if _is_letter(ch):
            return ch
        if not ch.isspace() and unicodedata.category(ch) not in ("Mn", "Mc", "Me"):
            return None
    return None


def _leading_word(text: str) -> str:
    chars: list[str] = []
    started = False
    for ch in text.lstrip():
        if _is_letter_or_mark(ch):
            chars.append(ch)
            started = True
        elif started:
            break
        else:
            break
    return "".join(chars)


def _trailing_word(text: str) -> str:
    chars: list[str] = []
    for ch in reversed(text):
        if _is_letter_or_mark(ch):
            chars.append(ch)
        else:
            break
    chars.reverse()
    return "".join(chars)


def _is_morphological_hyphen_compound(
    left_plain: str,
    right_plain: str,
    right_raw: str,
) -> bool:
    if left_plain in _COMPOUND_PREFIXES or right_plain in _COMPOUND_SUFFIXES:
        return True
    if left_plain in {"из", "изъ"} and right_plain in {"за", "под", "подъ"}:
        return True
    if left_plain in {"во", "въ", "в"} and right_plain in {
        "первых",
        "первыхъ",
        "вторых",
        "вторыхъ",
        "третьих",
        "третьихъ",
    }:
        return True
    if left_plain == "по" and (
        right_plain.endswith(("ски", "цки", "ьи", "ому", "ему"))
        or right_plain
        in {
            "первых",
            "первыхъ",
            "вторых",
            "вторыхъ",
            "третьих",
            "третьихъ",
            "прежнему",
            "старому",
            "новому",
            "видимому",
            "моему",
            "твоему",
            "своему",
            "нашему",
            "вашему",
        }
    ):
        return True
    if left_plain == "пол" and (
        right_plain[:1] in {"л", "а", "е", "ё", "и", "і", "о", "у", "ы", "э", "ю", "я", "ѣ"}
        or (bool(right_raw) and right_raw[:1].isupper())
    ):
        return True
    return False


def build_book_vocabulary(
    source: TypolithProject | list[Page],
) -> tuple[Counter[str], Counter[str]]:
    """Build project-wide counters of plain and internal-hyphenated word forms."""
    plain_words: Counter[str] = Counter()
    hyphen_words: Counter[str] = Counter()

    if isinstance(source, list):
        texts = [
            ln.text
            for page in source
            for reg in page.regions
            for ln in reg.lines
            if ln.text
        ]
    else:
        with source.index._connect() as conn:
            rows = conn.execute("SELECT text FROM lines WHERE text != ''").fetchall()
        texts = [str(r["text"]) for r in rows if r["text"]]

    for raw_text in texts:
        # Ignore trailing line-break hyphens at line end when collecting whole forms.
        clean = unicodedata.normalize("NFC", raw_text).strip()
        if clean and clean[-1] in _BREAK_HYPHENS:
            clean = clean[:-1]
        for chunk in clean.split():
            norm = _HYPHEN_CHARS_NORM.sub("-", chunk)
            stripped = _strip_combining(norm).lower()
            parts = [
                "".join(ch for ch in seg if _is_letter(ch))
                for seg in stripped.split("-")
            ]
            parts = [p for p in parts if p]
            if not parts:
                continue
            if len(parts) == 1:
                w = parts[0]
                if len(w) >= 3:
                    plain_words[w] += 1
            elif len(parts) == 2 and all(len(p) >= 2 for p in parts):
                hyphen_words[f"{parts[0]}-{parts[1]}"] += 1

    return plain_words, hyphen_words


def _should_join_hyphen(
    left_trimmed: str,
    right_trimmed: str,
    *,
    book_words: Mapping[str, int] | None = None,
    book_hyphenated: Mapping[str, int] | None = None,
) -> tuple[bool, bool, str, str, str]:
    """Return ``(should_join, keep_hyphen, left_part, right_part, decision_source)``."""
    if not left_trimmed or not right_trimmed:
        return False, False, "", "", ""
    last_ch = left_trimmed[-1]
    if last_ch not in _BREAK_HYPHENS:
        return False, False, "", "", ""
    if len(left_trimmed) < 2 or not _is_letter_or_mark(left_trimmed[-2]):
        return False, False, "", "", ""

    left_stem = left_trimmed[:-1]
    left_word = _trailing_word(left_stem)
    if not left_word:
        return False, False, "", "", ""

    first_right_ch = _first_letter(right_trimmed)
    if first_right_ch is None:
        return False, False, "", "", ""
    right_word = _leading_word(right_trimmed)
    if not right_word:
        return False, False, "", "", ""

    if not (first_right_ch.islower() or (first_right_ch.isupper() and _is_upper_token(left_word))):
        return False, False, "", "", ""

    left_plain = _strip_combining(left_word).lower()
    right_plain = _strip_combining(right_word).lower()
    joined_plain = f"{left_plain}{right_plain}"
    hyph_plain = f"{left_plain}-{right_plain}"

    w_cnt = int((book_words or {}).get(joined_plain, 0))
    h_cnt = int((book_hyphenated or {}).get(hyph_plain, 0))
    if h_cnt > 0 and h_cnt >= w_cnt:
        return True, True, left_word, right_word, "book_lexicon"
    if w_cnt > 0 and w_cnt > h_cnt:
        return True, False, left_word, right_word, "book_lexicon"

    is_morph = _is_morphological_hyphen_compound(left_plain, right_plain, right_word)
    return True, is_morph, left_word, right_word, ("compound_rule" if is_morph else "default_merge")


def _slice_line_spans(
    line: TextLine,
    trim_start: int,
    trim_end: int,
    dest_offset: int,
) -> list[ColorSpan]:
    """Rebase valid inline ColorSpans after trimming outer characters."""
    out: list[ColorSpan] = []
    if trim_end <= trim_start:
        return out
    for sp in line.styles:
        if sp.length <= 0:
            continue
        s0 = max(trim_start, sp.offset)
        s1 = min(trim_end, sp.offset + sp.length)
        if s1 > s0:
            out.append(
                ColorSpan(
                    offset=dest_offset + (s0 - trim_start),
                    length=s1 - s0,
                    color=sp.color,
                    kind=sp.kind,
                )
            )
    return out


def _coalesce_spans(spans: list[ColorSpan]) -> list[ColorSpan]:
    if not spans:
        return []
    ordered = sorted(spans, key=lambda s: (s.offset, s.kind, s.color))
    merged: list[ColorSpan] = []
    for sp in ordered:
        if (
            merged
            and merged[-1].kind == sp.kind
            and merged[-1].color == sp.color
            and merged[-1].offset + merged[-1].length == sp.offset
        ):
            merged[-1] = ColorSpan(
                offset=merged[-1].offset,
                length=merged[-1].length + sp.length,
                color=merged[-1].color,
                kind=merged[-1].kind,
            )
        else:
            merged.append(sp)
    return merged


def join_region_lines_dehyphenated(
    lines: list[TextLine],
    *,
    region_id: str = "",
    region_type: str = "paragraph",
    book_words: Mapping[str, int] | None = None,
    book_hyphenated: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Join lines within a region cleanly without mutating the source IR."""
    non_empty = [ln for ln in lines if ln.text.strip()]
    if not non_empty:
        return {
            "region_id": region_id,
            "region_type": region_type,
            "first_line_id": None,
            "last_line_id": None,
            "text": "",
            "styles": [],
            "joins": [],
            "merged_line": TextLine(id=f"{region_id}_merged" if region_id else "merged", text=""),
        }

    parts: list[str] = []
    spans: list[ColorSpan] = []
    joins: list[dict[str, Any]] = []
    cur_len = 0
    prev_line: TextLine | None = None
    prev_trimmed = ""

    for ln in non_empty:
        raw, norm_styles = normalize_text_and_spans(ln.text, ln.styles)
        norm_ln = TextLine(
            id=ln.id,
            reading_order=ln.reading_order,
            baseline=ln.baseline,
            polygon=ln.polygon,
            text=raw,
            styles=norm_styles,
        )
        lstrip_len = len(raw) - len(raw.lstrip())
        trimmed = raw.strip()
        if not trimmed:
            continue
        r_end = lstrip_len + len(trimmed)

        if prev_line is None:
            parts.append(trimmed)
            spans.extend(_slice_line_spans(norm_ln, lstrip_len, r_end, cur_len))
            cur_len += len(trimmed)
            prev_line = ln
            prev_trimmed = trimmed
            continue

        should_join, keep_hyphen, left_w, right_w, decision_source = _should_join_hyphen(
            prev_trimmed,
            trimmed,
            book_words=book_words,
            book_hyphenated=book_hyphenated,
        )
        if should_join:
            # Strip trailing break hyphen from previous segment & adjust spans ending on it.
            last_part = parts.pop()
            parts.append(last_part[:-1])
            cur_len -= 1
            adjusted: list[ColorSpan] = []
            for sp in spans:
                sp_end = sp.offset + sp.length
                if sp.offset >= cur_len:
                    continue
                if sp_end > cur_len:
                    new_len = cur_len - sp.offset
                    if new_len > 0:
                        adjusted.append(
                            ColorSpan(
                                offset=sp.offset,
                                length=new_len,
                                color=sp.color,
                                kind=sp.kind,
                            )
                        )
                else:
                    adjusted.append(sp)
            spans = adjusted

            if keep_hyphen:
                parts.append("-")
                cur_len += 1
                merged_word = f"{left_w}-{right_w}"
            else:
                merged_word = unicodedata.normalize("NFC", f"{left_w}{right_w}")

            joins.append(
                {
                    "region_id": region_id,
                    "left_line_id": prev_line.id,
                    "right_line_id": ln.id,
                    "left_part": left_w,
                    "right_part": right_w,
                    "merged_word": merged_word,
                    "kept_hyphen": keep_hyphen,
                    "decision_source": decision_source,
                }
            )
            parts.append(trimmed)
            spans.extend(_slice_line_spans(norm_ln, lstrip_len, r_end, cur_len))
            cur_len += len(trimmed)
        else:
            parts.append(" ")
            cur_len += 1
            parts.append(trimmed)
            spans.extend(_slice_line_spans(norm_ln, lstrip_len, r_end, cur_len))
            cur_len += len(trimmed)

        prev_line = ln
        prev_trimmed = trimmed

    joined_text = unicodedata.normalize("NFC", "".join(parts))
    clean_spans = _coalesce_spans(
        [
            sp
            for sp in spans
            if sp.offset < len(joined_text) and min(len(joined_text), sp.offset + sp.length) > sp.offset
        ]
    )
    merged_line = TextLine(
        id=f"{region_id}_merged" if region_id else "merged",
        reading_order=0,
        text=joined_text,
        styles=clean_spans,
    )
    return {
        "region_id": region_id,
        "region_type": region_type,
        "first_line_id": non_empty[0].id,
        "last_line_id": non_empty[-1].id,
        "text": joined_text,
        "styles": [sp.model_dump() for sp in clean_spans],
        "joins": joins,
        "merged_line": merged_line,
    }


def _merge_boundary_regions(
    left_reg: dict[str, Any],
    right_reg: dict[str, Any],
    *,
    left_page_id: str,
    right_page_id: str,
    book_words: Mapping[str, int] | None,
    book_hyphenated: Mapping[str, int] | None,
) -> dict[str, Any] | None:
    """Rejoin a hyphenated word across consecutive flow regions (columns or page break)."""
    left_raw = str(left_reg["text"])
    right_raw = str(right_reg["text"])
    left_trimmed = left_raw.rstrip()
    right_lstrip_len = len(right_raw) - len(right_raw.lstrip())
    right_trimmed = right_raw.lstrip()
    if not left_trimmed or not right_trimmed:
        return None

    should_join, keep_hyphen, left_w, right_w, decision_source = _should_join_hyphen(
        left_trimmed,
        right_trimmed,
        book_words=book_words,
        book_hyphenated=book_hyphenated,
    )
    if not should_join:
        return None

    ws_pos = len(right_trimmed)
    for idx, ch in enumerate(right_trimmed):
        if ch.isspace():
            ws_pos = idx
            break
    moved_chunk = right_trimmed[:ws_pos]
    after_ws = right_trimmed[ws_pos:]
    after_lstrip = len(after_ws) - len(after_ws.lstrip())
    drop_right_end = right_lstrip_len + ws_pos + after_lstrip

    left_stem_len = len(left_trimmed) - 1
    left_line_src: TextLine = left_reg["merged_line"]
    right_line_src: TextLine = right_reg["merged_line"]

    join_sep = "-" if keep_hyphen else ""
    moved_dest_offset = left_stem_len + len(join_sep)
    new_left_text = unicodedata.normalize(
        "NFC", left_trimmed[:left_stem_len] + join_sep + moved_chunk
    )
    left_spans = _coalesce_spans(
        _slice_line_spans(left_line_src, 0, left_stem_len, 0)
        + _slice_line_spans(
            right_line_src,
            right_lstrip_len,
            right_lstrip_len + len(moved_chunk),
            moved_dest_offset,
        )
    )
    left_spans = [
        sp
        for sp in left_spans
        if sp.offset < len(new_left_text) and min(len(new_left_text), sp.offset + sp.length) > sp.offset
    ]

    new_right_text = unicodedata.normalize("NFC", right_raw[drop_right_end:])
    right_spans = _coalesce_spans(
        _slice_line_spans(right_line_src, drop_right_end, len(right_raw), 0)
    )
    right_spans = [
        sp
        for sp in right_spans
        if sp.offset < len(new_right_text) and min(len(new_right_text), sp.offset + sp.length) > sp.offset
    ]

    left_reg["text"] = new_left_text
    left_reg["styles"] = [sp.model_dump() for sp in left_spans]
    left_reg["merged_line"] = TextLine(
        id=left_line_src.id,
        reading_order=left_line_src.reading_order,
        text=new_left_text,
        styles=left_spans,
    )

    right_reg["text"] = new_right_text
    right_reg["styles"] = [sp.model_dump() for sp in right_spans]
    right_reg["merged_line"] = TextLine(
        id=right_line_src.id,
        reading_order=right_line_src.reading_order,
        text=new_right_text,
        styles=right_spans,
    )

    merged_word = (
        f"{left_w}-{right_w}"
        if keep_hyphen
        else unicodedata.normalize("NFC", f"{left_w}{right_w}")
    )
    join_rec = {
        "from_page_id": left_page_id,
        "to_page_id": right_page_id,
        "from_region_id": str(left_reg["region_id"]),
        "to_region_id": str(right_reg["region_id"]),
        "left_line_id": str(left_reg.get("last_line_id") or ""),
        "right_line_id": str(right_reg.get("first_line_id") or ""),
        "left_part": left_w,
        "right_part": right_w,
        "merged_word": merged_word,
        "kept_hyphen": keep_hyphen,
        "decision_source": decision_source,
        "cross_page": left_page_id != right_page_id,
    }
    left_reg["joins"].append(join_rec)
    return join_rec


def build_dehyphenated_book(
    pages: list[Page],
    *,
    book_words: Mapping[str, int] | None = None,
    book_hyphenated: Mapping[str, int] | None = None,
    join_across_pages: bool = True,
    join_across_columns: bool = True,
) -> dict[str, Any]:
    """Build non-destructive dehyphenated text across regions, columns, and page breaks."""
    ordered_pages = sorted(pages, key=lambda p: p.index)
    if book_words is None and book_hyphenated is None:
        bw, bh = build_book_vocabulary(ordered_pages)
    else:
        bw, bh = book_words, book_hyphenated

    page_entries: list[dict[str, Any]] = []
    for page in ordered_pages:
        regions_out: list[dict[str, Any]] = []
        for reg in sorted(page.regions, key=lambda r: r.reading_order):
            joined = join_region_lines_dehyphenated(
                sorted(reg.lines, key=lambda ln: ln.reading_order),
                region_id=reg.id,
                region_type=reg.region_type,
                book_words=bw,
                book_hyphenated=bh,
            )
            if not joined["text"]:
                continue
            regions_out.append(joined)
        page_entries.append(
            {
                "page_id": page.id,
                "regions": regions_out,
                "joins": [j for r in regions_out for j in r["joins"]],
                "cross_page_joins": [],
            }
        )

    if join_across_columns:
        for p_entry in page_entries:
            flow_regs = [r for r in p_entry["regions"] if r["region_type"] in _FLOW_REGION_TYPES]
            for left_r, right_r in zip(flow_regs, flow_regs[1:]):
                if not left_r["text"] or not right_r["text"]:
                    continue
                _merge_boundary_regions(
                    left_r,
                    right_r,
                    left_page_id=p_entry["page_id"],
                    right_page_id=p_entry["page_id"],
                    book_words=bw,
                    book_hyphenated=bh,
                )

    cross_page_joins: list[dict[str, Any]] = []
    if join_across_pages and len(page_entries) > 1:
        for left_p, right_p in zip(page_entries, page_entries[1:]):
            left_flows = [
                r
                for r in left_p["regions"]
                if r["region_type"] in _FLOW_REGION_TYPES and r["text"].strip()
            ]
            right_flows = [
                r
                for r in right_p["regions"]
                if r["region_type"] in _FLOW_REGION_TYPES and r["text"].strip()
            ]
            if not left_flows or not right_flows:
                continue
            rec = _merge_boundary_regions(
                left_flows[-1],
                right_flows[0],
                left_page_id=left_p["page_id"],
                right_page_id=right_p["page_id"],
                book_words=bw,
                book_hyphenated=bh,
            )
            if rec is not None:
                cross_page_joins.append(rec)
                left_p["cross_page_joins"].append(rec)
                right_p["cross_page_joins"].append(rec)

    total_joins = 0
    for p_entry in page_entries:
        p_entry["regions"] = [r for r in p_entry["regions"] if r["text"].strip()]
        all_joins: list[dict[str, Any]] = []
        for r in p_entry["regions"]:
            all_joins.extend(r["joins"])
        p_entry["joins"] = all_joins
        p_entry["total_joins"] = len(all_joins)
        total_joins += len(all_joins)

    return {
        "pages": page_entries,
        "cross_page_joins": cross_page_joins,
        "total_joins": total_joins,
    }


def build_dehyphenated_page(
    page: Page,
    *,
    prev_page: Page | None = None,
    next_page: Page | None = None,
    book_words: Mapping[str, int] | None = None,
    book_hyphenated: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Return a non-destructive dehyphenated view of all regions on a page."""
    context_pages = [p for p in (prev_page, page, next_page) if p is not None]
    book_res = build_dehyphenated_book(
        context_pages,
        book_words=book_words,
        book_hyphenated=book_hyphenated,
        join_across_pages=(prev_page is not None or next_page is not None),
        join_across_columns=True,
    )
    target_entry = next(
        (p for p in book_res["pages"] if p["page_id"] == page.id),
        book_res["pages"][0],
    )
    regions_out = [
        {
            "region_id": r["region_id"],
            "region_type": r["region_type"],
            "text": r["text"],
            "styles": r["styles"],
            "joins": r["joins"],
        }
        for r in target_entry["regions"]
    ]
    return {
        "page_id": page.id,
        "total_joins": target_entry["total_joins"],
        "regions": regions_out,
        "joins": target_entry["joins"],
        "cross_page_joins": target_entry["cross_page_joins"],
    }


def resolve_alphabet_profile(
    alphabet_profile: str, script_profile: str = "cu-synodal"
) -> str:
    """Resolve explicit or ``auto`` historical alphabet profile."""
    if alphabet_profile not in VALID_ALPHABET_PROFILES:
        raise ValueError(
            f"Unknown alphabet profile '{alphabet_profile}'. "
            f"Expected one of: {', '.join(VALID_ALPHABET_PROFILES)}"
        )
    if alphabet_profile != "auto":
        return alphabet_profile
    if script_profile == "cu-synodal":
        return "cu-synodal"
    if script_profile == "belarusian-hist":
        return "belarusian-hist"
    if script_profile in {"greek-polytonic", "el-polytonic", "grc", "greek"}:
        return "greek-polytonic"
    return "pre-1918"


def alphabet_sort_key(
    word: str,
    profile: str = "pre-1918",
    *,
    script_profile: str = "cu-synodal",
) -> tuple[int, ...]:
    """Compute historical alphabetical collation key (primary letter ranks)."""
    resolved = resolve_alphabet_profile(profile, script_profile=script_profile)
    rank_map = _RANK_MAPS[resolved]
    plain = _collation_plain_text(word)

    if resolved in {"cu-synodal", "sreznevsky"}:
        plain = plain.replace("оу", "ꙋ")

    ranks: list[int] = []
    for ch in plain:
        if not _is_letter(ch):
            continue
        rank = rank_map.get(ch)
        if rank is not None:
            ranks.append(rank)
        else:
            ranks.append(100 + ord(ch))
    return tuple(ranks)


def _line_x0(line: TextLine) -> float | None:
    pts = line.polygon or line.baseline
    if not pts:
        return None
    return float(min(px for px, _ in pts))


_LEAD_SUPER_RE = re.compile(r"^(?:[\u00B2\u00B3\u00B9\u2070\u2074-\u2079*†]+(?:\s+|$))+")


def _first_token_span(text: str) -> tuple[str, int, int] | None:
    stripped = text.lstrip()
    if not stripped:
        return None
    offset = len(text) - len(stripped)
    m_lead = _LEAD_SUPER_RE.match(stripped)
    if m_lead:
        rest = stripped[m_lead.end() :].lstrip()
        if not rest:
            return None
        offset = len(text) - len(rest)
    end = offset
    while end < len(text) and _is_letter_or_mark(text[end]):
        end += 1
    tok = text[offset:end]
    letters = [c for c in tok if _is_letter(c)]
    if len(letters) < 2:
        return None
    return tok, offset, end


def detect_dictionary_headwords(
    pages: list[Page],
    *,
    alphabet_profile: str = "auto",
    script_profile: str = "cu-synodal",
) -> list[dict[str, Any]]:
    """Detect probable dictionary headwords in reading order across pages."""
    resolved = resolve_alphabet_profile(alphabet_profile, script_profile=script_profile)
    entries: list[dict[str, Any]] = []

    skip_types = {"header", "page-number", "footnote", "ornament", "separator"}
    for page in sorted(pages, key=lambda p: p.index):
        for reg in sorted(page.regions, key=lambda r: r.reading_order):
            if reg.region_type in skip_types:
                continue
            lines = sorted(reg.lines, key=lambda ln: ln.reading_order)
            x0s = [x for ln in lines if ln.text.strip() and (x := _line_x0(ln)) is not None]
            median_x0: float | None = None
            if len(x0s) >= 3:
                x0s_sorted = sorted(x0s)
                median_x0 = x0s_sorted[len(x0s_sorted) // 2]

            prev_trimmed = ""
            for ln in lines:
                raw = unicodedata.normalize("NFC", ln.text)
                trimmed = raw.strip()
                if not trimmed:
                    continue

                if prev_trimmed and _should_join_hyphen(prev_trimmed, trimmed)[0]:
                    prev_trimmed = trimmed
                    continue

                prev_trimmed = trimmed
                tok_info = _first_token_span(trimmed)
                if tok_info is None:
                    continue
                tok, tok_start, tok_end = tok_info
                plain_tok = _strip_combining(tok).lower()
                if plain_tok in _ROMAN_NUMERALS:
                    continue

                after_tok = trimmed[tok_end:]
                rest = after_tok.lstrip()
                first_after = after_tok[:1]
                rest_char = rest[:1]

                # Skip multi-word all-caps chapter headings (>4 all-caps words)
                words = [w for w in re.split(r"\s+", trimmed) if any(_is_letter(c) for c in w)]
                all_caps_count = sum(1 for w in words if _is_upper_token(w))
                if len(words) > 4 and all_caps_count >= 5:
                    continue

                lstrip_offset = len(raw) - len(raw.lstrip())
                has_styled_lead = any(
                    sp.kind in {"bold", "rubric", "spaced"}
                    and sp.offset <= lstrip_offset + tok_start + 1
                    and (sp.offset + sp.length) >= (lstrip_offset + tok_end)
                    for sp in ln.styles
                )
                has_entry_punct = (first_after in _ENTRY_PUNCT) or (rest_char in _ENTRY_PUNCT)
                has_grammar = bool(first_after in {"", ",", " ", "\t"} and _GRAMMAR_ABBREV_RE.match(rest))
                if not has_grammar:
                    m_var = _VARIANT_HEADWORDS_RE.match(after_tok)
                    if m_var:
                        has_grammar = bool(_GRAMMAR_ABBREV_RE.match(after_tok[m_var.end() :].lstrip()))

                line_x0 = _line_x0(ln)
                is_hanging = (
                    median_x0 is not None
                    and line_x0 is not None
                    and (median_x0 - line_x0) >= 12.0
                    and (tok[0].isupper() if tok else False)
                    and (has_entry_punct or has_grammar)
                )
                is_first_line_indent = (
                    median_x0 is not None
                    and line_x0 is not None
                    and (line_x0 - median_x0) >= 12.0
                    and (tok[0].isupper() if tok else False)
                    and (has_grammar or has_styled_lead)
                )

                method: str | None = None
                if _is_upper_token(tok):
                    method = "all_caps"
                elif has_styled_lead and (has_entry_punct or has_grammar):
                    method = "styled_lead"
                elif is_hanging:
                    method = "hanging_indent"
                elif is_first_line_indent:
                    method = "first_line_indent"
                elif tok[0].isupper() and (
                    has_grammar or re.match(r"^\s+[—–-]\s+", after_tok)
                ):
                    method = "entry_pattern"

                if method is None:
                    continue

                sort_key = alphabet_sort_key(tok, resolved, script_profile=script_profile)
                if not sort_key:
                    continue

                entries.append(
                    {
                        "page_id": page.id,
                        "page_index": page.index,
                        "region_id": reg.id,
                        "line_id": ln.id,
                        "reading_order": ln.reading_order,
                        "headword": tok,
                        "normalized": plain_tok,
                        "method": method,
                        "line_text": trimmed,
                        "sort_key": list(sort_key),
                        "out_of_order": False,
                    }
                )
    return entries


def _lnds_indices(keys: list[tuple[int, ...]]) -> set[int]:
    """Return indices forming one Longest Non-Decreasing Subsequence in O(N log N)."""
    n = len(keys)
    if n == 0:
        return set()
    tails: list[tuple[int, ...]] = []
    tail_idx: list[int] = []
    prev = [-1] * n

    for i, key in enumerate(keys):
        pos = bisect.bisect_right(tails, key)
        if pos == len(tails):
            tails.append(key)
            tail_idx.append(i)
        else:
            tails[pos] = key
            tail_idx[pos] = i
        if pos > 0:
            prev[i] = tail_idx[pos - 1]

    keep: set[int] = set()
    cur = tail_idx[-1]
    while cur != -1:
        keep.add(cur)
        cur = prev[cur]
    return keep


def audit_dictionary_order(
    project: TypolithProject,
    *,
    alphabet_profile: str = "auto",
    limit_entries: int = 300,
) -> dict[str, Any]:
    """Audit dictionary headword alphabetical ordering across all pages in a project."""
    resolved = resolve_alphabet_profile(
        alphabet_profile, script_profile=project.manifest.script_profile
    )
    pages = [project.get_page(pid) for pid in project.manifest.pages]
    entries = detect_dictionary_headwords(
        pages,
        alphabet_profile=resolved,
        script_profile=project.manifest.script_profile,
    )

    keys = [tuple(e["sort_key"]) for e in entries]
    keep = _lnds_indices(keys)

    out_indices = [i for i in range(len(entries)) if i not in keep]
    out_set = set(out_indices)
    for idx in out_set:
        entries[idx]["out_of_order"] = True

    # Group contiguous out-of-order entries on the same page into column-swap blocks vs isolated errors
    anomalies: list[dict[str, Any]] = []
    column_swap_suspects = 0

    def _nearest_in_order(start: int, step: int) -> str | None:
        j = start + step
        while 0 <= j < len(entries):
            if j in keep:
                return str(entries[j]["headword"])
            j += step
        return None

    k = 0
    while k < len(out_indices):
        run = [out_indices[k]]
        while (
            k + 1 < len(out_indices)
            and out_indices[k + 1] == run[-1] + 1
            and entries[out_indices[k + 1]]["page_id"] == entries[run[0]]["page_id"]
        ):
            k += 1
            run.append(out_indices[k])

        is_col_swap = (
            len(run) >= 2
            and all(keys[a] <= keys[b] for a, b in zip(run, run[1:]))
        )
        if is_col_swap:
            column_swap_suspects += len(run)

        for idx in run:
            e = entries[idx]
            anomalies.append(
                {
                    "kind": "column_order_swap" if is_col_swap else "out_of_order",
                    "page_id": e["page_id"],
                    "line_id": e["line_id"],
                    "region_id": e["region_id"],
                    "headword": e["headword"],
                    "line_text": e["line_text"],
                    "method": e["method"],
                    "prev_headword": _nearest_in_order(idx, -1),
                    "next_headword": _nearest_in_order(idx, 1),
                }
            )
        k += 1

    # Also detect accidental consecutive exact duplicates without homonym marker
    for i in range(1, len(entries)):
        if entries[i]["normalized"] == entries[i - 1]["normalized"]:
            after = entries[i]["line_text"][len(entries[i]["headword"]) :].lstrip(" ,.")
            if re.match(r"^(?:[1-9]|I|II|III|IV)\b", after):
                continue
            anomalies.append(
                {
                    "kind": "duplicate_headword",
                    "page_id": entries[i]["page_id"],
                    "line_id": entries[i]["line_id"],
                    "region_id": entries[i]["region_id"],
                    "headword": entries[i]["headword"],
                    "line_text": entries[i]["line_text"],
                    "method": entries[i]["method"],
                    "prev_headword": entries[i - 1]["headword"],
                    "next_headword": entries[i + 1]["headword"] if i + 1 < len(entries) else None,
                }
            )

    returned_entries = entries[:limit_entries]
    return {
        "alphabet_profile": alphabet_profile,
        "resolved_profile": resolved,
        "total_pages": len(pages),
        "total_headwords": len(entries),
        "anomaly_count": len(anomalies),
        "column_swap_suspects": column_swap_suspects,
        "truncated_entries": max(0, len(entries) - len(returned_entries)),
        "entries": returned_entries,
        "anomalies": anomalies[:limit_entries],
    }


def _classify_script_char(ch: str, script_profile: str) -> str | None:
    if not _is_letter(ch) and unicodedata.category(ch) != "Mn":
        return None
    cp = ord(ch)
    if (0x0370 <= cp <= 0x03FF) or (0x1F00 <= cp <= 0x1FFF):
        return "greek"
    if (0x0041 <= cp <= 0x024F) or (0x1E00 <= cp <= 0x1EFF):
        return "latin"
    if script_profile not in {"cu-synodal", "cu-prenikon", "belarusian-hist"}:
        if ch in _CS_DISTINCT_CHARS:
            return "cs"
        if (0x0460 <= cp <= 0x0489) or (0x2DE0 <= cp <= 0x2DFF) or (0xA640 <= cp <= 0xA69F):
            if script_profile == "pre-1918" and ch in _CS_PRE1918_IGNORED:
                return None
            return "cs"
    return None


def _detect_text_spans_for_line(
    line: TextLine, *, script_profile: str
) -> list[dict[str, Any]]:
    text = unicodedata.normalize("NFC", line.text)
    if not text:
        return []

    out: list[dict[str, Any]] = []

    # 1. Script switches: Greek & Latin contiguous phrases, plus Church Slavonic words
    tokens = list(re.finditer(r"\S+", text))
    # Classify each whitespace-separated token for greek / latin / cs
    tagged_tokens: list[tuple[int, int, str | None, int]] = []
    for m in tokens:
        s, e = m.start(), m.end()
        tok = text[s:e]
        kinds: set[str] = set()
        target_letters = 0
        other_letters = 0
        for ch in tok:
            k = _classify_script_char(ch, script_profile)
            if k is not None:
                kinds.add(k)
                if _is_letter(ch):
                    target_letters += 1
            elif _is_letter(ch):
                other_letters += 1
        chosen: str | None = None
        if kinds == {"greek"} and target_letters >= 1 and other_letters == 0:
            chosen = "greek"
        elif kinds == {"latin"} and other_letters == 0 and (
            target_letters >= 2 or (target_letters == 1 and re.fullmatch(r"[A-Za-z][.,;:!?)]*", tok))
        ):
            chosen = "latin"
        elif "cs" in kinds and other_letters == 0 or (
            "cs" in kinds and "latin" not in kinds and "greek" not in kinds
        ):
            # Whole Cyrillic word containing distinctive CS glyphs / titlos
            chosen = "cs"
        tagged_tokens.append((s, e, chosen, target_letters))

    idx = 0
    while idx < len(tagged_tokens):
        s, e, kind, lcount = tagged_tokens[idx]
        if kind is None:
            idx += 1
            continue
        run_start, run_end = s, e
        total_letters = lcount
        while idx + 1 < len(tagged_tokens) and tagged_tokens[idx + 1][2] == kind:
            gap = text[run_end : tagged_tokens[idx + 1][0]]
            if re.fullmatch(r"[\s,.;:–—\-()\[\]]+", gap):
                idx += 1
                run_end = tagged_tokens[idx][1]
                total_letters += tagged_tokens[idx][3]
            else:
                break

        # Trim trailing punctuation from highlighted span
        trimmed_end = run_end
        while trimmed_end > run_start and not _is_letter_or_mark(text[trimmed_end - 1]):
            trimmed_end -= 1
        while run_start < trimmed_end and not _is_letter_or_mark(text[run_start]):
            run_start += 1

        if trimmed_end > run_start and (kind != "latin" or total_letters >= 2):
            out.append(
                {
                    "line_id": line.id,
                    "offset": run_start,
                    "length": trimmed_end - run_start,
                    "kind": kind,
                    "snippet": text[run_start:trimmed_end],
                    "method": "unicode_script",
                    "score": 1.0,
                }
            )
        idx += 1

    # 2. Textual letter-spacing ("с л о в о")
    for m in _SPACED_LETTERS_RE.finditer(text):
        out.append(
            {
                "line_id": line.id,
                "offset": m.start(),
                "length": m.end() - m.start(),
                "kind": "spaced",
                "snippet": m.group(0),
                "method": "text_spacing",
                "score": 1.0,
            }
        )

    return out


def _measure_visual_slice_features(
    gray: np.ndarray,
    bg: float,
    x0: int,
    x1: int,
    *,
    min_ink_pixels: int = 32,
) -> dict[str, float] | None:
    """Measure stroke width, italic slant gain, and gap ratio on a horizontal slice ``[x0:x1]``."""
    h, total_w = gray.shape
    cx0 = max(0, min(total_w, int(x0)))
    cx1 = max(cx0, min(total_w, int(x1)))
    sub = gray[:, cx0:cx1]
    w = sub.shape[1]
    if h < 10 or w < 12:
        return None

    ink = sub < (bg - 35.0)
    if int(np.count_nonzero(ink)) < min_ink_pixels:
        return None

    # 1. Mean horizontal black-run length inside ink mask
    padded = np.pad(ink.astype(np.int8), ((0, 0), (1, 1)), mode="constant")
    diff = np.diff(padded, axis=1)
    starts = np.where(diff == 1)
    ends = np.where(diff == -1)
    runs = ends[1] - starts[1]
    if runs.size == 0:
        return None
    stroke_width = float(np.mean(runs))

    # 2. Shear variance comparison for italic slant
    ys = np.arange(h, dtype=np.float32) - (0.5 * (h - 1))
    best_pos_var = 0.0
    zero_var = 0.0
    best_k = 0.0
    ink_f = ink.astype(np.float32)
    for k in (-0.28, -0.18, -0.09, 0.0, 0.09, 0.18, 0.28):
        if k == 0.0:
            proj = np.sum(ink_f, axis=0)
            zero_var = float(np.var(proj))
        else:
            shifted = np.zeros_like(ink_f)
            shifts = np.round(k * ys).astype(np.int32)
            for r in range(h):
                sh = int(shifts[r])
                if sh == 0:
                    shifted[r] = ink_f[r]
                elif sh > 0 and sh < w:
                    shifted[r, sh:] = ink_f[r, : w - sh]
                elif sh < 0 and (-sh) < w:
                    shifted[r, : w + sh] = ink_f[r, -sh:]
            var_val = float(np.var(np.sum(shifted, axis=0)))
            if k > 0 and var_val > best_pos_var:
                best_pos_var = var_val
                best_k = k

    slant_gain = ((best_pos_var - zero_var) / max(1e-6, zero_var)) if zero_var > 0 else 0.0

    # 3. Median whitespace run between ink columns normalized by crop height
    col_has_ink = np.any(ink, axis=0)
    col_indices = np.where(col_has_ink)[0]
    gap_ratio = 0.0
    if col_indices.size > 0:
        inner = col_has_ink[col_indices[0] : col_indices[-1] + 1].astype(np.int8)
        white = (1 - inner).astype(np.int8)
        w_pad = np.pad(white, (1, 1), mode="constant")
        w_diff = np.diff(w_pad)
        w_starts = np.where(w_diff == 1)[0]
        w_ends = np.where(w_diff == -1)[0]
        w_runs = w_ends - w_starts
        if w_runs.size >= 3:
            gap_ratio = float(np.median(w_runs)) / float(h)

    return {
        "stroke_width": stroke_width,
        "slant_best_k": best_k,
        "slant_gain": slant_gain,
        "gap_ratio": gap_ratio,
    }


def _measure_visual_line_features(crop: Image.Image) -> dict[str, float] | None:
    """Measure stroke width, italic slant gain, and inter-glyph gap ratio from a crop."""
    gray = np.asarray(crop.convert("L"), dtype=np.float32)
    h, w = gray.shape
    if h < 10 or w < 16:
        return None
    bg = float(np.percentile(gray, 80.0))
    return _measure_visual_slice_features(gray, bg, 0, w, min_ink_pixels=80)


def _snap_boundary_to_low_ink(col_ink_counts: np.ndarray, approx_x: int, min_x: int, max_x: int, radius: int = 8) -> int:
    lo = max(min_x, approx_x - radius)
    hi = min(max_x, approx_x + radius)
    if hi <= lo:
        return approx_x
    window = col_ink_counts[lo : hi + 1]
    best_rel = int(np.argmin(window))
    return lo + best_rel


def _detect_inline_visual_styles(
    line: TextLine,
    crop: Image.Image,
    *,
    med_stroke: float,
    whole_line_kinds: set[str],
) -> list[dict[str, Any]]:
    """Detect inline bold/italic spans within a line crop using word-window visual features."""
    if "bold" in whole_line_kinds and "italic" in whole_line_kinds:
        return []
    text = unicodedata.normalize("NFC", line.text)
    if not text.strip():
        return []

    tokens = [(m.start(), m.end(), m.group(0)) for m in re.finditer(r"\S+", text)]
    if len(tokens) < 2:
        return []

    gray = np.asarray(crop.convert("L"), dtype=np.float32)
    h, w = gray.shape
    if h < 10 or w < 32:
        return []
    bg = float(np.percentile(gray, 80.0))
    ink_mask = gray < (bg - 35.0)
    col_counts = np.sum(ink_mask, axis=0)
    col_has_ink = col_counts > 0
    ink_cols = np.where(col_has_ink)[0]
    if ink_cols.size < 20:
        return []
    ix0 = int(ink_cols[0])
    ix1 = int(ink_cols[-1]) + 1
    ink_span = max(1, ix1 - ix0)

    lstrip_len = len(text) - len(text.lstrip())
    trimmed_len = max(1, len(text.rstrip()) - lstrip_len)

    def _char_to_x(ch_idx: int) -> int:
        rel = max(0.0, min(1.0, float(ch_idx - lstrip_len) / float(trimmed_len)))
        return ix0 + int(round(rel * ink_span))

    # Build token groups (>= 4 letters each when possible, otherwise combine adjacent short tokens)
    groups: list[tuple[int, int]] = []
    i = 0
    while i < len(tokens):
        s_off = tokens[i][0]
        e_off = tokens[i][1]
        letter_cnt = sum(1 for c in text[s_off:e_off] if _is_letter(c))
        j = i
        while letter_cnt < 4 and (j + 1) < len(tokens) and (e_off - s_off) < 18:
            j += 1
            e_off = tokens[j][1]
            letter_cnt += sum(1 for c in text[tokens[j][0] : e_off] if _is_letter(c))
        groups.append((s_off, e_off))
        i = j + 1

    if len(groups) < 2:
        return []

    measured_groups: list[tuple[int, int, dict[str, float]]] = []
    for gs, ge in groups:
        xs = _snap_boundary_to_low_ink(col_counts, _char_to_x(gs), ix0, ix1 - 1) if gs > lstrip_len else ix0
        xe = _snap_boundary_to_low_ink(col_counts, _char_to_x(ge), xs + 1, ix1) if ge < lstrip_len + trimmed_len else ix1
        if xe - xs < 12:
            continue
        feat = _measure_visual_slice_features(gray, bg, xs, xe, min_ink_pixels=24)
        if feat is not None:
            measured_groups.append((gs, ge, feat))

    if len(measured_groups) < 2:
        return []

    slice_strokes = sorted(f["stroke_width"] for _, _, f in measured_groups)
    min_slice_stroke = slice_strokes[0]
    med_slice_stroke = slice_strokes[len(slice_strokes) // 2]

    raw_hits: dict[str, list[tuple[int, int, float]]] = {"italic": [], "bold": []}
    for gs, ge, f in measured_groups:
        if "italic" not in whole_line_kinds:
            if f["slant_best_k"] >= 0.14 and f["slant_gain"] >= 0.16:
                raw_hits["italic"].append((gs, ge, f["slant_gain"]))
        if "bold" not in whole_line_kinds:
            # Inline bold headwords need both page-relative thickness and intra-line stroke contrast
            if (
                f["stroke_width"] >= max(2.6, med_stroke * 1.15, min_slice_stroke * 1.28)
                and f["stroke_width"] >= med_slice_stroke * 1.12
            ):
                ratio = f["stroke_width"] / max(1e-6, med_stroke)
                raw_hits["bold"].append((gs, ge, ratio))

    out: list[dict[str, Any]] = []
    for kind, intervals in raw_hits.items():
        if not intervals:
            continue
        # Merge intervals separated only by whitespace/punctuation (not non-matching word characters)
        merged: list[tuple[int, int, float]] = [intervals[0]]
        for s_off, e_off, score in intervals[1:]:
            prev_s, prev_e, prev_score = merged[-1]
            gap = text[prev_e:s_off]
            if len(gap) <= 4 and not any(_is_letter(c) for c in gap):
                merged[-1] = (prev_s, e_off, max(prev_score, score))
            else:
                merged.append((s_off, e_off, score))

        # Ignore degenerate case where merged spans cover the entire trimmed line
        trimmed_span = (lstrip_len, lstrip_len + trimmed_len)
        for s_off, e_off, score in merged:
            if len(merged) == 1 and s_off <= trimmed_span[0] and e_off >= trimmed_span[1]:
                continue
            out.append(
                {
                    "line_id": line.id,
                    "offset": s_off,
                    "length": e_off - s_off,
                    "kind": kind,
                    "snippet": text[s_off:e_off],
                    "method": f"visual_inline_{kind}",
                    "score": round(score, 3),
                }
            )
    return out


def detect_page_styles(
    project: TypolithProject,
    page_id: str,
    *,
    analyze_visual: bool = True,
    apply: bool = False,
    use_neural: bool | None = None,
    use_book_grammar: bool = True,
    skip_visual_line_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Detect script switches and typographic styles on a page (non-destructive unless ``apply=True``)."""
    page = project.get_page(page_id)
    script_profile = project.manifest.script_profile
    suggestions: list[dict[str, Any]] = []
    lines_by_id: dict[str, TextLine] = {}
    lines_scanned = 0

    for reg in sorted(page.regions, key=lambda r: r.reading_order):
        for ln in sorted(reg.lines, key=lambda item: item.reading_order):
            if not ln.text.strip():
                continue
            lines_scanned += 1
            lines_by_id[ln.id] = ln
            suggestions.extend(_detect_text_spans_for_line(ln, script_profile=script_profile))

    style_engine = "heuristic"
    skip_ids = set(skip_visual_line_ids) if skip_visual_line_ids else set()
    visual_lines = [ln for ln in lines_by_id.values() if ln.id not in skip_ids]
    img_path = project.effective_page_image_path(page.id)
    if analyze_visual and img_path.is_file():
        if skip_ids and not visual_lines:
            style_engine = "optical_aux"
        else:
            used_onnx = False
            if use_neural is not False and importlib.util.find_spec("onnxruntime") is not None:
                from typolith.engines.style_onnx import (
                    detect_page_styles_onnx,
                    resolve_default_style_model_path,
                )

                if resolve_default_style_model_path() is not None:
                    visual_page = page
                    if skip_ids:
                        visual_page = page.model_copy(
                            update={
                                "regions": [
                                    r.model_copy(
                                        update={"lines": [ln for ln in r.lines if ln.id not in skip_ids]}
                                    )
                                    for r in page.regions
                                    if any(ln.id not in skip_ids for ln in r.lines)
                                ]
                            }
                        )
                    onnx_suggestions = detect_page_styles_onnx(
                        visual_page,
                        img_path,
                        script_profile=script_profile,
                    )
                    for item in onnx_suggestions:
                        i0 = int(item["offset"])
                        i1 = i0 + int(item["length"])
                        overlaps_existing = any(
                            s["line_id"] == item["line_id"]
                            and s["kind"] == item["kind"]
                            and i0 < (int(s["offset"]) + int(s["length"]))
                            and i1 > int(s["offset"])
                            for s in suggestions
                        )
                        if not overlaps_existing:
                            suggestions.append(item)
                    style_engine = "optical_aux+onnx" if skip_ids else "onnx"
                    used_onnx = True

            if not used_onnx:
                if skip_ids:
                    style_engine = "optical_aux+heuristic"
                with Image.open(img_path) as im:
                    rgb = im.convert("RGB")
                    feats: list[tuple[TextLine, Image.Image, dict[str, float]]] = []
                    for ln in visual_lines:
                        if not (ln.polygon or ln.baseline):
                            continue
                        crop = crop_masked_line(rgb, ln, pad_x=4)
                        measured = _measure_visual_line_features(crop)
                        if measured is not None:
                            feats.append((ln, crop, measured))

                if feats:
                    strokes = sorted(f["stroke_width"] for _, _, f in feats)
                    gaps = sorted(f["gap_ratio"] for _, _, f in feats)
                    med_stroke = strokes[len(strokes) // 2]
                    med_gap = gaps[len(gaps) // 2]

                    for ln, crop, f in feats:
                        t_len = len(unicodedata.normalize("NFC", ln.text))
                        if t_len == 0:
                            continue
                        whole_kinds: set[str] = set()
                        if len(feats) >= 2 and f["stroke_width"] >= max(2.6, med_stroke * 1.32):
                            whole_kinds.add("bold")
                            suggestions.append(
                                {
                                    "line_id": ln.id,
                                    "offset": 0,
                                    "length": t_len,
                                    "kind": "bold",
                                    "snippet": ln.text.strip(),
                                    "method": "visual_stroke",
                                    "score": round(f["stroke_width"] / max(1e-6, med_stroke), 3),
                                }
                            )
                        if f["slant_best_k"] >= 0.14 and f["slant_gain"] >= 0.16:
                            whole_kinds.add("italic")
                            suggestions.append(
                                {
                                    "line_id": ln.id,
                                    "offset": 0,
                                    "length": t_len,
                                    "kind": "italic",
                                    "snippet": ln.text.strip(),
                                    "method": "visual_slant",
                                    "score": round(f["slant_gain"], 3),
                                }
                            )
                        non_space_chars = sum(1 for c in ln.text if not c.isspace())
                        if (
                            len(feats) >= 2
                            and non_space_chars >= 4
                            and f["gap_ratio"] >= max(0.28, med_gap * 1.65)
                        ):
                            whole_kinds.add("spaced")
                            suggestions.append(
                                {
                                    "line_id": ln.id,
                                    "offset": 0,
                                    "length": t_len,
                                    "kind": "spaced",
                                    "snippet": ln.text.strip(),
                                    "method": "visual_spacing",
                                    "score": round(f["gap_ratio"], 3),
                                }
                            )
                        suggestions.extend(
                            _detect_inline_visual_styles(
                                ln,
                                crop,
                                med_stroke=med_stroke,
                                whole_line_kinds=whole_kinds,
                            )
                        )

    book_grammar_applied = False
    book_grammar_suppressed = 0
    book_grammar_promoted = 0
    ambiguous_suggestions: list[dict[str, Any]] = []
    if use_book_grammar:
        grammar = learn_book_style_grammar(project, exclude_page_ids={page.id})
        if grammar.get("ready"):
            gram_res = apply_book_style_grammar(suggestions, grammar, lines_by_id=lines_by_id)
            suggestions = list(gram_res["suggestions"])
            book_grammar_applied = bool(gram_res["applied"])
            book_grammar_suppressed = len(gram_res["suppressed"])
            book_grammar_promoted = len(gram_res["promoted"])
            ambiguous_suggestions = list(gram_res["ambiguous"])

    applied_count = 0
    if apply and suggestions:
        color_for_kind = {**CANONICAL_SPAN_COLORS, "rubric": "#A82424"}
        changed = False
        touched_lines: list[TextLine] = []
        for item in suggestions:
            ln = lines_by_id.get(item["line_id"])
            if ln is None:
                continue
            key = (item["offset"], item["length"], item["kind"])
            existing = {(sp.offset, sp.length, sp.kind) for sp in ln.styles}
            if key in existing:
                continue
            kind: SpanKind = item["kind"]
            ln.styles.append(
                ColorSpan(
                    offset=item["offset"],
                    length=item["length"],
                    color=color_for_kind.get(kind, "#333333"),
                    kind=kind,
                )
            )
            touched_lines.append(ln)
            applied_count += 1
            changed = True
        for ln in touched_lines:
            ln.styles = coalesce_color_spans(ln.styles, text=ln.text)
        if changed:
            project.save_page(page)

    by_kind: dict[str, int] = {}
    for s in suggestions:
        by_kind[s["kind"]] = by_kind.get(s["kind"], 0) + 1

    return {
        "page_id": page.id,
        "analyze_visual": analyze_visual,
        "style_engine": style_engine,
        "applied": applied_count if apply else 0,
        "lines_scanned": lines_scanned,
        "total_suggestions": len(suggestions),
        "by_kind": by_kind,
        "suggestions": suggestions,
        "book_grammar_applied": book_grammar_applied,
        "book_grammar_suppressed": book_grammar_suppressed,
        "book_grammar_promoted": book_grammar_promoted,
        "ambiguous_suggestions": ambiguous_suggestions,
    }
