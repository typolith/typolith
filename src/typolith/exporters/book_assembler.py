"""Universal book assembler: cleans OCR lines, drops running headers, classifies
page regions, joins lines with pre-reform-aware dehyphenation, and builds chapters."""

from __future__ import annotations

import re
import statistics
import unicodedata
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from typing import Any

_CYR = "а-яёіѣѳѵ"
_CYR_UPPER = "А-ЯЁІѢѲѴ"
_CYR_LOWER = "а-яёіѣѳѵ"
_CYR_ALL = _CYR_UPPER + _CYR_LOWER

_HOMOGLYPHS = {
    "A": "А",
    "a": "а",
    "B": "В",
    "C": "С",
    "c": "с",
    "E": "Е",
    "e": "е",
    "H": "Н",
    "K": "К",
    "k": "к",
    "M": "М",
    "O": "О",
    "o": "о",
    "P": "Р",
    "p": "р",
    "T": "Т",
    "X": "Х",
    "x": "х",
    "y": "у",
    "i": "і",
}

_TOKEN_RE = re.compile(r"[A-Za-z" + _CYR_ALL + r"]+")
_CYR_CHAR_RE = re.compile(r"[" + _CYR_ALL + r"]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")

_STARS_RE = re.compile(r"\*{2,}")
_EDGE_UNDERSCORE_RE = re.compile(r"(?:^|\s)_+(?=\s|$)|(?<=\s)_+(?=\s|$)|^_+|_+$")
_STRAY_L_RE = re.compile(r"(?<=[" + _CYR_ALL + r"])l(?=[" + _CYR_LOWER + r"])")
_GLUED_RE = re.compile(r"(?<=[" + _CYR_LOWER + r"]{2})(?=[" + _CYR_UPPER + r"])")
_SPACES_RE = re.compile(r"\s+")

_HEADER_KEY_STRIP = "[]()—–-.,:; "

_GENERIC_HEADER_PATTERNS = (
    re.compile(r"^—\s*\d+\s*—?$"),
    re.compile(r"^\d+\s*—$"),
    re.compile(r"^глава\s+[ivx1lіупш]+\.?$"),
)

_KEEP_HYPHEN_PREFIXES = {
    "кое",
    "кой",
    "по",
    "троице",
    "санкт",
    "с",
    "северо",
    "юго",
    "восточно",
    "западно",
    "древне",
    "старо",
    "ново",
    "церковно",
}

_FOOTNOTE_MARKER_RE = re.compile(r"^\s*(\d{1,3}[\)\.]|[\*†‡§])\s+\S")
_TERMINAL_PUNCT = (".", "!", "?", "…", ":", "»")
_DEFAULT_CHAPTER_PATTERNS = (
    re.compile(r"^(Глава|ГЛАВА|Часть|ЧАСТЬ|Книга|КНИГА|Слово|СЛОВО)\s+([IVXLC\d]+)[\.\s:]?"),
)


def fix_cyrillic_homoglyphs(text: str) -> str:
    """Replace Latin lookalikes inside mixed Cyrillic+Latin tokens."""

    def _fix(match: re.Match[str]) -> str:
        token = match.group(0)
        cyr_count = len(_CYR_CHAR_RE.findall(token))
        if cyr_count < 2:
            return token
        for ch in token:
            if _LATIN_CHAR_RE.match(ch) and ch not in _HOMOGLYPHS:
                return token
        return "".join(_HOMOGLYPHS.get(ch, ch) for ch in token)

    return _TOKEN_RE.sub(_fix, text)


def clean_ocr_line(text: str) -> str:
    """Normalize an OCR line: NFC, homoglyphs, stars, underscores, stray l, glued words."""
    if not text:
        return ""
    out = unicodedata.normalize("NFC", text)
    out = fix_cyrillic_homoglyphs(out)
    out = _STARS_RE.sub("", out)
    out = _EDGE_UNDERSCORE_RE.sub(" ", out)
    out = _STRAY_L_RE.sub("", out)
    out = _GLUED_RE.sub(" ", out)
    out = _SPACES_RE.sub(" ", out)
    return out.strip()


def normalize_header_key(text: str) -> str:
    """Normalize a header line into a comparable key."""
    if not text:
        return ""
    out = text.lower()
    out = re.sub(r"\d", "#", out)
    out = _SPACES_RE.sub(" ", out).strip()
    return out.strip(_HEADER_KEY_STRIP)


def _bbox(line: Mapping[str, Any]) -> tuple[float, float, float, float] | None:
    bbox = line.get("bbox")
    if not bbox or len(bbox) < 4:
        return None
    try:
        return (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    except (TypeError, ValueError):
        return None


def collect_running_headers(
    pages: Sequence[Mapping[str, Any]],
    *,
    min_count: int = 4,
    top_ratio: float = 0.14,
) -> set[str]:
    """Collect normalized keys of lines repeated in the top zone across pages."""
    counts: dict[str, int] = {}
    for page in pages:
        page_h = float(page.get("height") or 0.0)
        if page_h <= 0:
            continue
        for line in page.get("lines") or []:
            bbox = _bbox(line)
            if bbox is None or bbox[1] >= page_h * top_ratio:
                continue
            key = normalize_header_key(str(line.get("text") or ""))
            if 1 <= len(key) <= 65:
                counts[key] = counts.get(key, 0) + 1
    return {key for key, count in counts.items() if count >= min_count}


def is_running_header(
    line: Mapping[str, Any],
    page_height: float,
    header_keys: AbstractSet[str] | None = None,
    *,
    top_ratio: float = 0.14,
    extra_patterns: Sequence[re.Pattern[str]] | None = None,
) -> bool:
    """Return True if the line looks like a running header or page marker."""
    if page_height <= 0:
        return False
    bbox = _bbox(line)
    if bbox is None or bbox[1] >= page_height * top_ratio:
        return False
    text = str(line.get("text") or "").strip()
    key = normalize_header_key(text)
    if header_keys and key in header_keys:
        return True
    low = text.lower()
    for pattern in _GENERIC_HEADER_PATTERNS:
        if pattern.match(low):
            return True
    if extra_patterns:
        for pattern in extra_patterns:
            if pattern.match(text) or pattern.match(low):
                return True
    if line.get("region_type") == "header":
        return True
    return False


def _ends_with_cyrillic_hyphen(line: str) -> bool:
    stripped = line.rstrip()
    if not stripped:
        return False
    if stripped[-1] not in ("-", "\u00ad"):
        return False
    if len(stripped) < 2:
        return False
    return bool(re.match(r"[" + _CYR_ALL + r"]", stripped[-2]))


def _trailing_word_prefix(line: str) -> str:
    stripped = line.rstrip()
    if stripped and stripped[-1] in ("-", "\u00ad"):
        stripped = stripped[:-1]
    match = re.search(r"([^\s]+)$", stripped)
    if not match:
        return ""
    word = match.group(1)
    word = word.strip(".,;:!?()[]«»\"'")
    return word.lower()


def join_book_lines(lines: Sequence[str]) -> str:
    """Join OCR lines into flowing text with pre-reform-aware dehyphenation."""
    parts: list[str] = []
    for raw in lines:
        line = (raw or "").strip()
        if not line:
            continue
        if not parts:
            parts.append(line)
            continue
        prev = parts[-1]
        if _ends_with_cyrillic_hyphen(prev) and re.match(r"[" + _CYR_ALL + r"]", line):
            prefix = _trailing_word_prefix(prev)
            keep = prefix in _KEEP_HYPHEN_PREFIXES or bool(
                re.match(r"[" + _CYR_UPPER + r"]", line)
            )
            if keep:
                parts[-1] = prev + line
            else:
                parts[-1] = prev[:-1] + line
        else:
            parts.append(line)
    return " ".join(parts)


def classify_page_lines(
    page: Mapping[str, Any],
    *,
    footnote_height_ratio: float = 0.82,
    footnote_gap_factor: float = 1.8,
    margin_x_ratio: float = 0.18,
    max_marginalia_chars: int = 40,
) -> dict[str, list[dict[str, Any]]]:
    """Classify page lines into body, footnotes and marginalia."""
    result: dict[str, list[dict[str, Any]]] = {
        "body": [],
        "footnotes": [],
        "marginalia": [],
    }
    page_w = float(page.get("width") or 0.0)
    page_h = float(page.get("height") or 0.0)
    lines = list(page.get("lines") or [])

    heights: list[float] = []
    for line in lines:
        bbox = _bbox(line)
        if bbox is not None:
            h = bbox[3] - bbox[1]
            if h > 0:
                heights.append(h)
    median_h = statistics.median(heights) if heights else 0.0

    prev_bottom: float | None = None
    sticky_footnote = False

    for line in lines:
        copy = dict(line)
        text = str(copy.get("text") or "")
        region = copy.get("region_type")
        bbox = _bbox(copy)

        if region == "page-number":
            continue
        if region == "footnote":
            result["footnotes"].append(copy)
            continue
        if region == "marginalia":
            result["marginalia"].append(copy)
            continue

        if bbox is not None and page_w > 0:
            x0, y0, x1, y1 = bbox
            narrow = (x1 - x0) <= page_w * margin_x_ratio
            outer_left = x1 <= page_w * margin_x_ratio
            outer_right = x0 >= page_w * (1.0 - margin_x_ratio)
            if narrow and (outer_left or outer_right) and len(text.strip()) <= max_marginalia_chars:
                result["marginalia"].append(copy)
                continue

        if bbox is not None:
            x0, y0, x1, y1 = bbox
            h = y1 - y0
            gap = (y0 - prev_bottom) if prev_bottom is not None else 0.0
            prev_bottom = y1

            in_lower = page_h > 0 and y0 >= page_h * 0.45
            small = median_h > 0 and h < median_h * footnote_height_ratio
            marked = bool(_FOOTNOTE_MARKER_RE.match(text))
            big_gap = median_h > 0 and gap > median_h * footnote_gap_factor

            if in_lower and (marked or small or (big_gap and small)):
                result["footnotes"].append(copy)
                if page_h > 0 and y0 >= page_h * 0.50 and small:
                    sticky_footnote = True
                continue
            if sticky_footnote and small:
                result["footnotes"].append(copy)
                continue
            if sticky_footnote and in_lower and not marked:
                result["footnotes"].append(copy)
                continue

        result["body"].append(copy)

    return result


def _resolve_edits(
    edits: Mapping[str, Any] | None,
    slug: str,
) -> Mapping[str, Any]:
    if not edits:
        return {}
    if slug and slug in edits and isinstance(edits[slug], Mapping):
        return edits[slug]
    return edits


def _line_id(line: Mapping[str, Any], index: int) -> str:
    for key in ("id", "line_id"):
        if key in line and line[key] is not None:
            return str(line[key])
    return str(index)


def _matches_chapter(text: str, patterns: Sequence[str | re.Pattern[str]]) -> bool:
    for pattern in patterns:
        if isinstance(pattern, str):
            if re.match(pattern, text):
                return True
        elif pattern.match(text):
            return True
    return False


def _ends_terminal(text: str) -> bool:
    stripped = text.rstrip()
    if not stripped:
        return True
    if stripped.endswith("-") or stripped.endswith("\u00ad"):
        return False
    return stripped.endswith(_TERMINAL_PUNCT)


def assemble_book(
    pages: Sequence[Mapping[str, Any]],
    *,
    edits: Mapping[str, Any] | None = None,
    slug: str = "",
    chapter_patterns: Sequence[str | re.Pattern[str]] | None = None,
    min_header_count: int = 4,
    drop_running_headers: bool = True,
    apply_clean: bool = True,
) -> dict[str, Any]:
    """Assemble a book from page line data into chapters, footnotes and marginalia."""
    resolved_edits = _resolve_edits(edits, slug)
    patterns: Sequence[str | re.Pattern[str]] = (
        _DEFAULT_CHAPTER_PATTERNS if chapter_patterns is None else chapter_patterns
    )

    stats = {
        "pages_total": len(pages),
        "lines_kept": 0,
        "lines_deleted_by_edit": 0,
        "lines_edited": 0,
        "headers_dropped": 0,
        "footnotes_count": 0,
        "marginalia_count": 0,
        "chapters_count": 0,
        "paragraphs_count": 0,
        "words_count": 0,
    }

    edited_pages: list[dict[str, Any]] = []
    for page_index, page in enumerate(pages):
        page_num = page.get("page_num", page_index + 1)
        page_edits = resolved_edits.get(str(page_num), {}) if resolved_edits else {}
        new_lines: list[dict[str, Any]] = []
        for idx, line in enumerate(page.get("lines") or []):
            lid = _line_id(line, idx)
            copy = dict(line)
            if lid in page_edits:
                replacement = page_edits[lid]
                if replacement is None:
                    stats["lines_deleted_by_edit"] += 1
                    continue
                copy["text"] = str(replacement)
                stats["lines_edited"] += 1
            text = str(copy.get("text") or "")
            if apply_clean:
                text = clean_ocr_line(text)
            copy["text"] = text
            new_lines.append(copy)
        edited_pages.append(
            {
                "page_num": page_num,
                "width": page.get("width"),
                "height": page.get("height"),
                "lines": new_lines,
            }
        )

    header_keys = collect_running_headers(edited_pages, min_count=min_header_count)

    chapters: list[dict[str, Any]] = []
    footnotes: list[dict[str, Any]] = []
    marginalia: list[dict[str, Any]] = []

    current_chapter: dict[str, Any] | None = None
    current_paragraph_lines: list[str] = []

    def _flush_paragraph(fallback_page: int = 1) -> None:
        nonlocal current_chapter, current_paragraph_lines
        if not current_paragraph_lines:
            return
        text = join_book_lines(current_paragraph_lines)
        current_paragraph_lines = []
        if not text:
            return
        if current_chapter is None:
            current_chapter = {
                "title": "",
                "start_page": fallback_page,
                "end_page": fallback_page,
                "paragraphs": [],
            }
            chapters.append(current_chapter)
        current_chapter["paragraphs"].append(text)

    for page in edited_pages:
        page_num = int(page["page_num"])
        page_w = float(page.get("width") or 0.0)
        page_h = float(page.get("height") or 0.0)
        kept_lines: list[dict[str, Any]] = []
        for line in page["lines"]:
            if drop_running_headers and is_running_header(line, page_h, header_keys):
                stats["headers_dropped"] += 1
                continue
            kept_lines.append(line)

        classified = classify_page_lines(
            {
                "width": page.get("width"),
                "height": page.get("height"),
                "lines": kept_lines,
            }
        )

        for fn in classified["footnotes"]:
            text = str(fn.get("text") or "").strip()
            if text:
                footnotes.append({"page_num": page_num, "text": text})
        for mg in classified["marginalia"]:
            text = str(mg.get("text") or "").strip()
            if text:
                marginalia.append({"page_num": page_num, "text": text})

        body_lines = classified["body"]
        stats["lines_kept"] += len(body_lines)

        prev_bottom: float | None = None
        prev_text: str | None = None
        prev_bbox: tuple[float, float, float, float] | None = None
        for line_idx, line in enumerate(body_lines):
            text = str(line.get("text") or "").strip()
            if not text:
                continue
            bbox = _bbox(line)

            if line_idx == 0 and current_paragraph_lines:
                if _matches_chapter(text, patterns):
                    _flush_paragraph(page_num)
                else:
                    prev_last = current_paragraph_lines[-1]
                    ends_hyphen = prev_last.rstrip().endswith(("-", "\u00ad"))
                    not_terminal = not _ends_terminal(prev_last)
                    starts_lower = bool(re.match(r"[" + _CYR_LOWER + r"]", text))
                    if not (ends_hyphen or (not_terminal and starts_lower)):
                        _flush_paragraph(page_num)

            if _matches_chapter(text, patterns):
                _flush_paragraph(page_num)
                current_chapter = {
                    "title": text,
                    "start_page": page_num,
                    "end_page": page_num,
                    "paragraphs": [],
                }
                chapters.append(current_chapter)
                prev_bottom = bbox[3] if bbox else prev_bottom
                prev_text = text
                prev_bbox = bbox if bbox else prev_bbox
                continue

            if current_chapter is None:
                current_chapter = {
                    "title": "",
                    "start_page": page_num,
                    "end_page": page_num,
                    "paragraphs": [],
                }
                chapters.append(current_chapter)
            current_chapter["end_page"] = page_num

            if line_idx > 0 and prev_text is not None:
                line_h = (bbox[3] - bbox[1]) if bbox is not None else 0.0
                big_gap = False
                if bbox is not None and prev_bottom is not None and line_h > 0:
                    gap = bbox[1] - prev_bottom
                    if gap > line_h * 0.8:
                        big_gap = True
                has_indent = (
                    bbox is not None
                    and prev_bbox is not None
                    and line_h > 0
                    and bbox[0] > prev_bbox[0] + line_h * 0.5
                )
                short_prev_line = (
                    prev_bbox is not None
                    and page_w > 0
                    and (prev_bbox[2] - prev_bbox[0]) < page_w * 0.55
                )
                if big_gap or (
                    _ends_terminal(prev_text)
                    and (has_indent or short_prev_line or bbox is None)
                ):
                    _flush_paragraph(page_num)

            current_paragraph_lines.append(text)
            prev_bottom = bbox[3] if bbox else prev_bottom
            prev_text = text
            prev_bbox = bbox if bbox else prev_bbox

    _flush_paragraph(len(pages) or 1)

    if not chapters:
        chapters.append(
            {
                "title": "",
                "start_page": 1,
                "end_page": len(pages),
                "paragraphs": [],
            }
        )

    paragraphs_count = sum(len(ch["paragraphs"]) for ch in chapters)
    words_count = sum(
        len(p.split()) for ch in chapters for p in ch["paragraphs"]
    )

    stats["footnotes_count"] = len(footnotes)
    stats["marginalia_count"] = len(marginalia)
    stats["chapters_count"] = len(chapters)
    stats["paragraphs_count"] = paragraphs_count
    stats["words_count"] = words_count

    return {
        "chapters": chapters,
        "footnotes": footnotes,
        "marginalia": marginalia,
        "stats": stats,
    }


__all__ = [
    "fix_cyrillic_homoglyphs",
    "clean_ocr_line",
    "normalize_header_key",
    "collect_running_headers",
    "is_running_header",
    "join_book_lines",
    "classify_page_lines",
    "assemble_book",
]
