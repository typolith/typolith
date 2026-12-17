from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator
from typing import Any

from typolith.proofread.dictionary import parse_dictionary_entries, parse_project_dictionary
from typolith.proofread.dictionary_engine import audit_dictionary_quality

# Loaded lazily inside run_dictionary_autopilot to prevent proofread <-> api circular imports.
scan_project_missed_text: Any = None

_CROSS_REF_RE = re.compile(
    r"(?:см\.|ср\.|вм\.|v\.|cf\.)\s+"
    r"([A-Za-zА-Яа-яЁёІіѢѣѲѳѴѵЀ-ӿ\u0370-\u03ff\u1f00-\u1fff\-]{2,})",
    re.IGNORECASE,
)

_BRACKET_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("(", ")", "()"),
    ("[", "]", "[]"),
    ("«", "»", "«»"),
)


def _normalize_headword(value: Any) -> str:
    """Normalize a headword for structural comparisons."""
    if value is None:
        return ""
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.casefold().strip()
    while text and not text[0].isalpha():
        text = text[1:]
    while text and not text[-1].isalpha():
        text = text[:-1]
    return text


def _raw_text(entry: dict[str, Any]) -> str:
    """Return an entry's raw text as a string."""
    value = entry.get("raw_text", "")
    if value is None:
        return ""
    return value if isinstance(value, str) else str(value)


def _iter_declared_cross_refs(entry: dict[str, Any]) -> Iterator[str]:
    """Yield declared cross-reference targets from an entry."""
    refs = entry.get("cross_refs") or []
    if isinstance(refs, (str, dict)):
        refs = [refs]
    for ref in refs:
        if isinstance(ref, str):
            if ref.strip():
                yield ref.strip()
        elif isinstance(ref, dict):
            for key in ("target", "headword", "text", "ref", "value"):
                value = ref.get(key)
                if isinstance(value, str) and value.strip():
                    yield value.strip()
                    break
        elif ref is not None:
            text = str(ref).strip()
            if text:
                yield text


def _has_cross_ref_marker(entry: dict[str, Any], raw: str) -> bool:
    """Return whether an entry contains a declared or textual cross-reference marker."""
    if _CROSS_REF_RE.search(raw):
        return True
    return any(True for _ in _iter_declared_cross_refs(entry))


def _has_non_empty_senses(senses: Any) -> bool:
    """Return whether a senses collection contains any non-empty value."""
    if not senses:
        return False
    if isinstance(senses, str):
        return bool(senses.strip())
    if isinstance(senses, dict):
        senses = list(senses.values())
    try:
        iterator = iter(senses)
    except TypeError:
        return bool(senses)
    for sense in iterator:
        if isinstance(sense, str):
            if sense.strip():
                return True
        elif isinstance(sense, dict):
            for value in sense.values():
                if isinstance(value, str):
                    if value.strip():
                        return True
                elif value:
                    return True
        elif sense:
            return True
    return False


def _has_unbalanced_pair(text: str, opening: str, closing: str) -> bool:
    """Return whether a bracket pair has a negative balance or a non-zero final balance."""
    balance = 0
    for char in text:
        if char == opening:
            balance += 1
        elif char == closing:
            balance -= 1
            if balance < 0:
                return True
    return balance != 0


def _body_after_headword(raw: str, headword: str) -> str:
    """Return the text after the first occurrence of the headword."""
    if not raw or not headword:
        return raw
    index = raw.find(headword)
    if index < 0:
        index = raw.casefold().find(headword.casefold())
    if index >= 0:
        return raw[index + len(headword) :]
    return raw


def _percentile(values: list[int], percentile: float) -> float:
    """Return an inclusive linearly interpolated percentile."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (len(ordered) - 1) * (percentile / 100.0)
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = rank - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _volume_letter_range(index: set[str]) -> tuple[set[str], str | None, str | None]:
    """Return leading letters plus minimum and maximum letters within a headword index."""
    letters = {word[0] for word in index if word}
    if not letters:
        return letters, None, None
    return letters, min(letters), max(letters)


def _in_volume_range(
    normalized_target: str,
    letters: set[str],
    min_letter: str | None,
    max_letter: str | None,
) -> bool:
    """Return whether a normalized target falls within the volume alphabet range."""
    if not normalized_target:
        return False
    letter = normalized_target[0]
    if letter in letters:
        return True
    if min_letter is not None and max_letter is not None:
        return min_letter <= letter <= max_letter
    return False


def audit_article_structure(
    entries: list[dict[str, Any]],
    *,
    max_entry_chars: int = 4000,
) -> dict[str, Any]:
    """Audit parsed dictionary entries for structural defects."""
    headword_index: set[str] = set()
    raw_lengths: list[int] = []
    for entry in entries:
        headword = entry.get("headword") or entry.get("normalized_headword") or ""
        normalized = _normalize_headword(headword)
        if normalized:
            headword_index.add(normalized)
        raw_lengths.append(len(_raw_text(entry)))

    letters, min_letter, max_letter = _volume_letter_range(headword_index)

    if len(entries) >= 20 and raw_lengths:
        p95 = _percentile(raw_lengths, 95.0)
        threshold = max(int(max_entry_chars), int(3 * p95))
    else:
        threshold = int(max_entry_chars)

    unbalanced_brackets: list[dict[str, Any]] = []
    dangling_cross_refs: list[dict[str, Any]] = []
    empty_definitions: list[dict[str, Any]] = []
    oversized_entries: list[dict[str, Any]] = []

    for entry in entries:
        raw = _raw_text(entry)
        headword = entry.get("headword") or ""
        page_id = entry.get("page_id")
        entry_id = entry.get("id")

        pairs = [
            label
            for opening, closing, label in _BRACKET_PAIRS
            if _has_unbalanced_pair(raw, opening, closing)
        ]
        if pairs:
            preview = raw.replace("\n", " ").strip()[:160]
            unbalanced_brackets.append(
                {
                    "entry_id": entry_id,
                    "headword": headword,
                    "page_id": page_id,
                    "pairs": pairs,
                    "raw_preview": preview,
                }
            )

        seen_targets: set[str] = set()
        targets = list(_iter_declared_cross_refs(entry))
        targets.extend(match.group(1) for match in _CROSS_REF_RE.finditer(raw))
        for target in targets:
            normalized_target = _normalize_headword(target)
            if not normalized_target or normalized_target in seen_targets:
                continue
            seen_targets.add(normalized_target)
            if normalized_target in headword_index:
                continue
            dangling_cross_refs.append(
                {
                    "entry_id": entry_id,
                    "headword": headword,
                    "page_id": page_id,
                    "target": target,
                    "normalized_target": normalized_target,
                    "in_volume_range": _in_volume_range(
                        normalized_target, letters, min_letter, max_letter
                    ),
                }
            )

        if (
            not entry.get("is_cross_ref_only")
            and not _has_cross_ref_marker(entry, raw)
            and not _has_non_empty_senses(entry.get("senses"))
        ):
            remainder = _body_after_headword(raw, str(headword))
            body_letters = sum(1 for char in remainder if char.isalpha())
            if body_letters < 3:
                empty_definitions.append(
                    {
                        "entry_id": entry_id,
                        "headword": headword,
                        "page_id": page_id,
                        "body_letters": body_letters,
                    }
                )

        char_len = len(raw)
        if char_len > threshold:
            oversized_entries.append(
                {
                    "entry_id": entry_id,
                    "headword": headword,
                    "page_id": page_id,
                    "char_len": char_len,
                    "threshold": threshold,
                }
            )

    counts = {
        "unbalanced_brackets": len(unbalanced_brackets),
        "dangling_cross_refs": len(dangling_cross_refs),
        "empty_definitions": len(empty_definitions),
        "oversized_entries": len(oversized_entries),
    }
    counts["total_issues"] = sum(counts.values())

    return {
        "total_entries": len(entries),
        "headword_index_size": len(headword_index),
        "alphabet_letters": sorted(letters),
        "min_letter": min_letter,
        "max_letter": max_letter,
        "threshold_chars": threshold,
        "counts": counts,
        "unbalanced_brackets": unbalanced_brackets,
        "dangling_cross_refs": dangling_cross_refs,
        "empty_definitions": empty_definitions,
        "oversized_entries": oversized_entries,
    }


def _add_problem(
    problems: dict[Any, dict[str, Any]],
    page_id: Any,
    reason: str,
    weight: int,
    example: str,
) -> None:
    """Add one scored reason occurrence to a priority page entry."""
    if page_id is None:
        return
    item = problems.get(page_id)
    if item is None:
        item = {"page_id": page_id, "score": 0, "reasons": {}, "examples": []}
        problems[page_id] = item
    item["score"] += weight
    reasons = item["reasons"]
    reasons[reason] = reasons.get(reason, 0) + 1
    item["examples"].append(example)


def _build_priority_pages(
    quality_audit: dict[str, Any],
    article_structure: dict[str, Any],
    missed_text: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Build and sort all scored priority page entries."""
    problems: dict[Any, dict[str, Any]] = {}

    for anomaly in quality_audit.get("anomalies") or []:
        kind = anomaly.get("kind")
        page_id = anomaly.get("page_id")
        headword = anomaly.get("headword") or ""
        if kind == "column_order_swap":
            _add_problem(
                problems,
                page_id,
                "column_swap_suspect",
                10,
                f"column_order_swap: {headword}",
            )
        elif kind in {"out_of_order", "duplicate_headword"}:
            _add_problem(
                problems,
                page_id,
                "alphabet_anomaly",
                5,
                f"{kind}: {headword}",
            )

    numbering = quality_audit.get("numbering") or {}
    for reversal in numbering.get("reversals") or []:
        _add_problem(
            problems,
            reversal.get("page_id"),
            "numbering_issue",
            4,
            "numbering reversal",
        )
    for duplicate in numbering.get("duplicate_numbers") or []:
        page_ids: list[Any] = []
        if duplicate.get("page_id") is not None:
            page_ids.append(duplicate.get("page_id"))
        for page_id in duplicate.get("page_ids") or []:
            page_ids.append(page_id)
        seen_page_ids: set[Any] = set()
        for page_id in page_ids:
            if page_id is None or page_id in seen_page_ids:
                continue
            seen_page_ids.add(page_id)
            _add_problem(
                problems,
                page_id,
                "numbering_issue",
                4,
                "duplicate number",
            )
    for gap in numbering.get("gaps") or []:
        _add_problem(
            problems,
            gap.get("before_page_id"),
            "numbering_issue",
            4,
            "numbering gap",
        )

    page_line_counts = quality_audit.get("page_line_counts") or {}
    for issue in page_line_counts.get("issues") or []:
        kind = issue.get("kind")
        if kind in {"empty_page", "low_line_count"}:
            _add_problem(
                problems,
                issue.get("page_id"),
                "low_line_count",
                4,
                f"page line issue: {kind}",
            )

    for finding in article_structure.get("unbalanced_brackets") or []:
        pairs = finding.get("pairs") or []
        _add_problem(
            problems,
            finding.get("page_id"),
            "unbalanced_brackets",
            3,
            f"unbalanced brackets {pairs}: {finding.get('headword') or ''}",
        )

    for finding in article_structure.get("oversized_entries") or []:
        _add_problem(
            problems,
            finding.get("page_id"),
            "oversized_entry",
            3,
            f"oversized entry ({finding.get('char_len')} chars): "
            f"{finding.get('headword') or ''}",
        )

    for finding in article_structure.get("empty_definitions") or []:
        _add_problem(
            problems,
            finding.get("page_id"),
            "empty_definition",
            2,
            f"empty definition: {finding.get('headword') or ''}",
        )

    for finding in article_structure.get("dangling_cross_refs") or []:
        if finding.get("in_volume_range") is True:
            _add_problem(
                problems,
                finding.get("page_id"),
                "dangling_cross_ref_in_range",
                1,
                f"dangling cross-ref in range: {finding.get('target') or ''}",
            )

    if isinstance(missed_text, dict):
        for card in missed_text.get("cards") or []:
            if not isinstance(card, dict):
                continue
            _add_problem(
                problems,
                card.get("page_id"),
                "missed_text",
                5,
                f"missed text: {card.get('kind') or ''} "
                f"({card.get('severity') or ''})",
            )

    items = list(problems.values())
    try:
        return sorted(items, key=lambda item: (-item["score"], item["page_id"]))
    except TypeError:
        return sorted(items, key=lambda item: (-item["score"], str(item["page_id"])))


def run_dictionary_autopilot(
    project_or_pages: Any,
    *,
    alphabet_profile: str | None = None,
    script_profile: str | None = None,
    layout_mode: str | None = None,
    numbering_mode: str | None = None,
    allow_multi_alphabet: bool | None = None,
    exclude_apparatus: bool | None = None,
    include_missed_text: bool = False,
    max_priority_pages: int = 30,
    max_entry_chars: int = 4000,
    limit_entries: int = 300,
) -> dict[str, Any]:
    """Run dictionary quality, structure, and missed-text checks and score priority pages."""
    is_project = hasattr(project_or_pages, "get_page")

    quality_audit = audit_dictionary_quality(
        project_or_pages,
        alphabet_profile=alphabet_profile,
        script_profile=script_profile,
        layout_mode=layout_mode,
        numbering_mode=numbering_mode,
        allow_multi_alphabet=allow_multi_alphabet,
        exclude_apparatus=exclude_apparatus,
        limit_entries=max(limit_entries, 1000),
    )

    if is_project:
        parsed = parse_project_dictionary(
            project_or_pages,
            alphabet_profile=alphabet_profile,
            layout_mode=layout_mode,
            exclude_apparatus=exclude_apparatus,
        )
    else:
        parsed = parse_dictionary_entries(
            list(project_or_pages),
            alphabet_profile=alphabet_profile or "auto",
            script_profile=script_profile or "cu-synodal",
            layout_mode=layout_mode or "auto",
            exclude_apparatus=True if exclude_apparatus is None else exclude_apparatus,
        )

    entries = list(parsed.get("entries") or [])
    total_entries = parsed.get("total_entries")
    if total_entries is None:
        total_entries = len(entries)

    article_structure = audit_article_structure(entries, max_entry_chars=max_entry_chars)

    missed_text: dict[str, Any] | None = None
    if include_missed_text:
        if is_project:
            try:
                scanner = scan_project_missed_text
                if scanner is None:
                    from typolith.api.missed_text_service import (
                        scan_project_missed_text as _scan_project_missed_text,
                    )

                    scanner = _scan_project_missed_text
                result = scanner(project_or_pages)
                missed_text = result if isinstance(result, dict) else {"cards": []}
            except Exception as exc:
                missed_text = {"error": str(exc), "cards": []}
        else:
            missed_text = {"cards": []}

    all_priority_pages = _build_priority_pages(quality_audit, article_structure, missed_text)
    limit = max(0, int(max_priority_pages))
    priority_pages = all_priority_pages[:limit]
    total_problem_pages = len(all_priority_pages)
    shown_priority_pages = len(priority_pages)
    truncated_pages = total_problem_pages - shown_priority_pages

    return {
        "total_pages": quality_audit.get("total_pages", 0),
        "total_headwords": quality_audit.get("total_headwords", 0),
        "total_entries": total_entries,
        "overall_lnds_pct": quality_audit.get("overall_lnds_pct", 0),
        "column_swap_suspects": quality_audit.get("column_swap_suspects", 0),
        "quality_audit": quality_audit,
        "article_structure": article_structure,
        "missed_text": missed_text,
        "total_problem_pages": total_problem_pages,
        "shown_priority_pages": shown_priority_pages,
        "truncated_pages": truncated_pages,
        "priority_pages": priority_pages,
    }


def _format_number(value: Any) -> str:
    """Format a numeric metric for Markdown."""
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return str(value)


def _md_cell(value: Any) -> str:
    """Escape a value for use inside a Markdown table cell."""
    text = "" if value is None else str(value)
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def format_autopilot_markdown(report: dict[str, Any]) -> str:
    """Format a dictionary autopilot report as neutral bilingual Markdown."""
    lines: list[str] = [
        "# Dictionary Autopilot Report / Отчёт автопилота словаря",
        "",
        "## Summary / Сводка",
        "",
        "| Metric / Показатель | Value / Значение |",
        "| --- | ---: |",
    ]

    summary_rows = (
        ("Pages / Страниц", "total_pages"),
        ("Headwords / Заголовков", "total_headwords"),
        ("Entries / Статей", "total_entries"),
        ("Overall LNDS % / Общий LNDS, %", "overall_lnds_pct"),
        ("Column swap suspects / Подозрений на перестановку колонок", "column_swap_suspects"),
        ("Total problem pages / Всего проблемных страниц", "total_problem_pages"),
        ("Shown priority pages / Показано приоритетных страниц", "shown_priority_pages"),
        ("Truncated pages / Скрыто приоритетных страниц", "truncated_pages"),
    )
    for label, key in summary_rows:
        lines.append(f"| {label} | {_format_number(report.get(key))} |")

    lines.extend(["", "## Priority Pages / Приоритетные страницы", ""])

    priority_pages = report.get("priority_pages") or []
    if not priority_pages:
        lines.append("_No problem pages / Проблемных страниц нет._")
    else:
        lines.append(
            "| Rank / № | Page / Страница | Score / Баллы | Reasons / Причины | Examples / Примеры |"
        )
        lines.append("| ---: | --- | ---: | --- | --- |")
        for rank, item in enumerate(priority_pages, start=1):
            reasons = item.get("reasons") or {}
            reasons_text = ", ".join(
                f"{_md_cell(reason)}: {_format_number(count)}"
                for reason, count in reasons.items()
            )
            if not reasons_text:
                reasons_text = "—"
            examples = item.get("examples") or []
            examples_text = "; ".join(_md_cell(example) for example in examples[:3])
            if len(examples) > 3:
                examples_text += "; …"
            if not examples_text:
                examples_text = "—"
            lines.append(
                f"| {rank} | {_md_cell(item.get('page_id'))} | "
                f"{_format_number(item.get('score'))} | "
                f"{_md_cell(reasons_text)} | {examples_text} |"
            )

    article_structure = report.get("article_structure") or {}
    counts = article_structure.get("counts") or {}
    lines.extend(
        [
            "",
            "## Article Structure / Структура статей",
            "",
            f"- Unbalanced brackets / Несбалансированные скобки: "
            f"{_format_number(counts.get('unbalanced_brackets', 0))}",
            f"- Dangling cross-refs / Висячие ссылки: "
            f"{_format_number(counts.get('dangling_cross_refs', 0))}",
            f"- Empty definitions / Пустые определения: "
            f"{_format_number(counts.get('empty_definitions', 0))}",
            f"- Oversized entries / Слишком длинные статьи: "
            f"{_format_number(counts.get('oversized_entries', 0))}",
            f"- Total issues / Всего дефектов: "
            f"{_format_number(counts.get('total_issues', 0))}",
        ]
    )

    missed_text = report.get("missed_text")
    if isinstance(missed_text, dict) and missed_text.get("error"):
        lines.extend(
            [
                "",
                f"> Missed text scan failed / Сбой проверки пропущенного текста: "
                f"{_md_cell(missed_text.get('error'))}",
            ]
        )

    truncated_pages = int(report.get("truncated_pages") or 0)
    if truncated_pages > 0:
        lines.extend(
            [
                "",
                f"> **Truncated / Усечено:** {truncated_pages} problem page(s) not shown "
                f"because of the priority page limit. / {truncated_pages} проблемных "
                f"страниц не показано из-за ограничения приоритетных страниц.",
            ]
        )

    return "\n".join(lines) + "\n"
