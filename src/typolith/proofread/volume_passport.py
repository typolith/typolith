from __future__ import annotations

from typing import Any

from typolith.proofread.dictionary_autopilot import run_dictionary_autopilot
from typolith.proofread.factory import build_book_quality_passport
from typolith.proofread.volume_lexicon import extract_volume_lexicon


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


def _quality_score(zone: Any, flagged_count: int) -> int:
    """Return the base priority score for a page traffic-light zone."""
    if zone == "red":
        return 20
    if zone == "yellow":
        return 8 + flagged_count * 2
    return 0


def _severity_key(entry: dict[str, Any]) -> tuple[Any, ...]:
    """Return the descending sort key for a prioritised page."""
    zone = entry.get("zone")
    mean_conf = entry.get("mean_conf")
    conf_value = mean_conf if isinstance(mean_conf, (int, float)) else None
    return (
        1 if zone == "red" else 0,
        (entry.get("autopilot_score") or 0)
        + _quality_score(zone, int(entry.get("flagged_count") or 0)),
        int(entry.get("flagged_count") or 0),
        -(conf_value or 1.0),
        -int(entry.get("page_index") or 0),
    )


def _lexicon_item_text(item: Any) -> str:
    """Render one adaptive-lexicon item while preserving its exact spelling."""
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        for key in ("token", "abbreviation", "abbr", "form", "text", "value", "raw"):
            value = item.get(key)
            if isinstance(value, str) and value.strip():
                details: list[str] = []
                for detail_key in ("count", "page_count", "pages", "mean_conf", "confidence"):
                    if item.get(detail_key) is not None:
                        details.append(
                            f"{detail_key}={_format_number(item.get(detail_key))}"
                        )
                suffix = f" ({', '.join(details)})" if details else ""
                return f"{value}{suffix}"
        return str(item)
    return str(item)


def _worst_line_fields(item: Any) -> tuple[Any, Any, Any, Any]:
    """Extract display fields from a worst-lines entry."""
    if not isinstance(item, dict):
        return "", "", "", item
    page_id = item.get("page_id", item.get("page", ""))
    line_id = item.get(
        "line_id", item.get("line_index", item.get("index", item.get("id", "")))
    )
    conf = item.get("conf", item.get("confidence", item.get("mean_conf")))
    text = item.get("text", "")
    if not text:
        flags = [
            key
            for key in ("low_conf", "disagree", "flagged", "unverified")
            if item.get(key)
        ]
        text = ", ".join(flags)
    return page_id, line_id, conf, text


def _build_priority_review_pages(
    quality_passport: dict[str, Any],
    autopilot: dict[str, Any] | None,
    max_problem_pages: int,
) -> tuple[list[dict[str, Any]], int, int, int]:
    """Merge quality and autopilot priorities into one ranked page list."""
    quality_pages = quality_passport.get("pages", []) or []
    quality_by_id: dict[Any, dict[str, Any]] = {}
    entries: dict[Any, dict[str, Any]] = {}

    for page in quality_pages:
        if not isinstance(page, dict):
            continue
        page_id = page.get("page_id")
        quality_by_id[page_id] = page
        zone = page.get("zone")
        if zone not in ("red", "yellow"):
            continue
        flagged_count = int(page.get("flagged_count") or 0)
        entries[page_id] = {
            "page_id": page_id,
            "page_index": page.get("page_index", 0),
            "zone": zone,
            "mean_conf": page.get("mean_conf"),
            "flagged_count": flagged_count,
            "autopilot_score": 0,
            "reasons": ["red_zone" if zone == "red" else "yellow_zone"],
        }

    if autopilot is not None:
        for item in autopilot.get("priority_pages") or []:
            if not isinstance(item, dict):
                continue
            page_id = item.get("page_id")
            quality_page = quality_by_id.get(page_id)
            entry = entries.get(page_id)
            if entry is None:
                entry = {
                    "page_id": page_id,
                    "page_index": quality_page.get("page_index", 0) if quality_page else 0,
                    "zone": quality_page.get("zone") if quality_page else None,
                    "mean_conf": quality_page.get("mean_conf") if quality_page else None,
                    "flagged_count": int(quality_page.get("flagged_count") or 0)
                    if quality_page
                    else 0,
                    "autopilot_score": 0,
                    "reasons": [],
                }
                entries[page_id] = entry
            entry["autopilot_score"] = item.get("score") or 0
            ap_reasons = item.get("reasons") or {}
            if isinstance(ap_reasons, dict):
                reason_iter: Any = ap_reasons.keys()
            elif isinstance(ap_reasons, (list, tuple, set)):
                reason_iter = ap_reasons
            else:
                reason_iter = [ap_reasons]
            for reason in reason_iter:
                reason_text = str(reason)
                if reason_text and reason_text not in entry["reasons"]:
                    entry["reasons"].append(reason_text)

    all_problem_pages = sorted(entries.values(), key=_severity_key, reverse=True)
    total_problem_pages = len(all_problem_pages)
    limit = max(0, int(max_problem_pages))
    priority_review_pages = all_problem_pages[:limit]
    shown_problem_pages = len(priority_review_pages)
    truncated_problem_pages = total_problem_pages - shown_problem_pages
    return (
        priority_review_pages,
        total_problem_pages,
        shown_problem_pages,
        truncated_problem_pages,
    )


def build_volume_passport(
    project: Any,
    *,
    worst_lines_limit: int = 30,
    max_problem_pages: int = 50,
    include_dict_autopilot: bool = False,
    dict_alphabet: str = "auto",
    dict_layout_mode: str = "auto",
    dict_numbering: str = "auto",
    dict_multi_alphabet: bool = True,
    dict_exclude_apparatus: bool = True,
    include_missed: bool = False,
    include_volume_lexicon: bool = False,
    lexicon_min_pages: int = 3,
    lexicon_min_count: int = 3,
    lexicon_min_conf: float = 0.90,
) -> dict[str, Any]:
    """Build a unified volume quality passport report."""
    quality_passport = build_book_quality_passport(
        project, worst_lines_limit=worst_lines_limit
    )

    stats = (
        project.index.get_stats()
        if hasattr(project, "index") and hasattr(project.index, "get_stats")
        else {}
    )

    autopilot: dict[str, Any] | None = None
    dict_section: dict[str, Any] | None = None
    if include_dict_autopilot:
        autopilot = run_dictionary_autopilot(
            project,
            alphabet_profile=dict_alphabet,
            layout_mode=dict_layout_mode,
            numbering_mode=dict_numbering,
            allow_multi_alphabet=dict_multi_alphabet,
            exclude_apparatus=dict_exclude_apparatus,
            include_missed_text=include_missed,
            max_priority_pages=max_problem_pages,
        )
        article_structure = autopilot.get("article_structure") or {}
        dict_section = {
            "total_pages": autopilot.get("total_pages", 0),
            "total_headwords": autopilot.get("total_headwords", 0),
            "total_entries": autopilot.get("total_entries", 0),
            "overall_lnds_pct": autopilot.get("overall_lnds_pct", 0),
            "column_swap_suspects": autopilot.get("column_swap_suspects", 0),
            "article_structure_counts": article_structure.get("counts", {}),
            "total_problem_pages": autopilot.get("total_problem_pages", 0),
            "shown_priority_pages": autopilot.get("shown_priority_pages", 0),
            "truncated_pages": autopilot.get("truncated_pages", 0),
            "priority_pages": autopilot.get("priority_pages", []),
            "missed_text": autopilot.get("missed_text"),
        }

    lex_section: dict[str, Any] | None = None
    if include_volume_lexicon:
        lex = extract_volume_lexicon(
            project,
            min_pages=lexicon_min_pages,
            min_count=lexicon_min_count,
            min_conf=lexicon_min_conf,
            max_top_items=25,
        )
        lex_section = {
            "min_pages": lexicon_min_pages,
            "min_count": lexicon_min_count,
            "min_conf": lexicon_min_conf,
            "stats": lex.get("stats", {}),
            "total_abbreviations": lex.get("total_abbreviations", 0),
            "truncated_abbreviations": lex.get("truncated_abbreviations", 0),
            "top_abbreviations": lex.get("top_abbreviations", []),
            "total_forms": lex.get("total_forms", 0),
            "truncated_forms": lex.get("truncated_forms", 0),
            "top_forms": lex.get("top_forms", []),
        }

    (
        priority_review_pages,
        total_problem_pages,
        shown_problem_pages,
        truncated_problem_pages,
    ) = _build_priority_review_pages(quality_passport, autopilot, max_problem_pages)

    total_lines = int(quality_passport.get("total_lines", 0))
    verified_lines = int(quality_passport.get("verified_lines", 0))
    verified_pct = (
        round(100.0 * verified_lines / total_lines, 2) if total_lines > 0 else 0.0
    )

    return {
        "passport_version": "1.0",
        "project": quality_passport.get("project", ""),
        "script_profile": quality_passport.get("script_profile", ""),
        "summary": {
            "total_pages": quality_passport.get("total_pages", 0),
            "green_pages": quality_passport.get("green_pages", 0),
            "yellow_pages": quality_passport.get("yellow_pages", 0),
            "red_pages": quality_passport.get("red_pages", 0),
            "unprocessed_pages": quality_passport.get("unprocessed_pages", 0),
            "total_lines": total_lines,
            "flagged_lines": quality_passport.get("flagged_lines", 0),
            "disagree_lines": quality_passport.get("disagree_lines", 0),
            "verified_lines": verified_lines,
            "verified_pct": verified_pct,
            "estimated_accuracy_pct": quality_passport.get(
                "estimated_accuracy_pct", 0.0
            ),
        },
        "quality": {
            "pages": quality_passport.get("pages", []),
            "worst_lines": quality_passport.get("worst_lines", []),
            "total_flagged_lines": quality_passport.get("total_flagged_lines", 0),
            "omitted_worst_lines": quality_passport.get("omitted_worst_lines", 0),
        },
        "stats": stats,
        "dictionary_autopilot": dict_section,
        "volume_lexicon": lex_section,
        "priority_review_pages": priority_review_pages,
        "total_problem_pages": total_problem_pages,
        "shown_problem_pages": shown_problem_pages,
        "truncated_problem_pages": truncated_problem_pages,
    }


def format_volume_passport_markdown(passport: dict[str, Any]) -> str:
    """Format a volume quality passport as readable Markdown."""
    project = passport.get("project") or ""
    lines: list[str] = [
        f"# Volume Quality Passport: {project}",
        "",
        "## Summary / Сводка",
        "",
        "| Metric / Показатель | Value / Значение |",
        "| --- | ---: |",
    ]

    summary = passport.get("summary") or {}
    summary_rows = (
        ("Total pages / Всего страниц", "total_pages"),
        ("Green pages / Зелёных страниц", "green_pages"),
        ("Yellow pages / Жёлтых страниц", "yellow_pages"),
        ("Red pages / Красных страниц", "red_pages"),
        ("Unprocessed pages / Необработанных страниц", "unprocessed_pages"),
        ("Total lines / Всего строк", "total_lines"),
        ("Verified lines / Проверенных строк", "verified_lines"),
        ("Verified % / Проверено, %", "verified_pct"),
        ("Flagged lines / Помеченных строк", "flagged_lines"),
        ("Disagree lines / Спорных строк", "disagree_lines"),
        ("Estimated accuracy % / Оценка точности, %", "estimated_accuracy_pct"),
    )
    for label, key in summary_rows:
        lines.append(f"| {label} | {_format_number(summary.get(key))} |")

    dict_section = passport.get("dictionary_autopilot")
    if isinstance(dict_section, dict):
        lines.extend(["", "## Dictionary Autopilot", ""])
        lines.append(
            f"- Pages / Страниц: {_format_number(dict_section.get('total_pages'))}"
        )
        lines.append(
            "- Headwords / Заголовков: "
            f"{_format_number(dict_section.get('total_headwords'))}"
        )
        lines.append(
            "- Entries / Статей: "
            f"{_format_number(dict_section.get('total_entries'))}"
        )
        lines.append(
            "- Overall LNDS % / Общий LNDS, %: "
            f"{_format_number(dict_section.get('overall_lnds_pct'))}"
        )
        lines.append(
            "- Column swap suspects / Подозрений на перестановку колонок: "
            f"{_format_number(dict_section.get('column_swap_suspects'))}"
        )
        counts = dict_section.get("article_structure_counts") or {}
        lines.append("- Article structure defects / Дефекты структуры статей:")
        if counts:
            for key, value in counts.items():
                lines.append(f"  - {_md_cell(key)}: {_format_number(value)}")
        else:
            lines.append("  - _None / Нет_")

    lex_section = passport.get("volume_lexicon")
    if isinstance(lex_section, dict):
        lines.extend(["", "## Adaptive Volume Lexicon", ""])
        lines.append(
            "- Total abbreviations / Всего сокращений: "
            f"{_format_number(lex_section.get('total_abbreviations'))}"
        )
        lines.append(
            "- Truncated abbreviations / Скрыто сокращений: "
            f"{_format_number(lex_section.get('truncated_abbreviations'))}"
        )
        lines.append(
            "- Total forms / Всего форм: "
            f"{_format_number(lex_section.get('total_forms'))}"
        )
        lines.append(
            "- Truncated forms / Скрыто форм: "
            f"{_format_number(lex_section.get('truncated_forms'))}"
        )
        top_abbreviations = lex_section.get("top_abbreviations") or []
        lines.append("- Top abbreviations / Топ сокращений:")
        if top_abbreviations:
            for item in top_abbreviations:
                lines.append(f"  - {_md_cell(_lexicon_item_text(item))}")
        else:
            lines.append("  - _None / Нет_")
        top_forms = lex_section.get("top_forms") or []
        lines.append("- Top forms / Топ форм:")
        if top_forms:
            for item in top_forms:
                lines.append(f"  - {_md_cell(_lexicon_item_text(item))}")
        else:
            lines.append("  - _None / Нет_")

    priority_pages = passport.get("priority_review_pages") or []
    lines.extend(["", "## Priority Review Pages", ""])
    if not priority_pages:
        lines.append("_No priority pages / Приоритетных страниц нет._")
    else:
        lines.append(
            "| # | Page | Zone | Mean conf | Flagged | Autopilot score | Reasons |"
        )
        lines.append("| ---: | --- | --- | ---: | ---: | ---: | --- |")
        for rank, item in enumerate(priority_pages, start=1):
            reasons = item.get("reasons") or []
            reasons_text = (
                ", ".join(_md_cell(reason) for reason in reasons) if reasons else "—"
            )
            lines.append(
                f"| {rank} | {_md_cell(item.get('page_id'))} | "
                f"{_md_cell(item.get('zone'))} | "
                f"{_format_number(item.get('mean_conf'))} | "
                f"{_format_number(item.get('flagged_count'))} | "
                f"{_format_number(item.get('autopilot_score'))} | "
                f"{reasons_text} |"
            )

    truncated = int(passport.get("truncated_problem_pages") or 0)
    if truncated > 0:
        shown = passport.get("shown_problem_pages", len(priority_pages))
        total = passport.get("total_problem_pages", shown + truncated)
        lines.extend(
            [
                "",
                f"> **Truncated / Усечено:** {truncated} problem page(s) not shown "
                f"({shown} shown of {total}). / {truncated} проблемных страниц не показано.",
            ]
        )

    quality_section = passport.get("quality") or {}
    worst_lines = quality_section.get("worst_lines") or []
    lines.extend(["", "## Worst Lines Sample", ""])
    if not worst_lines:
        lines.append("_No worst lines / Нет строк для просмотра._")
    else:
        lines.append("| Page | Line | Conf | Text / Flags |")
        lines.append("| --- | --- | ---: | --- |")
        for item in worst_lines:
            page_id, line_id, conf, text = _worst_line_fields(item)
            lines.append(
                f"| {_md_cell(page_id)} | {_md_cell(line_id)} | "
                f"{_format_number(conf)} | {_md_cell(text)} |"
            )

    omitted = int(quality_section.get("omitted_worst_lines") or 0)
    if omitted > 0:
        lines.extend(
            [
                "",
                f"> **Omitted / Скрыто:** {omitted} worst line(s) not shown.",
            ]
        )

    return "\n".join(lines) + "\n"
