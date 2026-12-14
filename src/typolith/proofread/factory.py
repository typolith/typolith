"""Multi-volume digitization factory runner and book-wide quality audit reports."""

from __future__ import annotations

import html
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from typolith.proofread import clusters as _clusters_mod

if TYPE_CHECKING:
    from typolith.storage.project import TypolithProject

_SLUG_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def _slugify_source(source: Path, used: set[str]) -> str:
    raw_name = source.name or "volume"
    cleaned = _SLUG_SAFE_RE.sub("_", raw_name).strip("._-") or "volume"
    candidate = cleaned
    suffix = 2
    while candidate in used:
        candidate = f"{cleaned}_{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate


def _collect_book_typos_safe(project: TypolithProject) -> tuple[int, dict[tuple[str, str], list[str]]]:
    """Safely query book-wide typo diagnostics without failing on empty or unindexed projects."""
    line_typos: dict[tuple[str, str], list[str]] = {}
    try:
        finder = getattr(_clusters_mod, "find_book_typos", None)
        if callable(finder):
            res = finder(project)
            if isinstance(res, dict):
                count = int(res.get("typo_words", res.get("count", len(res.get("typos", [])))))
                items = res.get("typos") or res.get("clusters") or []
            elif isinstance(res, list):
                count = len(res)
                items = res
            else:
                return 0, line_typos
        else:
            res = _clusters_mod.analyze_word_clusters(
                project,
                filter_mode="typos",
                limit=500,
                max_occurrences=40,
            )
            count = int(res.get("typo_words", 0))
            items = res.get("clusters", [])

        for item in items:
            if not isinstance(item, dict):
                continue
            word = str(item.get("word") or "")
            if not word:
                continue
            for occ in item.get("occurrences", []):
                if not isinstance(occ, dict):
                    continue
                pid = str(occ.get("page_id") or "")
                lid = str(occ.get("line_id") or "")
                if pid and lid:
                    bucket = line_typos.setdefault((pid, lid), [])
                    if word not in bucket:
                        bucket.append(word)
        return count, line_typos
    except Exception:
        return 0, line_typos


def _summarize_range_reason(pages: list[dict[str, Any]]) -> str:
    disagree = sum(int(p["disagree_lines"]) for p in pages)
    low_conf = sum(int(p["low_conf_lines"]) for p in pages)
    empty = sum(int(p["empty_lines"]) for p in pages)
    no_lines = sum(1 for p in pages if int(p["total_lines"]) == 0)

    parts: list[str] = []
    if disagree > 0:
        parts.append(f"{disagree} disagree line{'s' if disagree != 1 else ''}")
    if low_conf > 0:
        parts.append(f"{low_conf} low-confidence line{'s' if low_conf != 1 else ''}")
    if empty > 0:
        parts.append(f"{empty} empty line{'s' if empty != 1 else ''}")
    if no_lines > 0:
        parts.append(f"{no_lines} unsegmented page{'s' if no_lines != 1 else ''}")
    return ", ".join(parts) if parts else "needs manual review"


def audit_project_quality(
    project: TypolithProject,
    *,
    low_conf_threshold: float = 0.78,
    max_queue_items: int = 200,
) -> dict[str, Any]:
    """Compute book-wide quality metrics, flagged page ranges, and a ranked review queue."""
    page_ids = list(project.manifest.pages)
    book_typo_count, line_typos = _collect_book_typos_safe(project)

    total_pages = len(page_ids)
    verified_pages = 0
    total_lines = 0
    verified_lines = 0
    low_conf_lines = 0
    empty_lines = 0
    disagree_lines = 0

    all_confs: list[float] = []
    accuracy_scores: list[float] = []
    per_page: list[dict[str, Any]] = []
    queue_candidates: list[dict[str, Any]] = []

    for p_idx, pid in enumerate(page_ids):
        page = project.get_page(pid)
        page_lines = [ln for reg in page.regions for ln in reg.lines]

        p_total = len(page_lines)
        p_verified = 0
        p_low_conf = 0
        p_empty = 0
        p_disagree = 0
        p_confs: list[float] = []

        for ln in page_lines:
            total_lines += 1
            text_clean = ln.text.strip()
            is_empty = len(text_clean) == 0
            is_verified = ln.status == "verified"
            is_disagree = ln.status == "disagree"
            is_low_conf = (ln.status == "low_conf") or (
                ln.conf is not None and ln.conf < low_conf_threshold and not is_verified
            )

            if ln.conf is not None:
                all_confs.append(float(ln.conf))
                p_confs.append(float(ln.conf))

            if is_verified:
                verified_lines += 1
                p_verified += 1
                accuracy_scores.append(1.0)
            elif is_empty:
                accuracy_scores.append(0.0)
            elif ln.conf is not None:
                base_score = max(0.0, min(1.0, float(ln.conf)))
                if is_disagree:
                    base_score = min(base_score, 0.65)
                accuracy_scores.append(base_score)
            else:
                accuracy_scores.append(0.60 if (is_disagree or is_low_conf) else 0.85)

            if is_empty:
                empty_lines += 1
                p_empty += 1
            if is_disagree:
                disagree_lines += 1
                p_disagree += 1
            if is_low_conf:
                low_conf_lines += 1
                p_low_conf += 1

            if not is_verified:
                reasons: list[str] = []
                priority = 0.0
                if is_disagree:
                    reasons.append("disagree")
                    priority += 50.0
                if is_empty:
                    reasons.append("empty_line")
                    priority += 40.0
                if is_low_conf:
                    reasons.append("low_conf")
                    if ln.conf is not None:
                        deficit = max(0.0, low_conf_threshold - float(ln.conf))
                        priority += 30.0 + 20.0 * deficit
                    else:
                        priority += 30.0
                if (pid, ln.id) in line_typos:
                    reasons.append("book_typo")
                    priority += 25.0

                if reasons:
                    queue_candidates.append(
                        {
                            "page_id": pid,
                            "page_index": p_idx,
                            "reading_order": ln.reading_order,
                            "line_id": ln.id,
                            "text": ln.text,
                            "conf": round(float(ln.conf), 4) if ln.conf is not None else None,
                            "status": ln.status,
                            "reasons": reasons,
                            "priority_score": round(priority, 2),
                        }
                    )

        page_is_verified = (page.status == "verified") or (p_total > 0 and p_verified == p_total)
        if page_is_verified:
            verified_pages += 1

        p_avg_conf = round(sum(p_confs) / len(p_confs), 4) if p_confs else None
        p_reasons: list[str] = []
        if p_disagree > 0:
            p_reasons.append("disagree")
        if p_low_conf > 0:
            p_reasons.append("low_conf")
        if p_empty > 0:
            p_reasons.append("empty_lines")
        if p_total == 0 and not page_is_verified:
            p_reasons.append("no_lines")
        if (
            p_avg_conf is not None
            and p_avg_conf < low_conf_threshold
            and not page_is_verified
            and "low_conf" not in p_reasons
        ):
            p_reasons.append("low_conf")

        needs_review = len(p_reasons) > 0 and not page_is_verified
        per_page.append(
            {
                "page_id": pid,
                "page_index": p_idx,
                "page_number": p_idx + 1,
                "status": page.status,
                "total_lines": p_total,
                "verified_lines": p_verified,
                "low_conf_lines": p_low_conf,
                "empty_lines": p_empty,
                "disagree_lines": p_disagree,
                "avg_confidence": p_avg_conf,
                "needs_review": needs_review,
                "reasons": p_reasons,
            }
        )

    flagged_ranges: list[dict[str, Any]] = []
    cluster: list[dict[str, Any]] = []
    for p_entry in per_page:
        if p_entry["needs_review"]:
            if cluster and int(p_entry["page_index"]) != int(cluster[-1]["page_index"]) + 1:
                flagged_ranges.append(
                    {
                        "start_page_id": cluster[0]["page_id"],
                        "end_page_id": cluster[-1]["page_id"],
                        "start_page_index": cluster[0]["page_index"],
                        "end_page_index": cluster[-1]["page_index"],
                        "page_count": len(cluster),
                        "page_ids": [c["page_id"] for c in cluster],
                        "reason": _summarize_range_reason(cluster),
                    }
                )
                cluster = []
            cluster.append(p_entry)
        elif cluster:
            flagged_ranges.append(
                {
                    "start_page_id": cluster[0]["page_id"],
                    "end_page_id": cluster[-1]["page_id"],
                    "start_page_index": cluster[0]["page_index"],
                    "end_page_index": cluster[-1]["page_index"],
                    "page_count": len(cluster),
                    "page_ids": [c["page_id"] for c in cluster],
                    "reason": _summarize_range_reason(cluster),
                }
            )
            cluster = []
    if cluster:
        flagged_ranges.append(
            {
                "start_page_id": cluster[0]["page_id"],
                "end_page_id": cluster[-1]["page_id"],
                "start_page_index": cluster[0]["page_index"],
                "end_page_index": cluster[-1]["page_index"],
                "page_count": len(cluster),
                "page_ids": [c["page_id"] for c in cluster],
                "reason": _summarize_range_reason(cluster),
            }
        )

    queue_candidates.sort(
        key=lambda item: (
            -float(item["priority_score"]),
            int(item["page_index"]),
            int(item["reading_order"]),
            str(item["line_id"]),
        )
    )
    cap = max(0, int(max_queue_items))
    review_queue = [
        {
            "page_id": item["page_id"],
            "line_id": item["line_id"],
            "text": item["text"],
            "conf": item["conf"],
            "status": item["status"],
            "reasons": item["reasons"],
            "priority_score": item["priority_score"],
        }
        for item in queue_candidates[:cap]
    ]

    avg_confidence = round(sum(all_confs) / len(all_confs), 4) if all_confs else None
    estimated_accuracy_pct = (
        round(100.0 * sum(accuracy_scores) / len(accuracy_scores), 2)
        if accuracy_scores
        else 0.0
    )

    completeness: dict[str, Any] | None = None
    try:
        from typolith.api.missed_text_service import get_project_completeness

        completeness = get_project_completeness(project, include_scan=True)
    except Exception:
        completeness = None

    return {
        "kind": "project_audit",
        "project_name": project.manifest.name,
        "script_profile": project.manifest.script_profile,
        "low_conf_threshold": low_conf_threshold,
        "total_pages": total_pages,
        "verified_pages": verified_pages,
        "total_lines": total_lines,
        "verified_lines": verified_lines,
        "avg_confidence": avg_confidence,
        "estimated_accuracy_pct": estimated_accuracy_pct,
        "low_conf_lines": low_conf_lines,
        "empty_lines": empty_lines,
        "disagree_lines": disagree_lines,
        "book_typo_count": book_typo_count,
        "completeness": completeness,
        "per_page": per_page,
        "flagged_ranges": flagged_ranges,
        "review_queue_total": len(queue_candidates),
        "review_queue": review_queue,
    }


def _esc(val: Any) -> str:
    return html.escape(str(val if val is not None else ""), quote=True)


def _fmt_conf(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{float(val) * 100.0:.1f}%"


_HTML_STYLE = """
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #1e293b; background: #f8fafc; margin: 0; padding: 24px; line-height: 1.45; }
.wrap { max-width: 1120px; margin: 0 auto; }
h1 { margin: 0 0 6px; font-size: 24px; }
h2 { margin: 28px 0 10px; font-size: 18px; border-bottom: 1px solid #cbd5e1; padding-bottom: 4px; }
.meta { color: #475569; font-size: 13px; margin-bottom: 18px; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin-bottom: 20px; }
.card { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px 14px; }
.card .label { font-size: 12px; color: #64748b; text-transform: uppercase; letter-spacing: 0.04em; }
.card .value { font-size: 22px; font-weight: 600; margin-top: 4px; color: #0f172a; }
table { width: 100%; border-collapse: collapse; background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; overflow: hidden; font-size: 13px; }
th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #e2e8f0; vertical-align: top; }
th { background: #f1f5f9; font-weight: 600; color: #334155; }
tr:last-child td { border-bottom: none; }
.badge { display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 600; }
.badge-ok { background: #dcfce7; color: #166534; }
.badge-warn { background: #fef3c7; color: #92400e; }
.badge-err { background: #fee2e2; color: #991b1b; }
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; }
.empty-note { color: #64748b; font-style: italic; }
"""


def _render_single_project_html(report: dict[str, Any]) -> str:
    title = f"Quality Audit — {report.get('project_name', 'Untitled')}"
    cards = [
        ("Pages", f"{report.get('verified_pages', 0)} / {report.get('total_pages', 0)}"),
        ("Lines Verified", f"{report.get('verified_lines', 0)} / {report.get('total_lines', 0)}"),
        ("Avg Confidence", _fmt_conf(report.get("avg_confidence"))),
        ("Est. Accuracy", f"{float(report.get('estimated_accuracy_pct', 0.0)):.2f}%"),
        ("Low Conf", str(report.get("low_conf_lines", 0))),
        ("Disagree", str(report.get("disagree_lines", 0))),
        ("Empty Lines", str(report.get("empty_lines", 0))),
        ("Book Typos", str(report.get("book_typo_count", 0))),
    ]
    comp = report.get("completeness")
    comp_html = ""
    if isinstance(comp, dict) and comp.get("completeness_pct") is not None:
        cards.append(
            (
                "Completeness",
                f"{float(comp['completeness_pct']):.1f}% ({int(comp.get('open_missed_count', 0))} open)",
            )
        )
        ready_badge = (
            '<span class="badge badge-ok">Ready for handover</span>'
            if comp.get("ready_for_handover")
            else '<span class="badge badge-warn">Needs review</span>'
        )
        comp_html = (
            "<h2>Volume Completeness</h2>"
            f"<p>{ready_badge} &middot; Open: {_esc(comp.get('open_missed_count', 0))}, "
            f"Unclear: {_esc(comp.get('unclear_count', 0))}, "
            f"Resolved: {_esc(comp.get('resolved_count', 0))}, "
            f"Graphics: {_esc(comp.get('graphics_count', 0))}, "
            f"Excluded: {_esc(comp.get('excluded_count', 0))}</p>"
        )
    cards_html = "".join(
        f'<div class="card"><div class="label">{_esc(lbl)}</div><div class="value">{_esc(val)}</div></div>'
        for lbl, val in cards
    )

    flagged = report.get("flagged_ranges") or []
    if flagged:
        range_rows = "".join(
            "<tr>"
            f'<td class="mono">{_esc(r["start_page_id"])} .. {_esc(r["end_page_id"])}</td>'
            f'<td>{_esc(r["page_count"])}</td>'
            f'<td>{_esc(r["reason"])}</td>'
            "</tr>"
            for r in flagged
        )
        flagged_html = (
            "<table><thead><tr><th>Page Range</th><th>Pages</th><th>Reason</th></tr></thead>"
            f"<tbody>{range_rows}</tbody></table>"
        )
    else:
        flagged_html = '<p class="empty-note">No flagged page ranges.</p>'

    queue = report.get("review_queue") or []
    if queue:
        q_rows = "".join(
            "<tr>"
            f'<td class="mono">{_esc(item["page_id"])}</td>'
            f'<td class="mono">{_esc(item["line_id"])}</td>'
            f'<td>{_esc(item["priority_score"])}</td>'
            f'<td>{_esc(_fmt_conf(item.get("conf")))}</td>'
            f'<td>{_esc(item["status"])}</td>'
            f'<td>{_esc(", ".join(item.get("reasons") or []))}</td>'
            f'<td>{_esc(item.get("text", ""))}</td>'
            "</tr>"
            for item in queue
        )
        queue_html = (
            "<table><thead><tr>"
            "<th>Page</th><th>Line</th><th>Priority</th><th>Conf</th><th>Status</th><th>Reasons</th><th>Text</th>"
            f"</tr></thead><tbody>{q_rows}</tbody></table>"
        )
    else:
        queue_html = '<p class="empty-note">Review queue is empty.</p>'

    per_page = report.get("per_page") or []
    if per_page:
        p_rows = "".join(
            "<tr>"
            f'<td class="mono">{_esc(p["page_id"])}</td>'
            f'<td>{_esc(p["status"])}</td>'
            f'<td>{_esc(p["verified_lines"])} / {_esc(p["total_lines"])}</td>'
            f'<td>{_esc(_fmt_conf(p.get("avg_confidence")))}</td>'
            f'<td>{_esc(p["low_conf_lines"])}</td>'
            f'<td>{_esc(p["disagree_lines"])}</td>'
            f'<td>{_esc(p["empty_lines"])}</td>'
            f'<td><span class="badge {"badge-warn" if p.get("needs_review") else "badge-ok"}">'
            f'{"Review" if p.get("needs_review") else "OK"}</span></td>'
            "</tr>"
            for p in per_page
        )
        pages_html = (
            "<table><thead><tr>"
            "<th>Page</th><th>Status</th><th>Verified</th><th>Avg Conf</th>"
            "<th>Low Conf</th><th>Disagree</th><th>Empty</th><th>State</th>"
            f"</tr></thead><tbody>{p_rows}</tbody></table>"
        )
    else:
        pages_html = '<p class="empty-note">No pages in project.</p>'

    return (
        "<!DOCTYPE html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        f"<title>{_esc(title)}</title>"
        f"<style>{_HTML_STYLE}</style></head><body><div class=\"wrap\">"
        f"<h1>{_esc(title)}</h1>"
        f'<div class="meta">Profile: {_esc(report.get("script_profile", ""))} · '
        f'Low-confidence threshold: {_esc(report.get("low_conf_threshold", 0.78))}</div>'
        f'<div class="cards">{cards_html}</div>'
        f"{comp_html}"
        f"<h2>Flagged Page Ranges ({len(flagged)})</h2>{flagged_html}"
        f"<h2>Review Queue ({len(queue)})</h2>{queue_html}"
        f"<h2>Per-Page Summary ({len(per_page)})</h2>{pages_html}"
        "</div></body></html>\n"
    )


def _render_factory_batch_html(report: dict[str, Any]) -> str:
    title = "Digitization Factory Batch Report"
    cards = [
        ("Volumes", f"{report.get('completed_volumes', 0)} / {report.get('total_volumes', 0)}"),
        ("Failed", str(report.get("failed_volumes", 0))),
        ("Resumed", str(report.get("resumed_volumes", 0))),
        ("Total Pages", f"{report.get('verified_pages', 0)} / {report.get('total_pages', 0)}"),
        ("Total Lines", f"{report.get('verified_lines', 0)} / {report.get('total_lines', 0)}"),
        ("Avg Confidence", _fmt_conf(report.get("avg_confidence"))),
        ("Est. Accuracy", f"{float(report.get('estimated_accuracy_pct', 0.0)):.2f}%"),
        ("Book Typos", str(report.get("book_typo_count", 0))),
    ]
    comp = report.get("completeness")
    comp_html = ""
    if isinstance(comp, dict) and comp.get("completeness_pct") is not None:
        cards.append(
            (
                "Completeness",
                f"{float(comp['completeness_pct']):.1f}% ({int(comp.get('open_missed_count', 0))} open)",
            )
        )
        ready_badge = (
            '<span class="badge badge-ok">Ready for handover</span>'
            if comp.get("ready_for_handover")
            else '<span class="badge badge-warn">Needs review</span>'
        )
        comp_html = (
            "<h2>Volume Completeness</h2>"
            f"<p>{ready_badge} &middot; Open: {_esc(comp.get('open_missed_count', 0))}, "
            f"Unclear: {_esc(comp.get('unclear_count', 0))}, "
            f"Resolved: {_esc(comp.get('resolved_count', 0))}, "
            f"Graphics: {_esc(comp.get('graphics_count', 0))}, "
            f"Excluded: {_esc(comp.get('excluded_count', 0))}</p>"
        )
    cards_html = "".join(
        f'<div class="card"><div class="label">{_esc(lbl)}</div><div class="value">{_esc(val)}</div></div>'
        for lbl, val in cards
    )

    volumes = report.get("volumes") or []
    rows: list[str] = []
    for vol in volumes:
        status = str(vol.get("status") or "unknown")
        audit = vol.get("audit") or {}
        if status == "completed":
            badge_cls = "badge-ok"
            badge_txt = "completed (resumed)" if vol.get("resumed") else "completed"
        else:
            badge_cls = "badge-err"
            badge_txt = status
        pages_str = (
            f"{audit.get('verified_pages', 0)} / {audit.get('total_pages', 0)}"
            if audit
            else "—"
        )
        lines_str = (
            f"{audit.get('verified_lines', 0)} / {audit.get('total_lines', 0)}"
            if audit
            else "—"
        )
        acc_str = (
            f"{float(audit.get('estimated_accuracy_pct', 0.0)):.2f}%"
            if audit
            else "—"
        )
        flagged_n = len(audit.get("flagged_ranges") or []) if audit else 0
        notes = vol.get("error") or (
            f"{flagged_n} flagged range{'s' if flagged_n != 1 else ''}" if flagged_n else "OK"
        )
        rows.append(
            "<tr>"
            f'<td class="mono">{_esc(vol.get("slug", ""))}</td>'
            f'<td><span class="badge {badge_cls}">{_esc(badge_txt)}</span></td>'
            f"<td>{_esc(pages_str)}</td>"
            f"<td>{_esc(lines_str)}</td>"
            f'<td>{_esc(_fmt_conf(audit.get("avg_confidence")) if audit else "—")}</td>'
            f"<td>{_esc(acc_str)}</td>"
            f"<td>{_esc(notes)}</td>"
            "</tr>"
        )

    vol_table = (
        "<table><thead><tr>"
        "<th>Volume</th><th>Status</th><th>Pages</th><th>Lines</th>"
        "<th>Avg Conf</th><th>Est. Accuracy</th><th>Notes</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table>"
        if rows
        else '<p class="empty-note">No volumes in batch.</p>'
    )

    return (
        "<!DOCTYPE html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        f"<title>{_esc(title)}</title>"
        f"<style>{_HTML_STYLE}</style></head><body><div class=\"wrap\">"
        f"<h1>{_esc(title)}</h1>"
        f'<div class="meta">Output root: {_esc(report.get("out_root", ""))} · '
        f'Profile: {_esc(report.get("script_profile", ""))}</div>'
        f'<div class="cards">{cards_html}</div>'
        f"<h2>Volumes ({len(volumes)})</h2>{vol_table}"
        "</div></body></html>\n"
    )


def render_quality_audit_html(report: dict[str, Any]) -> str:
    """Render a standalone XSS-safe HTML report for either a single project audit or factory batch."""
    if report.get("kind") == "factory_batch" or "volumes" in report:
        return _render_factory_batch_html(report)
    return _render_single_project_html(report)


def _load_factory_state(state_path: Path) -> dict[str, Any]:
    if not state_path.is_file():
        return {"version": "1", "updated_at": _utc_now_iso(), "volumes": {}}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("volumes"), dict):
            return data
    except Exception:
        pass
    return {"version": "1", "updated_at": _utc_now_iso(), "volumes": {}}


def _save_factory_state(state_path: Path, state: dict[str, Any]) -> None:
    state["updated_at"] = _utc_now_iso()
    _atomic_write_text(state_path, json.dumps(state, ensure_ascii=False, indent=2) + "\n")


def run_factory_batch(
    sources: list[Path],
    out_root: Path,
    *,
    script_profile: str = "cu-synodal",
    process_fn: Callable[[TypolithProject], None] | None = None,
    resume: bool = True,
    low_conf_threshold: float = 0.78,
) -> dict[str, Any]:
    """Process multiple volumes (existing projects or raw image folders) with checkpoint resume."""
    from typolith.storage.project import TypolithProject

    out_root_resolved = Path(out_root).resolve()
    out_root_resolved.mkdir(parents=True, exist_ok=True)
    projects_root = out_root_resolved / "projects"
    state_path = out_root_resolved / "factory_state.json"
    report_json_path = out_root_resolved / "factory_report.json"
    report_html_path = out_root_resolved / "factory_report.html"

    state = _load_factory_state(state_path) if resume else {
        "version": "1",
        "updated_at": _utc_now_iso(),
        "volumes": {},
    }
    state_volumes: dict[str, dict[str, Any]] = state.setdefault("volumes", {})

    used_slugs: set[str] = set()
    volume_results: list[dict[str, Any]] = []

    for raw_src in sources:
        src_path = Path(raw_src).resolve()
        src_key = str(src_path)
        prev = state_volumes.get(src_key)
        if prev and isinstance(prev.get("slug"), str) and prev["slug"] not in used_slugs:
            slug = str(prev["slug"])
            used_slugs.add(slug)
        else:
            slug = _slugify_source(src_path, used_slugs)

        if resume and prev and prev.get("status") == "completed":
            audit_data = prev.get("audit")
            if audit_data is None and prev.get("project_dir"):
                try:
                    proj = TypolithProject.open_project(Path(prev["project_dir"]))
                    audit_data = audit_project_quality(
                        proj, low_conf_threshold=low_conf_threshold
                    )
                except Exception:
                    audit_data = None
            entry = {
                "source": src_key,
                "slug": slug,
                "project_dir": prev.get("project_dir"),
                "status": "completed",
                "resumed": True,
                "error": None,
                "audit": audit_data,
                "updated_at": prev.get("updated_at"),
            }
            volume_results.append(entry)
            continue

        project_dir_str: str | None = None
        try:
            if not src_path.exists():
                raise FileNotFoundError(f"Source path not found: {src_path}")

            if src_path.is_dir() and (src_path / "project.typolith.json").is_file():
                project = TypolithProject.open_project(src_path)
            else:
                target_dir = projects_root / slug
                if (target_dir / "project.typolith.json").is_file():
                    project = TypolithProject.open_project(target_dir)
                else:
                    project = TypolithProject.create_project(
                        target_dir,
                        name=src_path.name or slug,
                        script_profile=script_profile,
                    )
                if not project.manifest.pages:
                    imported = project.import_source(src_path)
                    if not imported:
                        raise ValueError(f"No importable pages found in {src_path}")

            project_dir_str = str(project.root)
            if process_fn is not None:
                process_fn(project)

            audit_data = audit_project_quality(
                project, low_conf_threshold=low_conf_threshold
            )
            now_ts = _utc_now_iso()
            state_record = {
                "source": src_key,
                "slug": slug,
                "project_dir": project_dir_str,
                "status": "completed",
                "error": None,
                "audit": audit_data,
                "updated_at": now_ts,
            }
            state_volumes[src_key] = state_record
            _save_factory_state(state_path, state)
            volume_results.append({**state_record, "resumed": False})
        except Exception as exc:
            now_ts = _utc_now_iso()
            state_record = {
                "source": src_key,
                "slug": slug,
                "project_dir": project_dir_str,
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "audit": None,
                "updated_at": now_ts,
            }
            state_volumes[src_key] = state_record
            _save_factory_state(state_path, state)
            volume_results.append({**state_record, "resumed": False})

    completed_vols = [v for v in volume_results if v["status"] == "completed"]
    failed_vols = [v for v in volume_results if v["status"] == "failed"]
    resumed_vols = [v for v in completed_vols if v.get("resumed")]

    total_pages = sum(int((v.get("audit") or {}).get("total_pages", 0)) for v in completed_vols)
    verified_pages = sum(int((v.get("audit") or {}).get("verified_pages", 0)) for v in completed_vols)
    total_lines = sum(int((v.get("audit") or {}).get("total_lines", 0)) for v in completed_vols)
    verified_lines = sum(int((v.get("audit") or {}).get("verified_lines", 0)) for v in completed_vols)
    low_conf_lines = sum(int((v.get("audit") or {}).get("low_conf_lines", 0)) for v in completed_vols)
    empty_lines = sum(int((v.get("audit") or {}).get("empty_lines", 0)) for v in completed_vols)
    disagree_lines = sum(int((v.get("audit") or {}).get("disagree_lines", 0)) for v in completed_vols)
    book_typo_count = sum(int((v.get("audit") or {}).get("book_typo_count", 0)) for v in completed_vols)

    conf_weighted_sum = 0.0
    conf_weight_total = 0
    acc_weighted_sum = 0.0
    acc_weight_total = 0
    for v in completed_vols:
        aud = v.get("audit") or {}
        n_lines = int(aud.get("total_lines", 0))
        if aud.get("avg_confidence") is not None and n_lines > 0:
            conf_weighted_sum += float(aud["avg_confidence"]) * n_lines
            conf_weight_total += n_lines
        if n_lines > 0:
            acc_weighted_sum += float(aud.get("estimated_accuracy_pct", 0.0)) * n_lines
            acc_weight_total += n_lines

    avg_confidence = (
        round(conf_weighted_sum / conf_weight_total, 4) if conf_weight_total > 0 else None
    )
    estimated_accuracy_pct = (
        round(acc_weighted_sum / acc_weight_total, 2) if acc_weight_total > 0 else 0.0
    )

    batch_report: dict[str, Any] = {
        "kind": "factory_batch",
        "out_root": str(out_root_resolved),
        "script_profile": script_profile,
        "low_conf_threshold": low_conf_threshold,
        "total_volumes": len(sources),
        "completed_volumes": len(completed_vols),
        "failed_volumes": len(failed_vols),
        "resumed_volumes": len(resumed_vols),
        "processed_volumes": len(completed_vols) - len(resumed_vols),
        "total_pages": total_pages,
        "verified_pages": verified_pages,
        "total_lines": total_lines,
        "verified_lines": verified_lines,
        "avg_confidence": avg_confidence,
        "estimated_accuracy_pct": estimated_accuracy_pct,
        "low_conf_lines": low_conf_lines,
        "empty_lines": empty_lines,
        "disagree_lines": disagree_lines,
        "book_typo_count": book_typo_count,
        "volumes": volume_results,
        "state_path": str(state_path),
        "report_json_path": str(report_json_path),
        "report_html_path": str(report_html_path),
    }

    _atomic_write_text(
        report_json_path,
        json.dumps(batch_report, ensure_ascii=False, indent=2) + "\n",
    )
    _atomic_write_text(report_html_path, render_quality_audit_html(batch_report))
    return batch_report


def build_book_quality_passport(
    project: TypolithProject,
    *,
    worst_lines_limit: int = 30,
) -> dict[str, Any]:
    """Summarize book-wide green/yellow/red traffic-light zones and worst lines for review."""
    pages_summary: list[dict[str, Any]] = []
    worst_lines: list[dict[str, Any]] = []

    green_pages = 0
    yellow_pages = 0
    red_pages = 0
    unprocessed_pages = 0

    total_lines = 0
    flagged_lines = 0
    disagree_lines = 0
    verified_lines = 0
    acc_sum = 0.0

    for pid in project.manifest.pages:
        page = project.get_page(pid)
        all_lines = [
            ln
            for reg in sorted(page.regions, key=lambda r: r.reading_order)
            for ln in sorted(reg.lines, key=lambda item: item.reading_order)
        ]
        n_lines = len(all_lines)
        total_lines += n_lines

        p_dis = sum(1 for ln in all_lines if ln.status == "disagree")
        p_low = sum(1 for ln in all_lines if ln.status == "low_conf")
        p_flag = p_dis + p_low
        p_ver = sum(1 for ln in all_lines if ln.status == "verified")
        flagged_lines += p_flag
        disagree_lines += p_dis
        verified_lines += p_ver

        confs = [float(ln.conf) for ln in all_lines if ln.conf is not None]
        mean_conf = round(sum(confs) / len(confs), 4) if confs else None

        if n_lines == 0:
            zone = "unprocessed"
            unprocessed_pages += 1
            est_acc = None
            flagged_ratio = 0.0
        else:
            flagged_ratio = round(p_flag / float(n_lines), 4)
            p_scores: list[float] = []
            for ln in all_lines:
                if ln.status == "verified":
                    p_scores.append(1.0)
                elif not ln.text.strip():
                    p_scores.append(0.0)
                elif ln.conf is not None:
                    sc = max(0.0, min(1.0, float(ln.conf)))
                    if ln.status == "disagree":
                        sc = min(sc, 0.65)
                    p_scores.append(sc)
                else:
                    p_scores.append(0.65 if ln.status in ("disagree", "low_conf") else 0.90)
            acc_sum += sum(p_scores)
            est_acc = round(100.0 * sum(p_scores) / float(n_lines), 2)

            if p_dis >= 2 or flagged_ratio >= 0.15 or (mean_conf is not None and mean_conf < 0.85):
                zone = "red"
                red_pages += 1
            elif p_flag > 0 or (mean_conf is not None and mean_conf < 0.95):
                zone = "yellow"
                yellow_pages += 1
            else:
                zone = "green"
                green_pages += 1

        pages_summary.append(
            {
                "page_id": page.id,
                "page_index": page.index,
                "zone": zone,
                "line_count": n_lines,
                "flagged_count": p_flag,
                "disagree_count": p_dis,
                "low_conf_count": p_low,
                "verified_count": p_ver,
                "mean_conf": mean_conf,
                "flagged_ratio": flagged_ratio,
                "estimated_accuracy_pct": est_acc,
            }
        )

        for ln in all_lines:
            if ln.status in ("disagree", "low_conf"):
                worst_lines.append(
                    {
                        "page_id": page.id,
                        "page_index": page.index,
                        "line_id": ln.id,
                        "status": ln.status,
                        "conf": ln.conf,
                        "text": ln.text,
                        "zone": zone,
                    }
                )

    worst_lines.sort(
        key=lambda x: (
            0 if x["status"] == "disagree" else 1,
            float(x["conf"]) if x["conf"] is not None else 0.0,
            int(x["page_index"]),
            x["line_id"],
        )
    )
    cap = max(1, int(worst_lines_limit))
    shown_worst = worst_lines[:cap]
    return {
        "project": project.manifest.name,
        "script_profile": project.manifest.script_profile,
        "total_pages": len(pages_summary),
        "green_pages": green_pages,
        "yellow_pages": yellow_pages,
        "red_pages": red_pages,
        "unprocessed_pages": unprocessed_pages,
        "total_lines": total_lines,
        "flagged_lines": flagged_lines,
        "disagree_lines": disagree_lines,
        "verified_lines": verified_lines,
        "estimated_accuracy_pct": round(100.0 * acc_sum / float(total_lines), 2) if total_lines > 0 else 0.0,
        "pages": pages_summary,
        "worst_lines": shown_worst,
        "total_flagged_lines": len(worst_lines),
        "omitted_worst_lines": max(0, len(worst_lines) - len(shown_worst)),
    }
