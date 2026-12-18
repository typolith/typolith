"""Service layer: scan missed text, render crops, run line OCR, apply decisions."""

from __future__ import annotations

import copy
import inspect
import io
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from typolith.engines.missed_text import (
    apply_missed_text_action,
    compute_volume_completeness,
    compute_volume_completeness_from_report,
    detect_page_missed_text,
    detect_project_missed_text,
    load_decisions,
)
from typolith.storage.project import TypolithProject

_LINE_FIELDS = (
    "text",
    "conf",
    "status",
    "hypotheses",
    "styles",
    "lexical_edits",
    "review_spans",
    "char_positions",
    "baseline_ocr",
    "last_edit_origin",
)
_ACTION_STATUS = {
    "add_line": "add_line",
    "expand": "expand",
    "graphics": "graphics",
    "exclude": "excluded",
    "unclear": "unclear",
}


def _cache_path(project: TypolithProject) -> Path:
    return project.root / "models" / "missed_text_report.json"


def _decisions_path(project: TypolithProject) -> Path:
    return project.root / "models" / "missed_text_decisions.json"


def _page_source_mtime(project: TypolithProject, pid: str) -> float:
    xml_fn = getattr(project, "_xml_mtime", None)
    if callable(xml_fn):
        try:
            return float(xml_fn(pid))
        except Exception:
            pass
    for attr in ("pagexml_dir", "pages_dir"):
        base_dir = getattr(project, attr, None)
        if base_dir is not None:
            p = Path(base_dir) / f"{pid}.xml"
            if p.exists():
                return float(p.stat().st_mtime)
    return 0.0


def _fingerprint(project: TypolithProject, is_dictionary: bool) -> dict[str, Any]:
    pages_mtime = {str(pid): _page_source_mtime(project, pid) for pid in project.manifest.pages}
    decisions_p = _decisions_path(project)
    decisions_mtime = float(decisions_p.stat().st_mtime) if decisions_p.exists() else 0.0
    return {
        "pages": pages_mtime,
        "decisions_mtime": decisions_mtime,
        "is_dictionary": bool(is_dictionary),
    }


def _resolve_is_dictionary(project: TypolithProject, is_dictionary: bool | None) -> bool:
    if is_dictionary is not None:
        return bool(is_dictionary)
    profile = getattr(project.manifest, "script_profile", None) or ""
    return "dict" in profile.lower()


def _resolve_image_path(project: TypolithProject, pid: str) -> Path | None:
    base = project.effective_page_image_path(pid, prefer_enhanced=False)
    if base is not None and Path(base).exists():
        return Path(base)
    fallback = project.effective_page_image_path(pid)
    return Path(fallback) if fallback is not None else None


def _summarize(cards: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "cards_total": len(cards),
        "by_kind": dict(Counter(c.get("kind", "unknown") for c in cards)),
        "by_status": dict(Counter(c.get("status", "open") for c in cards)),
    }


def _collect_repeat_groups(cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, dict[str, Any]] = {}
    for card in cards:
        rgid = card.get("repeat_group_id")
        if not rgid:
            continue
        bucket = groups.setdefault(
            str(rgid),
            {
                "repeat_group_id": str(rgid),
                "pages_count": int(card.get("repeat_pages_count") or 0),
                "card_ids": [],
                "sample_bbox": list(card.get("bbox") or [0, 0, 0, 0]),
            },
        )
        bucket["card_ids"].append(str(card.get("card_id") or ""))
    return list(groups.values())


def scan_project_missed_text(
    project: TypolithProject,
    *,
    page_id: str | None = None,
    force: bool = False,
    is_dictionary: bool | None = None,
) -> dict[str, Any]:
    """Scan one page or the whole volume for missed text, memoized by a fingerprint."""
    eff_is_dict = _resolve_is_dictionary(project, is_dictionary)
    fingerprint = _fingerprint(project, eff_is_dict)
    cache_path = _cache_path(project)

    if page_id is None and not force and cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cached = None
        if isinstance(cached, dict) and cached.get("fingerprint") == fingerprint:
            cached["cached"] = True
            return cached

    decisions = load_decisions(project)

    if page_id is not None:
        page = project.get_page(page_id)
        img_path = _resolve_image_path(project, page_id)
        if img_path is None:
            raise FileNotFoundError(f"No image for page {page_id}")
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
        cards = detect_page_missed_text(page, rgb, decisions=decisions)
        total_lines = sum(len(r.lines) for r in page.regions)
        verified = sum(1 for r in page.regions for ln in r.lines if ln.status == "verified")
        return {
            "cards": cards,
            "summary": _summarize(cards),
            "completeness": compute_volume_completeness(1, total_lines, verified, cards),
            "repeat_groups": _collect_repeat_groups(cards),
            "is_dictionary": eff_is_dict,
            "scanned_pages": 1,
            "cached": False,
        }

    pages_and_images: list[tuple[Any, Image.Image]] = []
    for pid in project.manifest.pages:
        img_path = _resolve_image_path(project, pid)
        if img_path is None:
            continue
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
        pages_and_images.append((project.get_page(pid), rgb))

    report = detect_project_missed_text(
        pages_and_images, is_dictionary=eff_is_dict, decisions=decisions
    )
    report["repeat_groups"] = _collect_repeat_groups(list(report.get("cards") or []))
    report["fingerprint"] = fingerprint
    report["is_dictionary"] = eff_is_dict
    report["scanned_pages"] = len(pages_and_images)
    report["cached"] = False

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_name(f".{cache_path.name}.tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, cache_path)
    return report


def render_missed_text_crop_png(
    project: TypolithProject,
    page_id: str,
    bbox: tuple[int, int, int, int],
    *,
    pad: int = 18,
) -> bytes:
    """Render a padded crop of a missed-text region with a crimson highlight box."""
    img_path = _resolve_image_path(project, page_id)
    if img_path is None or not img_path.exists():
        raise FileNotFoundError(f"No image for page {page_id}")

    x0, y0, x1, y1 = (int(v) for v in bbox)
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
    w, h = rgb.size
    x0, y0 = max(0, min(w, x0)), max(0, min(h, y0))
    x1, y1 = max(0, min(w, x1)), max(0, min(h, y1))
    if x1 <= x0:
        x1 = min(w, x0 + 1)
    if y1 <= y0:
        y1 = min(h, y0 + 1)

    cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
    cx1, cy1 = min(w, x1 + pad), min(h, y1 + pad)
    crop = rgb.crop((cx0, cy0, cx1, cy1))
    draw = ImageDraw.Draw(crop)
    rect = [x0 - cx0, y0 - cy0, max(1, x1 - cx0 - 1), max(1, y1 - cy0 - 1)]
    draw.rectangle(rect, outline="#c8372d", width=2)

    buf = io.BytesIO()
    crop.save(buf, format="PNG")
    return buf.getvalue()


def _pick_recognized(result: Any, line_id: str, fallback: Any) -> Any:
    if result is None:
        return fallback
    items = list(result) if isinstance(result, (list, tuple)) else [result]
    for ln in items:
        if getattr(ln, "id", None) == line_id:
            return ln
    for ln in items:
        if hasattr(ln, "text"):
            return ln
    return fallback


def _copy_line_fields(src: Any, dst: Any) -> None:
    if src is None or src is dst:
        return
    for field in _LINE_FIELDS:
        if hasattr(src, field) and hasattr(dst, field):
            setattr(dst, field, copy.deepcopy(getattr(src, field)))


def _restore_line(ln: Any, snap: dict[str, Any]) -> None:
    for field, value in snap.items():
        if hasattr(ln, field):
            setattr(ln, field, value)


def recognize_single_line(
    project: TypolithProject,
    page_id: str,
    line_id: str,
    *,
    model_path: str | Path,
    device: str = "auto",
    power_mode: str = "normal",
) -> dict[str, Any]:
    """OCR exactly one line, guaranteeing no other line's fields change."""
    from typolith.engines.optical import load_optical_engine

    page = project.get_page(page_id)
    all_lines = [ln for r in page.regions for ln in r.lines]
    target = next((ln for ln in all_lines if ln.id == line_id), None)
    if target is None:
        raise KeyError(f"Line {line_id} not found on page {page_id}")

    snapshots = {
        ln.id: {field: copy.deepcopy(getattr(ln, field)) for field in _LINE_FIELDS if hasattr(ln, field)}
        for ln in all_lines
        if ln.id != line_id
    }

    engine = load_optical_engine(Path(model_path), power_mode=power_mode, device=device)
    image_path = project.effective_page_image_path(page_id)
    if "only_line_ids" in inspect.signature(engine.recognize_lines).parameters:
        result = engine.recognize_lines(
            image_path=image_path, lines=all_lines, only_line_ids={line_id}, detect_rubric=True
        )
    else:
        result = engine.recognize_lines(image_path=image_path, lines=[target], detect_rubric=True)

    _copy_line_fields(_pick_recognized(result, line_id, target), target)
    for ln in all_lines:
        snap = snapshots.get(ln.id)
        if snap is not None:
            _restore_line(ln, snap)

    project.save_page(page)
    return {
        "ok": True,
        "line_id": line_id,
        "text": target.text,
        "conf": target.conf,
        "status": target.status,
    }


def apply_missed_text_decision(
    project: TypolithProject,
    *,
    card_id: str | None = None,
    card: dict[str, Any] | None = None,
    action: str,
    apply_to_group: bool = False,
    run_ocr: bool = False,
    model_path: str | None = None,
    device: str = "auto",
    power_mode: str = "normal",
    note: str = "",
) -> dict[str, Any]:
    """Apply a decision to a card (optionally OCR-ing new lines) and refresh completeness."""
    report = scan_project_missed_text(project, page_id=None, force=False)
    all_cards = list(report.get("cards") or [])

    if card is not None and card.get("card_id"):
        resolved_card = dict(card)
    else:
        resolved_card = next((c for c in all_cards if c.get("card_id") == card_id), None)
        if resolved_card is None:
            raise KeyError(f"Card {card_id} not found")

    ocr_capture: list[dict[str, Any]] = []
    ocr_fn = None
    if run_ocr and model_path and Path(model_path).is_file():
        def _run_ocr(pid: str, lid: str) -> dict[str, Any]:
            ocr_out = recognize_single_line(
                project, pid, lid, model_path=model_path, device=device, power_mode=power_mode
            )
            ocr_capture.append(ocr_out)
            return ocr_out

        ocr_fn = _run_ocr

    res = apply_missed_text_action(
        project,
        card=resolved_card,
        action=action,
        apply_to_group=apply_to_group,
        all_cards=all_cards,
        ocr_fn=ocr_fn,
        note=note,
    )

    new_status = _ACTION_STATUS.get(action)
    affected = list(res.get("affected") or [])
    affected_set = set(affected)
    affected_pages: list[str] = []
    for c in all_cards:
        if new_status and c.get("card_id") in affected_set:
            c["status"] = new_status
            c["note"] = str(note).strip()
            pid = str(c.get("page_id") or "")
            if pid and pid not in affected_pages:
                affected_pages.append(pid)

    synced = dict(report)
    if action in ("add_line", "expand"):
        total_lines = 0
        verified_lines = 0
        for pid in project.manifest.pages:
            p = project.get_page(pid)
            for r in p.regions:
                total_lines += len(r.lines)
                verified_lines += sum(1 for ln in r.lines if ln.status == "verified")
        synced["total_lines"] = total_lines
        synced["verified_lines"] = verified_lines

    synced["cards"] = all_cards
    synced["summary"] = _summarize(all_cards)
    completeness = compute_volume_completeness_from_report(synced)
    synced["completeness"] = completeness
    synced["repeat_groups"] = _collect_repeat_groups(all_cards)
    synced["fingerprint"] = _fingerprint(project, bool(synced.get("is_dictionary", False)))

    cache_path = _cache_path(project)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_name(f".{cache_path.name}.tmp")
    tmp.write_text(json.dumps(synced, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, cache_path)

    page_id_for_result = str(res.get("page_id") or resolved_card.get("page_id") or "")
    if page_id_for_result and page_id_for_result not in affected_pages:
        affected_pages.insert(0, page_id_for_result)
    page_dict = None
    if page_id_for_result and action in ("add_line", "expand"):
        page_dict = project.get_page(page_id_for_result).model_dump()

    return {
        "action": action,
        "card_id": res.get("card_id") or resolved_card.get("card_id"),
        "status": res.get("status") or new_status,
        "affected_card_ids": affected,
        "affected_page_ids": affected_pages,
        "page_id": page_id_for_result or None,
        "line_id": res.get("target_line_id"),
        "ocr_result": ocr_capture[-1] if ocr_capture else None,
        "completeness": completeness,
        "cards": all_cards,
        "page": page_dict,
    }


def get_project_completeness(project: TypolithProject, *, include_scan: bool = True) -> dict[str, Any]:
    """Report volume completeness from cache, a fresh scan, or a decisions count."""
    eff_is_dict = _resolve_is_dictionary(project, None)
    fingerprint = _fingerprint(project, eff_is_dict)
    cache_path = _cache_path(project)
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cached = None
        if isinstance(cached, dict) and cached.get("fingerprint") == fingerprint:
            return {**(cached.get("completeness") or {}), "scanned": True}

    if include_scan:
        report = scan_project_missed_text(project, page_id=None, force=False)
        return {**report["completeness"], "scanned": True}

    decisions = load_decisions(project)
    return {
        "scanned": False,
        "total_pages": len(project.manifest.pages),
        "decisions_count": len(decisions),
        "ready_for_handover": None,
    }


def format_missed_text_markdown(report: dict[str, Any], *, project_name: str = "") -> str:
    """Render a missed-text report and completeness metrics as Markdown."""
    title = "# Missed Text & Completeness Report"
    if project_name:
        title += f" — {project_name}"
    comp = report.get("completeness") or {}
    lines: list[str] = [title, ""]
    lines.append("## Summary")
    lines.append("")
    for key in (
        "pages_total",
        "lines_total",
        "verified_lines",
        "completeness_pct",
        "verified_coverage_pct",
        "open_missed_count",
        "unclear_count",
        "ready_for_handover",
    ):
        lines.append(f"- {key}: {comp.get(key)}")
    lines.append("")

    summary = report.get("summary") or {}
    lines.append("### By kind")
    lines.append("")
    by_kind = summary.get("by_kind") or {}
    if by_kind:
        for k in sorted(by_kind):
            lines.append(f"- {k}: {by_kind[k]}")
    else:
        lines.append("- (none)")
    lines.append("")
    lines.append("### By status")
    lines.append("")
    by_status = summary.get("by_status") or {}
    if by_status:
        for k in sorted(by_status):
            lines.append(f"- {k}: {by_status[k]}")
    else:
        lines.append("- (none)")
    lines.append("")

    cards = list(report.get("cards") or [])
    open_cards = [c for c in cards if c.get("status") in {"open", "unclear"}]
    lines.append("## Open & Unclear cards")
    lines.append("")
    for c in open_cards[:50]:
        lines.append(
            f"- {c.get('page_id')} | {c.get('kind')} | {c.get('severity')} | "
            f"bbox={list(c.get('bbox') or [])} | {c.get('reason', '')}"
        )
    if len(open_cards) > 50:
        lines.append(f"... and {len(open_cards) - 50} more open/unclear cards omitted")
    lines.append("")

    repeat_groups = list(report.get("repeat_groups") or [])
    if repeat_groups:
        lines.append("## Repeat groups")
        lines.append("")
        for g in repeat_groups:
            lines.append(
                f"- {g.get('repeat_group_id')} | pages={g.get('pages_count')} | "
                f"cards={len(g.get('card_ids') or [])}"
            )
        lines.append("")

    exclusions = list(comp.get("exclusions") or [])
    lines.append("## Exclusions")
    lines.append("")
    if exclusions:
        for e in exclusions:
            lines.append(
                f"- {e.get('page_id')} | {e.get('kind')} | {e.get('status')} | "
                f"bbox={list(e.get('bbox') or [])} | {e.get('reason', '')} | note={e.get('note', '')}"
            )
    else:
        lines.append("- (none)")
    lines.append("")
    return "\n".join(lines)


def run_missed_text_cli(
    project_path: Path | str,
    *,
    page_id: str | None = None,
    is_dictionary: bool | None = None,
    refresh: bool = False,
    json_out: Path | str | None = None,
    md_out: Path | str | None = None,
    as_json: bool = False,
) -> tuple[int, str]:
    """Run a missed-text scan and optionally write JSON and Markdown reports."""
    proj = TypolithProject.open_project(Path(project_path))
    report = scan_project_missed_text(
        proj, page_id=page_id, force=refresh, is_dictionary=is_dictionary
    )
    pname = getattr(proj.manifest, "name", "") or proj.root.name
    md_text = format_missed_text_markdown(report, project_name=pname)
    json_text = json.dumps(report, ensure_ascii=False, indent=2, default=str)
    if json_out is not None:
        jp = Path(json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json_text, encoding="utf-8")
    if md_out is not None:
        mp = Path(md_out)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(md_text, encoding="utf-8")
    return (0, json_text) if as_json else (0, md_text)
