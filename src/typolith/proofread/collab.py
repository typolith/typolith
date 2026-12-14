"""Collaborative quire splitting and conflict-free 3-way PAGE XML merging."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from typolith.ir.models import ColorSpan, Hypothesis, TextLine
from typolith.storage.pagexml import read_page_xml

if TYPE_CHECKING:
    from typolith.storage.project import TypolithProject

_VALID_MERGE_STRATEGIES = {"three-way", "ours", "theirs"}
_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    norm = unicodedata.normalize("NFC", text)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _safe_slug(label: str) -> str:
    cleaned = _SLUG_RE.sub("_", label).strip("._-")
    return cleaned or "quire"


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def _canonical_styles(styles: list[ColorSpan]) -> list[dict[str, Any]]:
    return [
        {
            "offset": int(s.offset),
            "length": int(s.length),
            "color": str(s.color),
            "kind": str(s.kind),
        }
        for s in styles
    ]


def _normalize_baseline_styles(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        out.append(
            {
                "offset": int(item.get("offset", 0)),
                "length": int(item.get("length", 0)),
                "color": str(item.get("color", "#B22222")),
                "kind": str(item.get("kind", "rubric")),
            }
        )
    return out


def _line_changed_vs_baseline(line: TextLine, base: dict[str, Any] | None) -> bool:
    if base is None:
        return True
    cur_text = unicodedata.normalize("NFC", line.text)
    base_text = unicodedata.normalize("NFC", str(base.get("text", "")))
    if cur_text != base_text:
        return True
    if str(line.status) != str(base.get("status", "ok")):
        return True
    if _canonical_styles(line.styles) != _normalize_baseline_styles(base.get("styles")):
        return True
    return False


def _merge_hypotheses_dedup(
    target: list[Hypothesis],
    incoming: list[Hypothesis],
) -> list[Hypothesis]:
    result = [h.model_copy(deep=True) for h in target]
    seen = {
        (h.source, unicodedata.normalize("NFC", h.text), h.model_id)
        for h in result
    }
    for hyp in incoming:
        if hyp.source == "active":
            continue
        key = (hyp.source, unicodedata.normalize("NFC", hyp.text), hyp.model_id)
        if key not in seen:
            seen.add(key)
            result.append(hyp.model_copy(deep=True))
    return result


def _append_manual_hypothesis_dedup(
    line: TextLine,
    *,
    text: str,
    conf: float | None,
    model_id: str,
) -> None:
    norm_text = unicodedata.normalize("NFC", text)
    for existing in line.hypotheses:
        if (
            existing.source == "manual"
            and unicodedata.normalize("NFC", existing.text) == norm_text
            and existing.model_id == model_id
        ):
            return
    line.hypotheses.append(
        Hypothesis(
            source="manual",
            text=norm_text,
            conf=conf,
            model_id=model_id,
        )
    )


def split_project_into_quires(
    project: TypolithProject,
    out_dir: Path,
    *,
    quire_size: int = 16,
    ranges: list[tuple[str, list[str]]] | None = None,
    copy_images: bool = False,
) -> dict[str, Any]:
    """Split a project into self-contained quire packages with baseline snapshots for 3-way merge."""
    all_pages = list(project.manifest.pages)
    known_pages = set(all_pages)

    assignments: list[tuple[str, list[str]]] = []
    if ranges is not None:
        for label, pids in ranges:
            for pid in pids:
                if pid not in known_pages:
                    raise KeyError(f"Unknown page_id: {pid}")
            assignments.append((label, list(pids)))
    else:
        if quire_size <= 0:
            raise ValueError("quire_size must be a positive integer")
        for start in range(0, len(all_pages), quire_size):
            chunk = all_pages[start : start + quire_size]
            label = chunk[0] if len(chunk) == 1 else f"{chunk[0]}-{chunk[-1]}"
            assignments.append((label, chunk))

    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    quires_summary: list[dict[str, Any]] = []
    total_assigned = 0

    for idx, (label, pids) in enumerate(assignments, start=1):
        quire_id = f"quire_{idx:02d}_{_safe_slug(label)}"
        quire_dir = out_root / quire_id
        xml_out_dir = quire_dir / "pagexml"
        xml_out_dir.mkdir(parents=True, exist_ok=True)
        img_out_dir = quire_dir / "pages"
        if copy_images:
            img_out_dir.mkdir(parents=True, exist_ok=True)

        pages_snapshot: dict[str, dict[str, Any]] = {}
        images_copied = 0

        for pid in pids:
            page = project.get_page(pid)
            src_xml = project.page_xml_dir / f"{pid}.xml"
            xml_bytes = src_xml.read_bytes()
            dst_xml = xml_out_dir / f"{pid}.xml"
            dst_xml.write_bytes(xml_bytes)

            if copy_images:
                src_img = project.page_image_path(pid)
                if src_img.is_file():
                    shutil.copy2(src_img, img_out_dir / src_img.name)
                    images_copied += 1

            lines_snap: dict[str, dict[str, Any]] = {}
            for reg in page.regions:
                for ln in reg.lines:
                    norm_text = unicodedata.normalize("NFC", ln.text)
                    lines_snap[ln.id] = {
                        "text": norm_text,
                        "text_sha256": _sha256_text(norm_text),
                        "status": ln.status,
                        "conf": ln.conf,
                        "styles": _canonical_styles(ln.styles),
                    }

            pages_snapshot[pid] = {
                "page_id": pid,
                "xml_sha256": _sha256_bytes(xml_bytes),
                "page_status": page.status,
                "lines": lines_snap,
            }

        quire_manifest = {
            "version": "1",
            "quire_id": quire_id,
            "label": label,
            "project_name": project.manifest.name,
            "script_profile": project.manifest.script_profile,
            "created_at": _utc_now_iso(),
            "copy_images": copy_images,
            "page_ids": pids,
            "pages": pages_snapshot,
        }
        _atomic_write_text(
            quire_dir / "quire.json",
            json.dumps(quire_manifest, ensure_ascii=False, indent=2) + "\n",
        )

        total_assigned += len(pids)
        quires_summary.append(
            {
                "quire_id": quire_id,
                "label": label,
                "path": str(quire_dir),
                "page_ids": pids,
                "page_count": len(pids),
                "images_copied": images_copied,
            }
        )

    return {
        "project_name": project.manifest.name,
        "out_dir": str(out_root),
        "quire_count": len(quires_summary),
        "total_pages": total_assigned,
        "quires": quires_summary,
    }


def merge_quire_into_project(
    project: TypolithProject,
    quire_dir: Path,
    *,
    editor: str = "",
    strategy: str = "three-way",
) -> dict[str, Any]:
    """Perform a line-level 3-way merge of an edited quire back into the master project."""
    if strategy not in _VALID_MERGE_STRATEGIES:
        raise ValueError(
            f"Unknown merge strategy {strategy!r}. Expected one of: {', '.join(sorted(_VALID_MERGE_STRATEGIES))}"
        )

    q_root = Path(quire_dir).resolve()
    quire_json_path = q_root / "quire.json"
    if not quire_json_path.is_file():
        raise FileNotFoundError(f"Missing quire.json in {q_root}")

    quire_meta = json.loads(quire_json_path.read_text(encoding="utf-8"))
    page_ids: list[str] = list(quire_meta.get("page_ids") or [])
    baseline_pages: dict[str, dict[str, Any]] = dict(quire_meta.get("pages") or {})
    xml_dir = q_root / "pagexml"
    collab_model_id = f"collab:{editor or 'quire'}"

    applied_lines = 0
    unchanged_lines = 0
    kept_master_lines = 0
    identical_edits = 0
    conflicts: list[dict[str, Any]] = []
    pages_touched: list[str] = []

    for pid in page_ids:
        incoming_xml = xml_dir / f"{pid}.xml"
        if not incoming_xml.is_file():
            raise FileNotFoundError(f"Missing PAGE XML for page {pid}: {incoming_xml}")

        master_page = project.get_page(pid)
        incoming_page = read_page_xml(incoming_xml, page_id=pid, index=master_page.index)

        incoming_by_id: dict[str, TextLine] = {
            ln.id: ln for reg in incoming_page.regions for ln in reg.lines
        }
        base_lines: dict[str, dict[str, Any]] = dict(
            (baseline_pages.get(pid) or {}).get("lines") or {}
        )

        page_dirty = False
        page_had_conflict = False

        for reg in master_page.regions:
            for master_ln in reg.lines:
                inc_ln = incoming_by_id.get(master_ln.id)
                if inc_ln is None:
                    unchanged_lines += 1
                    continue

                base_entry = base_lines.get(master_ln.id)
                base_text = unicodedata.normalize(
                    "NFC", str((base_entry or {}).get("text", ""))
                )
                master_text = unicodedata.normalize("NFC", master_ln.text)
                incoming_text = unicodedata.normalize("NFC", inc_ln.text)

                master_changed = _line_changed_vs_baseline(master_ln, base_entry)
                incoming_changed = _line_changed_vs_baseline(inc_ln, base_entry)

                if not master_changed and not incoming_changed:
                    unchanged_lines += 1
                    continue

                if not master_changed and incoming_changed:
                    master_ln.text = incoming_text
                    master_ln.status = inc_ln.status
                    master_ln.styles = [s.model_copy(deep=True) for s in inc_ln.styles]
                    if inc_ln.conf is not None:
                        master_ln.conf = inc_ln.conf
                    master_ln.hypotheses = _merge_hypotheses_dedup(
                        master_ln.hypotheses, inc_ln.hypotheses
                    )
                    applied_lines += 1
                    page_dirty = True
                    continue

                if master_changed and not incoming_changed:
                    kept_master_lines += 1
                    continue

                # Both master and incoming changed relative to baseline.
                master_styles = _canonical_styles(master_ln.styles)
                incoming_styles = _canonical_styles(inc_ln.styles)
                base_styles = _normalize_baseline_styles(
                    (base_entry or {}).get("styles")
                )

                if master_text == incoming_text and (
                    master_styles == incoming_styles
                    or master_styles == base_styles
                    or incoming_styles == base_styles
                ):
                    if master_styles == base_styles and incoming_styles != base_styles:
                        master_ln.styles = [s.model_copy(deep=True) for s in inc_ln.styles]
                        page_dirty = True
                    if inc_ln.status == "verified" and master_ln.status != "verified":
                        master_ln.status = "verified"
                        page_dirty = True
                    merged_hyps = _merge_hypotheses_dedup(
                        master_ln.hypotheses, inc_ln.hypotheses
                    )
                    if len(merged_hyps) != len(master_ln.hypotheses):
                        master_ln.hypotheses = merged_hyps
                        page_dirty = True
                    identical_edits += 1
                    continue

                if strategy == "theirs":
                    master_ln.text = incoming_text
                    master_ln.status = inc_ln.status
                    master_ln.styles = [s.model_copy(deep=True) for s in inc_ln.styles]
                    if inc_ln.conf is not None:
                        master_ln.conf = inc_ln.conf
                    master_ln.hypotheses = _merge_hypotheses_dedup(
                        master_ln.hypotheses, inc_ln.hypotheses
                    )
                    applied_lines += 1
                    page_dirty = True
                    continue

                if strategy == "ours":
                    kept_master_lines += 1
                    continue

                # Default three-way conflict handling: preserve master text, flag disagree,
                # and preserve incoming candidate as a deduplicated manual hypothesis.
                conflicts.append(
                    {
                        "page_id": pid,
                        "line_id": master_ln.id,
                        "base_text": base_text,
                        "master_text": master_text,
                        "incoming_text": incoming_text,
                        "master_status": master_ln.status,
                        "incoming_status": inc_ln.status,
                    }
                )
                master_ln.status = "disagree"
                _append_manual_hypothesis_dedup(
                    master_ln,
                    text=incoming_text,
                    conf=inc_ln.conf,
                    model_id=collab_model_id,
                )
                page_dirty = True
                page_had_conflict = True

        all_page_lines = [ln for reg in master_page.regions for ln in reg.lines]
        if page_had_conflict and master_page.status == "verified":
            master_page.status = "ocr"
            page_dirty = True
        elif (
            not page_had_conflict
            and incoming_page.status == "verified"
            and all_page_lines
            and all(ln.status == "verified" for ln in all_page_lines)
            and master_page.status != "verified"
        ):
            master_page.status = "verified"
            page_dirty = True

        if page_dirty:
            project.save_page(master_page)
            pages_touched.append(pid)

    return {
        "quire_id": str(quire_meta.get("quire_id") or q_root.name),
        "strategy": strategy,
        "editor": editor,
        "applied_lines": applied_lines,
        "unchanged_lines": unchanged_lines,
        "kept_master_lines": kept_master_lines,
        "identical_edits": identical_edits,
        "conflict_count": len(conflicts),
        "conflicts": conflicts,
        "pages_touched": pages_touched,
    }
