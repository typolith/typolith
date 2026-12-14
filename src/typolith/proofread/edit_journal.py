"""Append-only journal for proofreading operations with per-line snapshots and rollback."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import unicodedata
import uuid
from typing import TYPE_CHECKING, Any, Iterable, Mapping

from typolith.ir.models import (
    ColorSpan,
    EditOrigin,
    Hypothesis,
    LexicalEdit,
    ReviewSpan,
)
from typolith.storage.pagexml import read_page_xml

if TYPE_CHECKING:
    from typolith.storage.project import TypolithProject

JOURNAL_REL = Path("models") / "book.edit_journal.jsonl"


def journal_path(project: TypolithProject) -> Path:
    return project.root / JOURNAL_REL


def _atomic_append_line(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _page_xml_path(project: TypolithProject, page_id: str) -> Path:
    return project.page_xml_dir / f"{page_id}.xml"


def compute_page_fingerprint(project: TypolithProject, page_id: str) -> dict[str, Any]:
    path = _page_xml_path(project, page_id)
    if not path.exists():
        return {"page_id": page_id, "exists": False}
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    st = path.stat()
    return {
        "page_id": page_id,
        "exists": True,
        "mtime_ns": int(st.st_mtime_ns),
        "size": int(st.st_size),
        "sha256": digest,
    }


def capture_page_fingerprints(
    project: TypolithProject, page_ids: Iterable[str]
) -> dict[str, dict[str, Any]]:
    return {pid: compute_page_fingerprint(project, pid) for pid in page_ids}


def find_stale_pages(
    project: TypolithProject, expected: Mapping[str, Mapping[str, Any]]
) -> list[str]:
    stale: list[str] = []
    for pid, exp in expected.items():
        cur = compute_page_fingerprint(project, pid)
        if cur.get("exists") != exp.get("exists"):
            stale.append(pid)
            continue
        if cur.get("sha256") != exp.get("sha256"):
            stale.append(pid)
    return sorted(stale)


def snapshot_line_full(
    page_id: str, ln: Any, *, after_text: str | None = None
) -> dict[str, Any]:
    return {
        "page_id": page_id,
        "line_id": ln.id,
        "before": unicodedata.normalize("NFC", ln.text),
        "after": unicodedata.normalize("NFC", after_text) if after_text is not None else None,
        "status": ln.status,
        "conf": ln.conf,
        "baseline_ocr": ln.baseline_ocr,
        "last_edit_origin": ln.last_edit_origin,
        "styles": [x.model_dump(mode="json") for x in ln.styles],
        "review_spans": [x.model_dump(mode="json") for x in ln.review_spans],
        "lexical_edits": [x.model_dump(mode="json") for x in ln.lexical_edits],
        "hypotheses": [x.model_dump(mode="json") for x in ln.hypotheses],
    }


def begin_journal_op(
    project: TypolithProject,
    *,
    origin: EditOrigin,
    entries: list[dict[str, Any]],
    label: str = "",
) -> str:
    now = datetime.now(timezone.utc)
    op_id = f"{origin}_{now.strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    iso_utc = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    state_db = getattr(project, "state_db", None)
    if state_db is not None:
        state_db.import_legacy_jsonl(journal_path(project))
        state_db.record_journal_op(
            op_id,
            origin=origin,
            entries=entries,
            label=label,
            created_at=iso_utc,
        )
    _atomic_append_line(
        journal_path(project),
        {
            "event": "op",
            "op_id": op_id,
            "origin": origin,
            "label": label,
            "created_at": iso_utc,
            "lines": entries,
        },
    )
    return op_id


def record_user_line_edit(
    project: TypolithProject,
    *,
    page_id: str,
    ln_before: Any,
    after_text: str,
    label: str = "manual_edit",
) -> str:
    return begin_journal_op(
        project,
        origin="user",
        entries=[snapshot_line_full(page_id, ln_before, after_text=after_text)],
        label=label,
    )


def _read_journal_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError:
                continue
    return records


def _rolled_back_ids(records: Iterable[dict[str, Any]]) -> set[str]:
    rolled_back: set[str] = set()
    for rec in records:
        if rec.get("event") == "rollback":
            target = rec.get("target_op_id")
            if target:
                rolled_back.add(target)
    return rolled_back


def list_journal_ops(
    project: TypolithProject,
    *,
    limit: int = 50,
    include_rolled_back: bool = True,
) -> list[dict[str, Any]]:
    state_db = getattr(project, "state_db", None)
    if state_db is not None:
        state_db.import_legacy_jsonl(journal_path(project))
        return state_db.list_journal_ops(
            limit=limit,
            include_rolled_back=include_rolled_back,
        )
    records = _read_journal_records(journal_path(project))
    rolled_back = _rolled_back_ids(records)
    summaries: list[dict[str, Any]] = []
    for rec in records:
        if rec.get("event") != "op":
            continue
        op_id = rec.get("op_id")
        if not op_id:
            continue
        is_rb = op_id in rolled_back
        if not include_rolled_back and is_rb:
            continue
        lines = rec.get("lines") or []
        pages = {entry.get("page_id") for entry in lines}
        summaries.append(
            {
                "op_id": op_id,
                "origin": rec.get("origin"),
                "label": rec.get("label", ""),
                "created_at": rec.get("created_at"),
                "lines_count": len(lines),
                "pages_count": len(pages),
                "rolled_back": is_rb,
            }
        )
    summaries.reverse()
    return summaries[:limit]


def get_latest_line_origins(
    project: TypolithProject,
) -> dict[tuple[str, str], str]:
    state_db = getattr(project, "state_db", None)
    if state_db is not None:
        state_db.import_legacy_jsonl(journal_path(project))
        return state_db.get_latest_line_origins()
    records = _read_journal_records(journal_path(project))
    rolled_back = _rolled_back_ids(records)
    origins: dict[tuple[str, str], str] = {}
    for rec in records:
        if rec.get("event") != "op":
            continue
        op_id = rec.get("op_id")
        if not op_id or op_id in rolled_back:
            continue
        origin = rec.get("origin")
        for entry in rec.get("lines") or []:
            pid = entry.get("page_id")
            lid = entry.get("line_id")
            if pid and lid is not None:
                origins[(pid, lid)] = origin
    return origins


def rollback_journal_op(
    project: TypolithProject,
    op_id: str | None = None,
    *,
    force: bool = False,
) -> dict[str, Any]:
    with project._lock:
        state_db = getattr(project, "state_db", None)
        target: dict[str, Any] | None = None
        if state_db is not None:
            state_db.import_legacy_jsonl(journal_path(project))
            target, rolled_back = state_db.get_journal_op(op_id)
            if op_id is not None:
                if target is None:
                    raise KeyError(op_id)
                if op_id in rolled_back:
                    raise ValueError(f"op already rolled back: {op_id}")
            elif target is None:
                raise FileNotFoundError("no active operation to roll back")
        else:
            records = _read_journal_records(journal_path(project))
            rolled_back = _rolled_back_ids(records)
            if op_id is not None:
                for rec in records:
                    if rec.get("event") == "op" and rec.get("op_id") == op_id:
                        target = rec
                        break
                if target is None:
                    raise KeyError(op_id)
                if op_id in rolled_back:
                    raise ValueError(f"op already rolled back: {op_id}")
            else:
                for rec in reversed(records):
                    if rec.get("event") != "op":
                        continue
                    rid = rec.get("op_id")
                    if not rid or rid in rolled_back:
                        continue
                    if rec.get("origin") == "user":
                        continue
                    target = rec
                    break
                if target is None:
                    raise FileNotFoundError("no active operation to roll back")

        target_id = str(target.get("op_id"))
        target_origin = target.get("origin")

        orig_pages: dict[str, Any] = {}
        page_cache: dict[str, Any] = {}
        pages_changed: set[str] = set()
        lines_restored = 0
        skipped_modified: list[dict[str, Any]] = []

        for entry in target.get("lines") or target.get("entries") or []:
            pid = entry.get("page_id")
            if not pid or pid not in project.manifest.pages:
                continue
            page = page_cache.get(pid)
            if page is None:
                loaded = project.get_page(pid)
                orig_pages[pid] = loaded.model_copy(deep=True)
                page = loaded.model_copy(deep=True)
                page_cache[pid] = page
            matched = None
            for region in page.regions:
                for line in region.lines:
                    if line.id == entry.get("line_id"):
                        matched = line
                        break
                if matched is not None:
                    break
            if matched is None:
                continue
            after = entry.get("after")
            if (
                not force
                and after is not None
                and unicodedata.normalize("NFC", matched.text)
                != unicodedata.normalize("NFC", str(after))
            ):
                skipped_modified.append(
                    {"page_id": pid, "line_id": matched.id, "reason": "modified_since_op"}
                )
                continue
            matched.text = entry.get("before", "")
            matched.status = entry.get("status", "ok")
            matched.conf = entry.get("conf")
            matched.baseline_ocr = entry.get("baseline_ocr")
            matched.last_edit_origin = entry.get("last_edit_origin")
            matched.styles = [ColorSpan.model_validate(x) for x in entry.get("styles") or []]
            matched.review_spans = [
                ReviewSpan.model_validate(x) for x in entry.get("review_spans") or []
            ]
            matched.lexical_edits = [
                LexicalEdit.model_validate(x) for x in entry.get("lexical_edits") or []
            ]
            matched.hypotheses = [
                Hypothesis.model_validate(x) for x in entry.get("hypotheses") or []
            ]
            lines_restored += 1
            pages_changed.add(pid)

        pages_restored = sorted(pages_changed)
        saved_pids: list[str] = []
        try:
            for pid in pages_restored:
                project.save_page(page_cache[pid])
                saved_pids.append(pid)
        except BaseException:
            for prev_pid in reversed(saved_pids):
                try:
                    project.save_page(orig_pages[prev_pid])
                except BaseException:
                    pass
            raise

        iso_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        rb_payload = {
            "event": "rollback",
            "target_op_id": target_id,
            "created_at": iso_utc,
            "lines_restored": lines_restored,
            "skipped_modified": skipped_modified,
        }
        if state_db is not None:
            state_db.record_journal_rollback(
                target_id,
                created_at=iso_utc,
                payload=rb_payload,
            )
        _atomic_append_line(journal_path(project), rb_payload)

        if state_db is not None:
            next_op, _ = state_db.get_journal_op(None)
            undo_available = next_op is not None
        else:
            remaining = _read_journal_records(journal_path(project))
            remaining_rb = _rolled_back_ids(remaining)
            undo_available = False
            for rec in remaining:
                if rec.get("event") != "op":
                    continue
                rid = rec.get("op_id")
                if not rid or rid in remaining_rb:
                    continue
                if rec.get("origin") != "user":
                    undo_available = True
                    break

        return {
            "op_id": target_id,
            "origin": target_origin,
            "pages_restored": pages_restored,
            "lines_restored": lines_restored,
            "skipped_modified": skipped_modified,
            "undo_available": undo_available,
            "stats": project.index.get_stats(),
        }
