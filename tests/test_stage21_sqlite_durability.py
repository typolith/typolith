"""Stage 2.1 durability tests: SQLite transactional state, backups, merges."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import pytest

from typolith.ir.models import Page, TextLine, TextRegion
from typolith.storage.index import ProjectIndex
from typolith.storage.state_db import (
    ProjectStateDB,
    StalePageRevisionError,
    backup_database,
    check_sqlite_wal_safety,
    line_fingerprint,
    merge_ocr_preserving_verified,
)


def _make_line(line_id: str, text: str, *, status: str = "ok", conf: float = 0.5, reading_order: int = 0) -> TextLine:
    return TextLine(id=line_id, text=text, conf=conf, status=status, reading_order=reading_order)


def _make_page(page_id: str, lines: list[TextLine], *, status: str = "ocr", page_index: int = 0) -> Page:
    return Page(
        id=page_id,
        index=page_index,
        image_filename=f"{page_id}.png",
        width=100,
        height=100,
        status=status,
        regions=[TextRegion(id=f"{page_id}-r0", reading_order=0, lines=list(lines))],
    )


def test_wal_safety_safe_versions() -> None:
    for ver in ("3.44.6", "3.50.7", "3.51.3", "3.53.1"):
        info = check_sqlite_wal_safety(ver)
        assert info["wal_safe"] is True, ver
        assert info["recommended_journal_mode"] == "WAL"
        assert info["sqlite_version"] == ver
        assert len(info["parsed"]) == 3


def test_wal_safety_unsafe_versions() -> None:
    for ver in ("3.44.5", "3.49.1", "3.51.2"):
        info = check_sqlite_wal_safety(ver)
        assert info["wal_safe"] is False, ver
        assert info["recommended_journal_mode"] == "DELETE"
        assert isinstance(info["reason"], str) and info["reason"]


def test_state_db_defaults(tmp_path: Path) -> None:
    db = ProjectStateDB(tmp_path / "state.sqlite")
    diag = db.diagnostics()
    assert diag["synchronous"] == 2  # FULL
    assert diag["quick_check"] == "ok"
    if diag["wal_safe"]:
        assert str(diag["journal_mode"]).lower() == "wal"


def test_save_load_and_stale_revision(tmp_path: Path) -> None:
    db = ProjectStateDB(tmp_path / "state.sqlite")
    page = _make_page("p1", [_make_line("L0", "hello")])

    rev = db.save_page_snapshot(page)
    assert rev == 1
    assert db.get_page_revision("p1") == 1

    loaded = db.load_page_snapshot("p1")
    assert loaded is not None
    loaded_page, meta = loaded
    assert loaded_page.id == "p1"
    assert meta["revision"] == 1
    assert meta["page_sha256"]

    rev2 = db.save_page_snapshot(page, expected_revision=1)
    assert rev2 == 2

    with pytest.raises(StalePageRevisionError):
        db.save_page_snapshot(page, expected_revision=1)

    # Revision remains 2 after the failed attempt
    assert db.get_page_revision("p1") == 2


def test_mark_xml_synced(tmp_path: Path) -> None:
    db = ProjectStateDB(tmp_path / "state.sqlite")
    page = _make_page("p1", [_make_line("L0", "hello")])
    db.save_page_snapshot(page)

    db.mark_xml_synced("p1", "abc123")
    loaded = db.load_page_snapshot("p1")
    assert loaded is not None
    _, meta = loaded
    assert meta["xml_sha256"] == "abc123"
    assert meta["xml_synced"] == 1


def test_backup_captures_uncheckpointed_wal(tmp_path: Path) -> None:
    src = tmp_path / "src.sqlite"
    db = ProjectStateDB(src)

    # Keep a second connection open so the first connection's close does not
    # auto-checkpoint the WAL; the backup API must still capture the frames.
    hold = sqlite3.connect(src)
    try:
        db.save_page_snapshot(_make_page("p1", [_make_line("L0", "wal-write")]))
        dst = tmp_path / "backup.sqlite"
        result = backup_database(src, dst)
    finally:
        hold.close()

    assert result["ok"] is True
    assert result["quick_check"] == "ok"
    assert Path(result["src"]) == src
    assert dst.is_file()

    restored = ProjectStateDB(dst)
    loaded = restored.load_page_snapshot("p1")
    assert loaded is not None
    _, meta = loaded
    assert meta["revision"] == 1


def test_backup_enospc_leaves_no_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "src.sqlite"
    db = ProjectStateDB(src)
    db.save_page_snapshot(_make_page("p1", [_make_line("L0", "x")]))
    dst = tmp_path / "backup.sqlite"

    def boom(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("typolith.storage.state_db.os.replace", boom)

    with pytest.raises(OSError):
        backup_database(src, dst)
    assert not (tmp_path / f".{dst.name}.backup.tmp").exists()
    assert not dst.exists()


def test_merge_preserves_verified_and_concurrent() -> None:
    disk_lines = [
        _make_line("L0", "old0", status="verified", reading_order=0),
        _make_line("L1", "old1", status="ok", reading_order=1),
        _make_line("L2", "old2", status="ok", reading_order=2),
    ]
    disk_page = _make_page("p1", disk_lines)

    # Base snapshot: L1 differs vs disk (concurrent edit); L2 matches disk.
    base_snapshot = {
        "L1": line_fingerprint(_make_line("L1", "SOMETHING_ELSE", status="ok", reading_order=1)),
        "L2": line_fingerprint(disk_lines[2]),
    }

    ocr_lines = [
        _make_line("L0", "new0", status="ok", reading_order=0),
        _make_line("L1", "new1", status="ok", reading_order=1),
        _make_line("L2", "new2", status="ok", reading_order=2),
    ]
    ocr_page = _make_page("p1", ocr_lines)

    merged, stats = merge_ocr_preserving_verified(
        disk_page, ocr_page, base_snapshot=base_snapshot
    )

    assert stats["preserved_verified"] == 1
    assert stats["preserved_concurrent"] == 1
    assert stats["updated"] == 1

    by_id = {ln.id: ln for r in merged.regions for ln in r.lines}
    assert by_id["L0"].text == "old0"  # verified preserved
    assert by_id["L1"].text == "old1"  # concurrent preserved
    assert by_id["L2"].text == "new2"  # updated
    # Geometry preserved (reading_order from disk)
    assert by_id["L2"].reading_order == 2


def test_merge_overwrite_verified_flag() -> None:
    disk_page = _make_page("p1", [_make_line("L0", "old", status="verified")])
    ocr_page = _make_page("p1", [_make_line("L0", "new", status="ok")])

    merged, stats = merge_ocr_preserving_verified(
        disk_page, ocr_page, overwrite_verified=True
    )
    lines = {ln.id: ln for r in merged.regions for ln in r.lines}
    assert lines["L0"].text == "new"
    assert stats["updated"] == 1


def test_import_legacy_jsonl(tmp_path: Path) -> None:
    jsonl = tmp_path / "journal.jsonl"
    records = [
        {
            "op_id": "op1",
            "event": "op",
            "origin": "ocr",
            "label": "auto",
            "created_at": "2025-01-01T00:00:00Z",
            "entries": [{"page_id": "p1", "line_id": "L0"}],
        },
        {
            "op_id": "op2",
            "event": "op",
            "origin": "user",
            "label": "manual",
            "created_at": "2025-01-02T00:00:00Z",
            "entries": [{"page_id": "p1", "line_id": "L1"}],
        },
        {
            "event": "rollback",
            "target_op_id": "op1",
            "created_at": "2025-01-03T00:00:00Z",
        },
    ]
    with jsonl.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")
        fh.write("{ this is not valid json\n")

    db = ProjectStateDB(tmp_path / "state.sqlite")
    inserted = db.import_legacy_jsonl(jsonl)
    assert inserted == 3

    # Idempotent on unchanged file
    assert db.import_legacy_jsonl(jsonl) == 0

    ops = db.list_journal_ops(include_rolled_back=True)
    op_ids = {op["op_id"] for op in ops}
    assert "op1" in op_ids
    assert "op2" in op_ids
    op1 = next(op for op in ops if op["op_id"] == "op1")
    assert op1["rolled_back"] is True
    assert op1["pages_count"] == 1
    assert op1["lines_count"] == 1

    # Active (non-user) op should resolve to None (op2 is user, op1 rolled back)
    op, rolled = db.get_journal_op()
    assert op is None
    assert "op1" in rolled

    # Latest line origins: op1 is rolled back, only op2's origin survives
    origins = db.get_latest_line_origins()
    assert origins.get(("p1", "L1")) == "user"
    assert ("p1", "L0") not in origins


def test_project_index_and_state_db_share_file(tmp_path: Path) -> None:
    db_path = tmp_path / "shared.sqlite"
    page = _make_page("p1", [_make_line("L0", "shared")])

    index = ProjectIndex(db_path)
    index.upsert_page(page)
    pages = index.list_pages()
    assert len(pages) == 1

    state = ProjectStateDB(db_path)
    rev = state.save_page_snapshot(page)
    assert rev == 1
    loaded = state.load_page_snapshot("p1")
    assert loaded is not None

    assert ProjectIndex(db_path).list_pages()[0]["id"] == "p1"


def _create_project_with_pages(
    root: Path,
    pages_spec: dict[str, list[tuple[str, str, str]]],
) -> Any:
    from PIL import Image
    from typolith.storage.project import TypolithProject

    proj = TypolithProject.create_project(root, name="durability-book")
    for idx, (pid, line_specs) in enumerate(pages_spec.items()):
        img_path = proj.pages_dir / f"{pid}.png"
        Image.new("RGB", (120, 80), (255, 255, 255)).save(img_path)
        lines = [
            _make_line(lid, txt, status=st, reading_order=li)
            for li, (lid, txt, st) in enumerate(line_specs)
        ]
        proj.save_page(_make_page(pid, lines, page_index=idx))
    return proj


def test_sigkill_subprocess_crash_and_xml_recovery(tmp_path: Path) -> None:
    """Real SIGKILL after SQLite commit leaves DB intact and recovers verified text."""
    import signal
    import subprocess
    import sys

    proj_dir = tmp_path / "sigkill_proj"
    proj = _create_project_with_pages(
        proj_dir,
        {"p001": [("L0", "initial text", "ok")]},
    )

    worker_code = """
import os, sys, time
from pathlib import Path
from typolith.storage.project import TypolithProject

proj = TypolithProject.open_project(Path(sys.argv[1]))
page = proj.get_page("p001")
page.regions[0].lines[0].text = "verified surviving edit"
page.regions[0].lines[0].status = "verified"
proj.state_db.save_page_snapshot(page, xml_synced=False)
# Simulate a half-written truncated XML on disk before forced kill
(proj.page_xml_dir / "p001.xml").write_text("<PcGts><Page", encoding="utf-8")
print("COMMITTED_READY", flush=True)
time.sleep(30)
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", worker_code, str(proj_dir)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        ready = proc.stdout.readline().strip()
        assert ready == "COMMITTED_READY"
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    reopened = type(proj).open_project(proj_dir)
    diag = reopened.sqlite_diagnostics()
    assert diag["quick_check"] == "ok"
    assert diag["synchronous"] == 2

    recovered = reopened.get_page("p001")
    ln = recovered.regions[0].lines[0]
    assert ln.text == "verified surviving edit"
    assert ln.status == "verified"

    # PAGE XML was automatically re-materialized cleanly on disk
    reopened_xml = (proj_dir / "page" / "p001.xml").read_text(encoding="utf-8")
    assert "verified surviving edit" in reopened_xml
    snap = reopened.state_db.load_page_snapshot("p001")
    assert snap is not None and snap[1]["xml_synced"] == 1


def test_enospc_single_save_and_multipage_rollback_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Simulated ENOSPC preserves prior verified text, leaves no .tmp, and avoids half-rollback."""
    from typolith.proofread.edit_journal import (
        begin_journal_op,
        list_journal_ops,
        rollback_journal_op,
        snapshot_line_full,
    )
    import typolith.storage.pagexml as pagexml_mod

    proj = _create_project_with_pages(
        tmp_path / "enospc_proj",
        {
            "p001": [("L0", "before p1", "verified")],
            "p002": [("L0", "before p2", "ok")],
        },
    )

    # 1) Single-page ENOSPC on save_page keeps previous verified text and no .tmp files
    real_replace = pagexml_mod.os.replace

    def fail_enospc(*args, **kwargs):
        raise OSError(28, "No space left on device")

    p1 = proj.get_page("p001")
    p1.regions[0].lines[0].text = "uncommitted enospc text"
    monkeypatch.setattr(pagexml_mod.os, "replace", fail_enospc)
    with pytest.raises(OSError) as exc_info:
        proj.save_page(p1)
    assert exc_info.value.errno == 28
    monkeypatch.setattr(pagexml_mod.os, "replace", real_replace)

    assert not list(proj.page_xml_dir.glob("*.tmp"))
    reloaded_p1 = proj.get_page("p001")
    assert reloaded_p1.regions[0].lines[0].text == "before p1"
    assert reloaded_p1.regions[0].lines[0].status == "verified"

    # 2) Multi-page bulk op + ENOSPC on the 2nd page during rollback -> all-or-nothing
    p1 = proj.get_page("p001")
    p2 = proj.get_page("p002")
    op_id = begin_journal_op(
        proj,
        origin="lexicon",
        label="bulk_fix",
        entries=[
            snapshot_line_full("p001", p1.regions[0].lines[0], after_text="after p1"),
            snapshot_line_full("p002", p2.regions[0].lines[0], after_text="after p2"),
        ],
    )
    p1.regions[0].lines[0].text = "after p1"
    p2.regions[0].lines[0].text = "after p2"
    proj.save_page(p1)
    proj.save_page(p2)

    save_calls = {"n": 0}
    real_write = pagexml_mod.write_page_xml

    def fail_second_page(page, path):
        save_calls["n"] += 1
        if save_calls["n"] == 2:
            raise OSError(28, "No space left on device")
        return real_write(page, path)

    import typolith.storage.project as project_mod

    monkeypatch.setattr(project_mod, "write_page_xml", fail_second_page)
    with pytest.raises(OSError):
        rollback_journal_op(proj, op_id=op_id)
    monkeypatch.setattr(project_mod, "write_page_xml", real_write)

    # Both pages stayed at post-op state (no half-reverted rollback) and op is still active
    assert proj.get_page("p001").regions[0].lines[0].text == "after p1"
    assert proj.get_page("p002").regions[0].lines[0].text == "after p2"
    ops = list_journal_ops(proj, include_rolled_back=False)
    assert any(o["op_id"] == op_id for o in ops)

    # Now rollback succeeds cleanly
    res = rollback_journal_op(proj, op_id=op_id)
    assert res["lines_restored"] == 2
    assert proj.get_page("p001").regions[0].lines[0].text == "before p1"
    assert proj.get_page("p002").regions[0].lines[0].text == "before p2"


def test_commit_ocr_result_protects_verified_on_same_mtime_tick(tmp_path: Path) -> None:
    """Stale OCR cannot overwrite a verified or edited line even when XML mtime is unchanged."""
    from typolith.storage.project import _line_snapshot

    proj = _create_project_with_pages(
        tmp_path / "ocr_guard_proj",
        {
            "p001": [
                ("L0", "orig0", "ok"),
                ("L1", "orig1", "ok"),
                ("L2", "orig2", "ok"),
            ]
        },
    )
    base_page = proj.get_page("p001")
    base_snap = _line_snapshot(base_page)
    xml_path = proj.page_xml_dir / "p001.xml"
    orig_stat = xml_path.stat()

    # User verifies L0 and edits L1 while OCR is running, then filesystem has same mtime tick
    edited = proj.get_page("p001")
    edited.regions[0].lines[0].text = "human verified L0"
    edited.regions[0].lines[0].status = "verified"
    edited.regions[0].lines[1].text = "human draft L1"
    proj.save_page(edited)
    os.utime(xml_path, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns))

    stale_ocr = base_page.model_copy(deep=True)
    stale_ocr.regions[0].lines[0].text = "stale ocr L0"
    stale_ocr.regions[0].lines[1].text = "stale ocr L1"
    stale_ocr.regions[0].lines[2].text = "fresh ocr L2"

    committed = proj._commit_ocr_result(stale_ocr, orig_stat.st_mtime_ns, base_snap)
    by_id = {ln.id: ln for r in committed.regions for ln in r.lines}
    assert by_id["L0"].text == "human verified L0"
    assert by_id["L0"].status == "verified"
    assert by_id["L1"].text == "human draft L1"
    assert by_id["L2"].text == "fresh ocr L2"


def test_backup_project_portable_under_live_wal(tmp_path: Path) -> None:
    """backup_project uses SQLite Backup API so uncheckpointed WAL writes survive transfer."""
    from typolith.proofread.edit_journal import begin_journal_op, list_journal_ops, snapshot_line_full
    from typolith.storage.project import TypolithProject

    src_dir = tmp_path / "src_book"
    dst_dir = tmp_path / "portable_copy"
    proj = _create_project_with_pages(
        src_dir,
        {"p001": [("L0", "before backup", "ok")]},
    )

    # Hold an open read connection to keep WAL uncheckpointed during edits and backup
    hold_conn = sqlite3.connect(proj.db_path)
    try:
        p1 = proj.get_page("p001")
        op_id = begin_journal_op(
            proj,
            origin="user",
            label="wal_edit",
            entries=[snapshot_line_full("p001", p1.regions[0].lines[0], after_text="wal verified")],
        )
        p1.regions[0].lines[0].text = "wal verified"
        p1.regions[0].lines[0].status = "verified"
        proj.save_page(p1)
        report = proj.backup_project(dst_dir)
    finally:
        hold_conn.close()

    assert report["ok"] is True
    assert report["db_backup"]["quick_check"] == "ok"
    assert not (dst_dir / "project.typolith.db-wal").exists()
    assert not (dst_dir / "project.typolith.db-shm").exists()

    copied = TypolithProject.open_project(dst_dir)
    assert copied.sqlite_diagnostics()["quick_check"] == "ok"
    assert copied.get_page("p001").regions[0].lines[0].text == "wal verified"
    assert any(o["op_id"] == op_id for o in list_journal_ops(copied))
