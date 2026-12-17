"""Transactional SQLite state and durability helpers for Typolith projects."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from typolith.ir.models import Page, TextLine
from typolith.storage.dictionary_cache import (
    init_dictionary_cache_schema,
    invalidate_dictionary_cache as _invalidate_dict_cache,
    load_dictionary_cache as _load_dict_cache,
    save_dictionary_cache as _save_dict_cache,
    search_dictionary_cache as _search_dict_cache,
)


class StalePageRevisionError(RuntimeError):
    """Raised when an expected page revision does not match the persisted one."""


def _parse_sqlite_version(version_str: str) -> tuple[int, int, int]:
    parts = re.findall(r"\d+", version_str)
    nums = [int(p) for p in parts[:3]]
    while len(nums) < 3:
        nums.append(0)
    return (nums[0], nums[1], nums[2])


def check_sqlite_wal_safety(version_str: str | None = None) -> dict[str, Any]:
    """Return WAL safety information for a SQLite version string.

    Guards against the historical WAL-reset corruption bug that affected a
    narrow band of releases. Only known-good versions (and newer) are considered
    safe for WAL journal mode.
    """
    v_str = version_str or sqlite3.sqlite_version
    major, minor, patch = _parse_sqlite_version(v_str)
    ver = (major, minor, patch)
    wal_safe = (ver == (3, 44, 6)) or (ver == (3, 50, 7)) or (ver >= (3, 51, 3))
    if wal_safe:
        reason = "SQLite version is safe for WAL journal mode"
    else:
        reason = (
            "SQLite version is affected by the historical WAL-reset corruption "
            "bug; prefer DELETE journal mode or upgrade"
        )
    return {
        "sqlite_version": v_str,
        "parsed": [major, minor, patch],
        "wal_safe": bool(wal_safe),
        "recommended_journal_mode": "WAL" if wal_safe else "DELETE",
        "reason": reason,
    }


def configure_sqlite_connection(
    conn: sqlite3.Connection,
    *,
    durable: bool = True,
    wal_override: bool | None = None,
) -> dict[str, Any]:
    """Apply standard pragmas to a connection and return the effective settings."""
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=10000;")
    conn.execute("PRAGMA foreign_keys=ON;")
    safety = check_sqlite_wal_safety()
    use_wal = (bool(safety["wal_safe"]) and wal_override is not False) or (wal_override is True)
    journal_mode = "WAL" if use_wal else "DELETE"
    conn.execute(f"PRAGMA journal_mode={journal_mode};")
    synchronous = "FULL" if durable else "NORMAL"
    conn.execute(f"PRAGMA synchronous={synchronous};")
    return {
        "sqlite_version": safety["sqlite_version"],
        "wal_safe": safety["wal_safe"],
        "journal_mode": journal_mode,
        "synchronous": synchronous,
    }


def backup_database(
    src_db: Path,
    dst_db: Path,
    *,
    pages_per_step: int = 250,
) -> dict[str, Any]:
    """Create an atomic, verified backup of a SQLite database.

    Captures uncheckpointed WAL frames by using the SQLite online backup API,
    writes to a temporary file, verifies quick_check integrity, fsyncs the
    result, then atomically replaces the destination.
    """
    src_db = Path(src_db)
    dst_db = Path(dst_db)
    if not src_db.is_file():
        raise FileNotFoundError(f"source database not found: {src_db}")
    dst_db.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_db.with_name(f".{dst_db.name}.backup.tmp")
    tmp.unlink(missing_ok=True)
    try:
        src_conn = sqlite3.connect(src_db)
        try:
            src_conn.execute("PRAGMA busy_timeout=10000;")
            dst_conn = sqlite3.connect(tmp)
            try:
                src_conn.backup(dst_conn, pages=pages_per_step)
            finally:
                dst_conn.close()
        finally:
            src_conn.close()

        check_conn = sqlite3.connect(tmp)
        try:
            quick_row = check_conn.execute("PRAGMA quick_check;").fetchone()
        finally:
            check_conn.close()
        quick_check = quick_row[0] if quick_row else None
        if quick_check != "ok":
            raise RuntimeError(f"backup quick_check failed: {quick_check!r}")

        with open(tmp, "r+b") as fh:
            os.fsync(fh.fileno())

        os.replace(tmp, dst_db)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise

    return {
        "ok": True,
        "src": str(src_db),
        "dst": str(dst_db),
        "bytes": int(dst_db.stat().st_size),
        "quick_check": "ok",
    }


_RECOGNITION_FIELDS: tuple[str, ...] = (
    "text",
    "conf",
    "status",
    "hypotheses",
    "styles",
    "lexical_edits",
    "review_spans",
    "char_positions",
)


def line_fingerprint(line: TextLine) -> tuple[Any, ...]:
    """Content fingerprint used for optimistic-concurrency detection.

    Mirrors ``project._line_snapshot`` so snapshots remain interchangeable.
    """
    return (
        line.text,
        line.status,
        tuple((s.offset, s.length, s.color, s.kind) for s in line.styles),
    )


def merge_ocr_preserving_verified(
    disk_page: Page,
    ocr_page: Page,
    *,
    base_snapshot: dict[str, tuple[Any, ...]] | None = None,
    overwrite_verified: bool = False,
) -> tuple[Page, dict[str, int]]:
    """Merge fresh OCR results into a disk page without clobbering user work.

    Verified lines are preserved by default, as are lines whose fingerprints
    differ from ``base_snapshot`` (meaning another writer edited them after the
    base was captured). Recognition fields are refreshed from OCR; geometry is
    kept from the disk page.
    """
    merged_page = disk_page.model_copy(deep=True)
    fresh = {ln.id: ln for r in ocr_page.regions for ln in r.lines}

    preserved_verified = 0
    preserved_concurrent = 0
    updated = 0

    for region in merged_page.regions:
        for idx, dline in enumerate(list(region.lines)):
            if not overwrite_verified and dline.status == "verified":
                preserved_verified += 1
                continue
            if (
                not overwrite_verified
                and base_snapshot is not None
                and line_fingerprint(dline) != base_snapshot.get(dline.id)
            ):
                preserved_concurrent += 1
                continue
            new_line = fresh.get(dline.id)
            if new_line is None:
                continue
            update = {field: getattr(new_line, field) for field in _RECOGNITION_FIELDS}
            region.lines[idx] = dline.model_copy(update=update)
            updated += 1

    has_lines = any(len(r.lines) > 0 for r in merged_page.regions)
    all_verified = all(
        ln.status == "verified" for r in merged_page.regions for ln in r.lines
    )
    if has_lines and all_verified:
        merged_page.status = "verified"
    else:
        merged_page.status = "ocr"

    return merged_page, {
        "preserved_verified": preserved_verified,
        "preserved_concurrent": preserved_concurrent,
        "updated": updated,
    }


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _count_entries(entries: Any) -> tuple[int, int]:
    if not isinstance(entries, list):
        return 0, 0
    pages: set[str] = set()
    lines: set[tuple[str, str]] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        pid = entry.get("page_id")
        lid = entry.get("line_id")
        if pid is not None:
            pages.add(str(pid))
        if pid is not None and lid is not None:
            lines.add((str(pid), str(lid)))
    return len(pages), len(lines)


class ProjectStateDB:
    """Transactional SQLite state store for page snapshots and edit journal."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.init_schema()

    def _connect(self, *, durable: bool = True) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, isolation_level=None)
        configure_sqlite_connection(conn, durable=durable)
        return conn

    def init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS page_snapshots (
                    page_id TEXT PRIMARY KEY,
                    page_index INTEGER NOT NULL,
                    revision INTEGER NOT NULL DEFAULT 1,
                    page_json TEXT NOT NULL,
                    page_sha256 TEXT NOT NULL,
                    xml_sha256 TEXT,
                    xml_synced INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS edit_journal (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    op_id TEXT UNIQUE NOT NULL,
                    event TEXT NOT NULL,
                    origin TEXT NOT NULL DEFAULT '',
                    label TEXT NOT NULL DEFAULT '',
                    target_op_id TEXT,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS project_meta (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            init_dictionary_cache_schema(conn)
        finally:
            conn.close()

    def diagnostics(self) -> dict[str, Any]:
        conn = self._connect()
        try:
            journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            synchronous = conn.execute("PRAGMA synchronous;").fetchone()[0]
            quick_check = conn.execute("PRAGMA quick_check;").fetchone()[0]
            snapshot_count = conn.execute(
                "SELECT COUNT(*) FROM page_snapshots;"
            ).fetchone()[0]
            journal_count = conn.execute(
                "SELECT COUNT(*) FROM edit_journal;"
            ).fetchone()[0]
        finally:
            conn.close()
        info = check_sqlite_wal_safety()
        return {
            "sqlite_version": info["sqlite_version"],
            "parsed": info["parsed"],
            "wal_safe": info["wal_safe"],
            "recommended_journal_mode": info["recommended_journal_mode"],
            "reason": info["reason"],
            "journal_mode": journal_mode,
            "synchronous": synchronous,
            "quick_check": quick_check,
            "snapshot_count": int(snapshot_count),
            "journal_count": int(journal_count),
        }

    def get_page_revision(self, page_id: str) -> int:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT revision FROM page_snapshots WHERE page_id = ?",
                (page_id,),
            ).fetchone()
        finally:
            conn.close()
        return {
            pid: (int(row["revision"]), str(row["page_sha256"]))
            for row in rows
            for pid in (str(row["page_id"]),)
        }

    def get_page_snapshot_fingerprints(
        self, page_ids: Sequence[str] | None = None
    ) -> dict[str, tuple[int, str]]:
        conn = self._connect()
        try:
            if page_ids is None:
                rows = conn.execute(
                    "SELECT page_id, revision, page_sha256 FROM page_snapshots"
                ).fetchall()
            else:
                targets = [str(pid) for pid in page_ids]
                if not targets:
                    return {}
                placeholders = ",".join("?" for _ in targets)
                rows = conn.execute(
                    f"SELECT page_id, revision, page_sha256 FROM page_snapshots "
                    f"WHERE page_id IN ({placeholders})",
                    targets,
                ).fetchall()
        finally:
            conn.close()
        return {
            str(row["page_id"]): (int(row["revision"]), str(row["page_sha256"]))
            for row in rows
        }

    def load_dictionary_cache(self, cache_key: str) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            return _load_dict_cache(conn, cache_key)
        finally:
            conn.close()

    def search_dictionary_cache(
        self, cache_key: str, *, query: str = "", limit: int = 200
    ) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            return _search_dict_cache(conn, cache_key, query=query, limit=limit)
        finally:
            conn.close()

    def save_dictionary_cache(
        self,
        cache_key: str,
        *,
        options: Mapping[str, Any],
        parsed: Mapping[str, Any],
        max_cached_keys: int = 3,
    ) -> None:
        conn = self._connect()
        try:
            _save_dict_cache(
                conn,
                cache_key,
                options=options,
                parsed=parsed,
                max_cached_keys=max_cached_keys,
            )
        finally:
            conn.close()

    def invalidate_dictionary_cache(self) -> None:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            _invalidate_dict_cache(conn)
            conn.execute("COMMIT;")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def save_page_snapshot(
        self,
        page: Page,
        *,
        xml_sha256: str | None = None,
        xml_synced: bool = False,
        expected_revision: int | None = None,
    ) -> int:
        page_json = page.model_dump_json()
        page_sha256 = hashlib.sha256(page_json.encode("utf-8")).hexdigest()
        now = _utc_now_iso()
        conn = self._connect()
        new_rev = 0
        try:
            conn.execute("BEGIN IMMEDIATE;")
            row = conn.execute(
                "SELECT revision FROM page_snapshots WHERE page_id = ?",
                (page.id,),
            ).fetchone()
            current = int(row["revision"]) if row is not None else 0
            if expected_revision is not None and current != int(expected_revision):
                raise StalePageRevisionError(
                    f"page {page.id!r}: expected revision {expected_revision}, "
                    f"found {current}"
                )
            new_rev = current + 1
            if row is None:
                conn.execute(
                    """
                    INSERT INTO page_snapshots (
                        page_id, page_index, revision, page_json, page_sha256,
                        xml_sha256, xml_synced, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        page.id,
                        page.index,
                        new_rev,
                        page_json,
                        page_sha256,
                        xml_sha256,
                        1 if xml_synced else 0,
                        now,
                    ),
                )
            else:
                conn.execute(
                    """
                    UPDATE page_snapshots SET
                        page_index = ?,
                        revision = ?,
                        page_json = ?,
                        page_sha256 = ?,
                        xml_sha256 = ?,
                        xml_synced = ?,
                        updated_at = ?
                    WHERE page_id = ?
                    """,
                    (
                        page.index,
                        new_rev,
                        page_json,
                        page_sha256,
                        xml_sha256,
                        1 if xml_synced else 0,
                        now,
                        page.id,
                    ),
                )
            _invalidate_dict_cache(conn)
            conn.execute("COMMIT;")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()
        return new_rev

    def mark_xml_synced(self, page_id: str, xml_sha256: str) -> None:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                "UPDATE page_snapshots SET xml_sha256 = ?, xml_synced = 1 WHERE page_id = ?",
                (xml_sha256, page_id),
            )
            conn.execute("COMMIT;")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def load_page_snapshot(self, page_id: str) -> tuple[Page, dict[str, Any]] | None:
        conn = self._connect()
        try:
            row = conn.execute(
                """
                SELECT page_json, revision, page_sha256, xml_sha256, xml_synced, updated_at
                FROM page_snapshots WHERE page_id = ?
                """,
                (page_id,),
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            return None
        try:
            page = Page.model_validate_json(row["page_json"])
        except Exception:
            raw_obj = json.loads(row["page_json"])
            if isinstance(raw_obj, dict):
                if raw_obj.get("status") not in {"new", "segmented", "ocr", "verified"}:
                    raw_obj["status"] = "ocr"
                for reg in raw_obj.get("regions") or []:
                    if not isinstance(reg, dict):
                        continue
                    for ln in reg.get("lines") or []:
                        if isinstance(ln, dict) and ln.get("status") not in {
                            "ok",
                            "low_conf",
                            "disagree",
                            "verified",
                        }:
                            ln["status"] = "ok"
            page = Page.model_validate(raw_obj)
        meta = {
            "revision": int(row["revision"]),
            "page_sha256": row["page_sha256"],
            "xml_sha256": row["xml_sha256"],
            "xml_synced": int(row["xml_synced"]),
            "updated_at": row["updated_at"],
        }
        return page, meta

    def delete_page_snapshots(self, page_ids: list[str]) -> None:
        if not page_ids:
            return
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            conn.executemany(
                "DELETE FROM page_snapshots WHERE page_id = ?",
                [(str(pid),) for pid in page_ids],
            )
            _invalidate_dict_cache(conn)
            conn.execute("COMMIT;")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def record_journal_op(
        self,
        op_id: str,
        *,
        origin: str,
        entries: list[dict[str, Any]],
        label: str,
        created_at: str,
    ) -> None:
        payload = {
            "origin": origin,
            "label": label,
            "entries": list(entries),
        }
        payload_json = json.dumps(payload, ensure_ascii=False)
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                """
                INSERT INTO edit_journal
                    (op_id, event, origin, label, target_op_id, created_at, payload_json)
                VALUES (?, 'op', ?, ?, NULL, ?, ?)
                ON CONFLICT(op_id) DO NOTHING
                """,
                (op_id, origin, label, created_at, payload_json),
            )
            conn.execute("COMMIT;")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def record_journal_rollback(
        self,
        target_op_id: str,
        *,
        created_at: str,
        payload: dict[str, Any],
    ) -> None:
        op_id = f"rb:{target_op_id}:{uuid.uuid4().hex}"
        payload_json = json.dumps(payload, ensure_ascii=False)
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                """
                INSERT INTO edit_journal
                    (op_id, event, origin, label, target_op_id, created_at, payload_json)
                VALUES (?, 'rollback', '', '', ?, ?, ?)
                ON CONFLICT(op_id) DO NOTHING
                """,
                (op_id, target_op_id, created_at, payload_json),
            )
            conn.execute("COMMIT;")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def _record_stat(self, key: str, value: dict[str, Any]) -> None:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                """
                INSERT INTO project_meta (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (key, json.dumps(value), _utc_now_iso()),
            )
            conn.execute("COMMIT;")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def _read_stat(self, key: str) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT value_json FROM project_meta WHERE key = ?", (key,)
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            return None
        try:
            return json.loads(row["value_json"])
        except json.JSONDecodeError:
            return None

    def set_meta(self, key: str, value: dict[str, Any]) -> None:
        """Persist a JSON object in project_meta under ``key``."""
        self._record_stat(key, value)

    def get_meta(self, key: str) -> dict[str, Any] | None:
        """Load a JSON object from project_meta by ``key``, or None."""
        return self._read_stat(key)

    def delete_meta(self, key: str) -> bool:
        """Delete a key from project_meta, returning True if a row was removed."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            cur = conn.execute("DELETE FROM project_meta WHERE key = ?", (key,))
            deleted = int(cur.rowcount or 0) > 0
            conn.execute("COMMIT;")
            return deleted
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def import_legacy_jsonl(self, jsonl_path: Path) -> int:
        jsonl_path = Path(jsonl_path)
        if not jsonl_path.is_file():
            return 0
        stat = jsonl_path.stat()
        stat_key = {"size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}
        existing = self._read_stat("legacy_journal_stat")
        if isinstance(existing, dict) and existing == stat_key:
            return 0

        records: list[dict[str, Any]] = []
        try:
            with jsonl_path.open("r", encoding="utf-8") as fh:
                for raw in fh:
                    line = raw.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(rec, dict):
                        records.append(rec)
        except OSError:
            return 0

        inserted = 0
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            for idx, rec in enumerate(records):
                event = rec.get("event") or rec.get("type") or "op"
                payload_inner = rec.get("payload", rec)
                payload_json = json.dumps(payload_inner, ensure_ascii=False, default=str)
                created_at = (
                    rec.get("created_at")
                    or rec.get("ts")
                    or _utc_now_iso()
                )
                if event == "rollback":
                    target = (
                        rec.get("target_op_id")
                        or rec.get("target")
                        or rec.get("rollback_of")
                        or ""
                    )
                    op_id = f"rb:{target}:{idx}"
                    cur = conn.execute(
                        """
                        INSERT OR IGNORE INTO edit_journal
                            (op_id, event, origin, label, target_op_id, created_at, payload_json)
                        VALUES (?, 'rollback', '', '', ?, ?, ?)
                        """,
                        (op_id, target, created_at, payload_json),
                    )
                else:
                    op_id = (
                        rec.get("op_id")
                        or rec.get("id")
                        or f"legacy:{idx}"
                    )
                    origin = str(rec.get("origin", ""))
                    label = str(rec.get("label", ""))
                    cur = conn.execute(
                        """
                        INSERT OR IGNORE INTO edit_journal
                            (op_id, event, origin, label, target_op_id, created_at, payload_json)
                        VALUES (?, 'op', ?, ?, NULL, ?, ?)
                        """,
                        (op_id, origin, label, created_at, payload_json),
                    )
                if cur.rowcount and cur.rowcount > 0:
                    inserted += int(cur.rowcount)
            conn.execute(
                """
                INSERT INTO project_meta (key, value_json, updated_at)
                VALUES ('legacy_journal_stat', ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (json.dumps(stat_key), _utc_now_iso()),
            )
            conn.execute("COMMIT;")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()
        return inserted

    def list_journal_ops(
        self,
        *,
        limit: int = 50,
        include_rolled_back: bool = True,
    ) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            rolled_back_set = {
                str(r["target_op_id"])
                for r in conn.execute(
                    "SELECT target_op_id FROM edit_journal WHERE event = 'rollback'"
                ).fetchall()
                if r["target_op_id"]
            }
            rows = conn.execute(
                """
                SELECT seq, op_id, event, origin, label, created_at, payload_json
                FROM edit_journal
                WHERE event = 'op'
                ORDER BY seq DESC
                """
            ).fetchall()
        finally:
            conn.close()

        result: list[dict[str, Any]] = []
        for row in rows:
            op_id = str(row["op_id"])
            is_rb = op_id in rolled_back_set
            if not include_rolled_back and is_rb:
                continue
            try:
                payload = json.loads(row["payload_json"])
            except json.JSONDecodeError:
                payload = {}
            entries = (
                payload.get("entries")
                if isinstance(payload, dict) and payload.get("entries") is not None
                else (payload.get("lines") if isinstance(payload, dict) else None)
            )
            pages_count, lines_count = _count_entries(entries)
            result.append(
                {
                    "op_id": op_id,
                    "origin": row["origin"],
                    "label": row["label"],
                    "created_at": row["created_at"],
                    "lines_count": lines_count,
                    "pages_count": pages_count,
                    "rolled_back": is_rb,
                }
            )
            if len(result) >= limit:
                break
        return result

    def get_journal_op(
        self,
        op_id: str | None = None,
    ) -> tuple[dict[str, Any] | None, set[str]]:
        conn = self._connect()
        try:
            rolled_back = {
                str(r["target_op_id"])
                for r in conn.execute(
                    "SELECT target_op_id FROM edit_journal WHERE event = 'rollback'"
                ).fetchall()
                if r["target_op_id"]
            }
            if op_id is not None:
                row = conn.execute(
                    """
                    SELECT op_id, origin, label, created_at, payload_json
                    FROM edit_journal
                    WHERE event = 'op' AND op_id = ?
                    """,
                    (op_id,),
                ).fetchone()
            else:
                row = None
                for candidate in conn.execute(
                    """
                    SELECT op_id, origin, label, created_at, payload_json
                    FROM edit_journal
                    WHERE event = 'op'
                    ORDER BY seq DESC
                    """
                ).fetchall():
                    cand_id = str(candidate["op_id"])
                    if cand_id in rolled_back:
                        continue
                    if candidate["origin"] == "user":
                        continue
                    row = candidate
                    break
        finally:
            conn.close()

        if row is None:
            return None, rolled_back
        try:
            payload = json.loads(row["payload_json"])
        except json.JSONDecodeError:
            payload = {}
        if not isinstance(payload, dict):
            payload = {"payload": payload}
        payload.setdefault("op_id", row["op_id"])
        payload.setdefault("origin", row["origin"])
        payload.setdefault("label", row["label"])
        payload.setdefault("created_at", row["created_at"])
        if "entries" not in payload and isinstance(payload.get("lines"), list):
            payload["entries"] = payload["lines"]
        if "lines" not in payload and isinstance(payload.get("entries"), list):
            payload["lines"] = payload["entries"]
        return payload, rolled_back

    def get_latest_line_origins(self) -> dict[tuple[str, str], str]:
        conn = self._connect()
        try:
            rolled_back = {
                str(r["target_op_id"])
                for r in conn.execute(
                    "SELECT target_op_id FROM edit_journal WHERE event = 'rollback'"
                ).fetchall()
                if r["target_op_id"]
            }
            rows = conn.execute(
                """
                SELECT op_id, origin, payload_json
                FROM edit_journal
                WHERE event = 'op'
                ORDER BY seq ASC
                """
            ).fetchall()
        finally:
            conn.close()

        result: dict[tuple[str, str], str] = {}
        for row in rows:
            op_id = str(row["op_id"])
            if op_id in rolled_back:
                continue
            origin = row["origin"]
            if not origin:
                continue
            try:
                payload = json.loads(row["payload_json"])
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict):
                continue
            entries = payload.get("entries")
            if not isinstance(entries, list):
                entries = payload.get("lines")
            if not isinstance(entries, list):
                continue
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                pid = entry.get("page_id")
                lid = entry.get("line_id")
                if pid is None or lid is None:
                    continue
                result[(str(pid), str(lid))] = origin
        return result

    def list_verified_and_all_snapshot_page_ids(self) -> tuple[list[str], set[str]]:
        """Return verified snapshot page IDs (in index order) and all stored snapshot page IDs."""
        conn = self._connect()
        try:
            all_rows = conn.execute(
                "SELECT page_id FROM page_snapshots;"
            ).fetchall()
            ver_rows = conn.execute(
                """
                SELECT page_id
                FROM page_snapshots
                WHERE instr(page_json, '"verified"') > 0
                ORDER BY page_index ASC;
                """
            ).fetchall()
            return [str(r["page_id"]) for r in ver_rows], {str(r["page_id"]) for r in all_rows}
        finally:
            conn.close()

    def list_verified_snapshot_page_ids(self) -> tuple[int, list[str]]:
        """Return total snapshot count and page IDs whose stored JSON contains verified lines."""
        ver_ids, all_ids = self.list_verified_and_all_snapshot_page_ids()
        return len(all_ids), ver_ids

    def backup_to(self, dst_db: Path) -> dict[str, Any]:
        return backup_database(self.db_path, dst_db)
