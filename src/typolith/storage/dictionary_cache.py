"""SQLite-backed Level 1 dictionary parsing cache helpers."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import unicodedata
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

DICTIONARY_CACHE_VERSION = 1


def fold_search_text(text: str) -> str:
    """Fold text for case- and diacritic-insensitive dictionary searching."""
    normalized = unicodedata.normalize("NFC", str(text or ""))
    decomposed = unicodedata.normalize("NFKD", normalized)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return stripped.lower()


def init_dictionary_cache_schema(conn: sqlite3.Connection) -> None:
    """Create dictionary cache tables and lookup index if absent."""
    conn.execute(
        "CREATE TABLE IF NOT EXISTS dictionary_cache_meta ("
        "cache_key TEXT PRIMARY KEY, options_json TEXT NOT NULL, "
        "summary_json TEXT NOT NULL, entry_count INTEGER NOT NULL, "
        "updated_at TEXT NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS dictionary_cache_entries ("
        "cache_key TEXT NOT NULL, seq INTEGER NOT NULL, entry_id TEXT NOT NULL, "
        "headword TEXT NOT NULL, normalized_headword TEXT NOT NULL, "
        "page_id TEXT NOT NULL, line_id TEXT NOT NULL, search_text TEXT NOT NULL, "
        "entry_json TEXT NOT NULL, PRIMARY KEY (cache_key, seq))"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_dict_cache_entries_key_id "
        "ON dictionary_cache_entries (cache_key, entry_id)"
    )


def compute_dictionary_cache_key(
    project: Any,
    page_ids: Sequence[str],
    opts: Mapping[str, Any],
    *,
    dehyphenate: bool,
) -> str:
    """Compute a stable cache key for dictionary parsing inputs."""
    state_db = getattr(project, "state_db", None)
    snap_fps = (
        state_db.get_page_snapshot_fingerprints(page_ids)
        if state_db is not None
        else {}
    ) or {}

    xml_fps: dict[str, tuple[int, int] | None] = {}
    for pid in page_ids:
        xml_path = project.page_xml_dir / f"{pid}.xml"
        if xml_path.is_file():
            st = xml_path.stat()
            xml_fps[pid] = (st.st_mtime_ns, st.st_size)
        else:
            xml_fps[pid] = None

    payload = {
        "version": DICTIONARY_CACHE_VERSION,
        "script_profile": str(project.manifest.script_profile),
        "dehyphenate": bool(dehyphenate),
        "alphabet_profile": str(opts.get("alphabet_profile", "auto")),
        "layout_mode": str(opts.get("layout_mode", "auto")),
        "exclude_apparatus": bool(opts.get("exclude_apparatus", True)),
        "force_headwords": sorted(
            [list(pair) for pair in (opts.get("force_headwords") or ())]
        ),
        "suppress_headwords": sorted(
            [list(pair) for pair in (opts.get("suppress_headwords") or ())]
        ),
        "pages": [
            [
                str(pid),
                list(snap_fps[pid]) if pid in snap_fps else None,
                list(xml_fps[pid]) if xml_fps[pid] is not None else None,
            ]
            for pid in page_ids
        ],
    }
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _row_value(row: Any, key: str, index: int) -> Any:
    """Read a column from a mapping-like or sequence-like SQLite row."""
    try:
        return row[key]
    except (KeyError, IndexError, TypeError):
        return row[index]


def _decode_entries(rows: Sequence[Any]) -> list[dict[str, Any]]:
    """Deserialize cached entry rows into fresh dictionaries."""
    return [json.loads(_row_value(row, "entry_json", 0)) for row in rows]


def load_dictionary_cache(
    conn: sqlite3.Connection, cache_key: str
) -> dict[str, Any] | None:
    """Load a complete cached dictionary result, or None if unavailable."""
    try:
        meta_row = conn.execute(
            "SELECT summary_json, entry_count FROM dictionary_cache_meta "
            "WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
    except sqlite3.OperationalError:
        return None
    if meta_row is None:
        return None

    summary = json.loads(_row_value(meta_row, "summary_json", 0))
    expected = int(_row_value(meta_row, "entry_count", 1))
    try:
        rows = conn.execute(
            "SELECT entry_json FROM dictionary_cache_entries "
            "WHERE cache_key = ? ORDER BY seq ASC",
            (cache_key,),
        ).fetchall()
    except sqlite3.OperationalError:
        return None
    entries = _decode_entries(rows)
    if len(entries) != expected:
        return None
    return {**summary, "entries": entries}


def search_dictionary_cache(
    conn: sqlite3.Connection,
    cache_key: str,
    *,
    query: str = "",
    limit: int = 200,
) -> dict[str, Any] | None:
    """Search a cached dictionary result, returning a limited entry window."""
    try:
        meta_row = conn.execute(
            "SELECT summary_json, entry_count FROM dictionary_cache_meta "
            "WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
    except sqlite3.OperationalError:
        return None
    if meta_row is None:
        return None

    summary = json.loads(_row_value(meta_row, "summary_json", 0))
    limit_val = max(0, int(limit))
    q_norm = fold_search_text(query.strip())
    try:
        if q_norm:
            escaped = (
                q_norm.replace("\\", "\\\\")
                .replace("%", "\\%")
                .replace("_", "\\_")
            )
            pattern = f"%{escaped}%"
            count_row = conn.execute(
                "SELECT COUNT(*) FROM dictionary_cache_entries "
                "WHERE cache_key = ? AND search_text LIKE ? ESCAPE '\\'",
                (cache_key, pattern),
            ).fetchone()
            total_matched = int(_row_value(count_row, "COUNT(*)", 0))
            rows = conn.execute(
                "SELECT entry_json FROM dictionary_cache_entries "
                "WHERE cache_key = ? AND search_text LIKE ? ESCAPE '\\' "
                "ORDER BY seq ASC LIMIT ?",
                (cache_key, pattern, limit_val),
            ).fetchall()
        else:
            total_matched = int(_row_value(meta_row, "entry_count", 1))
            rows = conn.execute(
                "SELECT entry_json FROM dictionary_cache_entries "
                "WHERE cache_key = ? ORDER BY seq ASC LIMIT ?",
                (cache_key, limit_val),
            ).fetchall()
    except sqlite3.OperationalError:
        return None

    shown = _decode_entries(rows)
    return {
        **summary,
        "query": query,
        "total_matched": total_matched,
        "truncated": max(0, total_matched - len(shown)),
        "entries": shown,
    }


def save_dictionary_cache(
    conn: sqlite3.Connection,
    cache_key: str,
    *,
    options: Mapping[str, Any],
    parsed: Mapping[str, Any],
    max_cached_keys: int = 3,
) -> None:
    """Store a dictionary result and evict the oldest cached keys."""
    init_dictionary_cache_schema(conn)
    entries = list(parsed.get("entries") or [])
    summary = {k: v for k, v in parsed.items() if k != "entries"}
    clean_opts = {
        k: (sorted(list(pair) for pair in v) if isinstance(v, (set, frozenset)) else v)
        for k, v in dict(options).items()
    }
    options_json = json.dumps(clean_opts, ensure_ascii=False, sort_keys=True)
    summary_json = json.dumps(summary, ensure_ascii=False)
    updated_at = datetime.now(timezone.utc).isoformat()

    conn.execute("BEGIN IMMEDIATE;")
    try:
        conn.execute(
            "DELETE FROM dictionary_cache_entries WHERE cache_key = ?", (cache_key,)
        )
        conn.execute(
            "DELETE FROM dictionary_cache_meta WHERE cache_key = ?", (cache_key,)
        )
        conn.execute(
            "INSERT INTO dictionary_cache_meta "
            "(cache_key, options_json, summary_json, entry_count, updated_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (cache_key, options_json, summary_json, len(entries), updated_at),
        )

        rows = []
        for seq, entry in enumerate(entries):
            parts = [
                str(entry.get("headword") or ""),
                str(entry.get("normalized_headword") or ""),
            ]
            parts.extend(str(v) for v in (entry.get("variants") or []))
            parts.append(str(entry.get("raw_text") or ""))
            search_text = fold_search_text(" ".join(parts))
            rows.append(
                (
                    cache_key,
                    seq,
                    str(entry.get("id") or entry.get("entry_id") or ""),
                    str(entry.get("headword") or ""),
                    str(entry.get("normalized_headword") or ""),
                    str(entry.get("page_id") or ""),
                    str(entry.get("line_id") or ""),
                    search_text,
                    json.dumps(entry, ensure_ascii=False),
                )
            )
        conn.executemany(
            "INSERT INTO dictionary_cache_entries "
            "(cache_key, seq, entry_id, headword, normalized_headword, page_id, "
            "line_id, search_text, entry_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )

        max_keep = max(1, int(max_cached_keys))
        key_rows = conn.execute(
            "SELECT cache_key FROM dictionary_cache_meta "
            "ORDER BY updated_at DESC, rowid DESC"
        ).fetchall()
        keys = [_row_value(row, "cache_key", 0) for row in key_rows]
        for stale_key in keys[max_keep:]:
            conn.execute(
                "DELETE FROM dictionary_cache_entries WHERE cache_key = ?",
                (stale_key,),
            )
            conn.execute(
                "DELETE FROM dictionary_cache_meta WHERE cache_key = ?",
                (stale_key,),
            )
        conn.execute("COMMIT;")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK;")
        raise


def invalidate_dictionary_cache(conn: sqlite3.Connection) -> None:
    """Remove all dictionary cache rows without disturbing an outer transaction."""
    for table in ("dictionary_cache_entries", "dictionary_cache_meta"):
        try:
            conn.execute(f"DELETE FROM {table}")
        except sqlite3.OperationalError:
            pass
