"""Local SQLite WAL + FTS5 cache index synchronized with PAGE XML files."""

from __future__ import annotations

from contextlib import contextmanager
import sqlite3
from pathlib import Path
from typing import Any, Iterator, Literal

from typolith.ir.models import Page
from typolith.storage.pagexml import read_page_xml
from typolith.storage.state_db import configure_sqlite_connection


class ProjectIndex:
    """Fast local SQLite WAL + FTS5 index rebuildable from canonical PAGE XML."""

    def __init__(self, db_path: Path, *, durable: bool = True) -> None:
        self.db_path = db_path
        self.durable = bool(durable)
        self.init_schema()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        configure_sqlite_connection(conn, durable=self.durable)
        return conn

    @contextmanager
    def _session(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self._session() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS pages (
                    id TEXT PRIMARY KEY,
                    page_index INTEGER NOT NULL,
                    image_filename TEXT NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    line_count INTEGER NOT NULL DEFAULT 0,
                    flagged_count INTEGER NOT NULL DEFAULT 0,
                    verified_count INTEGER NOT NULL DEFAULT 0,
                    xml_mtime REAL NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS lines (
                    page_id TEXT NOT NULL,
                    line_id TEXT NOT NULL,
                    page_index INTEGER NOT NULL,
                    reading_order INTEGER NOT NULL,
                    region_id TEXT NOT NULL,
                    text TEXT NOT NULL,
                    conf REAL,
                    status TEXT NOT NULL,
                    PRIMARY KEY (page_id, line_id),
                    FOREIGN KEY (page_id) REFERENCES pages(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_lines_status ON lines(status, page_index, reading_order);

                CREATE VIRTUAL TABLE IF NOT EXISTS lines_fts USING fts5(
                    page_id UNINDEXED,
                    line_id UNINDEXED,
                    text
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS lines_norm_fts USING fts5(
                    page_id UNINDEXED,
                    line_id UNINDEXED,
                    norm_text
                );
                """
            )

    def upsert_page(
        self,
        page: Page,
        xml_mtime: float = 0.0,
        *,
        script_profile: str = "cu-synodal",
        domain_profile: dict[str, Any] | None = None,
    ) -> None:
        from typolith.proofread.domain_profile import normalize_for_search

        all_lines = []
        seq = 0
        for reg in sorted(page.regions, key=lambda r: r.reading_order):
            for line in sorted(reg.lines, key=lambda ln: ln.reading_order):
                all_lines.append((reg.id, seq, line))
                seq += 1

        flagged_cnt = sum(1 for _, _, ln in all_lines if ln.status in ("low_conf", "disagree"))
        verified_cnt = sum(1 for _, _, ln in all_lines if ln.status == "verified")
        norm_prof = domain_profile if domain_profile is not None else script_profile
        from typolith.proofread.domain_profile import (
            find_matched_diplomatic_spans,
            normalize_for_search,
        )

        with self._session() as conn:
            conn.execute(
                """
                INSERT INTO pages (id, page_index, image_filename, width, height, status, line_count, flagged_count, verified_count, xml_mtime)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    page_index = excluded.page_index,
                    image_filename = excluded.image_filename,
                    width = excluded.width,
                    height = excluded.height,
                    status = excluded.status,
                    line_count = excluded.line_count,
                    flagged_count = excluded.flagged_count,
                    verified_count = excluded.verified_count,
                    xml_mtime = excluded.xml_mtime
                """,
                (
                    page.id,
                    page.index,
                    page.image_filename,
                    page.width,
                    page.height,
                    page.status,
                    len(all_lines),
                    flagged_cnt,
                    verified_cnt,
                    xml_mtime,
                ),
            )
            conn.execute("DELETE FROM lines WHERE page_id = ?", (page.id,))
            conn.execute("DELETE FROM lines_fts WHERE page_id = ?", (page.id,))
            conn.execute("DELETE FROM lines_norm_fts WHERE page_id = ?", (page.id,))
            if all_lines:
                conn.executemany(
                    """
                    INSERT INTO lines (page_id, line_id, page_index, reading_order, region_id, text, conf, status)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (page.id, ln.id, page.index, order, reg_id, ln.text, ln.conf, ln.status)
                        for reg_id, order, ln in all_lines
                    ],
                )
                conn.executemany(
                    "INSERT INTO lines_fts (page_id, line_id, text) VALUES (?, ?, ?)",
                    [(page.id, ln.id, ln.text) for _, _, ln in all_lines],
                )
                conn.executemany(
                    "INSERT INTO lines_norm_fts (page_id, line_id, norm_text) VALUES (?, ?, ?)",
                    [
                        (page.id, ln.id, normalize_for_search(ln.text, norm_prof))
                        for _, _, ln in all_lines
                    ],
                )

    def rebuild_from_xml(
        self,
        page_dir: Path,
        page_ids: list[str],
        *,
        script_profile: str = "cu-synodal",
        domain_profile: dict[str, Any] | None = None,
    ) -> dict[str, int]:
        """Drop cached tables and rebuild strictly from canonical PAGE XML files."""
        with self._session() as conn:
            conn.execute("DELETE FROM lines_fts")
            conn.execute("DELETE FROM lines_norm_fts")
            conn.execute("DELETE FROM lines")
            conn.execute("DELETE FROM pages")

        pages_indexed = 0
        lines_indexed = 0
        for idx, page_id in enumerate(page_ids):
            xml_path = page_dir / f"{page_id}.xml"
            if not xml_path.is_file():
                continue
            page = read_page_xml(xml_path, page_id=page_id, index=idx)
            self.upsert_page(
                page,
                xml_mtime=xml_path.stat().st_mtime,
                script_profile=script_profile,
                domain_profile=domain_profile,
            )
            pages_indexed += 1
            lines_indexed += sum(len(reg.lines) for reg in page.regions)
        return {"pages": pages_indexed, "lines": lines_indexed}

    def list_pages(self) -> list[dict[str, Any]]:
        with self._session() as conn:
            rows = conn.execute(
                """
                SELECT id, page_index, image_filename, width, height, status,
                       line_count, flagged_count, verified_count
                FROM pages
                ORDER BY page_index ASC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def get_stats(self) -> dict[str, int]:
        with self._session() as conn:
            p_row = conn.execute(
                """
                SELECT COUNT(*) AS pages,
                       COALESCE(SUM(line_count), 0) AS lines,
                       COALESCE(SUM(flagged_count), 0) AS flagged,
                       COALESCE(SUM(verified_count), 0) AS verified
                FROM pages
                """
            ).fetchone()
            disagree = conn.execute(
                "SELECT COUNT(*) FROM lines WHERE status = 'disagree'"
            ).fetchone()[0]
            low_conf = conn.execute(
                "SELECT COUNT(*) FROM lines WHERE status = 'low_conf'"
            ).fetchone()[0]
        return {
            "pages": int(p_row["pages"]),
            "lines": int(p_row["lines"]),
            "flagged": int(p_row["flagged"]),
            "verified": int(p_row["verified"]),
            "disagree": int(disagree),
            "low_conf": int(low_conf),
        }

    def search_lines(
        self,
        query: str = "",
        status: str | None = None,
        limit: int = 100,
        offset: int = 0,
        *,
        mode: Literal["diplomatic", "modern", "both"] = "diplomatic",
        script_profile: str = "cu-synodal",
        domain_profile: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        q = query.strip()
        if not q:
            sql = """
                SELECT page_id, line_id, page_index, reading_order, text, conf, status
                FROM lines
            """
            params: list[Any] = []
            if status:
                sql += " WHERE status = ?"
                params.append(status)
            sql += " ORDER BY page_index ASC, reading_order ASC LIMIT ? OFFSET ?"
            params.extend([limit, offset])
            with self._session() as conn:
                rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

        norm_prof = domain_profile if domain_profile is not None else script_profile
        from typolith.proofread.domain_profile import (
            find_matched_diplomatic_spans,
            normalize_for_search,
        )

        def _fts_expr(raw_text: str) -> str:
            tokens = [f'"{tok.replace(chr(34), "")}"' for tok in raw_text.split() if tok.strip()]
            return " ".join(tokens) if tokens else '""'

        def _query_raw(q_expr: str, max_rows: int, row_offset: int) -> list[dict[str, Any]]:
            sql = """
                SELECT l.page_id, l.line_id, l.page_index, l.reading_order, l.text, l.conf, l.status
                FROM lines_fts f
                JOIN lines l ON l.page_id = f.page_id AND l.line_id = f.line_id
                WHERE lines_fts MATCH ?
            """
            q_params: list[Any] = [q_expr]
            if status:
                sql += " AND l.status = ?"
                q_params.append(status)
            sql += " ORDER BY l.page_index ASC, l.reading_order ASC LIMIT ? OFFSET ?"
            q_params.extend([max_rows, row_offset])
            with self._session() as conn:
                return [dict(r) for r in conn.execute(sql, q_params).fetchall()]

        def _query_norm(norm_text: str, max_rows: int, row_offset: int) -> list[dict[str, Any]]:
            if not norm_text:
                return []
            sql = """
                SELECT l.page_id, l.line_id, l.page_index, l.reading_order, l.text, l.conf, l.status
                FROM lines_norm_fts f
                JOIN lines l ON l.page_id = f.page_id AND l.line_id = f.line_id
                WHERE lines_norm_fts MATCH ?
            """
            q_params: list[Any] = [_fts_expr(norm_text)]
            if status:
                sql += " AND l.status = ?"
                q_params.append(status)
            sql += " ORDER BY l.page_index ASC, l.reading_order ASC LIMIT ? OFFSET ?"
            q_params.extend([max_rows, row_offset])
            with self._session() as conn:
                return [dict(r) for r in conn.execute(sql, q_params).fetchall()]

        if mode == "diplomatic":
            return _query_raw(_fts_expr(q), limit, offset)

        norm_q = normalize_for_search(q, norm_prof)
        if mode == "modern":
            items = _query_norm(norm_q, limit, offset)
            for item in items:
                item["match_layer"] = "modern"
                item["matched_spans"] = find_matched_diplomatic_spans(item["text"], q, norm_prof)
            return items

        # mode == "both": combine exact diplomatic hits and modern normalized hits cleanly
        cap = max(limit + offset, 200)
        raw_hits = _query_raw(_fts_expr(q), cap, 0)
        norm_hits = _query_norm(norm_q, cap, 0)
        merged: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for item in raw_hits:
            key = (str(item["page_id"]), str(item["line_id"]))
            if key in seen:
                continue
            seen.add(key)
            item["match_layer"] = "diplomatic"
            item["matched_spans"] = find_matched_diplomatic_spans(item["text"], q, norm_prof)
            merged.append(item)
        for item in norm_hits:
            key = (str(item["page_id"]), str(item["line_id"]))
            if key in seen:
                continue
            seen.add(key)
            item["match_layer"] = "modern"
            item["matched_spans"] = find_matched_diplomatic_spans(item["text"], q, norm_prof)
            merged.append(item)
        merged.sort(key=lambda r: (int(r["page_index"]), int(r["reading_order"])))
        return merged[offset : offset + limit]

    def next_flagged_line(
        self,
        after_page_id: str | None = None,
        after_line_id: str | None = None,
        sort: str = "order",
    ) -> dict[str, Any] | None:
        """Return next line with status low_conf or disagree (in reading order or worst-first)."""
        with self._session() as conn:
            if sort == "worst":
                rows = conn.execute(
                    """
                    SELECT page_id, line_id, page_index, reading_order, text, conf, status
                    FROM lines
                    WHERE status IN ('low_conf', 'disagree')
                    ORDER BY CASE WHEN status = 'disagree' THEN 0 ELSE 1 END ASC,
                             COALESCE(conf, 0.0) ASC,
                             page_index ASC,
                             reading_order ASC
                    """
                ).fetchall()
                if not rows:
                    return None
                if after_page_id and after_line_id:
                    for idx, row in enumerate(rows):
                        if row["page_id"] == after_page_id and row["line_id"] == after_line_id:
                            return dict(rows[(idx + 1) % len(rows)])
                return dict(rows[0])

            cursor_pos: tuple[int, int] | None = None
            if after_page_id and after_line_id:
                row = conn.execute(
                    "SELECT page_index, reading_order FROM lines WHERE page_id = ? AND line_id = ?",
                    (after_page_id, after_line_id),
                ).fetchone()
                if row:
                    cursor_pos = (int(row["page_index"]), int(row["reading_order"]))
            elif after_page_id:
                row = conn.execute(
                    "SELECT page_index FROM pages WHERE id = ?",
                    (after_page_id,),
                ).fetchone()
                if row:
                    cursor_pos = (int(row["page_index"]), -1)

            if cursor_pos is not None:
                nxt = conn.execute(
                    """
                    SELECT page_id, line_id, page_index, reading_order, text, conf, status
                    FROM lines
                    WHERE status IN ('low_conf', 'disagree')
                      AND (page_index > ? OR (page_index = ? AND reading_order > ?))
                    ORDER BY page_index ASC, reading_order ASC
                    LIMIT 1
                    """,
                    (cursor_pos[0], cursor_pos[0], cursor_pos[1]),
                ).fetchone()
                if nxt:
                    return dict(nxt)

            first = conn.execute(
                """
                SELECT page_id, line_id, page_index, reading_order, text, conf, status
                FROM lines
                WHERE status IN ('low_conf', 'disagree')
                ORDER BY page_index ASC, reading_order ASC
                LIMIT 1
                """
            ).fetchone()
            return dict(first) if first else None
