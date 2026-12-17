"""Structured dictionary exporters (JSON and SQLite FTS5) for Typolith."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from typolith.proofread.dictionary import parse_project_dictionary
from typolith.proofread.dictionary_xrefs import build_xref_lookup, resolve_dictionary_xrefs

if TYPE_CHECKING:
    from typolith.storage.project import TypolithProject


def export_dictionary_json(
    project: TypolithProject,
    out_path: Path,
    page_ids: list[str] | None = None,
    *,
    alphabet_profile: str | None = None,
    dehyphenate: bool = True,
    layout_mode: str | None = None,
    exclude_apparatus: bool | None = None,
) -> dict[str, int]:
    """Export parsed dictionary entries as structured UTF-8 JSON."""
    targets = page_ids if page_ids is not None else list(project.manifest.pages)
    if not targets:
        raise ValueError("No pages to export")

    parsed = parse_project_dictionary(
        project,
        page_ids=targets,
        alphabet_profile=alphabet_profile,
        dehyphenate=dehyphenate,
        layout_mode=layout_mode,
        exclude_apparatus=exclude_apparatus,
    )
    entries = parsed["entries"]
    xref_graph = resolve_dictionary_xrefs(entries)
    xref_lookup = build_xref_lookup(xref_graph)
    xref_summary = xref_graph["summary"]
    senses_count = sum(len(e["senses"]) for e in entries)
    citations_count = sum(len(s["citations"]) for e in entries for s in e["senses"])
    cross_refs_count = sum(len(e["cross_refs"]) for e in entries)

    exported_entries: list[dict[str, Any]] = []
    for e in entries:
        entry_id = str(e["id"])
        enriched_xrefs: list[dict[str, Any]] = []
        for xr in e["cross_refs"]:
            marker = str(xr.get("marker") or "").strip()
            target = str(xr.get("target") or "").strip()
            info = xref_lookup.get((entry_id, marker, target))
            enriched_xrefs.append(
                {
                    **xr,
                    "target_entry_id": info["target_entry_id"] if info else None,
                    "match_kind": info["match_kind"] if info else None,
                }
            )
        exported_entries.append({**e, "cross_refs": enriched_xrefs})

    payload: dict[str, Any] = {
        "format": "typolith-dictionary-json",
        "version": 1,
        "project_name": project.manifest.name,
        "script_profile": project.manifest.script_profile,
        "alphabet_profile": parsed["alphabet_profile"],
        "dehyphenated": dehyphenate,
        "pages_count": parsed["pages_scanned"],
        "summary": {
            "total_entries": parsed["total_entries"],
            "with_variants": parsed["with_variants"],
            "with_grammar_labels": parsed["with_grammar_labels"],
            "with_multiple_senses": parsed["with_multiple_senses"],
            "with_citations": parsed["with_citations"],
            "with_cross_refs": parsed["with_cross_refs"],
            "cross_ref_only_count": parsed["cross_ref_only_count"],
            "senses_count": senses_count,
            "citations_count": citations_count,
            "cross_refs_count": cross_refs_count,
            "resolved_cross_refs": int(xref_summary["resolved_count"]),
            "broken_cross_refs": int(xref_summary["broken_count"]),
        },
        "entries": exported_entries,
    }

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    with tempfile.NamedTemporaryFile(
        dir=out.parent, prefix=f".{out.name}.", suffix=".tmp", delete=False
    ) as tf:
        tmp_path = Path(tf.name)
    try:
        tmp_path.write_bytes(raw_bytes)
        os.replace(tmp_path, out)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return {
        "pages": parsed["pages_scanned"],
        "entries": parsed["total_entries"],
        "senses": senses_count,
        "citations": citations_count,
        "cross_refs": cross_refs_count,
        "resolved_cross_refs": int(xref_summary["resolved_count"]),
        "broken_cross_refs": int(xref_summary["broken_count"]),
    }


def export_dictionary_sqlite(
    project: TypolithProject,
    out_path: Path,
    page_ids: list[str] | None = None,
    *,
    alphabet_profile: str | None = None,
    dehyphenate: bool = True,
    layout_mode: str | None = None,
    exclude_apparatus: bool | None = None,
) -> dict[str, int]:
    """Export parsed dictionary entries into an indexed SQLite + FTS5 database."""
    targets = page_ids if page_ids is not None else list(project.manifest.pages)
    if not targets:
        raise ValueError("No pages to export")

    parsed = parse_project_dictionary(
        project,
        page_ids=targets,
        alphabet_profile=alphabet_profile,
        dehyphenate=dehyphenate,
        layout_mode=layout_mode,
        exclude_apparatus=exclude_apparatus,
    )
    entries = parsed["entries"]
    xref_graph = resolve_dictionary_xrefs(entries)
    xref_lookup = build_xref_lookup(xref_graph)
    xref_summary = xref_graph["summary"]
    senses_count = 0
    citations_count = 0
    cross_refs_count = 0

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=out.parent, prefix=f".{out.name}.", suffix=".sqlite.tmp", delete=False
    ) as tf:
        tmp_path = Path(tf.name)

    try:
        conn = sqlite3.connect(tmp_path)
        try:
            conn.executescript(
                """
                PRAGMA journal_mode = OFF;
                PRAGMA synchronous = NORMAL;

                CREATE TABLE meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE entries (
                    id TEXT PRIMARY KEY,
                    seq INTEGER NOT NULL,
                    headword TEXT NOT NULL,
                    normalized_headword TEXT NOT NULL,
                    variants_json TEXT NOT NULL,
                    grammar_labels_json TEXT NOT NULL,
                    is_cross_ref_only INTEGER NOT NULL,
                    page_id TEXT NOT NULL,
                    end_page_id TEXT NOT NULL,
                    region_id TEXT NOT NULL,
                    line_id TEXT NOT NULL,
                    raw_text TEXT NOT NULL
                );
                CREATE INDEX idx_entries_norm_hw ON entries (normalized_headword);
                CREATE INDEX idx_entries_page ON entries (page_id);

                CREATE TABLE senses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    entry_id TEXT NOT NULL,
                    sense_index TEXT NOT NULL,
                    definition TEXT NOT NULL,
                    raw_text TEXT NOT NULL
                );
                CREATE INDEX idx_senses_entry ON senses (entry_id);

                CREATE TABLE citations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    entry_id TEXT NOT NULL,
                    sense_index TEXT NOT NULL,
                    quote TEXT NOT NULL,
                    source TEXT
                );
                CREATE INDEX idx_citations_entry ON citations (entry_id);

                CREATE TABLE cross_refs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    entry_id TEXT NOT NULL,
                    marker TEXT NOT NULL,
                    target TEXT NOT NULL,
                    target_entry_id TEXT,
                    match_kind TEXT
                );
                CREATE INDEX idx_cross_refs_entry ON cross_refs (entry_id);
                CREATE INDEX idx_cross_refs_target ON cross_refs (target_entry_id);

                CREATE VIRTUAL TABLE entries_fts USING fts5 (
                    entry_id UNINDEXED,
                    headword,
                    normalized_headword,
                    variants,
                    definitions,
                    citations,
                    raw_text
                );
                """
            )

            meta_rows = [
                ("format", "typolith-dictionary-sqlite"),
                ("version", "1"),
                ("project_name", project.manifest.name),
                ("script_profile", project.manifest.script_profile),
                ("alphabet_profile", str(parsed["alphabet_profile"])),
                ("dehyphenated", "1" if dehyphenate else "0"),
                ("pages_count", str(parsed["pages_scanned"])),
                ("total_entries", str(parsed["total_entries"])),
                ("resolved_cross_refs", str(xref_summary["resolved_count"])),
                ("broken_cross_refs", str(xref_summary["broken_count"])),
            ]
            conn.executemany("INSERT INTO meta (key, value) VALUES (?, ?)", meta_rows)

            for e in entries:
                conn.execute(
                    """
                    INSERT INTO entries (
                        id, seq, headword, normalized_headword,
                        variants_json, grammar_labels_json, is_cross_ref_only,
                        page_id, end_page_id, region_id, line_id, raw_text
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        e["id"],
                        int(e["seq"]),
                        e["headword"],
                        e["normalized_headword"],
                        json.dumps(e["variants"], ensure_ascii=False),
                        json.dumps(e["grammar_labels"], ensure_ascii=False),
                        1 if e["is_cross_ref_only"] else 0,
                        e["page_id"],
                        e["end_page_id"],
                        e["region_id"],
                        e["line_id"],
                        e["raw_text"],
                    ),
                )

                sense_defs: list[str] = []
                cit_texts: list[str] = []
                for s in e["senses"]:
                    senses_count += 1
                    sense_defs.append(str(s["definition"]))
                    conn.execute(
                        "INSERT INTO senses (entry_id, sense_index, definition, raw_text) VALUES (?, ?, ?, ?)",
                        (e["id"], str(s["index"]), str(s["definition"]), str(s["raw_text"])),
                    )
                    for c in s["citations"]:
                        citations_count += 1
                        if c.get("quote"):
                            cit_texts.append(str(c["quote"]))
                        if c.get("source"):
                            cit_texts.append(str(c["source"]))
                        conn.execute(
                            "INSERT INTO citations (entry_id, sense_index, quote, source) VALUES (?, ?, ?, ?)",
                            (e["id"], str(s["index"]), str(c.get("quote") or ""), c.get("source")),
                        )

                for xr in e["cross_refs"]:
                    cross_refs_count += 1
                    marker_val = str(xr["marker"])
                    target_val = str(xr["target"])
                    info = xref_lookup.get((str(e["id"]), marker_val.strip(), target_val.strip()))
                    conn.execute(
                        "INSERT INTO cross_refs (entry_id, marker, target, target_entry_id, match_kind) VALUES (?, ?, ?, ?, ?)",
                        (
                            e["id"],
                            marker_val,
                            target_val,
                            info["target_entry_id"] if info else None,
                            info["match_kind"] if info else None,
                        ),
                    )

                conn.execute(
                    """
                    INSERT INTO entries_fts (
                        entry_id, headword, normalized_headword,
                        variants, definitions, citations, raw_text
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        e["id"],
                        e["headword"],
                        e["normalized_headword"],
                        " ".join(e["variants"]),
                        " ".join(sense_defs),
                        " ".join(cit_texts),
                        e["raw_text"],
                    ),
                )
            conn.commit()
        finally:
            conn.close()
        os.replace(tmp_path, out)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return {
        "pages": parsed["pages_scanned"],
        "entries": parsed["total_entries"],
        "senses": senses_count,
        "citations": citations_count,
        "cross_refs": cross_refs_count,
        "resolved_cross_refs": int(xref_summary["resolved_count"]),
        "broken_cross_refs": int(xref_summary["broken_count"]),
    }
