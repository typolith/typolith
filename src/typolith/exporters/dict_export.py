"""Structured dictionary exporters (JSON and SQLite FTS5) for Typolith."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from typolith.proofread.dictionary import parse_project_dictionary
from typolith.proofread.dictionary_evidence import (
    build_canonical_id,
    build_pages_metadata,
    enrich_entries_with_evidence,
    parse_citation_sigil,
)
from typolith.proofread.dictionary_xrefs import build_xref_lookup, resolve_dictionary_xrefs

if TYPE_CHECKING:
    from typolith.storage.project import TypolithProject


def _collect_pages(project: TypolithProject, targets: list[str]) -> list[Any]:
    pages: list[Any] = []
    getter = getattr(project, "get_page", None)
    if callable(getter):
        for pid in targets:
            try:
                pages.append(getter(pid))
            except Exception:
                continue
    return pages


def _build_export_payload(
    project: TypolithProject,
    targets: list[str],
    *,
    alphabet_profile: str | None = None,
    dehyphenate: bool = True,
    layout_mode: str | None = None,
    exclude_apparatus: bool | None = None,
    include_polygons: bool = False,
    dict_id: str | None = None,
    volume: str | None = None,
    source_url_template: str | None = None,
    source_iiif_url_template: str | None = None,
    sigla_map: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    parsed = parse_project_dictionary(
        project,
        page_ids=targets,
        alphabet_profile=alphabet_profile,
        dehyphenate=dehyphenate,
        layout_mode=layout_mode,
        exclude_apparatus=exclude_apparatus,
    )
    entries = parsed["entries"]
    pages = _collect_pages(project, targets)
    pages_meta = build_pages_metadata(
        pages,
        source_url_template=source_url_template,
        source_iiif_url_template=source_iiif_url_template,
    )
    enriched = enrich_entries_with_evidence(
        entries,
        pages,
        dict_id=dict_id,
        volume=volume,
        include_polygons=include_polygons,
        sigla_map=sigla_map,
    )
    xref_graph = resolve_dictionary_xrefs(enriched)
    xref_lookup = build_xref_lookup(xref_graph)
    xref_summary = xref_graph["summary"]

    exported_entries: list[dict[str, Any]] = []
    for e in enriched:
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

    senses_count = sum(len(e["senses"]) for e in exported_entries)
    citations_count = sum(
        len(s["citations"]) for e in exported_entries for s in e["senses"]
    )
    cross_refs_count = sum(len(e["cross_refs"]) for e in exported_entries)
    parallels_count = sum(len(e.get("parallels") or []) for e in exported_entries)

    return {
        "format": "typolith-dictionary-json",
        "version": 2,
        "project_name": project.manifest.name,
        "script_profile": project.manifest.script_profile,
        "dict_id": dict_id,
        "volume": str(volume) if volume is not None else None,
        "alphabet_profile": parsed["alphabet_profile"],
        "dehyphenated": dehyphenate,
        "pages_count": parsed["pages_scanned"],
        "pages": pages_meta,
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
            "parallels_count": parallels_count,
            "resolved_cross_refs": int(xref_summary["resolved_count"]),
            "broken_cross_refs": int(xref_summary["broken_count"]),
        },
        "entries": exported_entries,
    }


def export_dictionary_json(
    project: TypolithProject,
    out_path: Path,
    page_ids: list[str] | None = None,
    *,
    alphabet_profile: str | None = None,
    dehyphenate: bool = True,
    layout_mode: str | None = None,
    exclude_apparatus: bool | None = None,
    include_polygons: bool = False,
    dict_id: str | None = None,
    volume: str | None = None,
    source_url_template: str | None = None,
    source_iiif_url_template: str | None = None,
    sigla_map: Mapping[str, Any] | None = None,
) -> dict[str, int]:
    """Export parsed dictionary entries as structured UTF-8 JSON."""
    targets = page_ids if page_ids is not None else list(project.manifest.pages)
    if not targets:
        raise ValueError("No pages to export")

    payload = _build_export_payload(
        project,
        targets,
        alphabet_profile=alphabet_profile,
        dehyphenate=dehyphenate,
        layout_mode=layout_mode,
        exclude_apparatus=exclude_apparatus,
        include_polygons=include_polygons,
        dict_id=dict_id,
        volume=volume,
        source_url_template=source_url_template,
        source_iiif_url_template=source_iiif_url_template,
        sigla_map=sigla_map,
    )
    summary = payload["summary"]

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
        "pages": payload["pages_count"],
        "entries": summary["total_entries"],
        "senses": summary["senses_count"],
        "citations": summary["citations_count"],
        "cross_refs": summary["cross_refs_count"],
        "resolved_cross_refs": summary["resolved_cross_refs"],
        "broken_cross_refs": summary["broken_cross_refs"],
    }


_SQLITE_SCHEMA = """
PRAGMA journal_mode = OFF;
PRAGMA synchronous = NORMAL;

CREATE TABLE meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE pages (
    page_id TEXT PRIMARY KEY,
    page_index INTEGER,
    image_filename TEXT,
    width INTEGER,
    height INTEGER,
    source_url TEXT,
    source_iiif_url TEXT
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
    raw_text TEXT NOT NULL,
    canonical_id TEXT,
    volume TEXT
);
CREATE INDEX idx_entries_norm_hw ON entries (normalized_headword);
CREATE INDEX idx_entries_page ON entries (page_id);
CREATE INDEX idx_entries_canonical ON entries (canonical_id);

CREATE TABLE entry_boxes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entry_id TEXT NOT NULL,
    page_id TEXT NOT NULL,
    region_id TEXT NOT NULL,
    bbox_px_json TEXT NOT NULL,
    bbox_norm_json TEXT NOT NULL
);
CREATE INDEX idx_entry_boxes_entry ON entry_boxes (entry_id);

CREATE TABLE entry_lines (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entry_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    page_id TEXT NOT NULL,
    region_id TEXT NOT NULL,
    line_id TEXT NOT NULL,
    bbox_px_json TEXT,
    bbox_norm_json TEXT,
    conf REAL,
    status TEXT,
    polygon_json TEXT,
    baseline_json TEXT
);
CREATE INDEX idx_entry_lines_entry ON entry_lines (entry_id);

CREATE TABLE parallels (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entry_id TEXT NOT NULL,
    lang TEXT NOT NULL,
    text TEXT NOT NULL
);
CREATE INDEX idx_parallels_entry ON parallels (entry_id);
CREATE INDEX idx_parallels_lang ON parallels (lang);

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
    source TEXT,
    sigil_raw TEXT,
    sigil_key TEXT,
    locus TEXT,
    sigil_resolved TEXT
);
CREATE INDEX idx_citations_entry ON citations (entry_id);
CREATE INDEX idx_citations_sigil ON citations (sigil_key);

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


def _write_dictionary_sqlite(
    payload: dict[str, Any], out_path: Path
) -> dict[str, int]:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    entries = payload.get("entries") or []
    pages = payload.get("pages") or []
    summary = payload.get("summary") or {}

    senses_count = 0
    citations_count = 0
    cross_refs_count = 0
    parallels_count = 0

    with tempfile.NamedTemporaryFile(
        dir=out.parent, prefix=f".{out.name}.", suffix=".sqlite.tmp", delete=False
    ) as tf:
        tmp_path = Path(tf.name)

    try:
        conn = sqlite3.connect(tmp_path)
        try:
            conn.executescript(_SQLITE_SCHEMA)

            meta_rows = [
                ("format", "typolith-dictionary-sqlite"),
                ("version", "2"),
                ("project_name", str(payload.get("project_name") or "")),
                ("script_profile", str(payload.get("script_profile") or "")),
                ("dict_id", str(payload.get("dict_id") or "")),
                ("volume", str(payload.get("volume") or "")),
                ("alphabet_profile", str(payload.get("alphabet_profile") or "")),
                ("dehyphenated", "1" if payload.get("dehyphenated") else "0"),
                ("pages_count", str(payload.get("pages_count") or len(pages))),
                ("total_entries", str(len(entries))),
                ("resolved_cross_refs", str(summary.get("resolved_cross_refs", 0))),
                ("broken_cross_refs", str(summary.get("broken_cross_refs", 0))),
            ]
            conn.executemany("INSERT INTO meta (key, value) VALUES (?, ?)", meta_rows)

            for p in pages:
                conn.execute(
                    "INSERT OR REPLACE INTO pages (page_id, page_index, image_filename, width, height, source_url, source_iiif_url) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        p.get("page_id"),
                        int(p.get("index") or 0),
                        p.get("image_filename"),
                        int(p.get("width") or 0),
                        int(p.get("height") or 0),
                        p.get("source_url"),
                        p.get("source_iiif_url"),
                    ),
                )

            for e in entries:
                eid = str(e["id"])
                conn.execute(
                    "INSERT OR REPLACE INTO entries (id, seq, headword, normalized_headword, variants_json, grammar_labels_json, is_cross_ref_only, page_id, end_page_id, region_id, line_id, raw_text, canonical_id, volume) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        eid,
                        int(e.get("seq") or 0),
                        str(e.get("headword") or ""),
                        str(e.get("normalized_headword") or ""),
                        json.dumps(e.get("variants") or [], ensure_ascii=False),
                        json.dumps(e.get("grammar_labels") or [], ensure_ascii=False),
                        1 if e.get("is_cross_ref_only") else 0,
                        str(e.get("page_id") or ""),
                        str(e.get("end_page_id") or e.get("page_id") or ""),
                        str(e.get("region_id") or ""),
                        str(e.get("line_id") or ""),
                        str(e.get("raw_text") or ""),
                        e.get("canonical_id"),
                        e.get("volume"),
                    ),
                )

                sense_defs: list[str] = []
                cit_texts: list[str] = []
                for s in e.get("senses") or []:
                    senses_count += 1
                    sense_defs.append(str(s.get("definition") or ""))
                    conn.execute(
                        "INSERT INTO senses (entry_id, sense_index, definition, raw_text) VALUES (?, ?, ?, ?)",
                        (
                            eid,
                            str(s.get("index") or ""),
                            str(s.get("definition") or ""),
                            str(s.get("raw_text") or ""),
                        ),
                    )
                    for c in s.get("citations") or []:
                        citations_count += 1
                        if c.get("quote"):
                            cit_texts.append(str(c["quote"]))
                        if c.get("source"):
                            cit_texts.append(str(c["source"]))
                        conn.execute(
                            "INSERT INTO citations (entry_id, sense_index, quote, source, sigil_raw, sigil_key, locus, sigil_resolved) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                            (
                                eid,
                                str(s.get("index") or ""),
                                str(c.get("quote") or ""),
                                c.get("source"),
                                c.get("sigil_raw"),
                                c.get("sigil_key"),
                                c.get("locus"),
                                c.get("sigil_resolved"),
                            ),
                        )

                for xr in e.get("cross_refs") or []:
                    cross_refs_count += 1
                    conn.execute(
                        "INSERT INTO cross_refs (entry_id, marker, target, target_entry_id, match_kind) VALUES (?, ?, ?, ?, ?)",
                        (
                            eid,
                            str(xr.get("marker") or ""),
                            str(xr.get("target") or ""),
                            xr.get("target_entry_id"),
                            xr.get("match_kind"),
                        ),
                    )

                for b in e.get("entry_boxes") or []:
                    conn.execute(
                        "INSERT INTO entry_boxes (entry_id, page_id, region_id, bbox_px_json, bbox_norm_json) VALUES (?, ?, ?, ?, ?)",
                        (
                            eid,
                            str(b.get("page_id") or ""),
                            str(b.get("region_id") or ""),
                            json.dumps(b.get("bbox_px"), ensure_ascii=False),
                            json.dumps(b.get("bbox_norm"), ensure_ascii=False),
                        ),
                    )

                for seq_idx, ln in enumerate(e.get("entry_lines") or [], 1):
                    conn.execute(
                        "INSERT INTO entry_lines (entry_id, seq, page_id, region_id, line_id, bbox_px_json, bbox_norm_json, conf, status, polygon_json, baseline_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            eid,
                            seq_idx,
                            str(ln.get("page_id") or ""),
                            str(ln.get("region_id") or ""),
                            str(ln.get("line_id") or ""),
                            json.dumps(ln.get("bbox_px"), ensure_ascii=False),
                            json.dumps(ln.get("bbox_norm"), ensure_ascii=False),
                            ln.get("conf"),
                            ln.get("status"),
                            json.dumps(ln["polygon"], ensure_ascii=False) if "polygon" in ln else None,
                            json.dumps(ln["baseline"], ensure_ascii=False) if "baseline" in ln else None,
                        ),
                    )

                for par in e.get("parallels") or []:
                    parallels_count += 1
                    conn.execute(
                        "INSERT INTO parallels (entry_id, lang, text) VALUES (?, ?, ?)",
                        (eid, str(par.get("lang") or ""), str(par.get("text") or "")),
                    )

                conn.execute(
                    "INSERT INTO entries_fts (entry_id, headword, normalized_headword, variants, definitions, citations, raw_text) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        eid,
                        str(e.get("headword") or ""),
                        str(e.get("normalized_headword") or ""),
                        " ".join(e.get("variants") or []),
                        " ".join(sense_defs),
                        " ".join(cit_texts),
                        str(e.get("raw_text") or ""),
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
        "pages": int(payload.get("pages_count") or len(pages)),
        "entries": len(entries),
        "senses": senses_count,
        "citations": citations_count,
        "cross_refs": cross_refs_count,
        "resolved_cross_refs": int(summary.get("resolved_cross_refs", 0)),
        "broken_cross_refs": int(summary.get("broken_cross_refs", 0)),
        "parallels": parallels_count,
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
    include_polygons: bool = False,
    dict_id: str | None = None,
    volume: str | None = None,
    source_url_template: str | None = None,
    source_iiif_url_template: str | None = None,
    sigla_map: Mapping[str, Any] | None = None,
) -> dict[str, int]:
    """Export parsed dictionary entries into an indexed SQLite + FTS5 database."""
    targets = page_ids if page_ids is not None else list(project.manifest.pages)
    if not targets:
        raise ValueError("No pages to export")

    payload = _build_export_payload(
        project,
        targets,
        alphabet_profile=alphabet_profile,
        dehyphenate=dehyphenate,
        layout_mode=layout_mode,
        exclude_apparatus=exclude_apparatus,
        include_polygons=include_polygons,
        dict_id=dict_id,
        volume=volume,
        source_url_template=source_url_template,
        source_iiif_url_template=source_iiif_url_template,
        sigla_map=sigla_map,
    )
    return _write_dictionary_sqlite(payload, Path(out_path))


def _unique_page_id(used: set[str], base: str) -> str:
    if base not in used:
        return base
    i = 2
    while f"{base}_{i}" in used:
        i += 1
    return f"{base}_{i}"


def _remap_entry_pages(
    entry: dict[str, Any], pid_map: Mapping[str, str]
) -> dict[str, Any]:
    item = dict(entry)

    def rp(pid: Any) -> Any:
        if isinstance(pid, str) and pid in pid_map:
            return pid_map[pid]
        return pid

    item["page_id"] = rp(entry.get("page_id"))
    item["end_page_id"] = rp(entry.get("end_page_id"))
    if isinstance(entry.get("page_ids"), list):
        item["page_ids"] = [rp(x) for x in entry["page_ids"]]
    for field in ("line_ids", "lines", "entry_boxes", "entry_lines"):
        seq = entry.get(field)
        if isinstance(seq, list):
            new_seq = []
            for obj in seq:
                if isinstance(obj, Mapping) and "page_id" in obj:
                    obj2 = dict(obj)
                    obj2["page_id"] = rp(obj.get("page_id"))
                    new_seq.append(obj2)
                else:
                    new_seq.append(obj)
            item[field] = new_seq
    return item


def export_merged_dictionary(
    input_paths: Sequence[Path | str],
    *,
    out_json: Path | None = None,
    out_sqlite: Path | None = None,
    dict_id: str | None = None,
    sigla_map: Mapping[str, Any] | None = None,
) -> dict[str, int]:
    """Merge several exported dictionary JSON files into one v2 dataset."""
    payloads = [json.loads(Path(p).read_text("utf-8")) for p in input_paths]
    used_pages: set[str] = set()
    used_entry_ids: set[str] = set()
    merged_pages: dict[str, dict[str, Any]] = {}
    merged_entries: list[dict[str, Any]] = []

    for idx, payload in enumerate(payloads):
        vol_token = str(payload.get("volume") or payload.get("dict_id") or "").strip()
        if not vol_token:
            vol_token = str(idx + 1)

        pid_map: dict[str, str] = {}
        for pg in payload.get("pages") or []:
            if not isinstance(pg, Mapping):
                continue
            orig = str(pg.get("page_id"))
            if orig in used_pages:
                new_pid = _unique_page_id(used_pages, f"v{vol_token}__{orig}")
            else:
                new_pid = orig
            used_pages.add(new_pid)
            pid_map[orig] = new_pid
            pg2 = dict(pg)
            pg2["page_id"] = new_pid
            merged_pages[new_pid] = pg2

        for e in payload.get("entries") or []:
            if not isinstance(e, Mapping):
                continue
            item = _remap_entry_pages(dict(e), pid_map)
            eid = str(item.get("id") or "")
            if not eid or eid in used_entry_ids:
                base = f"{vol_token}__{eid}" if eid else f"{vol_token}__entry"
                eid = base
                k = 2
                while eid in used_entry_ids:
                    eid = f"{base}_{k}"
                    k += 1
                item["id"] = eid
            used_entry_ids.add(eid)
            if dict_id is not None:
                item["canonical_id"] = build_canonical_id(
                    eid, dict_id=dict_id, volume=item.get("volume")
                )
            elif not item.get("canonical_id"):
                item["canonical_id"] = build_canonical_id(
                    eid, dict_id=None, volume=item.get("volume")
                )
            if sigla_map:
                senses = []
                for s in item.get("senses") or []:
                    s_copy = dict(s)
                    cits = []
                    for c in s.get("citations") or []:
                        c_copy = dict(c)
                        source = c_copy.get("source") or c_copy.get("sigil_raw")
                        parsed_sig = parse_citation_sigil(source, sigla_map)
                        if c_copy.get("sigil_raw") is not None:
                            parsed_sig["sigil_raw"] = c_copy.get("sigil_raw")
                        if c_copy.get("sigil_key") is not None:
                            parsed_sig["sigil_key"] = c_copy.get("sigil_key")
                        if c_copy.get("locus") is not None:
                            parsed_sig["locus"] = c_copy.get("locus")
                        c_copy.update(parsed_sig)
                        cits.append(c_copy)
                    s_copy["citations"] = cits
                    senses.append(s_copy)
                item["senses"] = senses
            merged_entries.append(item)

    for seq_index, e in enumerate(merged_entries, 1):
        e["seq"] = seq_index

    xref_graph = resolve_dictionary_xrefs(merged_entries)
    xref_lookup = build_xref_lookup(xref_graph)
    xref_summary = xref_graph["summary"]

    exported_entries: list[dict[str, Any]] = []
    for e in merged_entries:
        entry_id = str(e["id"])
        enriched_xrefs: list[dict[str, Any]] = []
        for xr in e.get("cross_refs") or []:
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

    senses_count = sum(len(e.get("senses") or []) for e in exported_entries)
    citations_count = sum(
        len(s.get("citations") or [])
        for e in exported_entries
        for s in e.get("senses") or []
    )
    cross_refs_count = sum(len(e.get("cross_refs") or []) for e in exported_entries)
    parallels_count = sum(len(e.get("parallels") or []) for e in exported_entries)
    with_variants = sum(1 for e in exported_entries if e.get("variants"))
    with_grammar_labels = sum(1 for e in exported_entries if e.get("grammar_labels"))
    with_multiple_senses = sum(
        1 for e in exported_entries if len(e.get("senses") or []) > 1
    )
    with_citations = sum(
        1
        for e in exported_entries
        if any(s.get("citations") for s in e.get("senses") or [])
    )
    with_cross_refs = sum(1 for e in exported_entries if e.get("cross_refs"))
    cross_ref_only_count = sum(
        1 for e in exported_entries if e.get("is_cross_ref_only")
    )

    payload: dict[str, Any] = {
        "format": "typolith-dictionary-json",
        "version": 2,
        "project_name": payloads[0].get("project_name", "") if payloads else "",
        "script_profile": payloads[0].get("script_profile", "") if payloads else "",
        "dict_id": dict_id,
        "volume": None,
        "alphabet_profile": payloads[0].get("alphabet_profile") if payloads else None,
        "dehyphenated": payloads[0].get("dehyphenated", True) if payloads else True,
        "pages_count": len(merged_pages),
        "pages": list(merged_pages.values()),
        "summary": {
            "total_entries": len(exported_entries),
            "with_variants": with_variants,
            "with_grammar_labels": with_grammar_labels,
            "with_multiple_senses": with_multiple_senses,
            "with_citations": with_citations,
            "with_cross_refs": with_cross_refs,
            "cross_ref_only_count": cross_ref_only_count,
            "senses_count": senses_count,
            "citations_count": citations_count,
            "cross_refs_count": cross_refs_count,
            "parallels_count": parallels_count,
            "resolved_cross_refs": int(xref_summary["resolved_count"]),
            "broken_cross_refs": int(xref_summary["broken_count"]),
        },
        "entries": exported_entries,
    }

    stats = {
        "pages": len(merged_pages),
        "entries": len(exported_entries),
        "senses": senses_count,
        "citations": citations_count,
        "cross_refs": cross_refs_count,
        "resolved_cross_refs": int(xref_summary["resolved_count"]),
        "broken_cross_refs": int(xref_summary["broken_count"]),
        "parallels": parallels_count,
    }

    if out_json is not None:
        out = Path(out_json)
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

    if out_sqlite is not None:
        _write_dictionary_sqlite(payload, Path(out_sqlite))

    return stats
