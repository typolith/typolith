"""Dictionary cache and API integration tests."""

from __future__ import annotations

import json
import os
import sqlite3
import time
import unicodedata
from typing import Any

import pytest

from typolith.api.app import create_app
from typolith.ir.models import ColorSpan, Page, TextLine, TextRegion
from typolith.proofread import dictionary as dictionary_mod
from typolith.proofread.dictionary_overrides import (
    resolve_effective_dictionary_options,
    update_dictionary_overrides,
)
from typolith.storage import dictionary_cache as cache_mod
from typolith.storage.project import TypolithProject
from typolith.storage.state_db import ProjectStateDB

from fastapi.testclient import TestClient


def _make_line(line_id: str, row: int, text: str, headword: str) -> TextLine:
    styles = []
    if headword and text.startswith(headword):
        styles.append(
            ColorSpan(
                offset=0,
                length=len(headword),
                color="#000000",
                kind="bold",
            )
        )
    y0 = 100 + row * 40
    return TextLine(
        id=line_id,
        reading_order=row,
        polygon=[(180, y0), (980, y0), (980, y0 + 30), (180, y0 + 30)],
        text=text,
        conf=0.99,
        status="ok",
        styles=styles,
    )


def _make_page(page_id: str, index: int, specs: list[tuple[str, str]]) -> Page:
    lines = [
        _make_line(f"{page_id}-l{i}", i - 1, text, headword)
        for i, (headword, text) in enumerate(specs, start=1)
    ]
    region = TextRegion(
        id=f"{page_id}-r1",
        reading_order=0,
        region_type="paragraph",
        lines=lines,
    )
    return Page(
        id=page_id,
        index=index,
        image_filename=f"{page_id}.png",
        width=1200,
        height=1600,
        status="ocr",
        regions=[region],
    )


def _make_dict_project(tmp_path):
    proj = TypolithProject.create_project(
        tmp_path / "cache_proj",
        name="DictCacheTest",
        script_profile="pre-1918",
    )
    pages = [
        _make_page(
            "p0001",
            0,
            [
                ("АБАЖУР", "АБАЖУР, с. м. Колпак для лампы."),
                ("АБАЖУРНЫЙ", "АБАЖУРНЫЙ, прил. См. АБАЖУР."),
                ("БУЛАВА", "БУЛАВА, с. ж. Старинное оружие."),
            ],
        ),
        _make_page(
            "p0002",
            1,
            [
                ("БУЛАВКА", "БУЛАВКА, с. ж. См. БУЛАВА."),
                ("ПОДЧЁРКИВАНИЕ", "ПОДЧЁРКИВАНИЕ, с. ср. Знак _."),
            ],
        ),
    ]
    proj.manifest.pages.extend([p.id for p in pages])
    proj._write_manifest(proj.manifest)
    for page in pages:
        proj.save_page(page)
    return proj, pages


def _cache_key(proj) -> str:
    opts = resolve_effective_dictionary_options(proj)
    return cache_mod.compute_dictionary_cache_key(
        proj, list(proj.manifest.pages), opts, dehyphenate=True
    )


def _norm(value: Any) -> str:
    decomposed = unicodedata.normalize("NFD", str(value)).casefold()
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _entry_texts(entry: dict[str, Any]) -> list[str]:
    texts: list[str] = []
    for key in ("headword", "variants", "raw_text", "definition"):
        value = entry.get(key)
        if isinstance(value, list):
            texts.extend(str(item) for item in value)
        elif value is not None:
            texts.append(str(value))
    if not texts:
        texts.append(json.dumps(entry, ensure_ascii=False, default=str))
    return texts


def _entry_matches(entry: dict[str, Any], query: str) -> bool:
    needle = _norm(query)
    return any(needle in _norm(text) for text in _entry_texts(entry))


def _result_entries(payload: dict[str, Any]) -> list[dict[str, Any]]:
    entries = payload.get("entries")
    if entries is None:
        entries = payload.get("items", [])
    return list(entries)


def _result_total(payload: dict[str, Any]) -> int:
    if "total_matched" in payload:
        return int(payload["total_matched"])
    return len(_result_entries(payload))


def _result_truncated(payload: dict[str, Any]) -> bool:
    if "truncated" in payload:
        return bool(payload["truncated"])
    return _result_total(payload) > len(_result_entries(payload))


def _table_keys(db_path, table: str) -> set[str]:
    with sqlite3.connect(db_path) as conn:
        columns = [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]
        column = "cache_key" if "cache_key" in columns else "key"
        rows = conn.execute(f"SELECT {column} FROM {table}").fetchall()
    return {str(row[0]) for row in rows}


def test_dictionary_cache_hit_avoids_reparse(tmp_path, monkeypatch):
    proj, _ = _make_dict_project(tmp_path)

    first = dictionary_mod.parse_project_dictionary(proj)
    calls: list[str] = []

    def fail_reparse(*args, **kwargs):
        calls.append("called")
        raise AssertionError("should not reparse")

    monkeypatch.setattr(dictionary_mod, "parse_dictionary_entries", fail_reparse)

    second = dictionary_mod.parse_project_dictionary(proj)
    assert second == first
    assert calls == []

    with pytest.raises(AssertionError, match="should not reparse"):
        dictionary_mod.parse_project_dictionary(proj, use_cache=False)
    assert calls == ["called"]


def test_dictionary_cache_invalidates_on_page_save_and_overrides(tmp_path, monkeypatch):
    proj, _ = _make_dict_project(tmp_path)
    dictionary_mod.parse_project_dictionary(proj)

    updated_page = _make_page(
        "p0001",
        0,
        [
            ("НОВОЕСЛОВО", "НОВОЕСЛОВО, с. ср. Обновлённое описание."),
            ("АБАЖУРНЫЙ", "АБАЖУРНЫЙ, прил. См. АБАЖУР."),
            ("БУЛАВА", "БУЛАВА, с. ж. Старинное оружие."),
        ],
    )
    proj.save_page(updated_page)

    after_save = dictionary_mod.parse_project_dictionary(proj)
    assert "НОВОЕСЛОВО" in json.dumps(after_save, ensure_ascii=False, default=str)

    key_before_force = _cache_key(proj)
    update_dictionary_overrides(
        proj, action="force", page_id="p0001", line_id="p0001-l1"
    )
    key_after_force = _cache_key(proj)
    assert key_after_force != key_before_force

    original_parse = dictionary_mod.parse_dictionary_entries
    calls: list[str] = []

    def counted_parse(*args, **kwargs):
        calls.append("called")
        return original_parse(*args, **kwargs)

    monkeypatch.setattr(dictionary_mod, "parse_dictionary_entries", counted_parse)
    dictionary_mod.parse_project_dictionary(proj)
    assert calls

    key_before_settings = _cache_key(proj)
    update_dictionary_overrides(
        proj, settings={"layout_mode": "hanging"}
    )
    key_after_settings = _cache_key(proj)
    assert key_after_settings != key_before_settings


def test_dictionary_cache_invalidates_on_external_xml_edit(tmp_path, monkeypatch):
    proj, _ = _make_dict_project(tmp_path)
    dictionary_mod.parse_project_dictionary(proj)
    before_key = _cache_key(proj)

    xml_path = proj.page_xml_dir / "p0001.xml"
    assert xml_path.is_file()
    raw = xml_path.read_text(encoding="utf-8")
    updated = raw.replace("АБАЖУР", "ВНЕШНЕЕОБНОВЛЕНИЕ", 1)
    if updated == raw:
        updated = raw + "\n"
    else:
        updated = updated + "\n"
    xml_path.write_text(updated, encoding="utf-8")
    stat = xml_path.stat()
    os.utime(xml_path, (stat.st_atime + 5, stat.st_mtime + 5))

    after_key = _cache_key(proj)
    assert after_key != before_key

    original_parse = dictionary_mod.parse_dictionary_entries
    calls: list[str] = []

    def counted_parse(*args, **kwargs):
        calls.append("called")
        return original_parse(*args, **kwargs)

    monkeypatch.setattr(dictionary_mod, "parse_dictionary_entries", counted_parse)
    dictionary_mod.parse_project_dictionary(proj)
    assert calls == ["called"]


def test_search_dictionary_cache_parity_and_escaping(tmp_path):
    db = ProjectStateDB(tmp_path / "state.db")
    entries = [
        {
            "headword": "cafe\u0301",
            "variants": ["café", "100%_done"],
            "definition": "напиток 100%_done",
            "raw_text": "cafe\u0301 — напиток 100%_done",
        },
        {
            "headword": "ПРИВЕТ",
            "variants": ["привет"],
            "definition": "общее приветствие",
            "raw_text": "ПРИВЕТ — общее приветствие",
        },
        {
            "headword": "ОБЩИЙ",
            "variants": ["общий"],
            "definition": "общее понятие",
            "raw_text": "ОБЩИЙ — общее понятие",
        },
        {
            "headword": "ОБЩЕСТВО",
            "variants": ["общество"],
            "definition": "общее объединение",
            "raw_text": "ОБЩЕСТВО — общее объединение",
        },
        {
            "headword": "ПРОЦЕНТ",
            "variants": ["100%"],
            "definition": "сто процентов",
            "raw_text": "ПРОЦЕНТ — 100%",
        },
        {
            "headword": "ПОДЧЁРКИВАНИЕ",
            "variants": ["snake_case"],
            "definition": "знак _",
            "raw_text": "ПОДЧЁРКИВАНИЕ — snake_case _",
        },
        {
            "headword": "ЁЛКА",
            "variants": ["елка"],
            "definition": "дерево",
            "raw_text": "ЁЛКА — дерево",
        },
    ]
    db.save_dictionary_cache(
        "search-key",
        options={"source": "test"},
        parsed={"entries": entries},
        max_cached_keys=10,
    )

    diacritic = db.search_dictionary_cache("search-key", query="café", limit=50)
    assert diacritic is not None
    assert any(
        entry.get("headword") == "cafe\u0301"
        for entry in _result_entries(diacritic)
    )

    cyrillic = db.search_dictionary_cache("search-key", query="привет", limit=50)
    assert cyrillic is not None
    assert any(
        entry.get("headword") == "ПРИВЕТ"
        for entry in _result_entries(cyrillic)
    )

    percent_expected = [entry for entry in entries if _entry_matches(entry, "%")]
    percent = db.search_dictionary_cache("search-key", query="%", limit=50)
    assert percent is not None
    assert {e.get("headword") for e in _result_entries(percent)} == {
        e["headword"] for e in percent_expected
    }

    underscore_expected = [entry for entry in entries if _entry_matches(entry, "_")]
    underscore = db.search_dictionary_cache("search-key", query="_", limit=50)
    assert underscore is not None
    assert {e.get("headword") for e in _result_entries(underscore)} == {
        e["headword"] for e in underscore_expected
    }

    limited_expected = [entry for entry in entries if _entry_matches(entry, "общ")]
    limited = db.search_dictionary_cache("search-key", query="общ", limit=2)
    assert limited is not None
    limited_entries = _result_entries(limited)
    assert _result_total(limited) == len(limited_expected) == 3
    assert _result_truncated(limited) is True
    assert len(limited_entries) == 2
    assert all(entry in limited_expected for entry in limited_entries)


def test_dictionary_cache_eviction_keeps_max_cached_keys(tmp_path):
    db = ProjectStateDB(tmp_path / "state.db")
    keys = [f"key-{i}" for i in range(5)]

    for i, key in enumerate(keys):
        db.save_dictionary_cache(
            key,
            options={"index": i},
            parsed={
                "entries": [
                    {
                        "headword": f"word-{i}",
                        "variants": [],
                        "definition": "",
                        "raw_text": f"word-{i}",
                    }
                ]
            },
            max_cached_keys=3,
        )
        time.sleep(0.01)

    meta_keys = _table_keys(db.db_path, "dictionary_cache_meta")
    entry_keys = _table_keys(db.db_path, "dictionary_cache_entries")

    assert len(meta_keys) <= 3
    assert meta_keys == {"key-2", "key-3", "key-4"}
    assert "key-0" not in entry_keys
    assert "key-1" not in entry_keys
    for key in meta_keys:
        assert db.load_dictionary_cache(key) is not None
    assert db.load_dictionary_cache("key-0") is None


def test_api_dictionary_entries_uses_cache_without_reparse(tmp_path, monkeypatch):
    proj, _ = _make_dict_project(tmp_path)
    app = create_app(proj.root)
    client = TestClient(app)

    warm = client.get("/api/project/dictionary-entries")
    assert warm.status_code == 200
    full_entries = _result_entries(warm.json())
    assert full_entries

    query = "а"
    expected = [entry for entry in full_entries if _entry_matches(entry, query)]
    assert expected

    def fail_reparse(*args, **kwargs):
        raise AssertionError("should use cache")

    monkeypatch.setattr(dictionary_mod, "parse_dictionary_entries", fail_reparse)

    response = client.get(
        "/api/project/dictionary-entries",
        params={"q": query, "limit": 1},
    )
    assert response.status_code == 200
    payload = response.json()
    entries = _result_entries(payload)

    assert len(entries) == min(1, len(expected))
    assert all(entry in expected for entry in entries)
    assert _result_total(payload) == len(expected)
    assert _result_truncated(payload) is (len(expected) > 1)
