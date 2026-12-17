"""Tests for structured dictionary parsing and lexicographic JSON/SQLite/TEI Lex-0 exporters."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

from fastapi.testclient import TestClient
from lxml import etree
from PIL import Image

from typolith.api.app import create_app
from typolith.cli import main as cli_main
from typolith.exporters import export_project
from typolith.ir.models import ColorSpan, Page, TextLine, TextRegion
from typolith.proofread import (
    make_stable_entry_id,
    parse_dictionary_entries,
    parse_project_dictionary,
    update_dictionary_overrides,
)
from typolith.storage.project import TypolithProject


def _make_blank_image(path: Path, w: int = 1200, h: int = 1600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (w, h), (255, 255, 255)).save(path)


def test_parse_hsbm_and_prereform_multi_sense_cross_page(tmp_path: Path) -> None:
    proj = TypolithProject.create_project(
        tmp_path / "dict_proj",
        name="Historical Dict Test",
        script_profile="pre-1918",
    )
    _make_blank_image(proj.pages_dir / "p001.png")
    _make_blank_image(proj.pages_dir / "p002.png")

    p1 = Page(
        id="p001",
        index=0,
        image_filename="p001.png",
        width=1200,
        height=1600,
        regions=[
            TextRegion(
                id="r_hdr",
                reading_order=0,
                region_type="header",
                lines=[TextLine(id="lh1", reading_order=0, text="12")],
            ),
            TextRegion(
                id="r_main",
                reading_order=1,
                region_type="paragraph",
                lines=[
                    TextLine(
                        id="l1",
                        reading_order=0,
                        polygon=[(180, 100), (980, 100), (980, 130), (180, 130)],
                        text="Безодня наз. Тое, што і бездна (Каліст, I, 52б).",
                    ),
                    TextLine(
                        id="l2",
                        reading_order=1,
                        polygon=[(180, 140), (980, 140), (980, 170), (180, 170)],
                        text="Безотволочный, безодволочный прым. Неадкладны",
                    ),
                    TextLine(
                        id="l3",
                        reading_order=2,
                        polygon=[(140, 180), (980, 180), (980, 210), (140, 210)],
                        text="прыклад у тэксце (АЗР, IV, 500, 1615).",
                    ),
                    TextLine(
                        id="l4",
                        reading_order=3,
                        polygon=[(140, 220), (980, 220), (980, 250), (140, 250)],
                        text="Безпаметне гл. безпамятне",
                    ),
                    TextLine(
                        id="l5",
                        reading_order=4,
                        polygon=[(180, 260), (980, 260), (980, 290), (180, 290)],
                        text="БЛАГОДАТЬ, и, с. ж. 1. Даръ свыше, милость Бо-",
                        styles=[ColorSpan(offset=0, length=9, color="#111111", kind="bold")],
                    ),
                ],
            ),
        ],
        status="ocr",
    )

    p2 = Page(
        id="p002",
        index=1,
        image_filename="p002.png",
        width=1200,
        height=1600,
        regions=[
            TextRegion(
                id="r_p2",
                reading_order=0,
                region_type="paragraph",
                lines=[
                    TextLine(
                        id="l1",
                        reading_order=0,
                        polygon=[(140, 100), (980, 100), (980, 130), (140, 130)],
                        text="жья: «Благодать и истина бысть» (Іоан. 1, 17).",
                    ),
                    TextLine(
                        id="l2",
                        reading_order=1,
                        polygon=[(140, 140), (980, 140), (980, 170), (140, 170)],
                        text="2. Церк. Благословенье и успѣхъ. См. БЛАГОСТЬ.",
                    ),
                    TextLine(
                        id="l3",
                        reading_order=2,
                        polygon=[(180, 180), (980, 180), (980, 210), (180, 210)],
                        text="Божья воля свята и незыблема.",
                    ),
                ],
            )
        ],
        status="ocr",
    )

    proj.manifest.pages.extend(["p001", "p002"])
    proj._write_manifest(proj.manifest)
    proj.save_page(p1)
    proj.save_page(p2)

    hsbm_only = parse_dictionary_entries(
        [p1], alphabet_profile="belarusian-hist", script_profile="belarusian-hist"
    )
    assert hsbm_only["total_entries"] >= 3
    by_hw_hsbm = {e["headword"]: e for e in hsbm_only["entries"]}

    bezodnya = by_hw_hsbm["Безодня"]
    assert bezodnya["grammar_labels"] == ["наз."]
    assert bezodnya["cross_refs"] == [{"marker": "Тое, што і", "target": "бездна"}]
    assert bezodnya["is_cross_ref_only"] is False
    assert bezodnya["senses"][0]["citations"][0]["source"] == "Каліст, I, 52б"

    bezotv = by_hw_hsbm["Безотволочный"]
    assert bezotv["variants"] == ["безодволочный"]
    assert bezotv["grammar_labels"] == ["прым."]
    assert bezotv["senses"][0]["citations"][0]["source"] == "АЗР, IV, 500, 1615"

    bezpam = by_hw_hsbm["Безпаметне"]
    assert bezpam["cross_refs"] == [{"marker": "гл.", "target": "безпамятне"}]
    assert bezpam["is_cross_ref_only"] is True

    # Project-wide parse across p001 -> p002 with dehyphenation ("Бо-жья" -> "Божья")
    full = parse_project_dictionary(proj, alphabet_profile="pre-1918", dehyphenate=True)
    assert full["pages_scanned"] == 2
    assert full["with_multiple_senses"] >= 1
    assert full["with_citations"] >= 1
    assert full["with_cross_refs"] >= 1

    blago = next(e for e in full["entries"] if e["headword"] == "БЛАГОДАТЬ")
    assert blago["page_id"] == "p001"
    assert blago["end_page_id"] == "p002"
    assert blago["variants"] == ["и"]
    assert blago["grammar_labels"] == ["с.", "ж."]
    assert len(blago["senses"]) == 2
    assert blago["senses"][0]["index"] == "1"
    assert "Божья" in blago["senses"][0]["definition"]
    assert blago["senses"][0]["citations"] == [
        {"quote": "Благодать и истина бысть", "source": "Іоан. 1, 17"}
    ]
    assert blago["senses"][1]["index"] == "2"
    assert blago["cross_refs"] == [{"marker": "См.", "target": "БЛАГОСТЬ"}]
    assert len(blago["line_ids"]) == 4


def test_dictionary_json_sqlite_fts_and_enriched_tei_lex0(tmp_path: Path) -> None:
    proj = TypolithProject.create_project(
        tmp_path / "dict_export_proj",
        name="Dict Export",
        script_profile="pre-1918",
    )
    _make_blank_image(proj.pages_dir / "p001.png")
    page = Page(
        id="p001",
        index=0,
        image_filename="p001.png",
        width=1200,
        height=1600,
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                region_type="paragraph",
                lines=[
                    TextLine(
                        id="l1",
                        reading_order=0,
                        polygon=[(180, 100), (980, 100), (980, 130), (180, 130)],
                        text="БЛАГОДАТЬ, и, с. ж. 1. Милость «свыше» (Іоан. 1, 17). 2. Успѣхъ. См. БЛАГОСТЬ.",
                    ),
                    TextLine(
                        id="l2",
                        reading_order=1,
                        polygon=[(180, 150), (980, 150), (980, 180), (180, 180)],
                        text="БЛАГОСТЬ, и, с. ж. Доброта, кротость (Пс. 103, 5).",
                    ),
                ],
            )
        ],
        status="verified",
    )
    proj.manifest.pages.append("p001")
    proj._write_manifest(proj.manifest)
    proj.save_page(page)

    out_json = tmp_path / "out" / "dict.json"
    res_json = export_project(proj, "dict-json", out_json, dehyphenate=True)
    assert res_json["entries"] == 2
    assert res_json["senses"] == 3
    assert res_json["citations"] == 2
    assert res_json["cross_refs"] == 1
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["format"] == "typolith-dictionary-json"
    assert payload["summary"]["total_entries"] == 2
    assert payload["entries"][0]["headword"] == "БЛАГОДАТЬ"

    out_sqlite = tmp_path / "out" / "dict.sqlite"
    res_sql = export_project(proj, "dict-sqlite", out_sqlite, dehyphenate=True)
    assert res_sql["entries"] == 2
    conn = sqlite3.connect(out_sqlite)
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert {"meta", "entries", "senses", "citations", "cross_refs", "entries_fts"}.issubset(
            tables
        )
        expected_second_id = payload["entries"][1]["id"]
        assert expected_second_id == make_stable_entry_id("p001", "l2")
        assert expected_second_id.startswith("e_")
        fts_hits = conn.execute(
            "SELECT entry_id, headword FROM entries_fts WHERE entries_fts MATCH 'кротость'"
        ).fetchall()
        assert fts_hits == [(expected_second_id, "БЛАГОСТЬ")]
        cit_rows = conn.execute("SELECT quote, source FROM citations ORDER BY id").fetchall()
        assert ("свыше", "Іоан. 1, 17") in cit_rows
    finally:
        conn.close()

    # Enriched TEI Lex-0
    out_lex0 = tmp_path / "out" / "dict.lex0.tei.xml"
    res_lex0 = export_project(proj, "tei-lex0", out_lex0, dehyphenate=True)
    assert res_lex0["entries"] == 2
    ns = {"t": "http://www.tei-c.org/ns/1.0"}
    root = etree.fromstring(out_lex0.read_bytes())
    assert [
        el.text
        for el in root.xpath(".//t:entry[@n='БЛАГОДАТЬ']/t:form[@type='variant']/t:orth", namespaces=ns)
    ] == ["и"]
    assert [
        el.text
        for el in root.xpath(".//t:entry[@n='БЛАГОДАТЬ']/t:gramGrp/t:gram", namespaces=ns)
    ] == ["с.", "ж."]
    blago_senses = root.xpath(".//t:entry[@n='БЛАГОДАТЬ']/t:sense", namespaces=ns)
    assert len(blago_senses) == 2
    assert [
        el.text
        for el in root.xpath(".//t:entry[@n='БЛАГОДАТЬ']/t:sense/t:cit/t:bibl", namespaces=ns)
    ] == ["Іоан. 1, 17"]
    assert [
        el.text
        for el in root.xpath(".//t:entry[@n='БЛАГОДАТЬ']/t:xr/t:ref", namespaces=ns)
    ] == ["БЛАГОСТЬ"]


def test_dictionary_api_and_cli(tmp_path: Path, capsys, monkeypatch) -> None:
    proj = TypolithProject.create_project(
        tmp_path / "api_cli_dict",
        name="API CLI Dict",
        script_profile="pre-1918",
    )
    _make_blank_image(proj.pages_dir / "p001.png")
    page = Page(
        id="p001",
        index=0,
        image_filename="p001.png",
        width=1200,
        height=1600,
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                region_type="paragraph",
                lines=[
                    TextLine(
                        id="l1",
                        reading_order=0,
                        text="ВѢРА, ы, с. ж. 1. Убѣжденіе сердца. 2. Ученіе. См. ЗАКОНЪ.",
                    ),
                    TextLine(
                        id="l2",
                        reading_order=1,
                        text="ЗАКОНЪ, а, с. м. Уставъ и правило жизни (Пс. 1, 2).",
                    ),
                ],
            )
        ],
        status="ocr",
    )
    proj.manifest.pages.append("p001")
    proj._write_manifest(proj.manifest)
    proj.save_page(page)

    client = TestClient(create_app(project_dir=proj.root))
    r_list = client.get("/api/project/dictionary-entries?alphabet=pre-1918&q=вѣр")
    assert r_list.status_code == 200
    body = r_list.json()
    assert body["total_entries"] == 2
    assert body["total_matched"] == 1
    assert body["entries"][0]["headword"] == "ВѢРА"
    assert len(body["entries"][0]["senses"]) == 2

    r_json = client.post("/api/export", json={"format": "dict-json"})
    assert r_json.status_code == 200
    assert "dictionary.json" in r_json.headers.get("content-disposition", "")
    assert "ЗАКОНЪ" in r_json.content.decode("utf-8")

    r_sql = client.post("/api/export", json={"format": "dict-sqlite"})
    assert r_sql.status_code == 200
    assert "dictionary.sqlite" in r_sql.headers.get("content-disposition", "")
    assert r_sql.content.startswith(b"SQLite format 3")

    cli_json = tmp_path / "cli_out.json"
    cli_sql = tmp_path / "cli_out.sqlite"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "typolith",
            "dictionary",
            str(proj.root),
            "--alphabet",
            "pre-1918",
            "--query",
            "устав",
            "--json",
            "--out-json",
            str(cli_json),
            "--out-sqlite",
            str(cli_sql),
        ],
    )
    assert cli_main() == 0
    out_data = json.loads(capsys.readouterr().out)
    assert out_data["total_entries"] == 2
    assert out_data["total_matched"] == 1
    assert out_data["entries"][0]["headword"] == "ЗАКОНЪ"
    assert cli_json.is_file() and cli_sql.is_file()


def test_dictionary_roman_numerals_include_v_and_x(tmp_path: Path) -> None:
    from typolith.proofread.dictionary import _split_senses

    senses = _split_senses(
        "I. Рѣчь. IV. Даръ. V. Мысль. VI. Дѣло. IX. Законъ. X. Заповѣдь. XI. Свидѣтельство."
    )
    assert [s["index"] for s in senses] == ["I", "IV", "V", "VI", "IX", "X", "XI"]

    proj = TypolithProject.create_project(tmp_path / "roman_proj", name="Roman", script_profile="pre-1918")
    _make_blank_image(proj.pages_dir / "p001.png")
    page = Page(
        id="p001",
        index=0,
        image_filename="p001.png",
        width=1200,
        height=1600,
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                region_type="paragraph",
                lines=[
                    TextLine(
                        id="l1",
                        reading_order=0,
                        text=(
                            "СЛОВО, а, с. ж. I. Рѣчь. IV. Даръ. V. Мысль. VI. Дѣло. "
                            "IX. Законъ. X. Заповѣдь."
                        ),
                        styles=[ColorSpan(offset=0, length=5, color="#111111", kind="bold")],
                    ),
                    TextLine(
                        id="l2",
                        reading_order=1,
                        text="ДѢЛО, а, с. ж. I. Занятие. V. Поступокъ.",
                        styles=[ColorSpan(offset=0, length=4, color="#111111", kind="bold")],
                    ),
                ],
            )
        ],
        status="ocr",
    )
    proj.manifest.pages.append("p001")
    proj._write_manifest(proj.manifest)
    proj.save_page(page)
    parsed = parse_project_dictionary(proj)
    assert [s["index"] for s in parsed["entries"][0]["senses"]] == ["I", "IV", "V", "VI", "IX", "X"]


def test_stable_entry_ids_survive_upstream_split_merge(tmp_path: Path) -> None:
    proj = TypolithProject.create_project(tmp_path / "stable_ids_proj", name="StableIDs", script_profile="pre-1918")
    _make_blank_image(proj.pages_dir / "p001.png")
    _make_blank_image(proj.pages_dir / "p002.png")
    p1 = Page(
        id="p001",
        index=0,
        image_filename="p001.png",
        width=1200,
        height=1600,
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                region_type="paragraph",
                lines=[
                    TextLine(
                        id="l1",
                        reading_order=0,
                        text="АЗЪ, мест. Первый.",
                        styles=[ColorSpan(offset=0, length=4, color="#111111", kind="bold")],
                    ),
                    TextLine(
                        id="l2",
                        reading_order=1,
                        text="первый день и продолжение текста.",
                    ),
                ],
            )
        ],
        status="ocr",
    )
    p2 = Page(
        id="p002",
        index=1,
        image_filename="p002.png",
        width=1200,
        height=1600,
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                region_type="paragraph",
                lines=[
                    TextLine(
                        id="l1",
                        reading_order=0,
                        text="ВѢДИ, ж. Третья буква.",
                        styles=[ColorSpan(offset=0, length=4, color="#111111", kind="bold")],
                    ),
                ],
            )
        ],
        status="ocr",
    )
    proj.manifest.pages.extend(["p001", "p002"])
    proj._write_manifest(proj.manifest)
    proj.save_page(p1)
    proj.save_page(p2)

    before = parse_project_dictionary(proj)
    assert [e["seq"] for e in before["entries"]] == [1, 2]
    p2_entry_before = before["entries"][-1]
    assert p2_entry_before["id"] == make_stable_entry_id("p002", "l1")

    # Split p001/l2 into its own headword: p002 entry keeps identical ID while seq shifts 2 -> 3
    update_dictionary_overrides(proj, action="force", page_id="p001", line_id="l2")
    after = parse_project_dictionary(proj)
    assert [e["seq"] for e in after["entries"]] == [1, 2, 3]
    p2_entry_after = after["entries"][-1]
    assert p2_entry_after["id"] == p2_entry_before["id"]

