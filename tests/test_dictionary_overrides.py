"""Tests for persistent dictionary overrides, split/merge, Greek/Latin labels, and export sync."""

from __future__ import annotations

import json
import sqlite3
import xml.etree.ElementTree as ET
from pathlib import Path

from fastapi.testclient import TestClient

from typolith.api.app import create_app
from typolith.exporters.dict_export import export_dictionary_json, export_dictionary_sqlite
from typolith.exporters.tei import export_tei_lex0
from typolith.ir.models import ColorSpan, Page, TextLine, TextRegion
from typolith.proofread.dictionary import parse_dictionary_entries, parse_project_dictionary
from typolith.proofread.dictionary_engine import (
    audit_dictionary_quality,
    detect_dictionary_headwords_advanced,
)
from typolith.proofread.dictionary_overrides import (
    dictionary_overrides_path,
    load_dictionary_overrides,
    resolve_effective_dictionary_options,
    save_dictionary_overrides,
    update_dictionary_overrides,
)
from typolith.storage.project import TypolithProject


def _box_line(
    lid: str,
    text: str,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    order: int,
    styles: list[ColorSpan] | None = None,
) -> TextLine:
    return TextLine(
        id=lid,
        reading_order=order,
        polygon=[(x0, y0), (x1, y0), (x1, y1), (x0, y1)],
        text=text,
        styles=styles or [],
    )


def _sample_hanging_project(root: Path) -> TypolithProject:
    proj = TypolithProject.create_project(root, "OverridesTest", script_profile="pre-1918")
    page = Page(
        id="p0",
        index=0,
        image_filename="p0.png",
        width=600,
        height=900,
        regions=[
            TextRegion(
                id="r0",
                reading_order=0,
                region_type="paragraph",
                lines=[
                    _box_line("l1", "АЛМАЗЪ, а, с. м. драгоцѣнный камень.", 80, 100, 520, 128, 0),
                    _box_line("l2", "продолженіе статьи съ переносомъ.", 112, 134, 520, 162, 1),
                    _box_line("l3", "АРБУЗЪ, а, с. м. плодъ южный.", 104, 168, 520, 196, 2),
                    _box_line("l4", "очень вкусный и сочный.", 112, 202, 520, 230, 3),
                    _box_line("l5", "БАРАБАНЪ, а, с. м. инструментъ.", 80, 236, 520, 264, 4),
                    _box_line("l6", "лжезаголовокъ съ отступомъ.", 112, 270, 520, 298, 5),
                    _box_line("l7", "ВИНОГРАДЪ, а, с. м. лоза.", 80, 304, 520, 332, 6),
                ],
            ),
            TextRegion(
                id="r1",
                reading_order=1,
                region_type="footnote",
                lines=[
                    _box_line("f1", "1) вар. по списку XVII в.", 80, 820, 480, 842, 0),
                ],
            ),
        ],
        status="ocr",
    )
    proj.save_page(page)
    return proj


def test_overrides_persistence_validation_and_reset(tmp_path: Path) -> None:
    proj_dir = tmp_path / "ov_proj"
    proj_dir.mkdir(parents=True, exist_ok=True)

    # Missing file -> defaults
    loaded = load_dictionary_overrides(proj_dir)
    assert loaded["version"] == 1
    assert loaded["force_headwords"] == []
    assert loaded["suppress_headwords"] == []
    assert loaded["settings"]["layout_mode"] == "auto"

    # Corrupt JSON -> safe defaults
    dictionary_overrides_path(proj_dir).write_text("{broken json", encoding="utf-8")
    assert load_dictionary_overrides(proj_dir)["settings"]["alphabet_profile"] == "auto"

    # Deduplication & mutual exclusion (suppress beats force on save)
    saved = save_dictionary_overrides(
        proj_dir,
        {
            "settings": {"alphabet_profile": "invalid-prof", "layout_mode": "hanging_fit"},
            "force_headwords": [["p1", "l2"], ["p1", "l2"], ["p1", "l9"], ["", "x"]],
            "suppress_headwords": [["p1", "l9"]],
        },
    )
    assert saved["settings"]["alphabet_profile"] == "auto"
    assert saved["settings"]["layout_mode"] == "hanging_fit"
    assert saved["force_headwords"] == [["p1", "l2"]]
    assert saved["suppress_headwords"] == [["p1", "l9"]]

    # Force removes from suppress; suppress removes from force; clear removes from both
    u1 = update_dictionary_overrides(
        proj_dir,
        action="force",
        page_id="p1",
        line_id="l9",
        settings={"numbering_mode": "column", "exclude_apparatus": False},
    )
    assert ["p1", "l9"] in u1["force_headwords"]
    assert u1["suppress_headwords"] == []
    assert u1["settings"]["numbering_mode"] == "column"
    assert u1["settings"]["exclude_apparatus"] is False

    u2 = update_dictionary_overrides(proj_dir, action="suppress", page_id="p1", line_id="l9")
    assert ["p1", "l9"] not in u2["force_headwords"]
    assert u2["suppress_headwords"] == [["p1", "l9"]]

    u3 = update_dictionary_overrides(proj_dir, action="clear", page_id="p1", line_id="l2")
    assert u3["force_headwords"] == []

    # reset_overrides preserves settings
    u4 = update_dictionary_overrides(proj_dir, action="reset_overrides")
    assert u4["force_headwords"] == []
    assert u4["suppress_headwords"] == []
    assert u4["settings"]["layout_mode"] == "hanging_fit"

    # Resolve explicit vs saved
    eff = resolve_effective_dictionary_options(proj_dir, layout_mode="numbered")
    assert eff["layout_mode"] == "numbered"
    assert eff["numbering_mode"] == "column"

    # reset_all clears settings too
    u5 = update_dictionary_overrides(proj_dir, action="reset_all")
    assert u5["settings"]["layout_mode"] == "auto"
    assert u5["settings"]["exclude_apparatus"] is True

    # Invalid action or setting raises ValueError
    for bad_kwargs in (
        {"action": "bogus"},
        {"action": "force", "page_id": "", "line_id": "l1"},
        {"settings": {"layout_mode": "invalid"}},
    ):
        raised = False
        try:
            update_dictionary_overrides(proj_dir, **bad_kwargs)
        except ValueError:
            raised = True
        assert raised


def test_split_merge_in_engine_parser_and_exporters(tmp_path: Path) -> None:
    proj = _sample_hanging_project(tmp_path / "split_merge_proj")

    # Save project setting layout_mode='hanging_fit', force indented line l3, merge l5 upward
    update_dictionary_overrides(
        proj,
        action="force",
        page_id="p0",
        line_id="l3",
        settings={"layout_mode": "hanging_fit", "exclude_apparatus": True},
    )
    update_dictionary_overrides(proj, action="suppress", page_id="p0", line_id="l5")

    parsed = parse_project_dictionary(proj)
    assert parsed["layout_mode"] == "hanging_fit"
    heads = [e["headword"] for e in parsed["entries"]]
    assert heads == ["АЛМАЗЪ", "АРБУЗЪ", "ВИНОГРАДЪ"]

    # Check l3 has manual_override='forced' and lines list populated; l4 includes merged l5/l6
    e_arbuz = parsed["entries"][1]
    assert e_arbuz["manual_override"] == "forced"
    assert [item["line_id"] for item in e_arbuz["lines"]] == ["l3", "l4", "l5", "l6"]

    # Check QA inherits overrides & reports override_counts cleanly
    qa = audit_dictionary_quality(proj)
    assert qa["layout_mode"] == "hanging_fit"
    assert qa["override_counts"] == {"forced": 1, "suppressed": 1}
    assert qa["total_headwords"] == 3
    assert [e["headword"] for e in qa["entries"]] == ["АЛМАЗЪ", "АРБУЗЪ", "ВИНОГРАДЪ"]

    # Verify JSON, SQLite, and TEI Lex-0 exporters all match saved settings & overrides
    json_out = tmp_path / "out.json"
    sqlite_out = tmp_path / "out.sqlite"
    tei_out = tmp_path / "out.lex0.xml"

    res_json = export_dictionary_json(proj, json_out)
    res_sqlite = export_dictionary_sqlite(proj, sqlite_out)
    res_tei = export_tei_lex0(proj, tei_out)

    assert res_json["entries"] == 3
    assert res_sqlite["entries"] == 3
    assert res_tei["entries"] == 3

    json_payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert [e["headword"] for e in json_payload["entries"]] == ["АЛМАЗЪ", "АРБУЗЪ", "ВИНОГРАДЪ"]

    conn = sqlite3.connect(sqlite_out)
    try:
        rows = [r[0] for r in conn.execute("SELECT headword FROM entries ORDER BY seq").fetchall()]
    finally:
        conn.close()
    assert rows == ["АЛМАЗЪ", "АРБУЗЪ", "ВИНОГРАДЪ"]

    tree = ET.parse(tei_out)
    ns = {"tei": "http://www.tei-c.org/ns/1.0"}
    tei_entries = [el.attrib.get("n") for el in tree.findall(".//tei:entry", ns)]
    assert tei_entries == ["АЛМАЗЪ", "АРБУЗЪ", "ВИНОГРАДЪ"]
    assert "вар. по списку" not in tei_out.read_text(encoding="utf-8")

    # Auto mode also respects force/suppress on legacy path
    forced_auto, _ = detect_dictionary_headwords_advanced(
        [proj.get_page("p0")],
        layout_mode="auto",
        force_headwords={("p0", "l2")},
        suppress_headwords={("p0", "l5")},
    )
    assert any(h["line_id"] == "l2" and h["manual_override"] == "forced" for h in forced_auto)
    assert all(h["line_id"] != "l5" for h in forced_auto)


def test_greek_latin_labels_and_fastapi_overrides_roundtrip(tmp_path: Path) -> None:
    proj = _sample_hanging_project(tmp_path / "api_proj")

    # Greek & Latin grammar labels + cross-refs in dictionary parser
    greek_page = Page(
        id="p_grk",
        index=1,
        image_filename="p_grk.png",
        width=600,
        height=900,
        regions=[
            TextRegion(
                id="rg",
                reading_order=0,
                region_type="paragraph",
                lines=[
                    _box_line(
                        "g1",
                        "λόγος, m. subst. verbum; cf. λέξις.",
                        80,
                        100,
                        500,
                        128,
                        0,
                        styles=[ColorSpan(offset=0, length=5, kind="bold")],
                    ),
                ],
            )
        ],
        status="ocr",
    )
    parsed_grk = parse_dictionary_entries(
        [greek_page],
        alphabet_profile="greek-polytonic",
        script_profile="cu-synodal",
    )
    assert parsed_grk["total_entries"] == 1
    grk_entry = parsed_grk["entries"][0]
    assert "m." in grk_entry["grammar_labels"]
    assert "subst." in grk_entry["grammar_labels"]
    assert any(xr["marker"] == "cf." and xr["target"] == "λέξις" for xr in grk_entry["cross_refs"])

    client = TestClient(create_app(proj.root))

    r0 = client.get("/api/project/dictionary-overrides")
    assert r0.status_code == 200
    assert r0.json()["settings"]["layout_mode"] == "auto"

    r1 = client.post(
        "/api/project/dictionary-overrides",
        json={
            "action": "force",
            "page_id": "p0",
            "line_id": "l3",
            "settings": {"layout_mode": "hanging_fit", "numbering_mode": "page"},
        },
    )
    assert r1.status_code == 200
    assert r1.json()["force_headwords"] == [["p0", "l3"]]

    r2 = client.post(
        "/api/project/dictionary-overrides",
        json={"action": "suppress", "page_id": "p0", "line_id": "l5"},
    )
    assert r2.status_code == 200

    # Omitting query params inherits saved settings + overrides
    qa_resp = client.get("/api/project/dictionary-qa")
    assert qa_resp.status_code == 200
    qa = qa_resp.json()
    assert qa["layout_mode"] == "hanging_fit"
    assert qa["override_counts"] == {"forced": 1, "suppressed": 1}
    assert qa["total_headwords"] == 3

    ent_resp = client.get("/api/project/dictionary-entries")
    assert ent_resp.status_code == 200
    ent = ent_resp.json()
    assert ent["layout_mode"] == "hanging_fit"
    assert [e["headword"] for e in ent["entries"]] == ["АЛМАЗЪ", "АРБУЗЪ", "ВИНОГРАДЪ"]
    assert len(ent["entries"][1]["lines"]) == 4

    bad_resp = client.post(
        "/api/project/dictionary-overrides",
        json={"action": "invalid_action"},
    )
    assert bad_resp.status_code == 400
