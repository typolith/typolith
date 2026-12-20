"""Tests for evidence-linked dictionary export (v2) and multi-volume merge."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from PIL import Image

from typolith.exporters import export_dictionary_json, export_dictionary_sqlite
from typolith.ir.models import ColorSpan, Page, TextLine, TextRegion
from typolith.storage.project import TypolithProject


def _make_blank_image(path: Path, size: tuple[int, int] = (1000, 2000)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (255, 255, 255)).save(path)


def _build_two_column_evidence_project(tmp_path: Path) -> TypolithProject:
    proj = TypolithProject.create_project(
        tmp_path / "ev_dict",
        name="Evidence Dictionary Test",
        script_profile="ru-prereform",
    )
    _make_blank_image(proj.pages_dir / "p001.png", (1000, 2000))
    _make_blank_image(proj.pages_dir / "p002.png", (1000, 2000))

    p1 = Page(
        id="p001",
        index=0,
        image_filename="p001.png",
        width=1000,
        height=2000,
        regions=[
            TextRegion(
                id="r_col1",
                reading_order=0,
                region_type="paragraph",
                polygon=[(100, 100), (450, 100), (450, 600), (100, 600)],
                lines=[
                    TextLine(
                        id="l1",
                        reading_order=0,
                        baseline=[(100, 140), (400, 140)],
                        polygon=[(100, 100), (400, 100), (400, 150), (100, 150)],
                        text="БЛАГОДАТЬ, ж. (греч. χάρις, εὐλογία; лат. gratia divina).",
                        conf=0.98,
                        status="verified",
                        styles=[ColorSpan(offset=0, length=9, color="#111111", kind="bold")],
                    ),
                    TextLine(
                        id="l2",
                        reading_order=1,
                        baseline=[(100, 200), (420, 200)],
                        polygon=[],
                        text="I. Милость «даръ свыше» (АЗР, IV, 500). II. Даръ,",
                        conf=0.91,
                        status="ok",
                    ),
                ],
            ),
            TextRegion(
                id="r_col2",
                reading_order=1,
                region_type="paragraph",
                polygon=[(550, 100), (900, 100), (900, 600), (550, 600)],
                lines=[
                    TextLine(
                        id="l3",
                        reading_order=0,
                        baseline=[(550, 140), (880, 140)],
                        polygon=[(550, 100), (880, 100), (880, 160), (550, 160)],
                        text="cf. с. 12, m. f. n. adj. IV, 500 (ПВЛ 6494).",
                        conf=0.87,
                        status="low_conf",
                    ),
                ],
            ),
        ],
        status="verified",
    )

    p2 = Page(
        id="p002",
        index=1,
        image_filename="p002.png",
        width=1000,
        height=2000,
        regions=[
            TextRegion(
                id="r_p2",
                reading_order=0,
                region_type="paragraph",
                polygon=[(100, 100), (500, 100), (500, 500), (100, 500)],
                lines=[
                    TextLine(
                        id="l4",
                        reading_order=0,
                        baseline=[],
                        polygon=[],
                        text="ср. еще (Остр. ев. 1056 г., л. 12).",
                        conf=0.93,
                        status="verified",
                    ),
                    TextLine(
                        id="l5",
                        reading_order=1,
                        baseline=[(100, 260), (450, 260)],
                        polygon=[(100, 220), (450, 220), (450, 280), (100, 280)],
                        text="АЗЪ, мест. 1. Я. см. БЛАГОДАТЬ.",
                        conf=0.99,
                        status="verified",
                        styles=[ColorSpan(offset=0, length=3, color="#111111", kind="bold")],
                    ),
                ],
            ),
        ],
        status="verified",
    )

    proj.manifest.pages.extend(["p001", "p002"])
    proj._write_manifest(proj.manifest)
    proj.save_page(p1)
    proj.save_page(p2)
    return proj


def test_evidence_json_v2_geometry_parallels_and_sigla(tmp_path: Path) -> None:
    proj = _build_two_column_evidence_project(tmp_path)
    out_json = tmp_path / "dict_v2.json"
    sigla_map = {
        "азр": {"canonical": "Акты Западной России", "id": "azr"},
    }
    stats = export_dictionary_json(
        proj,
        out_json,
        dict_id="testdict",
        volume="1",
        source_url_template="https://example.org/view/{page_id}",
        source_iiif_url_template="https://example.org/iiif/{image_filename}/info.json?p={index}",
        sigla_map=sigla_map,
    )
    assert stats["entries"] == 2
    payload = json.loads(out_json.read_text(encoding="utf-8"))

    # Version & v1 backward-compatible top-level keys
    assert payload["version"] == 2
    assert payload["format"] == "typolith-dictionary-json"
    assert payload["dict_id"] == "testdict"
    assert payload["volume"] == "1"
    for k in (
        "project_name",
        "script_profile",
        "alphabet_profile",
        "dehyphenated",
        "pages_count",
        "summary",
        "entries",
    ):
        assert k in payload

    # Pages table with rendered URL templates
    pages = payload["pages"]
    assert len(pages) == 2
    assert pages[0]["page_id"] == "p001"
    assert pages[0]["width"] == 1000
    assert pages[0]["height"] == 2000
    assert pages[0]["source_url"] == "https://example.org/view/p001"
    assert pages[0]["source_iiif_url"] == "https://example.org/iiif/p001.png/info.json?p=0"
    assert pages[1]["source_url"] == "https://example.org/view/p002"

    entries = payload["entries"]
    canonical_ids = [e["canonical_id"] for e in entries]
    assert len(set(canonical_ids)) == 2
    for cid in canonical_ids:
        assert cid.isascii()
        assert cid.startswith("testdict:1:")

    e_blag = entries[0]
    assert "БЛАГОДАТЬ" in e_blag["headword"]

    # entry_boxes grouped by (page_id, region_id), NOT merged across two columns
    boxes = e_blag["entry_boxes"]
    assert [(b["page_id"], b["region_id"]) for b in boxes] == [
        ("p001", "r_col1"),
        ("p001", "r_col2"),
    ]
    col1_box = boxes[0]
    assert col1_box["bbox_px"] == [100, 100, 420, 200]
    assert col1_box["bbox_norm"] == [0.1, 0.05, 0.42, 0.1]
    col2_box = boxes[1]
    assert col2_box["bbox_px"] == [550, 100, 880, 160]
    assert col2_box["bbox_norm"] == [0.55, 0.05, 0.88, 0.08]
    for b in boxes:
        assert all(0.0 <= v <= 1.0 for v in b["bbox_norm"])

    # entry_lines preserve order, fallback to baseline, None when no coords, no polygons by default
    elines = e_blag["entry_lines"]
    assert [ln["line_id"] for ln in elines] == ["l1", "l2", "l3", "l4"]
    assert elines[0]["bbox_px"] == [100, 100, 400, 150]
    assert elines[0]["conf"] == 0.98
    assert elines[0]["status"] == "verified"
    assert elines[1]["bbox_px"] == [100, 200, 420, 200]  # baseline fallback
    assert elines[3]["bbox_px"] is None
    assert elines[3]["bbox_norm"] is None
    for ln in elines:
        assert "polygon" not in ln
        assert "baseline" not in ln

    # Parallels extracted with strict false-positive guard
    pars = e_blag["parallels"]
    par_texts = {p["text"] for p in pars}
    par_langs = {(p["lang"], p["text"]) for p in pars}
    assert ("grc", "χάρις") in par_langs
    assert ("grc", "εὐλογία") in par_langs
    assert ("lat", "gratia divina") in par_langs
    for forbidden in ("I", "II", "IV", "XII", "m", "f", "n", "v", "s", "cf", "cf.", "adj", "adj.", "gen", "gen.", "ibid", "ibid.", "etc", "etc.", "vol", "vol.", "p", "p.", "pp", "pp."):
        assert forbidden not in par_texts

    # Citations parsed into sigil_raw, sigil_key, locus, sigil_resolved
    all_cits = [c for s in e_blag["senses"] for c in s["citations"]]
    by_raw = {c["sigil_raw"]: c for c in all_cits if c.get("sigil_raw")}
    assert "АЗР, IV, 500" in by_raw
    assert by_raw["АЗР, IV, 500"]["sigil_key"] == "азр"
    assert by_raw["АЗР, IV, 500"]["locus"] == "IV, 500"
    assert by_raw["АЗР, IV, 500"]["sigil_resolved"] == "Акты Западной России"
    assert by_raw["ПВЛ 6494"]["sigil_key"] == "пвл"
    assert by_raw["ПВЛ 6494"]["locus"] == "6494"
    assert by_raw["Остр. ев. 1056 г., л. 12"]["sigil_key"] == "остр. ев."
    assert by_raw["Остр. ев. 1056 г., л. 12"]["locus"] == "1056 г., л. 12"

    # include_polygons=True includes polygon & baseline
    out_poly = tmp_path / "dict_v2_poly.json"
    export_dictionary_json(proj, out_poly, include_polygons=True)
    poly_payload = json.loads(out_poly.read_text(encoding="utf-8"))
    first_ln = poly_payload["entries"][0]["entry_lines"][0]
    assert first_ln["polygon"] == [[100, 100], [400, 100], [400, 150], [100, 150]]
    assert first_ln["baseline"] == [[100, 140], [400, 140]]


def test_evidence_sqlite_v2_tables_and_fts(tmp_path: Path) -> None:
    proj = _build_two_column_evidence_project(tmp_path)
    out_db = tmp_path / "dict_v2.sqlite"
    export_dictionary_sqlite(
        proj,
        out_db,
        dict_id="testdict",
        volume="1",
        sigla_map={"азр": {"canonical": "Акты Западной России", "id": "azr"}},
    )
    conn = sqlite3.connect(out_db)
    try:
        meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
        assert meta["version"] == "2"
        assert meta["dict_id"] == "testdict"
        assert meta["volume"] == "1"

        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        for req in (
            "meta",
            "pages",
            "entries",
            "entry_boxes",
            "entry_lines",
            "parallels",
            "senses",
            "citations",
            "cross_refs",
            "entries_fts",
        ):
            assert req in tables

        assert conn.execute("SELECT COUNT(*) FROM pages").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM entry_boxes").fetchone()[0] >= 3
        assert conn.execute("SELECT COUNT(*) FROM entry_lines").fetchone()[0] == 5
        assert conn.execute("SELECT COUNT(*) FROM parallels WHERE lang='grc'").fetchone()[0] >= 2

        entry_cols = {row[1] for row in conn.execute("PRAGMA table_info(entries)").fetchall()}
        assert {"canonical_id", "volume"} <= entry_cols

        cit_cols = {row[1] for row in conn.execute("PRAGMA table_info(citations)").fetchall()}
        assert {"sigil_raw", "sigil_key", "locus", "sigil_resolved"} <= cit_cols
        azr = conn.execute(
            "SELECT sigil_key, locus, sigil_resolved FROM citations WHERE sigil_raw='АЗР, IV, 500'"
        ).fetchone()
        assert azr == ("азр", "IV, 500", "Акты Западной России")

        fts_hits = conn.execute(
            "SELECT entry_id FROM entries_fts WHERE entries_fts MATCH 'Милость'"
        ).fetchall()
        assert len(fts_hits) == 1
    finally:
        conn.close()


def test_parse_sigil_and_parallels_guards() -> None:
    from typolith.proofread.dictionary_evidence import extract_parallels, parse_citation_sigil

    assert parse_citation_sigil("АЗР, IV, 500", {"азр": {"canonical": "Акты Западной России"}}) == {
        "sigil_raw": "АЗР, IV, 500",
        "sigil_key": "азр",
        "locus": "IV, 500",
        "sigil_resolved": "Акты Западной России",
    }
    assert parse_citation_sigil("ПВЛ 6494")["sigil_key"] == "пвл"
    assert parse_citation_sigil("ПВЛ 6494")["locus"] == "6494"
    assert parse_citation_sigil("Остр. ев. 1056 г., л. 12")["sigil_key"] == "остр. ев."
    assert parse_citation_sigil("Остр. ев. 1056 г., л. 12")["locus"] == "1056 г., л. 12"

    sample = "БЛАГОДАТЬ, ж. (греч. χάρις, εὐλογία; лат. gratia divina). I. Милость. II. Даръ, cf. с. 12, m. f. n. adj. IV, 500. XII. ibid. etc. vol. p. pp. gen."
    pars = extract_parallels(sample)
    texts = {p["text"] for p in pars}
    assert "χάρις" in texts
    assert "εὐλογία" in texts
    assert "gratia divina" in texts
    for bad in ("I", "II", "IV", "XII", "m", "f", "n", "v", "s", "cf.", "cf", "adj.", "adj", "gen.", "ibid.", "etc.", "vol.", "p.", "pp."):
        assert bad not in texts


def test_export_merged_dictionary_resolves_cross_volume_refs_and_page_collisions(tmp_path: Path) -> None:
    from typolith.exporters.dict_export import export_merged_dictionary

    p_v1 = TypolithProject.create_project(tmp_path / "v1", name="Dict Vol 1", script_profile="ru-prereform")
    _make_blank_image(p_v1.pages_dir / "p001.png", (800, 1200))
    page_v1 = Page(
        id="p001",
        index=0,
        image_filename="p001.png",
        width=800,
        height=1200,
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                region_type="paragraph",
                polygon=[(50, 50), (750, 50), (750, 400), (50, 400)],
                lines=[
                    TextLine(
                        id="l1",
                        reading_order=0,
                        baseline=[(50, 100), (700, 100)],
                        polygon=[(50, 70), (700, 70), (700, 120), (50, 120)],
                        text="АЗЪ, мест. 1. Первая буква. см. БЛАГОДАТЬ.",
                        conf=0.98,
                        status="verified",
                        styles=[ColorSpan(offset=0, length=3, color="#111111", kind="bold")],
                    ),
                ],
            )
        ],
        status="verified",
    )
    p_v1.manifest.pages.append("p001")
    p_v1._write_manifest(p_v1.manifest)
    p_v1.save_page(page_v1)

    p_v2 = TypolithProject.create_project(tmp_path / "v2", name="Dict Vol 2", script_profile="ru-prereform")
    _make_blank_image(p_v2.pages_dir / "p001.png", (800, 1200))
    page_v2 = Page(
        id="p001",
        index=0,
        image_filename="p001.png",
        width=800,
        height=1200,
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                region_type="paragraph",
                polygon=[(50, 50), (750, 50), (750, 400), (50, 400)],
                lines=[
                    TextLine(
                        id="l1",
                        reading_order=0,
                        baseline=[(50, 100), (700, 100)],
                        polygon=[(50, 70), (700, 70), (700, 120), (50, 120)],
                        text="БЛАГОДАТЬ, ж. (греч. χάρις). 1. Милость.",
                        conf=0.98,
                        status="verified",
                        styles=[ColorSpan(offset=0, length=9, color="#111111", kind="bold")],
                    ),
                ],
            )
        ],
        status="verified",
    )
    p_v2.manifest.pages.append("p001")
    p_v2._write_manifest(p_v2.manifest)
    p_v2.save_page(page_v2)

    v1_json = tmp_path / "vol1.json"
    v2_json = tmp_path / "vol2.json"
    export_dictionary_json(p_v1, v1_json, dict_id="multidict", volume="1")
    export_dictionary_json(p_v2, v2_json, dict_id="multidict", volume="2")

    merged_json = tmp_path / "merged.json"
    merged_db = tmp_path / "merged.sqlite"
    res = export_merged_dictionary(
        [v1_json, v2_json],
        out_json=merged_json,
        out_sqlite=merged_db,
        dict_id="multidict",
    )
    assert res["entries"] == 2
    assert res["pages"] == 2
    assert res["resolved_cross_refs"] >= 1

    mj = json.loads(merged_json.read_text(encoding="utf-8"))
    assert mj["version"] == 2
    page_ids = [p["page_id"] for p in mj["pages"]]
    assert len(set(page_ids)) == 2
    page_id_set = set(page_ids)

    entries_by_hw = {e["normalized_headword"]: e for e in mj["entries"]}
    assert len(entries_by_hw) == 2
    e_az = entries_by_hw["азъ"]
    e_blag = entries_by_hw["благодать"]
    assert e_az["canonical_id"] != e_blag["canonical_id"]
    assert e_az["page_id"] in page_id_set
    assert e_blag["page_id"] in page_id_set
    assert e_az["page_id"] != e_blag["page_id"]
    for b in e_az["entry_boxes"]:
        assert b["page_id"] == e_az["page_id"]
    for ln in e_az["entry_lines"]:
        assert ln["page_id"] == e_az["page_id"]

    resolved_targets = [xr.get("target_entry_id") for xr in e_az["cross_refs"]]
    assert e_blag["id"] in resolved_targets

    conn = sqlite3.connect(merged_db)
    try:
        assert conn.execute("SELECT COUNT(*) FROM pages").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0] == 2
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM cross_refs WHERE target_entry_id = ?",
                (e_blag["id"],),
            ).fetchone()[0]
            >= 1
        )
    finally:
        conn.close()


def test_cli_export_v2_and_dict_merge_smoke(tmp_path: Path) -> None:
    from typolith.cli import main as cli_main

    proj = _build_two_column_evidence_project(tmp_path)
    out_json = tmp_path / "cli_v2.json"
    out_merged = tmp_path / "cli_merged.json"
    rc1 = cli_main(
        [
            "export",
            str(proj.root),
            "--format",
            "dict-json",
            "--out",
            str(out_json),
            "--dict-id",
            "clitest",
            "--volume",
            "1",
        ]
    )
    assert rc1 == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["version"] == 2
    assert data["dict_id"] == "clitest"

    rc2 = cli_main(
        [
            "dict-merge",
            str(out_json),
            "--out-json",
            str(out_merged),
            "--dict-id",
            "clitest",
        ]
    )
    assert rc2 == 0
    mdata = json.loads(out_merged.read_text(encoding="utf-8"))
    assert mdata["version"] == 2
    assert len(mdata["entries"]) == 2
