"""Tests for the en-liturgical script profile and Typikon Unicode symbol support."""

from __future__ import annotations

from pathlib import Path

from typolith.engines import router
from typolith.exporters import epub3, pdf
from typolith.ir.models import Page, TextLine, TextRegion
from typolith.storage.project import TypolithProject

TYPIKON_MARKS = "\U0001f540\U0001f541\U0001f542\U0001f543\U0001f544\U0001f545"


def test_project_en_liturgical_profile_and_typikon_roundtrip(tmp_path: Path) -> None:
    proj = TypolithProject.create_project(
        tmp_path / "en_book",
        name="English Menaion",
        script_profile="cu-synodal",
    )
    updated = proj.update_manifest(script_profile="en-liturgical")
    assert updated.script_profile == "en-liturgical"

    page = Page(
        id="p0001",
        index=0,
        image_filename="p0001.png",
        width=800,
        height=1200,
        status="ocr",
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                region_type="paragraph",
                polygon=[(10, 10), (790, 10), (790, 100), (10, 100)],
                lines=[
                    TextLine(
                        id="r1_l1",
                        reading_order=0,
                        baseline=[(20, 60), (760, 60)],
                        polygon=[(20, 20), (760, 20), (760, 75), (20, 75)],
                        text=f"Sept. 1: {TYPIKON_MARKS} Indiction — ’“”†",
                        status="ok",
                    )
                ],
            )
        ],
    )
    proj.save_page(page)
    loaded = proj.get_page("p0001")
    assert loaded.regions[0].lines[0].text == f"Sept. 1: {TYPIKON_MARKS} Indiction — ’“”†"

    snap = proj.state_db.load_page_snapshot("p0001")
    assert snap is not None
    snap_page, _meta = snap
    assert snap_page.regions[0].lines[0].text == f"Sept. 1: {TYPIKON_MARKS} Indiction — ’“”†"


def test_router_en_liturgical_mapping() -> None:
    assert router.normalize_script_key("en-liturgical") == "en"
    assert router.normalize_script_key("english-liturgical") == "en"
    assert router.normalize_script_key("en") == "en"
    assert router.infer_pack_family("en-liturgical", "en_liturgical.typolith-pack") == "en_liturgical"
    assert router.infer_pack_family("", "my_en_liturgical.onnx") == "en_liturgical"
    assert router.DEFAULT_FAMILY_BY_SCRIPT["en"] == "en_liturgical"


def test_exporters_en_liturgical_fonts() -> None:
    assert epub3.language_for_profile("en-liturgical") == "en"
    epub_fonts = [p.name for p in epub3._font_paths("en-liturgical")]
    assert "NotoSerif-Regular.ttf" in epub_fonts
    assert "PonomarUnicode.ttf" in epub_fonts

    pdf_fonts = [p.name for p in pdf.find_unicode_fonts(script_profile="en-liturgical")]
    assert "NotoSerif-Regular.ttf" in pdf_fonts
    assert "PonomarUnicode.ttf" in pdf_fonts
