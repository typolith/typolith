"""Tests for Searchable PDF (/ActualText), ALTO 4.4, DOCX, Markdown, and PAGE XML exporters."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient
import pikepdf
import pymupdf
import pytest
from docx import Document
from lxml import etree
from PIL import Image, ImageDraw

from typolith.api.app import create_app
from typolith.exporters import export_project
from typolith.exporters.alto import ALTO_NS
from typolith.exporters.pdf import find_unicode_font, find_unicode_fonts
from typolith.exporters.tei import TEI_NS
from typolith.ir.models import ColorSpan, TextLine, TextRegion
from typolith.proofread import make_stable_entry_id
from typolith.storage.project import TypolithProject


def _build_demo_project(tmp_path: Path) -> TypolithProject:
    proj_dir = tmp_path / "book"
    proj = TypolithProject.create_project(proj_dir, name="Historical Demo", script_profile="cu-synodal")

    for p_idx, lines_spec in enumerate(
        [
            [
                ("l1", "Слꙋ́жба Гдⷭ҇и поми́лꙋй", [(0, 7, "#B22222", "rubric")]),
                ("l2", "ἀλφάβητον и дорев. ѣть", []),
            ],
            [
                ("l1", "Втора́я страница книги", [(0, 6, "#B22222", "rubric")]),
            ],
        ],
        start=1,
    ):
        img_p = tmp_path / f"src_{p_idx}.png"
        im = Image.new("RGB", (800, 300), (255, 255, 255))
        draw = ImageDraw.Draw(im)
        for row, _spec in enumerate(lines_spec):
            y0 = 30 + row * 70
            draw.rectangle((40, y0, 720, y0 + 36), fill=(25, 25, 25))
        im.save(img_p)
        proj.import_source(img_p)

        pid = f"p{p_idx:04d}"
        pg = proj.get_page(pid)
        ir_lines: list[TextLine] = []
        for row, (lid, txt, span_defs) in enumerate(lines_spec):
            y0 = 30 + row * 70
            spans = [ColorSpan(offset=o, length=ln, color=c, kind=k) for o, ln, c, k in span_defs]
            ir_lines.append(
                TextLine(
                    id=f"{pid}_{lid}",
                    reading_order=row,
                    baseline=[(40, y0 + 28), (720, y0 + 28)],
                    polygon=[(40, y0), (720, y0), (720, y0 + 36), (40, y0 + 36)],
                    text=txt,
                    conf=0.93,
                    status="verified",
                    styles=spans,
                )
            )
        pg.regions = [
            TextRegion(
                id=f"{pid}_r1",
                reading_order=0,
                region_type="paragraph",
                polygon=[(40, 20), (720, 20), (720, 200), (40, 200)],
                lines=ir_lines,
            )
        ]
        proj.save_page(pg)

    return proj


def test_searchable_pdf_actualtext_and_render_mode_3(tmp_path: Path) -> None:
    proj = _build_demo_project(tmp_path)
    out_pdf = tmp_path / "out" / "book.pdf"
    res = export_project(proj, "pdf", out_pdf, dpi=300)

    assert out_pdf.is_file()
    assert res["pages"] == 2
    assert res["words"] == 10

    # Inspect raw PDF streams for render_mode=3 (`3 Tr`) and `/ActualText`
    with pikepdf.open(out_pdf) as pdf:
        assert len(pdf.pages) == 2
        pdf.pages[0].contents_coalesce()
        stream_text = pdf.pages[0].Contents.read_bytes().decode("latin1")
        assert "3 Tr" in stream_text
        assert "/ActualText" in stream_text

    # Verify Unicode round-trip via PyMuPDF (including Church Slavonic titlo & polytonic Greek)
    doc = pymupdf.open(out_pdf)
    extracted_p1 = doc[0].get_text()
    assert "Слꙋ́жба" in extracted_p1
    assert "Гдⷭ҇и" in extracted_p1
    assert "ἀλφάβητον" in extracted_p1
    assert len(doc[0].search_for("Гдⷭ҇и")) >= 1
    assert len(doc[0].search_for("ἀλφάβητον")) >= 1
    doc.close()


def test_alto_docx_markdown_and_pagexml_exporters(tmp_path: Path) -> None:
    proj = _build_demo_project(tmp_path)

    # ALTO 4.4 ZIP
    alto_zip = tmp_path / "alto.zip"
    res_alto = export_project(proj, "alto", alto_zip)
    assert res_alto["pages"] == 2 and alto_zip.is_file()
    with zipfile.ZipFile(alto_zip) as zf:
        assert set(zf.namelist()) == {"p0001.alto.xml", "p0002.alto.xml"}
        root = etree.fromstring(zf.read("p0001.alto.xml"))
        assert root.tag == f"{{{ALTO_NS}}}alto"
        words = [el.attrib["CONTENT"] for el in root.xpath(".//a:String", namespaces={"a": ALTO_NS})]
        assert "Гдⷭ҇и" in words and "ἀλφάβητον" in words

    # DOCX with cinnabar color span
    out_docx = tmp_path / "book.docx"
    res_docx = export_project(proj, "docx", out_docx)
    assert res_docx["lines"] == 3 and out_docx.is_file()
    docx_doc = Document(str(out_docx))
    colored_runs = [
        r for p in docx_doc.paragraphs for r in p.runs if r.font.color.rgb is not None and str(r.font.color.rgb) == "B22222"
    ]
    assert any("Слꙋ́жба" in r.text for r in colored_runs)

    # Markdown with HTML rubrication
    out_md = tmp_path / "book.md"
    res_md = export_project(proj, "markdown", out_md)
    assert res_md["lines"] == 3
    md_text = out_md.read_text(encoding="utf-8")
    assert '<span style="color:#B22222">Слꙋ́жба</span>' in md_text
    assert "ἀλφάβητον" in md_text

    # PAGE XML bundle ZIP
    page_zip = tmp_path / "pagexml.zip"
    res_px = export_project(proj, "pagexml", page_zip)
    assert res_px["pages"] == 2
    with zipfile.ZipFile(page_zip) as zf:
        assert set(zf.namelist()) == {"project.typolith.json", "page/p0001.xml", "page/p0002.xml"}


def test_reprint_pdf_layout_rubric_ornaments_and_actualtext(tmp_path: Path) -> None:
    proj_dir = tmp_path / "reprint_book"
    proj = TypolithProject.create_project(proj_dir, name="Reprint Demo", script_profile="cu-synodal")

    img_p1 = tmp_path / "scan1.png"
    im = Image.new("RGB", (900, 500), (242, 232, 210))
    draw = ImageDraw.Draw(im)
    draw.rectangle((60, 280, 360, 420), fill=(35, 30, 28))
    im.save(img_p1)
    proj.import_source(img_p1)

    p1 = proj.get_page("p0001")
    p1.regions = [
        TextRegion(
            id="p0001_r1",
            reading_order=0,
            region_type="paragraph",
            polygon=[(60, 40), (420, 40), (420, 250), (60, 250)],
            lines=[
                TextLine(
                    id="p0001_l1",
                    reading_order=0,
                    baseline=[(60, 82), (420, 82)],
                    polygon=[(60, 48), (420, 48), (420, 88), (60, 88)],
                    text="Слꙋ́жба Гдⷭ҇и поми́лꙋй",
                    conf=0.96,
                    status="verified",
                    styles=[ColorSpan(offset=0, length=7, color="#A92626", kind="rubric")],
                ),
                TextLine(
                    id="p0001_l2",
                    reading_order=1,
                    baseline=[(60, 145), (210, 145)],
                    polygon=[(60, 110), (210, 110), (210, 150), (60, 150)],
                    text="Длинная строка ἀλφάβητον для подгонки ширины внутри колонки",
                    conf=0.95,
                    status="verified",
                ),
            ],
        ),
        TextRegion(
            id="p0001_orn",
            reading_order=1,
            region_type="ornament",
            polygon=[(60, 280), (360, 280), (360, 420), (60, 420)],
            lines=[],
        ),
    ]
    proj.save_page(p1)

    out_warm = tmp_path / "out" / "reprint_warm.pdf"
    res = export_project(proj, "reprint-pdf", out_warm, dpi=300, paper="warm", include_ornaments=True)
    assert out_warm.is_file()
    assert res["pages"] == 1
    assert res["lines"] == 2
    assert res["ornaments"] == 1
    assert res["paper"] == "warm"

    with pikepdf.open(out_warm) as pdf:
        assert len(pdf.pages) == 1
        pdf.pages[0].contents_coalesce()
        stream_text = pdf.pages[0].Contents.read_bytes().decode("latin1")
        assert "3 Tr" not in stream_text
        assert "/ActualText" in stream_text

    doc = pymupdf.open(out_warm)
    rect = doc[0].rect
    assert abs(rect.width - (900 * 72.0 / 300.0)) < 0.5
    assert abs(rect.height - (500 * 72.0 / 300.0)) < 0.5
    # Only the ornament graphic should be embedded, not the full-page scan
    imgs = doc[0].get_images(full=True)
    assert len(imgs) == 1
    assert imgs[0][2] == 300 and imgs[0][3] == 140
    extracted = doc[0].get_text()
    assert "Слꙋ́жба" in extracted
    assert "Гдⷭ҇и" in extracted
    assert "ἀλφάβητον" in extracted
    assert len(doc[0].search_for("Гдⷭ҇и")) >= 1
    assert len(doc[0].search_for("ἀλφάβητον")) >= 1
    doc.close()

    out_white = tmp_path / "out" / "reprint_white.pdf"
    res_w = export_project(proj, "reprint-pdf", out_white, paper="white", include_ornaments=False)
    assert res_w["paper"] == "white" and res_w["ornaments"] == 0
    doc_w = pymupdf.open(out_white)
    assert len(doc_w[0].get_images()) == 0
    doc_w.close()

    with pytest.raises(ValueError, match="Unsupported paper tone"):
        export_project(proj, "reprint-pdf", tmp_path / "bad.pdf", paper="sepia")


def test_tei_overlapping_dehyphen_lex0_and_html_reader(tmp_path: Path) -> None:
    proj_dir = tmp_path / "dict_demo"
    proj = TypolithProject.create_project(
        proj_dir, name="Dictionary Demo", script_profile="belarusian-hist"
    )
    img_p1 = tmp_path / "d1.png"
    img_p2 = tmp_path / "d2.png"
    Image.new("RGB", (900, 400), (255, 255, 255)).save(img_p1)
    Image.new("RGB", (900, 400), (255, 255, 255)).save(img_p2)
    proj.import_source(img_p1)
    proj.import_source(img_p2)

    p1 = proj.get_page("p0001")
    p1.regions = [
        TextRegion(
            id="p0001_r1",
            reading_order=0,
            region_type="paragraph",
            polygon=[(40, 20), (840, 20), (840, 340), (40, 340)],
            lines=[
                TextLine(
                    id="p0001_l0",
                    reading_order=0,
                    baseline=[(40, 40), (400, 40)],
                    polygon=[(40, 20), (400, 20), (400, 45), (40, 45)],
                    text="Прадмова да выдання",
                    conf=0.95,
                    status="verified",
                ),
                TextLine(
                    id="p0001_l1",
                    reading_order=1,
                    baseline=[(40, 90), (800, 90)],
                    polygon=[(40, 65), (800, 65), (800, 95), (40, 95)],
                    text="БОГ, назоўнік слоў-",
                    conf=0.96,
                    status="verified",
                    styles=[
                        ColorSpan(offset=0, length=8, color="#000000", kind="bold"),
                        ColorSpan(offset=5, length=8, color="#000000", kind="italic"),
                    ],
                ),
                TextLine(
                    id="p0001_l2",
                    reading_order=2,
                    baseline=[(40, 140), (500, 140)],
                    polygon=[(40, 115), (500, 115), (500, 145), (40, 145)],
                    text="нік беларускі",
                    conf=0.97,
                    status="verified",
                ),
            ],
        )
    ]
    proj.save_page(p1)

    p2 = proj.get_page("p0002")
    p2.regions = [
        TextRegion(
            id="p0002_r1",
            reading_order=0,
            region_type="paragraph",
            polygon=[(40, 20), (840, 20), (840, 240), (40, 240)],
            lines=[
                TextLine(
                    id="p0002_l1",
                    reading_order=0,
                    baseline=[(40, 80), (700, 80)],
                    polygon=[(40, 55), (700, 55), (700, 85), (40, 85)],
                    text="БОЯРИН, наз. Баярын.",
                    conf=0.96,
                    status="verified",
                    styles=[ColorSpan(offset=0, length=6, color="#000000", kind="bold")],
                ),
            ],
        )
    ]
    proj.save_page(p2)

    ns = {"t": TEI_NS}

    # 1. TEI P5 with overlapping styles and dehyphenate=True
    tei_raw = tmp_path / "raw.tei.xml"
    export_project(proj, "tei", tei_raw, dehyphenate=False)
    root_raw = etree.fromstring(tei_raw.read_bytes())
    rends = [el.attrib.get("rend", "") for el in root_raw.xpath(".//t:hi", namespaces=ns)]
    assert "bold italic" in rends

    tei_dehyph = tmp_path / "dehyph.tei.xml"
    export_project(proj, "tei", tei_dehyph, dehyphenate=True)
    root_dehyph = etree.fromstring(tei_dehyph.read_bytes())
    joined_p1 = "".join(root_dehyph.xpath(".//t:div[@n='p0001']//t:ab//text()", namespaces=ns))
    assert "слоўнік" in joined_p1

    # 2. TEI Lex-0 (raw and dehyphenated)
    lex0_path = tmp_path / "dict.lex0.tei.xml"
    res_lex0 = export_project(proj, "tei-lex0", lex0_path, dehyphenate=False)
    assert res_lex0["pages"] == 2
    assert res_lex0["entries"] == 2
    root_lex0 = etree.fromstring(lex0_path.read_bytes())
    assert len(root_lex0.xpath(".//t:encodingDesc", namespaces=ns)) == 1
    assert len(root_lex0.xpath(".//t:facsimile/t:surface/t:zone", namespaces=ns)) == 4
    entries = root_lex0.xpath(".//t:entry", namespaces=ns)
    assert len(entries) == 2
    assert entries[0].attrib["{http://www.w3.org/XML/1998/namespace}id"] == make_stable_entry_id("p0001", "p0001_l1")
    orths = ["".join(el.itertext()).strip() for el in root_lex0.xpath(".//t:entry/t:form/t:orth", namespaces=ns)]
    assert orths == ["БОГ", "БОЯРИН"]
    assert len(root_lex0.xpath(".//t:entry/t:sense", namespaces=ns)) == 2

    lex0_dehyph_path = tmp_path / "dict_dehyph.lex0.tei.xml"
    res_lex0_d = export_project(proj, "tei-lex0", lex0_dehyph_path, dehyphenate=True)
    assert res_lex0_d["entries"] == 2
    root_lex0_d = etree.fromstring(lex0_dehyph_path.read_bytes())
    sense1_txt = "".join(
        root_lex0_d.xpath(".//t:entry[@n='БОГ']/t:sense//text()", namespaces=ns)
    )
    assert "слоўнік" in sense1_txt

    # 3. Standalone offline HTML Reader ZIP
    reader_zip = tmp_path / "reader.zip"
    res_reader = export_project(proj, "html-reader", reader_zip, dehyphenate=True)
    assert res_reader["pages"] == 2
    assert res_reader["lines"] == 4
    with zipfile.ZipFile(reader_zip) as zf:
        names = set(zf.namelist())
        assert {"index.html", "data.js", "images/p0001.jpg", "images/p0002.jpg"}.issubset(names)
        html_str = zf.read("index.html").decode("utf-8")
        assert "http://" not in html_str and "https://" not in html_str
        data_js_str = zf.read("data.js").decode("utf-8")
        prefix = "window.TYPOLITH_READER_DATA = "
        assert data_js_str.startswith(prefix)
        payload = json.loads(data_js_str[len(prefix) :].rstrip(";\n "))
        assert payload["default_dehyphenate"] is True
        assert len(payload["pages"]) == 2
        assert payload["pages"][0]["lines"][1]["text"] == "БОГ, назоўнік слоў-"
        assert "слоўнік" in payload["pages"][0]["dehyphenated"][0]["text"]

    # 4. FastAPI /api/export for tei-lex0 and html-reader
    client = TestClient(create_app(project_dir=proj.root))
    r_lex0 = client.post("/api/export", json={"format": "tei-lex0", "dehyphenate": True})
    assert r_lex0.status_code == 200
    assert "dictionary.lex0.tei.xml" in r_lex0.headers.get("content-disposition", "")
    assert b"<entry" in r_lex0.content

    r_html = client.post("/api/export", json={"format": "html-reader", "dehyphenate": False})
    assert r_html.status_code == 200
    assert "offline_reader.zip" in r_html.headers.get("content-disposition", "")
    assert len(r_html.content) > 200


def test_multifont_pdf_docx_and_bundled_fonts_in_reader(tmp_path: Path) -> None:
    bundled = find_unicode_font(script_profile="cu-synodal")
    assert bundled is not None and bundled.is_file()
    fonts_pre1918 = find_unicode_fonts(script_profile="pre-1918")
    assert len(fonts_pre1918) >= 1 and all(p.is_file() for p in fonts_pre1918)

    proj_dir = tmp_path / "mixed_book"
    proj = TypolithProject.create_project(
        proj_dir, name="Mixed Scripts", script_profile="pre-1918"
    )
    img_p = tmp_path / "m1.png"
    Image.new("RGB", (1000, 420), (255, 255, 255)).save(img_p)
    proj.import_source(img_p)

    p1 = proj.get_page("p0001")
    p1.regions = [
        TextRegion(
            id="p0001_r1",
            reading_order=0,
            region_type="paragraph",
            polygon=[(40, 20), (940, 20), (940, 320), (40, 320)],
            lines=[
                TextLine(
                    id="p0001_l1",
                    reading_order=0,
                    baseline=[(40, 72), (900, 72)],
                    polygon=[(40, 40), (900, 40), (900, 80), (40, 80)],
                    text="А҆покалѵѱі́съ Бг҃ъ Гⷢ҇ла ἀπόστολος Łucja",
                    conf=0.95,
                    status="verified",
                    styles=[
                        ColorSpan(offset=0, length=12, color="#A92626", kind="rubric"),
                        ColorSpan(offset=13, length=5, color="#000000", kind="bold"),
                        ColorSpan(offset=25, length=10, color="#000000", kind="italic"),
                    ],
                )
            ],
        )
    ]
    proj.save_page(p1)

    pdf_search = tmp_path / "mixed_search.pdf"
    res_s = export_project(proj, "pdf", pdf_search, dpi=300)
    assert res_s["subsetted_font"] is True
    doc_s = pymupdf.open(pdf_search)
    txt_s = doc_s[0].get_text()
    assert "А҆покалѵѱі́съ" in txt_s
    assert "Бг҃ъ" in txt_s
    assert "Гⷢ҇ла" in txt_s
    assert "ἀπόστολος" in txt_s
    assert "Łucja" in txt_s
    doc_s.close()

    pdf_reprint = tmp_path / "mixed_reprint.pdf"
    res_r = export_project(proj, "reprint-pdf", pdf_reprint, dpi=300, paper="warm")
    assert res_r["subsetted_font"] is True
    assert res_r["fonts_embedded"] >= 1
    doc_r = pymupdf.open(pdf_reprint)
    txt_r = doc_r[0].get_text()
    assert "А҆покалѵѱі́съ" in txt_r
    assert "ἀπόστολος" in txt_r
    assert "Łucja" in txt_r
    doc_r.close()

    # Offline HTML Reader embeds bundled WOFF2 fonts & @font-face cleanly
    reader_zip = tmp_path / "mixed_reader.zip"
    export_project(proj, "html-reader", reader_zip)
    with zipfile.ZipFile(reader_zip) as zf:
        names = set(zf.namelist())
        assert "fonts/PonomarUnicode.woff2" in names
        html_str = zf.read("index.html").decode("utf-8")
        assert "@font-face" in html_str
        assert "Ponomar Unicode" in html_str
        assert "http://" not in html_str and "https://" not in html_str

    # DOCX on pre-1918 assigns Ponomar Unicode for Church Slavonic words per-run
    out_docx = tmp_path / "mixed.docx"
    export_project(proj, "docx", out_docx)
    d = Document(str(out_docx))
    ponomar_runs = [
        r for p in d.paragraphs for r in p.runs if r.font.name == "Ponomar Unicode"
    ]
    noto_runs = [
        r for p in d.paragraphs for r in p.runs if r.font.name == "Noto Serif"
    ]
    assert any("А҆покалѵѱі́съ" in r.text or "Бг҃ъ" in r.text or "Гⷢ҇ла" in r.text for r in ponomar_runs)
    assert any("ἀπόστολος" in r.text for r in noto_runs)
    assert not any("ἀπόστολος" in r.text for r in ponomar_runs)
    from docx.oxml.ns import qn

    for r in noto_runs:
        rfonts = r._element.rPr.find(qn("w:rFonts"))
        assert rfonts is not None and rfonts.get(qn("w:ascii")) == "Noto Serif"


def test_searchable_pdf_preserves_lines_and_markdown_alto_train_bundle_fixes(tmp_path: Path) -> None:
    proj = _build_demo_project(tmp_path)

    # Searchable PDF should keep words on one extracted line per TextLine instead of 1 word per line
    out_pdf = tmp_path / "lines.pdf"
    export_project(proj, "pdf", out_pdf, dpi=300)
    doc = pymupdf.open(out_pdf)
    extracted = doc[0].get_text("text").strip().splitlines()
    doc.close()
    assert len(extracted) == 2
    assert "Слꙋ́жба Гдⷭ҇и поми́лꙋй" in extracted[0]

    # Markdown trailing space stays outside bold delimiters
    from typolith.exporters.markdown import format_line_markdown

    ln = TextLine(
        id="p0001_l9",
        reading_order=0,
        text="слово далее",
        styles=[ColorSpan(offset=0, length=6, color="#000000", kind="bold")],
    )
    assert format_line_markdown(ln) == "**слово** далее"

    # ALTO emits Illustration & GraphicalElement for line-less ornament and separator regions
    pg1 = proj.get_page("p0001")
    pg1.regions.extend(
        [
            TextRegion(
                id="p0001_orn",
                reading_order=1,
                region_type="ornament",
                polygon=[(20, 200), (120, 200), (120, 260), (20, 260)],
                lines=[],
            ),
            TextRegion(
                id="p0001_sep",
                reading_order=2,
                region_type="separator",
                polygon=[(400, 10), (404, 10), (404, 280), (400, 280)],
                lines=[],
            ),
        ]
    )
    proj.save_page(pg1)
    alto_zip = tmp_path / "alto_struct.zip"
    export_project(proj, "alto", alto_zip, page_ids=["p0001"])
    with zipfile.ZipFile(alto_zip) as zf:
        root = etree.fromstring(zf.read("p0001.alto.xml"))
        assert len(root.xpath(".//a:Illustration", namespaces={"a": ALTO_NS})) == 1
        assert len(root.xpath(".//a:GraphicalElement", namespaces={"a": ALTO_NS})) == 1

    # Train bundle respects page_ids filtering
    train_zip = tmp_path / "train_p1.zip"
    res_t = export_project(proj, "train-bundle", train_zip, page_ids=["p0001"], only_verified=True)
    assert res_t["train_pages"] == ["p0001"] and res_t["val_pages"] == []


def test_reprint_pdf_bold_stroke_and_mixed_font_cluster_split(tmp_path: Path) -> None:
    import re
    from typolith.exporters.pdf import _load_font_cmap, _split_token_by_font

    fonts = find_unicode_fonts(script_profile="belarusian-hist")
    assert fonts and fonts[0].name == "NotoSerif-Regular.ttf"
    assert not any(tok in fp.name for fp in fonts for tok in ("Ponomar", "Monomakh", "Triodion"))
    cmaps = [_load_font_cmap(fp) for fp in fonts]
    parts = _split_token_by_font("глꙋбокихˢ", fonts, cmaps, prefer_primary_clusters=True)
    assert parts == [("глꙋбокихˢ", 0)]

    proj_dir = tmp_path / "hsbm_reprint"
    proj = TypolithProject.create_project(
        proj_dir, name="HSBM Reprint Regression", script_profile="belarusian-hist"
    )
    img_p = tmp_path / "hsbm1.png"
    Image.new("RGB", (900, 320), (255, 255, 255)).save(img_p)
    proj.import_source(img_p)

    pg = proj.get_page("p0001")
    pg.regions = [
        TextRegion(
            id="p0001_r1",
            reading_order=0,
            region_type="paragraph",
            polygon=[(40, 20), (840, 20), (840, 240), (40, 240)],
            lines=[
                TextLine(
                    id="p0001_l1",
                    reading_order=0,
                    baseline=[(40, 82), (820, 82)],
                    polygon=[(40, 40), (820, 40), (820, 88), (40, 88)],
                    text="Безодня наз. завше по водахъ глꙋбокихˢ огнѧ вѣчного",
                    conf=0.98,
                    status="verified",
                    styles=[
                        ColorSpan(offset=0, length=7, color="#000000", kind="bold"),
                        ColorSpan(offset=8, length=4, color="#000000", kind="italic"),
                    ],
                )
            ],
        )
    ]
    proj.save_page(pg)

    out_pdf = tmp_path / "hsbm_reprint.pdf"
    export_project(proj, "reprint-pdf", out_pdf, dpi=300, paper="white")
    assert out_pdf.is_file()

    doc = pymupdf.open(out_pdf)
    embedded_fonts = [f[3] for pg in doc for f in pg.get_fonts()]
    assert not any(tok in fn for fn in embedded_fonts for tok in ("Ponomar", "Monomakh", "Triodion"))
    extracted = doc[0].get_text("text")
    assert "Безодня" in extracted
    assert "глꙋбокихˢ" in extracted
    assert "огнѧ" in extracted
    assert "вѣчного" in extracted
    doc.close()

    with pikepdf.open(out_pdf) as pdf:
        pdf.pages[0].contents_coalesce()
        stream_text = pdf.pages[0].Contents.read_bytes().decode("latin1")
        stroke_widths = [float(w) for w in re.findall(r"\b2\s+Tr\s+(\d*(?:\.\d+)?)\s+w\b", stream_text)]
        assert stroke_widths and max(stroke_widths) <= 0.8


def test_superscript_in_markdown_and_reprint_pdf(tmp_path: Path) -> None:
    from typolith.exporters.markdown import format_line_markdown

    ln_sup = TextLine(
        id="p0001_lsup",
        reading_order=0,
        text="слово1 далее",
        styles=[
            ColorSpan(offset=5, length=1, color="#5B4B8A", kind="superscript"),
            ColorSpan(offset=0, length=6, color="#000000", kind="bold"),
        ],
    )
    assert format_line_markdown(ln_sup, include_rubric_html=True) == "**слово**<sup>**1**</sup> далее"
    assert format_line_markdown(ln_sup, include_rubric_html=False) == "**слово****1** далее"

    proj_dir = tmp_path / "sup_reprint"
    proj = TypolithProject.create_project(proj_dir, name="Sup Reprint", script_profile="pre-1918")
    img_p = tmp_path / "sup1.png"
    Image.new("RGB", (900, 300), (255, 255, 255)).save(img_p)
    proj.import_source(img_p)

    pg = proj.get_page("p0001")
    pg.regions = [
        TextRegion(
            id="p0001_r1",
            reading_order=0,
            region_type="paragraph",
            polygon=[(40, 20), (800, 20), (800, 120), (40, 120)],
            lines=[
                TextLine(
                    id="p0001_l1",
                    reading_order=0,
                    baseline=[(40, 80), (800, 80)],
                    polygon=[(40, 40), (800, 40), (800, 90), (40, 90)],
                    text="Примечание1 текст",
                    conf=0.97,
                    status="verified",
                    styles=[ColorSpan(offset=10, length=1, color="#5B4B8A", kind="superscript")],
                )
            ],
        )
    ]
    proj.save_page(pg)

    out_pdf = tmp_path / "sup_reprint.pdf"
    export_project(proj, "reprint-pdf", out_pdf, dpi=300, paper="white")
    assert out_pdf.is_file()

    doc = pymupdf.open(out_pdf)
    text_dict = doc[0].get_text("dict")
    doc.close()

    spans = [
        sp
        for blk in text_dict.get("blocks", [])
        for line in blk.get("lines", [])
        for sp in line.get("spans", [])
        if sp.get("text", "").strip()
    ]
    norm_spans = [sp for sp in spans if "Примечание" in sp["text"]]
    sup_spans = [sp for sp in spans if "1" in sp["text"] and "Примечание" not in sp["text"]]
    assert norm_spans and sup_spans
    assert sup_spans[0]["size"] < norm_spans[0]["size"]
    assert sup_spans[0]["origin"][1] < norm_spans[0]["origin"][1]


