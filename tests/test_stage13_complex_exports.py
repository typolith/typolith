"""Unit tests for Stage 1.3 complex-layout exporters."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from PIL import Image
from lxml import etree

from typolith.engines.dewarp import PageGeometryTransform
from typolith.exporters import (
    export_docx,
    export_epub3,
    export_iiif_annotations,
    export_markdown,
    export_project,
    export_reprint_pdf,
    export_tei_xml,
)
from typolith.exporters._complex_layout import (
    build_dropcap_stitches,
    extract_parallel_layout,
    stitch_dropcap_plain,
)
from typolith.ir.models import ColorSpan, Page, TextLine, TextRegion
from typolith.storage.pagexml import read_page_xml, write_page_xml
from typolith.storage.project import TypolithProject


def _make_project(tmp_path: Path, name: str = "Book", script_profile: str = "cu-synodal") -> TypolithProject:
    """Create a real TypolithProject with one blank RGB page image."""
    proj = TypolithProject.create_project(tmp_path / "proj", name=name, script_profile=script_profile)
    Image.new("RGB", (460, 300), (255, 255, 255)).save(proj.pages_dir / "p0001.png")
    return proj


def _line_box(x0: int, y0: int, x1: int, y1: int) -> list[tuple[int, int]]:
    """Build a rectangular polygon in reading order."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _dropcap_page() -> Page:
    host_lines = [
        TextLine(
            id="l1",
            reading_order=0,
            polygon=_line_box(100, 10, 280, 30),
            baseline=[(100, 30), (280, 30)],
            text=" ъ началѣ",
        ),
        TextLine(
            id="l2",
            reading_order=1,
            polygon=_line_box(60, 34, 280, 54),
            baseline=[(60, 54), (280, 54)],
            text="и прочее",
        ),
        TextLine(
            id="l3",
            reading_order=2,
            polygon=_line_box(60, 58, 280, 78),
            baseline=[(60, 78), (280, 78)],
            text="еще строка",
        ),
    ]
    para = TextRegion(
        id="r1",
        reading_order=1,
        region_type="paragraph",
        polygon=_line_box(60, 10, 280, 78),
        lines=host_lines,
    )
    dc_line = TextLine(
        id="l0",
        reading_order=0,
        polygon=_line_box(60, 8, 96, 30),
        text="В",
        styles=[ColorSpan(offset=0, length=1, kind="rubric")],
    )
    dc = TextRegion(
        id="r0",
        reading_order=0,
        region_type="drop-capital",
        polygon=_line_box(60, 8, 96, 30),
        lines=[dc_line],
    )
    catch = TextRegion(
        id="r_catch",
        reading_order=2,
        region_type="catchword",
        polygon=_line_box(220, 260, 280, 280),
        lines=[TextLine(id="l_catch", reading_order=0, polygon=_line_box(220, 260, 280, 280), text="Глава")],
    )
    return Page(
        id="p0001",
        index=0,
        image_filename="p0001.png",
        width=460,
        height=300,
        regions=[dc, para, catch],
    )


def _parallel_page() -> Page:
    left_texts = ["Глава̀ перваѧ ѡ", "и втораѧ", "и третиѧ", "и четвертаѧ"]
    right_texts = ["Caput primum", "et secundum", "et tertium", "et quartum"]
    ys = [20, 50, 80, 110]

    left_lines = [
        TextLine(
            id=f"L{i}",
            reading_order=i,
            polygon=_line_box(50, y, 200, y + 20),
            baseline=[(50, y + 20), (200, y + 20)],
            text=left_texts[i],
        )
        for i, y in enumerate(ys)
    ]
    right_lines = [
        TextLine(
            id=f"R{i}",
            reading_order=i,
            polygon=_line_box(260, y, 410, y + 20),
            baseline=[(260, y + 20), (410, y + 20)],
            text=right_texts[i],
        )
        for i, y in enumerate(ys)
    ]
    left = TextRegion(
        id="rL",
        reading_order=0,
        region_type="paragraph",
        polygon=_line_box(50, 20, 200, 130),
        lines=left_lines,
    )
    right = TextRegion(
        id="rR",
        reading_order=1,
        region_type="paragraph",
        polygon=_line_box(260, 20, 410, 130),
        lines=right_lines,
    )
    return Page(
        id="p0001",
        index=0,
        image_filename="p0001.png",
        width=460,
        height=300,
        regions=[left, right],
    )


def test_dropcap_stitching_and_catchword_across_exporters(tmp_path: Path) -> None:
    """Drop-cap stitches cleanly onto host word without extra space and catchwords are isolated/excluded."""
    proj = _make_project(tmp_path)
    page = _dropcap_page()
    proj.save_page(page)

    stitches = build_dropcap_stitches(page)
    assert "r0" in stitches["absorbed_region_ids"]
    info = stitches["by_host_line"]["l1"]
    assert info["letter"] == "В"
    assert stitch_dropcap_plain(info["letter"], " ъ началѣ") == "Въ началѣ"

    # PAGE XML catchword round-trip
    pxml = tmp_path / "p0001.xml"
    write_page_xml(page, pxml)
    reloaded = read_page_xml(pxml, page_id="p0001")
    assert any(r.region_type == "catchword" and r.lines[0].text == "Глава" for r in reloaded.regions)

    # TEI P5: <hi rend="...initial">В</hi>ъ началѣ + <fw type="catch">Глава</fw>, no drop-capital <ab>
    tei_path = tmp_path / "out.tei.xml"
    export_tei_xml(proj, tei_path)
    tei_text = tei_path.read_text(encoding="utf-8")
    assert 'initial">В</hi>ъ началѣ' in tei_text
    assert 'type="drop-capital"' not in tei_text
    assert '<fw type="catch"' in tei_text and ">Глава</fw>" in tei_text

    # Markdown: initial stitched, catchword excluded
    md_path = tmp_path / "out.md"
    export_markdown(proj, md_path, include_rubric_html=False)
    md_text = md_path.read_text(encoding="utf-8")
    assert "Въ началѣ" in md_text
    assert md_text.count("В") == 1
    assert "Глава" not in md_text

    # DOCX: initial stitched, catchword excluded
    from docx import Document

    docx_path = tmp_path / "out.docx"
    export_docx(proj, docx_path)
    doc = Document(str(docx_path))
    full_docx = "\n".join(p.text for p in doc.paragraphs)
    assert "Въ началѣ" in full_docx
    assert "Глава" not in full_docx

    # EPUB3: dropcap span stitched directly onto host word, catchword excluded
    epub_path = tmp_path / "out.epub"
    export_epub3(proj, epub_path)
    with zipfile.ZipFile(epub_path) as zf:
        xhtmls = [zf.read(n).decode("utf-8") for n in zf.namelist() if n.endswith(".xhtml")]
    joined_xhtml = "\n".join(xhtmls)
    assert '<span class="dropcap">В</span>ъ началѣ' in joined_xhtml
    assert "Глава" not in joined_xhtml


def test_parallel_columns_across_exporters(tmp_path: Path) -> None:
    """Parallel columns emit aligned TEI linkGrp, EPUB/DOCX/MD tables, and PDF gutter divider."""
    proj = _make_project(tmp_path)
    page = _parallel_page()
    proj.save_page(page)

    layout = extract_parallel_layout(page)
    assert layout is not None
    assert layout["columns_count"] == 2
    assert layout["consumed_region_ids"] == {"rL", "rR"}

    # TEI P5 <linkGrp type="parallel">
    tei_path = tmp_path / "par.tei.xml"
    export_tei_xml(proj, tei_path)
    root = etree.fromstring(tei_path.read_bytes())
    ns = {"t": "http://www.tei-c.org/ns/1.0", "xml": "http://www.w3.org/XML/1998/namespace"}
    seg_ids = {el.get("{http://www.w3.org/XML/1998/namespace}id") for el in root.xpath(".//t:seg", namespaces=ns)}
    links = root.xpath(".//t:linkGrp[@type='parallel']/t:link", namespaces=ns)
    assert len(links) >= 2
    for lk in links:
        refs = [tok.lstrip("#") for tok in (lk.get("target") or "").split()]
        assert len(refs) == 2
        assert all(ref in seg_ids for ref in refs)

    # EPUB3 parallel table
    epub_path = tmp_path / "par.epub"
    export_epub3(proj, epub_path)
    with zipfile.ZipFile(epub_path) as zf:
        xhtmls = [zf.read(n).decode("utf-8") for n in zf.namelist() if n.endswith(".xhtml")]
    joined_xhtml = "\n".join(xhtmls)
    assert 'class="parallel-columns"' in joined_xhtml
    assert "Caput primum" in joined_xhtml

    # DOCX aligned table
    from docx import Document

    docx_path = tmp_path / "par.docx"
    export_docx(proj, docx_path)
    doc = Document(str(docx_path))
    assert len(doc.tables) == 1
    assert len(doc.tables[0].columns) == 2
    assert "Caput primum" in doc.tables[0].rows[1].cells[1].text

    # Markdown GFM table
    md_path = tmp_path / "par.md"
    export_markdown(proj, md_path)
    md_text = md_path.read_text(encoding="utf-8")
    assert "| Колонка 1" in md_text
    assert "| Глава̀ перваѧ ѡ | Caput primum |" in md_text

    # Reprint PDF divider & metric
    pdf_path = tmp_path / "par.pdf"
    res = export_reprint_pdf(proj, pdf_path)
    assert res["parallel_pages"] == 1
    assert pdf_path.stat().st_size > 500


def test_archival_coordinates_tei_and_iiif(tmp_path: Path) -> None:
    """Rectified TEI facsimile and IIIF export map polygons back into archival coordinates."""
    proj = _make_project(tmp_path)
    line = TextLine(
        id="l1",
        reading_order=0,
        polygon=_line_box(40, 40, 140, 60),
        baseline=[(40, 60), (140, 60)],
        text="Слово",
    )
    reg = TextRegion(
        id="r1",
        reading_order=0,
        region_type="paragraph",
        polygon=_line_box(40, 40, 140, 60),
        lines=[line],
    )
    page = Page(
        id="p0001",
        index=0,
        image_filename="p0001.png",
        width=460,
        height=300,
        regions=[reg],
    )
    proj.save_page(page)

    # Known forward translation (-20, -30): inverse maps (40, 40)..(140, 60) back to (60, 70)..(160, 90)
    transform = PageGeometryTransform(
        orig_w=520,
        orig_h=640,
        out_w=460,
        out_h=300,
        homography=[[1.0, 0.0, -20.0], [0.0, 1.0, -30.0], [0.0, 0.0, 1.0]],
        applied_ops=["perspective"],
    )
    proj.geometry_backup_dir.mkdir(parents=True, exist_ok=True)
    meta_path = proj.geometry_backup_dir / "p0001.meta.json"
    meta_path.write_text(
        json.dumps({"backup_image": "p0001.orig.png", "transform": transform.to_dict()}),
        encoding="utf-8",
    )

    iiif_out = tmp_path / "annotations.json"
    result = export_project(proj, "iiif", iiif_out, page_ids=["p0001"])
    assert result["archival_pages"] == 1
    doc = json.loads(iiif_out.read_text(encoding="utf-8"))
    page_item = doc["items"][0]
    assert page_item["coordinate_space"] == "archival"
    assert page_item["canvas_width"] == 520
    assert page_item["canvas_height"] == 640

    frag = page_item["items"][0]["target"]["selector"][0]["value"]
    x0, y0, bw, bh = [int(v) for v in frag.split("=", 1)[1].split(",")]
    assert abs(x0 - 60) <= 2
    assert abs(y0 - 70) <= 2
    assert abs((x0 + bw) - 160) <= 2
    assert abs((y0 + bh) - 90) <= 2

    # TEI facsimile surface + zone points match archival coords
    tei_out = tmp_path / "archival.tei.xml"
    export_tei_xml(proj, tei_out)
    root = etree.fromstring(tei_out.read_bytes())
    ns = {"t": "http://www.tei-c.org/ns/1.0"}
    surface = root.xpath(".//t:facsimile/t:surface", namespaces=ns)[0]
    assert surface.get("type") == "archival"
    assert surface.get("lrx") == "520"
    assert surface.get("lry") == "640"
    zone_pts = surface.xpath("./t:zone/@points", namespaces=ns)[0]
    pts = [tuple(int(n) for n in pair.split(",")) for pair in zone_pts.split()]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    assert abs(min(xs) - 60) <= 2
    assert abs(min(ys) - 70) <= 2
    assert abs(max(xs) - 160) <= 2
    assert abs(max(ys) - 90) <= 2
