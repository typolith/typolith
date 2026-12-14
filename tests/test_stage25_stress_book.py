"""Stage 2.5 regression tests covering the reference stress-book full lifecycle."""

from __future__ import annotations

import zipfile
from pathlib import Path

from lxml import etree

from typolith.engines.field_gate import scan_project_field_gate
from typolith.eval.stress_book import (
    STRESS_BOOK_ELEMENTS,
    build_reference_stress_book,
    run_stress_book_regression,
)
from typolith.storage.project import TypolithProject

EXPORT_KEYS = (
    "pagexml",
    "alto",
    "tei",
    "markdown",
    "html-reader",
    "epub3",
    "docx",
    "pdf",
)


def _regions(project: TypolithProject, page_id: str) -> list:
    page = project.get_page(page_id)
    assert page is not None, f"Missing page: {page_id}"
    return list(getattr(page, "regions", None) or [])


def _lines(regions: list) -> list:
    out = []
    for region in regions:
        out.extend(getattr(region, "lines", None) or [])
    return out


def _region_types(regions: list) -> list[str]:
    return [str(getattr(region, "region_type", "")) for region in regions]


def _region_text(region: object) -> str:
    return "\n".join(
        str(getattr(line, "text", "") or "")
        for line in (getattr(region, "lines", None) or [])
    )


def _check_export_contents(exports: dict) -> None:
    pagexml = Path(exports["pagexml"]["path"])
    with zipfile.ZipFile(pagexml) as zf:
        assert zf.testzip() is None
        xml_names = [n for n in zf.namelist() if n.lower().endswith(".xml")]
        assert len(xml_names) >= 3
        for name in xml_names:
            etree.fromstring(zf.read(name))

    alto = Path(exports["alto"]["path"])
    with zipfile.ZipFile(alto) as zf:
        assert zf.testzip() is None
        alto_roots = 0
        for name in [n for n in zf.namelist() if n.lower().endswith(".xml")]:
            root = etree.fromstring(zf.read(name))
            tag = root.tag if isinstance(root.tag, str) else str(root.tag)
            if tag.split("}")[-1].lower() == "alto":
                alto_roots += 1
        assert alto_roots >= 1

    tei = Path(exports["tei"]["path"])
    root = etree.fromstring(tei.read_bytes())
    tei_text = "".join(root.itertext())
    for marker in ("λόγος", "Verbum", "Слово предвѣчное"):
        assert marker in tei_text

    markdown = Path(exports["markdown"]["path"])
    md_text = markdown.read_text(encoding="utf-8")
    for marker in ("Слово предвѣчное", "[...]", "λόγος", "Verbum"):
        assert marker in md_text

    html_reader = Path(exports["html-reader"]["path"])
    with zipfile.ZipFile(html_reader) as zf:
        assert zf.testzip() is None
        html_names = [
            n
            for n in zf.namelist()
            if n.lower().endswith((".html", ".htm", ".xhtml"))
        ]
        assert html_names
        for name in html_names:
            assert zf.read(name).decode("utf-8", errors="ignore").strip()

    epub = Path(exports["epub3"]["path"])
    with zipfile.ZipFile(epub) as zf:
        assert zf.testzip() is None
        assert "META-INF/container.xml" in zf.namelist()

    docx = Path(exports["docx"]["path"])
    with zipfile.ZipFile(docx) as zf:
        assert zf.testzip() is None
        assert "word/document.xml" in zf.namelist()
        doc_xml = zf.read("word/document.xml").decode("utf-8", errors="ignore")
        assert "Слово предвѣчное" in doc_xml

    pdf = Path(exports["pdf"]["path"])
    data = pdf.read_bytes()
    assert data.startswith(b"%PDF")
    try:
        import fitz  # type: ignore
    except ImportError:  # pragma: no cover
        import pymupdf as fitz  # type: ignore
    with fitz.open(pdf) as doc:
        assert len(doc) == 3
        assert "".join(page.get_text() for page in doc).strip()


def test_stress_book_contains_all_11_elements(tmp_path: Path) -> None:
    info = build_reference_stress_book(tmp_path / "book")
    assert set(info["elements"]) == set(STRESS_BOOK_ELEMENTS)
    assert len(STRESS_BOOK_ELEMENTS) == 11

    project = TypolithProject.open_project(Path(info["project_dir"]))
    page_ids = list(info["page_ids"])
    assert len(page_ids) == 3
    pages = [project.get_page(pid) for pid in page_ids]
    assert all(page is not None for page in pages)

    regions_by_page = [_regions(project, pid) for pid in page_ids]
    all_region_types = {
        region_type
        for regions in regions_by_page
        for region_type in _region_types(regions)
    }
    for required in ("page-number", "drop-capital", "footnote", "catchword", "table"):
        assert required in all_region_types

    p1_regions, p2_regions, p3_regions = regions_by_page

    p1_types = _region_types(p1_regions)
    assert "drop-capital" in p1_types
    assert "footnote" in p1_types
    assert "catchword" in p1_types

    p1_lines = _lines(p1_regions)
    p1_text = "\n".join(str(getattr(line, "text", "") or "") for line in p1_lines)
    assert "\u0487" in p1_text
    assert "\u2de0" in p1_text
    assert "[...]" in p1_text

    all_style_kinds = {
        str(getattr(span, "kind", ""))
        for regions in regions_by_page
        for line in _lines(regions)
        for span in (getattr(line, "styles", None) or [])
    }
    assert "rubric" in all_style_kinds

    trilingual = [
        line
        for line in p1_lines
        if "λόγος" in str(getattr(line, "text", ""))
        and "Verbum" in str(getattr(line, "text", ""))
    ]
    assert len(trilingual) == 1
    trilingual_spans = list(getattr(trilingual[0], "styles", None) or [])
    assert trilingual_spans
    assert all(type(span).__name__ == "ColorSpan" for span in trilingual_spans)
    assert {"cs", "greek", "latin"} <= {
        str(getattr(span, "kind", "")) for span in trilingual_spans
    }

    typo_lines = [
        line
        for line in p1_lines
        if "Словоо" in str(getattr(line, "text", ""))
    ]
    assert len(typo_lines) == 1
    typo = typo_lines[0]
    assert str(getattr(typo, "status", "")) == "low_conf"
    review_spans = list(getattr(typo, "review_spans", None) or [])
    assert review_spans
    assert all(type(span).__name__ == "ReviewSpan" for span in review_spans)
    assert any(
        "Слово" in (getattr(span, "candidates", None) or [])
        for span in review_spans
    )

    p2_paragraphs = [
        region
        for region in p2_regions
        if str(getattr(region, "region_type", "")) == "paragraph"
    ]
    assert len(p2_paragraphs) >= 3
    p2_text = "\n".join(_region_text(region) for region in p2_paragraphs)
    assert "Бл҃же́нъ" in p2_text
    assert "Μακάριος" in p2_text

    p3_types = _region_types(p3_regions)
    assert "table" in p3_types
    p3_text = "\n".join(_region_text(region) for region in p3_regions)
    assert "[colspan=2]" in p3_text


def test_stress_book_full_lifecycle_regression(tmp_path: Path) -> None:
    work_dir = tmp_path / "lifecycle"
    res = run_stress_book_regression(work_dir)
    assert res["ok"] is True
    assert set(res["elements"]) == set(STRESS_BOOK_ELEMENTS)

    steps = res["steps"]
    expected_steps = (
        "import",
        "edit_and_verify",
        "layout_edit",
        "bulk_edit_and_undo",
        "field_gate",
        "portable_transfer",
        "exports",
    )
    assert set(steps) == set(expected_steps)

    assert len(steps["import"]["page_ids"]) == 3
    assert set(steps["import"]["elements"]) == set(STRESS_BOOK_ELEMENTS)

    assert steps["edit_and_verify"]["text"] == "Слово предвѣчное"
    assert steps["edit_and_verify"]["status"] == "verified"
    assert float(steps["edit_and_verify"]["conf"]) == 1.0

    assert [tuple(pt) for pt in steps["layout_edit"]["polygon"]] == [
        (190, 275),
        (1070, 275),
        (1070, 325),
        (190, 325),
    ]

    bulk = steps["bulk_edit_and_undo"]
    assert bulk["rollback_ok"] is True
    assert bulk["op_id"]
    assert bulk["orig_text"]

    field_gate_step = steps["field_gate"]
    assert field_gate_step["pages_scanned"] == 3
    fg_summary = field_gate_step["summary"]
    assert fg_summary["corrupt_pages"] == 0
    assert fg_summary["exact_duplicates"] == 0
    assert fg_summary["near_duplicates"] == 0

    restored = TypolithProject.open_project(work_dir / "restored_project")
    field_gate = scan_project_field_gate(restored)
    assert field_gate["non_destructive"] is True
    assert field_gate["summary"]["corrupt_pages"] == 0
    assert field_gate["summary"]["exact_duplicates"] == 0
    assert field_gate["summary"]["near_duplicates"] == 0

    transfer = steps["portable_transfer"]
    assert transfer["export_ok"] is True
    assert transfer["restore_ok"] is True
    assert transfer["pages_count"] == 3
    assert set(transfer["elements_verified"]) == set(STRESS_BOOK_ELEMENTS)
    assert Path(transfer["zip"]).is_file()

    exports = res["exports"]
    assert set(exports) == set(EXPORT_KEYS)
    assert set(steps["exports"]) == set(EXPORT_KEYS)
    for fmt in EXPORT_KEYS:
        meta = exports[fmt]
        path = Path(meta["path"])
        assert path.is_file()
        assert meta["bytes"] > 0
        assert path.stat().st_size == meta["bytes"]
        assert steps["exports"][fmt] == meta["bytes"]

    _check_export_contents(exports)
