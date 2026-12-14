"""Reference regression stress-book fixture and end-to-end lifecycle verifier."""

from __future__ import annotations

import inspect
import random
import shutil
import zipfile
from pathlib import Path
from typing import Any

from lxml import etree
from PIL import Image, ImageDraw

from typolith.engines.field_gate import scan_project_field_gate
from typolith.exporters import export_project
from typolith.ir.models import ColorSpan, Page, ReviewSpan, TextLine, TextRegion
from typolith.proofread.edit_journal import (
    begin_journal_op,
    rollback_journal_op,
    snapshot_line_full,
)
from typolith.storage.portable import (
    export_portable_backup_zip,
    restore_portable_backup_zip,
)
from typolith.storage.project import TypolithProject

STRESS_BOOK_ELEMENTS: tuple[str, ...] = (
    "drop_capital",
    "superscript_under_pokrytie",
    "rubric",
    "footnote",
    "catchword",
    "parallel_columns",
    "trilingual_line",
    "cross_page_article",
    "merged_table_cells",
    "intentional_typo",
    "lacuna",
)


def _mk(cls: Any, **kw: Any) -> Any:
    try:
        params = inspect.signature(cls.__init__).parameters
    except (TypeError, ValueError):
        return cls(**kw)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return cls(**kw)
    filtered = {k: v for k, v in kw.items() if k in params}
    try:
        return cls(**filtered)
    except TypeError:
        return cls(**kw)


def _poly(x0: int, y0: int, x1: int, y1: int) -> list[tuple[int, int]]:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _line(
    uid: str,
    text: str,
    polygon: list[tuple[int, int]],
    baseline: list[tuple[int, int]],
    *,
    status: str = "ok",
    conf: float = 0.9,
    styles: list[Any] | None = None,
    review_spans: list[Any] | None = None,
) -> Any:
    return _mk(
        TextLine,
        id=uid,
        text=text,
        polygon=polygon,
        baseline=baseline,
        status=status,
        conf=conf,
        styles=list(styles or []),
        review_spans=list(review_spans or []),
    )


def _region(
    rid: str,
    rtype: str,
    polygon: list[tuple[int, int]],
    lines: list[Any],
    *,
    reading_order: int = 1,
) -> Any:
    return _mk(
        TextRegion,
        id=rid,
        region_type=rtype,
        polygon=polygon,
        reading_order=reading_order,
        lines=lines,
    )


def _page_ids(proj: Any) -> list[str]:
    pages = getattr(proj.manifest, "pages", []) or []
    out: list[str] = []
    for item in pages:
        if hasattr(item, "id"):
            out.append(str(item.id))
        elif isinstance(item, dict):
            out.append(str(item.get("id")))
        else:
            out.append(str(item))
    return out


def _make_page_image(path: Path, index: int) -> None:
    width, height = 1200, 1600
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    rng = random.Random(7919 + index * 131)

    cols, rows = 9, 8
    cw, ch = width // cols, height // rows
    for gy in range(rows):
        for gx in range(cols):
            level = rng.randint(50, 230)
            if index == 0 and gx < 3 and gy < 3:
                level = 20
            if index == 1 and gx >= cols - 3 and gy < 4:
                level = 20
            if index == 2 and gy >= rows - 2:
                level = 20
            draw.rectangle(
                [gx * cw, gy * ch, (gx + 1) * cw, (gy + 1) * ch],
                fill=(level, level, level),
            )

    y = 180
    while y < height - 120:
        x = 110
        bar_len = rng.randint(220, 880)
        while x + bar_len < width - 80:
            draw.rectangle([x, y, x + bar_len, y + 18], fill=(12, 12, 12))
            x += bar_len + rng.randint(30, 70)
            bar_len = rng.randint(160, 620)
        y += 42

    draw.rectangle([60, 40, width - 60, height - 40], outline=(180, 20, 20), width=6)
    rubric_colors = [(200, 140, 20), (20, 40, 180), (20, 140, 70)]
    draw.rectangle(
        [70, 280, width - 70, 330], outline=rubric_colors[index], width=5
    )
    draw.text((90, 62), f"л. {index + 1}", fill=(0, 0, 0))

    step = 90 + index * 37
    for gx in range(80, width - 80, step):
        draw.line([(gx, 130), (gx, height - 90)], fill=(70, 70, 70), width=1)
    for gy in range(140, height - 90, step):
        draw.line([(80, gy), (width - 80, gy)], fill=(70, 70, 70), width=1)

    img.save(path, format="PNG")


def _page1_regions() -> list[Any]:
    page_number = _region(
        "p1_r1",
        "page-number",
        _poly(80, 60, 300, 105),
        [
            _line(
                "p1_r1_l1",
                "л. 1",
                _poly(80, 60, 300, 105),
                [(85, 100), (295, 100)],
                conf=0.99,
            )
        ],
        reading_order=1,
    )
    drop = _region(
        "p1_drop",
        "drop-capital",
        [(80, 140), (160, 140), (160, 230), (80, 230)],
        [
            _line(
                "p1_drop_l1",
                "В",
                [(80, 140), (160, 140), (160, 230), (80, 230)],
                [(85, 220), (155, 220)],
                conf=0.98,
                styles=[
                    ColorSpan(offset=0, length=1, color="#B22222", kind="rubric")
                ],
            )
        ],
        reading_order=1,
    )
    para = _region(
        "p1_r2",
        "paragraph",
        _poly(180, 140, 1100, 560),
        [
            _line(
                "p1_r2_l1",
                "ъ начáлѣ бѣ̀ с\u2DE0\u0487лóво, и бг҃ъ с҃лнце д҃хъ",
                _poly(180, 155, 1080, 205),
                [(180, 195), (1080, 195)],
                conf=0.88,
                styles=[
                    ColorSpan(offset=0, length=8, color="#B22222", kind="rubric")
                ],
            ),
            _line(
                "p1_r2_l2",
                "Слóво — λόγος — Verbum",
                _poly(180, 215, 1080, 265),
                [(180, 255), (1080, 255)],
                conf=0.93,
                styles=[
                    ColorSpan(offset=0, length=5, color="#1F2937", kind="cs"),
                    ColorSpan(offset=8, length=5, color="#1D4ED8", kind="greek"),
                    ColorSpan(offset=16, length=6, color="#047857", kind="latin"),
                ],
            ),
            _line(
                "p1_r2_l3",
                "Словоо предвѣчное",
                _poly(180, 275, 1080, 325),
                [(180, 315), (1080, 315)],
                status="low_conf",
                conf=0.42,
                review_spans=[
                    ReviewSpan(
                        offset=0,
                        length=6,
                        severity="letter",
                        risk=0.58,
                        stratum="A",
                        candidates=["Слово"],
                    )
                ],
            ),
            _line(
                "p1_r2_l4",
                "и тма̀ егѡ̀ [...] не объѧ́тъ",
                _poly(180, 335, 1080, 385),
                [(180, 375), (1080, 375)],
                conf=0.91,
            ),
            _line(
                "p1_r2_l5",
                "АЗЪ — начало словарной статьи, переходящей на оборот-",
                _poly(180, 395, 1080, 445),
                [(180, 435), (1080, 435)],
                conf=0.94,
            ),
        ],
        reading_order=2,
    )
    footnote = _region(
        "p1_fn",
        "footnote",
        _poly(80, 1240, 900, 1290),
        [
            _line(
                "p1_fn_l1",
                "* См. параллельное чтение по списку XV в.",
                _poly(80, 1240, 900, 1290),
                [(85, 1282), (895, 1282)],
                conf=0.9,
            )
        ],
        reading_order=3,
    )
    catchword = _region(
        "p1_cw",
        "catchword",
        _poly(80, 1380, 500, 1430),
        [
            _line(
                "p1_cw_l1",
                "продолженіе",
                _poly(80, 1380, 500, 1430),
                [(85, 1422), (495, 1422)],
                conf=0.9,
            )
        ],
        reading_order=4,
    )
    return [page_number, drop, para, footnote, catchword]


def _page2_regions() -> list[Any]:
    page_number = _region(
        "p2_r1",
        "page-number",
        _poly(80, 60, 300, 105),
        [
            _line(
                "p2_r1_l1",
                "л. 2",
                _poly(80, 60, 300, 105),
                [(85, 100), (295, 100)],
                conf=0.99,
            )
        ],
        reading_order=1,
    )
    cont = _region(
        "p2_r2",
        "paragraph",
        _poly(80, 140, 1120, 220),
        [
            _line(
                "p2_r2_l1",
                "продолженіе словарной статьи на втором листе.",
                _poly(80, 160, 1120, 210),
                [(85, 205), (1115, 205)],
                conf=0.92,
            )
        ],
        reading_order=2,
    )
    left = _region(
        "p2_r3",
        "paragraph",
        _poly(80, 300, 540, 520),
        [
            _line(
                "p2_r3_l1",
                "Бл҃же́нъ мꙋ́жъ и҆́же не и҆́де",
                _poly(80, 310, 540, 360),
                [(85, 352), (535, 352)],
                conf=0.9,
            ),
            _line(
                "p2_r3_l2",
                "на совѣ́тъ нечести́выхъ",
                _poly(80, 380, 540, 430),
                [(85, 422), (535, 422)],
                conf=0.9,
            ),
        ],
        reading_order=3,
    )
    right = _region(
        "p2_r4",
        "paragraph",
        _poly(640, 300, 1120, 520),
        [
            _line(
                "p2_r4_l1",
                "Μακάριος ἀνήρ — Beatus vir",
                _poly(640, 310, 1120, 360),
                [(645, 352), (1115, 352)],
                conf=0.9,
            ),
            _line(
                "p2_r4_l2",
                "οὐκ ἐπορεύθη — non abiit",
                _poly(640, 380, 1120, 430),
                [(645, 422), (1115, 422)],
                conf=0.9,
            ),
        ],
        reading_order=4,
    )
    return [page_number, cont, left, right]


def _page3_regions() -> list[Any]:
    page_number = _region(
        "p3_r1",
        "page-number",
        _poly(80, 60, 300, 105),
        [
            _line(
                "p3_r1_l1",
                "л. 3",
                _poly(80, 60, 300, 105),
                [(85, 100), (295, 100)],
                conf=0.99,
            )
        ],
        reading_order=1,
    )
    table = _region(
        "p3_r2",
        "table",
        _poly(80, 200, 1120, 520),
        [
            _line(
                "p3_r2_l1",
                "Объединённый заголовок [colspan=2]",
                _poly(80, 220, 1120, 270),
                [(85, 262), (1115, 262)],
                conf=0.9,
            ),
            _line(
                "p3_r2_l2",
                "а҃\t1\tПервая строка",
                _poly(80, 300, 1120, 350),
                [(85, 342), (1115, 342)],
                conf=0.9,
            ),
            _line(
                "p3_r2_l3",
                "в҃\t2\tВторая строка",
                _poly(80, 380, 1120, 430),
                [(85, 422), (1115, 422)],
                conf=0.9,
            ),
        ],
        reading_order=2,
    )
    return [page_number, table]


def build_reference_stress_book(project_dir: Path) -> dict[str, Any]:
    """Create the reference stress-book fixture project."""
    project_dir = Path(project_dir)
    proj = TypolithProject.create_project(
        project_dir, name="Reference Stress Book"
    )

    img_dir = project_dir.parent / "_tmp_stress_imgs"
    img_dir.mkdir(parents=True, exist_ok=True)
    try:
        for index in range(3):
            _make_page_image(img_dir / f"p{index + 1}.png", index)
        proj.import_source(img_dir)
    finally:
        shutil.rmtree(img_dir, ignore_errors=True)

    page_ids = _page_ids(proj)
    if len(page_ids) != 3:
        raise RuntimeError(f"Expected 3 imported pages, got {len(page_ids)}")

    builders = [_page1_regions, _page2_regions, _page3_regions]
    for index, pid in enumerate(page_ids):
        regions = builders[index]()
        page = proj.get_page(pid)
        if page is None:
            page = _mk(
                Page,
                id=pid,
                index=index,
                image_filename=f"p{index + 1}.png",
                width=1200,
                height=1600,
                status="ocr",
                regions=regions,
            )
        else:
            page.regions = regions
            page.status = "ocr"
            if not getattr(page, "width", 0):
                page.width = 1200
            if not getattr(page, "height", 0):
                page.height = 1600
        proj.save_page(page)

    p1_id, p2_id, p3_id = page_ids[0], page_ids[1], page_ids[2]
    return {
        "project_dir": str(proj.root),
        "page_ids": [p1_id, p2_id, p3_id],
        "elements": list(STRESS_BOOK_ELEMENTS),
        "typo_ref": {"page_id": p1_id, "line_id": "p1_r2_l3"},
        "layout_edit_ref": {
            "page_id": p1_id,
            "region_id": "p1_r2",
            "line_id": "p1_r2_l3",
        },
        "undo_ref": {"page_id": p1_id, "line_id": "p1_r2_l4"},
    }


def _find_line(page: Any, line_id: str) -> Any | None:
    if page is None:
        return None
    for region in getattr(page, "regions", []) or []:
        for line in getattr(region, "lines", []) or []:
            if str(getattr(line, "id", "")) == line_id:
                return line
    return None


def _require_line(page: Any, line_id: str) -> Any:
    line = _find_line(page, line_id)
    if line is None:
        raise AssertionError(f"Line not found: {line_id}")
    return line


def _find_page_with_line(project: Any, page_ids: list[str], line_id: str) -> Any:
    for pid in page_ids:
        page = project.get_page(pid)
        if _find_line(page, line_id) is not None:
            return page
    raise AssertionError(f"No page contains line: {line_id}")


def _norm_poly(points: Any) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for pt in points or []:
        if isinstance(pt, dict):
            out.append((round(float(pt.get("x"))), round(float(pt.get("y")))))
        else:
            out.append((round(float(pt[0])), round(float(pt[1]))))
    return out


def _all_text(project: Any, page_ids: list[str]) -> str:
    chunks: list[str] = []
    for pid in page_ids:
        page = project.get_page(pid)
        if page is None:
            continue
        for region in getattr(page, "regions", []) or []:
            for line in getattr(region, "lines", []) or []:
                chunks.append(str(getattr(line, "text", "") or ""))
    return "\n".join(chunks)


def _verify_elements(project: Any, page_ids: list[str]) -> list[str]:
    region_types: list[str] = []
    texts: list[str] = []
    style_kinds: set[str] = set()
    for pid in page_ids:
        page = project.get_page(pid)
        if page is None:
            continue
        for region in getattr(page, "regions", []) or []:
            region_types.append(str(getattr(region, "region_type", "")))
            for line in getattr(region, "lines", []) or []:
                texts.append(str(getattr(line, "text", "") or ""))
                for span in getattr(line, "styles", []) or []:
                    style_kinds.add(str(getattr(span, "kind", "")))
    joined = "\n".join(texts)
    found: set[str] = set()
    if "drop-capital" in region_types and any(t.strip() == "В" for t in texts):
        found.add("drop_capital")
    if "\u2de0" in joined or "\u0487" in joined:
        found.add("superscript_under_pokrytie")
    if "rubric" in style_kinds:
        found.add("rubric")
    if "footnote" in region_types:
        found.add("footnote")
    if "catchword" in region_types:
        found.add("catchword")
    if (
        region_types.count("paragraph") >= 3
        and "Бл҃же́нъ" in joined
        and "Μακάριος" in joined
    ):
        found.add("parallel_columns")
    if "λόγος" in joined and "Verbum" in joined:
        found.add("trilingual_line")
    if "переходящей на оборот-" in joined and "продолженіе" in joined:
        found.add("cross_page_article")
    if "[colspan=2]" in joined:
        found.add("merged_table_cells")
    if any(t.strip() == "Слово предвѣчное" for t in texts):
        found.add("intentional_typo")
    if "[...]" in joined:
        found.add("lacuna")
    missing = [el for el in STRESS_BOOK_ELEMENTS if el not in found]
    if missing:
        raise AssertionError(f"Missing stress-book elements: {missing}")
    return [el for el in STRESS_BOOK_ELEMENTS if el in found]


def _export_calls(project: Any, fmt: str, out_path: Path) -> list[Any]:
    return [
        lambda: export_project(project, fmt, out_path),
        lambda: export_project(project, fmt, str(out_path)),
        lambda: export_project(project=project, fmt=fmt, out_path=out_path),
        lambda: export_project(project, out_path, fmt),
        lambda: export_project(project, fmt, out_path.parent),
        lambda: export_project(project, out_path.parent, formats=[fmt]),
    ]


def _find_export_artifact(result: Any, directory: Path) -> Path | None:
    if isinstance(result, dict):
        for key in ("path", "output_path", "out_path", "file", "archive_path"):
            value = result.get(key)
            if value:
                candidate = Path(str(value))
                if candidate.exists():
                    return candidate
    if directory.exists():
        files = [p for p in directory.rglob("*") if p.is_file()]
        if files:
            files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            return files[0]
    return None


def _run_export(project: Any, fmt: str, out_path: Path) -> tuple[Path, Any]:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    formats = [fmt]
    if "-" in fmt:
        formats.append(fmt.replace("-", "_"))
    last_exc: Exception | None = None
    result: Any = None
    for candidate_fmt in formats:
        for call in _export_calls(project, candidate_fmt, out_path):
            try:
                result = call()
                last_exc = None
                break
            except Exception as exc:  # try the next calling convention
                last_exc = exc
        if last_exc is None:
            break
    if last_exc is not None and result is None:
        raise last_exc
    effective = out_path
    if not effective.exists() or not effective.is_file():
        found = _find_export_artifact(result, out_path.parent)
        if found is not None:
            effective = found
    if not effective.exists() or not effective.is_file():
        raise RuntimeError(f"Export produced no file for {fmt}: {out_path}")
    if effective != out_path:
        shutil.copyfile(effective, out_path)
        effective = out_path
    if effective.stat().st_size <= 0:
        raise RuntimeError(f"Export file is empty for {fmt}: {effective}")
    return effective, result


def _validate_pagexml(path: Path) -> None:
    with zipfile.ZipFile(path) as zf:
        if zf.testzip() is not None:
            raise AssertionError(f"Corrupt zip archive: {path}")
        xml_names = [n for n in zf.namelist() if n.lower().endswith(".xml")]
        if len(xml_names) < 3:
            raise AssertionError(
                f"Expected 3 XML files in {path}, got {len(xml_names)}"
            )
        for name in xml_names:
            etree.fromstring(zf.read(name))


def _validate_alto(path: Path) -> None:
    with zipfile.ZipFile(path) as zf:
        if zf.testzip() is not None:
            raise AssertionError(f"Corrupt zip archive: {path}")
        xml_names = [n for n in zf.namelist() if n.lower().endswith(".xml")]
        if not xml_names:
            raise AssertionError(f"No XML files in ALTO archive: {path}")
        alto_count = 0
        for name in xml_names:
            root = etree.fromstring(zf.read(name))
            tag = root.tag if isinstance(root.tag, str) else str(root.tag)
            if tag.split("}")[-1].lower() == "alto":
                alto_count += 1
        if alto_count < 1:
            raise AssertionError(f"No <alto> root elements in {path}")


def _validate_tei(path: Path) -> None:
    root = etree.fromstring(path.read_bytes())
    text = "".join(root.itertext())
    for marker in ("λόγος", "Verbum", "Слово предвѣчное"):
        if marker not in text:
            raise AssertionError(f"TEI export missing marker: {marker}")


def _validate_markdown(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise AssertionError("Markdown export is empty")
    for marker in ("Слово предвѣчное", "[...]", "λόγος", "Verbum"):
        if marker not in text:
            raise AssertionError(f"Markdown export missing marker: {marker}")


def _validate_html_reader(path: Path) -> None:
    with zipfile.ZipFile(path) as zf:
        if zf.testzip() is not None:
            raise AssertionError(f"Corrupt zip archive: {path}")
        html_names = [
            n
            for n in zf.namelist()
            if n.lower().endswith((".html", ".htm", ".xhtml"))
        ]
        if not html_names:
            raise AssertionError(f"No HTML files in reader archive: {path}")
        for name in html_names:
            content = zf.read(name).decode("utf-8", errors="ignore")
            if not content.strip():
                raise AssertionError(f"Empty HTML file: {name}")


def _validate_epub(path: Path) -> None:
    with zipfile.ZipFile(path) as zf:
        if zf.testzip() is not None:
            raise AssertionError(f"Corrupt zip archive: {path}")
        if "META-INF/container.xml" not in zf.namelist():
            raise AssertionError(f"EPUB missing META-INF/container.xml: {path}")


def _validate_docx(path: Path) -> None:
    with zipfile.ZipFile(path) as zf:
        if zf.testzip() is not None:
            raise AssertionError(f"Corrupt zip archive: {path}")
        if "word/document.xml" not in zf.namelist():
            raise AssertionError(f"DOCX missing word/document.xml: {path}")
        content = zf.read("word/document.xml").decode("utf-8", errors="ignore")
        if "Слово предвѣчное" not in content:
            raise AssertionError("DOCX document.xml missing corrected line")


def _validate_pdf(path: Path) -> None:
    with open(path, "rb") as fh:
        if not fh.read(5).startswith(b"%PDF"):
            raise AssertionError("PDF export missing %PDF header")
    try:
        import fitz  # type: ignore
    except ImportError:  # pragma: no cover
        import pymupdf as fitz  # type: ignore
    with fitz.open(path) as doc:
        if len(doc) != 3:
            raise AssertionError(f"Expected 3 PDF pages, got {len(doc)}")
        text = "".join(page.get_text() for page in doc)
    if not text.strip():
        raise AssertionError("PDF export has an empty text layer")


def run_stress_book_regression(work_dir: Path) -> dict[str, Any]:
    """Run the full import-edit-undo-gate-transfer-export lifecycle."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    steps: dict[str, Any] = {}

    info = build_reference_stress_book(work_dir / "src_project")
    proj = TypolithProject.open_project(Path(info["project_dir"]))
    page_ids = list(info["page_ids"])
    p1_id = str(info["typo_ref"]["page_id"])
    typo_line_id = str(info["typo_ref"]["line_id"])
    undo_line_id = str(info["undo_ref"]["line_id"])
    steps["import"] = {
        "project_dir": str(proj.root),
        "page_ids": page_ids,
        "elements": list(info["elements"]),
    }

    p1 = proj.get_page(p1_id)
    typo_line = _require_line(p1, typo_line_id)
    typo_line.text = "Слово предвѣчное"
    typo_line.status = "verified"
    typo_line.conf = 1.0
    typo_line.review_spans = []
    typo_line.last_edit_origin = "user"
    proj.save_page(p1)
    p1 = proj.get_page(p1_id)
    typo_line = _require_line(p1, typo_line_id)
    assert typo_line.text == "Слово предвѣчное"
    assert typo_line.status == "verified"
    steps["edit_and_verify"] = {
        "text": typo_line.text,
        "status": typo_line.status,
        "conf": float(typo_line.conf),
    }

    proj.apply_layout_patch(
        p1_id,
        line_updates=[
            {
                "line_id": typo_line_id,
                "polygon": [(190, 275), (1070, 275), (1070, 325), (190, 325)],
                "baseline": [(190, 315), (1070, 315)],
            }
        ],
    )
    p1 = proj.get_page(p1_id)
    typo_line = _require_line(p1, typo_line_id)
    assert typo_line.text == "Слово предвѣчное"
    assert typo_line.status == "verified"
    expected_poly = [(190, 275), (1070, 275), (1070, 325), (190, 325)]
    assert _norm_poly(typo_line.polygon) == expected_poly
    steps["layout_edit"] = {"polygon": expected_poly}

    p1 = proj.get_page(p1_id)
    undo_line = _require_line(p1, undo_line_id)
    orig_text = undo_line.text
    snap = snapshot_line_full(
        p1.id, undo_line, after_text="ВРЕМЕННАЯ ПРАВКА"
    )
    op_id = begin_journal_op(
        proj, origin="canon", entries=[snap], label="stress_bulk_test"
    )
    undo_line.text = "ВРЕМЕННАЯ ПРАВКА"
    proj.save_page(p1)
    reloaded = proj.get_page(p1_id)
    assert _require_line(reloaded, undo_line_id).text == "ВРЕМЕННАЯ ПРАВКА"
    rb = rollback_journal_op(proj, op_id)
    p1 = proj.get_page(p1_id)
    assert _require_line(p1, undo_line_id).text == orig_text
    restored_typo = _require_line(p1, typo_line_id)
    assert restored_typo.text == "Слово предвѣчное"
    assert restored_typo.status == "verified"
    steps["bulk_edit_and_undo"] = {
        "op_id": str(op_id),
        "orig_text": orig_text,
        "rollback_ok": bool(rb is not False),
    }

    fg = scan_project_field_gate(proj)
    assert fg["non_destructive"] is True
    summary = fg["summary"]
    assert summary["corrupt_pages"] == 0
    assert summary["exact_duplicates"] == 0
    assert summary["near_duplicates"] == 0
    img_paths = [entry.get("image_path") for entry in fg["pages"]]
    assert len(img_paths) == 3
    for img_path in img_paths:
        assert img_path and Path(img_path).is_file()
    steps["field_gate"] = {"summary": summary, "pages_scanned": fg["pages_scanned"]}

    zip_path = work_dir / "stress_book.zip"
    export_res = export_portable_backup_zip(proj, zip_path)
    shutil.rmtree(work_dir / "src_project")
    restore_res = restore_portable_backup_zip(
        zip_path, work_dir / "restored_project"
    )
    restored = TypolithProject.open_project(work_dir / "restored_project")
    restored_ids = _page_ids(restored)
    assert len(restored_ids) == 3
    diag = restored.sqlite_diagnostics()
    integrity_ok = diag.get("integrity_ok")
    if integrity_ok is None:
        integrity_ok = diag.get("integrity", diag.get("ok", True))
    assert bool(integrity_ok) is True
    restored_p1 = _find_page_with_line(restored, restored_ids, typo_line_id)
    restored_typo = _require_line(restored_p1, typo_line_id)
    assert restored_typo.text == "Слово предвѣчное"
    assert restored_typo.status == "verified"
    verified_elements = _verify_elements(restored, restored_ids)
    assert len(verified_elements) == len(STRESS_BOOK_ELEMENTS)
    steps["portable_transfer"] = {
        "zip": str(zip_path),
        "pages_count": len(restored_ids),
        "export_ok": bool(export_res.get("ok", True)),
        "restore_ok": bool(restore_res.get("ok", True)),
        "elements_verified": verified_elements,
    }

    exports_dir = work_dir / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    export_specs: list[tuple[str, str, Any]] = [
        ("pagexml", "out.zip", _validate_pagexml),
        ("alto", "alto.zip", _validate_alto),
        ("tei", "book.tei.xml", _validate_tei),
        ("markdown", "book.md", _validate_markdown),
        ("html-reader", "reader.zip", _validate_html_reader),
        ("epub3", "book.epub", _validate_epub),
        ("docx", "book.docx", _validate_docx),
        ("pdf", "book.pdf", _validate_pdf),
    ]
    exports: dict[str, Any] = {}
    for fmt, filename, validator in export_specs:
        out_path = exports_dir / filename
        effective, _result = _run_export(restored, fmt, out_path)
        if not effective.exists() or effective.stat().st_size <= 0:
            raise RuntimeError(f"Export artifact missing/empty for {fmt}")
        validator(effective)
        exports[fmt] = {
            "path": str(effective),
            "bytes": effective.stat().st_size,
        }
    assert len(exports) == 8
    steps["exports"] = {fmt: meta["bytes"] for fmt, meta in exports.items()}

    return {
        "ok": True,
        "elements": list(STRESS_BOOK_ELEMENTS),
        "steps": steps,
        "exports": exports,
    }
