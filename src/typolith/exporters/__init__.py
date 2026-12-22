"""Document exporters for Typolith (Searchable PDF, ALTO 4.4, TEI P5/Lex-0, EPUB 3.3, DOCX, Markdown, HTML Reader, PAGE XML)."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .alto import build_alto_tree, export_alto
from .book_assembler import (
    assemble_book,
    classify_page_lines,
    clean_ocr_line,
    collect_running_headers,
    fix_cyrillic_homoglyphs,
    is_running_header,
    join_book_lines,
    normalize_header_key,
)
from .dict_export import (
    export_dictionary_json,
    export_dictionary_sqlite,
    export_merged_dictionary,
)
from .docx_export import export_docx
from .epub3 import export_epub3
from .html_reader import export_html_reader
from .iiif_export import export_iiif_annotations
from .markdown import export_markdown, format_line_markdown
from .pagexml_bundle import export_pagexml_bundle
from .pdf import export_reprint_pdf, export_searchable_pdf, find_unicode_font, subset_font_for_text
from .plugins import ExportPlugin, discover_export_plugins, get_export_plugin, invoke_export_plugin
from .preview import SUPPORTED_PREVIEW_FORMATS, build_page_preview
from .tei import export_tei_lex0, export_tei_xml

if TYPE_CHECKING:
    from typolith.storage.project import TypolithProject


def export_project(
    project: TypolithProject,
    fmt: str,
    out_path: Path,
    page_ids: list[str] | None = None,
    dpi: int = 300,
    font_path: Path | None = None,
    only_verified: bool = True,
    paper: str = "white",
    include_ornaments: bool = True,
    dehyphenate: bool = False,
    dictionary_mode: bool = False,
    include_polygons: bool = False,
    dict_id: str | None = None,
    volume: str | None = None,
    source_url_template: str | None = None,
    source_iiif_url_template: str | None = None,
    sigla_map: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Dispatch export across supported archival, publishing, and training formats."""
    key = fmt.strip().lower()
    if key == "pdf":
        return export_searchable_pdf(
            project,
            out_pdf=out_path,
            page_ids=page_ids,
            dpi=dpi,
            font_path=font_path,
        )
    if key in {"reprint-pdf", "reprint", "facsimile-pdf"}:
        return export_reprint_pdf(
            project,
            out_pdf=out_path,
            page_ids=page_ids,
            dpi=dpi,
            font_path=font_path,
            paper=paper,
            include_ornaments=include_ornaments,
        )
    if key == "alto":
        return export_alto(project, out_path=out_path, page_ids=page_ids)
    if key == "tei":
        return export_tei_xml(project, out_path=out_path, page_ids=page_ids, dehyphenate=dehyphenate)
    if key in {"tei-lex0", "lex0"}:
        return export_tei_lex0(project, out_path=out_path, page_ids=page_ids, dehyphenate=dehyphenate)
    if key in {"dict-json", "dictionary-json"}:
        return export_dictionary_json(
            project,
            out_path=out_path,
            page_ids=page_ids,
            dehyphenate=dehyphenate,
            include_polygons=include_polygons,
            dict_id=dict_id,
            volume=volume,
            source_url_template=source_url_template,
            source_iiif_url_template=source_iiif_url_template,
            sigla_map=sigla_map,
        )
    if key in {"dict-sqlite", "dictionary-sqlite", "sqlite"}:
        return export_dictionary_sqlite(
            project,
            out_path=out_path,
            page_ids=page_ids,
            dehyphenate=dehyphenate,
            include_polygons=include_polygons,
            dict_id=dict_id,
            volume=volume,
            source_url_template=source_url_template,
            source_iiif_url_template=source_iiif_url_template,
            sigla_map=sigla_map,
        )
    if key in {"html-reader", "html", "reader"}:
        return export_html_reader(project, out_path=out_path, page_ids=page_ids, dehyphenate=dehyphenate)
    if key == "docx":
        return export_docx(project, out_docx=out_path, page_ids=page_ids, dehyphenate=dehyphenate)
    if key in {"epub", "epub3"}:
        return export_epub3(
            project,
            out_path=out_path,
            page_ids=page_ids,
            dehyphenate=bool(dehyphenate or dictionary_mode),
            dictionary_mode=dictionary_mode,
        )
    if key in {"md", "markdown"}:
        return export_markdown(project, out_md=out_path, page_ids=page_ids, dehyphenate=dehyphenate)
    if key in {"dual-layer", "dual_layer"}:
        return export_dual_layer(project, out_path=out_path, page_ids=page_ids)
    if key in {"pagexml", "page-xml", "page"}:
        return export_pagexml_bundle(project, out_path=out_path, page_ids=page_ids)
    if key in {"iiif", "iiif-annotations", "iiif-v3"}:
        return export_iiif_annotations(project, out_path=out_path, page_ids=page_ids)
    if key in {"train-bundle", "train"}:
        from typolith.train.bundle import export_train_bundle

        return export_train_bundle(
            project,
            out_zip=out_path,
            only_verified=only_verified,
            page_ids=page_ids,
        )
    plugin = get_export_plugin(key, project_root=getattr(project, "root", None))
    if plugin is not None:
        return invoke_export_plugin(
            plugin,
            project,
            out_path,
            page_ids=page_ids,
            dpi=dpi,
            font_path=font_path,
            only_verified=only_verified,
            paper=paper,
            include_ornaments=include_ornaments,
            dehyphenate=dehyphenate,
            dictionary_mode=dictionary_mode,
        )
    raise ValueError(f"Unsupported export format: {fmt!r}")


def export_dual_layer(
    project: TypolithProject,
    *,
    out_path: Path,
    page_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Write paired diplomatic and normalized modern-search text per page to a UTF-8 file."""
    data = project.export_dual_layer_text()
    wanted = set(page_ids) if page_ids is not None else None
    blocks: list[str] = []
    pages_written = 0
    lines_written = 0
    for pg in data.get("pages", []):
        pid = str(pg.get("page_id", ""))
        if wanted is not None and pid not in wanted:
            continue
        lines = pg.get("lines", [])
        dip_lines = [str(ln.get("text") or "") for ln in lines if str(ln.get("text") or "").strip()]
        norm_lines = [
            str(ln.get("normalized_text") or "")
            for ln in lines
            if str(ln.get("normalized_text") or "").strip()
        ]
        pages_written += 1
        lines_written += len(lines)
        blocks.append(
            f"=== {pid} ===\n"
            f"[Оригинал / Original]\n"
            + ("\n".join(dip_lines) if dip_lines else "")
            + "\n\n[Современный слой / Modern]\n"
            + ("\n".join(norm_lines) if norm_lines else "")
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    text_out = "\n\n".join(blocks) + ("\n" if blocks else "")
    with tempfile.NamedTemporaryFile(
        dir=out_path.parent, prefix=f".{out_path.name}.", suffix=".tmp", delete=False
    ) as tf:
        tmp_path = Path(tf.name)
    try:
        tmp_path.write_text(text_out, encoding="utf-8")
        os.replace(tmp_path, out_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return {
        "format": "dual-layer",
        "domain_profile_id": data.get("domain_profile_id"),
        "pages": pages_written,
        "lines": lines_written,
        "out_path": str(out_path),
    }


__all__ = [
    "ExportPlugin",
    "SUPPORTED_PREVIEW_FORMATS",
    "assemble_book",
    "build_alto_tree",
    "build_page_preview",
    "classify_page_lines",
    "clean_ocr_line",
    "collect_running_headers",
    "discover_export_plugins",
    "export_alto",
    "export_dictionary_json",
    "export_dictionary_sqlite",
    "export_merged_dictionary",
    "export_docx",
    "export_dual_layer",
    "export_epub3",
    "export_html_reader",
    "export_iiif_annotations",
    "export_markdown",
    "export_pagexml_bundle",
    "export_project",
    "export_reprint_pdf",
    "export_searchable_pdf",
    "export_tei_lex0",
    "export_tei_xml",
    "find_unicode_font",
    "fix_cyrillic_homoglyphs",
    "format_line_markdown",
    "get_export_plugin",
    "invoke_export_plugin",
    "is_running_header",
    "join_book_lines",
    "normalize_header_key",
    "subset_font_for_text",
]
