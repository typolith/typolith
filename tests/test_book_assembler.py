"""Tests for the universal book assembler."""

from __future__ import annotations

from typolith.exporters.book_assembler import (
    assemble_book,
    classify_page_lines,
    clean_ocr_line,
    collect_running_headers,
    fix_cyrillic_homoglyphs,
    is_running_header,
    join_book_lines,
    normalize_header_key,
)


def test_fix_cyrillic_homoglyphs():
    assert fix_cyrillic_homoglyphs("Cлово") == "Слово"
    assert fix_cyrillic_homoglyphs("рoссiи") == "россіи"
    assert fix_cyrillic_homoglyphs("XIII") == "XIII"
    assert fix_cyrillic_homoglyphs("Paris") == "Paris"
    assert fix_cyrillic_homoglyphs("http") == "http"


def test_clean_ocr_line():
    assert clean_ocr_line("***слово***") == "слово"
    assert clean_ocr_line("_слово_") == "слово"
    assert clean_ocr_line("слlово") == "слово"
    assert clean_ocr_line("словоГлава") == "слово Глава"
    assert clean_ocr_line("слово   и   дело") == "слово и дело"


def test_collect_running_headers_and_is_running_header():
    pages = []
    for i in range(1, 6):
        pages.append(
            {
                "page_num": i,
                "width": 1000,
                "height": 1000,
                "lines": [
                    {"id": "h", "text": f"Глава {i}", "bbox": [100, 20, 400, 50]},
                    {"id": "b", "text": "Основной текст", "bbox": [100, 500, 900, 540]},
                ],
            }
        )
    keys = collect_running_headers(pages, min_count=4)
    assert normalize_header_key("Глава 1") in keys
    header_line = pages[0]["lines"][0]
    body_line = pages[0]["lines"][1]
    assert is_running_header(header_line, 1000, keys) is True
    assert is_running_header(body_line, 1000, keys) is False


def test_join_book_lines():
    assert join_book_lines(["вѣ-", "рѣ"]) == "вѣрѣ"
    assert join_book_lines(["сло-", "во"]) == "слово"
    assert join_book_lines(["ѳео-", "доръ"]) == "ѳеодоръ"
    assert join_book_lines(["кое-", "что"]) == "кое-что"
    assert join_book_lines(["по-", "русски"]) == "по-русски"
    assert join_book_lines(["Троице-", "Сергіевой"]) == "Троице-Сергіевой"
    assert join_book_lines(["Санкт-", "Петербургъ"]) == "Санкт-Петербургъ"
    assert join_book_lines(["Австро-", "Венгрія"]) == "Австро-Венгрія"


def test_classify_page_lines():
    page = {
        "width": 1000,
        "height": 1000,
        "lines": [
            {"id": "b1", "text": "Основной текст", "bbox": [200, 100, 800, 140]},
            {"id": "b2", "text": "Ещё текст", "bbox": [200, 160, 800, 200]},
            {"id": "fn", "text": "1) Примечание", "bbox": [200, 900, 800, 920]},
            {"id": "mg", "text": "Пометка", "bbox": [10, 300, 60, 330]},
            {"id": "pn", "text": "12", "bbox": [480, 960, 520, 980], "region_type": "page-number"},
        ],
    }
    result = classify_page_lines(page)
    assert [l["id"] for l in result["body"]] == ["b1", "b2"]
    assert [l["id"] for l in result["footnotes"]] == ["fn"]
    assert [l["id"] for l in result["marginalia"]] == ["mg"]


def test_assemble_book():
    pages = [
        {
            "page_num": 1,
            "width": 1000,
            "height": 1000,
            "lines": [
                {"id": "h1", "text": "Глава I", "bbox": [100, 20, 400, 50]},
                {"id": "t1", "text": "Глава I", "bbox": [200, 160, 800, 200]},
                {"id": "p1", "text": "Начало текста", "bbox": [200, 220, 800, 260]},
                {"id": "p2", "text": "сло-", "bbox": [200, 280, 800, 320]},
                {"id": "p_del", "text": "мусор", "bbox": [200, 340, 800, 380]},
                {"id": "fn1", "text": "1) Примечание", "bbox": [200, 900, 800, 920]},
                {"id": "mg1", "text": "Пометка", "bbox": [10, 300, 60, 330]},
            ],
        },
        {
            "page_num": 2,
            "width": 1000,
            "height": 1000,
            "lines": [
                {"id": "h2", "text": "Глава II", "bbox": [100, 20, 400, 50]},
                {"id": "p3", "text": "во продолжение.", "bbox": [200, 160, 800, 200]},
                {"id": "p4", "text": "Глава II", "bbox": [200, 220, 800, 260]},
                {"id": "p5", "text": "Новая глава.", "bbox": [200, 280, 800, 320]},
            ],
        },
    ]
    edits = {"1": {"p1": "Начало текста", "p_del": None}}
    result = assemble_book(pages, edits=edits, slug="")
    assert result["stats"]["pages_total"] == 2
    assert result["stats"]["lines_edited"] == 1
    assert result["stats"]["lines_deleted_by_edit"] == 1
    assert result["stats"]["headers_dropped"] == 2
    assert result["stats"]["chapters_count"] == 2
    assert result["stats"]["footnotes_count"] == 1
    assert result["stats"]["marginalia_count"] == 1
    assert result["chapters"][0]["title"] == "Глава I"
    assert result["chapters"][1]["title"] == "Глава II"
    assert result["chapters"][0]["paragraphs"][0] == "Начало текста слово продолжение."
    assert result["chapters"][1]["paragraphs"][0] == "Новая глава."
    assert result["footnotes"][0]["text"] == "1) Примечание"
    assert result["marginalia"][0]["text"] == "Пометка"
