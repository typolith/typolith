"""Tests for dictionary geometry, polytonic Greek collation, apparatus filter, and QA suite."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from typolith import cli
from typolith.api.app import create_app
from typolith.ir.models import ColorSpan, Page, TextLine, TextRegion
from typolith.proofread.dictionary import parse_dictionary_entries
from typolith.proofread.dictionary_engine import (
    audit_dictionary_quality,
    audit_numbering_continuity,
    audit_page_line_counts,
    compute_line_ink_x0,
    detect_apparatus_line_ids,
    detect_dictionary_headwords_advanced,
    fit_column_margin_offsets,
    segment_alphabet_blocks,
)
from typolith.proofread.structure import alphabet_sort_key, resolve_alphabet_profile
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


def test_compute_line_ink_x0() -> None:
    arr = np.full((60, 260), 240, dtype=np.uint8)
    # 2px dust speck at x=24..25 separated by >12px gap
    arr[18:30, 24:26] = 20
    # actual glyph stroke starts at x=42
    arr[15:35, 42:120] = 25
    assert compute_line_ink_x0(arr, (20, 10, 220, 40)) == 42
    # Empty / degenerate bounds fallback safely
    assert compute_line_ink_x0(arr, (250, 10, 250, 40)) == 250
    assert compute_line_ink_x0(arr, (30, 50, 10, 40)) == 30


def test_fit_column_margin_offsets_skewed_and_ragged() -> None:
    lh = 30.0
    slope = 0.012
    ys = [100.0 + i * 36.0 for i in range(14)]
    my = sum(ys) / len(ys)
    is_start = [i in {0, 3, 6, 9, 12} for i in range(14)]
    xs = [(100.0 if s else 116.5) + slope * (y - my) for s, y in zip(is_start, ys)]
    x1s = [x + 260.0 for x in xs]
    offs = fit_column_margin_offsets(xs, ys, x1s, lh)
    for off, start in zip(offs, is_start):
        target = 0.0 if start else 0.55
        assert abs(off - target) <= 0.15

    # Single-line ragged-right entries: all flush at margin with most lines ending well short of right edge
    ys_r = [100.0 + i * 34.0 for i in range(6)]
    xs_r = [100.0] * 6
    x1s_r = [145.0, 290.0, 288.0, 150.0, 155.0, 160.0]
    offs_r = fit_column_margin_offsets(xs_r, ys_r, x1s_r, lh)
    assert all(abs(o) <= 0.15 for o in offs_r)


def test_headwords_modes_and_suspect_flags() -> None:
    lh = 30
    lines_fit = [
        _box_line("l1", "АБАЗЪ, а, с. м.", 100, 100, 360, 130, 0),
        _box_line("l2", "продолжение первой статьи.", 117, 135, 360, 165, 1),
        _box_line("l3", "аномально сдвинута вправо БРОНЬ, и, с. ж.", 118, 170, 360, 200, 2),
        _box_line("l4", "ВѢРА, ы, с. ж.", 68, 205, 360, 235, 3),  # far_left < -0.8*lh
        _box_line("l5", "прижатая строка нижним регистром.", 100, 240, 360, 270, 4),  # flush_low
        _box_line("l6", "ГРОМЪ, а, с. м.", 100, 275, 360, 305, 5),
        _box_line("l7", "БЕГЪ, а, с. м. статья без отступа", 117, 310, 360, 340, 6),  # indent_head
    ]
    # Include all-caps indented line -> indent_head
    lines_fit[2] = _box_line("l3", "БРОНЬ, и, с. ж. пояснение", 118, 170, 360, 200, 2)
    p = Page(
        id="p001",
        index=0,
        image_filename="p001.png",
        width=600,
        height=800,
        regions=[TextRegion(id="r1", reading_order=0, region_type="paragraph", lines=lines_fit)],
        status="ocr",
    )
    entries, flags = detect_dictionary_headwords_advanced([p], layout_mode="hanging_fit")
    assert [e["headword"] for e in entries] == ["АБАЗЪ", "ВѢРА", "ГРОМЪ"]
    flag_kinds = {f["kind"] for f in flags}
    assert {"far_left", "indent_head", "flush_low"} <= flag_kinds

    # Auto mode switches to hanging_fit cleanly on bimodal margins
    entries_auto, _ = detect_dictionary_headwords_advanced([p], layout_mode="auto")
    assert [e["headword"] for e in entries_auto] == ["АБАЗЪ", "ВѢРА", "ГРОМЪ"]

    # Indent mode
    p_ind = Page(
        id="p002",
        index=1,
        image_filename="p002.png",
        width=600,
        height=800,
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                lines=[
                    _box_line("i1", "АЛМАЗЪ, а, с. м.", 122, 100, 360, 130, 0),
                    _box_line("i2", "драгоцѣнный камень.", 100, 135, 360, 165, 1),
                    _box_line("i3", "БАРХАТЪ, а, с. м.", 122, 170, 360, 200, 2),
                ],
            )
        ],
        status="ocr",
    )
    ind_entries, _ = detect_dictionary_headwords_advanced([p_ind], layout_mode="indent")
    assert [e["headword"] for e in ind_entries] == ["АЛМАЗЪ", "БАРХАТЪ"]

    # Numbered mode
    p_num = Page(
        id="p003",
        index=2,
        image_filename="p003.png",
        width=600,
        height=800,
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                lines=[
                    _box_line("n1", "1) АЗБУКА, и, с. ж.", 100, 100, 360, 130, 0),
                    _box_line("n2", "[2] БУКВА, ы, с. ж.", 100, 135, 360, 165, 1),
                ],
            )
        ],
        status="ocr",
    )
    num_entries, _ = detect_dictionary_headwords_advanced([p_num], layout_mode="numbered")
    assert [e["headword"] for e in num_entries] == ["АЗБУКА", "БУКВА"]
    assert all(e["method"] == "numbered" for e in num_entries)


def test_greek_polytonic_collation_and_detection() -> None:
    assert resolve_alphabet_profile("auto", script_profile="grc") == "greek-polytonic"
    assert (
        alphabet_sort_key("ἀγαθός", "greek-polytonic")
        < alphabet_sort_key("βίος", "greek-polytonic")
        < alphabet_sort_key("κόσμος", "greek-polytonic")
        < alphabet_sort_key("κῶμος", "greek-polytonic")
    )
    assert alphabet_sort_key("πόλις", "greek-polytonic") == alphabet_sort_key(
        "πόλισ", "greek-polytonic"
    )

    p = Page(
        id="gr1",
        index=0,
        image_filename="gr1.png",
        width=600,
        height=800,
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                lines=[
                    _box_line(
                        "g1",
                        "λόγος, ου, ὁ слово",
                        100,
                        100,
                        400,
                        126,
                        0,
                        styles=[ColorSpan(offset=0, length=5, kind="bold")],
                    ),
                    _box_line("g2", "πόλις, εως, ἡ город", 100, 130, 400, 156, 1),
                ],
            )
        ],
        status="ocr",
    )
    entries, _ = detect_dictionary_headwords_advanced([p], script_profile="grc")
    assert [e["headword"] for e in entries] == ["λόγος", "πόλις"]


def test_apparatus_exclusion() -> None:
    p = Page(
        id="p1",
        index=0,
        image_filename="p1.png",
        width=600,
        height=1000,
        regions=[
            TextRegion(
                id="r_body",
                reading_order=0,
                region_type="paragraph",
                lines=[
                    _box_line("b1", "АРБУЗЪ, а, с. м.", 80, 100, 500, 130, 0),
                    _box_line("b2", "растеніе тыквенное.", 98, 135, 500, 165, 1),
                    # Unlabelled bottom critical apparatus after large gap with small lh + marker
                    _box_line("app1", "1) cod. A арбузъ.", 80, 840, 500, 858, 2),
                    _box_line("app2", "v.l. орбузъ in Ms.", 80, 862, 500, 880, 3),
                ],
            ),
            TextRegion(
                id="r_fn",
                reading_order=1,
                region_type="footnote",
                lines=[_box_line("fn1", "Примечаніе.", 80, 910, 400, 928, 0)],
            ),
        ],
        status="ocr",
    )
    app_ids = detect_apparatus_line_ids([p])
    assert ("p1", "app1") in app_ids
    assert ("p1", "app2") in app_ids
    assert ("p1", "fn1") in app_ids
    assert ("p1", "b1") not in app_ids


def test_segment_alphabet_blocks_multi_and_anomalies() -> None:
    words_main = ["АБАТЪ", "БЕРЕГЪ", "ВЕЧЕРЪ", "ГОРОДЪ", "КНИГА"]
    words_supp = ["АРХИВЪ", "БОРЪ", "ВИНО", "ГЛАВА"]

    def _mk(idx: int, hw: str, pid: str) -> dict:
        return {
            "page_id": pid,
            "page_index": 0,
            "region_id": "r1",
            "line_id": f"l{idx}",
            "reading_order": idx,
            "headword": hw,
            "normalized": hw.lower(),
            "method": "all_caps",
            "line_text": f"{hw}, с. м.",
            "sort_key": list(alphabet_sort_key(hw, "pre-1918")),
            "out_of_order": False,
        }

    entries = [_mk(i, w, f"p{i // 3}") for i, w in enumerate(words_main)] + [
        _mk(len(words_main) + i, w, "p_supp") for i, w in enumerate(words_supp)
    ]
    res = segment_alphabet_blocks(
        entries,
        allow_multi_alphabet=True,
        page_headings={"p_supp": ["ДОПОЛНЕНІЯ"]},
    )
    assert res["block_count"] == 2
    assert res["overall_lnds_pct"] == 100.0
    assert res["anomaly_count"] == 0

    # Column swap on a single page inside block
    swapped = [
        _mk(0, "АБАТЪ", "p1"),
        _mk(1, "БЕРЕГЪ", "p1"),
        _mk(2, "ДВОРЪ", "p2"),
        _mk(3, "ДОМЪ", "p2"),
        _mk(4, "ВЕЧЕРЪ", "p2"),
        _mk(5, "ВОДА", "p2"),
        _mk(6, "ЕЛЬ", "p3"),
    ]
    res_swap = segment_alphabet_blocks(swapped, allow_multi_alphabet=True)
    assert res_swap["column_swap_suspects"] >= 2
    assert any(a["kind"] == "column_order_swap" for a in res_swap["anomalies"])


def test_numbering_continuity_page_and_sreznevsky_column() -> None:
    def _num_page(idx: int, txt: str, x0: int = 250) -> Page:
        return Page(
            id=f"p{idx}",
            index=idx,
            image_filename=f"p{idx}.png",
            width=600,
            height=800,
            regions=[
                TextRegion(
                    id="h",
                    reading_order=0,
                    region_type="page-number",
                    lines=[_box_line("n", txt, x0, 20, x0 + 80, 45, 0)],
                )
            ],
            status="ocr",
        )

    pages_p = [_num_page(i, t) for i, t in enumerate(["1", "2", "4", "4", "3"])]
    rep_p = audit_numbering_continuity(pages_p, numbering_mode="page")
    assert rep_p["missing_numbers"] == [3]
    assert len(rep_p["duplicate_numbers"]) == 1
    assert len(rep_p["reversals"]) == 1

    # Sreznevsky dual-column numbering: 1,2 | 3,4 | 7,8
    pages_col = [_num_page(i, t) for i, t in enumerate(["1 2", "3 4", "7 8"])]
    rep_col = audit_numbering_continuity(pages_col, numbering_mode="auto")
    assert rep_col["detected_mode"] == "column"
    assert rep_col["missing_numbers"] == [5, 6]


def test_audit_page_line_counts() -> None:
    def _body_page(idx: int, n_lines: int) -> Page:
        lines = [_box_line(f"l{j}", f"строка {j}", 50, 100 + j * 30, 400, 125 + j * 30, j) for j in range(n_lines)]
        return Page(
            id=f"p{idx}",
            index=idx,
            image_filename=f"p{idx}.png",
            width=600,
            height=800,
            regions=[TextRegion(id="r1", reading_order=0, lines=lines)],
            status="ocr",
        )

    pages = [_body_page(0, 12), _body_page(1, 0), _body_page(2, 1), _body_page(3, 12), _body_page(4, 11)]
    res = audit_page_line_counts(pages)
    assert res["empty_pages"] == ["p1"]
    assert res["low_line_pages"] == ["p2"]


def test_audit_dictionary_quality_on_project(tmp_path: Path) -> None:
    proj = TypolithProject.create_project(tmp_path / "dict_proj", "SreznevskyTest", script_profile="cu-synodal")
    for idx, (col_str, hw) in enumerate([("1 2", "АГНЕЦЪ"), ("3 4", "БЛАГО"), ("5 6", "ВѢРА")]):
        p = Page(
            id=f"p{idx}",
            index=idx,
            image_filename=f"p{idx}.png",
            width=600,
            height=900,
            regions=[
                TextRegion(
                    id="hdr",
                    reading_order=0,
                    region_type="page-number",
                    lines=[_box_line("num", col_str, 220, 20, 380, 44, 0)],
                ),
                TextRegion(
                    id="body",
                    reading_order=1,
                    region_type="paragraph",
                    lines=[
                        _box_line("h1", f"{hw}, м. значеніе", 80, 120, 500, 150, 0),
                        _box_line("c1", "примѣръ изъ рукописи.", 100, 156, 500, 186, 1),
                    ],
                ),
                TextRegion(
                    id="fn",
                    reading_order=2,
                    region_type="footnote",
                    lines=[_box_line("f1", "1) вар. по списку.", 80, 820, 480, 838, 0)],
                ),
            ],
            status="ocr",
        )
        proj.save_page(p)

    qa = audit_dictionary_quality(proj)
    assert qa["total_pages"] == 3
    assert qa["total_headwords"] == 3
    assert qa["overall_lnds_pct"] == 100.0
    assert qa["apparatus_lines_excluded"] == 3
    assert qa["numbering"]["detected_mode"] == "column"
    assert qa["numbering"]["issue_count"] == 0
    assert qa["page_line_counts"]["issue_count"] == 0


def test_cli_api_and_parse_dictionary_integration(tmp_path: Path, capsys, monkeypatch) -> None:
    proj = TypolithProject.create_project(tmp_path / "int_proj", "DictInt", script_profile="pre-1918")
    p = Page(
        id="p0",
        index=0,
        image_filename="p0.png",
        width=600,
        height=900,
        regions=[
            TextRegion(
                id="hdr",
                reading_order=0,
                region_type="page-number",
                lines=[_box_line("n0", "1", 280, 20, 320, 44, 0)],
            ),
            TextRegion(
                id="body",
                reading_order=1,
                region_type="paragraph",
                lines=[
                    _box_line("h1", "1) АБРИКОСЪ, а, с. м.", 80, 100, 500, 130, 0),
                    _box_line("c1", "плодъ дерева.", 100, 136, 400, 166, 1),
                    _box_line("h2", "2) БАРАБАНЪ, а, с. м.", 80, 172, 500, 202, 2),
                ],
            ),
            TextRegion(
                id="fn",
                reading_order=2,
                region_type="footnote",
                lines=[_box_line("f1", "1) вар. по изд. 1850.", 80, 820, 480, 838, 0)],
            ),
        ],
        status="ocr",
    )
    proj.save_page(p)

    parsed = parse_dictionary_entries([p], layout_mode="numbered", exclude_apparatus=True)
    assert parsed["layout_mode"] == "numbered"
    assert parsed["total_entries"] == 2
    assert parsed["apparatus_lines_excluded"] == 1

    monkeypatch.setattr(
        sys,
        "argv",
        ["typolith", "dict-audit", str(proj.root), "--qa", "--layout-mode", "numbered"],
    )
    assert cli.main() == 0
    cli_payload = json.loads(capsys.readouterr().out)
    assert cli_payload["layout_mode"] == "numbered"
    assert cli_payload["total_headwords"] == 2
    assert cli_payload["overall_lnds_pct"] == 100.0

    client = TestClient(create_app(proj.root))
    resp = client.get("/api/project/dictionary-qa", params={"layout_mode": "numbered"})
    assert resp.status_code == 200
    api_payload = resp.json()
    assert api_payload["total_headwords"] == 2
    assert api_payload["apparatus_lines_excluded"] == 1
