"""Offline tests for the missed-text and volume completeness engine."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from typolith.engines.missed_text import (
    _base_word,
    apply_missed_text_action,
    compute_volume_completeness,
    detect_page_missed_text,
    detect_project_missed_text,
    load_decisions,
)
from typolith.api.missed_text_service import (
    apply_missed_text_decision,
    run_missed_text_cli,
    scan_project_missed_text,
)
from typolith.ir.models import ColorSpan, Page, TextLine, TextRegion
from typolith.storage.project import TypolithProject


def _page(pid: str, links: list[tuple[str, str, list[list[int]], str]] | None = None, w: int = 500, h: int = 400) -> Page:
    regions: list[TextRegion] = []
    if links:
        lines = [
            TextLine(
                id=lid,
                text=text,
                polygon=[tuple(p) for p in poly],
                baseline=[(poly[0][0], poly[3][1]), (poly[1][0], poly[3][1])],
                status="verified",
            )
            for lid, text, poly, _ in links
        ]
        regions.append(TextRegion(id=f"{pid}_r", region_type="paragraph", polygon=[(1, 1), (w - 2, 1), (w - 2, h - 2), (1, h - 2)], lines=lines))
    return Page(id=pid, image_filename=f"{pid}.png", width=w, height=h, regions=regions)


def _blank(w: int = 500, h: int = 400, color: tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    return Image.new("RGB", (w, h), color)


def _rect(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], fill=(20, 20, 20)) -> list[list[int]]:
    draw.rectangle(box, fill=fill)
    x0, y0, x1, y1 = box
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _line_rect(draw: ImageDraw.ImageDraw, x: int, y: int, w: int = 90, h: int = 12) -> list[list[int]]:
    return _rect(draw, (x, y, x + w, y + h))


def test_missed_line_recall_and_false_positives() -> None:
    total = 0
    hit = 0
    false_positive = 0
    for i in range(10):
        img = _blank()
        draw = ImageDraw.Draw(img)
        spans = []
        ys = [45, 85, 125, 165, 205]
        for y in ys:
            spans.append(_line_rect(draw, 50, y, 140, 10))
            spans.append(_line_rect(draw, 260, y, 150, 10))
        if i < 8:
            y = 245 if i < 4 else 15
            x = 60 if i % 2 == 0 else 280
            truth = (x, y, x + 110, y + 12)
            draw.rectangle(truth, fill=(15, 15, 15))
        else:
            truth = None
        page = _page(f"p{i}", [(f"l{idx}", "текст", poly, "paragraph") for idx, poly in enumerate(spans)])
        cards = detect_page_missed_text(page, img)
        detections = [c for c in cards if c["kind"] in {"missed_line", "marginalia", "cinnabar"}]
        if truth is not None:
            total += 1
            if any(c["bbox"][0] <= truth[0] and c["bbox"][1] <= truth[1] and c["bbox"][2] >= truth[2] and c["bbox"][3] >= truth[3] for c in detections):
                hit += 1
        else:
            false_positive += len(detections)
    assert total == 8
    assert hit / total >= 0.90
    assert false_positive / 10 <= 0.5


def test_cinnabar_on_warm_photo_texture() -> None:
    rng = np.random.default_rng(7)
    base = np.zeros((300, 420, 3), dtype=np.uint8)
    base[:, :, 0], base[:, :, 1], base[:, :, 2] = 238, 224, 204
    base = np.clip(base.astype(np.int16) + rng.integers(-5, 6, base.shape, dtype=np.int16), 0, 255).astype(np.uint8)
    img = Image.fromarray(base)
    draw = ImageDraw.Draw(img)
    draw.rectangle((30, 120, 44, 235), fill=(146, 72, 55))
    draw.ellipse((60, 150, 82, 172), fill=(158, 81, 61))
    page = _page("cinn", w=420, h=300)
    cards = detect_page_missed_text(page, img)
    assert any(c["is_cinnabar"] and c["kind"] == "cinnabar" for c in cards)


def test_empty_block_baseline_gap_and_clipped_edge() -> None:
    img = _blank()
    draw = ImageDraw.Draw(img)
    polys = []
    for y in (40, 80, 120, 300):
        polys.append(_line_rect(draw, 100, y, 180, 10))
    page = _page("edge", [(f"b{idx}", "текст", poly, "paragraph") for idx, poly in enumerate(polys)])
    draw.rectangle((130, 200, 260, 214), fill=(10, 10, 10))
    empty_line = TextLine(id="empty1", text="", polygon=[(60, 360), (200, 360), (200, 380), (60, 380)])
    page.regions[0].lines.append(empty_line)
    draw.rectangle((60, 360, 200, 380), fill=(12, 12, 12))
    clipped = TextLine(id="clip1", text="обрезано", polygon=[(100, 340), (200, 340), (200, 352), (100, 352)])
    page.regions[0].lines.append(clipped)
    draw.rectangle((100, 340, 230, 352), fill=(8, 8, 8))

    cards = detect_page_missed_text(page, img)
    kinds = {c["kind"] for c in cards}
    assert "empty_block" in kinds
    assert "baseline_gap" in kinds
    assert any(c["kind"] == "clipped_edge" and c["target_line_id"] == "clip1" for c in cards)
    assert any(c["kind"] == "empty_block" and c["target_line_id"] == "empty1" for c in cards)


def test_repeat_frame_grouping_and_marginalia_preservation() -> None:
    pairs = []
    for i in range(3):
        img = _blank()
        draw = ImageDraw.Draw(img)
        draw.rectangle((20, 12, 299, 25), fill=(30, 30, 30))
        pairs.append((_page(f"frame{i}"), img))
    report = detect_project_missed_text(pairs)
    all_cards = report["cards"]
    assert len({c["repeat_group_id"] for c in all_cards if c["repeat_group_id"]}) >= 1
    grouped_pages = {c["page_id"] for c in all_cards if c["repeat_group_id"]}
    assert len(grouped_pages) >= 3

    img = _blank()
    draw = ImageDraw.Draw(img)
    draw.rectangle((8, 150, 25, 230), fill=(20, 20, 20))
    header_poly = _line_rect(draw, 100, 35, 100, 10)
    header_line = TextLine(id="head", text="ГЛАВА", polygon=[tuple(p) for p in header_poly], baseline=[(100, 45), (200, 45)])
    page = Page(
        id="marg",
        image_filename="marg.png",
        width=500,
        height=400,
        regions=[TextRegion(id="marg_r", region_type="header", polygon=[(90, 30), (210, 30), (210, 50), (90, 50)], lines=[header_line])],
    )
    cards = detect_project_missed_text([(page, img)])["cards"]
    assert not any(c["repeat_group_id"] for c in cards)
    assert not any(c["target_line_id"] == "head" for c in cards)
    assert any(c["kind"] == "marginalia" for c in cards)


def test_dictionary_continuity_actions_and_completeness(tmp_path: Path) -> None:
    def make_dict_page(pid: str, text: str, head: str | None = None) -> Page:
        lines = [TextLine(id=f"{pid}_l", text=text, polygon=[(50, 100), (400, 100), (400, 120), (50, 120)], baseline=[(50, 120), (400, 120)])]
        if head:
            lines.append(
                TextLine(
                    id=f"{pid}_h",
                    text=head,
                    polygon=[(50, 60), (180, 60), (180, 80), (50, 80)],
                    baseline=[(50, 80), (180, 80)],
                    styles=[ColorSpan(offset=0, length=len(head), kind="bold")],
                )
            )
        return Page(id=pid, image_filename=f"{pid}.png", width=500, height=300, regions=[TextRegion(id=f"{pid}_r", lines=lines)])

    p1 = make_dict_page("d1", "длинноеслово продолжается без точки")
    p2 = make_dict_page("d2", "продолжение текста", head="Слово")
    p3 = make_dict_page("d3", "азъ буки", head="Азъ")
    report = detect_project_missed_text([(p1, None), (p2, None), (p3, None)], is_dictionary=True)
    kinds = {c["kind"] for c in report["cards"]}
    assert "dict_cross_page" in kinds
    assert "dict_chain_break" in kinds

    class Project:
        def __init__(self) -> None:
            self.root = tmp_path
            self.calls: list[tuple] = []
            self.counter = 0

        def add_line(self, *, page_id: str, polygon, text: str = "") -> TextLine:
            self.counter += 1
            self.calls.append(("add_line", page_id, polygon))
            return TextLine(id=f"new{self.counter}", text=text, polygon=[tuple(p) for p in polygon])

        def update_line_geometry(self, *, page_id: str, line_id: str, polygon) -> None:
            self.calls.append(("update", page_id, line_id, polygon))

    project = Project()
    ocr_calls = []
    base_card = {
        "card_id": "abc",
        "page_id": "d1",
        "kind": "missed_line",
        "severity": "high",
        "bbox": [10, 10, 100, 30],
        "target_line_id": None,
        "suggested_polygon": [[10, 10], [100, 10], [100, 30], [10, 30]],
        "reason": "test",
        "ink_pixels": 12,
        "is_cinnabar": False,
        "repeat_group_id": None,
        "repeat_pages_count": 1,
        "status": "open",
    }
    res = apply_missed_text_action(project, card=dict(base_card), action="add_line", ocr_fn=lambda pid, lid: ocr_calls.append((pid, lid)))
    assert res["status"] == "add_line"
    assert ocr_calls == [("d1", "new1")]

    exp = dict(base_card, card_id="exp", target_line_id="d1_l")
    assert apply_missed_text_action(project, card=exp, action="expand")["status"] == "expand"
    assert any(call[0] == "update" for call in project.calls)

    g1 = dict(base_card, card_id="g1", repeat_group_id="rg_001")
    g2 = dict(base_card, card_id="g2", page_id="d2", repeat_group_id="rg_001")
    assert apply_missed_text_action(project, card=g1, action="graphics", apply_to_group=True, all_cards=[g1, g2])["status"] == "graphics"
    assert g2["status"] == "graphics"
    assert apply_missed_text_action(project, card=dict(base_card, card_id="ex"), action="exclude")["status"] == "excluded"
    assert apply_missed_text_action(project, card=dict(base_card, card_id="un"), action="unclear")["status"] == "unclear"
    decisions = load_decisions(project)
    assert decisions["g1"]["status"] == "graphics"
    assert decisions["g2"]["status"] == "graphics"

    cards = [dict(base_card, card_id="o", status="open"), dict(base_card, card_id="u", status="unclear"), dict(base_card, card_id="a", status="add_line")]
    comp = compute_volume_completeness(10, 100, 60, cards)
    assert comp["open_missed_count"] == 1
    assert comp["unclear_count"] == 1
    assert comp["resolved_count"] == 1
    assert comp["ready_for_handover"] is False
    assert comp["completeness_pct"] == round(100.0 * 100 / 102, 2)


def _bold_page(pid: str, words: list[str]) -> Page:
    lines: list[TextLine] = []
    y = 40
    for i, word in enumerate(words):
        poly = [(50, y), (250, y), (250, y + 16), (50, y + 16)]
        lines.append(
            TextLine(
                id=f"{pid}_l{i}",
                text=word,
                polygon=[tuple(p) for p in poly],
                baseline=[(50, y + 16), (250, y + 16)],
                styles=[ColorSpan(offset=0, length=len(word), kind="bold")],
            )
        )
        y += 60
    return Page(
        id=pid,
        image_filename=f"{pid}.png",
        width=400,
        height=400,
        regions=[
            TextRegion(
                id=f"{pid}_r",
                region_type="paragraph",
                polygon=[(1, 1), (399, 1), (399, 399), (1, 399)],
                lines=lines,
            )
        ],
    )


def test_prereform_headwords_and_end_of_page_chain_break() -> None:
    assert _base_word("Ѣсть") == "есть"
    assert _base_word("Іудея") == "иудея"
    assert _base_word("Ѳеодоръ") == "феодоръ"

    p1 = _bold_page("p1", ["Азъ", "Вѣдѣ"])
    p2 = _bold_page("p2", ["Буки"])
    report = detect_project_missed_text([(p1, None), (p2, None)], is_dictionary=True)
    breaks = [c for c in report["cards"] if c["kind"] == "dict_chain_break"]
    assert breaks
    assert any("Вѣдѣ -> Буки" in c["reason"] for c in breaks)


def _make_two_page_project(tmp_path: Path) -> tuple[TypolithProject, list[str]]:
    project = TypolithProject.create_project(tmp_path / "proj", name="DictTest")
    for i in (1, 2):
        img_path = tmp_path / f"p{i}.png"
        img = Image.new("RGB", (500, 300), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.rectangle((50, 40, 250, 52), fill=(20, 20, 20))
        draw.rectangle((80, 120, 260, 132), fill=(15, 15, 15))
        img.save(img_path)
        project.import_source(img_path)
    pids = list(project.manifest.pages)
    for pid in pids:
        page = project.get_page(pid)
        poly = [[50, 40], [250, 40], [250, 52], [50, 52]]
        line = TextLine(
            id=f"{pid}_l",
            text="текст",
            polygon=[tuple(p) for p in poly],
            baseline=[(50, 52), (250, 52)],
            status="verified",
        )
        page.regions = [
            TextRegion(
                id=f"{pid}_r",
                region_type="paragraph",
                polygon=[
                    (1, 1),
                    (page.width - 2, 1),
                    (page.width - 2, page.height - 2),
                    (1, page.height - 2),
                ],
                lines=[line],
            )
        ]
        project.save_page(page)
    return project, pids


def test_exclusion_note_persistence_and_verified_coverage(tmp_path: Path) -> None:
    project, _ = _make_two_page_project(tmp_path)
    report = scan_project_missed_text(project)
    cards = [c for c in report["cards"] if c["status"] == "open"]
    assert cards
    target = cards[0]

    res = apply_missed_text_decision(
        project, card_id=target["card_id"], action="exclude", note="stamp in margin"
    )
    comp = res["completeness"]
    assert "verified_coverage_pct" in comp
    exclusions = comp["exclusions"]
    assert exclusions
    assert any(e["note"] == "stamp in margin" for e in exclusions)

    fresh = scan_project_missed_text(project, force=True)
    fresh_card = next(c for c in fresh["cards"] if c["card_id"] == target["card_id"])
    assert fresh_card["note"] == "stamp in margin"
    assert fresh_card["status"] == "excluded"
    assert any(
        e["note"] == "stamp in margin" for e in fresh["completeness"].get("exclusions", [])
    )


def test_format_markdown_and_run_missed_text_cli(tmp_path: Path) -> None:
    project, _ = _make_two_page_project(tmp_path)
    report = scan_project_missed_text(project)
    cards = [c for c in report["cards"] if c["status"] == "open"]
    assert cards
    apply_missed_text_decision(
        project, card_id=cards[0]["card_id"], action="exclude", note="stamp in margin"
    )

    json_out = tmp_path / "out" / "report.json"
    md_out = tmp_path / "out" / "report.md"
    rc, md_text = run_missed_text_cli(
        project.root,
        is_dictionary=True,
        json_out=json_out,
        md_out=md_out,
        as_json=False,
    )
    assert rc == 0
    assert json_out.exists()
    assert md_out.exists()
    assert "Exclusions" in md_text
    assert "completeness_pct" in md_text
    assert md_out.read_text(encoding="utf-8") == md_text

    rc2, json_text = run_missed_text_cli(
        project.root, is_dictionary=True, refresh=False, as_json=True
    )
    assert rc2 == 0
    parsed = json.loads(json_text)
    assert parsed["cached"] is True

    from typolith.cli import main as cli_main

    cli_json = tmp_path / "cli_out" / "report.json"
    cli_md = tmp_path / "cli_out" / "report.md"
    assert (
        cli_main(
            [
                "missed-text",
                str(project.root),
                "--dictionary",
                "--json-out",
                str(cli_json),
                "--md-out",
                str(cli_md),
            ]
        )
        == 0
    )
    assert cli_json.exists()
    assert cli_md.exists()


def _dict_stress_page(
    pid: str,
    *,
    top_bar: bool = False,
    margin_note: bool = False,
    clean_region: bool = False,
    dropped: list[tuple[int, int, str]] | None = None,
) -> tuple[Page, Image.Image, list[tuple[int, int, int, int]]]:
    w, h = 640, 820
    img = Image.new("RGB", (w, h), (246, 242, 232))
    draw = ImageDraw.Draw(img)
    rows = [90, 150, 210, 270, 330, 390, 450]
    lines: list[TextLine] = []
    for col, x in (("L", 70), ("R", 350)):
        for ri, y in enumerate(rows):
            box = (x, y, x + 220, y + 12)
            draw.rectangle(box, fill=(24, 24, 24))
            poly = [[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]]
            lines.append(
                TextLine(
                    id=f"{pid}_{col}{ri}",
                    text="слово",
                    polygon=[tuple(p) for p in poly],
                    baseline=[(box[0], box[3]), (box[2], box[3])],
                    status="verified",
                )
            )
    regions = [
        TextRegion(
            id=f"{pid}_r",
            region_type="paragraph",
            polygon=[(1, 1), (w - 2, 1), (w - 2, h - 2), (1, h - 2)],
            lines=lines,
        )
    ]
    if top_bar:
        draw.rectangle((40, 18, 590, 30), fill=(30, 30, 30))
    if margin_note:
        draw.rectangle((12, 340, 38, 410), fill=(20, 20, 20))
    if clean_region:
        regions.append(
            TextRegion(
                id=f"{pid}_clean",
                region_type="paragraph",
                polygon=[(80, 700), (300, 700), (300, 760), (80, 760)],
                lines=[],
            )
        )
    truth: list[tuple[int, int, int, int]] = []
    for x, y, kind in dropped or []:
        box = (x, y, x + 200, y + 12)
        fill = (156, 74, 58) if kind == "cinnabar" else (18, 18, 18)
        draw.rectangle(box, fill=fill)
        truth.append(box)
    page = Page(id=pid, image_filename=f"{pid}.png", width=w, height=h, regions=regions)
    return page, img, truth


def test_five_page_dictionary_stress_recall_and_fp() -> None:
    specs = [
        (
            "p0",
            [("L", 550, "dark", 80, 550), ("R", 550, "cinnabar", 360, 550),
             ("L", 620, "dark", 80, 620), ("R", 620, "dark", 360, 620)],
            True, False, False,
        ),
        (
            "p1",
            [("L", 550, "dark", 80, 550), ("R", 550, "dark", 360, 550),
             ("L", 620, "dark", 80, 620)],
            True, False, False,
        ),
        (
            "p2",
            [("L", 550, "dark", 80, 550), ("R", 550, "dark", 360, 550),
             ("R", 620, "cinnabar", 360, 620)],
            True, False, False,
        ),
        ("p3", [], False, False, True),
        ("p4", [], False, True, True),
    ]
    pairs: list[tuple[Page, Image.Image]] = []
    truths: list[tuple[str, tuple[int, int, int, int]]] = []
    for pid, dropped, top_bar, margin_note, clean in specs:
        page, img, truth = _dict_stress_page(
            pid,
            top_bar=top_bar,
            margin_note=margin_note,
            clean_region=clean,
            dropped=[(x, y, kind) for _, _, kind, x, y in dropped],
        )
        pairs.append((page, img))
        truths.extend((pid, box) for box in truth)

    report = detect_project_missed_text(pairs, is_dictionary=True)
    cards = report["cards"]
    assert len(truths) == 10

    def _matches(card: dict, box: tuple[int, int, int, int]) -> bool:
        b = card["bbox"]
        return b[0] <= box[0] and b[1] <= box[1] and b[2] >= box[2] and b[3] >= box[3]

    hit = 0
    for pid, box in truths:
        if any(c["page_id"] == pid and _matches(c, box) for c in cards):
            hit += 1
    assert hit / len(truths) >= 0.90

    margin_box = (12, 340, 38, 410)
    margin_cards = [
        c for c in cards if c["page_id"] == "p4" and c["kind"] == "marginalia" and _matches(c, margin_box)
    ]
    assert margin_cards
    assert margin_cards[0]["repeat_group_id"] is None

    all_truth = truths + [("p4", margin_box)]
    fp = 0
    for c in cards:
        if c.get("repeat_group_id"):
            continue
        if any(c["page_id"] == pid and _matches(c, box) for pid, box in all_truth):
            continue
        fp += 1
    assert fp / 5 <= 0.50

    top_cards = [c for c in cards if c["page_id"] in {"p0", "p1", "p2"} and c["kind"] == "missed_line" and c["bbox"][1] <= 35]
    assert len(top_cards) >= 3
    rgids = {c["repeat_group_id"] for c in top_cards if c.get("repeat_group_id")}
    assert rgids
    assert len({c["page_id"] for c in top_cards if c.get("repeat_group_id") in rgids}) >= 3
