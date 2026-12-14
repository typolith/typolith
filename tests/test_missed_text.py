"""Offline tests for the missed-text and volume completeness engine."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from typolith.engines.missed_text import (
    apply_missed_text_action,
    compute_volume_completeness,
    detect_page_missed_text,
    detect_project_missed_text,
    load_decisions,
)
from typolith.ir.models import ColorSpan, Page, TextLine, TextRegion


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
