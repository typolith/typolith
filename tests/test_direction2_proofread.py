"""Tests for Direction 2 rapid proofreading: UTN #41, word crops, cluster confirm, and Quick Review."""

from __future__ import annotations

import io
import re
import unicodedata
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from typolith.api.app import create_app
from typolith.cli import main as cli_main
from typolith.ir.models import ColorSpan, Hypothesis, ReviewSpan, TextLine, TextRegion
from typolith.ir.utn41 import has_utn41_order_issue, normalize_utn41
from typolith.storage.project import TypolithProject


def _make_project(tmp_path: Path) -> TypolithProject:
    proj_dir = tmp_path / "book"
    assert cli_main(["init", str(proj_dir), "--name", "Test Book", "--profile", "cu-synodal"]) == 0
    proj = TypolithProject.open_project(proj_dir)
    for idx in (1, 2):
        img = tmp_path / f"src_{idx}.png"
        Image.new("RGB", (800, 300), (245, 240, 228)).save(img)
        proj.import_source(img)

    line1_txt = "Въ нача́лѣ бѣ̀ сло́во и҆ бг҃ъ"
    p1 = proj.get_page("p0001")
    p1.status = "ocr"
    p1.regions = [
        TextRegion(
            id="r1",
            reading_order=0,
            region_type="paragraph",
            polygon=[(20, 20), (780, 20), (780, 260), (20, 260)],
            lines=[
                TextLine(
                    id="l1",
                    reading_order=0,
                    baseline=[(40, 80), (740, 80)],
                    polygon=[(40, 40), (740, 40), (740, 85), (40, 85)],
                    text=line1_txt,
                    conf=0.82,
                    status="disagree",
                    styles=[
                        ColorSpan(
                            offset=line1_txt.index("и҆ бг҃ъ"),
                            length=len("и҆ бг҃ъ"),
                            color="#A92626",
                            kind="rubric",
                        )
                    ],
                    hypotheses=[
                        Hypothesis(
                            source="optical",
                            text=line1_txt,
                            conf=0.82,
                            model_id="early_v1",
                        )
                    ],
                    review_spans=[
                        ReviewSpan(
                            offset=line1_txt.index("бѣ̀"),
                            length=len("бѣ̀"),
                            severity="letter",
                            risk=0.72,
                            stratum="A",
                            candidates=["бѣ́", "бы̀"],
                        ),
                        ReviewSpan(
                            offset=line1_txt.index("бг҃ъ"),
                            length=len("бг҃ъ"),
                            severity="minor",
                            risk=0.25,
                            stratum="B",
                            candidates=["бг҃ъ"],
                        ),
                    ],
                ),
                TextLine(
                    id="l2",
                    reading_order=1,
                    baseline=[(40, 140), (740, 140)],
                    polygon=[],
                    text="благослове́нъ гдⷭ҇ь",
                    conf=0.91,
                    status="verified",
                ),
            ],
        )
    ]

    p2 = proj.get_page("p0002")
    p2.status = "ocr"
    p2.regions = [
        TextRegion(
            id="r1",
            reading_order=0,
            region_type="paragraph",
            polygon=[(20, 20), (780, 20), (780, 260), (20, 260)],
            lines=[
                TextLine(
                    id="l1",
                    reading_order=0,
                    baseline=[(40, 80), (740, 80)],
                    polygon=[(40, 40), (740, 40), (740, 85), (40, 85)],
                    text="Та́мо бѣ̀ гра́дъ ве́лій",
                    conf=0.78,
                    status="low_conf",
                    hypotheses=[
                        Hypothesis(
                            source="optical",
                            text="Та́мо бѣ̀ гра́дъ ве́лій",
                            conf=0.78,
                            model_id="early_v1",
                        ),
                        Hypothesis(
                            source="vlm",
                            text="Та́мо бѣ́ гра́дъ ве́лій",
                            conf=0.94,
                            model_id="vlm",
                        ),
                    ],
                ),
                TextLine(
                    id="l2",
                    reading_order=1,
                    baseline=[(40, 160), (740, 160)],
                    polygon=[(40, 120), (740, 120), (740, 165), (40, 165)],
                    text="И҆ речѐ гдⷭ҇ь ко а҆по́столомъ",
                    conf=0.99,
                    status="ok",
                ),
            ],
        )
    ]
    proj.save_page(p1)
    proj.save_page(p2)
    return proj


def test_utn41_ordering_and_nfc_idempotency() -> None:
    # Inverted breathing + accent -> breathing (L2) before acute (L3)
    assert normalize_utn41("а\u0301\u0486") == unicodedata.normalize("NFC", "а\u0486\u0301")
    # Breve + acute order, composed cleanly to NFC й́
    assert normalize_utn41("и\u0301\u0306") == unicodedata.normalize("NFC", "й\u0301")
    # Dotted i + diaeresis + psili + acute -> ï + psili + acute
    assert normalize_utn41("і\u0301\u0486\u0308") == unicodedata.normalize("NFC", "ї\u0486\u0301")
    # Bukvotitlo (L4) before pokrytie (L5)
    assert normalize_utn41("гд\u0487\u2dedь") == unicodedata.normalize("NFC", "гд\u2ded\u0487ь")
    # Duplicate combining mark stripped while idempotent under NFC
    cleaned = normalize_utn41("а\u0301\u0486\u0301")
    assert cleaned == normalize_utn41(cleaned)
    assert has_utn41_order_issue("а\u0301\u0486") is True
    assert has_utn41_order_issue(cleaned) is False


def test_word_crop_png_endpoint_and_baseline_fallback(tmp_path: Path) -> None:
    proj = _make_project(tmp_path)
    app = create_app(proj.root)
    client = TestClient(app)

    # Regular polygon line
    r1 = client.get("/api/pages/p0001/lines/l1/word-crop?start=10&end=13")
    assert r1.status_code == 200
    assert r1.headers["content-type"] == "image/png"
    with Image.open(io.BytesIO(r1.content)) as im:
        assert im.size[0] >= 8 and im.size[1] >= 28

    # Baseline-only line (empty polygon) should still produce a usable tall crop
    r2 = client.get("/api/pages/p0001/lines/l2/word-crop?start=0&end=12")
    assert r2.status_code == 200
    with Image.open(io.BytesIO(r2.content)) as im2:
        assert im2.size[0] >= 16 and im2.size[1] >= 28

    r_bad = client.get("/api/pages/p0001/lines/l1/word-crop?start=10&end=5")
    assert r_bad.status_code == 400


def test_word_cluster_confirm_endpoint(tmp_path: Path) -> None:
    proj = _make_project(tmp_path)
    app = create_app(proj.root)
    client = TestClient(app)

    resp = client.post(
        "/api/project/word-clusters/confirm",
        json={"word": "бѣ̀", "mark_verified": False, "dismiss_review_spans": True},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["lines_changed"] == 2
    assert data["spans_cleared"] == 1

    p1 = proj.get_page("p0001")
    l1 = p1.regions[0].lines[0]
    assert len(l1.review_spans) == 1  # only the minor бг҃ъ span remains
    assert proj.get_page("p0002").regions[0].lines[0].status == "ok"


def test_quick_review_queue_budget_grouping_and_fallback(tmp_path: Path) -> None:
    proj = _make_project(tmp_path)
    app = create_app(proj.root)
    client = TestClient(app)

    r_grp = client.get("/api/project/quick-review?target_cer=0.05&group_identical=true&include_minor=false")
    assert r_grp.status_code == 200
    q = r_grp.json()
    assert q["total_words"] > 0
    assert q["total_chars"] > 0
    assert q["total_risky_occurrences"] >= 2
    assert q["estimated_cer_before_pct"] >= q["estimated_cer_after_pct"]
    assert q["budget_items"] >= 1

    by_word = {item["word"]: item for item in q["items"]}
    # Both page_0001/l1 (review_span) and page_0002/l1 (low_conf fallback + VLM diff cand "бѣ́") group together!
    assert "бѣ̀" in by_word
    assert by_word["бѣ̀"]["occurrences_count"] >= 2
    assert "item_id" in by_word["бѣ̀"]
    assert "in_target_budget" in by_word["бѣ̀"]
    assert "бѣ́" in by_word["бѣ̀"]["candidates"]

    r_ungrp = client.get("/api/project/quick-review?target_cer=0.05&group_identical=false&include_minor=true")
    assert r_ungrp.status_code == 200
    assert r_ungrp.json()["total_items"] >= q["total_items"]


def test_quick_review_resolve_replace_keep_and_book_wide(tmp_path: Path) -> None:
    proj = _make_project(tmp_path)
    app = create_app(proj.root)
    client = TestClient(app)

    # Replace "бѣ̀" with non-canonical acute+breve or accent test -> should normalize UTN #41 & shift styles
    r_repl = client.post(
        "/api/project/quick-review/resolve",
        json={
            "action": "replace",
            "word": "бѣ̀",
            "replacement": "бѣ́",
            "apply_book_wide": True,
            "mark_verified": False,
        },
    )
    assert r_repl.status_code == 200
    res = r_repl.json()
    assert res["lines_changed"] == 2
    assert res["pages_changed"] == 2

    p1 = proj.get_page("p0001")
    l1 = p1.regions[0].lines[0]
    assert "бѣ́" in l1.text
    assert l1.baseline_ocr is not None
    assert l1.last_edit_origin == "quick"
    assert any(h.source == "manual" for h in l1.hypotheses)
    # Rubric span ("и҆ бг҃ъ" started at 21) remained cleanly aligned!
    rub_slice = l1.text[l1.styles[0].offset : l1.styles[0].offset + l1.styles[0].length]
    assert rub_slice == "и҆ бг҃ъ" or "бг҃ъ" in rub_slice

    p2 = proj.get_page("p0002")
    assert "бѣ́" in p2.regions[0].lines[0].text
    assert p2.regions[0].lines[0].status == "ok"

    # Keep remaining minor span on p0001/l1
    r_keep = client.post(
        "/api/project/quick-review/resolve",
        json={
            "action": "keep",
            "word": "бг҃ъ",
            "targets": [{"page_id": "p0001", "line_id": "l1"}],
            "mark_verified": True,
        },
    )
    assert r_keep.status_code == 200
    assert r_keep.json()["lines_changed"] == 1
    assert proj.get_page("p0001").regions[0].lines[0].status == "verified"


def test_quick_review_safety_verified_offsets_utn41_and_journal(tmp_path: Path) -> None:
    from typolith.proofread.edit_journal import rollback_journal_op
    from typolith.proofread.live_book_safety import load_keep_as_is_signals

    proj = _make_project(tmp_path)
    p1 = proj.get_page("p0001")
    non_canon_tail = "а\u0301\u0486"
    dup_line_text = f"бѣ̀ слава бѣ̀ {non_canon_tail}"
    p1.regions[0].lines[0].text = dup_line_text
    p1.regions[0].lines[0].styles = []
    p1.regions[0].lines[0].review_spans = []
    p1.regions[0].lines[0].hypotheses = []
    p1.regions[0].lines[1].text = "благослове́нъ бѣ̀"
    p1.regions[0].lines[1].status = "verified"
    proj.save_page(p1)

    app = create_app(proj.root)
    client = TestClient(app)

    # 1. Exact offset replacement touches ONLY second occurrence, preserves non-canonical tail, and skips verified line
    second_start = dup_line_text.rindex("бѣ̀")
    r_off = client.post(
        "/api/project/quick-review/resolve",
        json={
            "action": "replace",
            "word": "бѣ̀",
            "replacement": "бѣ́",
            "targets": [{"page_id": "p0001", "line_id": "l1", "start": second_start, "end": second_start + len("бѣ̀")}],
        },
    )
    assert r_off.status_code == 200
    d_off = r_off.json()
    assert d_off["lines_changed"] == 1
    assert d_off["op_id"]
    l1_after = proj.get_page("p0001").regions[0].lines[0]
    assert l1_after.text == f"бѣ̀ слава бѣ́ {non_canon_tail}"
    assert l1_after.baseline_ocr == dup_line_text
    assert l1_after.last_edit_origin == "quick"
    assert not any(h.source == "optical" for h in l1_after.hypotheses)

    # Journal rollback restores l1 cleanly
    rb = rollback_journal_op(proj, op_id=d_off["op_id"])
    assert rb["lines_restored"] == 1
    assert proj.get_page("p0001").regions[0].lines[0].text == dup_line_text

    # 2. Book-wide replace skips verified l2 and sets skipped_verified >= 1
    r_bw = client.post(
        "/api/project/quick-review/resolve",
        json={
            "action": "replace",
            "word": "бѣ̀",
            "replacement": "бѣ́",
            "apply_book_wide": True,
        },
    )
    assert r_bw.status_code == 200
    assert r_bw.json()["skipped_verified"] >= 1
    assert proj.get_page("p0001").regions[0].lines[1].text == "благослове́нъ бѣ̀"

    # 3. Keep on verified line is blocked, while keep on unverified line records negative signal
    r_keep_ver = client.post(
        "/api/project/quick-review/resolve",
        json={
            "action": "keep",
            "word": "бѣ̀",
            "targets": [{"page_id": "p0001", "line_id": "l2"}],
            "mark_verified": False,
        },
    )
    assert r_keep_ver.status_code == 200
    assert r_keep_ver.json()["lines_changed"] == 0
    assert r_keep_ver.json()["skipped_verified"] >= 1

    r_keep_unver = client.post(
        "/api/project/quick-review/resolve",
        json={
            "action": "keep",
            "word": "бѣ́",
            "targets": [{"page_id": "p0001", "line_id": "l1"}],
            "mark_verified": False,
        },
    )
    assert r_keep_unver.status_code == 200
    sigs = load_keep_as_is_signals(proj)
    assert sigs["by_original"].get("бѣ́", 0) >= 1


def test_zero_ai_mentions_in_new_direction2_files() -> None:
    root = Path(__file__).resolve().parents[1]
    targets = [
        root / "src" / "typolith" / "ir" / "utn41.py",
        root / "src" / "typolith" / "proofread" / "quick_review.py",
        root / "frontend" / "src" / "utils" / "slavonicInput.ts",
        root / "frontend" / "src" / "components" / "QuickReviewModal.tsx",
        root / "tests" / "test_direction2_proofread.py",
    ]
    forbidden_re = re.compile(r"(claude|gemini|antigravity|co-authored-by|нейросет|вручную|sniper)", re.I)
    for p in targets:
        assert p.exists(), f"Missing Direction 2 target file: {p}"
        content = p.read_text(encoding="utf-8")
        # Allow the test file itself to hold the regex string literals without false positives by checking lines outside test_zero_ai
        if p.name == "test_direction2_proofread.py":
            content = content.split("def test_zero_ai_mentions")[0]
        assert not forbidden_re.search(content), f"Forbidden term found in {p}"
