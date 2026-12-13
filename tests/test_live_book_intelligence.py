"""Tests for Direction 3: Live Book Intelligence, Book Anomalies, and Canonical Checker."""

from __future__ import annotations

import json
import time
import unicodedata
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from typolith.api.app import create_app
from typolith.ir.models import ColorSpan, Hypothesis, ReviewSpan, TextLine, TextRegion
from typolith.proofread.canonical_check import (
    apply_canonical_ocr_fixes,
    check_book_against_canonical,
    export_canonical_apparatus,
)
from typolith.proofread.live_book import (
    apply_live_book_recalc,
    attach_typography_profile,
    clear_typography_profile,
    export_typography_profile,
    extract_book_correction_signals,
    find_book_anomalies,
    get_live_intelligence_status,
    load_pass1_cache,
    preview_live_book_recalc,
    rollback_live_book_recalc,
    save_pass1_cache,
)
from typolith.storage.project import TypolithProject


def _make_project(tmp_path: Path, n_pages: int = 3) -> TypolithProject:
    proj = TypolithProject.create_project(tmp_path / "proj", name="Live Book Test", script_profile="slavonic_early")
    for idx in range(n_pages):
        img_path = tmp_path / f"src_{idx + 1}.png"
        Image.new("RGB", (600, 240), color=(248, 244, 236)).save(img_path)
        proj.import_source(img_path)
    return proj


def _line(
    lid: str,
    text: str,
    *,
    optical: str | None = None,
    status: str = "ok",
    conf: float = 0.85,
    order: int = 0,
    styles: list[ColorSpan] | None = None,
    review_spans: list[ReviewSpan] | None = None,
    hypotheses: list[Hypothesis] | None = None,
) -> TextLine:
    hyps = list(hypotheses or [])
    if optical is not None and not any(h.source == "optical" for h in hyps):
        hyps.append(Hypothesis(source="optical", text=optical, conf=conf, model_id="m_test"))
    return TextLine(
        id=lid,
        reading_order=order,
        polygon=[(10, 20 + order * 35), (580, 20 + order * 35), (580, 50 + order * 35), (10, 50 + order * 35)],
        baseline=[(10, 46 + order * 35), (580, 46 + order * 35)],
        text=text,
        status=status,  # type: ignore[arg-type]
        conf=conf,
        styles=styles or [],
        review_spans=review_spans or [],
        hypotheses=hyps,
    )


def _set_page_lines(proj: TypolithProject, page_id: str, lines: list[TextLine], region_type: str = "paragraph") -> None:
    pg = proj.get_page(page_id)
    pg.regions = [
        TextRegion(
            id=f"r_{page_id}",
            reading_order=0,
            region_type=region_type,  # type: ignore[arg-type]
            polygon=[(5, 5), (595, 5), (595, 235), (5, 235)],
            lines=lines,
        )
    ]
    proj.save_page(pg)


def test_pass1_cache_roundtrip_and_missing_fallback(tmp_path: Path) -> None:
    proj = _make_project(tmp_path, n_pages=2)
    assert load_pass1_cache(proj) == {}

    saved = save_pass1_cache(
        proj,
        "p0001",
        {
            "l1": {"tea_pred": "слово", "stu_pred": "славо", "skep_pred": "слово", "conf": 0.81, "extra_ignored": 123},
            "l2": {"cascade_pred": "благодать", "status": "ok"},
        },
    )
    assert saved == 2
    save_pass1_cache(proj, "p0002", {"l1": {"tea_pred": "миръ", "conf": 0.90}})

    loaded = load_pass1_cache(proj)
    assert len(loaded) == 3
    assert loaded["p0001::l1"]["tea_pred"] == "слово"
    assert "extra_ignored" not in loaded["p0001::l1"]
    assert loaded["p0002::l1"]["tea_pred"] == "миръ"

    # Corrupt cache degrades gracefully and preserves .corrupt backup instead of crashing
    (proj.root / "models" / "pass1" / "p0001.json.gz").write_bytes(b"not-gzip")
    (proj.root / "models" / "pass1" / "p0002.json.gz").write_bytes(b"not-gzip")
    assert load_pass1_cache(proj) == {}
    assert (proj.root / "models" / "pass1" / "p0001.json.gz.corrupt").is_file()


def test_signal_extraction_from_verified_and_unverified_user_edits(tmp_path: Path) -> None:
    proj = _make_project(tmp_path, n_pages=2)
    _set_page_lines(
        proj,
        "p0001",
        [
            # User fixed an unverified line (still status='ok', not 'verified')
            _line("l1", "благодать и миръ", optical="благодапь и миръ", status="ok", order=0),
            # User verified + fixed another line with same font confusion п->т (and р->г word)
            _line("l2", "правда святъ", optical="правда свяпъ", status="verified", conf=0.95, order=1),
            # Additional context lines for LM
            _line("l3", "въ начало бѣ слово", optical="въ начало бѣ слово", status="verified", conf=0.96, order=2),
            _line("l4", "и слово бѣ къ богу", optical="и слово бѣ къ богу", status="verified", conf=0.96, order=3),
            _line("l5", "и благодать пребываетъ", optical="и благодать пребываетъ", status="verified", conf=0.95, order=4),
            _line("l6", "святъ господь силъ", optical="святъ господь силъ", status="verified", conf=0.95, order=5),
        ],
    )

    sig = extract_book_correction_signals(proj)
    assert sig["verified_lines"] == 5
    assert sig["edited_lines"] == 2
    pairs = {(r["src"], r["dst"]): r["count"] for r in sig["word_rules"]}
    assert pairs[("благодапь", "благодать")] == 1
    assert pairs[("свяпъ", "святъ")] == 1
    char_pairs = {(c["src"], c["dst"]): c["count"] for c in sig["char_confusions"]}
    assert char_pairs[("п", "т")] >= 2


def test_live_recalc_three_tiers_verified_protection_spans_and_rollback(tmp_path: Path) -> None:
    proj = _make_project(tmp_path, n_pages=3)

    # Page 1: User edits (1 verified + 2 unverified edits) teaching:
    # - word rule: славо -> слово (2x -> strong_word_rule)
    # - font confusion: п -> т (2x across святая)
    # - book vocab & confirmed words: молитва, святъ, благодать
    _set_page_lines(
        proj,
        "p0001",
        [
            _line("l1", "слово и молитва", optical="славо и молитва", status="ok", order=0),
            _line("l2", "слово всемъ людямъ", optical="славо всемъ людямъ", status="ok", order=1),
            _line("l3", "святъ святая", optical="свяпъ свяпая", status="verified", conf=0.96, order=2),
            _line("l4", "святая молитва въ домѣ", optical="святая молитва въ домѣ", status="verified", conf=0.96, order=3),
            _line("l5", "святая молитва отцевъ", optical="святая молитва отцевъ", status="verified", conf=0.96, order=4),
            _line("l6", "благодать свыше дается", optical="благодать свыше дается", status="verified", conf=0.96, order=5),
        ],
    )

    # Page 2: Unverified targets for all 3 tiers + a verified line that must NEVER be touched
    l2_styles = [ColorSpan(offset=6, length=5, color="rubric")]
    l2_reviews = [ReviewSpan(offset=0, length=5, reason="low_conf", candidates=["славо", "тіръ"])]
    _set_page_lines(
        proj,
        "p0002",
        [
            # Tier 1 target: "славо" -> "слово" (also checks ColorSpan at offset=6 shifts safely)
            _line(
                "l1",
                "славо слава",
                optical="славо слава",
                status="low_conf",
                conf=0.78,
                order=0,
                styles=l2_styles,
                review_spans=l2_reviews,
            ),
            # Tier 2 target: cached candidate "молитва" replaces "молишва" on flagged line
            _line("l2", "чистая молишва въ храмѣ", optical="чистая молишва въ храмѣ", status="disagree", conf=0.72, order=1),
            # Tier 3 target: systematic п->т confusion turns "свяпая" into confirmed "святая" (no Pass-1 candidate!)
            _line("l3", "чистая свяпая книга", optical="чистая свяпая книга", status="ok", conf=0.80, order=2),
            # Protected verified line (manually entered without optical baseline): must NEVER be touched
            _line("l4", "чистая неприкосновенъ", optical=None, status="verified", conf=0.99, order=3),
            # Anti-hallucination guard: Pass-1 Latin homoglyph candidate "cлoвo" or digit mix "сло1во" must be rejected
            _line("l5", "доброе слово здесь", optical="доброе слово здесь", status="disagree", conf=0.70, order=4),
        ],
    )

    save_pass1_cache(
        proj,
        "p0002",
        {
            "l2": {"tea_pred": "чистая молитва въ храмѣ", "stu_pred": "чистая молишва въ храмѣ"},
            "l5": {"tea_pred": "доброе cл0вo здесь"},
        },
    )

    preview = preview_live_book_recalc(proj, min_confidence=0.70)
    by_tier = preview["summary"]["by_tier"]
    assert by_tier["user_word_rule"] >= 1
    assert by_tier["lattice_rescore"] >= 1
    assert by_tier["font_confusion_lexicon"] >= 1

    prop_targets = {(p["page_id"], p["line_id"], p["original"]): p for p in preview["proposals"]}
    assert ("p0002", "l1", "славо") in prop_targets
    assert prop_targets[("p0002", "l1", "славо")]["tier"] == "user_word_rule"
    assert prop_targets[("p0002", "l1", "славо")]["replacement"] == "слово"

    assert ("p0002", "l2", "молишва") in prop_targets
    assert prop_targets[("p0002", "l2", "молишва")]["tier"] == "lattice_rescore"
    assert prop_targets[("p0002", "l2", "молишва")]["replacement"] == "молитва"

    assert ("p0002", "l3", "свяпая") in prop_targets
    assert prop_targets[("p0002", "l3", "свяпая")]["tier"] == "font_confusion_lexicon"
    assert prop_targets[("p0002", "l3", "свяпая")]["replacement"] == "святая"

    # Verified line and homoglyph candidate must not appear
    assert all(p["line_id"] != "l4" for p in preview["proposals"])
    assert all("cл0вo" not in p["replacement"] for p in preview["proposals"])

    # Apply all 3 proposals atomically
    apply_res = apply_live_book_recalc(proj, min_confidence=0.70)
    assert apply_res["op_id"]
    assert apply_res["applied_proposals"] == 3
    assert apply_res["lines_changed"] == 3
    assert apply_res["undo_available"] is True

    pg2_after = proj.get_page("p0002")
    lines_after = {ln.id: ln for ln in pg2_after.regions[0].lines}
    assert lines_after["l1"].text == "слово слава"
    assert lines_after["l1"].last_edit_origin == "live"
    assert lines_after["l1"].baseline_ocr == "славо слава"
    assert lines_after["l1"].styles[0].offset == 6  # same length (5 -> 5)
    assert lines_after["l2"].text == "чистая молитва въ храмѣ"
    assert lines_after["l3"].text == "чистая святая книга"
    assert lines_after["l4"].text == "чистая неприкосновенъ"
    assert any(le.source == "doc_prior" for le in lines_after["l1"].lexical_edits)

    # Exact 1-click rollback restores pre-apply lines
    rb = rollback_live_book_recalc(proj)
    assert rb["lines_restored"] == 3
    assert rb["undo_available"] is False
    pg2_restored = proj.get_page("p0002")
    lines_restored = {ln.id: ln for ln in pg2_restored.regions[0].lines}
    assert lines_restored["l1"].text == "славо слава"
    assert lines_restored["l2"].text == "чистая молишва въ храмѣ"
    assert lines_restored["l3"].text == "чистая свяпая книга"


def test_live_recalc_speed_under_2500ms_on_150_pages(tmp_path: Path) -> None:
    proj = _make_project(tmp_path, n_pages=150)
    for p_idx in range(150):
        pid = f"p{p_idx + 1:04d}"
        if p_idx == 0:
            lines = [
                _line(f"l{i}", "благословенное слово въ правдѣ", optical="благословенное славо въ правдѣ", status="verified", conf=0.96, order=i)
                for i in range(20)
            ]
        else:
            lines = [
                _line(
                    f"l{i}",
                    "славо истинное пребываетъ во вѣки вѣковъ" if i % 4 == 0 else "иное чтение древней книги благочестивой",
                    optical="славо истинное пребываетъ во вѣки вѣковъ",
                    status="ok",
                    conf=0.84,
                    order=i,
                )
                for i in range(20)
            ]
        _set_page_lines(proj, pid, lines)

    t0 = time.perf_counter()
    res = preview_live_book_recalc(proj, min_confidence=0.72, max_proposals=400)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert res["summary"]["proposals_count"] >= 100
    assert res["elapsed_ms"] < 2500.0
    assert elapsed_ms < 2800.0


def test_find_book_anomalies_prioritizes_learned_confusions(tmp_path: Path) -> None:
    proj = _make_project(tmp_path, n_pages=2)
    _set_page_lines(
        proj,
        "p0001",
        [
            _line("l1", "благодать святая великая власть", optical="благодапъ свяпая великая власпь", status="verified", conf=0.96, order=0),
            _line("l2", "молитва древняя и чистая святая", optical="молитва древняя и чистая свяпая", status="verified", conf=0.96, order=1),
            _line("l3", "молитва святая въ храмѣ", optical="молитва святая въ храмѣ", status="ok", conf=0.92, order=2),
            _line("l4", "молитва въ часъ нощный", optical="молитва въ часъ нощный", status="ok", conf=0.92, order=3),
            _line("l5", "молитва отцевъ святыхъ", optical="молитва отцевъ святыхъ", status="ok", conf=0.92, order=4),
        ],
    )
    _set_page_lines(
        proj,
        "p0002",
        [
            _line("l1", "искренняя молипва въ тишинѣ", optical="искренняя молипва въ тишинѣ", status="low_conf", conf=0.74, order=0),
        ],
    )

    anom = find_book_anomalies(proj, limit=50)
    words = {a["word"]: a for a in anom["anomalies"]}
    assert "молипва" in words
    item = words["молипва"]
    assert item["suggested_fix"] == "молитва"
    assert item["matched_font_confusion"] is not None
    assert "п→т" in item["matched_font_confusion"]
    assert item["occurrences"][0]["word_crop_url"].startswith("/api/pages/p0002/lines/l1/word-crop")


def test_canonical_check_three_buckets_window_apply_and_export(tmp_path: Path) -> None:
    proj = _make_project(tmp_path, n_pages=2)

    # Page 1 mixes running header (skipped), body lines with OCR typo + ortho variant + textual variant + hyphen
    pg1 = proj.get_page("p0001")
    pg1.regions = [
        TextRegion(
            id="r_hdr",
            reading_order=0,
            region_type="header",
            polygon=[(10, 5), (580, 5), (580, 25), (10, 25)],
            lines=[_line("l_hdr", "КОЛОНТИТУЛЪ ГЛАВА 1", status="ok", conf=0.90, order=0)],
        ),
        TextRegion(
            id="r_body",
            reading_order=1,
            region_type="paragraph",
            polygon=[(10, 30), (580, 220), (580, 220), (10, 220)],
            lines=[
                # "испоконъ" exact match; "векa" vs "вѣка" (ortho if confident, or "влaгo" disagree -> ocr_typo)
                _line(
                    "l1",
                    "въ начале было славо и вѣчное добро",
                    status="disagree",
                    conf=0.76,
                    order=0,
                    hypotheses=[Hypothesis(source="optical_alt", text="въ начале было слово и вѣчное добро", conf=0.70)],
                ),
                # Verified line with orthography variant "домъ" vs "дом" (canon matches skeleton, high conf, not flagged)
                _line("l2", "домъ сей стоялъ крѣпко", status="ok", conf=0.95, order=1),
                # Genuine lexical difference -> textual_variant ("зелено" vs "сине")
                _line("l3", "море сине бурное шумитъ", status="ok", conf=0.96, order=2),
                # Hyphenated line break across l4-l5: "прекрас-" + "ный" -> rejoined as "прекрасный"
                _line("l4", "и прекрас-", status="ok", conf=0.93, order=3),
                _line("l5", "ный градъ", status="ok", conf=0.94, order=4),
            ],
        ),
    ]
    proj.save_page(pg1)

    canonical_prologue = " ".join(f"прологслово{i}" for i in range(70))
    canonical_full = (
        f"{canonical_prologue} "
        "Въ началѣ было слово и вѣчное добро. "
        "Дом сей стоял крѣпко. "
        "Море зелено бурное шумитъ. "
        "И прекрасный градъ. "
        "Заключительный эпилогъ канона после выдержки."
    )

    rep = check_book_against_canonical(proj, canonical_text=canonical_full, page_ids=["p0001"])
    assert rep["window_start"] > 0  # located partial excerpt inside longer canon
    cats = {(it["book_word"], it["canonical_word"]): it for it in rep["items"]}

    # Header must not appear
    assert all(it["line_id"] != "l_hdr" for it in rep["items"])
    # OCR typo detected when optical_alt matches canonical "слово"
    assert ("славо", "слово") in cats
    assert cats[("славо", "слово")]["category"] == "ocr_typo"
    assert cats[("славо", "слово")]["can_apply"] is True
    assert cats[("славо", "слово")]["in_ocr_candidates"] is True

    # Edition orthography ("домъ" vs "Дом", same skeleton) preserved
    assert ("домъ", "Дом") in cats
    assert cats[("домъ", "Дом")]["category"] == "ortho_variant"
    assert cats[("домъ", "Дом")]["can_apply"] is False

    # Textual variant ("сине" vs "зелено") classified cleanly
    assert ("сине", "зелено") in cats
    assert cats[("сине", "зелено")]["category"] == "textual_variant"

    # Apparatus export formats work
    md = export_canonical_apparatus(rep, fmt="markdown")
    assert "## Текстологические разночтения" in md and "сине" in md and "зелено" in md
    tsv = export_canonical_apparatus(rep, fmt="tsv")
    assert "textual_variant\t" in tsv

    # Apply OCR typo fix safely + stale offset rejected + accurate undo_available
    typo_item = cats[("славо", "слово")]
    apply_res = apply_canonical_ocr_fixes(
        proj,
        fixes=[
            {
                "page_id": typo_item["page_id"],
                "line_id": typo_item["line_id"],
                "start": typo_item["start"],
                "end": typo_item["end"],
                "expected_original": typo_item["book_word"],
                "replacement": typo_item["canonical_word"],
            },
            {
                "page_id": "p0001",
                "line_id": "l2",
                "start": 0,
                "end": 4,
                "expected_original": "НЕСУЩЕСТВУЕТ",
                "replacement": "дом",
            },
        ],
    )
    assert apply_res["applied_fixes"] == 1
    assert apply_res["skipped_stale"] == 1
    assert apply_res["undo_available"] is True
    assert proj.get_page("p0001").regions[1].lines[0].text.startswith("въ начале было слово")

    # Stale-only call when no snapshot exists keeps undo_available accurate
    rollback_live_book_recalc(proj)
    stale_only = apply_canonical_ocr_fixes(
        proj,
        fixes=[{"page_id": "p0001", "line_id": "l2", "start": 0, "end": 4, "expected_original": "WRONG", "replacement": "x"}],
    )
    assert stale_only["applied_fixes"] == 0
    assert stale_only["undo_available"] is False


def test_live_intelligence_and_canonical_fastapi_endpoints(tmp_path: Path) -> None:
    proj = _make_project(tmp_path, n_pages=2)
    _set_page_lines(
        proj,
        "p0001",
        [
            _line("l1", "благодать святая", optical="благодапъ святая", status="verified", conf=0.95, order=0),
            _line("l2", "миръ вѣчный", optical="миръ вѣчный", status="ok", conf=0.90, order=1),
        ],
    )
    _set_page_lines(
        proj,
        "p0002",
        [
            _line("l1", "благодапъ пребываетъ", optical="благодапъ пребываетъ", status="low_conf", conf=0.75, order=0),
        ],
    )
    save_pass1_cache(proj, "p0002", {"l1": {"tea_pred": "благодать пребываетъ"}})

    client = TestClient(create_app(project_dir=proj.root))

    # 1. Rollback before any apply returns 404
    rb_404 = client.post("/api/project/live-intelligence/rollback")
    assert rb_404.status_code == 404

    # 2. Status & Preview
    st = client.get("/api/project/live-intelligence/status")
    assert st.status_code == 200
    assert st.json()["proposals_count"] >= 1

    prev = client.post("/api/project/live-intelligence/preview", json={"min_confidence": 0.70})
    assert prev.status_code == 200
    props = prev.json()["proposals"]
    assert any(p["original"] == "благодапъ" and p["replacement"] == "благодать" for p in props)

    # 3. Apply + Rollback
    ap = client.post(
        "/api/project/live-intelligence/apply",
        json={"proposal_ids": [props[0]["proposal_id"]], "min_confidence": 0.70},
    )
    assert ap.status_code == 200
    assert ap.json()["applied_proposals"] == 1
    assert ap.json()["undo_available"] is True

    rb = client.post("/api/project/live-intelligence/rollback")
    assert rb.status_code == 200
    assert rb.json()["lines_restored"] == 1
    assert rb.json()["undo_available"] is False

    # 4. Anomalies
    an = client.get("/api/project/live-intelligence/anomalies")
    assert an.status_code == 200
    assert "anomalies" in an.json()

    # 5. Canonical check + export + apply + error handling
    chk = client.post(
        "/api/project/canonical-check",
        json={
            "canonical_text": "благодать пребываетъ",
            "page_ids": ["p0002"],
            "export_format": "markdown",
        },
    )
    assert chk.status_code == 200
    cdata = chk.json()
    assert cdata["counts"]["ocr_typo"] == 1
    assert "## Текстологические разночтения" in cdata["exported"]

    typo = next(it for it in cdata["items"] if it["category"] == "ocr_typo")
    cap = client.post(
        "/api/project/canonical-check/apply",
        json={
            "fixes": [
                {
                    "page_id": typo["page_id"],
                    "line_id": typo["line_id"],
                    "start": typo["start"],
                    "end": typo["end"],
                    "expected_original": typo["book_word"],
                    "replacement": typo["canonical_word"],
                }
            ]
        },
    )
    assert cap.status_code == 200
    assert cap.json()["applied_fixes"] == 1

    bad_chk = client.post(
        "/api/project/canonical-check",
        json={"canonical_text": "благодать", "page_ids": ["p9999"]},
    )
    assert bad_chk.status_code == 404


def test_hardened_guards_anomalies_and_canonical_edge_trim(tmp_path: Path) -> None:
    proj = _make_project(tmp_path / "guards", n_pages=2)
    _set_page_lines(
        proj,
        "p0001",
        [
            _line("l1", "благодать святая", optical="благодапъ святая", status="verified", conf=0.95, order=0),
            _line("l2", "отче но", optical="отче шно", status="verified", conf=0.95, order=1),
            _line("l3", "обрете радость", optical="обретше радость", status="verified", conf=0.95, order=2),
            _line("l4", "богоносе великий", optical="богоносне великий", status="verified", conf=0.95, order=3),
            _line("l5", "бо образъ въ миръ по", optical="бо образъ въ миръ по", status="verified", conf=0.96, order=4),
            _line("l6", "въ на образъ бѣ", optical="въ на образъ бѣ", status="verified", conf=0.96, order=5),
            _line("l7", "тебе благодать тебѣ", optical="тебе благодать тебѣ", status="verified", conf=0.96, order=6),
        ],
    )
    _set_page_lines(
        proj,
        "p0002",
        [
            _line("l1", "светлые днѝ мирные", optical="светлые днѝ мирные", status="low_conf", conf=0.80, order=0),
            _line("l2", "Образъ вѣ вѣкъ бѣ", optical="Образъ вѣ вѣкъ бѣ", status="ok", conf=0.92, order=1),
            _line("l3", "пану немощи богоносне", optical="пану немощи богоносне", status="low_conf", conf=0.80, order=2),
            _line("l4", "Въ На тѧ́ тѧ̀ бл҃гословенъ", optical="Въ На тѧ́ тѧ̀ бл҃гословенъ", status="ok", conf=0.92, order=3),
        ],
    )
    save_pass1_cache(
        proj,
        "p0002",
        {
            "l1": {"tea_pred": "светлые днѝ мирные", "stu_pred": "светлые бо тихие"},
            "l2": {"tea_pred": "Образъ вѣ вѣкъ бѣ", "stu_pred": "образъ вѣ вѣкъ бѣ"},
            "l3": {"tea_pred": "пану немощи богоносне", "skep_pred": "па немощи богоносне"},
        },
    )

    prev = preview_live_book_recalc(proj, min_confidence=0.60, max_proposals=200)
    bad_pairs = {(p["original"], p["replacement"]) for p in prev["proposals"]}
    assert ("днѝ", "бо") not in bad_pairs
    assert ("пану", "па") not in bad_pairs
    assert ("Образъ", "образъ") not in bad_pairs
    assert ("богоносне", "богоносе") not in bad_pairs
    assert ("бѣ", "вѣ") not in bad_pairs

    anom = find_book_anomalies(proj, limit=50)
    anom_words = {(a["word"], a["suggested_fix"]) for a in anom["anomalies"]}
    assert ("Въ", "въ") not in anom_words
    assert ("На", "на") not in anom_words
    assert ("тѧ́", "тѧ̀") not in anom_words

    canon_long = (
        "пролог " + " ".join(f"слово{i}" for i in range(60))
        + " въ началѣ были светлые днѝ мирные прегрѣ ше́нїй и эпилог "
        + " ".join(f"конец{i}" for i in range(60))
    )
    p_split = _make_project(tmp_path / "split_canon", n_pages=1)
    _set_page_lines(
        p_split,
        "p0001",
        [_line("l1", "въ началѣ были светлые днѝ мирные прегрѣше́нїй и эпилог", status="ok", conf=0.94, order=0)],
    )
    rep = check_book_against_canonical(p_split, canonical_text=canon_long)
    assert rep["window_start"] > 0
    assert all(len(it["canonical_word"].split()) <= 3 for it in rep["items"] if it["op"] == "canon_only")
    assert any(it["category"] == "ortho_variant" and it["book_word"] == "прегрѣше́нїй" for it in rep["items"])


def test_cross_book_typography_profile_transfer_and_veto(tmp_path: Path) -> None:
    vol1 = _make_project(tmp_path / "vol1", n_pages=1)
    _set_page_lines(
        vol1,
        "p0001",
        [
            _line("l1", "благодать святая миръ", optical="благодапъ святая миръ", status="verified", conf=0.95, order=0),
            _line("l2", "чистая власть и благодать", optical="чистая власпь и благодапъ", status="verified", conf=0.95, order=1),
        ],
    )
    prof = export_typography_profile(vol1, name="Типография I")
    assert prof["format"] == "typolith_font_profile"
    assert any(r["src"] == "благодапъ" and r["dst"] == "благодать" for r in prof["word_rules"])

    vol2 = _make_project(tmp_path / "vol2", n_pages=2)
    _set_page_lines(
        vol2,
        "p0001",
        [
            _line("l1", "благодапъ и радость", optical="благодапъ и радость", status="ok", conf=0.90, order=0),
        ],
    )
    _set_page_lines(
        vol2,
        "p0002",
        [
            _line("l1", "власпь святая пребываетъ", optical="власпь святая пребываетъ", status="verified", conf=0.95, order=0),
        ],
    )
    att = attach_typography_profile(vol2, prof)
    assert att["attached_profile"]["name"] == "Типография I"

    prev = preview_live_book_recalc(vol2, min_confidence=0.70)
    assert prev["summary"]["attached_profile"]["name"] == "Типография I"
    pairs = {(p["original"], p["replacement"]) for p in prev["proposals"]}
    assert ("благодапъ", "благодать") in pairs
    assert all(src != "власпь" for src, _dst in pairs)

    client = TestClient(create_app(project_dir=vol1.root))
    exp = client.get("/api/project/live-intelligence/profile/export?name=Vol1Prof")
    assert exp.status_code == 200
    assert exp.json()["name"] == "Vol1Prof"

    client2 = TestClient(create_app(project_dir=vol2.root))
    res_del = client2.delete("/api/project/live-intelligence/profile")
    assert res_del.status_code == 200
    assert res_del.json()["attached_profile"] is None

    res_att = client2.post("/api/project/live-intelligence/profile/attach", json=exp.json())
    assert res_att.status_code == 200
    assert res_att.json()["attached_profile"]["name"] == "Vol1Prof"

    bad_att = client2.post("/api/project/live-intelligence/profile/attach", json={"word_rules": []})
    assert bad_att.status_code == 400


def test_live_safety_guards_dismiss_stale_journal_and_origin_isolation(tmp_path: Path) -> None:
    proj = _make_project(tmp_path / "safety_full", n_pages=3)
    _set_page_lines(
        proj,
        "p0001",
        [
            _line("l1", "міръ и благодать", optical="миръ и благодапь", status="ok", conf=0.90, order=0),
            _line("l2", "міръ людямъ и благодать", optical="миръ людямъ и благодапь", status="ok", conf=0.90, order=1),
            _line("l3", "міръ намъ и ѣсть", optical="миръ намъ и есть", status="ok", conf=0.90, order=2),
            _line("l4", "міръ всемъ и ѣсть", optical="миръ всемъ и есть", status="ok", conf=0.90, order=3),
            _line("l5", "добрая пѣснь здѣсь", optical="добрая пѣснь здѣсь", status="verified", conf=0.96, order=4),
        ],
    )
    _set_page_lines(
        proj,
        "p0002",
        [
            _line("l1", "миръ есть благо", optical="миръ есть благо", status="low_conf", conf=0.74, order=0),
            _line("l2", "чистая благодапь два", optical="чистая благодапь два", status="low_conf", conf=0.74, order=1),
            _line("l3", "чистая благодапь три", optical="чистая благодапь три", status="low_conf", conf=0.74, order=2),
            _line("l4", "пѣснь древняя", optical="пѣснь древняя", status="ok", conf=0.80, order=3),
        ],
    )
    _set_page_lines(
        proj,
        "p0003",
        [
            _line("l1", "чистая благодапь четыре", optical=None, status="low_conf", conf=0.74, order=0),
        ],
    )

    client = TestClient(create_app(project_dir=proj.root))
    prev = client.post("/api/project/live-intelligence/preview", json={"min_confidence": 0.70})
    assert prev.status_code == 200
    pdata = prev.json()
    props = pdata["proposals"]
    pairs = {(p["original"], p["replacement"]) for p in props}

    assert ("миръ", "міръ") not in pairs
    assert ("есть", "ѣсть") not in pairs
    assert ("благодапь", "благодать") in pairs
    assert all(p["original"] != "пѣснь" for p in props)

    target_p2_l2 = next(p for p in props if p["page_id"] == "p0002" and p["line_id"] == "l2")
    dism = client.post(
        "/api/project/live-intelligence/dismiss",
        json={
            "page_id": target_p2_l2["page_id"],
            "line_id": target_p2_l2["line_id"],
            "original": target_p2_l2["original"],
            "replacement": target_p2_l2["replacement"],
        },
    )
    assert dism.status_code == 200
    dismant = dism.json()
    assert dismant["recorded"] is True

    prev2 = client.post("/api/project/live-intelligence/preview", json={"min_confidence": 0.70})
    assert prev2.status_code == 200
    props2 = prev2.json()["proposals"]
    assert all(not (p["page_id"] == "p0002" and p["line_id"] == "l2") for p in props2)

    fps = prev2.json()["page_fingerprints"]
    pg_mut = proj.get_page("p0002")
    pg_mut.regions[0].lines[2].text = "чистая благодапь изменена"
    proj.save_page(pg_mut)

    stale_res = client.post(
        "/api/project/live-intelligence/apply",
        json={"min_confidence": 0.70, "expected_fingerprints": fps},
    )
    assert stale_res.status_code == 409

    # Restore p0002 l3 via direct save and preview again cleanly
    pg_mut.regions[0].lines[2].text = "чистая благодапь три"
    proj.save_page(pg_mut)
    prev3 = client.post("/api/project/live-intelligence/preview", json={"min_confidence": 0.70}).json()
    fps3 = prev3["page_fingerprints"]

    ap = client.post(
        "/api/project/live-intelligence/apply",
        json={"min_confidence": 0.70, "expected_fingerprints": fps3},
    )
    assert ap.status_code == 200
    ap_data = ap.json()
    assert ap_data["applied_proposals"] == 2
    assert ap_data["op_id"]

    # Strict source=user isolation & no Hypothesis(source="optical") fabrication on p0003 l1
    pg3_after = proj.get_page("p0003")
    p3_ln = pg3_after.regions[0].lines[0]
    assert p3_ln.text == "чистая благодать четыре"
    assert p3_ln.last_edit_origin == "live"
    assert p3_ln.baseline_ocr == "чистая благодапь четыре"
    assert not any(h.source == "optical" for h in p3_ln.hypotheses)

    sig = extract_book_correction_signals(proj)
    assert sig["edited_lines"] == 4
    prof = export_typography_profile(proj)
    assert prof["edited_lines"] == 4

    # Edit p0002 l3 manually after batch apply -> rollback skips it and restores p0003 l1
    proj.update_line("p0002", "l3", text="ручная правка строки")
    rb = client.post("/api/project/live-intelligence/rollback", json={"op_id": ap_data["op_id"]})
    assert rb.status_code == 200
    rb_data = rb.json()
    assert rb_data["lines_restored"] == 1
    assert any(s["page_id"] == "p0002" and s["line_id"] == "l3" for s in rb_data["skipped_modified"])
    assert proj.get_page("p0003").regions[0].lines[0].text == "чистая благодапь четыре"
    assert proj.get_page("p0002").regions[0].lines[2].text == "ручная правка строки"

    hist = client.get("/api/project/live-intelligence/history")
    assert hist.status_code == 200
    ops = hist.json()["ops"]
    assert any(o["op_id"] == ap_data["op_id"] and o["rolled_back"] is True for o in ops)


def test_canonical_check_hardened_equal_key_evidence_report_id_and_journal(tmp_path: Path) -> None:
    from typolith.proofread.edit_journal import rollback_journal_op

    proj = _make_project(tmp_path / "canon_hardened", n_pages=1)
    _set_page_lines(
        proj,
        "p0001",
        [
            # Equal-key ("начале" vs "началѣ") on disagree without optical_alt -> ortho_variant, can_apply=False
            # Rare confident unflagged ("силою" vs "славою", dist=1.0) -> textual_variant, can_apply=False
            # OCR evidence ("слово" in optical_alt for "славо") -> ocr_typo, can_apply=True
            _line(
                "l1",
                "въ начале было славо и силою",
                status="disagree",
                conf=0.75,
                order=0,
                hypotheses=[Hypothesis(source="optical_alt", text="въ начале было слово и силою", conf=0.72)],
            ),
            _line("l2", "чистое слово диво", status="ok", conf=0.96, order=1),
        ],
    )
    # Remove optical hypothesis on l1 to test baseline_ocr recording without Hypothesis(source="optical") fabrication
    pg = proj.get_page("p0001")
    pg.regions[0].lines[0].hypotheses = [
        Hypothesis(source="optical_alt", text="въ начале было слово и силою", conf=0.72)
    ]
    proj.save_page(pg)

    client = TestClient(create_app(project_dir=proj.root))
    chk = client.post(
        "/api/project/canonical-check",
        json={"canonical_text": "въ началѣ было слово и славою чистое слово дѣло"},
    )
    assert chk.status_code == 200
    cdata = chk.json()
    assert cdata["report_id"].startswith("canon_")
    assert "p0001" in cdata["page_fingerprints"]

    by_pair = {(it["book_word"], it["canonical_word"]): it for it in cdata["items"]}
    assert by_pair[("начале", "началѣ")]["category"] == "ortho_variant"
    assert by_pair[("начале", "началѣ")]["can_apply"] is False
    assert by_pair[("диво", "дѣло")]["category"] == "textual_variant"
    assert by_pair[("диво", "дѣло")]["can_apply"] is False
    typo = by_pair[("славо", "слово")]
    assert typo["category"] == "ocr_typo"
    assert typo["can_apply"] is True

    # Invented or non-applicable fix/item_id is rejected
    ortho = by_pair[("начале", "началѣ")]
    disallowed = client.post(
        "/api/project/canonical-check/apply",
        json={"item_ids": [ortho["item_id"], "canon:999:p0001:l2:0"], "report_id": cdata["report_id"]},
    )
    assert disallowed.status_code == 200
    assert disallowed.json()["applied_fixes"] == 0
    assert disallowed.json()["skipped_disallowed"] == 2

    # Stale report_id -> 409 Conflict
    stale_rep = client.post(
        "/api/project/canonical-check/apply",
        json={"item_ids": [typo["item_id"]], "report_id": "canon_wrong"},
    )
    assert stale_rep.status_code == 409

    # Apply authorized item_id + fingerprints -> succeeds with journal op_id and baseline_ocr
    ap = client.post(
        "/api/project/canonical-check/apply",
        json={
            "item_ids": [typo["item_id"]],
            "report_id": cdata["report_id"],
            "expected_fingerprints": cdata["page_fingerprints"],
        },
    )
    assert ap.status_code == 200
    ap_data = ap.json()
    assert ap_data["applied_fixes"] == 1
    assert ap_data["op_id"]
    l1_after = proj.get_page("p0001").regions[0].lines[0]
    assert l1_after.text == "въ начале было слово и силою"
    assert l1_after.baseline_ocr == "въ начале было славо и силою"
    assert l1_after.last_edit_origin == "canon"
    assert not any(h.source == "optical" for h in l1_after.hypotheses)

    # Journal rollback restores cleanly
    rb = rollback_journal_op(proj, op_id=ap_data["op_id"])
    assert rb["lines_restored"] == 1
    assert proj.get_page("p0001").regions[0].lines[0].text == "въ начале было славо и силою"



def test_profile_export_attach_extract_threshold_symmetry(tmp_path: Path) -> None:
    vol1 = _make_project(tmp_path / "sym_vol1", n_pages=1)
    _set_page_lines(
        vol1,
        "p0001",
        [
            # count=2, precision=1.0 -> exported AND imported
            _line("l1", "благодать и единица", optical="благодапъ и единицо", status="verified", conf=0.95, order=0),
            _line("l2", "благодать святая", optical="благодапъ святая", status="verified", conf=0.95, order=1),
        ],
    )
    prof = export_typography_profile(vol1, name="Symmetry")
    exported_pairs = {(r["src"], r["dst"]) for r in prof["word_rules"]}
    assert ("благодапъ", "благодать") in exported_pairs
    assert ("единицо", "единица") not in exported_pairs

    vol2 = _make_project(tmp_path / "sym_vol2", n_pages=1)
    _set_page_lines(
        vol2,
        "p0001",
        [
            _line("l1", "благодапъ пребываетъ", optical="благодапъ пребываетъ", status="ok", conf=0.88, order=0),
        ],
    )
    att = attach_typography_profile(vol2, prof)
    assert att["attached_profile"]["word_rules_count"] == len(prof["word_rules"])
    sig = extract_book_correction_signals(vol2)
    extracted_pairs = {(r["src"], r["dst"]) for r in sig["word_rules"]}
    for pair in exported_pairs:
        assert pair in extracted_pairs
