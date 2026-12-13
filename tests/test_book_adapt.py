"""Tests for book-specific correction lexicon learning and safe application."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from typolith.api.app import create_app
from typolith.cli import main as cli_main
from typolith.ir.models import ColorSpan, Hypothesis, TextLine, TextRegion
from typolith.proofread.book_adapt import apply_book_lexicon, learn_book_lexicon
from typolith.storage.project import TypolithProject


def _build_lexicon_project(tmp_path: Path) -> TypolithProject:
    proj = TypolithProject.create_project(
        tmp_path / "book_lex", name="Lexicon Demo", script_profile="belarusian-hist"
    )
    pages_spec = [
        # 3 verified pages
        (
            "verified",
            [
                ("l1", "старыи слоўнік і город старыи", "старый слоўнік і город старый", []),
                ("l2", "другі город побач", "другі город побач", []),
            ],
        ),
        (
            "verified",
            [
                ("l1", "старыи запіс і город", "старый запіс і горад", []),
                ("l2", "усе словы город добрыя", "усе словы город добрыя", []),
            ],
        ),
        (
            "verified",
            [
                ("l1", "гэты старыи сшытак", "гэты старый сшытак", []),
            ],
        ),
        # 1 unverified page (with styling and without pre-existing optical hypothesis on l2)
        (
            "ok",
            [
                (
                    "l1",
                    "",
                    "Загаловак старыи тэкст тут",
                    [
                        ColorSpan(offset=10, length=6, color="#000000", kind="italic"),
                        ColorSpan(offset=17, length=5, color="#B22222", kind="rubric"),
                    ],
                ),
                ("l2", "", "чистый город старыи беларускій", []),
            ],
        ),
    ]

    for idx, (status, lines_spec) in enumerate(pages_spec, start=1):
        img_p = tmp_path / f"p{idx}.png"
        Image.new("RGB", (600, 200), (255, 255, 255)).save(img_p)
        proj.import_source(img_p)
        pid = f"p{idx:04d}"
        pg = proj.get_page(pid)
        ir_lines: list[TextLine] = []
        for row, (lid, opt_txt, active_txt, styles) in enumerate(lines_spec):
            hyps = []
            if opt_txt:
                hyps.append(Hypothesis(source="optical", text=opt_txt, conf=0.81, model_id="m1"))
            ir_lines.append(
                TextLine(
                    id=f"{pid}_{lid}",
                    reading_order=row,
                    baseline=[(20, 40 + row * 40), (520, 40 + row * 40)],
                    polygon=[(20, 20 + row * 40), (520, 20 + row * 40), (520, 50 + row * 40), (20, 50 + row * 40)],
                    text=active_txt,
                    conf=0.81 if status != "verified" else 0.99,
                    status=status,  # type: ignore[arg-type]
                    hypotheses=hyps,
                    styles=styles,
                )
            )
        pg.regions = [
            TextRegion(
                id=f"{pid}_r1",
                reading_order=0,
                region_type="paragraph",
                polygon=[(10, 10), (580, 10), (580, 180), (10, 180)],
                lines=ir_lines,
            )
        ]
        proj.save_page(pg)

    return proj


def test_learn_and_apply_book_lexicon_preserves_verified_and_styles(tmp_path: Path) -> None:
    proj = _build_lexicon_project(tmp_path)

    learned = learn_book_lexicon(proj, min_verified_pages=3, min_count=2, min_precision=0.85)
    assert learned["ready"] is True
    assert learned["verified_pages"] == 3
    assert learned["verified_lines_with_optical"] == 5

    rule_map = {r["src"]: r for r in learned["rules"]}
    assert "старыи" in rule_map
    assert rule_map["старыи"]["dst"] == "старый"
    assert rule_map["старыи"]["count"] == 4
    assert rule_map["старыи"]["precision"] == 1.0
    assert rule_map["старыи"]["unverified_hits"] == 2
    # "город" was kept unchanged 3 times vs 1 correction -> must be blocked by precision guard
    assert "город" not in rule_map

    assert learned["total_matches"] == 2
    assert learned["matches"][0]["page_id"] == "p0004"

    # Explicit rule containing a word that also appears on verified pages -> verified must be skipped
    res = apply_book_lexicon(proj, rules=[("старыи", "старый"), ("город", "горад")])
    assert res["skipped_verified"] >= 1
    assert res["lines_changed"] == 2
    assert res["pages_changed"] == 1

    # Verified page p0001 must remain untouched
    p1 = proj.get_page("p0001")
    assert p1.regions[0].lines[0].text == "старый слоўнік і город старый"
    assert p1.regions[0].lines[1].text == "другі город побач"

    # Unverified page p0004 must preserve optical baseline and valid style spans
    p4 = proj.get_page("p0004")
    l1 = p4.regions[0].lines[0]
    assert l1.text == "Загаловак старый тэкст тут"
    assert l1.baseline_ocr == "Загаловак старыи тэкст тут"
    assert l1.last_edit_origin == "lexicon"
    assert len(l1.styles) == 2
    assert l1.text[l1.styles[0].offset : l1.styles[0].offset + l1.styles[0].length] == "старый"
    assert l1.text[l1.styles[1].offset : l1.styles[1].offset + l1.styles[1].length] == "тэкст"

    l2 = p4.regions[0].lines[1]
    assert l2.text == "чистый горад старый беларускій"
    assert l2.baseline_ocr == "чистый город старыи беларускій"
    assert l2.last_edit_origin == "lexicon"


def test_book_lexicon_api_and_cli(tmp_path: Path, capsys) -> None:
    proj_dir_api = tmp_path / "api_proj"
    proj_api = _build_lexicon_project(proj_dir_api)
    app = create_app(project_dir=proj_api.root)
    client = TestClient(app)

    resp_get = client.get("/api/project/book-lexicon")
    assert resp_get.status_code == 200
    data_get = resp_get.json()
    assert data_get["ready"] is True
    assert data_get["rules_count"] == 1
    assert data_get["rules"][0]["src"] == "старыи"

    resp_post = client.post(
        "/api/project/book-lexicon/apply",
        json={"rules": [{"src": "старыи", "dst": "старый"}]},
    )
    assert resp_post.status_code == 200
    data_post = resp_post.json()
    assert data_post["lines_changed"] == 2
    assert data_post["occurrences_replaced"] == 2

    # CLI dry-run + --apply
    proj_dir_cli = tmp_path / "cli_proj"
    proj_cli = _build_lexicon_project(proj_dir_cli)
    capsys.readouterr()
    rc_dry = cli_main(["book-lexicon", str(proj_cli.root)])
    assert rc_dry == 0
    dry_out = json.loads(capsys.readouterr().out)
    assert dry_out["rules_count"] == 1

    rc_apply = cli_main(["book-lexicon", str(proj_cli.root), "--apply"])
    assert rc_apply == 0
    apply_out = json.loads(capsys.readouterr().out)
    assert apply_out["lines_changed"] == 2
    assert apply_out["pages_changed"] == 1


def test_book_lexicon_review_spans_homographs_journal_and_stage2_manual_guard(
    tmp_path: Path, monkeypatch
) -> None:
    from typolith.ir.models import ReviewSpan
    from typolith.proofread import book_adapt as book_adapt_mod
    from typolith.proofread.edit_journal import rollback_journal_op

    proj = _build_lexicon_project(tmp_path / "safety_lex")

    # Add homograph edits on verified p0001..p0003 and review_span after target token on p0004 l1
    for pid in ("p0001", "p0002", "p0003"):
        pg = proj.get_page(pid)
        ln = pg.regions[0].lines[0]
        ln.text = f"{ln.text} міръ ѣсть"
        opt = ln.hypotheses[0]
        opt.text = f"{opt.text} миръ есть"
        proj.save_page(pg)

    p4 = proj.get_page("p0004")
    p4_l1 = p4.regions[0].lines[0]
    p4_l1.review_spans = [
        ReviewSpan(
            offset=p4_l1.text.index("тэкст"),
            length=len("тэкст"),
            severity="letter",
            risk=0.6,
            stratum="A",
            candidates=["тэкст"],
        )
    ]
    proj.save_page(p4)

    learned = learn_book_lexicon(proj, min_verified_pages=3, min_count=2, min_precision=0.85)
    rule_pairs = {(r["src"], r["dst"]) for r in learned["rules"]}
    assert ("старыи", "старый") in rule_pairs
    assert ("миръ", "міръ") not in rule_pairs
    assert ("есть", "ѣсть") not in rule_pairs

    res = apply_book_lexicon(proj, min_verified_pages=3, min_count=2, min_precision=0.85)
    assert res["op_id"]
    p4_after = proj.get_page("p0004")
    l1_after = p4_after.regions[0].lines[0]
    assert l1_after.last_edit_origin == "lexicon"
    assert len(l1_after.review_spans) == 1
    rs = l1_after.review_spans[0]
    assert l1_after.text[rs.offset : rs.offset + rs.length] == "тэкст"

    rb = rollback_journal_op(proj, op_id=res["op_id"])
    assert rb["lines_restored"] == 2
    assert proj.get_page("p0004").regions[0].lines[0].text == "Загаловак старыи тэкст тут"

    # Stage 2 refine_flagged: skip manually edited flagged lines while refining untouched flagged lines
    p4 = proj.get_page("p0004")
    p4.regions[0].lines[0].status = "low_conf"
    p4.regions[0].lines[0].baseline_ocr = "Загаловак старыи тэкст тут"
    p4.regions[0].lines[0].text = "Загаловак ручная правка"
    p4.regions[0].lines[0].last_edit_origin = "user"
    p4.regions[0].lines[1].status = "low_conf"
    p4.regions[0].lines[1].baseline_ocr = p4.regions[0].lines[1].text
    p4.regions[0].lines[1].last_edit_origin = "ocr"
    proj.save_page(p4)

    class _StubOpticalEngine:
        meta = type("Meta", (), {"normalize_unicode": "NFC"})()

        def recognize_lines(self, *, image_path, lines, **kwargs):
            only_ids = kwargs.get("only_line_ids")
            out = []
            for ln in lines:
                if only_ids is not None and ln.id not in only_ids:
                    out.append(ln)
                else:
                    out.append(ln.model_copy(update={"text": "уточнённое слово", "status": "ok", "conf": 0.96}))
            return out

    import typolith.engines.optical as optical_mod

    monkeypatch.setattr(optical_mod, "load_optical_engine", lambda **kwargs: _StubOpticalEngine())
    adapt_res = book_adapt_mod.run_book_self_adaptation(
        proj,
        model_path=tmp_path / "dummy.onnx",
        train_optical=False,
        train_lm=False,
        refine_flagged=True,
        page_ids=["p0004"],
        restore_scan="off",
    )
    ref = adapt_res["refinement"]
    assert ref["skipped_manual"] == 1
    assert ref["lines_refined"] == 1
    assert ref["lines_resolved"] == 1
    p4_refined = proj.get_page("p0004")
    assert p4_refined.regions[0].lines[0].text == "Загаловак ручная правка"
    assert p4_refined.regions[0].lines[1].text == "уточнённое слово"
    assert p4_refined.regions[0].lines[1].last_edit_origin == "ocr"
