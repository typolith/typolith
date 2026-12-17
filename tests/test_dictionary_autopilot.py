from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image

from typolith.cli import main as cli_main
from typolith.ir.models import ColorSpan, Page, TextLine, TextRegion
from typolith.storage.project import TypolithProject
import typolith.proofread.dictionary_autopilot as autopilot
from typolith.proofread.dictionary_autopilot import (
    audit_article_structure,
    format_autopilot_markdown,
    run_dictionary_autopilot,
)


def _construct(model: type, **values: Any) -> Any:
    if hasattr(model, "model_construct"):
        return model.model_construct(**values)
    return model(**values)


def _make_page(page_id: int, texts: list[str]) -> Page:
    lines = [
        _construct(
            TextLine,
            id=f"l{page_id}_{i}",
            polygon=[(50, 50 + i * 40), (450, 50 + i * 40), (450, 80 + i * 40), (50, 80 + i * 40)],
            text=text,
        )
        for i, text in enumerate(texts)
    ]
    region = _construct(
        TextRegion,
        id=f"r{page_id}",
        polygon=[(0, 0), (1000, 0), (1000, 1000), (0, 1000)],
        lines=lines,
    )
    return _construct(Page, id=page_id, width=1000, height=1000, regions=[region])


def _empty_quality(total_pages: int = 3) -> dict[str, Any]:
    return {
        "total_pages": total_pages,
        "total_headwords": 0,
        "overall_lnds_pct": 100.0,
        "column_swap_suspects": 0,
        "anomalies": [],
        "numbering": {"issue_count": 0, "reversals": [], "duplicate_numbers": [], "gaps": []},
        "page_line_counts": {"issues": []},
    }


def _entry(
    entry_id: str,
    headword: str,
    page_id: int,
    raw_text: str,
    *,
    cross_refs: list[str] | None = None,
    is_cross_ref_only: bool = False,
    senses: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "id": entry_id,
        "seq": 1,
        "headword": headword,
        "normalized_headword": headword.casefold(),
        "cross_refs": cross_refs or [],
        "is_cross_ref_only": is_cross_ref_only,
        "page_id": page_id,
        "end_page_id": page_id,
        "page_ids": [page_id],
        "raw_text": raw_text,
        "senses": senses or [],
        "grammar_labels": [],
    }


def test_audit_article_structure_detects_structural_defects() -> None:
    entries = [
        _entry("e1", "Азъ", 1, "Азъ — начало (без закрытия"),
        _entry("e2", "Буки", 2, "Буки — [см. Бѣлый."),
        _entry("e3", "Веди", 3, "Веди — «незакрыто. см. Яблоко."),
        _entry("e4", "Глаголь", 4, "Глаголь —"),
        _entry("e5", "Добро", 5, "Добро " + "а" * 5000),
    ]

    result = audit_article_structure(entries)

    assert result["total_entries"] == 5
    assert result["headword_index_size"] == 5
    assert result["counts"]["unbalanced_brackets"] == 3
    assert result["counts"]["dangling_cross_refs"] == 2
    assert result["counts"]["empty_definitions"] == 1
    assert result["counts"]["oversized_entries"] == 1
    assert result["counts"]["total_issues"] == 7

    pairs = {f["entry_id"]: f["pairs"] for f in result["unbalanced_brackets"]}
    assert pairs == {"e1": ["()"], "e2": ["[]"], "e3": ["«»"]}

    dangling = {f["entry_id"]: f for f in result["dangling_cross_refs"]}
    assert dangling["e2"]["normalized_target"] == "бѣлыи"
    assert dangling["e2"]["in_volume_range"] is True
    assert dangling["e3"]["normalized_target"] == "яблоко"
    assert dangling["e3"]["in_volume_range"] is False

    assert result["empty_definitions"][0]["entry_id"] == "e4"
    assert result["empty_definitions"][0]["body_letters"] == 0
    assert result["oversized_entries"][0]["entry_id"] == "e5"


def test_audit_article_structure_uses_p95_threshold_for_large_collections() -> None:
    entries = [
        _entry(f"n{i}", f"Слово{i}", i + 1, f"Слово{i} — " + "а" * 1900)
        for i in range(19)
    ]
    entries.append(_entry("big", "Огромное", 20, "Огромное — " + "а" * 7000))

    result = audit_article_structure(entries, max_entry_chars=4000)

    assert result["threshold_chars"] > 4000
    assert result["counts"]["oversized_entries"] == 1
    assert result["oversized_entries"][0]["entry_id"] == "big"
    assert result["oversized_entries"][0]["char_len"] == len("Огромное — " + "а" * 7000)
    assert result["oversized_entries"][0]["threshold"] == result["threshold_chars"]


def test_run_dictionary_autopilot_scores_and_truncates_priority_pages(
    monkeypatch: Any,
) -> None:
    quality = _empty_quality()
    quality["column_swap_suspects"] = 1
    quality["anomalies"] = [
        {"kind": "out_of_order", "page_id": 1, "headword": "Азъ"},
        {"kind": "column_order_swap", "page_id": 2, "headword": "Буки"},
    ]
    quality["numbering"]["reversals"] = [{"page_id": 1}]
    quality["numbering"]["gaps"] = [{"after_page_id": 2, "before_page_id": 3}]
    quality["page_line_counts"]["issues"] = [{"kind": "empty_page", "page_id": 3}]

    entries = [
        _entry("e1", "Азъ", 1, "Азъ — начало (без закрытия"),
        _entry("e2", "Буки", 2, "Буки — см. Бѣлый."),
        _entry("e3", "Веди", 2, "Веди — см. Яблоко."),
        _entry("e4", "Глаголь", 1, "Глаголь —"),
        _entry("e5", "Добро", 3, "Добро " + "а" * 5000),
    ]

    calls: dict[str, Any] = {}

    def fake_audit(project_or_pages: Any, **kwargs: Any) -> dict[str, Any]:
        calls["audit_kwargs"] = kwargs
        return quality

    def fake_parse(pages: Any, **kwargs: Any) -> dict[str, Any]:
        calls["parse_pages"] = pages
        return {"total_entries": len(entries), "entries": entries}

    monkeypatch.setattr(autopilot, "audit_dictionary_quality", fake_audit)
    monkeypatch.setattr(autopilot, "parse_dictionary_entries", fake_parse)

    pages = [_make_page(1, ["Азъ"]), _make_page(2, ["Буки"]), _make_page(3, ["Добро"])]
    report = run_dictionary_autopilot(pages, max_priority_pages=2, limit_entries=300)

    assert calls["audit_kwargs"]["limit_entries"] == 1000
    assert report["total_problem_pages"] == 3
    assert report["shown_priority_pages"] == 2
    assert report["truncated_pages"] == 1

    priority = report["priority_pages"]
    assert [item["page_id"] for item in priority] == [1, 2]
    assert priority[0]["score"] == 14
    assert priority[0]["reasons"] == {
        "alphabet_anomaly": 1,
        "numbering_issue": 1,
        "unbalanced_brackets": 1,
        "empty_definition": 1,
    }
    assert priority[1]["score"] == 11
    assert priority[1]["reasons"] == {
        "column_swap_suspect": 1,
        "dangling_cross_ref_in_range": 1,
    }

    markdown = format_autopilot_markdown(report)
    assert "Dictionary Autopilot Report" in markdown
    assert "| Pages / Страниц | 3 |" in markdown
    assert "| 1 | 1 | 14 |" in markdown
    assert "| 2 | 2 | 11 |" in markdown
    assert "Truncated / Усечено" in markdown
    assert "1 problem page(s) not shown" in markdown
    assert "Unbalanced brackets" in markdown


def test_run_dictionary_autopilot_handles_missed_text_failure(
    monkeypatch: Any,
) -> None:
    class StubProject:
        def get_page(self, page_id: Any) -> Any:
            return None

    def fail_scan(project: Any) -> dict[str, Any]:
        raise RuntimeError("scan unavailable")

    monkeypatch.setattr(autopilot, "audit_dictionary_quality", lambda *a, **k: _empty_quality(1))
    monkeypatch.setattr(
        autopilot,
        "parse_project_dictionary",
        lambda *a, **k: {"total_entries": 0, "entries": []},
    )
    monkeypatch.setattr(autopilot, "scan_project_missed_text", fail_scan)

    report = run_dictionary_autopilot(StubProject(), include_missed_text=True)

    assert report["missed_text"] == {"error": "scan unavailable", "cards": []}
    assert report["priority_pages"] == []
    assert report["total_problem_pages"] == 0
    assert report["truncated_pages"] == 0


def test_cli_dict_autopilot_end_to_end(tmp_path: Path, capsys: Any) -> None:
    proj = TypolithProject.create_project(
        tmp_path / "dict_proj", name="Test Dict", script_profile="pre-1918"
    )
    img_path = tmp_path / "p1.png"
    Image.new("RGB", (600, 800), (255, 255, 255)).save(img_path)
    pages = proj.import_source(img_path, dpi=300)
    pid = pages[0].id
    page = proj.get_page(pid)
    page.regions = [
        TextRegion(
            id="r1",
            polygon=[(20, 20), (580, 20), (580, 400), (20, 400)],
            lines=[
                TextLine(
                    id="l1",
                    polygon=[(30, 30), (500, 30), (500, 60), (30, 60)],
                    text="АЗЪ, местоим. (незакрыто",
                    status="ok",
                    styles=[ColorSpan(offset=0, length=3, kind="bold")],
                ),
            ],
        )
    ]
    proj.save_page(page)

    out_json = tmp_path / "out" / "autopilot.json"
    out_md = tmp_path / "out" / "autopilot.md"
    rc = cli_main(
        [
            "dict-autopilot",
            str(proj.root),
            "--alphabet",
            "pre-1918",
            "--max-pages",
            "10",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
            "--md",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr().out
    assert "Dictionary Autopilot Report" in captured
    assert out_json.exists()
    assert out_md.exists()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["total_pages"] == 1
    assert payload["article_structure"]["counts"]["unbalanced_brackets"] == 1
