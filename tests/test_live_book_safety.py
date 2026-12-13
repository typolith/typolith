from __future__ import annotations

from pathlib import Path

import pytest

from typolith.proofread.live_book_safety import (
    MIN_REJECTIONS_FOR_BLACKLIST,
    beta_lower_bound,
    check_homograph_guard,
    compute_rejected_words,
    dismissals_path,
    evaluate_word_rule_stats,
    is_prereform_minimal_pair,
    load_keep_as_is_signals,
    make_proposal_id,
    record_keep_as_is,
    wilson_lower_bound,
)
from typolith.storage.project import TypolithProject


@pytest.mark.parametrize(
    ("src", "dst"),
    [
        ("миръ", "міръ"),
        ("есть", "ѣсть"),
        ("все", "всѣ"),
        ("ъ", "ь"),
        ("и", "і"),
    ],
)
def test_homographs_and_minimal_pairs_require_context(src: str, dst: str) -> None:
    blocked, reason = check_homograph_guard(src, dst)
    assert blocked is True
    assert reason in {"historical_homograph", "prereform_minimal_pair"}
    assert check_homograph_guard(src, dst, context_verified=True) == (False, None)


def test_prereform_pair_detection_for_letters_and_hard_sign() -> None:
    assert is_prereform_minimal_pair("ъ", "ь") is True
    assert is_prereform_minimal_pair("и", "і") is True
    assert is_prereform_minimal_pair("столъ", "стол") is True
    assert is_prereform_minimal_pair("столъ", "столи") is False


def test_genuine_ocr_typos_are_allowed() -> None:
    assert check_homograph_guard("благодапъ", "благодать") == (False, None)
    assert check_homograph_guard("молишва", "молитва") == (False, None)


def test_verified_vocabulary_veto_wins_over_context() -> None:
    assert check_homograph_guard(
        "миръ",
        "міръ",
        verified_vocab={"миръ": 1},
        context_verified=True,
    ) == (True, "verified_veto")
    assert check_homograph_guard(
        "благодать",
        "благодать",
        verified_vocab={"благодать": 1},
    ) == (True, "verified_veto")
    assert check_homograph_guard(
        "слово",
        "слово",
        verified_vocab={"слово": 0},
    ) == (False, None)


def test_lower_bounds_monotonic_and_zero_safe() -> None:
    assert wilson_lower_bound(0, 0) == 0.0
    assert wilson_lower_bound(0, 10) == 0.0
    assert beta_lower_bound(0, 0) == 0.0
    assert wilson_lower_bound(2, 2) < wilson_lower_bound(10, 10)
    assert wilson_lower_bound(1, 10) < wilson_lower_bound(5, 10)
    assert beta_lower_bound(2, 2) < beta_lower_bound(10, 10)
    assert beta_lower_bound(1, 10) < beta_lower_bound(5, 10)


def test_evaluate_word_rule_stats() -> None:
    strong = evaluate_word_rule_stats(10, 0)
    assert strong["trials"] == 10
    assert strong["precision"] == 1.0
    assert strong["is_strong"] is True

    weak = evaluate_word_rule_stats(2, 1)
    assert weak["trials"] == 3
    assert weak["is_strong"] is False

    empty = evaluate_word_rule_stats(0, 0)
    assert empty["trials"] == 0
    assert empty["is_strong"] is False


def test_compute_rejected_words_requires_three_rejections() -> None:
    assert MIN_REJECTIONS_FOR_BLACKLIST == 3
    assert compute_rejected_words(
        [{"src": "слово", "count": 2, "unchanged_count": 0}]
    ) == set()

    rules = [{"src": "слово", "count": 3, "unchanged_count": 0}]
    assert compute_rejected_words(rules) == {"слово"}
    assert compute_rejected_words(rules, verified_vocab={"слово": 1}) == set()
    assert compute_rejected_words(rules, dismissed_by_src={"слово": 1}) == set()
    assert compute_rejected_words(
        [{"src": "слово", "count": 3, "unchanged_count": 1}]
    ) == set()


def test_keep_as_is_persistence_and_deduplication(tmp_path: Path) -> None:
    project = TypolithProject.create_project(tmp_path / "proj", "TestBook")

    first = record_keep_as_is(
        project,
        page_id="page-1",
        line_id="line-1",
        original="миръ",
        replacement="міръ",
        reason="first",
    )
    assert first["recorded"] is True
    assert first["total_events"] == 1

    path = dismissals_path(project)
    assert path.exists()

    second = record_keep_as_is(
        project,
        page_id="page-1",
        line_id="line-1",
        original="миръ",
        replacement="міръ",
        reason="second",
    )
    assert second["total_events"] == 1

    signals = load_keep_as_is_signals(project)
    assert len(signals["events"]) == 1
    assert signals["events"][0]["reason"] == "second"
    assert signals["by_pair"][("миръ", "міръ")] == 1
    assert signals["by_original"]["миръ"] == 1
    assert (
        "page-1",
        "line-1",
        "миръ",
        "міръ",
    ) in signals["dismissed_keys"]


def test_corrupt_dismissals_are_preserved(tmp_path: Path) -> None:
    project = TypolithProject.create_project(tmp_path / "proj", "TestBook")
    path = dismissals_path(project)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{invalid", encoding="utf-8")

    signals = load_keep_as_is_signals(project)
    assert signals["events"] == []
    assert not path.exists()
    assert path.with_name(path.name + ".corrupt").exists()

    path.write_text("still invalid", encoding="utf-8")
    signals = load_keep_as_is_signals(project)
    assert signals["events"] == []
    assert list(path.parent.glob(path.name + ".corrupt.*"))


def test_record_keep_as_is_preserves_corrupt_file(tmp_path: Path) -> None:
    project = TypolithProject.create_project(tmp_path / "proj", "TestBook")
    path = dismissals_path(project)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{invalid", encoding="utf-8")

    summary = record_keep_as_is(
        project,
        page_id="page-1",
        line_id="line-1",
        original="слово",
        replacement="слава",
    )
    assert summary["recorded"] is True
    assert path.exists()
    assert list(path.parent.glob(path.name + ".corrupt.*"))


def test_make_proposal_id_is_content_bound() -> None:
    base = make_proposal_id("p", "l", 1, 2, "миръ", "міръ", "миръ текст")
    assert base.startswith("prop_")
    assert base == make_proposal_id("p", "l", 1, 2, "миръ", "міръ", "миръ текст")
    assert base != make_proposal_id("p", "l", 1, 2, "миръ", "мир", "миръ текст")
    assert base != make_proposal_id("p", "l", 1, 2, "миръ", "міръ", "другой текст")
