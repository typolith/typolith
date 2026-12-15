from __future__ import annotations

import gzip
import json
import math
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

try:  # pragma: no cover - compatibility import path
    from typolith.storage.project import TypolithProject
except ImportError:  # pragma: no cover
    from typolith.project import TypolithProject

from typolith.api.app import create_app
from typolith.proofread.book_intel_wave2 import (
    BookIntelJobManager,
    PairwiseBeamReranker,
    PairwiseExample,
    VisualPrototypeGallery,
    bayesian_profile_transfer,
    evaluate_reranker_group_cv,
    extract_visual_descriptor,
)
from typolith.proofread.book_state import (
    BookState,
    encode_nbest_patches,
    reconstruct_nbest_candidates,
    select_active_review_lines,
    single_pass_m7_rerank,
    verify_incremental_equivalence,
)
from typolith.proofread.domain_profile import (
    load_domain_profile,
    resolve_domain_profile_key,
)
from typolith.proofread.pass1_cache import (
    load_pass1_cache,
    pass1_page_cache_path,
    save_pass1_cache,
)


_TERMINAL_STATUSES = {
    "done",
    "completed",
    "succeeded",
    "success",
    "finished",
    "failed",
    "error",
    "cancelled",
    "canceled",
}


def _new_project(tmp_path: Path, name: str = "Wave2", script_profile: str = "cu-synodal") -> TypolithProject:
    return TypolithProject.create_project(
        tmp_path / name, name=name, script_profile=script_profile
    )


def _line(
    line_id: str,
    text: str,
    *,
    baseline: str | None = None,
    status: str = "draft",
    locked: bool | None = None,
    conf: float = 0.5,
    origin: str = "import",
) -> dict:
    row = {
        "id": line_id,
        "text": text,
        "baseline_ocr": text if baseline is None else baseline,
        "status": status,
        "conf": conf,
        "last_edit_origin": origin,
    }
    if locked is not None:
        row["locked"] = locked
    return row


def _patches(base: str, candidate: str, opt_score: float, lm_score: float) -> list[dict]:
    return encode_nbest_patches(
        base,
        [
            {
                "text": candidate,
                "opt_score": opt_score,
                "lm_score": lm_score,
                "source": "synthetic",
            }
        ],
        max_k=8,
    )


def _pass1_record(base: str, candidate: str, opt_score: float, lm_score: float) -> dict:
    return {
        "cascade_pred": base,
        "conf": 0.3,
        "opt_score": 0.0,
        "lm_score": 0.0,
        "nbest_patches": _patches(base, candidate, opt_score, lm_score),
    }


def _candidate(
    text: str,
    *,
    delta_opt: float,
    distinct: float,
    confirmed: float,
    opt_score: float = 0.5,
    lm_score: float = 0.0,
    source: str = "synthetic",
) -> dict:
    return {
        "text": text,
        "opt_score": opt_score,
        "lm_score": lm_score,
        "delta_opt": delta_opt,
        "mean_log1p_distinct_pages": distinct,
        "distinct_page_impact": distinct,
        "confirmed_pair_bonus": confirmed,
        "book_support": distinct + confirmed,
        "source": source,
    }


def _job_id(job: dict) -> str:
    for key in ("job_id", "id"):
        if key in job:
            return str(job[key])
    raise AssertionError(f"job has no id: {job!r}")


def _job_status(job: dict) -> str:
    return str(job.get("status", "")).lower()


def _wait_job(getter, job_id: str, *, timeout: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout
    last: dict | None = None
    while time.monotonic() < deadline:
        last = getter(job_id)
        if _job_status(last) in _TERMINAL_STATUSES:
            return last
        time.sleep(0.01)
    raise AssertionError(f"job {job_id} did not finish in time: {last!r}")


def _poll_api_job(client: TestClient, base: str, job_id: str, *, timeout: float = 10.0) -> dict:
    def getter(jid: str) -> dict:
        resp = client.get(f"{base}/jobs/{jid}")
        assert resp.status_code == 200
        return resp.json()

    return _wait_job(getter, job_id, timeout=timeout)


def _result_label(item) -> str | None:
    if isinstance(item, dict):
        for key in ("label", "prototype_label", "name"):
            if key in item:
                return item[key]
        prototype = item.get("prototype")
        if isinstance(prototype, dict):
            for key in ("label", "name"):
                if key in prototype:
                    return prototype[key]
    for attr in ("label", "prototype_label", "name"):
        if hasattr(item, attr):
            return getattr(item, attr)
    return None


def _shape_image(kind: str, size: int = 64) -> Image.Image:
    arr = np.full((size, size), 255, dtype=np.uint8)
    if kind == "horizontal":
        arr[27:37, 5:59] = 0
    elif kind == "vertical":
        arr[5:59, 27:37] = 0
    elif kind == "cross":
        for i in range(8, 56):
            arr[max(0, i - 2) : min(size, i + 3), max(0, i - 2) : min(size, i + 3)] = 0
            arr[max(0, i - 2) : min(size, i + 3), max(0, size - 1 - i - 2) : min(size, size - 1 - i + 3)] = 0
    else:
        raise ValueError(kind)
    return Image.fromarray(arr, mode="L")


# ---------------------------------------------------------------------------
# pass1 cache v3
# ---------------------------------------------------------------------------


def test_pass1_cache_v3_round_trip_and_legacy_v2_page_file(tmp_path: Path) -> None:
    proj = _new_project(tmp_path, name="CacheRoundTrip")

    records = {
        "l001": {
            "cascade_pred": "alpha",
            "tea_pred": "alpha",
            "stu_pred": "alpha",
            "skep_pred": "alpha",
            "tea_mean_conf": 0.8,
            "tea_min_char_conf": 0.7,
            "conf": 0.85,
            "status": "verified",
            "opt_score": 0.75,
            "lm_score": -1.25,
            "nbest_patches": [
                {
                    "start": 0,
                    "end": 5,
                    "replacement": "alpha",
                    "opt_score": 0.75,
                    "lm_score": -1.25,
                    "source": "synthetic",
                }
            ],
            "ignored_field": "drop-me",
        },
        "l002": {
            "conf": 0.4,
            "status": "draft",
            "opt_score": 0.2,
            "lm_score": -2.0,
        },
    }

    written = save_pass1_cache(proj, "p0001", records)
    assert written == 2
    assert pass1_page_cache_path(proj, "p0001").is_file()

    loaded = load_pass1_cache(proj)
    rec1 = loaded["p0001::l001"]
    assert rec1["opt_score"] == pytest.approx(0.75)
    assert rec1["lm_score"] == pytest.approx(-1.25)
    assert rec1["nbest_patches"] == records["l001"]["nbest_patches"]
    assert rec1["conf"] == pytest.approx(0.85)
    assert rec1["status"] == "verified"
    assert "ignored_field" not in rec1

    rec2 = loaded["p0001::l002"]
    assert rec2["opt_score"] == pytest.approx(0.2)
    assert rec2["lm_score"] == pytest.approx(-2.0)

    legacy_path = pass1_page_cache_path(proj, "p0002")
    legacy_payload = {
        "version": 2,
        "records": {
            "l001": {
                "cascade_pred": "word",
                "conf": 0.9,
            }
        },
    }
    legacy_path.parent.mkdir(parents=True, exist_ok=True)
    legacy_path.write_bytes(
        gzip.compress(json.dumps(legacy_payload, ensure_ascii=False).encode("utf-8"))
    )

    reloaded = load_pass1_cache(proj)
    assert reloaded["p0002::l001"]["cascade_pred"] == "word"
    assert reloaded["p0002::l001"]["conf"] == pytest.approx(0.9)


# ---------------------------------------------------------------------------
# en_liturgical domain profile
# ---------------------------------------------------------------------------


def test_en_liturgical_profile_aliases_and_typikon_symbols() -> None:
    assert resolve_domain_profile_key("en") == "en_liturgical"
    assert resolve_domain_profile_key("EN") == "en_liturgical"
    assert resolve_domain_profile_key("en-liturgical") == "en_liturgical"
    assert resolve_domain_profile_key("en_liturgical") == "en_liturgical"
    assert resolve_domain_profile_key("english-liturgical") == "en_liturgical"

    profile = load_domain_profile("en_liturgical")
    assert profile["strip_final_hard_sign"] is False

    palette_chars = {
        entry["char"]
        for group in profile.get("palette", [])
        for entry in group.get("chars", [])
        if isinstance(entry, dict) and "char" in entry
    }
    for codepoint in range(0x1F540, 0x1F546):
        assert chr(codepoint) in palette_chars


# ---------------------------------------------------------------------------
# n-best patch encoding / reconstruction
# ---------------------------------------------------------------------------


def test_encode_nbest_patches_nfc_minimal_span_and_max_k() -> None:
    base = "cafe color"
    candidates = [
        {
            "text": "cafe\u0301 color",
            "opt_score": 0.9,
            "lm_score": -0.1,
            "source": "first",
        },
        {
            "text": "cafe colour",
            "opt_score": 0.8,
            "lm_score": -0.2,
            "source": "second",
        },
    ]

    patches = encode_nbest_patches(base, candidates, max_k=8)
    assert len(patches) == 2

    first = patches[0]
    assert first["start"] == 3
    assert first["end"] == 4
    assert first["replacement"] == "é"
    assert first["opt_score"] == pytest.approx(0.9)
    assert first["lm_score"] == pytest.approx(-0.1)
    assert first["source"] == "first"

    many = [
        {
            "text": f"cafe color {i}",
            "opt_score": 0.9 - i * 0.01,
            "lm_score": -0.1 - i * 0.01,
            "source": f"s{i}",
        }
        for i in range(10)
    ]
    assert len(encode_nbest_patches(base, many, max_k=8)) == 8

    reconstructed = reconstruct_nbest_candidates(
        base, patches, base_opt_score=0.05, base_lm_score=-3.0
    )
    by_text = {cand["text"]: cand for cand in reconstructed}
    assert "café color" in by_text
    assert "cafe colour" in by_text
    assert by_text["café color"]["opt_score"] == pytest.approx(0.9)
    assert by_text["café color"]["lm_score"] == pytest.approx(-0.1)


# ---------------------------------------------------------------------------
# BookState incremental maintenance
# ---------------------------------------------------------------------------


def test_book_state_incremental_equivalence_edit_and_remove(tmp_path: Path) -> None:
    pages = {
        "p0001": [_line("l001", "alpha beta"), _line("l002", "gamma")],
        "p0002": [_line("l001", "alpha delta")],
    }
    full = BookState.from_pages(pages)

    inc = BookState.from_pages({})
    inc.update_page("p0001", pages["p0001"])
    inc.update_page("p0002", pages["p0002"])

    check = verify_incremental_equivalence(full, inc)
    assert check["equivalent"] is True
    assert check["full_fingerprint"] == check["inc_fingerprint"]
    assert full.fingerprint() == inc.fingerprint()

    edited_full = BookState.from_pages(
        {
            "p0001": [_line("l001", "alpha beta"), _line("l002", "gamma")],
            "p0002": [_line("l001", "beta delta")],
        }
    )
    inc.update_page("p0002", [_line("l001", "beta delta")])
    assert verify_incremental_equivalence(edited_full, inc)["equivalent"] is True

    # Multi-page word tracking follows edits and removals.
    word_state = BookState.from_pages(
        {
            "p0001": [_line("l001", "alpha")],
            "p0002": [_line("l001", "alpha")],
        }
    )
    assert word_state.summary()["multi_page_words"] >= 1

    word_state.update_page("p0002", [_line("l001", "beta")])
    summary = word_state.summary()
    assert summary["multi_page_words"] == 0
    assert summary["unique_words"] == 2

    word_state.remove_page("p0002")
    summary = word_state.summary()
    assert summary["pages_count"] == 1
    assert summary["lines_count"] == 1
    assert summary["multi_page_words"] == 0

    for key in (
        "pages_count",
        "lines_count",
        "locked_lines",
        "unique_words",
        "multi_page_words",
        "confirmed_pair_types",
        "fingerprint",
    ):
        assert key in summary

    inc.remove_page("p0002")
    removed_full = BookState.from_pages(
        {"p0001": [_line("l001", "alpha beta"), _line("l002", "gamma")]}
    )
    assert verify_incremental_equivalence(removed_full, inc)["equivalent"] is True


# ---------------------------------------------------------------------------
# active review selection
# ---------------------------------------------------------------------------


def test_select_active_review_lines_limit_locked_and_page_balance() -> None:
    pages = {}
    for page_index in range(3):
        page_id = f"p{page_index + 1:04d}"
        pages[page_id] = [
            _line(
                f"l{line_index}",
                f"common word{line_index}",
                status="draft",
                locked=(page_index == 0 and line_index == 0),
                conf=0.2,
            )
            for line_index in range(4)
        ]

    state = BookState.from_pages(
        pages,
        pass1_cache={
            "p0001::l001": {"conf": 0.1, "opt_score": 0.1, "lm_score": -3.0},
            "p0002::l001": {"conf": 0.2, "opt_score": 0.2, "lm_score": -2.5},
            "p0003::l001": {"conf": 0.3, "opt_score": 0.3, "lm_score": -2.0},
        },
    )

    selected = select_active_review_lines(state, limit=5)
    assert len(selected) == 5
    selected_ids = {(row["page_id"], row["line_id"]) for row in selected}
    assert ("p0001", "l0") not in selected_ids
    assert len({row["page_id"] for row in selected}) >= 2
    for row in selected:
        for key in (
            "page_id",
            "line_id",
            "text",
            "expected_fixes",
            "uncertainty",
            "distinct_page_impact",
            "contested_tokens",
            "reason",
        ):
            assert key in row


# ---------------------------------------------------------------------------
# single-pass rerank
# ---------------------------------------------------------------------------


def test_single_pass_m7_rerank_requires_distinct_pages_and_skips_locked() -> None:
    base = "alpha gamma"
    candidate_single_page = "alpha zebra"
    pages_single = {
        "p0001": [
            _line("l001", base),
            _line("l002", base),
            *[_line(f"l{i:03d}", "zebra filler") for i in range(3, 8)],
        ]
    }
    cache_single = {
        "p0001::l001": _pass1_record(base, candidate_single_page, 0.05, 0.0),
        "p0001::l002": _pass1_record(base, candidate_single_page, 0.05, 0.0),
    }
    single_state = BookState.from_pages(pages_single, pass1_cache=cache_single)
    single_result = single_pass_m7_rerank(
        single_state, min_distinct_pages=2, min_score_gain=0.15
    )
    assert single_result["proposals"] == []

    candidate_multi_page = "alpha beta"
    pages_multi = {
        "p0001": [
            _line("l001", base, status="draft"),
            _line("l002", base, status="draft"),
            _line("l003", base, status="uncertain"),
            _line("l004", base, status="reviewed"),
            _line("l005", base, status="draft", locked=True),
            _line("l006", "beta filler"),
        ],
        "p0002": [
            _line("l001", "beta support"),
            _line("l002", "beta", baseline="gamma", status="verified", origin="human"),
        ],
        "p0003": [
            _line("l001", "beta support"),
            _line("l002", "beta", baseline="gamma", status="verified", origin="human"),
        ],
        "p0004": [_line("l001", "beta"), _line("l002", "beta support")],
        "p0005": [
            _line("l002", "beta", baseline="gamma", status="verified", origin="human"),
        ],
        "p0006": [
            _line("l002", "beta", baseline="gamma", status="verified", origin="human"),
        ],
    }
    cache_multi = {
        f"p0001::l{n:03d}": _pass1_record(base, candidate_multi_page, 0.9, 0.4)
        for n in range(1, 6)
    }
    multi_state = BookState.from_pages(pages_multi, pass1_cache=cache_multi)
    result = single_pass_m7_rerank(
        multi_state, min_distinct_pages=2, min_score_gain=0.15
    )
    assert result["skipped_locked"] >= 1
    assert result["state_fingerprint"] == multi_state.fingerprint()
    assert isinstance(result["evaluated_lines"], int)

    proposals = [p for p in result["proposals"] if p["page_id"] == "p0001"]
    assert proposals
    assert not any(p["line_id"] == "l005" for p in proposals)
    for proposal in proposals:
        assert proposal["current_text"] == base
        assert proposal["proposed_text"] == candidate_multi_page
        assert proposal["score_gain"] >= 0.15
        assert proposal["book_support"] > 0
        assert proposal["distinct_page_tokens"]


# ---------------------------------------------------------------------------
# pairwise reranker and leak-free group evaluation
# ---------------------------------------------------------------------------


def _reranker_examples(*, same_page: bool = False, duplicate_pairs: bool = False) -> list[PairwiseExample]:
    examples: list[PairwiseExample] = []
    for i in range(10):
        page_id = "p0001" if same_page else f"p{i + 1:04d}"
        line_id = "l001"
        if duplicate_pairs:
            base = "base bad"
            good = "base good"
            bad = "base bad"
        else:
            base = f"base{i} bad{i}"
            good = f"base{i} good{i}"
            bad = base
        candidates = [
            _candidate(
                good,
                delta_opt=0.10,
                distinct=0.9,
                confirmed=0.8,
                opt_score=0.80,
                lm_score=-0.1,
                source="book",
            ),
            _candidate(
                bad,
                delta_opt=0.30,
                distinct=0.0,
                confirmed=0.0,
                opt_score=0.95,
                lm_score=-0.2,
                source="local",
            ),
        ]
        examples.append(PairwiseExample(page_id, line_id, good, base, candidates))
    return examples


def test_pairwise_reranker_and_group_cv_accept_book_supported_candidates() -> None:
    examples = _reranker_examples()

    reranker = PairwiseBeamReranker(l2=1.0)
    reranker.fit(examples, state=None, l2=1.0, max_iter=80)
    base_cand = _candidate(
        "base bad", delta_opt=0.0, distinct=0.0, confirmed=0.0, opt_score=0.5
    )
    chosen = reranker.predict_best(examples[0].candidates, base_cand, state=None)
    assert isinstance(chosen, dict)
    assert chosen["text"] == examples[0].gold_text

    result = evaluate_reranker_group_cv(
        examples, state=None, n_folds=5, l2=1.0
    )
    assert result["accepted"] is True
    assert result["n_groups"] == 10
    assert result["n_folds"] == 5
    assert result["rag" if False else "heldout_top1_gain"] > 0
    assert result["reranked_top1"] > result["baseline_top1"]
    assert result["heldout_cer_delta"] < 0
    assert result["reranked_cer"] < result["baseline_cer"]
    assert result["weights"]


def test_evaluate_reranker_group_cv_blocks_leaky_single_group() -> None:
    same_page = evaluate_reranker_group_cv(
        _reranker_examples(same_page=True), state=None, n_folds=5, l2=1.0
    )
    assert same_page["accepted"] is False
    assert same_page["n_groups"] == 1
    assert same_page["n_folds"] == 0

    duplicate_pairs = evaluate_reranker_group_cv(
        _reranker_examples(duplicate_pairs=True), state=None, n_folds=5, l2=1.0
    )
    assert duplicate_pairs["accepted"] is False
    assert duplicate_pairs["n_groups"] == 1
    assert duplicate_pairs["n_folds"] == 0


# ---------------------------------------------------------------------------
# Bayesian profile transfer
# ---------------------------------------------------------------------------


def _transfer_state(matches: int, conflicts: int = 0) -> BookState:
    pages: dict[str, list[dict]] = {}
    index = 1
    for i in range(matches):
        if matches >= 10 and i == matches - 1:
            src, dst = "foobar", "barbaz"
        else:
            src, dst = "Foobar", "Barbaz"
        pages[f"p{index:04d}"] = [
            _line("l001", dst, baseline=src, status="verified", origin="human")
        ]
        index += 1
    for _ in range(conflicts):
        pages[f"p{index:04d}"] = [
            _line(
                "l001",
                "Othervalue",
                baseline="Foobar",
                status="verified",
                origin="human",
            )
        ]
        index += 1
    return BookState.from_pages(pages)


def test_bayesian_profile_transfer_shadow_accepted_and_rejected() -> None:
    donor = {
        "rules": [
            {"src": "Foobar", "dst": "Barbaz", "precision": 0.9, "count": 5}
        ]
    }

    shadow = bayesian_profile_transfer(
        donor, _transfer_state(matches=2), shadow_sample_size=40
    )
    assert shadow["status"] == "shadow_only"
    assert shadow["confirmed_shadow_lines"] < 10
    assert shadow["conflict_rate"] == pytest.approx(0.0)
    assert shadow["shadow_lines_checked"] >= shadow["confirmed_shadow_lines"]

    accepted = bayesian_profile_transfer(
        donor, _transfer_state(matches=30), shadow_sample_size=100
    )
    assert accepted["status"] == "accepted"
    assert accepted["confirmed_shadow_lines"] >= 10
    assert accepted["conflict_rate"] <= 0.15
    assert accepted["accepted_rules"]

    rejected = bayesian_profile_transfer(
        donor, _transfer_state(matches=30, conflicts=12), shadow_sample_size=100
    )
    assert rejected["status"] == "rejected"
    assert rejected["conflict_rate"] > 0.15
    assert rejected["shadow_observations"] >= 0


# ---------------------------------------------------------------------------
# visual descriptor and prototype gallery
# ---------------------------------------------------------------------------


def test_visual_descriptor_and_gallery_retrieval() -> None:
    horizontal = _shape_image("horizontal")
    vertical = _shape_image("vertical")
    cross = _shape_image("cross")

    descriptor = extract_visual_descriptor(horizontal, grid_h=16, grid_w=32)
    assert isinstance(descriptor, np.ndarray)
    assert descriptor.size > 0
    assert np.all(np.isfinite(descriptor))

    gallery = VisualPrototypeGallery()
    gallery.add_prototype(
        "horizontal",
        horizontal,
        page_id="p1",
        line_id="l1",
        token="h",
        bbox=(0, 0, 64, 64),
    )
    gallery.add_prototype(
        "vertical",
        vertical,
        page_id="p1",
        line_id="l2",
        token="v",
        bbox=(0, 0, 64, 64),
    )
    gallery.add_prototype(
        "cross",
        cross,
        page_id="p2",
        line_id="l1",
        token="x",
        bbox=(0, 0, 64, 64),
    )
    assert gallery.size() == 3

    arr = np.asarray(horizontal, dtype=np.float32)
    rng = np.random.default_rng(2025)
    noisy = np.clip(arr + rng.normal(0.0, 8.0, arr.shape), 0, 255).astype(np.uint8)
    query = Image.fromarray(noisy, mode="L")

    results = gallery.query(query, top_k=3, min_similarity=0.0)
    assert results
    assert _result_label(results[0]) == "horizontal"

    summary = gallery.to_summary()
    assert isinstance(summary, dict)
    assert summary


# ---------------------------------------------------------------------------
# job manager
# ---------------------------------------------------------------------------


def test_job_manager_ordering_cancellation_and_pruning() -> None:
    manager = BookIntelJobManager(max_jobs=32)

    submitted: list[str] = []
    for i in range(3):
        def quick(cancel_event, progress, i=i):
            return {"i": i}

        raw = manager.submit("quick", quick)
        jid = raw if isinstance(raw, str) else _job_id(raw)
        submitted.append(jid)
        done = _wait_job(manager.get, jid)
        assert _job_status(done) in _TERMINAL_STATUSES

    listed = manager.list_jobs(limit=10)
    assert len(listed) == 3
    assert [_job_id(job) for job in listed][0] == submitted[-1]

    started = threading.Event()

    def long_running(cancel_event, progress):
        started.set()
        deadline = time.monotonic() + 5.0
        while not cancel_event.is_set() and time.monotonic() < deadline:
            time.sleep(0.01)
        return {"stopped": True}

    raw = manager.submit("long", long_running)
    long_id = raw if isinstance(raw, str) else _job_id(raw)
    assert started.wait(2.0)
    manager.cancel(long_id)
    cancelled = _wait_job(manager.get, long_id)
    assert _job_status(cancelled) in _TERMINAL_STATUSES
    assert _job_status(cancelled) not in ("running", "queued", "pending")

    prune_manager = BookIntelJobManager(max_jobs=3)
    prune_ids: list[str] = []
    for i in range(6):
        def done_work(cancel_event, progress, i=i):
            return {"i": i}

        raw = prune_manager.submit("done", done_work)
        jid = raw if isinstance(raw, str) else _job_id(raw)
        prune_ids.append(jid)
        _wait_job(prune_manager.get, jid)

    remaining = prune_manager.list_jobs(limit=100)
    assert len(remaining) <= 3
    assert prune_ids[-1] in {_job_id(job) for job in remaining}


# ---------------------------------------------------------------------------
# API surface
# ---------------------------------------------------------------------------


def _api_project(tmp_path: Path) -> TypolithProject:
    proj = _new_project(tmp_path, name="Wave2Api", script_profile="cu-synodal")
    for i in range(2):
        img_path = tmp_path / f"page_{i + 1}.png"
        Image.new("RGB", (140, 90), "white").save(img_path)
        proj.import_source(img_path)

    for page_id in ("p0001", "p0002"):
        p_records: dict[str, dict] = {}
        for line_index in range(4):
            base_txt = "alpha wronq" if page_id == "p0001" and line_index == 1 else f"alpha word{line_index}"
            line = proj.add_line(
                page_id,
                polygon=[(10, 10), (120, 10), (120, 40), (10, 40)],
                text=base_txt,
            )
            if line_index == 0:
                proj.update_line(page_id, line.id, text="alpha common", status="verified")
            elif page_id == "p0001" and line_index == 1:
                p_records[line.id] = _pass1_record(base_txt, "alpha common", 0.05, 0.0)
        if p_records:
            save_pass1_cache(proj, page_id, p_records)
    return proj


def test_wave2_api_endpoints(tmp_path: Path) -> None:
    proj = _api_project(tmp_path)
    base = "/api/project/live-intelligence/wave2"

    with TestClient(create_app(proj.root)) as client:
        state_resp = client.get(f"{base}/state")
        assert state_resp.status_code == 200
        state_body = state_resp.json()
        assert "state" in state_body
        assert "recent_jobs" in state_body
        assert isinstance(state_body["recent_jobs"], list)

        active_resp = client.get(f"{base}/active-lines", params={"limit": 3})
        assert active_resp.status_code == 200
        active_body = active_resp.json()
        assert "lines" in active_body
        assert "count" in active_body
        assert "state_fingerprint" in active_body
        assert active_body["count"] == len(active_body["lines"])
        assert active_body["count"] <= 3
        assert isinstance(active_body["state_fingerprint"], str)

        bad_kind = client.post(f"{base}/jobs", json={"kind": "unknown-kind"})
        assert bad_kind.status_code == 400

        missing_job = client.get(f"{base}/jobs/missing-job-id")
        assert missing_job.status_code == 404
        missing_cancel = client.post(f"{base}/jobs/missing-job-id/cancel")
        assert missing_cancel.status_code == 404

        for payload in (
            {"kind": "active_select", "limit": 3},
            {"kind": "single_pass_m7", "min_distinct_pages": 2, "min_score_gain": 0.15},
            {"kind": "train_reranker", "examples": [], "n_folds": 2, "l2": 1.0},
            {
                "kind": "shadow_profile",
                "donor_profile": {"rules": [{"src": "wronq", "dst": "common", "precision": 0.9, "count": 5}]},
                "shadow_sample_size": 20,
            },
        ):
            submit_resp = client.post(f"{base}/jobs", json=payload)
            assert submit_resp.status_code in (200, 201, 202)
            job_id = _job_id(submit_resp.json())
            completed = _poll_api_job(client, base, job_id)
            assert _job_status(completed) == "completed"
            if payload["kind"] == "single_pass_m7":
                assert len(completed["result"]["proposals"]) >= 1
            elif payload["kind"] == "shadow_profile":
                assert completed["result"]["status"] in {"shadow_only", "accepted", "rejected"}

        second_resp = client.post(
            f"{base}/jobs", json={"kind": "active_select", "limit": 2}
        )
        assert second_resp.status_code in (200, 201, 202)
        second_id = _job_id(second_resp.json())

        cancel_resp = client.post(f"{base}/jobs/{second_id}/cancel")
        assert cancel_resp.status_code == 200
        assert isinstance(cancel_resp.json(), dict)

        final = _poll_api_job(client, base, second_id)
        assert _job_status(final) in _TERMINAL_STATUSES


def test_build_pass1_wave2_fields_extracts_opt_lm_and_patches(tmp_path: Path) -> None:
    from typolith.ir.models import Hypothesis, LexicalEdit, ReviewSpan
    from typolith.proofread.book_state import build_pass1_wave2_fields

    class _MockLM:
        def score_text(self, text: str) -> float:
            return -2.5 if "wrong" in text else -0.5

    fields = build_pass1_wave2_fields(
        "alpha wrong",
        conf=0.82,
        hypotheses=[Hypothesis(source="optical_alt", text="alpha common", conf=0.79)],
        review_spans=[ReviewSpan(offset=6, length=5, severity="letter", risk=0.4, candidates=["right"])],
        lexical_edits=[LexicalEdit(offset=6, length=5, original="wronq", replacement="wrong", visual_delta=-0.1)],
        stu_pred="alpha wrung",
        skep_pred="alpha wrong",
        stu_min_char_conf=0.71,
        skep_min_char_conf=0.80,
        char_lm=_MockLM(),
    )
    assert fields["opt_score"] < 0.0
    assert fields["lm_score"] < 0.0
    assert len(fields["nbest_patches"]) >= 3

    proj = _new_project(tmp_path, name="Wave2Fields")
    img = tmp_path / "p1.png"
    Image.new("RGB", (100, 60), "white").save(img)
    proj.import_source(img)
    line = proj.add_line("p0001", polygon=[(5, 5), (90, 5), (90, 30), (5, 30)], text="alpha wrong")
    save_pass1_cache(
        proj,
        "p0001",
        {
            line.id: {
                "cascade_pred": "alpha wrong",
                "conf": 0.82,
                "status": "ok",
                **fields,
            }
        },
    )
    state = BookState.from_project(proj)
    ls = state.lines[("p0001", line.id)]
    assert ls.opt_score == pytest.approx(fields["opt_score"])
    assert ls.lm_score == pytest.approx(fields["lm_score"])
    assert len(ls.nbest_patches) == len(fields["nbest_patches"])


def test_wave2_jobs_auto_build_examples_and_attached_profile(tmp_path: Path) -> None:
    from typolith.proofread.live_book import attach_typography_profile

    proj = _api_project(tmp_path)
    p1_lines = proj.get_page("p0001").regions[0].lines
    p2_lines = proj.get_page("p0002").regions[0].lines

    # Attach pass1 nbest patches + confirm corrections across 2 pages so auto examples exist
    save_pass1_cache(
        proj,
        "p0001",
        {
            p1_lines[2].id: _pass1_record("alpha word2", "alpha common", -0.2, 0.0),
        },
    )
    save_pass1_cache(
        proj,
        "p0002",
        {
            p2_lines[2].id: _pass1_record("alpha word2", "alpha common", -0.2, 0.0),
        },
    )
    proj.update_line("p0001", p1_lines[2].id, text="alpha common", status="verified")
    proj.update_line("p0002", p2_lines[2].id, text="alpha common", status="verified")

    attach_typography_profile(
        proj,
        {
            "version": 1,
            "word_rules": [{"src": "wronq", "dst": "common", "precision": 0.92, "count": 5}],
        },
    )

    base = "/api/project/live-intelligence/wave2"
    with TestClient(create_app(proj.root)) as client:
        train_resp = client.post(f"{base}/jobs", json={"kind": "train_reranker", "n_folds": 2})
        assert train_resp.status_code in (200, 201, 202)
        train_done = _poll_api_job(client, base, _job_id(train_resp.json()))
        assert _job_status(train_done) == "completed"
        assert train_done["result"]["examples_source"] == "book_state"
        assert train_done["result"]["examples_used"] >= 2

        shadow_resp = client.post(f"{base}/jobs", json={"kind": "shadow_profile", "shadow_sample_size": 20})
        assert shadow_resp.status_code in (200, 201, 202)
        shadow_done = _poll_api_job(client, base, _job_id(shadow_resp.json()))
        assert _job_status(shadow_done) == "completed"
        assert shadow_done["result"]["profile_source"] == "attached"
        assert shadow_done["result"]["status"] in {"shadow_only", "accepted", "rejected"}


def test_m7_blocks_word_splitting_and_large_opt_drop() -> None:
    from typolith.proofread.book_state import _book_support

    pages = {
        "p0001": [
            _line("l001", "неповиннаго", baseline="неповиннаго", status="draft"),
            _line("l002", "alpha gamma", baseline="alpha gamma", status="draft"),
            _line("l003", "alpha delta", baseline="alpha delta", status="draft"),
        ],
        "p0002": [
            _line(
                "l001",
                "не повиннаго alpha beta",
                baseline="не повиннаго alpha beta",
                status="verified",
            )
        ],
        "p0003": [
            _line(
                "l001",
                "не повиннаго alpha beta",
                baseline="не повиннаго alpha beta",
                status="verified",
            )
        ],
        "p0004": [
            _line(
                "l001",
                "не повиннаго alpha beta",
                baseline="не повиннаго alpha beta",
                status="verified",
            )
        ],
    }
    pass1_cache = {
        "p0001::l001": {
            "opt_score": 0.0,
            "lm_score": 0.0,
            "nbest_patches": _patches("неповиннаго", "не повиннаго", 0.0, 0.8),
        },
        "p0001::l002": {
            "opt_score": 0.0,
            "lm_score": 0.0,
            "nbest_patches": _patches("alpha gamma", "alpha beta", -0.15, 0.4),
        },
        "p0001::l003": {
            "opt_score": 0.0,
            "lm_score": 0.0,
            "nbest_patches": _patches("alpha delta", "alpha beta", -0.02, 0.3),
        },
    }
    state = BookState.from_pages(pages, pass1_cache=pass1_cache)

    sup_split, _ = _book_support("не повиннаго", state, 2, base_text="неповиннаго")
    sup_pair, _ = _book_support("alpha beta", state, 2, base_text="alpha gamma")
    # Mean-normalized per token: split must not be inflated vs a 2-token line.
    assert sup_split == pytest.approx(math.log1p(3))
    assert sup_pair == pytest.approx((math.log1p(4) + math.log1p(3)) / 2.0)
    assert sup_split <= sup_pair

    res = single_pass_m7_rerank(state, min_distinct_pages=2, min_score_gain=0.10)
    assert {p["line_id"] for p in res["proposals"]} == {"l003"}
    assert res["proposals"][0]["proposed_text"] == "alpha beta"


def test_active_review_prioritizes_uncertain_over_long_clean_line() -> None:
    pages = {
        "p0001": [
            _line("l001", "c1 c2 c3 c4 c5 c6 c7 c8", status="draft", conf=0.995),
            _line("l002", "rareword", status="draft", conf=0.82),
        ],
        "p0002": [
            _line(
                "l001",
                "c1 c2 c3 c4 c5 c6 c7 c8",
                status="verified",
                conf=0.99,
            )
        ],
        "p0003": [
            _line(
                "l001",
                "c1 c2 c3 c4 c5 c6 c7 c8",
                status="verified",
                conf=0.99,
            )
        ],
    }
    pass1_cache = {
        "p0001::l001": {
            "opt_score": -0.005,
            "lm_score": 0.0,
            "nbest_patches": _patches(
                "c1 c2 c3 c4 c5 c6 c7 c8",
                "c1 c2 c3 c4 c5 c6 c7 alt8",
                -0.30,
                -0.2,
            ),
        },
        "p0001::l002": {
            "opt_score": -0.20,
            "lm_score": -0.10,
            "nbest_patches": _patches("rareword", "otherword", -0.21, 0.0),
        },
    }
    state = BookState.from_pages(pages, pass1_cache=pass1_cache)

    selected = select_active_review_lines(state, limit=5)
    assert selected[0]["line_id"] == "l002"


def test_build_pairwise_examples_no_oracle_injection_by_default() -> None:
    from typolith.proofread.book_intel_wave2 import build_pairwise_examples_from_state

    pages = {
        "p0001": [
            _line(
                "l001",
                "alpha fixed",
                baseline="alpha broken",
                status="verified",
                locked=True,
            )
        ]
    }
    pass1_cache = {
        "p0001::l001": _pass1_record("alpha broken", "alpha alt", -0.1, 0.0)
    }
    state = BookState.from_pages(pages, pass1_cache=pass1_cache)

    ex_default = build_pairwise_examples_from_state(state)
    assert len(ex_default) == 1
    default_candidates = ex_default[0]["candidates"]
    default_texts = {c["text"] for c in default_candidates}
    assert "alpha broken" in default_texts
    assert "alpha alt" in default_texts
    assert "alpha fixed" not in default_texts
    assert not any(c.get("source") == "verified" for c in default_candidates)

    ex_fallback = build_pairwise_examples_from_state(
        state, include_gold_fallback=True
    )
    fallback = {c["text"]: c for c in ex_fallback[0]["candidates"]}
    assert "alpha fixed" in fallback
    assert fallback["alpha fixed"]["source"] == "verified"


def test_evaluate_reranker_group_cv_isolates_test_fold_state() -> None:
    from typolith.proofread.book_intel_wave2 import extract_candidate_features

    pages = {
        "p0001": [_line("l001", "common", status="verified")],
        "p0002": [
            _line(
                "l001",
                "sharedtok",
                baseline="wrongtok",
                status="verified",
                origin="user",
            )
        ],
        "p0003": [_line("l001", "sharedtok", baseline="sharedtok", status="verified")],
    }
    state = BookState.from_pages(pages)

    cand = {"text": "sharedtok oovtok", "opt_score": 0.0, "lm_score": 0.0}
    base_cand = {"text": "wrongtok oovtok", "opt_score": 0.0, "lm_score": 0.0}

    f_all = extract_candidate_features(cand, base_cand, state)
    assert f_all[2] == pytest.approx(math.log1p(2) / 2.0)
    assert f_all[3] == pytest.approx(math.log1p(1))

    f_iso = extract_candidate_features(
        cand, base_cand, state, exclude_pages={"p0002"}
    )
    assert f_iso[2] == pytest.approx(0.0)
    assert f_iso[3] == pytest.approx(0.0)
