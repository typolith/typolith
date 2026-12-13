"""Tests for incremental live-book signal index and O(1) cached status."""

from __future__ import annotations

import time
from pathlib import Path

from typolith.engines.book_m7_arbiter import detect_book_cyrillic_dominant
from typolith.ir.models import Hypothesis, Page, TextLine, TextRegion
from typolith.proofread.edit_journal import record_user_line_edit
from typolith.proofread.live_book import _extract_local_book_signals
from typolith.proofread.live_book_index import (
    _INDEX_CACHE,
    _STATUS_CACHE,
    extract_local_book_signals_incremental,
    get_cached_live_status,
    live_signals_index_path,
    store_cached_live_status,
)
from typolith.proofread.live_book_safety import record_keep_as_is
from typolith.storage.pagexml import write_page_xml
from typolith.storage.project import TypolithProject


def _seed_many_pages(tmp_path: Path, n_pages: int = 1000) -> TypolithProject:
    proj = TypolithProject.create_project(
        tmp_path / "proj", name="Bench Book", script_profile="slavonic_early"
    )
    page_ids: list[str] = []
    for i in range(1, n_pages + 1):
        pid = f"page_{i:04d}"
        page_ids.append(pid)
        ln = TextLine(
            id=f"l_{i}_1",
            reading_order=0,
            polygon=[(10, 20), (580, 20), (580, 50), (10, 50)],
            baseline=[(10, 46), (580, 46)],
            text="въ началѣ бѣ слово",
            status="ok",
            conf=0.92,
            hypotheses=[
                Hypothesis(source="optical", text="въ началѣ бѣ слово", conf=0.92, model_id="m_test")
            ],
        )
        pg = Page(
            id=pid,
            index=i - 1,
            image_filename=f"{pid}.png",
            width=600,
            height=240,
            regions=[
                TextRegion(
                    id=f"r_{pid}",
                    reading_order=0,
                    region_type="paragraph",
                    polygon=[(5, 5), (595, 5), (595, 235), (5, 235)],
                    lines=[ln],
                )
            ],
        )
        write_page_xml(pg, proj.page_xml_dir / f"{pid}.xml")
    proj._write_manifest(proj.manifest.model_copy(update={"pages": page_ids}))
    return proj


def _assert_signals_equal(inc: dict, ref: dict) -> None:
    for key in (
        "verified_lines",
        "edited_lines",
        "unchanged_counts",
        "repl_counts",
        "examples_by_pair",
        "char_confusion_counts",
        "char_confusion_examples",
        "verified_vocab",
        "user_confirmed_words",
        "book_vocab",
        "nfd_kept_substrings",
        "lm_texts",
        "keep_as_is",
    ):
        assert inc[key] == ref[key], f"Mismatch on {key}"
    assert detect_book_cyrillic_dominant(inc["lines_meta_for_script"]) == (
        detect_book_cyrillic_dominant(ref["lines_meta_for_script"])
    )


def test_incremental_parity_with_full_scan(tmp_path: Path) -> None:
    proj = _seed_many_pages(tmp_path, n_pages=3)

    p1 = proj.get_page("page_0001")
    p1.regions[0].lines[0].text = "въ началѣ бѣ слóво"
    proj.save_page(p1)

    p2 = proj.get_page("page_0002")
    p2.regions[0].lines[0].status = "verified"
    proj.save_page(p2)

    p3 = proj.get_page("page_0003")
    ln3 = p3.regions[0].lines[0]
    record_user_line_edit(proj, page_id="page_0003", ln_before=ln3, after_text="въ началѣ бѣ глаголъ")
    ln3.text = "въ началѣ бѣ глаголъ"
    proj.save_page(p3)

    record_keep_as_is(
        proj,
        page_id="page_0002",
        line_id=p2.regions[0].lines[0].id,
        original="слово",
        replacement="слóво",
        reason="editorial_choice",
    )

    ref = _extract_local_book_signals(proj, pages=[proj.get_page(pid) for pid in proj.manifest.pages])
    inc = extract_local_book_signals_incremental(proj)
    _assert_signals_equal(inc, ref)
    assert len(inc["pages"]) == 3


def test_corrupt_index_recovers_cleanly(tmp_path: Path) -> None:
    proj = _seed_many_pages(tmp_path, n_pages=3)
    extract_local_book_signals_incremental(proj)

    live_signals_index_path(proj).write_text("{corrupt-json", encoding="utf-8")
    _INDEX_CACHE.pop(str(proj.root.resolve()), None)

    ref = _extract_local_book_signals(proj, pages=[proj.get_page(pid) for pid in proj.manifest.pages])
    inc = extract_local_book_signals_incremental(proj)
    _assert_signals_equal(inc, ref)


def test_benchmark_1000_pages_incremental_and_lazy(tmp_path: Path, monkeypatch) -> None:
    proj = _seed_many_pages(tmp_path, n_pages=1000)
    extract_local_book_signals_incremental(proj)

    pg = proj.get_page("page_0500")
    pg.regions[0].lines[0].text = "въ началѣ бѣ слóво"
    proj.save_page(pg)

    calls: list[str] = []
    orig_get_page = proj.get_page

    def _tracked_get_page(pid: str):
        calls.append(pid)
        return orig_get_page(pid)

    monkeypatch.setattr(proj, "get_page", _tracked_get_page)

    t0 = time.perf_counter()
    sig = extract_local_book_signals_incremental(proj)
    dt = time.perf_counter() - t0
    print(f"BENCH_1000_PAGES_SEC={dt:.4f}")

    assert calls == ["page_0500"]
    assert sig["edited_lines"] == 1
    assert len(sig["pages"]) == 1000
    assert calls == ["page_0500"]
    assert dt < 0.30


def test_o1_status_cache_hit_and_invalidation(tmp_path: Path) -> None:
    proj = _seed_many_pages(tmp_path, n_pages=1000)
    payload = {"proposals_count": 7, "verified_lines": 2, "edited_lines": 1}
    store_cached_live_status(proj, 0.72, payload)

    t0 = time.perf_counter()
    warm = get_cached_live_status(proj, 0.72)
    dt_warm = time.perf_counter() - t0
    print(f"BENCH_STATUS_O1_SEC={dt_warm:.5f}")
    assert warm == payload
    assert dt_warm < 0.05

    _STATUS_CACHE.pop(str(proj.root.resolve()), None)
    disk_hit = get_cached_live_status(proj, 0.72)
    assert disk_hit == payload

    pg = proj.get_page("page_0250")
    pg.regions[0].lines[0].text = "въ началѣ бѣ слóво"
    proj.save_page(pg)

    assert get_cached_live_status(proj, 0.72) is None
