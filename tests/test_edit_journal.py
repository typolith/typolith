"""Tests for the proofreading edit journal and related PAGE XML round-tripping."""

from __future__ import annotations

import json

from typolith.ir.models import Page, TextLine, TextRegion
from typolith.proofread.edit_journal import (
    begin_journal_op,
    capture_page_fingerprints,
    find_stale_pages,
    get_latest_line_origins,
    journal_path,
    rollback_journal_op,
    snapshot_line_full,
)
from typolith.storage.pagexml import read_page_xml, write_page_xml
from typolith.storage.project import TypolithProject


def _load(project: TypolithProject, page_id: str):
    return read_page_xml(project.page_xml_dir / f"{page_id}.xml", page_id=page_id)


def _make_page(page_id: str, texts: list[str]) -> Page:
    lines = [
        TextLine(
            id=f"{page_id}_l{i + 1}",
            reading_order=i,
            text=text,
            polygon=[(0, 0), (10, 0), (10, 10), (0, 10)],
        )
        for i, text in enumerate(texts)
    ]
    region = TextRegion(
        id=f"{page_id}_r1",
        reading_order=0,
        lines=lines,
        polygon=[(0, 0), (100, 0), (100, 100), (0, 100)],
    )
    return Page(
        id=page_id,
        image_filename=f"{page_id}.png",
        width=100,
        height=100,
        regions=[region],
    )


def _register(project: TypolithProject, page: Page) -> None:
    project.save_page(page)
    if page.id not in project.manifest.pages:
        project.manifest.pages.append(page.id)
    project._write_manifest(project.manifest)


def test_baseline_ocr_and_edit_origin_roundtrip(tmp_path):
    line = TextLine(id="l1", text="hello", baseline_ocr="helio", last_edit_origin="ocr")
    region = TextRegion(id="r1", lines=[line])
    page = Page(id="p1", image_filename="p1.png", width=100, height=100, regions=[region])
    path = tmp_path / "p1.xml"
    write_page_xml(page, path)

    loaded = read_page_xml(path)
    ln = loaded.regions[0].lines[0]
    assert ln.text == "hello"
    assert ln.baseline_ocr == "helio"
    assert ln.last_edit_origin == "ocr"
    assert all(h.source != "baseline_ocr" for h in ln.hypotheses)
    assert [h.text for h in ln.hypotheses if h.source == "active"] == ["hello"]


def test_legacy_xml_without_new_tags(tmp_path):
    line = TextLine(id="l1", text="legacy")
    region = TextRegion(id="r1", lines=[line])
    page = Page(id="p1", image_filename="p1.png", width=100, height=100, regions=[region])
    path = tmp_path / "p1.xml"
    write_page_xml(page, path)

    loaded = read_page_xml(path)
    ln = loaded.regions[0].lines[0]
    assert ln.baseline_ocr is None
    assert ln.last_edit_origin is None
    assert ln.text == "legacy"


def test_fingerprints_and_stale_detection(tmp_path):
    project = TypolithProject.create_project(tmp_path / "proj", "TestBook")
    page = _make_page("p1", ["a"])
    _register(project, page)

    fingerprints = capture_page_fingerprints(project, ["p1"])
    assert fingerprints["p1"]["exists"] is True
    assert find_stale_pages(project, fingerprints) == []

    mutated = _make_page("p1", ["b"])
    project.save_page(mutated)
    assert find_stale_pages(project, fingerprints) == ["p1"]


def test_multi_level_rollback(tmp_path):
    project = TypolithProject.create_project(tmp_path / "proj", "TestBook")
    page = _make_page("p1", ["one"])
    _register(project, page)

    ln = page.regions[0].lines[0]
    op1 = begin_journal_op(
        project,
        origin="ocr",
        entries=[snapshot_line_full("p1", ln, after_text="one'")],
        label="op1",
    )
    ln.text = "one'"
    project.save_page(page)

    ln2 = page.regions[0].lines[0]
    op2 = begin_journal_op(
        project,
        origin="ocr",
        entries=[snapshot_line_full("p1", ln2, after_text="two")],
        label="op2",
    )
    ln2.text = "two"
    project.save_page(page)

    result = rollback_journal_op(project)
    assert result["op_id"] == op2
    assert _load(project, "p1").regions[0].lines[0].text == "one'"

    result2 = rollback_journal_op(project, op1)
    assert result2["op_id"] == op1
    assert _load(project, "p1").regions[0].lines[0].text == "one"


def test_modified_since_op_guard_and_force(tmp_path):
    project = TypolithProject.create_project(tmp_path / "proj", "TestBook")
    page = _make_page("p1", ["a", "b"])
    _register(project, page)
    ln_a, ln_b = page.regions[0].lines

    entries = [
        snapshot_line_full("p1", ln_a, after_text="a2"),
        snapshot_line_full("p1", ln_b, after_text="b2"),
    ]
    op = begin_journal_op(project, origin="ocr", entries=entries, label="batch")
    ln_a.text = "a2"
    ln_b.text = "b2"
    project.save_page(page)

    reloaded = _load(project, "p1")
    reloaded.regions[0].lines[1].text = "b3"
    project.save_page(reloaded)

    result = rollback_journal_op(project, op)
    assert result["lines_restored"] == 1
    assert any(s["line_id"] == ln_b.id for s in result["skipped_modified"])
    after_rollback = _load(project, "p1")
    assert after_rollback.regions[0].lines[0].text == "a"
    assert after_rollback.regions[0].lines[1].text == "b3"


def test_force_overrides_modified_guard(tmp_path):
    project = TypolithProject.create_project(tmp_path / "proj", "TestBook")
    page = _make_page("p1", ["a", "b"])
    _register(project, page)
    ln_a, ln_b = page.regions[0].lines

    entries = [
        snapshot_line_full("p1", ln_a, after_text="a2"),
        snapshot_line_full("p1", ln_b, after_text="b2"),
    ]
    op = begin_journal_op(project, origin="ocr", entries=entries, label="batch")
    ln_a.text = "a2"
    ln_b.text = "b2"
    project.save_page(page)

    reloaded = _load(project, "p1")
    reloaded.regions[0].lines[1].text = "b3"
    project.save_page(reloaded)

    result = rollback_journal_op(project, op, force=True)
    assert result["lines_restored"] == 2
    assert result["skipped_modified"] == []
    after_rollback = _load(project, "p1")
    assert after_rollback.regions[0].lines[0].text == "a"
    assert after_rollback.regions[0].lines[1].text == "b"


def test_latest_origins_and_corrupt_tail(tmp_path):
    project = TypolithProject.create_project(tmp_path / "proj", "TestBook")
    page = _make_page("p1", ["a"])
    _register(project, page)
    ln = page.regions[0].lines[0]

    begin_journal_op(
        project,
        origin="ocr",
        entries=[snapshot_line_full("p1", ln, after_text="a2")],
        label="op",
    )
    ln.text = "a2"
    project.save_page(page)

    origins = get_latest_line_origins(project)
    assert origins[("p1", ln.id)] == "ocr"

    jp = journal_path(project)
    with jp.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"event": "op", "op_id": "x"}) + "\n")
        fh.write("{not valid json\n")

    origins2 = get_latest_line_origins(project)
    assert origins2[("p1", ln.id)] == "ocr"
