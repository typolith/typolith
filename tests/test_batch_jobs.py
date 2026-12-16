"""Tests for BatchJobManager background execution, resume journal, cancel, ETA, and fault isolation."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from typolith.api.batch_jobs import BatchJobManager, resolve_batch_targets
from typolith.ir.models import TextLine, TextRegion
from typolith.storage.project import TypolithProject


def _make_project(tmp_path: Path, n_pages: int = 4) -> TypolithProject:
    proj_dir = tmp_path / "batch_jobs_book"
    proj = TypolithProject.create_project(proj_dir, name="Batch Jobs Book")
    for idx in range(n_pages):
        img_path = tmp_path / f"scan_{idx + 1}.png"
        im = Image.new("RGB", (480, 180), (255, 255, 255))
        draw = ImageDraw.Draw(im)
        draw.rectangle((30, 35, 430, 68), fill=(15, 15, 15))
        draw.rectangle((30, 95, 400, 128), fill=(25, 25, 25))
        im.save(img_path)
        proj.import_source(img_path)
    return TypolithProject.open_project(proj_dir)


def _set_lines(proj: TypolithProject, page_id: str, *, verified: bool = False) -> None:
    page = proj.get_page(page_id)
    status = "verified" if verified else "ok"
    page.regions = [
        TextRegion(
            id=f"{page_id}_r1",
            reading_order=0,
            lines=[
                TextLine(
                    id=f"{page_id}_l01",
                    reading_order=0,
                    baseline=[(30, 66), (430, 66)],
                    polygon=[(30, 35), (430, 35), (430, 68), (30, 68)],
                    text="Выверено" if verified else "Слово",
                    conf=0.95,
                    status=status,
                )
            ],
        )
    ]
    page.status = "verified" if verified else "ocr"
    proj.save_page(page)


def _wait_terminal(mgr: BatchJobManager, job_id: str, timeout: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        snap = mgr.get_job(job_id)
        if snap and snap["status"] != "running":
            return snap
        time.sleep(0.02)
    raise AssertionError(f"Job {job_id} did not finish within {timeout}s")


def test_state_db_meta_roundtrip(tmp_path: Path) -> None:
    proj = _make_project(tmp_path, n_pages=1)
    assert proj.state_db.get_meta("custom_key") is None
    proj.state_db.set_meta("custom_key", {"a": 1, "b": ["x"]})
    assert proj.state_db.get_meta("custom_key") == {"a": 1, "b": ["x"]}
    assert proj.state_db.delete_meta("custom_key") is True
    assert proj.state_db.delete_meta("custom_key") is False
    assert proj.state_db.get_meta("custom_key") is None


def test_resolve_batch_targets_validation_and_verified_skip(tmp_path: Path) -> None:
    proj = _make_project(tmp_path, n_pages=3)
    _set_lines(proj, "p0001", verified=True)

    run_ids, skipped = resolve_batch_targets(
        proj,
        {"scope": "all", "steps": "segment_only", "overwrite_verified": False},
    )
    assert run_ids == ["p0002", "p0003"]
    assert skipped == ["p0001"]

    with pytest.raises(ValueError):
        resolve_batch_targets(proj, {"scope": "range", "steps": "segment_only"})
    with pytest.raises(KeyError):
        resolve_batch_targets(
            proj, {"scope": "selected", "page_ids": ["p9999"], "steps": "segment_only"}
        )
    with pytest.raises(ValueError):
        resolve_batch_targets(proj, {"scope": "all", "steps": "ocr_only", "model_path": ""})


def test_batch_job_fault_isolation_and_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = _make_project(tmp_path, n_pages=3)
    fake_model = tmp_path / "models" / "demo.onnx"
    fake_model.parent.mkdir(parents=True, exist_ok=True)
    fake_model.write_bytes(b"onnx")

    class _FakeEngine:
        name = "fake-onnx"
        last_aux_styled_line_ids: set[str] = set()

        def recognize_lines(self, *, lines, **kwargs):
            out = []
            for ln in lines:
                cp = ln.model_copy(deep=True)
                cp.text = "ΤΕΧΤ"
                cp.conf = 0.96
                cp.status = "ok"
                out.append(cp)
            return out

    monkeypatch.setattr(
        "typolith.engines.optical.load_optical_engine",
        lambda **_kw: _FakeEngine(),
    )
    orig_img_path = proj.effective_page_image_path

    def _flaky_img(page_id: str) -> Path:
        if page_id == "p0002":
            raise RuntimeError("corrupt image header")
        return orig_img_path(page_id)

    monkeypatch.setattr(proj, "effective_page_image_path", _flaky_img)

    mgr = BatchJobManager()
    started = mgr.start_job(
        proj,
        {
            "scope": "all",
            "steps": "segment_and_ocr",
            "layout_backend": "projection",
            "model_path": str(fake_model),
            "detect_styles": True,
            "two_pass": False,
        },
    )
    assert started["status"] == "running"
    assert started["total"] == 3

    done = _wait_terminal(mgr, started["job_id"])
    assert done["status"] == "completed", done
    assert done["stage"] == "done", done
    assert done["processed"] == 2, done
    assert done["processed_pages"] == ["p0001", "p0003"]
    assert done["failed_count"] == 1
    assert done["failed_pages"][0]["page_id"] == "p0002"
    assert "corrupt image header" in done["failed_pages"][0]["error"]
    assert done["total_lines"] >= 2
    assert done["stats"] is not None
    # One failed page remains retryable/resumable
    resumable = mgr.get_resumable_job(proj)
    assert resumable is not None
    assert resumable["remaining"] == 1


def test_batch_job_cancel_and_resume_skips_completed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = _make_project(tmp_path, n_pages=4)
    mgr = BatchJobManager()
    orig_seg = proj.segment_page
    p1_done = threading.Event()
    allow_p2 = threading.Event()

    def _slow_seg(*, page_id: str, **kwargs):
        if page_id == "p0002":
            p1_done.set()
            allow_p2.wait(timeout=3.0)
        return orig_seg(page_id=page_id, **kwargs)

    monkeypatch.setattr(proj, "segment_page", _slow_seg)

    job = mgr.start_job(
        proj,
        {
            "scope": "all",
            "steps": "segment_only",
            "layout_backend": "projection",
        },
    )
    assert p1_done.wait(timeout=5.0)
    # Conflict while running
    with pytest.raises(RuntimeError):
        mgr.start_job(proj, {"scope": "all", "steps": "segment_only"})

    cancel_snap = mgr.cancel_job(job["job_id"])
    assert cancel_snap is not None
    assert cancel_snap["cancel_requested"] is True
    allow_p2.set()

    term = _wait_terminal(mgr, job["job_id"])
    assert term["status"] == "cancelled"
    assert "p0001" in term["processed_pages"]
    assert len(term["processed_pages"]) < 4

    resumable = mgr.get_resumable_job(proj)
    assert resumable is not None
    assert resumable["completed"] == len(term["processed_pages"])
    assert resumable["remaining"] == 4 - len(term["processed_pages"])

    monkeypatch.setattr(proj, "segment_page", orig_seg)
    seen_pages: list[str] = []

    def _spy_seg(*, page_id: str, **kwargs):
        seen_pages.append(page_id)
        return orig_seg(page_id=page_id, **kwargs)

    monkeypatch.setattr(proj, "segment_page", _spy_seg)
    resumed = mgr.resume_job(proj, retry_failed=True)
    assert resumed["resumed_from_job_id"] == job["job_id"]
    term2 = _wait_terminal(mgr, resumed["job_id"])
    assert term2["status"] == "completed"
    assert term2["processed_pages"] == ["p0001", "p0002", "p0003", "p0004"]
    assert "p0001" not in seen_pages
    assert mgr.get_resumable_job(proj) is None


def test_batch_jobs_api_endpoints_and_per_page_skip_visual(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from typolith.api.app import create_app

    proj_dir = tmp_path / "api_batch_proj"
    proj = TypolithProject.create_project(proj_dir, name="API Batch")
    for idx in range(2):
        img_path = tmp_path / f"api_scan_{idx + 1}.png"
        im = Image.new("RGB", (480, 180), (255, 255, 255))
        draw = ImageDraw.Draw(im)
        draw.rectangle((30, 35, 430, 68), fill=(15, 15, 15))
        im.save(img_path)
        proj.import_source(img_path)
    _set_lines(proj, "p0001", verified=False)
    _set_lines(proj, "p0002", verified=False)

    fake_model = tmp_path / "models" / "demo.onnx"
    fake_model.parent.mkdir(parents=True, exist_ok=True)
    fake_model.write_bytes(b"fake")

    class _FakeAuxEngine:
        name = "fake-aux"

        def __init__(self) -> None:
            self.last_aux_styled_line_ids: set[str] = set()

        def recognize_lines(self, *, lines, **kwargs):
            # Only p0001 has an aux-styled line; p0002 must NOT inherit p0001's ids
            self.last_aux_styled_line_ids = (
                {lines[0].id} if lines and lines[0].id.startswith("p0001_") else set()
            )
            out = []
            for ln in lines:
                cp = ln.model_copy(deep=True)
                cp.text = "ΤΕΧΤ"
                cp.conf = 0.96
                cp.status = "ok"
                out.append(cp)
            return out

    monkeypatch.setattr(
        "typolith.engines.optical.load_optical_engine",
        lambda **_kw: _FakeAuxEngine(),
    )
    skip_calls: dict[str, set[str] | None] = {}
    orig_detect_styles = __import__(
        "typolith.proofread", fromlist=["detect_page_styles"]
    ).detect_page_styles

    def _spy_detect_styles(project, *, page_id: str, skip_visual_line_ids=None, **kwargs):
        skip_calls[page_id] = set(skip_visual_line_ids) if skip_visual_line_ids else None
        return orig_detect_styles(
            project, page_id=page_id, skip_visual_line_ids=skip_visual_line_ids, **kwargs
        )

    monkeypatch.setattr("typolith.api.app.detect_page_styles", _spy_detect_styles)
    monkeypatch.setattr("typolith.proofread.detect_page_styles", _spy_detect_styles)

    client = TestClient(create_app(project_dir=proj_dir, shared_models_dir=fake_model.parent))
    res = client.post(
        "/api/project/batch-jobs",
        json={
            "scope": "all",
            "steps": "ocr_only",
            "model_path": str(fake_model),
            "detect_styles": True,
            "two_pass": False,
        },
    )
    assert res.status_code == 200
    job_id = res.json()["job"]["job_id"]

    deadline = time.monotonic() + 10.0
    final_job = None
    while time.monotonic() < deadline:
        polled = client.get(f"/api/project/batch-jobs/{job_id}")
        assert polled.status_code == 200
        cand = polled.json()["job"]
        if cand["status"] != "running":
            final_job = cand
            break
        time.sleep(0.02)
    assert final_job is not None
    assert final_job["status"] == "completed"
    assert final_job["processed"] == 2
    assert skip_calls["p0001"] == {"p0001_l01"}
    assert skip_calls["p0002"] is None

    act = client.get("/api/project/batch-jobs/active")
    assert act.status_code == 200
    assert act.json()["job"] is None
    assert act.json()["resumable"] is None
    assert client.post("/api/project/batch-jobs/resume").status_code == 404
    assert client.delete("/api/project/batch-jobs/resumable").status_code == 200
