import io
import threading
import time
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from typolith.api.app import create_app
from typolith.storage.project import TypolithProject


def _make_skewed_page_image(path: Path, width: int = 420, height: int = 560) -> Path:
    img = Image.new("RGB", (width, height), (250, 245, 235))
    draw = ImageDraw.Draw(img)
    quad = [(60, 50), (360, 70), (380, 500), (40, 490)]
    for i in range(4):
        draw.line([quad[i], quad[(i + 1) % 4]], fill=(25, 25, 25), width=3)
    for k in range(8):
        t = (k + 1) / 9.0
        left = (quad[0][0] + t * (quad[3][0] - quad[0][0]),
                quad[0][1] + t * (quad[3][1] - quad[0][1]))
        right = (quad[1][0] + t * (quad[2][0] - quad[1][0]),
                 quad[1][1] + t * (quad[2][1] - quad[1][1]))
        draw.line([left, right], fill=(35, 35, 35), width=4)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return path


def _make_clean_page_image(path: Path, width: int = 400, height: int = 520) -> Path:
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    for k in range(8):
        y = 40 + k * 60
        draw.line([(60, y), (width - 60, y)], fill=(20, 20, 20), width=4)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return path


def _build_test_project(tmp_path: Path, n_pages: int = 3) -> Path:
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir(parents=True, exist_ok=True)
    proj = TypolithProject.create_project(proj_dir, name="Stage 13B Test", script_profile="cu-synodal")
    src_dir = tmp_path / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n_pages):
        img_path = src_dir / f"img_{i}.png"
        _make_clean_page_image(img_path)
        proj.import_source(img_path)
    return proj_dir


def _build_skewed_project(tmp_path: Path) -> Path:
    proj_dir = tmp_path / "proj_skewed"
    proj_dir.mkdir(parents=True, exist_ok=True)
    proj = TypolithProject.create_project(proj_dir, name="Stage 13B Test", script_profile="cu-synodal")
    src_dir = tmp_path / "src_skewed"
    src_dir.mkdir(parents=True, exist_ok=True)
    img_path = src_dir / "img_0.png"
    _make_skewed_page_image(img_path)
    proj.import_source(img_path)
    return proj_dir


def _get_first_page_id(client: TestClient) -> str:
    return client.get("/api/project").json()["manifest"]["pages"][0]


def _job_dict(payload):
    if isinstance(payload, dict):
        inner = payload.get("job")
        if isinstance(inner, dict):
            return inner
        inner = payload.get("data")
        if isinstance(inner, dict):
            return inner
    return payload


def _job_id(payload) -> str:
    job = _job_dict(payload)
    for key in ("job_id", "id"):
        if isinstance(job, dict) and key in job:
            return job[key]
    raise AssertionError(f"job id not found in {payload!r}")


def _order_quad(points):
    pts = [tuple(float(c) for c in p) for p in points]
    tl = min(pts, key=lambda p: p[0] + p[1])
    br = max(pts, key=lambda p: p[0] + p[1])
    tr = max(pts, key=lambda p: p[0] - p[1])
    bl = min(pts, key=lambda p: p[0] - p[1])
    return [tl, tr, br, bl]


def test_manual_quad_dewarp_and_api_roundtrip(tmp_path: Path):
    proj_dir = _build_skewed_project(tmp_path)
    client = TestClient(create_app(project_dir=proj_dir))
    page_id = _get_first_page_id(client)

    scrambled = [[40, 490], [60, 50], [380, 500], [360, 70]]
    res = client.post(
        f"/api/pages/{page_id}/geometry/apply",
        json={
            "mode": "auto",
            "deskew": False,
            "dewarp": False,
            "perspective": True,
            "manual_quad": scrambled,
        },
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["applied"] is True
    assert "perspective" in body["applied_steps"]
    assert body["rectified"] is True
    assert body["archival_width"] == 420
    assert body["archival_height"] == 560

    mq = [tuple(float(c) for c in p) for p in body["manual_quad"]]
    assert len(mq) == 4
    assert set(mq) == {(40.0, 490.0), (60.0, 50.0), (380.0, 500.0), (360.0, 70.0)}
    expected = [(60.0, 50.0), (360.0, 70.0), (380.0, 500.0), (40.0, 490.0)]
    for got, want in zip(mq, expected):
        assert abs(got[0] - want[0]) < 1e-6 and abs(got[1] - want[1]) < 1e-6

    geom_res = client.get(f"/api/pages/{page_id}/geometry")
    assert geom_res.status_code == 200
    geom = geom_res.json()
    assert geom["rectified"] is True
    assert geom["manual_quad"] is not None

    img_res = client.get(f"/api/pages/{page_id}/image?view=archival")
    assert img_res.status_code == 200
    with Image.open(io.BytesIO(img_res.content)) as im:
        assert im.size == (420, 560)

    for bad in (
        [[10, 10], [20, 10], [20, 20], [10, 20]],
        [[10, 10], [20, 20], [30, 30], [40, 40]],
        [[10, 10], [30, 10], [30, 30]],
    ):
        bad_res = client.post(
            f"/api/pages/{page_id}/geometry/apply",
            json={
                "mode": "auto",
                "deskew": False,
                "dewarp": False,
                "perspective": True,
                "manual_quad": bad,
            },
        )
        assert bad_res.status_code == 400, bad_res.text


def test_manual_quad_reapply_uses_archival_coordinates(tmp_path: Path):
    proj_dir = _build_skewed_project(tmp_path)
    client = TestClient(create_app(project_dir=proj_dir))
    page_id = _get_first_page_id(client)

    quad_a = [[50, 40], [370, 55], [380, 510], [45, 500]]
    quad_b = [[70, 70], [350, 80], [360, 480], [65, 470]]

    for quad in (quad_a, quad_b):
        res = client.post(
            f"/api/pages/{page_id}/geometry/apply",
            json={
                "mode": "auto",
                "deskew": False,
                "dewarp": False,
                "perspective": True,
                "manual_quad": quad,
            },
        )
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["archival_width"] == 420
        assert body["archival_height"] == 560

    geom = client.get(f"/api/pages/{page_id}/geometry").json()
    assert geom["rectified"] is True
    got = [tuple(float(c) for c in p) for p in geom["manual_quad"]]
    expected = _order_quad(quad_b)
    for g, e in zip(got, expected):
        assert abs(g[0] - e[0]) < 1e-6 and abs(g[1] - e[1]) < 1e-6


def test_background_book_geometry_job_progress_and_completion(tmp_path: Path):
    proj_dir = _build_test_project(tmp_path, n_pages=3)
    client = TestClient(create_app(project_dir=proj_dir))

    body = {"mode": "force", "deskew": True, "dewarp": False, "perspective": False}
    res = client.post("/api/project/geometry/jobs", json=body)
    assert res.status_code == 200, res.text
    job = _job_dict(res.json())
    job_id = _job_id(job)
    assert job_id
    assert job["total"] == 3

    status = None
    for _ in range(50):
        jr = client.get(f"/api/project/geometry/jobs/{job_id}")
        assert jr.status_code == 200
        status = _job_dict(jr.json())
        if status["status"] != "running":
            break
        time.sleep(0.05)

    assert status["status"] == "completed"
    assert status["done"] == 3
    assert status["result"]["cancelled"] is False
    assert status["result"]["processed"] == 3

    active = client.get("/api/project/geometry/jobs/active")
    assert active.status_code == 200
    assert active.json() == {"job": None}

    missing = client.get("/api/project/geometry/jobs/does-not-exist-xyz")
    assert missing.status_code == 404


def test_background_book_geometry_job_cancel(tmp_path: Path, monkeypatch):
    proj_dir = _build_test_project(tmp_path, n_pages=6)
    client = TestClient(create_app(project_dir=proj_dir))

    original = TypolithProject.rectify_page_geometry

    def slow_rectify(self, *args, **kwargs):
        time.sleep(0.08)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(TypolithProject, "rectify_page_geometry", slow_rectify)

    body = {"mode": "force", "deskew": True, "dewarp": False, "perspective": False}
    res = client.post("/api/project/geometry/jobs", json=body)
    assert res.status_code == 200, res.text
    job_id = _job_id(res.json())

    time.sleep(0.05)
    cancel = client.post(f"/api/project/geometry/jobs/{job_id}/cancel")
    assert cancel.status_code == 200, cancel.text
    assert _job_dict(cancel.json())["cancel_requested"] is True

    status = None
    for _ in range(50):
        jr = client.get(f"/api/project/geometry/jobs/{job_id}")
        assert jr.status_code == 200
        status = _job_dict(jr.json())
        if status["status"] != "running":
            break
        time.sleep(0.05)

    assert status["status"] == "cancelled"
    assert status["result"]["cancelled"] is True
    assert status["result"]["processed"] < 6


def test_background_job_conflict_when_running(tmp_path: Path, monkeypatch):
    proj_dir = _build_test_project(tmp_path, n_pages=2)
    client = TestClient(create_app(project_dir=proj_dir))

    original = TypolithProject.rectify_page_geometry
    started = threading.Event()
    release = threading.Event()

    def gated_rectify(self, *args, **kwargs):
        started.set()
        release.wait(timeout=3.0)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(TypolithProject, "rectify_page_geometry", gated_rectify)

    body = {"mode": "force", "deskew": True, "dewarp": False, "perspective": False}

    r1 = client.post("/api/project/geometry/jobs", json=body)
    assert r1.status_code == 200, r1.text
    job_id = _job_id(r1.json())

    try:
        assert started.wait(timeout=3.0), "job did not reach rectify_page_geometry"
        r2 = client.post("/api/project/geometry/jobs", json=body)
        assert r2.status_code == 409, r2.text
    finally:
        release.set()

    status = None
    for _ in range(80):
        jr = client.get(f"/api/project/geometry/jobs/{job_id}")
        assert jr.status_code == 200
        status = _job_dict(jr.json())
        if status["status"] != "running":
            break
        time.sleep(0.05)

    assert status["status"] == "completed"

    r3 = client.post("/api/project/geometry/jobs", json=body)
    assert r3.status_code == 200, r3.text
