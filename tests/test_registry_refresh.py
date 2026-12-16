"""Tests for remote model-registry refresh, caching, and update detection."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import httpx
import pytest

from typolith.engines.registry import (
    REGISTRY_CACHE_FILENAME,
    REGISTRY_RECEIPTS_FILENAME,
    ModelInstaller,
    RegistryModelEntry,
    load_model_registry,
    refresh_model_registry,
    validate_registry_url,
)
from typolith.storage.packs import create_pack


def _meta_bytes(model_id: str) -> bytes:
    return json.dumps(
        {
            "model_id": model_id,
            "alphabet": ["", " ", "а", "б", "в"],
            "blank_index": 0,
            "input_height": 48,
            "channels": 1,
        }
    ).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_pack_bytes(tmp_path: Path, pack_id: str, model_filename: str, weights: bytes, version: str) -> bytes:
    src = tmp_path / f"pack_src_{pack_id}_{version}"
    src.mkdir(parents=True, exist_ok=True)
    stem = model_filename[:-len(".onnx")] if model_filename.endswith(".onnx") else model_filename
    mp = src / model_filename
    mp.write_bytes(weights)
    jp = src / f"{stem}.typolith-model.json"
    jp.write_bytes(_meta_bytes(stem))
    out = tmp_path / f"{pack_id}_{version}.typolith-pack"
    create_pack(
        out,
        pack_id=pack_id,
        name=pack_id,
        version=version,
        ocr_model=mp,
        ocr_meta=jp,
    )
    return out.read_bytes()


def _poll_installer(installer: ModelInstaller, job_id: str, timeout_s: float = 10.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        job = installer.get_job(job_id)
        if job is not None and job.status in {"installed", "error"}:
            return job
        time.sleep(0.02)
    raise AssertionError(f"Job {job_id} timed out")


def test_validate_registry_url_allowlist() -> None:
    good_urls = [
        "https://raw.githubusercontent.com/typolith/typolith/main/src/typolith/assets/registry.json",
        "https://github.com/typolith/typolith/releases/download/v0.4.8/registry.json",
        "https://huggingface.co/Typolith/catalog/resolve/main/registry.json",
        "https://hf.co/Typolith/catalog/resolve/main/registry.json",
        "http://127.0.0.1:8765/registry.json",
        "http://localhost:8000/registry.json",
    ]
    for url in good_urls:
        assert validate_registry_url(url) == url

    for bad in (
        "",
        "https://evil.example.org/registry.json",
        "http://raw.githubusercontent.com/typolith/typolith/main/registry.json",
        "file:///etc/passwd",
        "ftp://huggingface.co/registry.json",
    ):
        with pytest.raises(ValueError):
            validate_registry_url(bad)


def test_refresh_model_registry_remote_cache_and_offline_fallback(tmp_path: Path, monkeypatch) -> None:
    proj_dir = tmp_path / "proj_models"
    shared_dir = tmp_path / "shared_models"
    proj_dir.mkdir(parents=True, exist_ok=True)
    shared_dir.mkdir(parents=True, exist_ok=True)

    remote_payload = {
        "version": "2",
        "models": [
            {
                "id": "ru-prereform",
                "version": "1.0",
                "title": "Russian Pre-Reform (before 1918)",
                "script_profile": "pre-1918",
                "format": "typolith-pack",
                "status": "available",
                "raise_top_px": 44,
                "local_filename": "ru_prereform.onnx",
                "files": [
                    {
                        "filename": "ru_prereform.typolith-pack",
                        "mirrors": ["https://huggingface.co/Typolith/ru-prereform/resolve/main/ru_prereform.typolith-pack"],
                        "sha256": "a" * 64,
                        "size_bytes": 12345,
                    }
                ],
            }
        ],
    }

    calls: list[str] = []
    mode = {"value": "ok"}

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if mode["value"] == "ok":
            return httpx.Response(200, json=remote_payload)
        if mode["value"] == "bad_json":
            return httpx.Response(200, content=b"{broken-json")
        return httpx.Response(503, text="unavailable")

    monkeypatch.setenv("TYPOLITH_REGISTRY_URL", "https://raw.githubusercontent.com/typolith/typolith/main/src/typolith/assets/registry.json")
    monkeypatch.delenv("TYPOLITH_OFFLINE", raising=False)
    transport = httpx.MockTransport(handler)

    res1 = refresh_model_registry(
        proj_dir,
        shared_dir,
        [],
        transport=transport,
    )
    assert res1.source == "remote"
    assert res1.error is None
    assert res1.cached is True
    assert res1.checked_at is not None
    assert [m.id for m in res1.registry.models] == ["ru-prereform"]
    assert (shared_dir / REGISTRY_CACHE_FILENAME).is_file()

    # Subsequent local load sees cached remote catalog without explicit local registry.json
    loaded = load_model_registry(proj_dir, shared_dir, [])
    assert [m.id for m in loaded.models] == ["ru-prereform"]

    # Error / bad JSON preserves valid cache cleanly
    mode["value"] = "bad_json"
    res2 = refresh_model_registry(proj_dir, shared_dir, [], transport=transport)
    assert res2.source == "cache"
    assert res2.error
    assert [m.id for m in res2.registry.models] == ["ru-prereform"]

    # Offline skips network completely
    calls_before = len(calls)
    monkeypatch.setenv("TYPOLITH_OFFLINE", "1")
    res3 = refresh_model_registry(proj_dir, shared_dir, [], transport=transport)
    assert len(calls) == calls_before
    assert res3.source == "offline"
    assert res3.error is None
    assert [m.id for m in res3.registry.models] == ["ru-prereform"]


def test_stale_cache_from_older_app_version_ignored(tmp_path: Path) -> None:
    proj_dir = tmp_path / "proj_models"
    shared_dir = tmp_path / "shared_models"
    proj_dir.mkdir(parents=True, exist_ok=True)
    shared_dir.mkdir(parents=True, exist_ok=True)

    cache_payload = {
        "app_version": "0.0.1-old",
        "fetched_at": "2025-01-01T00:00:00Z",
        "registry": {"version": "2", "models": []},
    }
    (shared_dir / REGISTRY_CACHE_FILENAME).write_text(json.dumps(cache_payload), encoding="utf-8")

    loaded = load_model_registry(proj_dir, shared_dir, [], fallback_bundled=True)
    assert len(loaded.models) >= 1


def test_pack_update_detection_and_legacy_filename_upgrade(tmp_path: Path) -> None:
    proj_dir = tmp_path / "proj_models"
    shared_dir = tmp_path / "shared_models"
    proj_dir.mkdir(parents=True, exist_ok=True)
    shared_dir.mkdir(parents=True, exist_ok=True)

    pack_v1 = _make_pack_bytes(tmp_path, "demo_hist", "demo_hist.onnx", b"V1-WEIGHTS" * 512, "1.0.0")
    pack_v2 = _make_pack_bytes(tmp_path, "demo_hist", "demo_hist_v2.onnx", b"V2-WEIGHTS" * 512, "2.0.0")

    payloads = {
        "demo_hist.typolith-pack": pack_v1,
        "demo_hist_v2.typolith-pack": pack_v2,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        name = request.url.path.rsplit("/", 1)[-1]
        data = payloads.get(name)
        if data is None:
            return httpx.Response(404)
        return httpx.Response(200, content=data, headers={"Content-Length": str(len(data))})

    installer = ModelInstaller(transport=httpx.MockTransport(handler))

    entry_v1 = RegistryModelEntry.model_validate(
        {
            "id": "demo-hist",
            "version": "1.0.0",
            "title": "Demo Hist v1",
            "script_profile": "cu-synodal",
            "format": "typolith-pack",
            "status": "available",
            "raise_top_px": 52,
            "local_filename": "demo_hist.onnx",
            "files": [
                {
                    "filename": "demo_hist.typolith-pack",
                    "mirrors": ["https://huggingface.co/Typolith/demo/resolve/main/demo_hist.typolith-pack"],
                    "sha256": _sha256(pack_v1),
                    "size_bytes": len(pack_v1),
                }
            ],
        }
    )

    job1 = _poll_installer(installer, installer.start_install(entry_v1, shared_dir, "shared").job_id)
    assert job1.status == "installed"
    assert (shared_dir / REGISTRY_RECEIPTS_FILENAME).is_file()

    (shared_dir / "registry.json").write_text(
        json.dumps({"version": "2", "models": [entry_v1.model_dump()]}),
        encoding="utf-8",
    )
    local_models = [str((shared_dir / "demo_hist.onnx").resolve())]
    reg1 = load_model_registry(proj_dir, shared_dir, local_models)
    assert reg1.models[0].installed is True
    assert reg1.models[0].update_available is False
    assert reg1.models[0].installed_version == "1.0.0"

    # Now remote catalog upgrades to v2 with new filename and legacy_filenames
    entry_v2_dict = {
        "id": "demo-hist",
        "version": "2.0.0",
        "title": "Demo Hist v2",
        "script_profile": "cu-synodal",
        "format": "typolith-pack",
        "status": "available",
        "raise_top_px": 52,
        "local_filename": "demo_hist_v2.onnx",
        "legacy_filenames": ["demo_hist.onnx"],
        "files": [
            {
                "filename": "demo_hist_v2.typolith-pack",
                "mirrors": ["https://huggingface.co/Typolith/demo/resolve/main/demo_hist_v2.typolith-pack"],
                "sha256": _sha256(pack_v2),
                "size_bytes": len(pack_v2),
            }
        ],
    }
    (shared_dir / "registry.json").write_text(
        json.dumps({"version": "2", "models": [entry_v2_dict]}),
        encoding="utf-8",
    )
    reg2 = load_model_registry(proj_dir, shared_dir, local_models)
    assert reg2.models[0].installed is True
    assert reg2.models[0].installed_path == local_models[0]
    assert reg2.models[0].update_available is True
    assert reg2.models[0].installed_version == "1.0.0"

    # Install v2 update
    entry_v2 = RegistryModelEntry.model_validate(entry_v2_dict)
    job2 = _poll_installer(installer, installer.start_install(entry_v2, shared_dir, "shared").job_id)
    assert job2.status == "installed"
    local_models_v2 = local_models + [str((shared_dir / "demo_hist_v2.onnx").resolve())]
    reg3 = load_model_registry(proj_dir, shared_dir, local_models_v2)
    assert reg3.models[0].installed is True
    assert reg3.models[0].installed_path == str((shared_dir / "demo_hist_v2.onnx").resolve())
    assert reg3.models[0].update_available is False
    assert reg3.models[0].installed_version == "2.0.0"


def test_api_refresh_model_catalog_and_install_update(tmp_path: Path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from typolith.api.app import create_app
    from typolith.storage.project import TypolithProject

    proj_dir = tmp_path / "proj"
    shared_dir = tmp_path / "shared_models"
    shared_dir.mkdir(parents=True, exist_ok=True)
    TypolithProject.create_project(proj_dir, name="Refresh API Test")

    onnx_v1 = b"API-V1" * 256
    meta_v1 = _meta_bytes("api_demo")
    onnx_v2 = b"API-V2" * 256
    meta_v2 = _meta_bytes("api_demo")

    catalog_state = {
        "version": "2",
        "models": [
            {
                "id": "api-demo",
                "version": "1.0",
                "title": "API Demo v1",
                "script_profile": "cu-synodal",
                "format": "onnx",
                "status": "available",
                "raise_top_px": 52,
                "local_filename": "api_demo.onnx",
                "files": [
                    {
                        "filename": "api_demo.onnx",
                        "mirrors": ["https://huggingface.co/Typolith/demo/resolve/main/api_demo.onnx"],
                        "sha256": _sha256(onnx_v1),
                        "size_bytes": len(onnx_v1),
                    },
                    {
                        "filename": "api_demo.typolith-model.json",
                        "mirrors": ["https://huggingface.co/Typolith/demo/resolve/main/api_demo.typolith-model.json"],
                        "sha256": _sha256(meta_v1),
                        "size_bytes": len(meta_v1),
                    },
                ],
            }
        ],
    }

    payloads = {
        "api_demo.onnx": onnx_v1,
        "api_demo.typolith-model.json": meta_v1,
        "api_demo_v2.onnx": onnx_v2,
        "api_demo_v2.typolith-model.json": meta_v2,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("registry.json"):
            return httpx.Response(200, json=catalog_state)
        name = request.url.path.rsplit("/", 1)[-1]
        data = payloads.get(name)
        if data is None:
            return httpx.Response(404)
        return httpx.Response(200, content=data, headers={"Content-Length": str(len(data))})

    monkeypatch.setenv("TYPOLITH_REGISTRY_URL", "https://raw.githubusercontent.com/typolith/typolith/main/src/typolith/assets/registry.json")
    monkeypatch.delenv("TYPOLITH_OFFLINE", raising=False)
    installer = ModelInstaller(transport=httpx.MockTransport(handler))
    app = create_app(
        project_dir=proj_dir,
        shared_models_dir=shared_dir,
        model_installer=installer,
    )
    client = TestClient(app)

    r1 = client.post("/api/models/catalog/refresh")
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["source"] == "remote"
    assert d1["error"] is None
    assert [m["id"] for m in d1["registry"]["models"]] == ["api-demo"]
    assert d1["registry"]["models"][0]["installed"] is False

    # Install v1
    start1 = client.post("/api/models/install", json={"model_id": "api-demo", "scope": "shared"})
    assert start1.status_code == 200
    done1 = _poll_installer(installer, start1.json()["job"]["job_id"])
    assert done1.status == "installed"

    # Remote catalog updates to v2
    catalog_state["models"][0]["version"] = "2.0"
    catalog_state["models"][0]["title"] = "API Demo v2"
    catalog_state["models"][0]["local_filename"] = "api_demo_v2.onnx"
    catalog_state["models"][0]["legacy_filenames"] = ["api_demo.onnx"]
    catalog_state["models"][0]["files"] = [
        {
            "filename": "api_demo_v2.onnx",
            "mirrors": ["https://huggingface.co/Typolith/demo/resolve/main/api_demo_v2.onnx"],
            "sha256": _sha256(onnx_v2),
            "size_bytes": len(onnx_v2),
        },
        {
            "filename": "api_demo_v2.typolith-model.json",
            "mirrors": ["https://huggingface.co/Typolith/demo/resolve/main/api_demo_v2.typolith-model.json"],
            "sha256": _sha256(meta_v2),
            "size_bytes": len(meta_v2),
        },
    ]

    r2 = client.post("/api/models/catalog/refresh")
    assert r2.status_code == 200
    d2 = r2.json()
    entry2 = d2["registry"]["models"][0]
    assert entry2["installed"] is True
    assert entry2["update_available"] is True
    assert entry2["installed_version"] == "1.0"

    # Install update via /api/models/install
    start2 = client.post("/api/models/install", json={"model_id": "api-demo", "scope": "shared"})
    assert start2.status_code == 200
    done2 = _poll_installer(installer, start2.json()["job"]["job_id"])
    assert done2.status == "installed"

    eng = client.get("/api/engines").json()
    entry3 = eng["registry"]["models"][0]
    assert entry3["installed"] is True
    assert entry3["installed_scope"] == "shared"
    assert entry3["update_available"] is False
    assert entry3["installed_version"] == "2.0"
    assert entry3["installed_path"].endswith("api_demo_v2.onnx")


def test_bundled_registry_entries_have_versions_and_project_scope(tmp_path: Path) -> None:
    bundled_path = Path(__file__).resolve().parents[1] / "src" / "typolith" / "assets" / "registry.json"
    raw = json.loads(bundled_path.read_text(encoding="utf-8"))
    for item in raw["models"]:
        if item.get("status") == "available":
            assert isinstance(item.get("version"), str) and item["version"].strip()

    proj_dir = tmp_path / "proj_models"
    shared_dir = tmp_path / "shared_models"
    proj_dir.mkdir()
    shared_dir.mkdir()
    model_path = proj_dir / "hsbm.onnx"
    model_path.write_bytes(b"stub")
    reg = load_model_registry(proj_dir, shared_dir, [str(model_path.resolve())])
    hsbm = next(m for m in reg.models if m.id == "hsbm")
    assert hsbm.installed is True
    assert hsbm.installed_scope == "project"
