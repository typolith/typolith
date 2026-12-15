import hashlib
import time
from pathlib import Path

import httpx
import pytest

from typolith.api.updater import (
    UpdateManager,
    is_newer_version,
    parse_sha256_for_filename,
    parse_version_tuple,
    select_release_asset,
    validate_github_url,
)


@pytest.fixture(autouse=True)
def _clear_offline_env(monkeypatch):
    monkeypatch.delenv("TYPOLITH_OFFLINE", raising=False)


def _manager(transport, tmp_path=None, opener=None):
    return UpdateManager(
        current_version="0.4.3",
        transport=transport,
        download_dir=tmp_path,
        platform_override=("darwin", "arm64"),
        opener=opener,
    )


def _selection_assets():
    base = "https://github.com/typolith/typolith/releases/download/v0.4.4/"
    names = [
        "Typolith-0.4.4-macos-arm64.dmg",
        "Typolith-0.4.4-macos-x64.dmg",
        "Typolith-0.4.4-win64-setup.exe",
        "Typolith-0.4.4-win64-portable.zip",
        "Typolith-0.4.4-macos-arm64.dmg.sha256",
        "SHA256SUMS.txt",
    ]
    return [
        {"name": name, "browser_download_url": base + name, "size": 1}
        for name in names
    ]


def _success_env(payload, checksum_ok=True):
    digest = hashlib.sha256(payload).hexdigest()
    expected = digest if checksum_ok else "0" * 64
    asset_url = (
        "https://github.com/typolith/typolith/releases/download/v0.4.4/"
        "Typolith-0.4.4-macos-arm64.dmg"
    )
    objects_url = (
        "https://objects.githubusercontent.com/assets/"
        "Typolith-0.4.4-macos-arm64.dmg"
    )
    checksum_url = (
        "https://github.com/typolith/typolith/releases/download/v0.4.4/"
        "SHA256SUMS.txt"
    )
    release = {
        "tag_name": "v0.4.4",
        "name": "Typolith 0.4.4",
        "html_url": "https://github.com/typolith/typolith/releases/tag/v0.4.4",
        "published_at": "2025-01-02T03:04:05Z",
        "body": "x" * 5000,
        "assets": [
            {
                "name": "Typolith-0.4.4-macos-arm64.dmg",
                "size": len(payload),
                "browser_download_url": asset_url,
            },
            {
                "name": "SHA256SUMS.txt",
                "size": 100,
                "browser_download_url": checksum_url,
            },
        ],
    }

    def handler(request):
        url = str(request.url)
        if request.url.host == "api.github.com":
            return httpx.Response(200, json=release)
        if url == asset_url:
            return httpx.Response(302, headers={"Location": objects_url})
        if request.url.host == "objects.githubusercontent.com":
            return httpx.Response(200, content=payload)
        if url == checksum_url:
            return httpx.Response(
                200, text=f"{expected}  Typolith-0.4.4-macos-arm64.dmg\n"
            )
        return httpx.Response(404)

    return httpx.MockTransport(handler), asset_url, checksum_url


def _wait_for_job(mgr, job_id, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = mgr.get_job(job_id)
        if job is not None and job.status in ("done", "error"):
            return job
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} did not finish in time")


def _run_download(mgr):
    check = mgr.check_updates()
    assert check.update_available is True
    job = mgr.start_download()
    return _wait_for_job(mgr, job.job_id)


def test_version_parse_and_compare():
    assert parse_version_tuple("0.4.3") == ((0, 4, 3), 1)
    assert parse_version_tuple("v0.4.4") == ((0, 4, 4), 1)
    assert parse_version_tuple("0.4.4-rc1") == ((0, 4, 4), 0)
    assert parse_version_tuple("  V1.2.3+build.5 ") == ((1, 2, 3), 1)
    assert is_newer_version("0.4.4", "0.4.3") is True
    assert is_newer_version("v0.4.4", "0.4.3") is True
    assert is_newer_version("v0.4.3", "0.4.3") is False
    assert is_newer_version("0.4.4", "0.4.4-rc1") is True
    assert is_newer_version("0.4.4-rc1", "0.4.4") is False
    assert is_newer_version("0.10.0", "0.4.9") is True
    assert is_newer_version("0.4.9", "0.10.0") is False
    assert is_newer_version("not-a-version", "0.4.3") is False


def test_select_release_asset_platforms():
    assets = _selection_assets()
    assert (
        select_release_asset(assets, "darwin", "arm64")["name"]
        == "Typolith-0.4.4-macos-arm64.dmg"
    )
    assert (
        select_release_asset(assets, "darwin", "x64")["name"]
        == "Typolith-0.4.4-macos-x64.dmg"
    )
    assert (
        select_release_asset(assets, "win32", "x64")["name"]
        == "Typolith-0.4.4-win64-setup.exe"
    )
    assert select_release_asset(assets, "linux", "x64") is None
    metadata_only = [
        a for a in assets if a["name"].endswith((".sha256", ".txt"))
    ]
    assert select_release_asset(metadata_only, "darwin", "arm64") is None


def test_parse_sha256_for_filename():
    digest_a = "a" * 64
    digest_b = "b" * 64
    sums = (
        f"{digest_a}  Typolith-0.4.4-macos-arm64.dmg\n"
        f"{digest_b} *Typolith-0.4.4-win64-setup.exe\n"
    )
    assert (
        parse_sha256_for_filename(sums, "Typolith-0.4.4-macos-arm64.dmg")
        == digest_a
    )
    assert (
        parse_sha256_for_filename(sums, "Typolith-0.4.4-win64-setup.exe")
        == digest_b
    )
    assert (
        parse_sha256_for_filename(sums, "typolith-0.4.4-win64-setup.exe")
        == digest_b
    )
    assert parse_sha256_for_filename(sums, "missing.dmg") is None
    assert parse_sha256_for_filename("C" * 64 + "\n", "whatever.dmg") == "c" * 64


def test_validate_github_url_allowlist():
    good = "https://github.com/typolith/typolith/releases/download/v0.4.4/a.dmg"
    assert validate_github_url(good) == good
    for bad in (
        "https://evil.example.com/file.dmg",
        "http://github.com/a.dmg",
        "ftp://github.com/a.dmg",
    ):
        with pytest.raises(ValueError):
            validate_github_url(bad)


def test_offline_skips_network(monkeypatch):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(500)

    mgr = _manager(httpx.MockTransport(handler))
    monkeypatch.setenv("TYPOLITH_OFFLINE", "1")
    result = mgr.check_updates()
    assert result.status == "offline"
    assert result.update_available is False
    assert calls == []


def test_http_404_and_403():
    def transport_for(status):
        return httpx.MockTransport(
            lambda request: httpx.Response(status, json={"message": "x"})
        )

    res404 = _manager(transport_for(404)).check_updates()
    assert res404.status == "no_releases"
    assert res404.release_url == "https://github.com/typolith/typolith/releases"
    res403 = _manager(transport_for(403)).check_updates()
    assert res403.status == "rate_limited"
    assert "403" in (res403.error or "")
    assert res403.release_url == "https://github.com/typolith/typolith/releases"


def test_release_asset_with_disallowed_host_is_ignored():
    bad = {
        "name": "Typolith-0.4.4-macos-arm64.dmg",
        "browser_download_url": (
            "https://evil.example.com/Typolith-0.4.4-macos-arm64.dmg"
        ),
        "size": 10,
    }
    good = {
        "name": "Typolith-0.4.4-bundle.dmg",
        "browser_download_url": (
            "https://github.com/typolith/typolith/releases/download/v0.4.4/"
            "Typolith-0.4.4-bundle.dmg"
        ),
        "size": 20,
    }
    release = {
        "tag_name": "v0.4.4",
        "name": "Typolith 0.4.4",
        "html_url": "https://github.com/typolith/typolith/releases/tag/v0.4.4",
        "published_at": "2025-01-02T03:04:05Z",
        "body": "notes",
        "assets": [bad, good],
    }
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=release))
    mgr = _manager(transport)
    result = mgr.check_updates()
    assert result.update_available is True
    assert result.recommended_asset is not None
    assert result.recommended_asset.name == "Typolith-0.4.4-bundle.dmg"
    with pytest.raises(ValueError):
        mgr.start_download("Typolith-0.4.4-macos-arm64.dmg")


def test_download_and_verify_success(tmp_path):
    payload = b"installer-bytes" * 20000
    transport, _, checksum_url = _success_env(payload)
    mgr = _manager(transport, tmp_path=tmp_path)
    check = mgr.check_updates()
    assert check.status == "update_available"
    assert check.recommended_asset is not None
    assert check.recommended_asset.sha256_url == checksum_url
    assert len(check.release_notes) == 4000
    job = _wait_for_job(mgr, mgr.start_download().job_id)
    assert job.status == "done"
    assert job.sha256_verified is True
    assert job.bytes_downloaded == len(payload)
    assert job.progress_pct == 100.0
    saved = Path(job.saved_path or "")
    assert saved.read_bytes() == payload
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".part")]


def test_download_sha256_mismatch(tmp_path):
    payload = b"tampered" * 1000
    transport, _, _ = _success_env(payload, checksum_ok=False)
    mgr = _manager(transport, tmp_path=tmp_path)
    job = _run_download(mgr)
    assert job.status == "error"
    assert "mismatch" in (job.error or "").lower()
    assert job.sha256_verified is False
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".part")]
    assert not (tmp_path / "Typolith-0.4.4-macos-arm64.dmg").exists()


def test_open_downloaded(tmp_path):
    payload = b"pkg" * 100
    transport, _, _ = _success_env(payload)
    opened = []

    def opener(path, reveal):
        opened.append((path, reveal))

    mgr = _manager(transport, tmp_path=tmp_path, opener=opener)
    job = _run_download(mgr)
    result = mgr.open_downloaded(job.job_id, reveal=True)
    assert result["status"] == "ok"
    assert result["action"] == "reveal"
    assert result["path"] == job.saved_path
    assert opened == [(Path(job.saved_path or ""), True)]
    with pytest.raises(KeyError):
        mgr.open_downloaded("does-not-exist")


def test_api_update_endpoints_end_to_end(tmp_path):
    from fastapi.testclient import TestClient

    from typolith.api.app import create_app

    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    dl_dir = tmp_path / "dl"
    payload = b"dmg-payload" * 512
    transport, _, _ = _success_env(payload)
    opened: list[tuple[Path, bool]] = []
    mgr = _manager(
        transport,
        tmp_path=dl_dir,
        opener=lambda p, reveal: opened.append((p, reveal)),
    )
    app = create_app(project_dir=proj_dir, update_manager=mgr)
    client = TestClient(app)

    res_check = client.get("/api/app/updates")
    assert res_check.status_code == 200
    body = res_check.json()
    assert body["status"] == "update_available"
    assert body["update_available"] is True
    assert body["latest_version"] == "v0.4.4"
    assert body["recommended_asset"]["name"] == "Typolith-0.4.4-macos-arm64.dmg"

    res_missing = client.get("/api/app/updates/download/nonexistent-job")
    assert res_missing.status_code == 404

    res_bad = client.post("/api/app/updates/download", json={"asset_name": "no-such-file.dmg"})
    assert res_bad.status_code == 400

    res_dl = client.post("/api/app/updates/download", json={})
    assert res_dl.status_code == 200
    job_id = res_dl.json()["job_id"]

    final_job = None
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        polled = client.get(f"/api/app/updates/download/{job_id}")
        assert polled.status_code == 200
        data = polled.json()
        if data["status"] in ("done", "error"):
            final_job = data
            break
        time.sleep(0.02)

    assert final_job is not None
    assert final_job["status"] == "done"
    assert final_job["sha256_verified"] is True

    res_open = client.post("/api/app/updates/open", json={"job_id": job_id, "reveal": False})
    assert res_open.status_code == 200
    assert res_open.json()["action"] == "open"
    assert opened == [(Path(final_job["saved_path"]), False)]

    res_open_missing = client.post("/api/app/updates/open", json={"job_id": "missing", "reveal": True})
    assert res_open_missing.status_code == 404
