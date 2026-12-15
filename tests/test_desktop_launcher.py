"""Tests for Typolith standalone desktop launcher and installer assets."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from typolith import desktop
from typolith.api.app import create_app


def test_normalize_desktop_argv_strips_finder_psn() -> None:
    assert desktop.normalize_desktop_argv(["-psn_0_123456"]) == []
    assert desktop.normalize_desktop_argv(["-psn_0_99", "fonts", "--verify"]) == [
        "fonts",
        "--verify",
    ]


def test_ensure_windowed_stdio_redirects_none_streams(tmp_path: Path, monkeypatch) -> None:
    log_path = tmp_path / "logs" / "typolith.log"
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    stream = desktop.ensure_windowed_stdio(log_path)
    try:
        assert sys.stdout is not None
        assert sys.stderr is not None
        assert sys.stdout.isatty() is False
        print("desktop log smoke", flush=True)
    finally:
        if stream is not None:
            stream.close()
    assert "desktop log smoke" in log_path.read_text(encoding="utf-8")


def test_desktop_main_delegates_cli_commands(monkeypatch) -> None:
    captured: dict[str, list[str]] = {}

    def fake_cli_main(argv: list[str] | None = None) -> int:
        captured["argv"] = list(argv or [])
        return 0

    monkeypatch.setattr("typolith.cli.main", fake_cli_main)
    rc = desktop.desktop_main(["-psn_0_1", "fonts", "--verify"])
    assert rc == 0
    assert captured["argv"] == ["fonts", "--verify"]


def test_desktop_main_reuses_live_session(tmp_path: Path, monkeypatch) -> None:
    class _FakeResp:
        status = 200

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    session_file = tmp_path / "desktop-session.json"
    live_url = "http://127.0.0.1:8765/"
    session_file.write_text(
        json.dumps({"pid": 999999, "port": 8765, "url": live_url}),
        encoding="utf-8",
    )
    opened: list[str] = []
    cli_called: list[list[str]] = []
    probed: list[str] = []

    def fake_urlopen(url: str, timeout: float = 0.6) -> _FakeResp:
        probed.append(url)
        return _FakeResp()

    monkeypatch.setenv("TYPOLITH_SHARED_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("TYPOLITH_DEFAULT_PROJECT", str(tmp_path / "default-book"))
    monkeypatch.setattr(desktop.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(desktop, "runtime_session_path", lambda: session_file)
    monkeypatch.setattr(desktop, "user_log_path", lambda: tmp_path / "typolith.log")
    monkeypatch.setattr(desktop.webbrowser, "open", lambda u: opened.append(u) or True)
    monkeypatch.setattr(
        "typolith.cli.main",
        lambda argv=None: cli_called.append(list(argv or [])) or 0,
    )

    rc = desktop.desktop_main([])
    assert rc == 0
    assert probed == [live_url]
    assert opened == [live_url]
    assert cli_called == []


def test_shared_models_dir_env_override_used_by_app(tmp_path: Path, monkeypatch) -> None:
    shared_dir = tmp_path / "user_models"
    shared_dir.mkdir(parents=True)
    custom_onnx = shared_dir / "custom_probe.onnx"
    custom_onnx.write_bytes(b"onnx-placeholder")
    proj_dir = tmp_path / "book"
    monkeypatch.setenv("TYPOLITH_SHARED_MODELS_DIR", str(shared_dir))

    app = create_app(project_dir=proj_dir)
    client = TestClient(app)
    resp = client.get("/api/engines")
    assert resp.status_code == 200
    payload = resp.json()
    ids = {entry["id"] for entry in payload["registry"]["models"]}
    assert {"hsbm", "cu-synodal", "en-liturgical", "early-cyrillic"}.issubset(ids)
    assert str(custom_onnx.resolve()) in payload["local_models"]


def test_installer_assets_and_workflow_exist() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    assert (repo_root / "packaging" / "typolith.spec").is_file()
    assert (repo_root / "packaging" / "windows_installer.iss").is_file()
    ico = repo_root / "packaging" / "icons" / "typolith.ico"
    icns = repo_root / "packaging" / "icons" / "typolith.icns"
    assert ico.is_file() and ico.stat().st_size > 0
    assert icns.is_file() and icns.stat().st_size > 0
    wf = repo_root / ".github" / "workflows" / "release.yml"
    assert wf.is_file()
    wf_text = wf.read_text(encoding="utf-8")
    assert "build_macos_dmg.sh" in wf_text
    assert "build_windows_exe.ps1" in wf_text
