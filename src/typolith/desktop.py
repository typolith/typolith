"""Desktop launcher entry point for standalone Typolith distributions."""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path
from typing import TextIO

_CLI_COMMANDS = {
    "init",
    "import",
    "segment",
    "ocr",
    "style",
    "history",
    "export",
    "verify",
    "qa",
    "audit",
    "batch",
    "eval",
    "serve",
    "pack",
    "fonts",
    "backup",
    "restore",
    "field-gate",
    "factory",
    "quire-split",
    "quire-merge",
    "extract-model",
    "quantize-onnx",
    "import-hypotheses",
    "benchmark",
    "models",
    "collate",
}


def user_data_dir() -> Path:
    """Return the per-user writable application data directory."""
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Typolith"
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "Typolith"
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "typolith"


def default_shared_models_dir() -> Path:
    """Return the writable shared directory for downloaded OCR model packs."""
    env_dir = os.environ.get("TYPOLITH_SHARED_MODELS_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    return user_data_dir() / "models"


def default_project_dir() -> Path:
    """Return the default workspace project folder for GUI desktop launches."""
    env_proj = os.environ.get("TYPOLITH_DEFAULT_PROJECT", "").strip()
    if env_proj:
        return Path(env_proj).expanduser()
    docs_dir = Path.home() / "Documents"
    if docs_dir.exists() or sys.platform in {"darwin", "win32"}:
        return docs_dir / "Typolith" / "default-book"
    return Path.home() / "Typolith" / "default-book"


def user_log_path() -> Path:
    """Return the per-user desktop launcher log file path."""
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Logs" / "Typolith" / "typolith.log"
    if sys.platform == "win32":
        return user_data_dir() / "logs" / "typolith.log"
    state_dir = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(state_dir) / "typolith" / "typolith.log"


def runtime_session_path() -> Path:
    """Return the path of the active desktop session metadata file."""
    return user_data_dir() / "desktop-session.json"


def probe_running_session(
    session_file: Path | None = None,
    timeout: float = 0.6,
) -> str | None:
    """Return the URL of a live local Typolith desktop session, if reachable."""
    path = session_file or runtime_session_path()
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        url = str(data.get("url") or "").strip()
    except Exception:
        return None
    if not (url.startswith("http://127.0.0.1:") or url.startswith("http://localhost:")):
        return None
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            if 200 <= int(getattr(resp, "status", 0)) < 400:
                return url
    except (OSError, urllib.error.URLError, ValueError):
        return None
    return None


def ensure_windowed_stdio(log_path: Path) -> TextIO | None:
    """Redirect None stdout/stderr streams to a UTF-8 log file in GUI windowed mode."""
    if sys.stdout is not None and sys.stderr is not None:
        return None
    log_path.parent.mkdir(parents=True, exist_ok=True)
    stream = log_path.open("a", encoding="utf-8", buffering=1)
    if sys.stdout is None:
        sys.stdout = stream
    if sys.stderr is None:
        sys.stderr = stream
    return stream


def normalize_desktop_argv(argv: list[str]) -> list[str]:
    """Strip macOS Finder process serial number flags from argv."""
    return [arg for arg in argv if not arg.startswith("-psn_")]


def desktop_main(argv: list[str] | None = None) -> int:
    """Run Typolith either as a double-clicked desktop app or via CLI arguments."""
    from typolith import cli

    raw_argv = sys.argv[1:] if argv is None else list(argv)
    args = normalize_desktop_argv(raw_argv)

    if args:
        first = args[0]
        if (
            len(args) == 1
            and not first.startswith("-")
            and first not in _CLI_COMMANDS
            and Path(first).expanduser().is_dir()
        ):
            models_dir = default_shared_models_dir()
            models_dir.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("TYPOLITH_SHARED_MODELS_DIR", str(models_dir))
            return int(
                cli.main(
                    [
                        "serve",
                        str(Path(first).expanduser()),
                        "--host",
                        "127.0.0.1",
                        "--port",
                        "8765",
                        "--open",
                    ]
                )
            )
        return int(cli.main(args))

    log_stream = ensure_windowed_stdio(user_log_path())
    try:
        models_dir = default_shared_models_dir()
        models_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("TYPOLITH_SHARED_MODELS_DIR", str(models_dir))

        existing_url = probe_running_session()
        if existing_url is not None:
            webbrowser.open(existing_url)
            return 0

        proj_dir = default_project_dir()
        proj_dir.mkdir(parents=True, exist_ok=True)
        os.environ["TYPOLITH_SESSION_FILE"] = str(runtime_session_path())
        return int(
            cli.main(
                [
                    "serve",
                    str(proj_dir),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "8765",
                    "--open",
                ]
            )
        )
    finally:
        if log_stream is not None:
            log_stream.flush()


if __name__ == "__main__":
    sys.exit(desktop_main())
