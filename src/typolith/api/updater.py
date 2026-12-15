"""In-app update checks and downloads backed by GitHub Releases."""

from __future__ import annotations

import hashlib
import os
import platform
import re
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel

DEFAULT_GITHUB_REPO = "typolith/typolith"
ALLOWED_DOWNLOAD_HOSTS = frozenset(
    {
        "api.github.com",
        "github.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
    }
)
_CHUNK_BYTES = 131072
_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_IGNORED_SUFFIXES = (".sha256", ".sha256sum", ".txt", ".sig", ".asc")
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_SUM_LINE_RE = re.compile(r"^([0-9a-fA-F]{64})\s+\*?(.+)$")


def _repo_from_env() -> str:
    raw = os.environ.get("TYPOLITH_UPDATE_REPO", "").strip()
    if raw and _REPO_RE.fullmatch(raw):
        return raw
    return DEFAULT_GITHUB_REPO


def parse_version_tuple(raw: str) -> tuple[tuple[int, ...], int]:
    """Return ((numeric parts...), 1 when final else 0), ignoring +build metadata."""
    if not isinstance(raw, str):
        raise ValueError("version must be a string")
    cleaned = raw.strip()
    if cleaned[:1] in {"v", "V"}:
        cleaned = cleaned[1:]
    cleaned = cleaned.split("+", 1)[0]
    if "-" in cleaned:
        main, _pre = cleaned.split("-", 1)
        is_final = 0
    else:
        main = cleaned
        is_final = 1
    parts: list[int] = []
    for piece in main.split("."):
        if not piece.isdigit():
            raise ValueError(f"Unparseable version: {raw!r}")
        parts.append(int(piece))
    if not parts:
        raise ValueError(f"Unparseable version: {raw!r}")
    return tuple(parts), is_final


def is_newer_version(latest: str, current: str) -> bool:
    try:
        latest_nums, latest_final = parse_version_tuple(latest)
        current_nums, current_final = parse_version_tuple(current)
    except ValueError:
        return False
    width = max(len(latest_nums), len(current_nums))
    latest_padded = latest_nums + (0,) * (width - len(latest_nums))
    current_padded = current_nums + (0,) * (width - len(current_nums))
    return (latest_padded, latest_final) > (current_padded, current_final)


def detect_platform() -> tuple[str, str]:
    if sys.platform == "darwin":
        os_key = "darwin"
    elif sys.platform == "win32":
        os_key = "win32"
    else:
        os_key = "linux"
    machine = platform.machine().lower()
    if machine in {"arm64", "aarch64"}:
        arch_key = "arm64"
    elif machine in {"x86_64", "amd64", "x64"}:
        arch_key = "x64"
    else:
        arch_key = machine
    return os_key, arch_key


def is_frozen_desktop() -> bool:
    return bool(getattr(sys, "frozen", False))


def validate_github_url(url: str) -> str:
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    host = (parsed.hostname or "").lower()
    if parsed.scheme.lower() != "https" or host not in ALLOWED_DOWNLOAD_HOSTS:
        raise ValueError(f"Unsupported download URL: {url!r}")
    return cleaned


def validate_safe_asset_name(name: str) -> str:
    cleaned = (name or "").strip()
    if not cleaned:
        raise ValueError("Empty asset name")
    if (
        "/" in cleaned
        or "\\" in cleaned
        or ".." in cleaned
        or "\x00" in cleaned
        or cleaned.startswith(".")
    ):
        raise ValueError(f"Unsafe asset name: {name!r}")
    return cleaned


def _asset_entries(assets: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    entries: list[tuple[str, dict[str, Any]]] = []
    for entry in assets:
        if not isinstance(entry, dict):
            continue
        name = entry.get("name")
        url = entry.get("browser_download_url")
        if not isinstance(name, str) or not isinstance(url, str):
            continue
        low = name.lower()
        if low.startswith(".") or low.endswith(_IGNORED_SUFFIXES):
            continue
        try:
            safe_name = validate_safe_asset_name(name)
            validate_github_url(url)
        except ValueError:
            continue
        entries.append((safe_name, entry))
    return entries


def select_release_asset(
    assets: list[dict[str, Any]], os_name: str, arch: str
) -> dict[str, Any] | None:
    entries = _asset_entries(assets)
    if os_name == "darwin":
        if arch == "arm64":
            patterns = ("-macos-arm64.dmg", ".dmg")
        elif arch == "x64":
            patterns = ("-macos-x64.dmg", "-macos-arm64.dmg", ".dmg")
        else:
            patterns = (".dmg",)
        for pattern in patterns:
            for safe_name, entry in entries:
                if safe_name.lower().endswith(pattern):
                    return entry
        return None
    if os_name == "win32":
        patterns = ("-win64-setup.exe", ".exe", "-win64-portable.zip", ".zip")
        for pattern in patterns:
            for safe_name, entry in entries:
                if safe_name.lower().endswith(pattern):
                    return entry
        return None
    return None


def find_checksum_asset(
    assets: list[dict[str, Any]], asset_name: str
) -> dict[str, Any] | None:
    wanted = f"{asset_name}.sha256".lower()
    fallback: dict[str, Any] | None = None
    for entry in assets:
        if not isinstance(entry, dict):
            continue
        name = entry.get("name")
        url = entry.get("browser_download_url")
        if not isinstance(name, str) or not isinstance(url, str):
            continue
        low = name.lower()
        if low == wanted:
            try:
                validate_github_url(url)
            except ValueError:
                continue
            return entry
        if low == "sha256sums.txt" and fallback is None:
            try:
                validate_github_url(url)
            except ValueError:
                continue
            fallback = entry
    return fallback


def parse_sha256_for_filename(text: str, filename: str) -> str | None:
    content = text or ""
    stripped = content.strip()
    if _HEX64_RE.fullmatch(stripped):
        return stripped.lower()
    target = Path(filename).name
    entries: list[tuple[str, str]] = []
    for line in content.splitlines():
        line = line.strip()
        if not line:
            continue
        match = _SUM_LINE_RE.match(line)
        if match is None:
            continue
        digest, entry_name = match.group(1), match.group(2).strip()
        entries.append((digest, entry_name))
    for digest, entry_name in entries:
        if Path(entry_name.replace("\\", "/")).name == target:
            return digest.lower()
    for digest, entry_name in entries:
        if Path(entry_name.replace("\\", "/")).name.lower() == target.lower():
            return digest.lower()
    return None


def default_updates_dir() -> Path:
    downloads = Path.home() / "Downloads"
    try:
        if downloads.is_dir() and os.access(downloads, os.W_OK):
            return downloads
    except OSError:
        pass
    from typolith.desktop import user_data_dir

    return user_data_dir() / "updates"


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_BYTES), b""):
            hasher.update(chunk)
    return hasher.hexdigest().lower()


def _choose_final_path(target_dir: Path, asset_name: str, actual_hex: str) -> Path:
    candidate = target_dir / asset_name
    if not candidate.exists():
        return candidate
    if candidate.is_file():
        try:
            if _sha256_file(candidate) == actual_hex:
                return candidate
        except OSError:
            pass
    stem = Path(asset_name).stem
    suffix = Path(asset_name).suffix
    index = 1
    while True:
        alternate = target_dir / f"{stem} ({index}){suffix}"
        if not alternate.exists():
            return alternate
        index += 1


class UpdateAssetInfo(BaseModel):
    name: str
    size_bytes: int | None = None
    download_url: str
    sha256_url: str | None = None


class UpdateCheckResult(BaseModel):
    status: Literal[
        "update_available",
        "up_to_date",
        "no_releases",
        "offline",
        "rate_limited",
        "error",
    ]
    current_version: str
    latest_version: str | None = None
    update_available: bool = False
    release_name: str | None = None
    release_url: str | None = None
    published_at: str | None = None
    release_notes: str = ""
    platform_os: str = ""
    platform_arch: str = ""
    install_kind: Literal["desktop", "source"] = "source"
    recommended_asset: UpdateAssetInfo | None = None
    checked_at: str = ""
    error: str | None = None


class UpdateDownloadJob(BaseModel):
    job_id: str
    version: str
    asset_name: str
    status: Literal["queued", "downloading", "verifying", "done", "error"]
    bytes_downloaded: int = 0
    bytes_total: int = 0
    progress_pct: float = 0.0
    saved_path: str | None = None
    sha256_actual: str | None = None
    sha256_expected: str | None = None
    sha256_verified: bool = False
    error: str | None = None


class UpdateManager:
    def __init__(
        self,
        current_version: str | None = None,
        repo: str | None = None,
        transport: httpx.BaseTransport | None = None,
        download_dir: Path | None = None,
        platform_override: tuple[str, str] | None = None,
        opener: Callable[[Path, bool], None] | None = None,
        cache_ttl_s: float = 600.0,
    ) -> None:
        if current_version is None:
            from typolith import __version__

            current_version = __version__
        self._current_version = current_version
        if isinstance(repo, str) and repo.strip():
            self._repo = repo.strip()
        else:
            self._repo = _repo_from_env()
        self._transport = transport
        self._download_dir = download_dir
        self._platform_override = platform_override
        self._opener = opener
        self._cache_ttl_s = cache_ttl_s
        self._lock = threading.Lock()
        self._jobs: dict[str, UpdateDownloadJob] = {}
        self._last_check: UpdateCheckResult | None = None
        self._last_checked_mono: float | None = None
        self._last_assets: dict[str, UpdateAssetInfo] = {}

    def _remember(
        self, result: UpdateCheckResult, assets: dict[str, UpdateAssetInfo]
    ) -> UpdateCheckResult:
        with self._lock:
            self._last_check = result
            self._last_checked_mono = time.monotonic()
            self._last_assets = assets
        return result.model_copy(deep=True)

    def check_updates(self, force: bool = False) -> UpdateCheckResult:
        os_name, arch = self._platform_override or detect_platform()
        install_kind = "desktop" if is_frozen_desktop() else "source"
        checked_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

        def build(status: str, **extra: Any) -> UpdateCheckResult:
            return UpdateCheckResult(
                status=status,
                current_version=self._current_version,
                platform_os=os_name,
                platform_arch=arch,
                install_kind=install_kind,
                checked_at=checked_at,
                **extra,
            )

        if os.environ.get("TYPOLITH_OFFLINE", "").strip().lower() in {"1", "true", "yes"}:
            return build("offline")
        if not force:
            with self._lock:
                if (
                    self._last_check is not None
                    and self._last_checked_mono is not None
                    and (time.monotonic() - self._last_checked_mono) < self._cache_ttl_s
                ):
                    return self._last_check.model_copy(deep=True)

        releases_fallback = f"https://github.com/{self._repo}/releases"
        url = f"https://api.github.com/repos/{self._repo}/releases/latest"
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": f"Typolith/{self._current_version}",
        }
        timeout = httpx.Timeout(connect=10.0, read=15.0, write=10.0, pool=10.0)
        client_kwargs: dict[str, Any] = {
            "headers": headers,
            "follow_redirects": True,
            "timeout": timeout,
        }
        if self._transport is not None:
            client_kwargs["transport"] = self._transport
        try:
            with httpx.Client(**client_kwargs) as client:
                resp = client.get(url)
        except (httpx.HTTPError, ValueError, OSError) as exc:
            return self._remember(build("error", error=str(exc)), {})

        if resp.status_code == 404:
            return self._remember(
                build("no_releases", release_url=releases_fallback), {}
            )
        if resp.status_code in (403, 429):
            return self._remember(
                build(
                    "rate_limited",
                    release_url=releases_fallback,
                    error=f"GitHub API HTTP {resp.status_code}",
                ),
                {},
            )
        if not (200 <= resp.status_code < 300):
            return self._remember(
                build("error", error=f"GitHub API HTTP {resp.status_code}"), {}
            )
        try:
            data = resp.json()
        except ValueError as exc:
            return self._remember(build("error", error=str(exc)), {})
        if not isinstance(data, dict):
            return self._remember(build("error", error="Invalid release payload"), {})

        tag = data.get("tag_name")
        latest_version = (
            str(tag).strip() if isinstance(tag, str) and tag.strip() else None
        )
        raw_name = data.get("name")
        release_name = (
            raw_name if isinstance(raw_name, str) and raw_name.strip() else None
        )
        raw_html = data.get("html_url")
        if isinstance(raw_html, str) and raw_html.startswith("https://github.com/"):
            release_url = raw_html
        else:
            release_url = releases_fallback
        raw_published = data.get("published_at")
        published_at = raw_published if isinstance(raw_published, str) else None
        raw_body = data.get("body")
        release_notes = (raw_body if isinstance(raw_body, str) else "")[:4000]
        raw_assets = data.get("assets")
        assets_list = raw_assets if isinstance(raw_assets, list) else []

        assets_map: dict[str, UpdateAssetInfo] = {}
        for entry in assets_list:
            if not isinstance(entry, dict):
                continue
            name = entry.get("name")
            download = entry.get("browser_download_url")
            if not isinstance(name, str) or not isinstance(download, str):
                continue
            low = name.lower()
            if low.startswith(".") or low.endswith(_IGNORED_SUFFIXES):
                continue
            try:
                safe_name = validate_safe_asset_name(name)
                safe_url = validate_github_url(download)
            except ValueError:
                continue
            sha_url: str | None = None
            checksum = find_checksum_asset(assets_list, safe_name)
            if checksum is not None:
                try:
                    sha_url = validate_github_url(
                        str(checksum.get("browser_download_url", ""))
                    )
                except ValueError:
                    sha_url = None
            size = entry.get("size")
            size_bytes = (
                int(size)
                if isinstance(size, (int, float)) and not isinstance(size, bool)
                else None
            )
            assets_map[safe_name] = UpdateAssetInfo(
                name=safe_name,
                size_bytes=size_bytes,
                download_url=safe_url,
                sha256_url=sha_url,
            )

        selected = select_release_asset(assets_list, os_name, arch)
        recommended: UpdateAssetInfo | None = None
        if selected is not None:
            selected_name = selected.get("name")
            if isinstance(selected_name, str):
                recommended = assets_map.get(selected_name.strip())

        update_available = bool(
            latest_version
            and is_newer_version(latest_version, self._current_version)
        )
        result = build(
            "update_available" if update_available else "up_to_date",
            latest_version=latest_version,
            update_available=update_available,
            release_name=release_name,
            release_url=release_url,
            published_at=published_at,
            release_notes=release_notes,
            recommended_asset=recommended,
        )
        return self._remember(result, assets_map)

    def start_download(self, asset_name: str | None = None) -> UpdateDownloadJob:
        if self._last_check is None or not self._last_assets:
            self.check_updates(force=False)
        if asset_name is not None:
            asset = self._last_assets.get(asset_name)
            if asset is None:
                raise ValueError(f"Release asset {asset_name!r} is not available")
        else:
            asset = (
                self._last_check.recommended_asset
                if self._last_check is not None
                else None
            )
            if asset is None:
                raise ValueError("No installer asset available for this platform")
        validate_safe_asset_name(asset.name)
        validate_github_url(asset.download_url)
        version = (
            self._last_check.latest_version
            if self._last_check is not None and self._last_check.latest_version
            else self._current_version
        )
        with self._lock:
            for existing in self._jobs.values():
                if existing.asset_name == asset.name and existing.status in {
                    "queued",
                    "downloading",
                    "verifying",
                }:
                    return existing.model_copy(deep=True)
            job = UpdateDownloadJob(
                job_id=uuid.uuid4().hex[:12],
                version=version,
                asset_name=asset.name,
                status="queued",
                bytes_total=asset.size_bytes or 0,
            )
            self._jobs[job.job_id] = job
        thread = threading.Thread(
            target=self._download_worker, args=(job.job_id, asset), daemon=True
        )
        thread.start()
        return job.model_copy(deep=True)

    def _update_job(self, job_id: str, **changes: Any) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            self._jobs[job_id] = job.model_copy(update=changes)

    def _fetch_expected_sha256(
        self, asset: UpdateAssetInfo, timeout: httpx.Timeout
    ) -> str | None:
        if not asset.sha256_url:
            return None
        try:
            validate_github_url(asset.sha256_url)
            client_kwargs: dict[str, Any] = {
                "follow_redirects": True,
                "timeout": timeout,
            }
            if self._transport is not None:
                client_kwargs["transport"] = self._transport
            with httpx.Client(**client_kwargs) as client:
                resp = client.get(asset.sha256_url)
                resp.raise_for_status()
                validate_github_url(str(resp.url))
                text = resp.text
        except (httpx.HTTPError, ValueError, OSError):
            return None
        return parse_sha256_for_filename(text, asset.name)

    def _download_worker(self, job_id: str, asset: UpdateAssetInfo) -> None:
        target_dir = self._download_dir or default_updates_dir()
        part_path: Path | None = None
        hasher = hashlib.sha256()
        bytes_downloaded = 0
        total = asset.size_bytes or 0
        verified = False
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            part_path = target_dir / f".{asset.name}.{job_id}.part"
            timeout = httpx.Timeout(connect=15.0, read=60.0, write=15.0, pool=15.0)
            client_kwargs: dict[str, Any] = {
                "follow_redirects": True,
                "timeout": timeout,
                "headers": {"User-Agent": f"Typolith/{self._current_version}"},
            }
            if self._transport is not None:
                client_kwargs["transport"] = self._transport
            with httpx.Client(**client_kwargs) as client:
                with client.stream("GET", asset.download_url) as resp:
                    resp.raise_for_status()
                    validate_github_url(str(resp.url))
                    content_length = resp.headers.get("Content-Length")
                    if content_length and content_length.isdigit():
                        parsed_total = int(content_length)
                        if parsed_total > total:
                            total = parsed_total
                    self._update_job(job_id, status="downloading", bytes_total=total)
                    with open(part_path, "wb") as handle:
                        for chunk in resp.iter_bytes(_CHUNK_BYTES):
                            if not chunk:
                                continue
                            handle.write(chunk)
                            hasher.update(chunk)
                            bytes_downloaded += len(chunk)
                            pct = (
                                bytes_downloaded / total * 100.0 if total else 0.0
                            )
                            self._update_job(
                                job_id,
                                status="downloading",
                                bytes_downloaded=bytes_downloaded,
                                bytes_total=total,
                                progress_pct=min(pct, 100.0),
                            )
            final_total = total or bytes_downloaded
            actual_hex = hasher.hexdigest().lower()
            self._update_job(
                job_id,
                status="verifying",
                bytes_downloaded=bytes_downloaded,
                bytes_total=final_total,
                progress_pct=100.0,
            )
            expected_hex = self._fetch_expected_sha256(asset, timeout)
            if expected_hex is not None:
                self._update_job(job_id, sha256_expected=expected_hex)
                if actual_hex != expected_hex:
                    part_path.unlink(missing_ok=True)
                    self._update_job(
                        job_id,
                        status="error",
                        sha256_actual=actual_hex,
                        sha256_expected=expected_hex,
                        sha256_verified=False,
                        error=f"SHA-256 mismatch for {asset.name}",
                    )
                    return
                verified = True
            final_path = _choose_final_path(target_dir, asset.name, actual_hex)
            os.replace(part_path, final_path)
            self._update_job(
                job_id,
                status="done",
                saved_path=str(final_path),
                bytes_downloaded=bytes_downloaded,
                bytes_total=final_total,
                progress_pct=100.0,
                sha256_actual=actual_hex,
                sha256_expected=expected_hex,
                sha256_verified=verified,
            )
        except Exception as exc:
            if part_path is not None:
                try:
                    part_path.unlink(missing_ok=True)
                except OSError:
                    pass
            self._update_job(job_id, status="error", error=str(exc))

    def get_job(self, job_id: str) -> UpdateDownloadJob | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.model_copy(deep=True) if job is not None else None

    def open_downloaded(self, job_id: str, reveal: bool = False) -> dict[str, str]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(f"Unknown update job {job_id!r}")
            saved_path = job.saved_path
            status = job.status
        if status != "done" or not saved_path:
            raise ValueError("Update download is not completed yet")
        path = Path(saved_path)
        if not path.is_file():
            raise FileNotFoundError(f"Downloaded file not found: {path}")
        if self._opener is not None:
            self._opener(path, reveal)
        elif sys.platform == "darwin":
            command = (
                ["open", "-R", str(path)] if reveal else ["open", str(path)]
            )
            subprocess.Popen(command)
        elif sys.platform == "win32":
            if reveal:
                subprocess.Popen(["explorer", f"/select,{path}"])
            else:
                os.startfile(str(path))
        else:
            target = path.parent if reveal else path
            subprocess.Popen(["xdg-open", str(target)])
        return {
            "status": "ok",
            "path": str(path),
            "action": "reveal" if reveal else "open",
        }
