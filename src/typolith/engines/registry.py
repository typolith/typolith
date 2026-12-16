"""Model registry loader, validation helpers, and thread-safe model installer."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, Field

from typolith.engines.optical import OnnxModelMeta

ALLOWED_MODEL_SUFFIXES = (".onnx", ".safetensors", ".mlmodel")
SIDECAR_SUFFIX = ".typolith-model.json"
CHARLM_SUFFIX = ".charlm.json.gz"
CHARLM_BIN_SUFFIX = ".charlm.bin"
LEXICON_SUFFIX = ".lexicon.tsv.gz"
CONFORMAL_GATE_SUFFIX = ".gate.json"
PACK_SUFFIX = ".typolith-pack"
_LOCALHOST_HOSTS = {"127.0.0.1", "localhost", "::1"}
_AUXILIARY_ONNX_SUFFIXES = (
    ".int8.onnx",
    ".student.onnx",
    ".student_bigru.onnx",
    ".skeptic.onnx",
    ".skeptic_conv.onnx",
    ".aed.onnx",
)
_CHUNK_BYTES = 65536
DEFAULT_REGISTRY_URL = "https://raw.githubusercontent.com/typolith/typolith/main/src/typolith/assets/registry.json"
ALLOWED_REGISTRY_HOSTS = frozenset({"raw.githubusercontent.com", "github.com", "huggingface.co", "hf.co"})
REGISTRY_CACHE_FILENAME = ".registry_cache.json"
REGISTRY_RECEIPTS_FILENAME = ".registry_installed.json"


class RegistryFileSpec(BaseModel):
    """Single downloadable artifact belonging to a registry model entry."""

    filename: str
    mirrors: list[str] = Field(default_factory=list)
    sha256: str = ""
    size_bytes: int | None = None


class RegistryMetrics(BaseModel):
    """Optional accuracy and speed badges displayed on showcase cards."""

    cer_label: str | None = None
    cer_label_ru: str | None = None
    speed_label: str | None = None
    speed_label_ru: str | None = None


class RegistryModelEntry(BaseModel):
    """Catalog entry describing a local or downloadable OCR model."""

    id: str
    title: str
    title_ru: str | None = None
    tagline: str | None = None
    tagline_ru: str | None = None
    description: str | None = None
    description_ru: str | None = None
    script_profile: str
    format: str = "onnx"
    status: Literal["available", "coming_soon"] = "available"
    recommended: bool = False
    raise_top_px: int = 52
    size_mb: float | None = None
    license: str | None = None
    source_url: str | None = None
    source_repo: str | None = None
    weights_url: str | None = None
    onnx_export_supported: bool | None = None
    local_filename: str | None = None
    files: list[RegistryFileSpec] = Field(default_factory=list)
    metrics: RegistryMetrics | None = None
    notes: str | None = None
    notes_ru: str | None = None
    installed: bool = False
    installed_path: str | None = None
    installed_scope: Literal["shared", "project"] | None = None
    downloadable: bool = False
    version: str | None = None
    legacy_filenames: list[str] = Field(default_factory=list)
    installed_version: str | None = None
    update_available: bool = False


class ModelRegistry(BaseModel):
    """Loaded and enriched model showcase registry."""

    version: str = "2"
    models: list[RegistryModelEntry] = Field(default_factory=list)


class CatalogRefreshResult(BaseModel):
    """Outcome of a model registry refresh attempt."""

    registry: ModelRegistry
    source: Literal["remote", "cache", "bundled", "local", "offline"]
    checked_at: str | None = None
    cached: bool = False
    error: str | None = None


class InstallJobState(BaseModel):
    """Live progress state for a model download & installation job."""

    job_id: str
    model_id: str
    scope: Literal["shared", "project"]
    status: Literal["queued", "downloading", "verifying", "installed", "error"]
    progress: float = 0.0
    bytes_downloaded: int = 0
    bytes_total: int = 0
    current_file: str | None = None
    files_completed: int = 0
    files_total: int = 0
    active_mirror: str | None = None
    installed_path: str | None = None
    saved_files: list[str] = Field(default_factory=list)
    error: str | None = None


def validate_safe_filename(name: str) -> str:
    """Validate that a registry filename is a single safe basename with an allowed suffix."""
    if not name or "/" in name or "\\" in name or name in {".", ".."} or name.startswith("."):
        raise ValueError(f"Unsafe model filename: {name!r}")
    low = name.lower()
    if not (
        low.endswith(ALLOWED_MODEL_SUFFIXES)
        or low.endswith(SIDECAR_SUFFIX)
        or low.endswith(CHARLM_SUFFIX)
        or low.endswith(CHARLM_BIN_SUFFIX)
        or low.endswith(LEXICON_SUFFIX)
        or low.endswith(CONFORMAL_GATE_SUFFIX)
        or low.endswith(PACK_SUFFIX)
    ):
        raise ValueError(f"Unsupported model file extension: {name!r}")
    return name


def validate_download_url(url: str) -> str:
    """Allow https:// URLs or http:// URLs restricted strictly to loopback addresses."""
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if scheme == "https" and parsed.netloc:
        return url
    if scheme == "http" and host in _LOCALHOST_HOSTS:
        return url
    raise ValueError(f"Unsupported or insecure download URL: {url!r}")


def validate_registry_url(url: str) -> str:
    """Allow https:// URLs on approved registry hosts or http:// loopback URLs."""
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if scheme == "https" and host in ALLOWED_REGISTRY_HOSTS:
        return url
    if scheme == "http" and host in _LOCALHOST_HOSTS:
        return url
    raise ValueError(f"Unsupported or insecure registry URL: {url!r}")


def remote_registry_url() -> str:
    """Return the configured or default registry URL after validation."""
    override = os.environ.get("TYPOLITH_REGISTRY_URL", "").strip()
    if not override:
        return DEFAULT_REGISTRY_URL
    return validate_registry_url(override)


def resolve_entry_files(entry: RegistryModelEntry) -> list[RegistryFileSpec]:
    """Return explicit file specs or synthesize one from legacy weights_url."""
    if entry.files:
        return list(entry.files)
    if entry.weights_url:
        basename = Path(urlparse(entry.weights_url).path).name
        if basename:
            return [RegistryFileSpec(filename=basename, mirrors=[entry.weights_url])]
    return []


def _current_app_version() -> str:
    """Return the installed typolith package version string."""
    try:
        import typolith

        return str(getattr(typolith, "__version__", ""))
    except Exception:
        return ""


def _utc_now() -> str:
    """Return the current UTC timestamp in ISO-8601 Z format."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _read_json_dict(path: Path) -> dict:
    """Read a JSON object from disk, returning {} when missing or unreadable."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_atomic_json(path: Path, data: dict) -> None:
    """Write JSON to path via a temporary file and atomic os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            json.dump(data, fp, ensure_ascii=False)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _read_receipts(models_dir: Path) -> dict[str, dict]:
    """Read install receipts keyed by model id from a models directory."""
    data = _read_json_dict(models_dir / REGISTRY_RECEIPTS_FILENAME)
    return {k: v for k, v in data.items() if isinstance(v, dict)}


def _file_sha256(path: str) -> str:
    """Return the lowercase SHA-256 hex digest of a file, or an empty string on error."""
    hasher = hashlib.sha256()
    try:
        with open(path, "rb") as fp:
            for chunk in iter(lambda: fp.read(_CHUNK_BYTES), b""):
                hasher.update(chunk)
    except OSError:
        return ""
    return hasher.hexdigest()


def _load_raw_registry(
    proj_models_dir: Path,
    repo_models_dir: Path,
    fallback_bundled: bool,
) -> ModelRegistry | None:
    """Resolve the highest-priority registry source (local, cache, bundled)."""
    for path in (proj_models_dir / "registry.json", repo_models_dir / "registry.json"):
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            try:
                return ModelRegistry.model_validate(data)
            except ValueError:
                return ModelRegistry(version="2", models=[])

    cache_path = repo_models_dir / REGISTRY_CACHE_FILENAME
    if cache_path.is_file():
        cache_data = _read_json_dict(cache_path)
        app_version = cache_data.get("app_version")
        stale = (
            isinstance(app_version, str)
            and app_version != ""
            and app_version != _current_app_version()
        )
        inner = cache_data.get("registry")
        if not stale and isinstance(inner, dict):
            try:
                return ModelRegistry.model_validate(inner)
            except ValueError:
                pass

    if fallback_bundled:
        bundled = Path(__file__).resolve().parent.parent / "assets" / "registry.json"
        if bundled.is_file():
            try:
                return ModelRegistry.model_validate(json.loads(bundled.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError, ValueError):
                return None
    return None


def _resolve_receipt(
    model_id: str,
    matched_path: str | None,
    proj_models_dir: Path,
    repo_models_dir: Path,
    proj_receipts: dict[str, dict],
    repo_receipts: dict[str, dict],
    merged_receipts: dict[str, dict],
) -> dict | None:
    """Pick the receipt matching the matched model's directory, else the merged fallback."""
    if matched_path:
        try:
            parent = Path(matched_path).resolve().parent
        except OSError:
            parent = Path(matched_path).parent
        if parent == proj_models_dir.resolve() and model_id in proj_receipts:
            return proj_receipts[model_id]
        if parent == repo_models_dir.resolve() and model_id in repo_receipts:
            return repo_receipts[model_id]
    return merged_receipts.get(model_id)


def _pack_record(
    entry: RegistryModelEntry,
    matched_path: str | None,
    proj_models_dir: Path,
    repo_models_dir: Path,
) -> dict | None:
    """Look up a packs/<pack_id>/installed.json record as version fallback info."""
    bases: list[Path] = []
    if matched_path:
        bases.append(Path(matched_path).parent)
    bases.extend([proj_models_dir, repo_models_dir])
    pack_ids = {entry.id, entry.id.replace("-", "_")}
    for base in bases:
        packs = base / "packs"
        for pack_id in pack_ids:
            record_path = packs / pack_id / "installed.json"
            if record_path.is_file():
                data = _read_json_dict(record_path)
                if data:
                    return data
    return None


def _entry_has_update(
    entry: RegistryModelEntry,
    files: list[RegistryFileSpec],
    matched_path: str | None,
    matched_legacy: bool,
    receipt: dict | None,
    pack_record: dict | None,
) -> bool:
    """Decide whether an installed entry should be flagged as update_available."""
    if matched_legacy:
        return True
    if receipt is not None:
        receipt_hashes = receipt.get("files_sha256")
        if not isinstance(receipt_hashes, dict):
            receipt_hashes = {}
        for spec in files:
            expected = (spec.sha256 or "").strip().lower()
            if not expected:
                continue
            actual = str(receipt_hashes.get(spec.filename, "")).lower()
            if actual != expected:
                return True
        receipt_version = receipt.get("version")
        if (
            isinstance(entry.version, str)
            and entry.version
            and isinstance(receipt_version, str)
            and receipt_version
            and entry.version != receipt_version
        ):
            return True
        return False
    if entry.format != "typolith-pack" and matched_path:
        name = Path(matched_path).name.lower()
        for spec in files:
            expected = (spec.sha256 or "").strip().lower()
            if not expected:
                continue
            if spec.filename.lower() == name:
                if _file_sha256(matched_path) != expected:
                    return True
                break
    pack_version = pack_record.get("version") if pack_record else None
    if (
        isinstance(entry.version, str)
        and entry.version
        and isinstance(pack_version, str)
        and pack_version
        and entry.version != pack_version
    ):
        return True
    return False


def _enrich_registry_entries(
    registry: ModelRegistry,
    proj_models_dir: Path,
    repo_models_dir: Path,
    local_models: list[str],
) -> None:
    """Enrich registry entries in place with install, receipt, and update state."""
    proj_receipts = _read_receipts(proj_models_dir)
    repo_receipts = _read_receipts(repo_models_dir)
    merged_receipts = {**repo_receipts, **proj_receipts}

    local_by_name: dict[str, str] = {}
    local_set: set[str] = set(local_models)
    for p in local_models:
        local_by_name.setdefault(Path(p).name.lower(), p)

    for entry in registry.models:
        files = resolve_entry_files(entry)
        primary_candidates: list[str] = []
        if entry.local_filename:
            primary_candidates.append(entry.local_filename)
        for spec in files:
            if spec.filename.lower().endswith(ALLOWED_MODEL_SUFFIXES):
                primary_candidates.append(spec.filename)

        matched_path: str | None = None
        matched_legacy = False
        for cname in primary_candidates:
            hit = local_by_name.get(cname.lower())
            if hit is not None:
                matched_path = hit
                break
        if matched_path is None:
            for cname in entry.legacy_filenames:
                hit = local_by_name.get(cname.lower())
                if hit is not None:
                    matched_path = hit
                    matched_legacy = True
                    break
        if matched_path is None:
            receipt_hint = merged_receipts.get(entry.id)
            if receipt_hint:
                hint_path = receipt_hint.get("installed_path")
                if isinstance(hint_path, str) and hint_path:
                    if hint_path in local_set:
                        matched_path = hint_path
                        matched_legacy = True
                    else:
                        hit = local_by_name.get(Path(hint_path).name.lower())
                        if hit is not None and hit in local_set:
                            matched_path = hit
                            matched_legacy = True

        entry.downloadable = (
            entry.status == "available"
            and bool(files)
            and all(bool(f.mirrors) for f in files)
        )
        entry.installed = matched_path is not None
        entry.installed_path = matched_path
        installed_scope: Literal["shared", "project"] | None = None
        if matched_path:
            try:
                m_parent = Path(matched_path).resolve().parent
                if m_parent == proj_models_dir.resolve():
                    installed_scope = "project"
                elif m_parent == repo_models_dir.resolve():
                    installed_scope = "shared"
            except OSError:
                pass
        entry.installed_scope = installed_scope

        receipt = _resolve_receipt(
            entry.id,
            matched_path,
            proj_models_dir,
            repo_models_dir,
            proj_receipts,
            repo_receipts,
            merged_receipts,
        )
        pack_record = _pack_record(entry, matched_path, proj_models_dir, repo_models_dir)

        installed_version: str | None = None
        if entry.installed:
            if receipt and receipt.get("version"):
                installed_version = str(receipt.get("version"))
            elif pack_record and pack_record.get("version"):
                installed_version = str(pack_record.get("version"))
        entry.installed_version = installed_version

        entry.update_available = (
            entry.installed
            and entry.downloadable
            and entry.status == "available"
            and _entry_has_update(entry, files, matched_path, matched_legacy, receipt, pack_record)
        )


def load_model_registry(
    proj_models_dir: Path,
    repo_models_dir: Path,
    local_models: list[str],
    *,
    fallback_bundled: bool = True,
) -> ModelRegistry:
    """Load registry.json from project, repo, or bundled assets and enrich with local install state."""
    registry = _load_raw_registry(proj_models_dir, repo_models_dir, fallback_bundled)
    if registry is None:
        return ModelRegistry(version="2", models=[])
    _enrich_registry_entries(registry, proj_models_dir, repo_models_dir, local_models)
    return registry


def _detect_local_source(proj_models_dir: Path, repo_models_dir: Path) -> str:
    """Return the local registry source that load_model_registry would prefer."""
    for path in (proj_models_dir / "registry.json", repo_models_dir / "registry.json"):
        if path.is_file():
            return "local"
    if (repo_models_dir / REGISTRY_CACHE_FILENAME).is_file():
        return "cache"
    return "bundled"


def refresh_model_registry(
    proj_models_dir: Path,
    repo_models_dir: Path,
    local_models: list[str],
    *,
    transport: httpx.BaseTransport | None = None,
    registry_url: str | None = None,
    fallback_bundled: bool = True,
) -> CatalogRefreshResult:
    """Fetch the remote model registry, update the cache, and enrich with local install state."""
    checked_at = _utc_now()
    cache_path = repo_models_dir / REGISTRY_CACHE_FILENAME
    cache_exists = cache_path.is_file()
    local_source = _detect_local_source(proj_models_dir, repo_models_dir)

    if os.environ.get("TYPOLITH_OFFLINE", "").strip().lower() in {"1", "true", "yes"}:
        return CatalogRefreshResult(
            registry=load_model_registry(
                proj_models_dir,
                repo_models_dir,
                local_models,
                fallback_bundled=fallback_bundled,
            ),
            source="offline",
            checked_at=checked_at,
            cached=cache_exists,
            error=None,
        )

    try:
        url = (
            validate_registry_url(registry_url)
            if registry_url is not None
            else remote_registry_url()
        )
        timeout = httpx.Timeout(connect=15.0, read=60.0, write=15.0, pool=15.0)
        client_kwargs: dict[str, object] = {"follow_redirects": True, "timeout": timeout}
        if transport is not None:
            client_kwargs["transport"] = transport
        with httpx.Client(**client_kwargs) as client:  # type: ignore[arg-type]
            response = client.get(url)
            response.raise_for_status()
            raw_data = response.json()
        if not isinstance(raw_data, dict):
            raise ValueError("Registry payload is not a JSON object")
        registry = ModelRegistry.model_validate(raw_data)
    except (ValueError, httpx.HTTPError) as exc:
        return CatalogRefreshResult(
            registry=load_model_registry(
                proj_models_dir,
                repo_models_dir,
                local_models,
                fallback_bundled=fallback_bundled,
            ),
            source=local_source,  # type: ignore[arg-type]
            checked_at=checked_at,
            cached=cache_exists,
            error=str(exc),
        )

    try:
        _write_atomic_json(
            cache_path,
            {
                "app_version": _current_app_version(),
                "fetched_at": checked_at,
                "source_url": url,
                "registry": raw_data,
            },
        )
    except OSError:
        pass

    _enrich_registry_entries(registry, proj_models_dir, repo_models_dir, local_models)
    return CatalogRefreshResult(
        registry=registry,
        source="remote",
        checked_at=checked_at,
        cached=True,
        error=None,
    )


class ModelInstaller:
    """Background streaming installer with mirror fallback, SHA-256 check, and atomic swap."""

    def __init__(self, transport: httpx.BaseTransport | None = None) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, InstallJobState] = {}
        self._transport = transport

    def get_job(self, job_id: str) -> InstallJobState | None:
        """Return a thread-safe snapshot of an install job if it exists."""
        with self._lock:
            job = self._jobs.get(job_id)
            return job.model_copy(deep=True) if job is not None else None

    def _update_job(self, job_id: str, **changes: object) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            for key, value in changes.items():
                setattr(job, key, value)

    def _record_install_receipt(
        self,
        target_dir: Path,
        entry: RegistryModelEntry,
        files: list[RegistryFileSpec],
        digests: dict[str, str],
        installed_path: str | None,
    ) -> None:
        """Atomically record install metadata for an entry in <target_dir>/.registry_installed.json."""
        receipt_path = target_dir / REGISTRY_RECEIPTS_FILENAME
        existing = _read_json_dict(receipt_path)
        existing[entry.id] = {
            "model_id": entry.id,
            "version": entry.version,
            "files_sha256": {
                spec.filename: digests.get(spec.filename, "").lower() for spec in files
            },
            "installed_path": installed_path,
            "updated_at": _utc_now(),
        }
        try:
            _write_atomic_json(receipt_path, existing)
        except OSError:
            pass

    def start_install(
        self,
        entry: RegistryModelEntry,
        target_dir: Path,
        scope: Literal["shared", "project"],
    ) -> InstallJobState:
        """Validate entry & mirrors, then launch a background download/install thread."""
        if entry.status == "coming_soon":
            raise ValueError("Model is not yet available for download")

        files = resolve_entry_files(entry)
        if not files:
            raise ValueError("Model has no downloadable files configured")

        validated_names: set[str] = set()
        for spec in files:
            safe = validate_safe_filename(spec.filename)
            if not spec.mirrors:
                raise ValueError(f"No download mirrors configured for {safe!r}")
            for url in spec.mirrors:
                validate_download_url(url)
            validated_names.add(safe.lower())

        for spec in files:
            if spec.filename.lower().endswith(".onnx"):
                stem = Path(spec.filename).stem
                cand1 = f"{stem}{SIDECAR_SUFFIX}"
                cand2 = f"{spec.filename}{SIDECAR_SUFFIX}"
                has_sidecar = (
                    cand1.lower() in validated_names
                    or cand2.lower() in validated_names
                    or (target_dir / cand1).is_file()
                    or (target_dir / cand2).is_file()
                )
                if not has_sidecar:
                    raise ValueError(
                        f"ONNX model {spec.filename!r} requires sidecar {cand1!r}"
                    )

        with self._lock:
            for existing in self._jobs.values():
                if (
                    existing.model_id == entry.id
                    and existing.scope == scope
                    and existing.status in {"queued", "downloading", "verifying"}
                ):
                    return existing.model_copy(deep=True)

            job = InstallJobState(
                job_id=uuid.uuid4().hex[:12],
                model_id=entry.id,
                scope=scope,
                status="queued",
                files_total=len(files),
                bytes_total=sum(spec.size_bytes or 0 for spec in files),
            )
            self._jobs[job.job_id] = job
            snapshot = job.model_copy(deep=True)

        thread = threading.Thread(
            target=self._download_worker,
            args=(snapshot.job_id, entry, files, target_dir),
            daemon=True,
        )
        thread.start()
        return snapshot

    def _download_worker(
        self,
        job_id: str,
        entry: RegistryModelEntry,
        files: list[RegistryFileSpec],
        target_dir: Path,
    ) -> None:
        stage_dir: Path | None = None
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            stage_dir = Path(tempfile.mkdtemp(prefix=f".install_{entry.id}_", dir=target_dir))

            known_totals: dict[int, int] = {
                idx: (spec.size_bytes or 0) for idx, spec in enumerate(files)
            }
            completed_bytes = 0
            digests: dict[str, str] = {}

            timeout = httpx.Timeout(connect=15.0, read=60.0, write=15.0, pool=15.0)
            client_kwargs: dict[str, object] = {"follow_redirects": True, "timeout": timeout}
            if self._transport is not None:
                client_kwargs["transport"] = self._transport
            with httpx.Client(**client_kwargs) as client:  # type: ignore[arg-type]
                for idx, spec in enumerate(files):
                    dest = stage_dir / spec.filename
                    errors: list[str] = []
                    file_written = 0
                    succeeded = False

                    for url in spec.mirrors:
                        mirror_label = urlparse(url).netloc or url
                        self._update_job(
                            job_id,
                            status="downloading",
                            current_file=spec.filename,
                            active_mirror=mirror_label,
                        )
                        try:
                            hasher = hashlib.sha256()
                            file_written = 0
                            with client.stream("GET", url) as resp:
                                resp.raise_for_status()
                                cl = resp.headers.get("Content-Length")
                                if cl is not None and cl.isdigit():
                                    known_totals[idx] = max(known_totals.get(idx, 0), int(cl))
                                with dest.open("wb") as fp:
                                    for chunk in resp.iter_bytes(chunk_size=_CHUNK_BYTES):
                                        if not chunk:
                                            continue
                                        fp.write(chunk)
                                        hasher.update(chunk)
                                        file_written += len(chunk)
                                        total_now = sum(known_totals.values())
                                        downloaded_now = completed_bytes + file_written
                                        if total_now > 0:
                                            prog = min(0.95, downloaded_now / total_now)
                                        else:
                                            prog = min(0.95, (idx + 0.5) / len(files))
                                        self._update_job(
                                            job_id,
                                            bytes_downloaded=downloaded_now,
                                            bytes_total=total_now,
                                            progress=prog,
                                        )
                            digests[spec.filename] = hasher.hexdigest()
                            succeeded = True
                            break
                        except (httpx.HTTPError, OSError) as exc:
                            if dest.exists():
                                dest.unlink(missing_ok=True)
                            errors.append(f"{mirror_label}: {exc}")

                    if not succeeded:
                        raise RuntimeError(
                            f"Failed to download {spec.filename}: {'; '.join(errors)}"
                        )

                    completed_bytes += file_written
                    if known_totals.get(idx, 0) < file_written:
                        known_totals[idx] = file_written
                    self._update_job(
                        job_id,
                        files_completed=idx + 1,
                        bytes_downloaded=completed_bytes,
                        bytes_total=sum(known_totals.values()),
                    )

            self._update_job(job_id, status="verifying", progress=0.96, current_file=None)

            for spec in files:
                expected = spec.sha256.strip().lower()
                if expected:
                    actual = digests.get(spec.filename, "").lower()
                    if actual != expected:
                        raise ValueError(
                            f"SHA-256 mismatch for {spec.filename}: expected {expected}, got {actual}"
                        )
                if spec.filename.lower().endswith(SIDECAR_SUFFIX):
                    meta_text = (stage_dir / spec.filename).read_text(encoding="utf-8")
                    OnnxModelMeta.model_validate_json(meta_text)

            pack_files = [s.filename for s in files if s.filename.lower().endswith(PACK_SUFFIX)]
            other_files = [s.filename for s in files if not s.filename.lower().endswith(PACK_SUFFIX)]
            sidecars = [n for n in other_files if n.lower().endswith(SIDECAR_SUFFIX)]
            weights = [n for n in other_files if not n.lower().endswith(SIDECAR_SUFFIX)]

            for name in sidecars:
                os.replace(stage_dir / name, target_dir / name)

            installed_path: str | None = None
            for name in weights:
                dest_final = target_dir / name
                os.replace(stage_dir / name, dest_final)
                if installed_path is None and name.lower().endswith(ALLOWED_MODEL_SUFFIXES):
                    installed_path = str(dest_final.resolve())

            saved_names: set[str] = set(other_files)
            if pack_files:
                from typolith.storage.packs import install_pack

                packs_dir = target_dir / "packs"
                for name in pack_files:
                    pack_res = install_pack(
                        stage_dir / name,
                        models_dir=target_dir,
                        packs_dir=packs_dir,
                        overwrite=True,
                        prewarm_lm=False,
                    )
                    for mf in pack_res.get("model_files", []):
                        fname = Path(str(mf)).name
                        saved_names.add(fname)
                    if installed_path is None:
                        if entry.local_filename and (target_dir / entry.local_filename).is_file():
                            installed_path = str((target_dir / entry.local_filename).resolve())
                        else:
                            for mf in pack_res.get("model_files", []):
                                fname = Path(str(mf)).name
                                low = fname.lower()
                                if low.endswith(ALLOWED_MODEL_SUFFIXES) and not low.endswith(
                                    _AUXILIARY_ONNX_SUFFIXES
                                ):
                                    cand = target_dir / fname
                                    if cand.is_file():
                                        installed_path = str(cand.resolve())
                                        break

            self._record_install_receipt(target_dir, entry, files, digests, installed_path)
            self._update_job(
                job_id,
                status="installed",
                progress=1.0,
                current_file=None,
                installed_path=installed_path,
                saved_files=sorted(saved_names),
            )
        except Exception as exc:
            self._update_job(
                job_id,
                status="error",
                current_file=None,
                error=str(exc),
            )
        finally:
            if stage_dir is not None:
                shutil.rmtree(stage_dir, ignore_errors=True)
