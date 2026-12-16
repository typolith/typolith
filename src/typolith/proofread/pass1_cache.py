"""Per-page Pass-1 cache: one gzip-JSON file per page under ``models/pass1/``."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import tempfile
import zlib
from collections.abc import Mapping as MappingABC
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Mapping

if TYPE_CHECKING:  # pragma: no cover - typing only
    from typolith.project import TypolithProject


_CACHE_VERSION = 3
_LEGACY_FILENAME = "book.pass1_cache.json.gz"
_CACHE_FIELDS = (
    "cascade_pred",
    "tea_pred",
    "stu_pred",
    "skep_pred",
    "tea_mean_conf",
    "tea_min_char_conf",
    "conf",
    "status",
    "opt_score",
    "lm_score",
    "nbest_patches",
)
_SAFE_PAGE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}$")
_UNSAFE_CHARS_RE = re.compile(r"[^A-Za-z0-9_-]+")
_READ_ERRORS = (
    OSError,
    gzip.BadGzipFile,
    EOFError,
    zlib.error,
    UnicodeDecodeError,
    json.JSONDecodeError,
)


# ---------------------------------------------------------------------------
# paths & compaction
# ---------------------------------------------------------------------------


def _project_root(project: "TypolithProject") -> Path:
    return Path(project.root)


def pass1_cache_dir(project: "TypolithProject") -> Path:
    return _project_root(project) / "models" / "pass1"


def legacy_pass1_cache_path(project: "TypolithProject") -> Path:
    return _project_root(project) / "models" / _LEGACY_FILENAME


def _safe_page_filename(page_id: str) -> str:
    pid = str(page_id)
    if _SAFE_PAGE_ID_RE.match(pid) and ".." not in pid:
        return pid
    prefix = _UNSAFE_CHARS_RE.sub("_", pid).strip("_") or "page"
    digest = hashlib.sha1(pid.encode("utf-8")).hexdigest()[:10]
    return f"{prefix}__{digest}"


def pass1_page_cache_path(project: "TypolithProject", page_id: str) -> Path:
    return pass1_cache_dir(project) / f"{_safe_page_filename(page_id)}.json.gz"


def _compact_pass1_record(rec: Mapping[str, Any]) -> dict[str, Any]:
    return {key: rec[key] for key in _CACHE_FIELDS if key in rec and rec[key] is not None}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# corrupted-file quarantine & atomic IO
# ---------------------------------------------------------------------------


def _corrupt_path(path: Path) -> Path:
    candidate = path.with_name(path.name + ".corrupt")
    if not candidate.exists():
        return candidate
    index = 1
    while True:
        candidate = path.with_name(f"{path.name}.corrupt.{index}")
        if not candidate.exists():
            return candidate
        index += 1


def _quarantine(path: Path) -> None:
    try:
        if not path.exists():
            return
        os.replace(path, _corrupt_path(path))
    except OSError:
        pass


def _read_gz_json(path: Path) -> Any:
    with gzip.open(path, "rb") as fh:
        payload = fh.read()
    return json.loads(payload.decode("utf-8"))


def _atomic_write_gz(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(gzip.compress(data))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, str(path))
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# readers
# ---------------------------------------------------------------------------


def _extract_records(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    records = raw.get("records")
    if not isinstance(records, dict):
        return None
    return records


def _load_page_file(path: Path) -> tuple[str | None, dict[str, dict[str, Any]]]:
    try:
        raw = _read_gz_json(path)
    except _READ_ERRORS:
        _quarantine(path)
        return None, {}
    records = _extract_records(raw)
    if records is None:
        _quarantine(path)
        return None, {}
    page_id = raw.get("page_id")
    pid = page_id if isinstance(page_id, str) and page_id else None
    compact: dict[str, dict[str, Any]] = {}
    for line_id, rec in records.items():
        if isinstance(rec, MappingABC):
            compact[str(line_id)] = _compact_pass1_record(rec)
    return pid, compact


def _page_id_from_filename(path: Path) -> str:
    name = path.name
    if name.endswith(".json.gz"):
        return name[: -len(".json.gz")]
    return name


def _read_legacy_raw(project: "TypolithProject") -> dict[str, Any]:
    path = legacy_pass1_cache_path(project)
    if not path.exists():
        return {}
    try:
        raw = _read_gz_json(path)
    except _READ_ERRORS:
        _quarantine(path)
        return {}
    if not isinstance(raw, dict):
        _quarantine(path)
        return {}
    records = raw.get("records", raw)
    if not isinstance(records, dict):
        _quarantine(path)
        return {}
    return records


def _load_legacy_records(project: "TypolithProject") -> dict[str, dict[str, Any]]:
    compact: dict[str, dict[str, Any]] = {}
    for key, rec in _read_legacy_raw(project).items():
        if isinstance(rec, MappingABC):
            compact[str(key)] = _compact_pass1_record(rec)
    return compact


def _strip_legacy_page(project: "TypolithProject", page_id: str) -> int:
    """Migrate any remaining legacy single-file entries to per-page files once and remove legacy file."""
    path = legacy_pass1_cache_path(project)
    if not path.exists():
        return 0
    raw = _read_legacy_raw(project)
    if not raw:
        try:
            path.unlink()
        except OSError:
            pass
        return 0

    removed = 0
    by_page: dict[str, dict[str, dict[str, Any]]] = {}
    for key, rec in raw.items():
        key_s = str(key)
        if "::" not in key_s:
            continue
        pid, lid = key_s.split("::", 1)
        if pid == page_id:
            removed += 1
            continue
        if isinstance(rec, MappingABC):
            comp = _compact_pass1_record(rec)
            if comp:
                by_page.setdefault(pid, {})[lid] = comp

    for other_pid, compact in by_page.items():
        target = pass1_page_cache_path(project, other_pid)
        if target.exists():
            continue
        _atomic_write_gz(
            target,
            {
                "version": _CACHE_VERSION,
                "page_id": other_pid,
                "updated_at": _now_iso(),
                "records": compact,
            },
        )

    try:
        path.unlink()
    except OSError:
        pass
    return removed


def _page_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    files: list[Path] = []
    for entry in sorted(directory.iterdir()):
        name = entry.name
        if name.startswith(".") or ".corrupt" in name or not name.endswith(".json.gz"):
            continue
        if not entry.is_file():
            continue
        files.append(entry)
    return files


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------


def load_pass1_cache_page(
    project: "TypolithProject", page_id: str
) -> dict[str, dict[str, Any]]:
    pid = str(page_id)
    path = pass1_page_cache_path(project, pid)
    if path.exists():
        _, records = _load_page_file(path)
        return records
    prefix = f"{pid}::"
    legacy = _load_legacy_records(project)
    return {key[len(prefix):]: rec for key, rec in legacy.items() if key.startswith(prefix)}


def load_pass1_cache(
    project: "TypolithProject", page_ids: Iterable[str] | None = None
) -> dict[str, dict[str, Any]]:
    if page_ids is not None:
        result: dict[str, dict[str, Any]] = {}
        for pid in page_ids:
            pid = str(pid)
            for line_id, rec in load_pass1_cache_page(project, pid).items():
                result[f"{pid}::{line_id}"] = rec
        return result

    result = {}
    present: set[str] = set()
    for path in _page_files(pass1_cache_dir(project)):
        page_id, records = _load_page_file(path)
        if page_id is None:
            page_id = _page_id_from_filename(path)
        present.add(page_id)
        for line_id, rec in records.items():
            result[f"{page_id}::{line_id}"] = rec

    for key, rec in _load_legacy_records(project).items():
        page_id = key.split("::", 1)[0]
        if page_id in present:
            continue
        result[key] = rec
    return result


def save_pass1_cache(
    project: "TypolithProject",
    page_id: str,
    records_by_line_id: Mapping[str, Mapping[str, Any]],
) -> int:
    pid = str(page_id)
    compact: dict[str, dict[str, Any]] = {}
    for line_id, rec in records_by_line_id.items():
        if not isinstance(rec, MappingABC):
            continue
        entry = _compact_pass1_record(rec)
        if entry:
            compact[str(line_id)] = entry
    if not compact:
        return 0
    payload = {
        "version": _CACHE_VERSION,
        "page_id": pid,
        "updated_at": _now_iso(),
        "records": compact,
    }
    _atomic_write_gz(pass1_page_cache_path(project, pid), payload)
    _strip_legacy_page(project, pid)
    return len(compact)


def invalidate_pass1_cache_page(project: "TypolithProject", page_id: str) -> int:
    pid = str(page_id)
    path = pass1_page_cache_path(project, pid)
    removed = 0
    if path.exists():
        _, records = _load_page_file(path)
        removed += len(records) or 1
        try:
            path.unlink()
        except OSError:
            pass
    removed += _strip_legacy_page(project, pid)
    return removed


def invalidate_pass1_cache_pages(
    project: "TypolithProject", page_ids: Iterable[str]
) -> int:
    return sum(invalidate_pass1_cache_page(project, pid) for pid in page_ids)


def count_pass1_cache_lines(project: "TypolithProject") -> int:
    total = 0
    present: set[str] = set()
    for path in _page_files(pass1_cache_dir(project)):
        page_id, records = _load_page_file(path)
        if page_id is None:
            page_id = _page_id_from_filename(path)
        present.add(page_id)
        total += len(records)
    for key in _load_legacy_records(project):
        if key.split("::", 1)[0] in present:
            continue
        total += 1
    return total
