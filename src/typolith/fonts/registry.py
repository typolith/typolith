"""Bundled SIL OFL font registry and verification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

FONTS_DIR: Path = Path(__file__).resolve().parent
MANIFEST_PATH: Path = FONTS_DIR / "MANIFEST.json"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def _normalize_font_name(value: str) -> str:
    text = str(value).strip()
    if text.lower().endswith((".ttf", ".otf")):
        text = Path(text).stem
    return "".join(ch for ch in text.lower() if ch.isalnum())


def _find_manifest_entry(manifest: dict[str, Any], family: str) -> dict[str, Any] | None:
    entries = manifest.get("fonts", [])
    if not isinstance(entries, list):
        return None

    query_raw = str(family).strip().lower()
    query_norm = _normalize_font_name(family)

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        entry_family = str(entry.get("family", ""))
        entry_filename = str(entry.get("filename", ""))
        entry_stem = Path(entry_filename).stem if entry_filename else ""
        names = {
            entry_family.lower(),
            entry_filename.lower(),
            entry_stem.lower(),
        }
        if query_raw and query_raw in names:
            return entry

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        entry_family = str(entry.get("family", ""))
        entry_filename = str(entry.get("filename", ""))
        entry_stem = Path(entry_filename).stem if entry_filename else ""
        for name in (entry_family, entry_filename, entry_stem):
            if query_norm and query_norm == _normalize_font_name(name):
                return entry

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        entry_family = str(entry.get("family", ""))
        entry_filename = str(entry.get("filename", ""))
        entry_stem = Path(entry_filename).stem if entry_filename else ""
        for name in (entry_family, entry_filename, entry_stem):
            entry_norm = _normalize_font_name(name)
            if query_norm and entry_norm and (
                entry_norm.startswith(query_norm) or query_norm.startswith(entry_norm)
            ):
                return entry
    return None


def _direct_font_path(directory: Path, filename: str) -> Path | None:
    try:
        candidate = directory / filename
        if candidate.is_file():
            return candidate
    except OSError:
        pass
    return None


def _recursive_font_path(directory: Path, filename: str) -> Path | None:
    try:
        if not directory.is_dir():
            return None
        for candidate in directory.rglob(filename):
            if candidate.is_file():
                return candidate
    except OSError:
        pass
    return None


def load_font_manifest() -> dict[str, Any]:
    with MANIFEST_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def list_bundled_fonts() -> list[dict[str, Any]]:
    manifest = load_font_manifest()
    entries: list[dict[str, Any]] = []
    for raw_entry in manifest.get("fonts", []):
        entry = dict(raw_entry)
        filename = str(entry.get("filename", ""))
        path = FONTS_DIR / filename
        present = path.is_file()

        if present:
            actual_sha256: str | None = _sha256_file(path)
            actual_bytes: int | None = path.stat().st_size
        else:
            actual_sha256 = None
            actual_bytes = None

        expected_sha256 = entry.get("sha256")
        if expected_sha256:
            sha256_ok = bool(
                present
                and actual_sha256 == str(expected_sha256).lower()
            )
        else:
            sha256_ok = bool(present)

        entry.update(
            {
                "present": present,
                "path": str(path) if present else None,
                "actual_sha256": actual_sha256,
                "actual_bytes": actual_bytes,
                "sha256_ok": sha256_ok,
            }
        )
        entries.append(entry)
    return entries


def verify_bundled_fonts() -> dict[str, Any]:
    manifest = load_font_manifest()
    entries = list_bundled_fonts()
    license_filename = str(manifest.get("license_file", "OFL-1.1.txt"))
    license_file_present = (FONTS_DIR / license_filename).is_file()

    bundled_items = [entry for entry in entries if entry.get("bundled") is True]
    verified_count = sum(
        1
        for entry in bundled_items
        if entry.get("present") and entry.get("sha256_ok")
    )
    missing_required = [
        str(entry.get("filename"))
        for entry in entries
        if entry.get("bundled") is True and not entry.get("present")
    ]
    missing_optional = [
        str(entry.get("filename"))
        for entry in entries
        if entry.get("bundled") is False and not entry.get("present")
    ]

    checksum_mismatches: list[str] = []
    for entry in entries:
        if not entry.get("present"):
            continue
        expected_sha256 = entry.get("sha256")
        expected_bytes = entry.get("bytes")
        mismatch = bool(expected_sha256) and not entry.get("sha256_ok")
        if expected_bytes is not None and entry.get("actual_bytes") != expected_bytes:
            mismatch = True
        if mismatch:
            checksum_mismatches.append(str(entry.get("filename")))

    ok = bool(
        license_file_present
        and not missing_required
        and not checksum_mismatches
    )
    return {
        "ok": ok,
        "schema_version": manifest.get("schema_version"),
        "license": manifest.get("license"),
        "license_file_present": license_file_present,
        "bundled_count": len(bundled_items),
        "verified_count": verified_count,
        "missing_required": missing_required,
        "missing_optional": missing_optional,
        "checksum_mismatches": checksum_mismatches,
        "fonts": entries,
    }


def resolve_font_path(
    family: str,
    *,
    extra_dirs: Sequence[Path] | None = None,
) -> Path | None:
    try:
        manifest = load_font_manifest()
    except (OSError, ValueError):
        manifest = {"fonts": []}

    entry = _find_manifest_entry(manifest, family)
    if entry is not None and entry.get("filename"):
        candidates = [str(entry["filename"])]
    else:
        candidates = [f"{family}.ttf", f"{family}.otf"]

    for filename in candidates:
        found = _direct_font_path(FONTS_DIR, filename)
        if found is not None:
            return found

    if extra_dirs:
        for extra_dir in extra_dirs:
            directory = Path(extra_dir)
            for filename in candidates:
                found = _direct_font_path(directory, filename)
                if found is not None:
                    return found

    system_dirs = [
        Path.home() / "Library" / "Fonts",
        Path("/Library/Fonts"),
        Path("/usr/share/fonts"),
        Path("/usr/local/share/fonts"),
        Path("C:/Windows/Fonts"),
    ]
    for directory in system_dirs:
        for filename in candidates:
            found = _direct_font_path(directory, filename)
            if found is not None:
                return found
            found = _recursive_font_path(directory, filename)
            if found is not None:
                return found

    return None
