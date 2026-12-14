"""Portable zip archive export and integrity-verified offline restore."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from typolith.storage.project import TypolithProject

PORTABLE_MANIFEST_NAME = "portable_manifest.json"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _walk_stage_files(stage: Path) -> list[tuple[str, Path]]:
    entries: list[tuple[str, Path]] = []
    for path in stage.rglob("*"):
        if path.is_file() and not path.is_symlink():
            rel = path.relative_to(stage).as_posix()
            if rel == PORTABLE_MANIFEST_NAME:
                continue
            entries.append((rel, path))
    entries.sort(key=lambda item: item[0])
    return entries


def export_portable_backup_zip(project: TypolithProject, out_zip: Path) -> dict[str, Any]:
    out_zip = Path(out_zip).resolve()
    project_root = project.root.resolve()
    if out_zip.is_relative_to(project_root):
        raise ValueError(
            f"Output archive must not be inside project root: {out_zip}"
        )
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "project"
        stage.mkdir(parents=True, exist_ok=True)
        db_res = project.backup_project(stage)

        files_map: dict[str, dict[str, Any]] = {}
        for rel, path in _walk_stage_files(stage):
            files_map[rel] = {
                "sha256": _sha256_file(path),
                "bytes": path.stat().st_size,
            }

        manifest = {
            "format_version": "1",
            "project_name": project.manifest.name,
            "pages_count": len(project.manifest.pages),
            "sqlite_diagnostics": project.sqlite_diagnostics(),
            "files": files_map,
        }
        manifest_path = stage / PORTABLE_MANIFEST_NAME
        with open(manifest_path, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)

        tmp_file = tempfile.NamedTemporaryFile(
            prefix=".portable_",
            suffix=".zip",
            dir=str(out_zip.parent),
            delete=False,
        )
        tmp_zip = Path(tmp_file.name)
        tmp_file.close()
        try:
            with zipfile.ZipFile(
                tmp_zip, "w", compression=zipfile.ZIP_DEFLATED
            ) as zf:
                for rel in sorted(files_map):
                    zf.write(stage / rel, arcname=rel)
                zf.write(manifest_path, arcname=PORTABLE_MANIFEST_NAME)
            os.replace(tmp_zip, out_zip)
        except BaseException:
            try:
                tmp_zip.unlink()
            except OSError:
                pass
            raise

    return {
        "ok": True,
        "archive_path": str(out_zip),
        "files_count": len(files_map),
        "pages_count": len(project.manifest.pages),
        "db_backup": db_res.get("db_backup"),
    }


def restore_portable_backup_zip(
    archive_zip: Path,
    dest_dir: Path,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    archive_zip = Path(archive_zip)
    if not archive_zip.exists():
        raise FileNotFoundError(f"Archive not found: {archive_zip}")
    dest = Path(dest_dir).resolve()

    if dest.exists():
        if not dest.is_dir():
            raise NotADirectoryError(f"Destination is not a directory: {dest}")
        if not overwrite and any(dest.iterdir()):
            raise FileExistsError(f"Destination directory is not empty: {dest}")

    dest.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(dir=str(dest.parent), prefix=".restore_"))
    try:
        stage_resolved = stage_dir.resolve()
        with zipfile.ZipFile(archive_zip, "r") as zf:
            for info in zf.infolist():
                if (info.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError(
                        f"Symlink entries are not allowed: {info.filename}"
                    )
                name = info.filename
                if name.startswith("/") or name.startswith("\\"):
                    raise ValueError(
                        f"Absolute path entries are not allowed: {name}"
                    )
                if any(part == ".." for part in Path(name).parts):
                    raise ValueError(f"Path traversal entry not allowed: {name}")
                target = (stage_dir / name).resolve()
                if not target.is_relative_to(stage_resolved):
                    raise ValueError(f"Unsafe path entry: {name}")
                if info.is_dir():
                    (stage_dir / name).mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, open(target, "wb") as dst_fh:
                    shutil.copyfileobj(src, dst_fh)

        manifest_path = stage_dir / PORTABLE_MANIFEST_NAME
        if not manifest_path.exists():
            raise ValueError("Portable manifest missing from archive")
        with open(manifest_path, "r", encoding="utf-8") as fh:
            manifest = json.load(fh)
        files_map = manifest.get("files")
        if not isinstance(files_map, dict):
            raise ValueError("Manifest 'files' entry must be a dict")

        for rel, meta in files_map.items():
            target = (stage_dir / Path(rel)).resolve()
            if not target.is_relative_to(stage_resolved):
                raise ValueError(f"Manifest path outside archive: {rel}")
            if not target.is_file():
                raise ValueError(f"Missing file referenced in manifest: {rel}")
            if target.stat().st_size != meta.get("bytes"):
                raise ValueError(f"Size mismatch for {rel}")
            if _sha256_file(target) != meta.get("sha256"):
                raise ValueError(f"Checksum mismatch for {rel}")

        if "project.typolith.json" not in files_map:
            raise ValueError("Manifest does not reference project.typolith.json")

        manifest_path.unlink()

        if dest.exists():
            if dest.is_dir():
                shutil.rmtree(dest)
            else:
                dest.unlink()
        os.replace(stage_dir, dest)
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)

    restored = TypolithProject.open_project(dest)
    diag = restored.sqlite_diagnostics()
    if not diag.get("integrity_ok", True):
        raise ValueError("Restored SQLite integrity check failed")

    return {
        "ok": True,
        "dest_dir": str(dest),
        "pages_count": len(restored.manifest.pages),
        "verified_files": len(files_map),
        "sqlite": diag,
    }
