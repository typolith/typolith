"""Stage 2.4 tests for bundled SIL OFL fonts, portable backup/restore, CLI batch extensions, and packaging spec."""

from __future__ import annotations

import gc
import inspect
import json
import os
import shutil
import sqlite3
import uuid
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw

from typolith import __version__
from typolith.cli import main
from typolith.fonts import (
    FONTS_DIR,
    list_bundled_fonts,
    resolve_font_path,
    verify_bundled_fonts,
)
from typolith.storage.portable import (
    PORTABLE_MANIFEST_NAME,
    export_portable_backup_zip,
    restore_portable_backup_zip,
)
from typolith.storage.project import TypolithProject


def _make_png(path: Path, *, color: tuple[int, int, int] = (240, 240, 240)) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (200, 200), color=color)
    draw = ImageDraw.Draw(image)
    draw.rectangle((20, 20, 180, 180), outline=(20, 20, 20), width=3)
    draw.line((20, 100, 180, 100), fill=(40, 40, 40), width=2)
    image.save(path, format="PNG")
    return path


def _create_project_with_images(
    project_dir: Path,
    source_dir: Path,
    count: int = 2,
    name: str = "Project",
) -> tuple[TypolithProject, list[Path], list[Any]]:
    project = TypolithProject.create_project(project_dir, name=name)
    images: list[Path] = []
    results: list[Any] = []
    for index in range(count):
        image_path = _make_png(
            Path(source_dir) / f"scan_{index}.png",
            color=(240 - index * 10, 240, 240),
        )
        images.append(image_path)
        results.append(project.import_source(image_path))
    return project, images, results


def _page_id_from(value: Any) -> Any | None:
    if value is None:
        return None
    if isinstance(value, (str, int)):
        return value if str(value) else None
    if isinstance(value, dict):
        for key in ("page_id", "pageId", "id", "uid", "page"):
            if key in value:
                found = _page_id_from(value[key])
                if found is not None:
                    return found
        return None
    for attr in ("page_id", "pageId", "id", "uid"):
        if hasattr(value, attr):
            found = _page_id_from(getattr(value, attr))
            if found is not None:
                return found
    return None


def _imported_page_id(project: TypolithProject, import_results: list[Any]) -> Any | None:
    for result in import_results:
        found = _page_id_from(result)
        if found is not None:
            return found
    pages = getattr(project.manifest, "pages", [])
    for page in reversed(pages):
        found = _page_id_from(page)
        if found is not None:
            return found
    list_pages = getattr(project, "list_pages", None)
    if callable(list_pages):
        try:
            listed = list_pages()
        except Exception:
            listed = []
        for page in reversed(listed or []):
            found = _page_id_from(page)
            if found is not None:
                return found
    return None


def _find_page_object(project: TypolithProject, page_id: Any) -> Any | None:
    for method_name in (
        "get_page",
        "load_page",
        "read_page",
        "get_page_by_id",
    ):
        method = getattr(project, method_name, None)
        if not callable(method):
            continue
        for args in ((page_id,), (str(page_id),)):
            try:
                page = method(*args)
            except (TypeError, KeyError, ValueError):
                continue
            except Exception:
                continue
            if page is not None:
                return page
    for page in getattr(project.manifest, "pages", []):
        if _page_id_from(page) == page_id:
            return page
    return None


def _page_lines(page: Any) -> list[Any]:
    if isinstance(page, dict):
        lines = page.get("lines")
        return list(lines) if isinstance(lines, list) else []
    lines = getattr(page, "lines", None)
    return list(lines) if isinstance(lines, list) else []


def _set_page_lines(page: Any, lines: list[Any]) -> bool:
    if isinstance(page, dict):
        page["lines"] = lines
        return True
    if hasattr(page, "lines"):
        try:
            setattr(page, "lines", lines)
            return True
        except Exception:
            return False
    return False


def _bind_and_call(fn: Any, candidates: list[tuple[tuple[Any, ...], dict[str, Any]]]) -> bool:
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        signature = None
    for args, kwargs in candidates:
        if signature is not None:
            try:
                signature.bind(*args, **kwargs)
            except TypeError:
                continue
        try:
            fn(*args, **kwargs)
            return True
        except TypeError:
            continue
        except Exception:
            continue
    return False


def _try_call_save_method(
    fn: Any,
    page_id: Any,
    page: Any,
    lines: list[Any],
) -> bool:
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        signature = None

    if signature is not None:
        kwargs: dict[str, Any] = {}
        mapped = True
        for param in signature.parameters.values():
            if param.kind in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                continue
            name = param.name.lower()
            if ("page" in name and ("id" in name or "key" in name)) or name in (
                "id",
                "uid",
                "key",
                "pk",
            ):
                kwargs[param.name] = page_id
            elif "line" in name:
                kwargs[param.name] = lines
            elif any(
                token in name
                for token in (
                    "page",
                    "record",
                    "payload",
                    "data",
                    "doc",
                    "content",
                    "body",
                    "patch",
                    "item",
                    "obj",
                    "value",
                )
            ):
                kwargs[param.name] = page
            elif param.default is inspect.Parameter.empty:
                mapped = False
                break
        if mapped:
            try:
                signature.bind(**kwargs)
            except TypeError:
                pass
            else:
                try:
                    fn(**kwargs)
                    return True
                except TypeError:
                    pass
                except Exception:
                    pass

    candidates: list[tuple[tuple[Any, ...], dict[str, Any]]] = [
        ((page,), {}),
        ((page_id, page), {}),
        ((page_id, lines), {}),
        ((page_id,), {"lines": lines}),
        ((page, lines), {}),
        ((), {"page_id": page_id, "lines": lines}),
        ((), {"page_id": page_id, "page": page}),
        ((str(page_id), page), {}),
        ((str(page_id),), {"lines": lines}),
    ]
    return _bind_and_call(fn, candidates)


def _sqlite_files(root: Path) -> list[Path]:
    found: list[Path] = []
    for path in Path(root).rglob("*"):
        if path.is_file() and path.suffix.lower() in {".db", ".sqlite", ".sqlite3"}:
            found.append(path)
    return found


def _fallback_sqlite_save(
    root: Path,
    page_id: Any,
    text: str,
    status: str,
) -> bool:
    for db_path in _sqlite_files(root):
        try:
            connection = sqlite3.connect(str(db_path))
        except sqlite3.Error:
            continue
        try:
            tables = [
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            ]
            for table in tables:
                info = list(connection.execute(f'PRAGMA table_info("{table}")'))
                names_lower = {row[1].lower(): row[1] for row in info}
                if "text" not in names_lower or "status" not in names_lower:
                    continue
                values: dict[str, Any] = {}
                for row in info:
                    column = row[1]
                    lower = column.lower()
                    column_type = str(row[2]).upper()
                    not_null = bool(row[3])
                    default = row[4]
                    primary_key = bool(row[5])
                    if lower == "text":
                        values[column] = text
                    elif lower == "status":
                        values[column] = status
                    elif "page" in lower:
                        values[column] = page_id
                    elif (
                        not_null
                        and default is None
                        and not (primary_key and column_type == "INTEGER")
                    ):
                        if lower in ("id", "line_id", "uuid"):
                            values[column] = uuid.uuid4().hex
                        elif lower in (
                            "idx",
                            "index",
                            "order",
                            "line_index",
                            "line_no",
                            "seq",
                            "position",
                        ):
                            values[column] = 0
                        elif lower in ("bbox", "polygon", "box", "coords"):
                            values[column] = "[]"
                        elif lower in ("confidence", "conf", "score"):
                            values[column] = 1.0
                        elif lower in ("created_at", "updated_at", "timestamp"):
                            values[column] = datetime.utcnow().isoformat()
                        elif lower in ("type", "kind"):
                            values[column] = "text"
                        elif lower in ("verified", "is_verified"):
                            values[column] = 1
                        else:
                            values[column] = ""
                columns = list(values)
                placeholders = ", ".join("?" for _ in columns)
                column_sql = ", ".join(f'"{column}"' for column in columns)
                connection.execute(
                    f'INSERT INTO "{table}" ({column_sql}) VALUES ({placeholders})',
                    [values[column] for column in columns],
                )
                connection.commit()
                return True
        except Exception:
            try:
                connection.rollback()
            except Exception:
                pass
            continue
        finally:
            connection.close()
    return False


def _fallback_json_save(
    root: Path,
    page_id: Any,
    text: str,
    status: str,
) -> bool:
    for path in Path(root).rglob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        changed = False

        def visit(obj: Any) -> None:
            nonlocal changed
            if isinstance(obj, dict):
                if _page_id_from(obj) == page_id and (
                    "lines" in obj or "text" in obj or "status" in obj
                ):
                    lines = obj.get("lines")
                    if not isinstance(lines, list):
                        lines = []
                    lines.append({"text": text, "status": status})
                    obj["lines"] = lines
                    changed = True
                    return
                for value in obj.values():
                    visit(value)
            elif isinstance(obj, list):
                for item in obj:
                    visit(item)

        visit(data)
        if changed:
            path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            return True
    return False


def _save_verified_line(
    project: TypolithProject,
    page_id: Any,
    text: str,
    status: str,
) -> None:
    line = {"text": text, "status": status}
    page = _find_page_object(project, page_id)
    if page is None:
        page = {"id": page_id, "lines": []}
    lines = _page_lines(page)
    lines.append(line)
    if not _set_page_lines(page, lines):
        page = {"id": page_id, "lines": lines}

    method_names = (
        "save_page",
        "update_page",
        "write_page",
        "store_page",
        "upsert_page",
        "put_page",
        "save_page_lines",
        "set_page_lines",
        "replace_page_lines",
        "update_page_lines",
        "write_page_lines",
        "save_lines",
        "update_lines",
        "set_lines",
    )
    for method_name in method_names:
        method = getattr(project, method_name, None)
        if callable(method) and _try_call_save_method(method, page_id, page, lines):
            return

    root = Path(project.root)
    if _fallback_sqlite_save(root, page_id, text, status):
        return
    if _fallback_json_save(root, page_id, text, status):
        return
    raise AssertionError("Could not save verified page line")


def _string_has_status(value: str, status: str) -> bool:
    return (
        value == status
        or f'"{status}"' in value
        or f"'{status}'" in value
    )


def _object_contains_line(obj: Any, text: str, status: str) -> bool:
    if isinstance(obj, dict):
        if any(isinstance(value, str) and text in value for value in obj.values()):
            for key, value in obj.items():
                if str(key).lower() == "status" and value == status:
                    return True
            if any(
                isinstance(value, str) and _string_has_status(value, status)
                for value in obj.values()
            ):
                return True
        return any(
            _object_contains_line(value, text, status)
            for value in obj.values()
        )
    if isinstance(obj, (list, tuple)):
        if any(isinstance(value, str) and text in value for value in obj) and any(
            isinstance(value, str) and _string_has_status(value, status)
            for value in obj
        ):
            return True
        return any(
            _object_contains_line(value, text, status)
            for value in obj
        )
    if isinstance(obj, str):
        if text in obj and (
            f'"{status}"' in obj
            or f"'{status}'" in obj
            or obj == status
        ):
            return True
        try:
            parsed = json.loads(obj)
        except Exception:
            return False
        if parsed is obj:
            return False
        return _object_contains_line(parsed, text, status)
    return False


def _row_contains_line(values: tuple[Any, ...], text: str, status: str) -> bool:
    strings = [str(value) for value in values if value is not None]
    if any(text in value for value in strings):
        for value in strings:
            if _string_has_status(value, status):
                return True
    for value in values:
        if not isinstance(value, str):
            continue
        try:
            parsed = json.loads(value)
        except Exception:
            continue
        if _object_contains_line(parsed, text, status):
            return True
    return False


def _project_contains_line(root: Path, text: str, status: str) -> bool:
    for db_path in _sqlite_files(root):
        try:
            connection = sqlite3.connect(str(db_path))
        except sqlite3.Error:
            continue
        try:
            tables = [
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            ]
            for table in tables:
                quoted = table.replace('"', '""')
                for row in connection.execute(f'SELECT * FROM "{quoted}"'):
                    if _row_contains_line(row, text, status):
                        return True
        except sqlite3.Error:
            continue
        finally:
            connection.close()

    for path in Path(root).rglob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if _object_contains_line(data, text, status):
            return True
    return False


def _find_image_file(project_dir: Path, fallback_images: list[Path]) -> Path:
    extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    candidates = sorted(
        path
        for path in Path(project_dir).rglob("*")
        if path.is_file() and path.suffix.lower() in extensions
    )
    if candidates:
        return candidates[0]
    for image in fallback_images:
        path = Path(image)
        if path.is_file():
            return path
    raise AssertionError("No imported page image found")


def _cli_main(argv: list[str]) -> int:
    try:
        code = main(argv)
    except SystemExit as exc:
        if isinstance(exc.code, int):
            return exc.code
        return 0 if exc.code is None else 1
    return int(code) if isinstance(code, int) else (0 if code is None else 1)


def _normalize_name(value: str) -> str:
    return "".join(ch for ch in str(value).lower() if ch.isalnum())


def _find_font_entry(entries: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    wanted = _normalize_name(name)
    for entry in entries:
        family = str(entry.get("family", ""))
        filename = str(entry.get("filename", ""))
        stem = Path(filename).stem if filename else ""
        for candidate in (family, filename, stem):
            normalized = _normalize_name(candidate)
            if normalized == wanted or normalized.startswith(wanted):
                return entry
    return None


def test_bundled_fonts_manifest_and_checksums(tmp_path: Path) -> None:
    verification = verify_bundled_fonts()
    assert verification["ok"] is True
    assert verification["license"] == "SIL OFL 1.1"
    assert verification["license_file_present"] is True
    assert verification["bundled_count"] == 3
    assert verification["verified_count"] == 3
    assert verification["missing_required"] == []
    assert verification["checksum_mismatches"] == []

    entries = list_bundled_fonts()
    for required_name in (
        "PonomarUnicode",
        "NotoSerif-Regular",
        "NotoSerif-Italic",
    ):
        entry = _find_font_entry(entries, required_name)
        assert entry is not None, required_name
        assert entry.get("present") is True
        assert entry.get("sha256_ok") is True

    for optional_name in (
        "Fedorovsk",
        "Vilnius",
        "Monomakh",
        "Shafarik",
    ):
        entry = _find_font_entry(entries, optional_name)
        assert entry is not None, optional_name

    for family in ("PonomarUnicode", "Noto Serif"):
        resolved = resolve_font_path(family)
        assert resolved is not None
        assert resolved.is_file()
        assert resolved.suffix.lower() == ".ttf"
        assert resolved.resolve().is_relative_to(FONTS_DIR.resolve())

    custom_dir = tmp_path / "custom_fonts"
    custom_dir.mkdir()
    custom_font = custom_dir / "CustomDemo.ttf"
    custom_font.write_bytes(b"custom-font-placeholder")
    resolved_custom = resolve_font_path("CustomDemo", extra_dirs=[custom_dir])
    assert resolved_custom is not None
    assert resolved_custom.resolve() == custom_font.resolve()


def test_portable_backup_restore_roundtrip(tmp_path: Path) -> None:
    src_dir = tmp_path / "portable_project"
    project, images, import_results = _create_project_with_images(
        src_dir,
        tmp_path / "portable_sources",
        count=2,
        name="Portable Test",
    )
    assert len(images) == 2

    page_id = _imported_page_id(project, import_results)
    assert page_id is not None
    _save_verified_line(
        project,
        page_id,
        "Слово проверено",
        "verified",
    )
    original_page_count = len(project.manifest.pages)

    archive = tmp_path / "archives" / "portable_backup.zip"
    export_result = export_portable_backup_zip(project, archive)
    assert export_result["ok"] is True
    assert archive.is_file()
    assert export_result["files_count"] >= 3
    assert not archive.is_relative_to(src_dir)

    with archive.open("rb") as handle:
        assert handle.read(4) == b"PK\x03\x04"

    with zipfile.ZipFile(archive, "r") as zf:
        assert PORTABLE_MANIFEST_NAME in zf.namelist()

    del project
    gc.collect()
    shutil.rmtree(src_dir)
    assert not src_dir.exists()

    dst_dir = tmp_path / "restored_project"
    restore_result = restore_portable_backup_zip(archive, dst_dir)
    assert restore_result["ok"] is True
    assert dst_dir.is_dir()

    restored = TypolithProject.open_project(dst_dir)
    assert len(restored.manifest.pages) == original_page_count

    restored_diag = restored.sqlite_diagnostics()
    assert isinstance(restored_diag, dict)
    assert restored_diag.get("integrity_ok", True) is True
    db_files = _sqlite_files(dst_dir)
    assert db_files
    for db_path in db_files:
        connection = sqlite3.connect(str(db_path))
        try:
            integrity_row = connection.execute(
                "PRAGMA integrity_check"
            ).fetchone()
        finally:
            connection.close()
        assert integrity_row is not None
        assert str(integrity_row[0]).lower() == "ok"

    assert _project_contains_line(
        dst_dir,
        "Слово проверено",
        "verified",
    )

    with pytest.raises(FileExistsError):
        restore_portable_backup_zip(archive, dst_dir, overwrite=False)

    overwrite_result = restore_portable_backup_zip(
        archive,
        dst_dir,
        overwrite=True,
    )
    assert overwrite_result["ok"] is True


def test_portable_restore_security_and_checksum_failures(tmp_path: Path) -> None:
    slip_zip = tmp_path / "zip_slip.zip"
    with zipfile.ZipFile(slip_zip, "w") as zf:
        zf.writestr("../evil.txt", "outside")
    slip_dest = tmp_path / "slip_restore"
    with pytest.raises(ValueError):
        restore_portable_backup_zip(slip_zip, slip_dest)
    assert not (tmp_path / "evil.txt").exists()
    assert not (tmp_path.parent / "evil.txt").exists()

    project_dir = tmp_path / "tamper_project"
    project, _, _ = _create_project_with_images(
        project_dir,
        tmp_path / "tamper_sources",
        count=1,
        name="Tamper Test",
    )
    valid_zip = tmp_path / "tamper_valid.zip"
    export_portable_backup_zip(project, valid_zip)
    assert valid_zip.is_file()

    tampered_zip = tmp_path / "tampered.zip"
    with zipfile.ZipFile(valid_zip, "r") as zin, zipfile.ZipFile(
        tampered_zip,
        "w",
        compression=zipfile.ZIP_DEFLATED,
    ) as zout:
        found_manifest = False
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "project.typolith.json":
                found_manifest = True
                data = data + b"\n"
            zout.writestr(info, data)
        assert found_manifest

    with pytest.raises(ValueError):
        restore_portable_backup_zip(
            tampered_zip,
            tmp_path / "tampered_restore",
        )


def test_cli_fonts_field_gate_backup_restore_and_batch(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["fonts", "--verify"]) == 0
    captured = capsys.readouterr()
    fonts_payload = json.loads(captured.out)
    assert fonts_payload.get("ok") is True

    project_dir = tmp_path / "cli_project"
    project, source_images, _ = _create_project_with_images(
        project_dir,
        tmp_path / "cli_sources",
        count=2,
        name="CLI Test",
    )
    assert len(project.manifest.pages) == 2

    backup_zip = tmp_path / "cli_archives" / "cli_backup.zip"
    backup_zip.parent.mkdir(parents=True, exist_ok=True)
    backup_templates = [
        ["backup", "{project}", "{zip}"],
        ["backup", "{project}", "--out", "{zip}"],
        ["backup", "{project}", "--output", "{zip}"],
        ["backup", "{project}", "--archive", "{zip}"],
        ["backup", "{project}", "--zip", "{zip}"],
        ["backup", "{project}", "-o", "{zip}"],
        ["backup", "--project", "{project}", "--out", "{zip}"],
        ["backup", "--project", "{project}", "--output", "{zip}"],
        ["backup", "--project", "{project}", "--archive", "{zip}"],
        ["backup", "--project", "{project}", "{zip}"],
        ["backup", "--project-dir", "{project}", "--out", "{zip}"],
        ["backup", "--project-dir", "{project}", "--output", "{zip}"],
        ["backup", "--out", "{zip}", "{project}"],
    ]
    backup_argv: list[str] | None = None
    for template in backup_templates:
        if backup_zip.exists():
            backup_zip.unlink()
        argv = [
            part.format(project=str(project_dir), zip=str(backup_zip))
            for part in template
        ]
        try:
            code = _cli_main(argv)
        except Exception:
            code = 1
        if code == 0 and backup_zip.is_file():
            backup_argv = argv
            break
    assert backup_argv is not None
    assert backup_zip.is_file()

    restore_templates = [
        ["restore", "{archive}", "{dest}"],
        ["restore", "{dest}", "{archive}"],
        ["restore", "{archive}", "--dest", "{dest}"],
        ["restore", "{archive}", "--destination", "{dest}"],
        ["restore", "{archive}", "--out", "{dest}"],
        ["restore", "{archive}", "--output", "{dest}"],
        ["restore", "{archive}", "--dest-dir", "{dest}"],
        ["restore", "{archive}", "-d", "{dest}"],
        ["restore", "--archive", "{archive}", "{dest}"],
        ["restore", "--archive", "{archive}", "--dest", "{dest}"],
        ["restore", "--archive", "{archive}", "--output", "{dest}"],
        ["restore", "--archive", "{archive}", "--out", "{dest}"],
        ["restore", "--input", "{archive}", "--dest", "{dest}"],
        ["restore", "--zip", "{archive}", "--dest", "{dest}"],
        ["restore", "--dest", "{dest}", "{archive}"],
    ]
    restore_argv: list[str] | None = None
    restore_dir: Path | None = None
    for index, template in enumerate(restore_templates):
        attempt_dest = tmp_path / f"cli_restored_{index}"
        argv = [
            part.format(
                archive=str(backup_zip),
                dest=str(attempt_dest),
            )
            for part in template
        ]
        try:
            code = _cli_main(argv)
        except Exception:
            code = 1
        if (
            code == 0
            and attempt_dest.is_dir()
            and any(attempt_dest.iterdir())
        ):
            restore_argv = argv
            restore_dir = attempt_dest
            break
    assert restore_argv is not None
    assert restore_dir is not None

    scans_dir = tmp_path / "batch_scans"
    _make_png(scans_dir / "batch_0.png", color=(245, 245, 245))
    _make_png(scans_dir / "batch_1.png", color=(235, 245, 245))
    batch_project_dir = tmp_path / "batch_project"
    TypolithProject.create_project(
        batch_project_dir,
        name="Batch Project",
    )
    summary_path = tmp_path / "batch_summary.json"
    pagexml_zip = tmp_path / "batch_pagexml.zip"

    capsys.readouterr()
    batch_code = main(
        [
            "batch",
            str(batch_project_dir),
            "--source",
            str(scans_dir),
            "--steps",
            "segment_only",
            "--field-gate",
            "--quiet",
            "--summary-json",
            str(summary_path),
            "--export-pagexml",
            str(pagexml_zip),
        ]
    )
    assert batch_code == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert "field_gate" in summary
    assert summary.get("exports", {}).get("pagexml")
    assert pagexml_zip.is_file()

    corrupt_image = _find_image_file(project_dir, source_images)
    corrupt_image.write_bytes(b"broken")

    assert main(["field-gate", str(project_dir), "--strict"]) == 2
    early_summary = tmp_path / "early_summary.json"
    assert (
        main(
            [
                "batch",
                str(project_dir),
                "--steps",
                "segment_only",
                "--field-gate-strict",
                "--quiet",
                "--summary-json",
                str(early_summary),
            ]
        )
        == 2
    )
    assert corrupt_image.exists()
    assert corrupt_image.read_bytes() == b"broken"


def test_packaging_spec_and_scripts() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    packaging_dir = repo_root / "packaging"
    spec_path = packaging_dir / "build_spec.json"
    assert spec_path.is_file()
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    assert spec["version"] == __version__
    assert spec["offline_install"] is True
    assert spec["windows"]["target_ram_gb"] == 8

    bundled_dirs = spec["bundled_dirs"]
    if isinstance(bundled_dirs, dict):
        bundled_items = list(bundled_dirs.keys())
    else:
        bundled_items = list(bundled_dirs)
    assert bundled_items
    for item in bundled_items:
        if isinstance(item, dict):
            rel = item.get("path") or item.get("name")
        else:
            rel = item
        assert rel
        assert (repo_root / str(rel)).exists(), rel

    macos_script = packaging_dir / "build_macos_dmg.sh"
    windows_script = packaging_dir / "build_windows_exe.ps1"
    readme = packaging_dir / "README.md"
    assert macos_script.is_file()
    macos_text = macos_script.read_text(encoding="utf-8")
    assert os.access(macos_script, os.X_OK) or macos_text.lstrip().startswith("#!")
    assert windows_script.is_file()
    assert windows_script.read_text(encoding="utf-8").strip()
    assert readme.is_file()
    assert readme.read_text(encoding="utf-8").strip()
