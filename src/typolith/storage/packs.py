"""Portable `.typolith-pack` package manager.

A pack is a deterministic ZIP archive with a top-level ``pack.json`` manifest and
payload files (recognition model, model metadata, character language model,
grapheme palette, style rules, export stylesheet). Every declared file is
verified by SHA-256 and byte length before anything is installed.
"""

from __future__ import annotations

import errno
import hashlib
import json
import re
import shutil
import stat
import tempfile
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from typolith.storage.pack_contract import (
    plan_recalibration_and_tests,
    validate_pack_contract,
    verify_shared_resources,
)

PACK_SCHEMA = "typolith-pack/1.0"
PACK_SUFFIX = ".typolith-pack"
MANIFEST_NAME = "pack.json"
INSTALL_RECORD = "installed.json"
MAX_ENTRIES = 256
MAX_TOTAL_BYTES = 512 * 1024 * 1024
PACK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,63}$")

MODEL_SUFFIX = ".onnx"
INT8_MODEL_SUFFIX = ".int8.onnx"
STUDENT_MODEL_SUFFIX = ".student.onnx"
STUDENT_INT8_SUFFIX = ".student.int8.onnx"
STUDENT_META_SUFFIX = ".student.typolith-model.json"
STUDENT_BIGRU_SUFFIX = ".student_bigru.onnx"
STUDENT_BIGRU_INT8_SUFFIX = ".student_bigru.int8.onnx"
STUDENT_BIGRU_META_SUFFIX = ".student_bigru.typolith-model.json"
SKEPTIC_MODEL_SUFFIX = ".skeptic_conv.onnx"
SKEPTIC_INT8_SUFFIX = ".skeptic_conv.int8.onnx"
SKEPTIC_META_SUFFIX = ".skeptic_conv.typolith-model.json"
ARBITER_MODEL_SUFFIX = ".aed.onnx"
ARBITER_INT8_SUFFIX = ".aed.int8.onnx"
ARBITER_META_SUFFIX = ".aed.typolith-model.json"
CONFORMAL_GATE_SUFFIX = ".gate.json"
META_SUFFIX = ".typolith-model.json"
CHARLM_SUFFIX = ".charlm.json.gz"
CHARLM_BIN_SUFFIX = ".charlm.bin"
LEXICON_SUFFIX = ".lexicon.tsv.gz"

ROLES = ("ocr_model", "ocr_meta", "charlm", "grapheme_palette", "style_rules", "export_css")
# Optional sidecar/quantized/student/lexicon/12-in-1 roles stay out of ROLES so the
# classic role set of typolith-pack/1.0 remains backwards compatible.
ALL_ROLES = ROLES + (
    "charlm_bin",
    "ocr_model_int8",
    "ocr_student",
    "ocr_student_int8",
    "ocr_student_meta",
    "ocr_skeptic",
    "ocr_skeptic_int8",
    "ocr_skeptic_meta",
    "ocr_arbiter",
    "ocr_arbiter_int8",
    "ocr_arbiter_meta",
    "conformal_gate",
    "lexicon",
    "domain_profile",
)
MODEL_ROLES = (
    "ocr_model",
    "ocr_model_int8",
    "ocr_student",
    "ocr_student_int8",
    "ocr_student_meta",
    "ocr_skeptic",
    "ocr_skeptic_int8",
    "ocr_skeptic_meta",
    "ocr_arbiter",
    "ocr_arbiter_int8",
    "ocr_arbiter_meta",
    "conformal_gate",
    "ocr_meta",
    "charlm",
    "charlm_bin",
    "lexicon",
)
HINT_KEYS_FROM_META = (
    "temperature",
    "preferred_batch_size",
    "auto_int8_cpu",
    "int8_model",
    "student_model",
    "skeptic_model",
    "arbiter_model",
    "conformal_gate",
    "crc_target_cer",
    "student_escalate_mean_conf",
    "student_escalate_min_char_conf",
    "width_buckets",
    "lexicon_model",
    "aux_style_labels",
)
_MODEL_ROLE_SUFFIXES: dict[str, tuple[str, ...]] = {
    "ocr_model": (MODEL_SUFFIX,),
    "ocr_model_int8": (INT8_MODEL_SUFFIX,),
    "ocr_student": (STUDENT_MODEL_SUFFIX, STUDENT_BIGRU_SUFFIX),
    "ocr_student_int8": (STUDENT_INT8_SUFFIX, STUDENT_BIGRU_INT8_SUFFIX),
    "ocr_student_meta": (STUDENT_META_SUFFIX, STUDENT_BIGRU_META_SUFFIX),
    "ocr_skeptic": (SKEPTIC_MODEL_SUFFIX, ".skeptic.onnx"),
    "ocr_skeptic_int8": (SKEPTIC_INT8_SUFFIX, ".skeptic.int8.onnx"),
    "ocr_skeptic_meta": (SKEPTIC_META_SUFFIX, ".skeptic.typolith-model.json"),
    "ocr_arbiter": (ARBITER_MODEL_SUFFIX,),
    "ocr_arbiter_int8": (ARBITER_INT8_SUFFIX,),
    "ocr_arbiter_meta": (ARBITER_META_SUFFIX,),
    "conformal_gate": (CONFORMAL_GATE_SUFFIX,),
    "ocr_meta": (META_SUFFIX,),
    "charlm": (CHARLM_SUFFIX,),
    "charlm_bin": (CHARLM_BIN_SUFFIX,),
    "lexicon": (LEXICON_SUFFIX,),
}
FIXED_NAMES = {
    "grapheme_palette": "palette.json",
    "style_rules": "style_rules.json",
    "export_css": "export.css",
    "domain_profile": "domain_profile.json",
}
_ZIP_DATE = (1980, 1, 1, 0, 0, 0)
_CHUNK = 65536
_BASENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class PackError(ValueError):
    """Raised when a pack is malformed, unsafe, tampered or cannot be installed."""


def _typolith_version() -> str:
    try:
        from importlib.metadata import version

        return version("typolith")
    except Exception:  # pragma: no cover - metadata missing in odd setups
        return "0.0.0"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- path safety


def _check_member_path(name: str) -> str:
    """Validate a ZIP/manifest relative path; return it unchanged if safe."""
    if not isinstance(name, str) or not name:
        raise PackError("Empty path in pack")
    if "\\" in name:
        raise PackError(f"Backslash in path: {name!r}")
    if name.startswith("/") or re.match(r"^[A-Za-z]:", name):
        raise PackError(f"Absolute path or drive letter: {name!r}")
    if "\x00" in name:
        raise PackError("NUL byte in path")
    parts = name.split("/")
    for part in parts:
        if part in ("", ".", ".."):
            raise PackError(f"Unsafe path component in {name!r}")
        if ":" in part:
            raise PackError(f"Unsafe character in path: {name!r}")
    if PurePosixPath(name).is_absolute():
        raise PackError(f"Absolute path: {name!r}")
    return name


def _check_role_path(role: str, path: str) -> None:
    if role not in ALL_ROLES:
        raise PackError(f"Unsupported role: {role!r}")
    if role in MODEL_ROLES:
        parts = path.split("/")
        if len(parts) != 2 or parts[0] != "models" or not _BASENAME_RE.match(parts[1]):
            raise PackError(f"Model file must be models/<name>: {path!r}")
        suffixes = _MODEL_ROLE_SUFFIXES[role]
        if not parts[1].endswith(suffixes):
            raise PackError(f"Role {role} requires *{' or *'.join(suffixes)}: {path!r}")
    elif path != FIXED_NAMES[role]:
        raise PackError(f"Role {role} requires path {FIXED_NAMES[role]!r}: {path!r}")


# ------------------------------------------------------------------- archive


def _open_zip(pack_path: Path) -> zipfile.ZipFile:
    pack_path = Path(pack_path)
    if not pack_path.is_file():
        raise PackError(f"Pack not found: {pack_path}")
    try:
        return zipfile.ZipFile(pack_path, "r")
    except zipfile.BadZipFile as exc:
        raise PackError(f"Not a valid pack archive: {exc}") from exc


def _checked_infos(zf: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    infos = zf.infolist()
    if len(infos) > MAX_ENTRIES:
        raise PackError(f"Too many entries: {len(infos)} > {MAX_ENTRIES}")
    out: dict[str, zipfile.ZipInfo] = {}
    total = 0
    for info in infos:
        name = _check_member_path(info.filename)
        if name in out:
            raise PackError(f"Duplicate entry: {name!r}")
        mode = info.external_attr >> 16
        if stat.S_ISLNK(mode):
            raise PackError(f"Symlink entry rejected: {name!r}")
        if info.is_dir():
            raise PackError(f"Directory entry rejected: {name!r}")
        if info.flag_bits & 0x1:
            raise PackError(f"Encrypted entry rejected: {name!r}")
        total += info.file_size
        if total > MAX_TOTAL_BYTES:
            raise PackError(f"Uncompressed size exceeds {MAX_TOTAL_BYTES} bytes")
        out[name] = info
    return out


def _read_member(zf: zipfile.ZipFile, info: zipfile.ZipInfo) -> bytes:
    """Read an entry, never trusting the declared size."""
    limit = info.file_size
    with zf.open(info, "r") as fp:
        data = fp.read(limit + 1)
    if len(data) != limit:
        raise PackError(f"Entry size mismatch: {info.filename!r}")
    return data


def _check_runtime_hints(hints: Any) -> None:
    if hints is None:
        return
    if not isinstance(hints, dict) or not all(isinstance(k, str) for k in hints):
        raise PackError("runtime_hints must be an object with string keys")
    try:
        json.dumps(hints, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise PackError(f"runtime_hints is not valid JSON data: {exc}") from exc


def _validate_manifest(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise PackError("pack.json must be an object")
    if raw.get("schema") != PACK_SCHEMA:
        raise PackError(f"Unsupported schema: {raw.get('schema')!r}")
    pid = raw.get("id")
    if not isinstance(pid, str) or not PACK_ID_RE.match(pid):
        raise PackError(f"Invalid pack id: {pid!r}")
    for key in ("name", "version"):
        if not isinstance(raw.get(key), str) or not raw[key].strip():
            raise PackError(f"Manifest field {key!r} must be a non-empty string")
    for key in ("script_profiles", "languages"):
        val = raw.get(key, [])
        if not isinstance(val, list) or not all(isinstance(v, str) for v in val):
            raise PackError(f"Manifest field {key!r} must be a list of strings")
    _check_runtime_hints(raw.get("runtime_hints"))
    files = raw.get("files")
    if not isinstance(files, list) or not files:
        raise PackError("Manifest declares no files")
    if len(files) + 1 > MAX_ENTRIES:
        raise PackError("Too many declared files")
    seen: set[str] = set()
    total = 0
    for entry in files:
        if not isinstance(entry, dict):
            raise PackError("Invalid file entry")
        path = _check_member_path(entry.get("path"))
        role = entry.get("role")
        _check_role_path(role, path)
        sha = entry.get("sha256")
        size = entry.get("bytes")
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
            raise PackError(f"Invalid sha256 for {path!r}")
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise PackError(f"Invalid byte length for {path!r}")
        if path in seen:
            raise PackError(f"Duplicate declared path: {path!r}")
        seen.add(path)
        total += size
    if total > MAX_TOTAL_BYTES:
        raise PackError("Declared payload exceeds size limit")
    roles = [e["role"] for e in files]
    for role in ALL_ROLES:
        if roles.count(role) > 1:
            raise PackError(f"Role {role!r} declared more than once")
    if raw.get("contract") is not None:
        errs = validate_pack_contract(raw["contract"], declared_files=files)
        if errs:
            raise PackError(f"Invalid pack contract: {'; '.join(errs)}")
    return raw


def _load_verified(pack_path: Path) -> tuple[dict[str, Any], dict[str, bytes]]:
    """Return (manifest, payload bytes by path) after full verification."""
    with _open_zip(pack_path) as zf:
        infos = _checked_infos(zf)
        if MANIFEST_NAME not in infos:
            raise PackError("pack.json missing")
        try:
            manifest = json.loads(_read_member(zf, infos[MANIFEST_NAME]).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PackError(f"pack.json unreadable: {exc}") from exc
        manifest = _validate_manifest(manifest)
        declared = {e["path"]: e for e in manifest["files"]}
        extra = set(infos) - set(declared) - {MANIFEST_NAME}
        if extra:
            raise PackError(f"Undeclared entries in archive: {sorted(extra)}")
        payload: dict[str, bytes] = {}
        for path, entry in declared.items():
            if path not in infos:
                raise PackError(f"Declared file missing from archive: {path!r}")
            data = _read_member(zf, infos[path])
            if len(data) != entry["bytes"]:
                raise PackError(f"Byte length mismatch for {path!r}")
            if _sha256_bytes(data) != entry["sha256"]:
                raise PackError(f"SHA-256 mismatch for {path!r}")
            payload[path] = data
        return manifest, payload


# ------------------------------------------------------------------ creation


def _as_bytes_json(value: dict | Path, label: str) -> bytes:
    if isinstance(value, dict):
        return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    p = Path(value)
    data = p.read_bytes()
    try:
        json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PackError(f"{label} is not valid JSON: {exc}") from exc
    return data


def _model_file(path: Path, suffixes: str | tuple[str, ...], label: str) -> tuple[str, bytes]:
    p = Path(path)
    if not p.is_file() or p.is_symlink():
        raise PackError(f"{label} not found or not a regular file: {p}")
    allowed = (suffixes,) if isinstance(suffixes, str) else suffixes
    if not p.name.endswith(allowed):
        raise PackError(f"{label} must end with {' or '.join(allowed)}: {p.name}")
    if not _BASENAME_RE.match(p.name):
        raise PackError(f"{label} has unsafe file name: {p.name!r}")
    return f"models/{p.name}", p.read_bytes()


def create_pack(
    out_path: Path,
    *,
    pack_id: str,
    name: str,
    version: str = "1.0.0",
    description: str = "",
    author: str = "",
    license_str: str = "CC-BY-4.0",
    script_profiles: list[str] | None = None,
    languages: list[str] | None = None,
    ocr_model: Path | None = None,
    ocr_model_int8: Path | None = None,
    ocr_student: Path | None = None,
    ocr_student_int8: Path | None = None,
    ocr_student_meta: Path | None = None,
    ocr_skeptic: Path | None = None,
    ocr_skeptic_int8: Path | None = None,
    ocr_skeptic_meta: Path | None = None,
    ocr_arbiter: Path | None = None,
    ocr_arbiter_int8: Path | None = None,
    ocr_arbiter_meta: Path | None = None,
    conformal_gate: Path | None = None,
    ocr_meta: Path | None = None,
    charlm: Path | None = None,
    lexicon: Path | None = None,
    grapheme_palette: dict | Path | None = None,
    style_rules: dict | Path | None = None,
    export_css: str | Path | None = None,
    domain_profile: dict | Path | None = None,
    charlm_bin: Path | None = None,
    runtime_hints: dict[str, Any] | None = None,
    contract: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a deterministic ``.typolith-pack`` archive and return its manifest."""
    if not PACK_ID_RE.match(pack_id or ""):
        raise PackError(f"Invalid pack id: {pack_id!r}")
    _check_runtime_hints(runtime_hints)
    if not name.strip() or not version.strip():
        raise PackError("name and version are required")

    items: list[tuple[str, str, bytes]] = []  # (path, role, data)
    meta_hints: dict[str, Any] = {}
    if ocr_model is not None:
        p, d = _model_file(ocr_model, MODEL_SUFFIX, "ocr_model")
        items.append((p, "ocr_model", d))
    if ocr_model_int8 is not None:
        p, d = _model_file(ocr_model_int8, INT8_MODEL_SUFFIX, "ocr_model_int8")
        items.append((p, "ocr_model_int8", d))
    if ocr_student is not None:
        p, d = _model_file(ocr_student, _MODEL_ROLE_SUFFIXES["ocr_student"], "ocr_student")
        items.append((p, "ocr_student", d))
    if ocr_student_int8 is not None:
        p, d = _model_file(ocr_student_int8, _MODEL_ROLE_SUFFIXES["ocr_student_int8"], "ocr_student_int8")
        items.append((p, "ocr_student_int8", d))
    if ocr_student_meta is not None:
        p, d = _model_file(ocr_student_meta, _MODEL_ROLE_SUFFIXES["ocr_student_meta"], "ocr_student_meta")
        items.append((p, "ocr_student_meta", d))
    if ocr_skeptic is not None:
        p, d = _model_file(ocr_skeptic, _MODEL_ROLE_SUFFIXES["ocr_skeptic"], "ocr_skeptic")
        items.append((p, "ocr_skeptic", d))
    if ocr_skeptic_int8 is not None:
        p, d = _model_file(ocr_skeptic_int8, _MODEL_ROLE_SUFFIXES["ocr_skeptic_int8"], "ocr_skeptic_int8")
        items.append((p, "ocr_skeptic_int8", d))
    if ocr_skeptic_meta is not None:
        p, d = _model_file(ocr_skeptic_meta, _MODEL_ROLE_SUFFIXES["ocr_skeptic_meta"], "ocr_skeptic_meta")
        items.append((p, "ocr_skeptic_meta", d))
    if ocr_arbiter is not None:
        p, d = _model_file(ocr_arbiter, _MODEL_ROLE_SUFFIXES["ocr_arbiter"], "ocr_arbiter")
        items.append((p, "ocr_arbiter", d))
    if ocr_arbiter_int8 is not None:
        p, d = _model_file(ocr_arbiter_int8, _MODEL_ROLE_SUFFIXES["ocr_arbiter_int8"], "ocr_arbiter_int8")
        items.append((p, "ocr_arbiter_int8", d))
    if ocr_arbiter_meta is not None:
        p, d = _model_file(ocr_arbiter_meta, _MODEL_ROLE_SUFFIXES["ocr_arbiter_meta"], "ocr_arbiter_meta")
        items.append((p, "ocr_arbiter_meta", d))
    if conformal_gate is not None:
        p, d = _model_file(conformal_gate, _MODEL_ROLE_SUFFIXES["conformal_gate"], "conformal_gate")
        items.append((p, "conformal_gate", d))
    if ocr_meta is not None:
        p, d = _model_file(ocr_meta, META_SUFFIX, "ocr_meta")
        try:
            meta_obj = json.loads(d.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PackError(f"ocr_meta is not valid JSON: {exc}") from exc
        if isinstance(meta_obj, dict):
            for hkey in (
                "auto_int8_cpu",
                "int8_model",
                "student_model",
                "skeptic_model",
                "arbiter_model",
                "conformal_gate",
                "crc_target_cer",
                "lexicon_model",
                "width_buckets",
                "aux_style_labels",
            ):
                if hkey in meta_obj and meta_obj[hkey] is not None:
                    meta_hints[hkey] = meta_obj[hkey]
        items.append((p, "ocr_meta", d))
    if charlm is not None:
        p, d = _model_file(charlm, CHARLM_SUFFIX, "charlm")
        items.append((p, "charlm", d))
    if charlm_bin is not None:
        p, d = _model_file(charlm_bin, CHARLM_BIN_SUFFIX, "charlm_bin")
        items.append((p, "charlm_bin", d))
    if lexicon is not None:
        p, d = _model_file(lexicon, LEXICON_SUFFIX, "lexicon")
        items.append((p, "lexicon", d))
    if grapheme_palette is not None:
        items.append(("palette.json", "grapheme_palette", _as_bytes_json(grapheme_palette, "grapheme_palette")))
    if style_rules is not None:
        items.append(("style_rules.json", "style_rules", _as_bytes_json(style_rules, "style_rules")))
    if domain_profile is not None:
        items.append(("domain_profile.json", "domain_profile", _as_bytes_json(domain_profile, "domain_profile")))
    if export_css is not None:
        if isinstance(export_css, Path):
            css = export_css.read_bytes()
        else:
            css = export_css.encode("utf-8")
        items.append(("export.css", "export_css", css))
    if not items:
        raise PackError("A pack needs at least one payload file")
    if len({p for p, _, _ in items}) != len(items):
        raise PackError("Duplicate payload file names")

    items.sort(key=lambda t: t[0])
    total = sum(len(d) for _, _, d in items)
    if total > MAX_TOTAL_BYTES:
        raise PackError("Payload exceeds size limit")

    manifest: dict[str, Any] = {
        "schema": PACK_SCHEMA,
        "id": pack_id,
        "name": name,
        "version": version,
        "description": description,
        "author": author,
        "license": license_str,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "script_profiles": list(script_profiles or []),
        "languages": list(languages or []),
        "min_typolith_version": _typolith_version(),
        "files": [
            {"path": p, "role": r, "sha256": _sha256_bytes(d), "bytes": len(d)} for p, r, d in items
        ],
    }
    effective_hints: dict[str, Any] = dict(meta_hints)
    if runtime_hints:
        effective_hints.update(runtime_hints)
    if effective_hints:
        _check_runtime_hints(effective_hints)
        manifest["runtime_hints"] = json.loads(json.dumps(effective_hints))
    if contract is not None:
        contract_errs = validate_pack_contract(contract, declared_files=manifest["files"])
        if contract_errs:
            raise PackError(f"Invalid pack contract: {'; '.join(contract_errs)}")
        manifest["contract"] = json.loads(json.dumps(contract, allow_nan=False))
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            for arcname, data in [(MANIFEST_NAME, manifest_bytes)] + [(p, d) for p, _, d in items]:
                zi = zipfile.ZipInfo(arcname, date_time=_ZIP_DATE)
                zi.compress_type = zipfile.ZIP_DEFLATED
                zi.external_attr = (stat.S_IFREG | 0o644) << 16
                zi.create_system = 3
                zf.writestr(zi, data, compresslevel=9)
        tmp.replace(out_path)
    finally:
        tmp.unlink(missing_ok=True)
    return manifest


# ------------------------------------------------------------ inspect/verify


def inspect_pack(pack_path: Path) -> dict[str, Any]:
    """Return the verified manifest. Raises PackError on any problem."""
    manifest, _ = _load_verified(pack_path)
    return manifest


def verify_pack(pack_path: Path) -> dict[str, Any]:
    """Non-raising verification report."""
    try:
        manifest, payload = _load_verified(pack_path)
    except PackError as exc:
        return {"ok": False, "errors": [str(exc)], "manifest": None, "verified_files": 0}
    except (OSError, zipfile.BadZipFile, RuntimeError, NotImplementedError) as exc:
        return {"ok": False, "errors": [f"Cannot read pack: {exc}"], "manifest": None, "verified_files": 0}
    return {"ok": True, "errors": [], "manifest": manifest, "verified_files": len(payload)}


def verify_pack_with_shared(
    pack_path: Path,
    shared_dirs: list[Path] | None = None,
) -> dict[str, Any]:
    """Verify a pack archive plus any declared contract and shared resources."""
    rep = verify_pack(pack_path)
    if not rep["ok"]:
        return {
            **rep,
            "has_contract": False,
            "contract_ok": False,
            "shared_ok": False,
            "shared_report": None,
        }
    manifest = rep["manifest"] or {}
    contract = manifest.get("contract")
    if contract is None:
        return {
            **rep,
            "has_contract": False,
            "contract_ok": True,
            "shared_ok": True,
            "shared_report": {"ok": True, "checked": 0, "missing": [], "mismatched": [], "resolved": {}},
        }
    default_models_dir = Path(__file__).resolve().parents[1] / "assets" / "models"
    dirs = list(shared_dirs) if shared_dirs is not None else [default_models_dir]
    shared_rep = verify_shared_resources(contract, dirs)
    errors = list(rep["errors"])
    for item in shared_rep["missing"]:
        errors.append(f"Missing shared resource: {item}")
    for item in shared_rep["mismatched"]:
        errors.append(f"Mismatched shared resource: {item}")
    return {
        "ok": bool(shared_rep["ok"]),
        "errors": errors,
        "manifest": manifest,
        "verified_files": rep["verified_files"],
        "has_contract": True,
        "contract_ok": True,
        "shared_ok": bool(shared_rep["ok"]),
        "shared_report": shared_rep,
    }


# ------------------------------------------------------------------ install


def _safe_pack_id(pack_id: str) -> str:
    if not isinstance(pack_id, str) or not PACK_ID_RE.match(pack_id):
        raise PackError(f"Invalid pack id: {pack_id!r}")
    return pack_id


def _move_file_safe(src: Path, dst: Path) -> None:
    """Move ``src`` to ``dst`` atomically, falling back across filesystems on ``EXDEV``."""
    try:
        src.replace(dst)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{dst.name}.{uuid.uuid4().hex}.tmp")
        try:
            shutil.copy2(src, tmp)
            tmp.replace(dst)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        src.unlink(missing_ok=True)


def install_pack(
    pack_path: Path,
    models_dir: Path,
    packs_dir: Path,
    *,
    overwrite: bool = False,
    prewarm_lm: bool = True,
) -> dict[str, Any]:
    """Atomically install a verified pack; roll back fully on any failure.

    Model files go to ``models_dir``; the manifest and auxiliary files go to
    ``packs_dir/<id>/``. With ``prewarm_lm`` a binary CharLM cache is built
    best-effort after a clean install when the pack ships only the JSON LM.
    """
    manifest, payload = _load_verified(pack_path)
    pid = manifest["id"]
    models_dir = Path(models_dir)
    packs_dir = Path(packs_dir)
    pack_dir = packs_dir / pid

    model_targets: dict[str, Path] = {}
    aux_targets: dict[str, Path] = {}
    for entry in manifest["files"]:
        if entry["role"] in MODEL_ROLES:
            model_targets[entry["path"]] = models_dir / entry["path"].split("/", 1)[1]
        else:
            aux_targets[entry["path"]] = pack_dir / entry["path"]

    if pack_dir.exists() and not overwrite:
        raise PackError(f"Pack already installed: {pid}")
    if not overwrite:
        clash = [str(t.name) for t in model_targets.values() if t.exists()]
        if clash:
            raise PackError(f"Model files already exist: {sorted(clash)}")

    models_dir.mkdir(parents=True, exist_ok=True)
    packs_dir.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".pack-stage-", dir=packs_dir))
    backup = stage / "_backup"
    backup.mkdir()
    moved: list[tuple[Path, Path | None]] = []  # (final path, backup path or None)
    old_pack_dir_backup: Path | None = None
    try:
        staged: dict[str, Path] = {}
        for path, data in payload.items():
            sp = stage / "files" / path
            sp.parent.mkdir(parents=True, exist_ok=True)
            sp.write_bytes(data)
            staged[path] = sp
        record = {
            "id": pid,
            "version": manifest["version"],
            "name": manifest["name"],
            "installed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model_files": sorted(t.name for t in model_targets.values()),
            "manifest": manifest,
        }
        if manifest.get("runtime_hints"):
            record["runtime_hints"] = manifest["runtime_hints"]
        (stage / INSTALL_RECORD).write_text(
            json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

        # Remove previous install of this pack (overwrite) into backup.
        if pack_dir.exists():
            old_pack_dir_backup = backup / "old_pack_dir"
            pack_dir.replace(old_pack_dir_backup)
        for path, target in model_targets.items():
            bk: Path | None = None
            if target.exists():
                bk = backup / f"m_{len(moved)}"
                _move_file_safe(target, bk)
            moved.append((target, bk))
            _move_file_safe(staged[path], target)
        pack_dir.mkdir(parents=True)
        for path, target in aux_targets.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            staged[path].replace(target)
        (stage / INSTALL_RECORD).replace(pack_dir / INSTALL_RECORD)
        (pack_dir / MANIFEST_NAME).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    except BaseException:
        shutil.rmtree(pack_dir, ignore_errors=True)
        for target, bk in reversed(moved):
            try:
                if bk is not None and bk.exists():
                    target.unlink(missing_ok=True)
                    _move_file_safe(bk, target)
                else:
                    target.unlink(missing_ok=True)
            except OSError:
                pass
        if old_pack_dir_backup is not None and old_pack_dir_backup.exists():
            try:
                old_pack_dir_backup.replace(pack_dir)
            except OSError:
                pass
        raise
    finally:
        shutil.rmtree(stage, ignore_errors=True)

    prewarmed: str | None = None
    if prewarm_lm:
        roles = {e["role"]: e["path"] for e in manifest["files"]}
        if "charlm" in roles and "charlm_bin" not in roles:
            prewarmed = _prewarm_charlm_bin(models_dir / roles["charlm"].split("/", 1)[1], pack_dir)

    return {
        "id": pid,
        "version": manifest["version"],
        "pack_dir": str(pack_dir),
        "model_files": sorted(str(t) for t in model_targets.values()),
        "aux_files": sorted(str(t) for t in aux_targets.values()),
        "manifest": manifest,
        "runtime_hints": dict(manifest.get("runtime_hints") or {}),
        "prewarmed_files": [prewarmed] if prewarmed else [],
    }


def _lm_bin_path(lm_json: Path) -> Path:
    return lm_json.with_name(lm_json.name[: -len(CHARLM_SUFFIX)] + CHARLM_BIN_SUFFIX)


def _prewarm_charlm_bin(lm_json: Path, pack_dir: Path) -> str | None:
    """Best-effort binary cache next to the JSON LM; never raises."""
    bin_path = _lm_bin_path(lm_json)
    try:
        from typolith.engines.decoder import CharNgramLM

        lm = CharNgramLM.load(lm_json)
        tmp = bin_path.with_name(f".{bin_path.name}.{uuid.uuid4().hex}.tmp")
        try:
            lm.save_bin(tmp)
            tmp.replace(bin_path)
        finally:
            tmp.unlink(missing_ok=True)
    except Exception:
        # a stale cache must not outlive a replaced JSON LM
        try:
            bin_path.unlink(missing_ok=True)
        except OSError:
            pass
        return None
    try:
        rec_path = pack_dir / INSTALL_RECORD
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        rec["prewarmed_files"] = [bin_path.name]
        rec_path.write_text(json.dumps(rec, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except Exception:
        pass
    return str(bin_path)


def _read_record(pack_dir: Path) -> dict[str, Any] | None:
    rec = pack_dir / INSTALL_RECORD
    if not rec.is_file():
        return None
    try:
        data = json.loads(rec.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def list_installed_packs(packs_dir: Path) -> list[dict[str, Any]]:
    """Return install records for every installed pack, sorted by id."""
    packs_dir = Path(packs_dir)
    out: list[dict[str, Any]] = []
    if not packs_dir.is_dir():
        return out
    for child in sorted(packs_dir.iterdir()):
        if child.name.startswith(".") or not child.is_dir() or child.is_symlink():
            continue
        rec = _read_record(child)
        if rec is not None:
            out.append(rec)
    return out


def uninstall_pack(pack_id: str, models_dir: Path, packs_dir: Path) -> dict[str, Any]:
    """Remove an installed pack and the model files it provided."""
    pid = _safe_pack_id(pack_id)
    models_dir = Path(models_dir)
    pack_dir = Path(packs_dir) / pid
    rec = _read_record(pack_dir) if pack_dir.is_dir() else None
    if rec is None:
        raise PackError(f"Pack not installed: {pid}")
    removed: list[str] = []
    tracked_files: list[str] = [
        fname
        for fname in rec.get("model_files", [])
        if isinstance(fname, str) and _BASENAME_RE.match(fname)
    ]
    for entry in (rec.get("manifest") or {}).get("files", []):
        if isinstance(entry, dict) and entry.get("role") in {
            "ocr_model_int8",
            "ocr_student_int8",
            "ocr_skeptic_int8",
            "ocr_arbiter_int8",
        }:
            mpath = entry.get("path")
            if isinstance(mpath, str) and mpath.startswith("models/"):
                fname = mpath.split("/", 1)[1]
                if _BASENAME_RE.match(fname) and fname not in tracked_files:
                    tracked_files.append(fname)
    for fname in tracked_files:
        target = models_dir / fname
        if target.is_file() or target.is_symlink():
            target.unlink()
            removed.append(fname)
    for fname in rec.get("prewarmed_files", []):
        if isinstance(fname, str) and _BASENAME_RE.match(fname) and fname.endswith(CHARLM_BIN_SUFFIX):
            (models_dir / fname).unlink(missing_ok=True)
    shutil.rmtree(pack_dir)
    return {"id": pid, "removed_model_files": sorted(removed), "removed_pack_dir": str(pack_dir)}


# -------------------------------------------------------------------- export


def export_installed_model_as_pack(
    model_id: str,
    models_dir: Path,
    out_path: Path,
    *,
    name: str | None = None,
    version: str = "1.0.0",
    author: str = "",
    license_str: str = "",
    description: str = "",
    grapheme_palette: dict | None = None,
    runtime_hints: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Package ``<models_dir>/<model_id>.onnx`` with its sidecars into a pack."""
    if not _BASENAME_RE.match(model_id or ""):
        raise PackError(f"Invalid model id: {model_id!r}")
    models_dir = Path(models_dir)
    onnx = models_dir / f"{model_id}{MODEL_SUFFIX}"
    if not onnx.is_file():
        raise PackError(f"Installed model not found: {onnx.name}")
    def _pick_regular(*suffixes: str) -> Path | None:
        for sfx in suffixes:
            cand = models_dir / f"{model_id}{sfx}"
            if cand.is_file() and not cand.is_symlink():
                return cand
        return None

    onnx_int8 = _pick_regular(INT8_MODEL_SUFFIX)
    onnx_student = _pick_regular(STUDENT_MODEL_SUFFIX, STUDENT_BIGRU_SUFFIX)
    onnx_student_int8 = _pick_regular(STUDENT_INT8_SUFFIX, STUDENT_BIGRU_INT8_SUFFIX)
    student_meta = _pick_regular(STUDENT_META_SUFFIX, STUDENT_BIGRU_META_SUFFIX)
    onnx_skeptic = _pick_regular(SKEPTIC_MODEL_SUFFIX, ".skeptic.onnx")
    onnx_skeptic_int8 = _pick_regular(SKEPTIC_INT8_SUFFIX, ".skeptic.int8.onnx")
    skeptic_meta = _pick_regular(SKEPTIC_META_SUFFIX, ".skeptic.typolith-model.json")
    onnx_arbiter = _pick_regular(ARBITER_MODEL_SUFFIX)
    onnx_arbiter_int8 = _pick_regular(ARBITER_INT8_SUFFIX)
    arbiter_meta = _pick_regular(ARBITER_META_SUFFIX)
    conformal_gate = _pick_regular(CONFORMAL_GATE_SUFFIX)
    meta = models_dir / f"{model_id}{META_SUFFIX}"
    lm = models_dir / f"{model_id}{CHARLM_SUFFIX}"
    lm_bin = models_dir / f"{model_id}{CHARLM_BIN_SUFFIX}"
    lex = models_dir / f"{model_id}{LEXICON_SUFFIX}"

    meta_obj: dict[str, Any] = {}
    if meta.is_file():
        try:
            loaded = json.loads(meta.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                meta_obj = loaded
        except (OSError, json.JSONDecodeError):
            meta_obj = {}
    profile = meta_obj.get("script_profile")
    profiles = [profile] if isinstance(profile, str) and profile else []
    langs = meta_obj.get("languages")
    languages = [x for x in langs if isinstance(x, str)] if isinstance(langs, list) else []

    hints: dict[str, Any] = {}
    for key in HINT_KEYS_FROM_META:
        val = meta_obj.get(key)
        if key in (
            "auto_int8_cpu",
            "int8_model",
            "student_model",
            "skeptic_model",
            "arbiter_model",
            "conformal_gate",
            "lexicon_model",
        ):
            if val is not None:
                hints[key] = val
        elif key in ("width_buckets", "aux_style_labels"):
            if isinstance(val, list) and val:
                hints[key] = val
        elif isinstance(val, (int, float)) and not isinstance(val, bool) and val == val:
            hints[key] = val
    hints.update(runtime_hints or {})

    slug = re.sub(r"[^a-z0-9._-]+", "-", model_id.lower()).strip("-._") or "model"
    if len(slug) < 2:
        slug = f"{slug}-model"
    slug = slug[:64]
    return create_pack(
        out_path,
        pack_id=slug,
        name=name or model_id,
        version=version,
        description=description,
        author=author,
        license_str=license_str,
        script_profiles=profiles,
        languages=languages,
        ocr_model=onnx,
        ocr_model_int8=onnx_int8,
        ocr_student=onnx_student,
        ocr_student_int8=onnx_student_int8,
        ocr_student_meta=student_meta,
        ocr_skeptic=onnx_skeptic,
        ocr_skeptic_int8=onnx_skeptic_int8,
        ocr_skeptic_meta=skeptic_meta,
        ocr_arbiter=onnx_arbiter,
        ocr_arbiter_int8=onnx_arbiter_int8,
        ocr_arbiter_meta=arbiter_meta,
        conformal_gate=conformal_gate,
        ocr_meta=meta if meta.is_file() else None,
        charlm=lm if lm.is_file() else None,
        charlm_bin=lm_bin if lm_bin.is_file() and not lm_bin.is_symlink() else None,
        lexicon=lex if lex.is_file() and not lex.is_symlink() else None,
        grapheme_palette=grapheme_palette,
        runtime_hints=hints or None,
    )
