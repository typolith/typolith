"""Unified `.typolith-pack` contract validation, shared resource checks, and recalibration planning."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any

CONTRACT_SCHEMA = "typolith-pack-contract/1.0"

CONTRACT_COMPONENTS = (
    "codec",
    "transcription_profile",
    "crop_recipe",
    "layout_engine",
    "restore_engine",
    "weights",
    "language_model",
    "calibrator",
    "ort_runtime",
)

SHARED_RESOURCE_ROLES = ("layout_model", "restore_model", "style_model", "font_bundle")

COMPONENT_DEPENDENCIES: dict[str, tuple[str, ...]] = {
    "codec": ("weights", "language_model", "calibrator"),
    "transcription_profile": ("weights", "language_model", "calibrator"),
    "crop_recipe": ("weights", "calibrator"),
    "layout_engine": ("crop_recipe", "calibrator"),
    "restore_engine": ("crop_recipe", "calibrator"),
    "weights": ("calibrator",),
    "language_model": ("calibrator",),
    "calibrator": (),
    "ort_runtime": (),
}

COMPONENT_TEST_TARGETS: dict[str, tuple[str, ...]] = {
    "codec": ("tests/test_packs.py", "tests/test_stage32_pack_contract.py", "tests/test_decoder.py"),
    "transcription_profile": (
        "tests/test_packs.py",
        "tests/test_stage32_pack_contract.py",
        "tests/test_style_grammar.py",
    ),
    "crop_recipe": ("tests/test_sk_crop_v2.py", "tests/test_stage32_pack_contract.py"),
    "layout_engine": ("tests/test_layout_and_onnx.py", "tests/test_layout_v3_engine.py"),
    "restore_engine": ("tests/test_restore_onnx.py",),
    "weights": ("tests/test_cascade_12in1.py", "tests/test_packs.py", "tests/test_stage32_pack_contract.py"),
    "language_model": (
        "tests/test_decoder.py",
        "tests/test_cascade_12in1.py",
        "tests/test_stage32_pack_contract.py",
    ),
    "calibrator": ("tests/test_cascade_12in1.py", "tests/test_stage32_pack_contract.py"),
    "ort_runtime": (
        "tests/test_memory_budget_stage22.py",
        "tests/test_engines_crossplatform.py",
        "tests/test_stage25_stress_book.py",
    ),
}

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SHARED_COMPARE_FIELDS = ("role", "asset_id", "filename", "version", "sha256", "size_bytes")


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and _SHA256_RE.fullmatch(value) is not None


def _is_safe_filename(value: Any) -> bool:
    return (
        isinstance(value, str)
        and "/" not in value
        and "\\" not in value
        and _SAFE_NAME_RE.fullmatch(value) is not None
    )


def _is_non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_nonnegative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _add_error(errors: list[str], message: str) -> None:
    if message not in errors:
        errors.append(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_contract_digest(
    schema: str,
    components: dict[str, Any],
    shared_resources: list[dict[str, Any]],
) -> str:
    payload = {
        "schema": schema,
        "components": components,
        "shared_resources": shared_resources,
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def build_shared_resource_ref(
    role: str,
    asset_id: str,
    filename: str,
    *,
    version: str,
    path: Path | None = None,
    sha256: str | None = None,
    size_bytes: int | None = None,
) -> dict[str, Any]:
    if role not in SHARED_RESOURCE_ROLES:
        raise ValueError(f"invalid shared resource role: {role!r}")
    if not _is_non_empty_str(asset_id):
        raise ValueError("shared resource asset_id must be a non-empty string")
    if not _is_non_empty_str(version):
        raise ValueError("shared resource version must be a non-empty string")
    if not _is_safe_filename(filename):
        raise ValueError(f"invalid shared resource filename: {filename!r}")

    if path is not None:
        resource_path = Path(path)
        if not resource_path.is_file():
            raise ValueError(f"shared resource path is not a regular file: {resource_path}")
        actual_size = resource_path.stat().st_size
        actual_sha = sha256_file(resource_path)
        if sha256 is not None and sha256 != actual_sha:
            raise ValueError(f"sha256 does not match shared resource path: {resource_path}")
        if size_bytes is not None:
            if not _is_nonnegative_int(size_bytes) or int(size_bytes) != actual_size:
                raise ValueError(f"size_bytes does not match shared resource path: {resource_path}")
        final_sha = actual_sha
        final_size = actual_size
    else:
        if not _is_sha256(sha256):
            raise ValueError("shared resource sha256 must be a 64-character lowercase hex digest")
        if not _is_nonnegative_int(size_bytes):
            raise ValueError("shared resource size_bytes must be a non-negative integer")
        final_sha = sha256
        final_size = int(size_bytes)

    return {
        "role": role,
        "asset_id": asset_id,
        "filename": filename,
        "version": version,
        "sha256": final_sha,
        "size_bytes": final_size,
    }


def _walk_sha256_errors(value: Any, label: str, errors: list[str]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "sha256":
                if not _is_sha256(item):
                    _add_error(errors, f"{label}: invalid sha256 value")
            elif key not in ("file_hashes", "files") and isinstance(item, (dict, list)):
                _walk_sha256_errors(item, label, errors)
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, (dict, list)):
                _walk_sha256_errors(item, label, errors)


def _validate_component_fields(name: str, value: dict[str, Any], errors: list[str]) -> None:
    if "file_hashes" in value:
        file_hashes = value["file_hashes"]
        if not isinstance(file_hashes, dict):
            _add_error(errors, f"component {name!r}: file_hashes must be an object")
        else:
            for path_key, digest in file_hashes.items():
                if not isinstance(path_key, str) or not path_key:
                    _add_error(errors, f"component {name!r}: file_hashes keys must be non-empty strings")
                if not _is_sha256(digest):
                    _add_error(errors, f"component {name!r}: invalid sha256 in file_hashes")

    if "files" in value:
        files = value["files"]
        if isinstance(files, dict):
            for path_key, digest in files.items():
                if not isinstance(path_key, str) or not path_key:
                    _add_error(errors, f"component {name!r}: files keys must be non-empty strings")
                if not _is_sha256(digest):
                    _add_error(errors, f"component {name!r}: invalid sha256 in files")
        elif isinstance(files, list):
            for index, entry in enumerate(files):
                if not isinstance(entry, dict):
                    _add_error(errors, f"component {name!r}: files[{index}] must be an object")
                    continue
                path_value = entry.get("path")
                if not isinstance(path_value, str) or not path_value:
                    _add_error(errors, f"component {name!r}: files[{index}].path must be a non-empty string")
                if not _is_sha256(entry.get("sha256")):
                    _add_error(errors, f"component {name!r}: files[{index}] has invalid sha256")
        else:
            _add_error(errors, f"component {name!r}: files must be an object or list")


def _validate_component_value(name: str, value: Any) -> list[str]:
    if not isinstance(value, dict) or not value:
        return [f"component {name!r} must be a non-empty object"]

    errors: list[str] = []
    try:
        _canonical_json(value)
    except (TypeError, ValueError) as exc:
        _add_error(errors, f"component {name!r} is not JSON-serializable without NaN/Inf: {exc}")

    _walk_sha256_errors(value, f"component {name!r}", errors)
    _validate_component_fields(name, value, errors)
    return errors


def _shared_ref_errors(ref: Any, label: str) -> list[str]:
    if not isinstance(ref, dict):
        return [f"{label} must be an object"]

    errors: list[str] = []
    if ref.get("role") not in SHARED_RESOURCE_ROLES:
        _add_error(errors, f"{label}: invalid role {ref.get('role')!r}")
    if not _is_non_empty_str(ref.get("asset_id")):
        _add_error(errors, f"{label}: asset_id must be a non-empty string")
    if not _is_safe_filename(ref.get("filename")):
        _add_error(errors, f"{label}: invalid filename")
    if not _is_non_empty_str(ref.get("version")):
        _add_error(errors, f"{label}: version must be a non-empty string")
    if not _is_sha256(ref.get("sha256")):
        _add_error(errors, f"{label}: invalid sha256")
    if not _is_nonnegative_int(ref.get("size_bytes")):
        _add_error(errors, f"{label}: size_bytes must be a non-negative integer")
    return errors


def _validate_shared_resources(value: Any) -> list[str]:
    if not isinstance(value, list):
        return ["shared_resources must be a list"]

    errors: list[str] = []
    seen: set[tuple[str, str]] = set()
    for index, ref in enumerate(value):
        label = f"shared_resources[{index}]"
        errors.extend(_shared_ref_errors(ref, label))
        if isinstance(ref, dict):
            role = ref.get("role")
            filename = ref.get("filename")
            if isinstance(role, str) and isinstance(filename, str):
                key = (role, filename)
                if key in seen:
                    _add_error(errors, f"duplicate shared resource {role}:{filename}")
                else:
                    seen.add(key)
    return errors


def build_pack_contract(
    *,
    components: dict[str, dict[str, Any]],
    shared_resources: list[dict[str, Any]] | None = None,
    notes: str = "",
) -> dict[str, Any]:
    if not isinstance(components, dict) or not components:
        raise ValueError("components must be a non-empty object")

    errors: list[str] = []
    for name in components:
        if name not in CONTRACT_COMPONENTS:
            errors.append(f"unknown component {name!r}")
    for name, value in components.items():
        errors.extend(_validate_component_value(str(name), value))

    if shared_resources is not None:
        errors.extend(_validate_shared_resources(shared_resources))

    if errors:
        raise ValueError("; ".join(dict.fromkeys(errors)))

    norm_components = copy.deepcopy(components)
    norm_shared = [] if shared_resources is None else copy.deepcopy(shared_resources)
    norm_shared.sort(key=lambda item: (item["role"], item["asset_id"], item["filename"]))

    digest = _canonical_contract_digest(CONTRACT_SCHEMA, norm_components, norm_shared)
    return {
        "schema": CONTRACT_SCHEMA,
        "components": norm_components,
        "shared_resources": norm_shared,
        "notes": str(notes),
        "contract_digest": digest,
    }


def _index_declared_files(declared_files: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    by_path: dict[str, dict[str, Any]] = {}
    basename_entries: dict[str, list[dict[str, Any]]] = {}
    for entry in declared_files:
        if not isinstance(entry, dict):
            continue
        path_value = entry.get("path")
        if not isinstance(path_value, str) or not path_value:
            continue
        by_path[path_value] = entry
        basename = path_value.replace("\\", "/").rsplit("/", 1)[-1]
        if basename:
            basename_entries.setdefault(basename, []).append(entry)
    unique_basenames = {name: entries[0] for name, entries in basename_entries.items() if len(entries) == 1}
    return by_path, unique_basenames


def _resolve_declared_path(
    path_value: str,
    by_path: dict[str, dict[str, Any]],
    unique_basenames: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    entry = by_path.get(path_value)
    if entry is not None:
        return entry
    basename = path_value.replace("\\", "/").rsplit("/", 1)[-1]
    return unique_basenames.get(basename)


def _check_path_sha_pairs(
    value: Any,
    label: str,
    by_path: dict[str, dict[str, Any]],
    unique_basenames: dict[str, dict[str, Any]],
    errors: list[str],
) -> None:
    if isinstance(value, dict):
        path_value = value.get("path")
        if isinstance(path_value, str) and path_value:
            entry = _resolve_declared_path(path_value, by_path, unique_basenames)
            if entry is None:
                _add_error(errors, f"{label}: declared file missing for {path_value!r}")
            elif "sha256" in value:
                declared_sha = entry.get("sha256")
                if not isinstance(declared_sha, str) or declared_sha != value["sha256"]:
                    _add_error(errors, f"{label}: sha256 mismatch for declared file {path_value!r}")
        for key, item in value.items():
            if isinstance(item, (dict, list)):
                _check_path_sha_pairs(item, f"{label}.{key}", by_path, unique_basenames, errors)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            if isinstance(item, (dict, list)):
                _check_path_sha_pairs(item, f"{label}[{index}]", by_path, unique_basenames, errors)


def _check_declared_files(
    components: dict[str, Any],
    declared_files: list[dict[str, Any]],
    errors: list[str],
) -> None:
    by_path, unique_basenames = _index_declared_files(declared_files)
    for component_name, component in components.items():
        if not isinstance(component, dict):
            continue
        for field in ("file_hashes", "files"):
            mapping = component.get(field)
            if not isinstance(mapping, dict):
                continue
            for path_value, digest in mapping.items():
                if not isinstance(path_value, str):
                    continue
                entry = _resolve_declared_path(path_value, by_path, unique_basenames)
                if entry is None:
                    _add_error(
                        errors,
                        f"component {component_name!r}: declared file missing for {path_value!r}",
                    )
                    continue
                declared_sha = entry.get("sha256")
                if not isinstance(declared_sha, str) or declared_sha != digest:
                    _add_error(
                        errors,
                        f"component {component_name!r}: sha256 mismatch for declared file {path_value!r}",
                    )
        _check_path_sha_pairs(
            component,
            f"component {component_name!r}",
            by_path,
            unique_basenames,
            errors,
        )


def validate_pack_contract(
    contract: Any,
    *,
    declared_files: list[dict[str, Any]] | None = None,
) -> list[str]:
    if not isinstance(contract, dict):
        return ["contract must be an object"]

    errors: list[str] = []
    if contract.get("schema") != CONTRACT_SCHEMA:
        errors.append(f"schema must be {CONTRACT_SCHEMA!r}")

    components = contract.get("components")
    if not isinstance(components, dict) or not components:
        errors.append("components must be a non-empty object")
    else:
        for name, value in components.items():
            if name not in CONTRACT_COMPONENTS:
                errors.append(f"unknown component {name!r}")
            errors.extend(_validate_component_value(str(name), value))

    shared_resources = contract.get("shared_resources", [])
    if not isinstance(shared_resources, list):
        errors.append("shared_resources must be a list")
    else:
        errors.extend(_validate_shared_resources(shared_resources))

    digest = contract.get("contract_digest")
    if not _is_sha256(digest):
        errors.append("contract_digest must be a 64-character lowercase hex sha256")

    if isinstance(components, dict) and isinstance(shared_resources, list):
        try:
            expected_digest = _canonical_contract_digest(CONTRACT_SCHEMA, components, shared_resources)
        except (TypeError, ValueError) as exc:
            _add_error(errors, f"contract cannot be canonicalized: {exc}")
        else:
            if digest != expected_digest:
                _add_error(errors, "contract_digest does not match contract contents")

    if declared_files is not None:
        if not isinstance(declared_files, list):
            errors.append("declared_files must be a list")
        elif isinstance(components, dict):
            _check_declared_files(components, declared_files, errors)

    return errors


def verify_shared_resources(contract: dict[str, Any], shared_dirs: list[Path]) -> dict[str, Any]:
    errors = validate_pack_contract(contract)
    if errors:
        raise ValueError("invalid pack contract: " + "; ".join(errors))

    shared_resources = contract.get("shared_resources", [])
    if not shared_resources:
        return {"ok": True, "checked": 0, "missing": [], "mismatched": [], "resolved": {}}

    missing: list[str] = []
    mismatched: list[str] = []
    resolved: dict[str, str] = {}

    for ref in shared_resources:
        key = f"{ref['role']}:{ref['filename']}"
        candidate: Path | None = None
        for directory in shared_dirs:
            current = Path(directory) / ref["filename"]
            if current.is_file() and not current.is_symlink():
                candidate = current
                break
        if candidate is None:
            missing.append(key)
            continue
        actual_size = candidate.stat().st_size
        actual_sha = sha256_file(candidate)
        if actual_size != ref["size_bytes"] or actual_sha != ref["sha256"]:
            mismatched.append(key)
        else:
            resolved[key] = str(candidate)

    return {
        "ok": not missing and not mismatched,
        "checked": len(shared_resources),
        "missing": missing,
        "mismatched": mismatched,
        "resolved": resolved,
    }


def plan_recalibration_and_tests(
    old_contract: dict[str, Any],
    new_contract: dict[str, Any],
) -> dict[str, Any]:
    old_components = old_contract.get("components", {})
    new_components = new_contract.get("components", {})
    if not isinstance(old_components, dict):
        old_components = {}
    if not isinstance(new_components, dict):
        new_components = {}

    changed_set: set[str] = set()
    for name in CONTRACT_COMPONENTS:
        old_value = old_components.get(name)
        new_value = new_components.get(name)
        if _canonical_json(old_value) != _canonical_json(new_value):
            changed_set.add(name)

    old_shared: dict[tuple[Any, Any], tuple[Any, ...]] = {}
    for ref in old_contract.get("shared_resources", []) or []:
        if isinstance(ref, dict):
            key = (ref.get("role"), ref.get("filename"))
            old_shared[key] = tuple(ref.get(field) for field in _SHARED_COMPARE_FIELDS)

    new_shared: dict[tuple[Any, Any], tuple[Any, ...]] = {}
    for ref in new_contract.get("shared_resources", []) or []:
        if isinstance(ref, dict):
            key = (ref.get("role"), ref.get("filename"))
            new_shared[key] = tuple(ref.get(field) for field in _SHARED_COMPARE_FIELDS)

    changed_shared_resources: list[str] = []
    changed_roles: set[Any] = set()
    for key in sorted(set(old_shared) | set(new_shared), key=lambda item: (str(item[0]), str(item[1]))):
        if old_shared.get(key) != new_shared.get(key):
            role, filename = key
            changed_shared_resources.append(f"{role}:{filename}")
            changed_roles.add(role)

    if "layout_model" in changed_roles or "style_model" in changed_roles:
        changed_set.add("layout_engine")
    if "restore_model" in changed_roles:
        changed_set.add("restore_engine")

    changed_components = [name for name in CONTRACT_COMPONENTS if name in changed_set]

    affected_set = set(changed_components)
    stack = list(changed_components)
    while stack:
        current = stack.pop()
        for dependency in COMPONENT_DEPENDENCIES.get(current, ()):
            if dependency not in affected_set:
                affected_set.add(dependency)
                stack.append(dependency)

    affected_components = [name for name in CONTRACT_COMPONENTS if name in affected_set]

    recommended_tests: list[str] = []
    for name in affected_components:
        for target in COMPONENT_TEST_TARGETS.get(name, ()):
            if target not in recommended_tests:
                recommended_tests.append(target)

    if (changed_components or changed_shared_resources) and "tests/test_stage32_pack_contract.py" not in recommended_tests:
        recommended_tests.append("tests/test_stage32_pack_contract.py")

    return {
        "changed_components": changed_components,
        "affected_components": affected_components,
        "changed_shared_resources": changed_shared_resources,
        "needs_recalibration": "calibrator" in affected_components,
        "needs_optical_retrain": "weights" in affected_components,
        "recommended_tests": recommended_tests,
    }
