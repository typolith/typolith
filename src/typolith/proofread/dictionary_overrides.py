"""Persistent project-level dictionary settings and manual split/merge overrides."""

from __future__ import annotations

import json
import os
import tempfile
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from typolith.proofread.dictionary_engine import (
    VALID_LAYOUT_MODES,
    VALID_NUMBERING_MODES,
)
from typolith.proofread.structure import VALID_ALPHABET_PROFILES

if TYPE_CHECKING:
    from typolith.storage.project import TypolithProject

DICTIONARY_OVERRIDES_FILENAME = "dictionary_overrides.json"

DEFAULT_DICTIONARY_SETTINGS: dict[str, Any] = {
    "alphabet_profile": "auto",
    "layout_mode": "auto",
    "numbering_mode": "auto",
    "exclude_apparatus": True,
    "allow_multi_alphabet": True,
}

VALID_OVERRIDE_ACTIONS = ("force", "suppress", "clear", "reset_overrides", "reset_all")

_OVERRIDES_LOCKS_GUARD = threading.Lock()
_OVERRIDES_LOCKS: dict[Path, threading.Lock] = {}


def _get_overrides_lock(path: Path) -> threading.Lock:
    resolved = path.resolve()
    with _OVERRIDES_LOCKS_GUARD:
        lock = _OVERRIDES_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _OVERRIDES_LOCKS[resolved] = lock
        return lock


def _resolve_root(project_or_root: TypolithProject | Path | str) -> Path:
    if isinstance(project_or_root, (Path, str, os.PathLike)):
        return Path(project_or_root)
    return Path(project_or_root.root)


def dictionary_overrides_path(
    project_or_root: TypolithProject | Path | str,
) -> Path:
    """Return path to ``dictionary_overrides.json`` for a project or root dir."""
    return _resolve_root(project_or_root) / DICTIONARY_OVERRIDES_FILENAME


def _normalize_pairs(raw: Any) -> list[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    if isinstance(raw, (list, tuple)):
        for item in raw:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                continue
            page_id, line_id = item
            if not isinstance(page_id, str) or not isinstance(line_id, str):
                continue
            page_id = page_id.strip()
            line_id = line_id.strip()
            if page_id and line_id:
                pairs.add((page_id, line_id))
    return sorted(pairs)


def _normalize_settings(raw: Any) -> dict[str, Any]:
    source: Mapping[str, Any] = raw if isinstance(raw, Mapping) else {}
    alphabet_profile = source.get(
        "alphabet_profile", DEFAULT_DICTIONARY_SETTINGS["alphabet_profile"]
    )
    if alphabet_profile not in VALID_ALPHABET_PROFILES:
        alphabet_profile = "auto"
    layout_mode = source.get("layout_mode", DEFAULT_DICTIONARY_SETTINGS["layout_mode"])
    if layout_mode not in VALID_LAYOUT_MODES:
        layout_mode = "auto"
    numbering_mode = source.get(
        "numbering_mode", DEFAULT_DICTIONARY_SETTINGS["numbering_mode"]
    )
    if numbering_mode not in VALID_NUMBERING_MODES:
        numbering_mode = "auto"
    return {
        "alphabet_profile": alphabet_profile,
        "layout_mode": layout_mode,
        "numbering_mode": numbering_mode,
        "exclude_apparatus": bool(
            source.get("exclude_apparatus", DEFAULT_DICTIONARY_SETTINGS["exclude_apparatus"])
        ),
        "allow_multi_alphabet": bool(
            source.get(
                "allow_multi_alphabet", DEFAULT_DICTIONARY_SETTINGS["allow_multi_alphabet"]
            )
        ),
    }


def _normalized_payload(payload: Any) -> dict[str, Any]:
    source: Mapping[str, Any] = payload if isinstance(payload, Mapping) else {}
    suppress = _normalize_pairs(source.get("suppress_headwords"))
    suppress_set = set(suppress)
    force = [
        pair for pair in _normalize_pairs(source.get("force_headwords")) if pair not in suppress_set
    ]
    return {
        "version": 1,
        "settings": _normalize_settings(source.get("settings")),
        "force_headwords": [[page_id, line_id] for page_id, line_id in force],
        "suppress_headwords": [[page_id, line_id] for page_id, line_id in suppress],
    }


def load_dictionary_overrides(
    project_or_root: TypolithProject | Path | str,
) -> dict[str, Any]:
    """Load normalized dictionary settings and manual overrides safely."""
    path = dictionary_overrides_path(project_or_root)
    raw: Any = None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raw = None
    if not isinstance(raw, dict):
        raw = {}
    return _normalized_payload(raw)


def save_dictionary_overrides(
    project_or_root: TypolithProject | Path | str,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    """Normalize and atomically persist ``dictionary_overrides.json``."""
    path = dictionary_overrides_path(project_or_root)
    normalized = _normalized_payload(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            json.dump(normalized, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    return normalized


def update_dictionary_overrides(
    project_or_root: TypolithProject | Path | str,
    *,
    action: str | None = None,
    page_id: str | None = None,
    line_id: str | None = None,
    settings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply a split/merge action or settings patch to dictionary overrides."""
    if action is not None and action not in VALID_OVERRIDE_ACTIONS:
        raise ValueError(f"Unsupported override action: {action!r}")

    path = dictionary_overrides_path(project_or_root)
    with _get_overrides_lock(path):
        state = load_dictionary_overrides(project_or_root)
        force = {(pair[0], pair[1]) for pair in state["force_headwords"]}
        suppress = {(pair[0], pair[1]) for pair in state["suppress_headwords"]}

        if action in ("force", "suppress", "clear"):
            pid = page_id.strip() if isinstance(page_id, str) else ""
            lid = line_id.strip() if isinstance(line_id, str) else ""
            if not pid or not lid:
                raise ValueError(f"Action {action!r} requires non-empty page_id and line_id")
            pair = (pid, lid)
            if action == "force":
                force.add(pair)
                suppress.discard(pair)
            elif action == "suppress":
                suppress.add(pair)
                force.discard(pair)
            else:
                force.discard(pair)
                suppress.discard(pair)
        elif action == "reset_overrides":
            force.clear()
            suppress.clear()
        elif action == "reset_all":
            force.clear()
            suppress.clear()

        new_settings = dict(state["settings"])
        if action == "reset_all":
            new_settings = dict(DEFAULT_DICTIONARY_SETTINGS)

        if settings is not None:
            if not isinstance(settings, Mapping):
                raise ValueError("settings must be a mapping")
            for key, value in settings.items():
                if key == "alphabet_profile":
                    if value not in VALID_ALPHABET_PROFILES:
                        raise ValueError(f"Unsupported alphabet_profile: {value!r}")
                    new_settings[key] = value
                elif key == "layout_mode":
                    if value not in VALID_LAYOUT_MODES:
                        raise ValueError(f"Unsupported layout_mode: {value!r}")
                    new_settings[key] = value
                elif key == "numbering_mode":
                    if value not in VALID_NUMBERING_MODES:
                        raise ValueError(f"Unsupported numbering_mode: {value!r}")
                    new_settings[key] = value
                elif key in ("exclude_apparatus", "allow_multi_alphabet"):
                    new_settings[key] = bool(value)

        payload = {
            "version": 1,
            "settings": new_settings,
            "force_headwords": [[p, l] for p, l in sorted(force)],
            "suppress_headwords": [[p, l] for p, l in sorted(suppress)],
        }
        return save_dictionary_overrides(project_or_root, payload)


def resolve_effective_dictionary_options(
    project_or_root: TypolithProject | Path | str | None,
    *,
    alphabet_profile: str | None = None,
    layout_mode: str | None = None,
    numbering_mode: str | None = None,
    exclude_apparatus: bool | None = None,
    allow_multi_alphabet: bool | None = None,
) -> dict[str, Any]:
    """Merge explicit call options over saved project dictionary settings and overrides."""
    if project_or_root is None:
        loaded: dict[str, Any] = {
            "version": 1,
            "settings": dict(DEFAULT_DICTIONARY_SETTINGS),
            "force_headwords": [],
            "suppress_headwords": [],
        }
    else:
        loaded = load_dictionary_overrides(project_or_root)

    settings = loaded["settings"]
    eff_alpha = settings["alphabet_profile"]
    if alphabet_profile is not None:
        if alphabet_profile not in VALID_ALPHABET_PROFILES:
            raise ValueError(f"Unsupported alphabet_profile: {alphabet_profile!r}")
        eff_alpha = alphabet_profile

    eff_layout = settings["layout_mode"]
    if layout_mode is not None:
        if layout_mode not in VALID_LAYOUT_MODES:
            raise ValueError(f"Unsupported layout_mode: {layout_mode!r}")
        eff_layout = layout_mode

    eff_numbering = settings["numbering_mode"]
    if numbering_mode is not None:
        if numbering_mode not in VALID_NUMBERING_MODES:
            raise ValueError(f"Unsupported numbering_mode: {numbering_mode!r}")
        eff_numbering = numbering_mode

    eff_exclude = (
        settings["exclude_apparatus"] if exclude_apparatus is None else bool(exclude_apparatus)
    )
    eff_multi = (
        settings["allow_multi_alphabet"]
        if allow_multi_alphabet is None
        else bool(allow_multi_alphabet)
    )

    return {
        "alphabet_profile": eff_alpha,
        "layout_mode": eff_layout,
        "numbering_mode": eff_numbering,
        "exclude_apparatus": bool(eff_exclude),
        "allow_multi_alphabet": bool(eff_multi),
        "force_headwords": {(p, l) for p, l in loaded["force_headwords"]},
        "suppress_headwords": {(p, l) for p, l in loaded["suppress_headwords"]},
    }
