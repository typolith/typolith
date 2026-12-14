"""Non-destructive field-photo quality gate for Typolith."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from typolith.engines.memory_budget import downsample_for_analysis
from typolith.ir.models import Page

_PREFIX_RE = re.compile(r"^\s*(?:pp?\.|fol\.|ff?\.|л\.|стр\.)\s*", re.IGNORECASE)
_SIDE_SUFFIX_RE = re.compile(
    r"^(.*?)\s*(recto|verso|об\.?|r|v|л\.?)\s*$", re.IGNORECASE
)
_ROMAN_PATTERN = re.compile(
    r"^M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})$"
)
_ROMAN_VALUES = {
    "I": 1,
    "V": 5,
    "X": 10,
    "L": 50,
    "C": 100,
    "D": 500,
    "M": 1000,
}
_SIG_RE = re.compile(r"^([A-Za-zА-Яа-яЁё])\s*([0-9]{1,2})$")

_SLAV_UNIT = {
    "а": 1,
    "в": 2,
    "г": 3,
    "д": 4,
    "е": 5,
    "ѕ": 6,
    "з": 7,
    "и": 8,
    "ѳ": 9,
}
_SLAV_TEN = {
    "і": 10,
    "ї": 10,
    "к": 20,
    "л": 30,
    "м": 40,
    "н": 50,
    "ѯ": 60,
    "о": 70,
    "п": 80,
    "ч": 90,
}
_SLAV_HUND = {
    "р": 100,
    "с": 200,
    "т": 300,
    "у": 400,
    "ѵ": 400,
    "ф": 500,
    "х": 600,
    "ѱ": 700,
    "ѡ": 800,
    "ц": 900,
}
_SLAV_MARKS = "\u0483\u0487"
_THOUSANDS_SIGN = "\u0482"

_REGION_PRIORITY = ("page-number", "header", "footer", "signature")


def _slav_lookup(ch: str) -> tuple[int, int] | None:
    if ch in _SLAV_UNIT:
        return _SLAV_UNIT[ch], 1
    if ch in _SLAV_TEN:
        return _SLAV_TEN[ch], 2
    if ch in _SLAV_HUND:
        return _SLAV_HUND[ch], 3
    return None


def _strip_prefixes(text: str) -> str:
    while True:
        new = _PREFIX_RE.sub("", text, count=1)
        if new == text:
            return text
        text = new


def _normalize_side(token: str) -> str | None:
    t = token.strip().lower().rstrip(".")
    if t in ("r", "recto", "л"):
        return "r"
    if t in ("v", "verso", "об"):
        return "v"
    return None


def _roman_to_int(tok: str) -> int | None:
    upper = tok.upper()
    if not upper or not _ROMAN_PATTERN.match(upper):
        return None
    total = 0
    prev = 0
    for ch in reversed(upper):
        value = _ROMAN_VALUES.get(ch)
        if value is None:
            return None
        if value < prev:
            total -= value
        else:
            total += value
            prev = value
    if total < 1 or total > 3999:
        return None
    return total


def _parse_slavonic(text: str) -> int | None:
    has_thousands = _THOUSANDS_SIGN in text
    core = [
        c
        for c in text.lower()
        if c not in _SLAV_MARKS
        and c != _THOUSANDS_SIGN
        and not c.isspace()
    ]
    if not core or len(core) > 4:
        return None
    if len(set(core)) != len(core):
        return None
    vals: list[int] = []
    ranks: list[int] = []
    for ch in core:
        mapped = _slav_lookup(ch)
        if mapped is None:
            return None
        vals.append(mapped[0])
        ranks.append(mapped[1])
    total = 0
    prev_rank: int | None = None
    for index, (value, rank) in enumerate(zip(vals, ranks)):
        is_last = index == len(vals) - 1
        if prev_rank is not None:
            if rank < prev_rank:
                pass
            elif rank > prev_rank:
                if prev_rank == 1 and value == 10 and is_last:
                    pass
                else:
                    return None
            else:
                return None
        total += value
        prev_rank = rank
    if has_thousands:
        total *= 1000
    if total < 1 or total > 5000:
        return None
    return total


def _parse_numeric_token(tok: str) -> tuple[int, str] | None:
    if re.fullmatch(r"[0-9]{1,4}", tok):
        value = int(tok)
        if 1 <= value <= 5000:
            return value, "arabic"
    if re.fullmatch(r"[ivxlcdmIVXLCDM]+", tok):
        value = _roman_to_int(tok)
        if value is not None:
            return value, "roman"
    slav = _parse_slavonic(tok)
    if slav is not None:
        return slav, "slavonic"
    return None


def _split_trailing_side(text: str) -> tuple[str, str] | None:
    match = _SIDE_SUFFIX_RE.match(text)
    if not match:
        return None
    num_text = match.group(1).strip()
    side = _normalize_side(match.group(2))
    if not num_text or side is None:
        return None
    return num_text, side


def _folio_result(
    value: int | None,
    side: str | None,
    system: str,
    raw: str,
    *,
    quire: str | None = None,
    leaf: int | None = None,
) -> dict[str, Any]:
    return {
        "value": value,
        "side": side,
        "system": system,
        "raw": raw,
        "quire": quire,
        "leaf": leaf,
    }


def parse_folio_token(text: str) -> dict[str, Any] | None:
    """Parse a folio/page token into a structured numbering description."""
    if text is None:
        return None
    raw = str(text).strip()
    if not raw:
        return None
    cleaned = re.sub(r"[\[\]()]", " ", raw).strip()
    cleaned = _strip_prefixes(cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return None

    whole = _parse_numeric_token(cleaned)
    if whole is not None:
        return _folio_result(whole[0], None, whole[1], raw)

    side_split = _split_trailing_side(cleaned)
    if side_split is not None:
        num_text, side = side_split
        parsed = _parse_numeric_token(num_text)
        if parsed is not None:
            return _folio_result(parsed[0], side, parsed[1], raw)

    sig_match = _SIG_RE.match(cleaned)
    if sig_match:
        leaf = int(sig_match.group(2))
        if 1 <= leaf <= 16:
            return _folio_result(
                None,
                None,
                "signature",
                raw,
                quire=sig_match.group(1).upper(),
                leaf=leaf,
            )
    return None


def _line_vertical_center(line: Any) -> float | None:
    points = list(line.polygon or []) or list(line.baseline or [])
    if not points:
        return None
    ys = [float(pt[1]) for pt in points if len(pt) >= 2]
    if not ys:
        return None
    return sum(ys) / len(ys)


def extract_page_folio(page: Page) -> dict[str, Any] | None:
    """Find the folio/page-number token for a page, preferring numeric matches."""
    signature_match: dict[str, Any] | None = None
    for target in _REGION_PRIORITY:
        for region in page.regions:
            if region.region_type != target:
                continue
            for line in region.lines:
                parsed = parse_folio_token(line.text)
                if parsed is None:
                    continue
                if parsed.get("value") is not None:
                    return parsed
                if signature_match is None:
                    signature_match = parsed
    if signature_match is not None:
        return signature_match

    height = float(page.height or 0)
    if height <= 0:
        return None
    for region in page.regions:
        for line in region.lines:
            text = (line.text or "").strip()
            if not text or len(text) > 24:
                continue
            center = _line_vertical_center(line)
            if center is None:
                continue
            if center <= 0.15 * height or center >= 0.85 * height:
                parsed = parse_folio_token(text)
                if parsed is None:
                    continue
                if parsed.get("value") is not None:
                    return parsed
                if signature_match is None:
                    signature_match = parsed
    return signature_match


def _numbering_finding(
    kind: str,
    severity: str,
    page_id: Any,
    reference_page_id: Any,
    reason: str,
    **extra: Any,
) -> dict[str, Any]:
    finding = {
        "kind": kind,
        "severity": severity,
        "page_id": page_id,
        "reference_page_id": reference_page_id,
        "reason": reason,
    }
    finding.update(extra)
    return finding


def detect_numbering_breaks(
    page_folios: list[tuple[str, dict[str, Any] | None]],
) -> list[dict[str, Any]]:
    """Report backwards, duplicate, gap, or side-skip folio progressions."""
    findings: list[dict[str, Any]] = []
    prev_pid: str | None = None
    prev_folio: dict[str, Any] | None = None
    unparsed_between = 0
    for pid, folio in page_folios:
        if folio is None or folio.get("value") is None:
            if prev_folio is not None:
                unparsed_between += 1
            continue
        cur_val = int(folio["value"])
        cur_side = folio.get("side")
        if prev_folio is not None:
            prev_val = int(prev_folio["value"])
            prev_side = prev_folio.get("side")
            if cur_val < prev_val:
                findings.append(
                    _numbering_finding(
                        "folio_backwards",
                        "high",
                        pid,
                        prev_pid,
                        f"folio {cur_val} follows {prev_val}",
                    )
                )
            elif cur_val == prev_val:
                if not (prev_side == "r" and cur_side == "v"):
                    findings.append(
                        _numbering_finding(
                            "folio_duplicate",
                            "high",
                            pid,
                            prev_pid,
                            f"folio {cur_val} repeats previous {prev_val}",
                        )
                    )
            elif cur_val == prev_val + 1:
                if prev_side in ("r", "v") and cur_side in ("r", "v"):
                    if (
                        (prev_side == "r" and cur_side == "r")
                        or (prev_side == "v" and cur_side == "v")
                        or (prev_side == "r" and cur_side == "v")
                    ):
                        findings.append(
                            _numbering_finding(
                                "folio_side_skip",
                                "medium",
                                pid,
                                prev_pid,
                                f"folio side progression {prev_val}{prev_side} -> "
                                f"{cur_val}{cur_side}",
                            )
                        )
            else:
                missing = (cur_val - prev_val - 1) - unparsed_between
                if missing > 0:
                    findings.append(
                        _numbering_finding(
                            "folio_gap",
                            "high",
                            pid,
                            prev_pid,
                            f"folio gap from {prev_val} to {cur_val}",
                            expected_next=prev_val + 1,
                            actual=cur_val,
                            missing_count=missing,
                        )
                    )
        prev_pid = pid
        prev_folio = folio
        unparsed_between = 0
    return findings


def check_image_integrity(path: Path) -> dict[str, Any]:
    """Safely inspect an image file without modifying it."""
    result: dict[str, Any] = {
        "ok": False,
        "path": str(path),
        "format": None,
        "width": 0,
        "height": 0,
        "mode": None,
        "file_size_bytes": 0,
        "error": None,
    }
    try:
        target = Path(path)
        if not target.exists():
            result["error"] = "file_not_found"
            return result
        if not target.is_file():
            result["error"] = "not_a_file"
            return result
        size = target.stat().st_size
        result["file_size_bytes"] = int(size)
        if size <= 0:
            result["error"] = "empty_file"
            return result
        with Image.open(target) as im:
            result["format"] = im.format
            im.load()
            result["width"] = int(im.width)
            result["height"] = int(im.height)
            result["mode"] = im.mode
            result["ok"] = True
        return result
    except Exception as exc:
        result["error"] = str(exc) or type(exc).__name__
        result["ok"] = False
        return result


def compute_sharpness_score(img: Image.Image, *, max_side: int = 1024) -> float:
    """Return variance of a 4-neighbor Laplacian as a sharpness proxy."""
    small = downsample_for_analysis(img, max_side=max_side)
    arr = np.asarray(small.convert("L"), dtype=np.float32)
    if arr.ndim < 2:
        return 0.0
    height, width = arr.shape[0], arr.shape[1]
    if height < 3 or width < 3:
        return 0.0
    lap = (
        arr[:-2, 1:-1]
        + arr[2:, 1:-1]
        + arr[1:-1, :-2]
        + arr[1:-1, 2:]
        - 4.0 * arr[1:-1, 1:-1]
    )
    return round(float(np.var(lap)), 2)


def compute_dhash(img: Image.Image, *, hash_size: int = 8) -> int:
    """Compute a difference hash packed into a Python int."""
    size = max(1, int(hash_size))
    gray = img.convert("L").resize((size + 1, size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for bit in diff.flatten():
        bits = (bits << 1) | int(bit)
    return bits


def hamming_distance(a: int, b: int) -> int:
    """Return the bit distance between two packed hashes."""
    return (int(a) ^ int(b)).bit_count()


def find_duplicate_frames(
    frames: list[dict[str, Any]], *, max_hamming: int = 4
) -> list[dict[str, Any]]:
    """Find exact and near-duplicate frames in scan order."""
    findings: list[dict[str, Any]] = []
    prior: list[tuple[Any, str, Any]] = []
    for frame in frames:
        if not frame.get("ok"):
            continue
        page_id = frame.get("page_id")
        sha = (frame.get("sha256") or "").strip().lower()
        dhash = frame.get("dhash")
        exact_ref = None
        if sha:
            for prev_id, prev_sha, _ in prior:
                if prev_sha and prev_sha == sha:
                    exact_ref = prev_id
                    break
        if exact_ref is not None:
            findings.append(
                {
                    "kind": "exact_duplicate",
                    "severity": "high",
                    "page_id": page_id,
                    "reference_page_id": exact_ref,
                    "hamming_distance": 0,
                    "reason": f"identical sha256 to page {exact_ref}",
                }
            )
            prior.append((page_id, sha, dhash))
            continue
        if dhash is not None:
            best_ref = None
            best_dist = None
            for prev_id, prev_sha, prev_dhash in prior:
                if sha and prev_sha and prev_sha == sha:
                    continue
                if prev_dhash is None:
                    continue
                dist = hamming_distance(int(dhash), int(prev_dhash))
                if dist <= int(max_hamming):
                    if best_dist is None or dist < best_dist:
                        best_ref = prev_id
                        best_dist = dist
            if best_ref is not None:
                findings.append(
                    {
                        "kind": "near_duplicate",
                        "severity": "medium",
                        "page_id": page_id,
                        "reference_page_id": best_ref,
                        "hamming_distance": int(best_dist),
                        "reason": f"dhash within {max_hamming} of page {best_ref}",
                    }
                )
        prior.append((page_id, sha, dhash))
    return findings


def _sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scan_project_field_gate(
    project: Any,
    *,
    page_id: str | None = None,
    blur_threshold: float = 45.0,
    near_dup_hamming: int = 4,
    max_side: int = 1024,
) -> dict[str, Any]:
    """Scan a project's pages for field-photo quality issues non-destructively."""
    target_pages = [str(p) for p in (getattr(project.manifest, "pages", []) or [])]
    if page_id is not None:
        if page_id not in target_pages:
            raise KeyError(f"Page not found: {page_id}")
        target_pages = [page_id]

    findings: list[dict[str, Any]] = []
    page_entries: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []
    folios: list[tuple[str, dict[str, Any] | None]] = []
    ok_pages = 0
    corrupt_pages = 0
    blurry_pages = 0

    for pid in target_pages:
        entry: dict[str, Any] = {
            "page_id": pid,
            "ok": False,
            "image_path": None,
            "sha256": None,
            "dhash": None,
            "sharpness_score": None,
            "is_blurry": False,
            "error": None,
            "folio": None,
        }
        img_path: Any = None
        try:
            img_path = project.page_image_path(pid)
        except Exception as exc:
            entry["error"] = f"image_path_error: {exc}"
        entry["image_path"] = str(img_path) if img_path is not None else None

        if img_path is not None:
            integrity = check_image_integrity(Path(img_path))
        else:
            integrity = {
                "ok": False,
                "path": "",
                "format": None,
                "width": 0,
                "height": 0,
                "mode": None,
                "file_size_bytes": 0,
                "error": "image path unavailable",
            }
        entry["integrity"] = integrity
        ok = bool(integrity.get("ok"))
        entry["ok"] = ok

        if ok:
            ok_pages += 1
            try:
                entry["sha256"] = _sha256_file(Path(img_path))
            except Exception as exc:
                entry["error"] = f"hash_error: {exc}"
            try:
                with Image.open(img_path) as im:
                    im.load()
                    sharp = compute_sharpness_score(im, max_side=max_side)
                    dhash_val = compute_dhash(im)
                entry["sharpness_score"] = sharp
                entry["dhash"] = dhash_val
            except Exception as exc:
                entry["error"] = f"decode_error: {exc}"
            if (
                entry["sharpness_score"] is not None
                and entry["sharpness_score"] < float(blur_threshold)
            ):
                entry["is_blurry"] = True
                blurry_pages += 1
                findings.append(
                    {
                        "kind": "blurry_frame",
                        "severity": "medium",
                        "page_id": pid,
                        "reason": (
                            f"sharpness {entry['sharpness_score']} below "
                            f"threshold {float(blur_threshold)}"
                        ),
                        "sharpness_score": entry["sharpness_score"],
                    }
                )
        else:
            corrupt_pages += 1
            findings.append(
                {
                    "kind": "corrupt_image",
                    "severity": "high",
                    "page_id": pid,
                    "reason": str(integrity.get("error") or "unreadable image"),
                }
            )

        page_obj = None
        try:
            page_obj = project.get_page(pid)
        except Exception as exc:
            entry["page_error"] = str(exc)
        if page_obj is not None:
            folio = extract_page_folio(page_obj)
            entry["folio"] = folio
            folios.append((pid, folio))
        else:
            folios.append((pid, None))

        frames.append(
            {
                "page_id": pid,
                "sha256": entry["sha256"] or "",
                "dhash": entry["dhash"],
                "ok": ok,
            }
        )
        page_entries.append(entry)

    if len(target_pages) > 1:
        findings.extend(
            find_duplicate_frames(frames, max_hamming=near_dup_hamming)
        )
        findings.extend(detect_numbering_breaks(folios))

    summary = {
        "ok_pages": ok_pages,
        "corrupt_pages": corrupt_pages,
        "blurry_pages": blurry_pages,
        "exact_duplicates": sum(
            1 for f in findings if f.get("kind") == "exact_duplicate"
        ),
        "near_duplicates": sum(
            1 for f in findings if f.get("kind") == "near_duplicate"
        ),
        "numbering_breaks": sum(
            1
            for f in findings
            if str(f.get("kind", "")).startswith("folio_")
        ),
        "total_findings": len(findings),
    }
    return {
        "non_destructive": True,
        "pages_scanned": len(page_entries),
        "blur_threshold": float(blur_threshold),
        "near_dup_hamming": int(near_dup_hamming),
        "summary": summary,
        "pages": page_entries,
        "findings": findings,
    }
