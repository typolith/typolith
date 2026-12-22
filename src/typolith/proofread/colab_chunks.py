"""Proofreading adapter for Colab ``chunks.tar.gz`` exports."""

from __future__ import annotations

import copy
import gzip
import json
import math
import re
import tarfile
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from typolith.engines.noise_filter import (
    assess_line_noise,
    estimate_page_ink_contrast,
)

__all__ = [
    "load_colab_chunks",
    "select_uncertain_chunk_lines",
    "render_chunk_contact_sheets",
    "merge_chunk_sheet_edits",
]

_CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_STARS_RE = re.compile(r"\*{2,}")
_PREREFORM_LETTERS = frozenset({"ѣ", "і", "ѳ", "ѵ"})
_PREREFORM_HARD_SIGN = "ъ"
_WORD_RE = re.compile(r"\w+", flags=re.UNICODE)


def _normalize_page_num(rec: Mapping[str, Any]) -> int | None:
    for key in ("page_num", "page"):
        val = rec.get(key)
        if val is not None:
            try:
                return int(val)
            except (TypeError, ValueError):
                match = re.search(r"\d+", str(val))
                if match:
                    return int(match.group())
    for key in ("page_id", "id"):
        val = rec.get(key)
        if val:
            match = re.search(r"\d+", str(val))
            if match:
                return int(match.group())
    return None


def _iter_tar_records(tar_path: Path):
    with tarfile.open(tar_path, "r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            low = member.name.lower()
            if low.endswith(".jsonl.gz"):
                suffix = ".jsonl.gz"
            elif low.endswith(".jsonl"):
                suffix = ".jsonl"
            elif low.endswith(".json"):
                suffix = ".json"
            else:
                continue
            handle = tar.extractfile(member)
            if handle is None:
                continue
            data = handle.read()
            if suffix == ".jsonl.gz":
                try:
                    raw = gzip.decompress(data).decode("utf-8")
                except Exception:
                    continue
                for line in raw.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        yield json.loads(line)
                    except Exception:
                        continue
            elif suffix == ".jsonl":
                raw = data.decode("utf-8", errors="replace")
                for line in raw.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        yield json.loads(line)
                    except Exception:
                        continue
            else:
                try:
                    raw = data.decode("utf-8", errors="replace")
                    parsed = json.loads(raw)
                except Exception:
                    continue
                if isinstance(parsed, list):
                    for item in parsed:
                        yield item
                else:
                    yield parsed


def load_colab_chunks(chunks_tar_gz: Path | str) -> list[dict[str, Any]]:
    """Load page dictionaries from a Colab ``chunks.tar.gz`` archive."""
    tar_path = Path(chunks_tar_gz)
    by_page_num: dict[int, dict[str, Any]] = {}
    for rec in _iter_tar_records(tar_path):
        if not isinstance(rec, Mapping):
            continue
        if not isinstance(rec.get("lines"), list):
            continue
        page_num = _normalize_page_num(rec)
        if page_num is None:
            continue
        item = dict(rec)
        item["page_num"] = page_num
        by_page_num[page_num] = item
    return [by_page_num[num] for num in sorted(by_page_num)]


def _page_edits(
    edits: Mapping[str, Any] | None, slug: str, page_num: int
) -> Mapping[str, Any]:
    if not edits:
        return {}
    if slug and isinstance(edits.get(slug), Mapping):
        nested = edits[slug]
        for key in (str(page_num), page_num):
            val = nested.get(key)
            if isinstance(val, Mapping):
                return val
    for key in (str(page_num), page_num):
        val = edits.get(key)
        if isinstance(val, Mapping):
            return val
    return {}


def _has_latin_in_cyrillic(text: str) -> bool:
    if not _CYRILLIC_RE.search(text):
        return False
    return bool(_LATIN_RE.search(text))


def _classify_line(text: str, conf: Any, max_conf: float) -> list[str]:
    reasons: list[str] = []
    if conf is None:
        reasons.append("missing_conf")
    else:
        try:
            if float(conf) < float(max_conf):
                reasons.append("low_conf")
        except (TypeError, ValueError):
            reasons.append("missing_conf")
    if _has_latin_in_cyrillic(text):
        reasons.append("latin_in_cyrillic")
    if _STARS_RE.search(text) or "\ufffd" in text:
        reasons.append("suspicious_chars")
    return reasons


def _assessment_field(assessment: Any, name: str, default: Any = None) -> Any:
    if assessment is None:
        return default
    if isinstance(assessment, Mapping):
        return assessment.get(name, default)
    return getattr(assessment, name, default)


def _bbox_floats(bbox: Any) -> list[float]:
    if bbox is None:
        return [0.0, 0.0, 0.0, 0.0]
    try:
        vals = [float(v) for v in bbox]
    except (TypeError, ValueError):
        return [0.0, 0.0, 0.0, 0.0]
    if len(vals) < 4:
        return [0.0, 0.0, 0.0, 0.0]
    return vals[:4]


def _load_resolved_image(resolved: Any) -> Image.Image | None:
    if resolved is None:
        return None
    if isinstance(resolved, Image.Image):
        return resolved
    if isinstance(resolved, (str, Path)):
        try:
            with Image.open(resolved) as im:
                im.load()
                return im.copy()
        except Exception:
            return None
    return None


def select_uncertain_chunk_lines(
    pages: Sequence[Mapping[str, Any]],
    *,
    slug: str = "",
    max_conf: float = 0.80,
    edits: Mapping[str, Any] | None = None,
    skip_regions: Sequence[str] = ("page-number", "marginalia"),
    page_image_resolver: Callable[[str, int], Image.Image | Path | None] | None = None,
    filter_noise: bool = True,
    preserve_cinnabar: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Pick uncertain lines from chunk pages for proofreading."""
    candidates: list[dict[str, Any]] = []
    auto_noise_records: list[dict[str, Any]] = []
    seq = 0
    skip_set = {str(r).lower() for r in skip_regions}
    page_image_cache: dict[tuple[str, int], tuple[Image.Image | None, Any]] = {}

    def get_page_image(page_num: int) -> tuple[Image.Image | None, Any]:
        key = (slug, page_num)
        if key in page_image_cache:
            return page_image_cache[key]
        img: Image.Image | None = None
        contrast: Any = None
        if page_image_resolver is not None:
            try:
                resolved = page_image_resolver(slug, page_num)
            except Exception:
                resolved = None
            img = _load_resolved_image(resolved)
            if img is not None:
                try:
                    contrast = estimate_page_ink_contrast(img)
                except Exception:
                    contrast = 0.0
        page_image_cache[key] = (img, contrast)
        return img, contrast

    for page in pages:
        try:
            page_num = int(page.get("page_num"))
        except (TypeError, ValueError):
            continue
        page_width = page.get("width") or page.get("page_width") or 0
        page_height = page.get("height") or page.get("page_height") or 0
        page_edits = _page_edits(edits, slug, page_num)
        lines = page.get("lines") or []
        for line in lines:
            if not isinstance(line, Mapping):
                continue
            line_id = line.get("id") or line.get("line_id")
            region_type = str(line.get("region_type") or "").lower()
            if region_type in skip_set:
                continue
            text = line.get("text") or ""
            text_str = str(text)
            if not text_str.strip():
                continue
            if line_id is not None and line_id in page_edits:
                continue
            conf = line.get("conf")
            reasons = _classify_line(text_str, conf, max_conf)
            if not reasons:
                continue
            raw_bbox = line.get("bbox")
            bbox = list(raw_bbox) if raw_bbox is not None else [0, 0, 0, 0]

            if page_image_resolver is not None and filter_noise:
                img, contrast = get_page_image(page_num)
                if img is not None:
                    img_w, img_h = img.size
                    if page_width and page_height and page_width > 0 and page_height > 0:
                        sx = img_w / float(page_width)
                        sy = img_h / float(page_height)
                    else:
                        sx = sy = 1.0
                    x0, y0, x1, y1 = _bbox_floats(raw_bbox)
                    scaled = [x0 * sx, y0 * sy, x1 * sx, y1 * sy]
                    ix0 = int(max(0, math.floor(scaled[0])))
                    iy0 = int(max(0, math.floor(scaled[1])))
                    ix1 = int(min(img_w, math.ceil(scaled[2])))
                    iy1 = int(min(img_h, math.ceil(scaled[3])))
                    if ix1 > ix0 and iy1 > iy0:
                        crop = img.crop((ix0, iy0, ix1, iy1))
                        if crop.mode != "RGB":
                            crop = crop.convert("RGB")
                        try:
                            assessment = assess_line_noise(
                                crop,
                                contrast,
                                bbox=scaled,
                                page_size=(img_w, img_h),
                                text=text_str,
                                conf=conf,
                                preserve_cinnabar=preserve_cinnabar,
                            )
                        except Exception:
                            assessment = None
                        is_noise = bool(_assessment_field(assessment, "is_noise", False))
                        if is_noise:
                            auto_noise_records.append(
                                {
                                    "id": line_id,
                                    "line_id": line_id,
                                    "slug": slug,
                                    "page_num": page_num,
                                    "bbox": bbox,
                                    "reason": _assessment_field(
                                        assessment, "reason", "noise"
                                    ),
                                    "metrics": _assessment_field(
                                        assessment, "metrics", {}
                                    ),
                                    "text": text_str,
                                    "conf": conf,
                                }
                            )
                            continue

            seq += 1
            candidates.append(
                {
                    "id": f"S{seq:04d}",
                    "slug": slug,
                    "page_num": page_num,
                    "page_width": page_width,
                    "page_height": page_height,
                    "line_id": line_id,
                    "region_type": region_type,
                    "bbox": bbox,
                    "conf": conf,
                    "text": text_str,
                    "reasons": reasons,
                }
            )
    return candidates, auto_noise_records


def _label_for(cand: Mapping[str, Any]) -> str:
    cid = cand.get("id") or cand.get("line_id") or "?"
    page_num = cand.get("page_num")
    try:
        page_txt = f"p{int(page_num):04d}"
    except (TypeError, ValueError):
        page_txt = f"p{page_num}"
    conf = cand.get("conf")
    if conf is None:
        conf_txt = "conf=?"
    else:
        try:
            conf_txt = f"conf={float(conf):.2f}"
        except (TypeError, ValueError):
            conf_txt = "conf=?"
    return f"{cid} · {page_txt} · {conf_txt}"


def _crop_candidate(
    cand: Mapping[str, Any], img: Image.Image, pad_x: int, pad_y: int
) -> Image.Image | None:
    try:
        img_w, img_h = img.size
    except Exception:
        return None
    page_width = cand.get("page_width") or 0
    page_height = cand.get("page_height") or 0
    x0, y0, x1, y1 = _bbox_floats(cand.get("bbox"))
    if page_width and page_height and page_width > 0 and page_height > 0:
        sx = img_w / float(page_width)
        sy = img_h / float(page_height)
    else:
        sx = sy = 1.0
    left = x0 * sx - pad_x
    top = y0 * sy - pad_y
    right = x1 * sx + pad_x
    bottom = y1 * sy + pad_y
    ix0 = int(max(0, math.floor(left)))
    iy0 = int(max(0, math.floor(top)))
    ix1 = int(min(img_w, math.ceil(right)))
    iy1 = int(min(img_h, math.ceil(bottom)))
    if ix1 <= ix0 or iy1 <= iy0:
        return None
    try:
        crop = img.crop((ix0, iy0, ix1, iy1))
    except Exception:
        return None
    if crop.mode not in ("RGB", "RGBA"):
        crop = crop.convert("RGB")
    return crop


def _draw_sheet(
    items: Sequence[tuple[Mapping[str, Any], Image.Image | None, bool]],
    sheet_path: Path,
    max_width: int,
) -> None:
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    resample = getattr(Image, "Resampling", Image).LANCZOS
    label_h = 16
    gap = 8
    left = 10
    top = 8
    max_crop_w = max(40, max_width - 20)

    strips: list[tuple[str, Image.Image | None]] = []
    for cand, crop, ok in items:
        label = _label_for(cand)
        if ok and crop is not None:
            w, h = crop.size
            if w > max_crop_w:
                ratio = max_crop_w / float(w)
                new_w = max_crop_w
                new_h = max(1, int(round(h * ratio)))
                crop = crop.resize((new_w, new_h), resample)
            strips.append((label, crop))
        else:
            strips.append((label, None))

    height = top
    for _label, crop in strips:
        height += label_h + 2
        height += crop.size[1] if crop is not None else 14
        height += gap
    height = max(height, top + 40)

    sheet = Image.new("RGB", (max_width, height), "white")
    draw = ImageDraw.Draw(sheet)
    y = top
    for label, crop in strips:
        draw.text((left, y), label, fill=(20, 20, 20), font=font)
        y += label_h + 2
        if crop is not None:
            sheet.paste(crop, (left, y))
            y += crop.size[1]
        else:
            draw.text((left, y), "(crop missing)", fill=(160, 40, 40), font=font)
            y += 14
        y += gap

    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(sheet_path, format="PNG")


def render_chunk_contact_sheets(
    candidates: Sequence[Mapping[str, Any]],
    page_image_resolver: Callable[[str, int], Image.Image | Path | None],
    out_dir: Path | str,
    *,
    max_per_sheet: int = 18,
    max_width: int = 1400,
    pad_x: int = 18,
    pad_y: int = 12,
) -> tuple[list[Path], Path]:
    """Render numbered crop contact sheets and a manifest for candidates."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    manifest_path = out_path / "manifest.json"
    total = len(candidates)
    if total == 0:
        manifest = {
            "candidates": [],
            "summary": {
                "total": 0,
                "sheets": 0,
                "crop_ok": 0,
                "crop_missing": 0,
            },
        }
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return [], manifest_path

    cache: dict[tuple[str, int], Image.Image | None] = {}

    def get_image(slug: str, page_num: int) -> Image.Image | None:
        key = (slug, page_num)
        if key in cache:
            return cache[key]
        img: Image.Image | None = None
        try:
            resolved = page_image_resolver(slug, page_num)
        except Exception:
            resolved = None
        img = _load_resolved_image(resolved)
        cache[key] = img
        return img

    sheet_paths: list[Path] = []
    manifest_candidates: list[dict[str, Any]] = []
    crop_ok_count = 0
    crop_missing_count = 0

    for batch_start in range(0, total, max_per_sheet):
        batch = candidates[batch_start:batch_start + max_per_sheet]
        sheet_path = out_path / f"sheet_{len(sheet_paths) + 1:03d}.png"
        items: list[tuple[Mapping[str, Any], Image.Image | None, bool]] = []
        for cand in batch:
            slug = str(cand.get("slug") or "")
            try:
                page_num = int(cand.get("page_num"))
            except (TypeError, ValueError):
                page_num = 0
            img = get_image(slug, page_num)
            crop = _crop_candidate(cand, img, pad_x, pad_y) if img is not None else None
            ok = crop is not None
            if ok:
                crop_ok_count += 1
            else:
                crop_missing_count += 1
            items.append((cand, crop, ok))
            mcopy = dict(cand)
            mcopy["sheet"] = str(sheet_path)
            mcopy["crop_ok"] = ok
            manifest_candidates.append(mcopy)
        _draw_sheet(items, sheet_path, max_width)
        sheet_paths.append(sheet_path)

    summary = {
        "total": total,
        "sheets": len(sheet_paths),
        "crop_ok": crop_ok_count,
        "crop_missing": crop_missing_count,
    }
    manifest = {"candidates": manifest_candidates, "summary": summary}
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return sheet_paths, manifest_path


def _prereform_letters(text: str) -> set[str]:
    lowered = text.lower()
    return {ch for ch in lowered if ch in _PREREFORM_LETTERS}


def _word_final_hard_sign_count(text: str) -> int:
    count = 0
    for token in re.findall(r"\S+", text):
        cleaned = re.sub(r"^[^\w]+|[^\w]+$", "", token, flags=re.UNICODE)
        if not cleaned:
            continue
        if cleaned.lower().endswith(_PREREFORM_HARD_SIGN):
            count += 1
    return count


def _word_count(text: str) -> int:
    return len(_WORD_RE.findall(text))


def _word_count_similarity(orig: str, new: str) -> float:
    orig_count = _word_count(orig)
    new_count = _word_count(new)
    largest = max(orig_count, new_count)
    if largest <= 0:
        return 1.0
    return min(orig_count, new_count) / float(largest)


def _is_prereform_regression(orig: str, new: str) -> bool:
    orig_letters = _prereform_letters(orig)
    if orig_letters and not _prereform_letters(new):
        if _word_count_similarity(orig, new) >= 0.70:
            return True
    if _word_final_hard_sign_count(orig) >= 2 and _word_final_hard_sign_count(new) == 0:
        return True
    return False


def _put_edit(
    merged: dict[str, dict[str, dict[str, str | None]]],
    cand: Mapping[str, Any],
    value: str | None,
) -> None:
    slug = cand.get("slug")
    slug_key = "" if slug is None else str(slug)
    page_key = str(cand.get("page_num"))
    line_id = cand.get("line_id") or cand.get("id")
    page_map = merged.setdefault(slug_key, {})
    line_map = page_map.setdefault(page_key, {})
    line_map[line_id] = value


def merge_chunk_sheet_edits(
    candidates: Sequence[Mapping[str, Any]],
    readings: Mapping[str, str],
    *,
    base_edits: Mapping[str, Any] | None = None,
    guard_prereform: bool = True,
    max_len_ratio: float = 2.5,
) -> tuple[dict[str, dict[str, dict[str, str | None]]], dict[str, int]]:
    """Merge contact-sheet readings into a nested edits mapping."""
    merged: dict[str, dict[str, dict[str, str | None]]] = (
        copy.deepcopy(dict(base_edits)) if base_edits else {}
    )
    stats = {
        "applied": 0,
        "noise": 0,
        "skipped": 0,
        "unchanged": 0,
        "missing": 0,
        "rejected_len_ratio": 0,
        "rejected_prereform": 0,
    }

    for cand in candidates:
        line_id = cand.get("line_id") or cand.get("id")
        cid = cand.get("id")
        raw: Any = None
        found = False
        if cid is not None and cid in readings:
            raw = readings[cid]
            found = True
        elif line_id is not None and line_id in readings:
            raw = readings[line_id]
            found = True
        if not found:
            stats["missing"] += 1
            continue

        if isinstance(raw, str):
            val = raw
        elif raw is None:
            val = ""
        else:
            val = str(raw)
        stripped = val.strip()
        if stripped == "__NOISE__":
            _put_edit(merged, cand, None)
            stats["noise"] += 1
            continue
        if stripped == "__SKIP__" or stripped == "":
            stats["skipped"] += 1
            continue

        new_text = unicodedata.normalize("NFC", stripped)
        orig_raw = cand.get("text")
        orig_text = "" if orig_raw is None else str(orig_raw)
        orig_norm = unicodedata.normalize("NFC", orig_text.strip())
        if new_text == orig_norm:
            stats["unchanged"] += 1
            continue

        if orig_norm and len(orig_norm) >= 4 and new_text:
            ratio = len(new_text) / float(len(orig_norm))
            if ratio > max_len_ratio or (1.0 / ratio) > max_len_ratio:
                stats["rejected_len_ratio"] += 1
                continue

        if guard_prereform and _is_prereform_regression(orig_text, new_text):
            stats["rejected_prereform"] += 1
            continue

        _put_edit(merged, cand, new_text)
        stats["applied"] += 1

    return merged, stats
