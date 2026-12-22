"""Hard-example active-learning exporter for Stage 4 candidate manifests."""

from __future__ import annotations

import json
import random
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from PIL import Image

__all__ = ["load_readings_from_files", "export_hard_examples"]

_NOISE = "__NOISE__"
_SKIP = "__SKIP__"


def load_readings_from_files(paths: Sequence[Path | str]) -> dict[str, str]:
    """Merge readings JSON files in order; later files win on duplicate keys."""
    merged: dict[str, str] = {}
    for path in paths:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"readings file must contain a JSON object: {path}")
        for key, value in data.items():
            merged[str(key).strip()] = unicodedata.normalize("NFC", str(value).strip())
    return merged


def _page_key(slug: str, page_num: int) -> str:
    return f"{slug}:{page_num}"


def _load_page_image(
    resolver: Callable[[str, int], Image.Image | Path | None], slug: str, page_num: int
) -> tuple[Image.Image | None, bool]:
    """Return (image, owned) where owned means the caller must close it."""
    src = resolver(slug, page_num)
    if src is None:
        return None, False
    if isinstance(src, Image.Image):
        return src, False
    path = Path(src)
    if not path.exists():
        return None, False
    img = Image.open(path)
    img.load()
    return img, True


def export_hard_examples(
    manifest_path: Path | str,
    readings: Mapping[str, str],
    page_image_resolver: Callable[[str, int], Image.Image | Path | None],
    out_dir: Path | str,
    *,
    val_ratio: float = 0.15,
    seed: int = 42,
    pad_x: int = 10,
    pad_y: int = 6,
    min_width: int = 8,
    min_height: int = 8,
) -> dict[str, Any]:
    """Export hard-example line crops into a page-disjoint training bundle."""
    if not (0.0 < val_ratio < 0.8):
        raise ValueError(f"val_ratio must be between 0.0 and 0.8, got {val_ratio}")

    manifest_data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    candidates = manifest_data.get("candidates", [])

    normalized_readings: dict[str, str] = {}
    for key, value in readings.items():
        normalized_readings[str(key).strip()] = unicodedata.normalize("NFC", str(value).strip())

    skipped_noise = 0
    skipped_skip = 0
    skipped_missing_reading = 0
    skipped_duplicate = 0
    skipped_missing_image = 0
    skipped_small = 0

    seen: set[tuple[str, int, str]] = set()
    accepted: list[dict[str, Any]] = []
    for cand in candidates:
        cid = str(cand.get("id", "")).strip()
        raw = normalized_readings.get(cid)
        if raw is None or raw == "":
            skipped_missing_reading += 1
            continue
        if raw == _NOISE:
            skipped_noise += 1
            continue
        if raw == _SKIP:
            skipped_skip += 1
            continue
        slug = str(cand.get("slug", ""))
        page_num = int(cand.get("page_num", 0))
        line_id = str(cand.get("line_id", ""))
        dedup_key = (slug, page_num, line_id)
        if dedup_key in seen:
            skipped_duplicate += 1
            continue
        seen.add(dedup_key)
        accepted.append(
            {
                "id": cid,
                "slug": slug,
                "page_num": page_num,
                "line_id": line_id,
                "bbox": cand.get("bbox"),
                "page_width": int(cand.get("page_width", 0) or 0),
                "page_height": int(cand.get("page_height", 0) or 0),
                "text": raw,
            }
        )

    page_keys = sorted({(c["slug"], c["page_num"]) for c in accepted})
    warning: str | None = None
    if len(page_keys) >= 2:
        rng = random.Random(seed)
        shuffled = list(page_keys)
        rng.shuffle(shuffled)
        n_val = max(1, min(len(shuffled) - 1, int(round(len(shuffled) * val_ratio))))
        val_page_keys = sorted(shuffled[:n_val])
        train_page_keys = sorted(shuffled[n_val:])
    else:
        train_page_keys = list(page_keys)
        val_page_keys = []
        warning = "single_page_no_val"

    train_pages = [_page_key(s, p) for s, p in train_page_keys]
    val_pages = [_page_key(s, p) for s, p in val_page_keys]
    val_page_set = set(val_page_keys)
    exported_page_keys: set[tuple[str, int]] = set()

    out = Path(out_dir)
    lines_dir = out / "lines"
    lines_dir.mkdir(parents=True, exist_ok=True)

    train_list: list[str] = []
    val_list: list[str] = []
    by_slug: dict[str, int] = {}
    unique_chars: set[str] = set()

    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for cand in accepted:
        grouped.setdefault((cand["slug"], cand["page_num"]), []).append(cand)

    for (slug, page_num) in sorted(grouped):
        img, owned = _load_page_image(page_image_resolver, slug, page_num)
        try:
            if img is None:
                skipped_missing_image += len(grouped[(slug, page_num)])
                continue
            img_w, img_h = img.size
            for cand in grouped[(slug, page_num)]:
                bbox = cand["bbox"]
                if not bbox or len(bbox) != 4:
                    skipped_small += 1
                    continue
                x0, y0, x1, y1 = (float(v) for v in bbox)
                pw, ph = cand["page_width"], cand["page_height"]
                if pw > 0 and ph > 0:
                    sx, sy = img_w / pw, img_h / ph
                    x0, x1 = x0 * sx, x1 * sx
                    y0, y1 = y0 * sy, y1 * sy
                left = max(0, min(img_w, int(round(x0)) - pad_x))
                top = max(0, min(img_h, int(round(y0)) - pad_y))
                right = max(0, min(img_w, int(round(x1)) + pad_x))
                bottom = max(0, min(img_h, int(round(y1)) + pad_y))
                crop_w = right - left
                crop_h = bottom - top
                if crop_w < min_width or crop_h < min_height:
                    skipped_small += 1
                    continue
                crop = img.crop((left, top, right, bottom)).convert("RGB")
                stem = cand["id"]
                crop.save(lines_dir / f"{stem}.png", format="PNG")
                (lines_dir / f"{stem}.gt.txt").write_text(
                    unicodedata.normalize("NFC", cand["text"]) + "\n", encoding="utf-8"
                )
                rel = f"lines/{stem}.png"
                if (slug, page_num) in val_page_set:
                    val_list.append(rel)
                else:
                    train_list.append(rel)
                by_slug[slug] = by_slug.get(slug, 0) + 1
                unique_chars.update(cand["text"])
                exported_page_keys.add((slug, page_num))
        finally:
            if owned and img is not None:
                img.close()

    if len(exported_page_keys) < 2:
        warning = "single_page_no_val"
        train_pages = [_page_key(s, p) for s, p in sorted(exported_page_keys)]
        val_pages = []
        val_page_set = set()
        train_list = sorted(train_list + val_list)
        val_list = []

    (out / "train_list.txt").write_text(
        "\n".join(train_list) + ("\n" if train_list else ""), encoding="utf-8"
    )
    (out / "val_list.txt").write_text(
        "\n".join(val_list) + ("\n" if val_list else ""), encoding="utf-8"
    )

    manifest: dict[str, Any] = {
        "split_policy": "page-disjoint",
        "seed": seed,
        "val_ratio": val_ratio,
        "train_lines": len(train_list),
        "val_lines": len(val_list),
        "total_lines": len(train_list) + len(val_list),
        "train_pages": sorted(train_pages),
        "val_pages": sorted(val_pages),
        "page_overlap_count": len(set(train_pages) & set(val_pages)),
        "skipped_noise": skipped_noise,
        "skipped_skip": skipped_skip,
        "skipped_missing_reading": skipped_missing_reading,
        "skipped_duplicate": skipped_duplicate,
        "skipped_missing_image": skipped_missing_image,
        "skipped_small": skipped_small,
        "unique_chars": len(unique_chars),
        "by_slug": by_slug,
    }
    if warning:
        manifest["warning"] = warning

    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest
