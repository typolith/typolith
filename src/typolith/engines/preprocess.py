"""Cinnabar enhancement, dark-photo normalization, and digital scan restoration for OCR."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

try:
    import cv2 as _cv2  # type: ignore[import-not-found]
except ImportError:
    _cv2 = None

from typolith.engines.enhance_guard import (
    assess_enhanced_discrepancy,
    build_cleanup_protection_mask,
    compute_bleed_threshold,
)
from typolith.engines.geometry import compute_neighbor_aware_polygons
from typolith.engines.geometry_wave2 import compute_neighbor_bounded_pad_x
from typolith.engines.layout_column_cleanup import (
    detect_ink_vertical_rules,
    erase_vertical_separators,
)
from typolith.ir.models import TextLine

RestoreMode = Literal["off", "auto", "restore", "neural"]
PageEnhanceMode = Literal["auto", "light", "deep"]
DEFAULT_RESTORE_MODE: RestoreMode = "off"


def _non_mask_pixels(rgb: np.ndarray) -> np.ndarray:
    """Return boolean mask excluding pure white polygon-mask padding."""
    return ~((rgb[:, :, 0] >= 254) & (rgb[:, :, 1] >= 254) & (rgb[:, :, 2] >= 254))


def _estimate_mask_bg_rgb(crop_np: np.ndarray, mask_np: np.ndarray | None = None) -> tuple[int, int, int]:
    """Estimate natural paper RGB from inside a crop or polygon mask."""
    flat = crop_np.reshape(-1, 3)
    n_tot = flat.shape[0]
    if n_tot == 0:
        return (255, 255, 255)
    step = max(1, (n_tot + 2047) // 2048) if n_tot > 2048 else 1
    sub = flat[::step]

    def _p80(arr: np.ndarray) -> tuple[int, int, int]:
        if arr.shape[0] == 0:
            return (255, 255, 255)
        k = int(round(0.80 * max(0, arr.shape[0] - 1)))
        return (
            int(np.partition(arr[:, 0], k)[k]),
            int(np.partition(arr[:, 1], k)[k]),
            int(np.partition(arr[:, 2], k)[k]),
        )

    if mask_np is not None:
        m_sub = mask_np.ravel()[::step]
        sample = sub[m_sub] if np.any(m_sub) else sub
        return _p80(sample)

    fg = ~((sub[:, 0] >= 254) & (sub[:, 1] >= 254) & (sub[:, 2] >= 254))
    white_frac = 1.0 - float(np.mean(fg))
    if not np.any(fg) or white_frac >= 0.35:
        return _p80(sub)

    bg_fg = _p80(sub[fg])
    if min(bg_fg) < 150:
        bg_all = _p80(sub)
        if min(bg_all) > min(bg_fg):
            return bg_all
    return bg_fg


def compute_adaptive_pad_x(
    pts: Sequence[tuple[int, int]] | None,
    *,
    min_pad_x: int = 6,
    height_ratio: float = 0.18,
    max_pad_x: int = 24,
) -> int:
    """Compute adaptive horizontal crop margin scaled by line height."""
    if not pts:
        return int(max(0, min_pad_x))
    ys = [int(p[1]) for p in pts]
    line_h = max(1, max(ys) - min(ys) + 1)
    return int(min(max_pad_x, max(min_pad_x, round(float(height_ratio) * float(line_h)))))


def _normalize_pad_x(
    pts: Sequence[tuple[int, int]] | None,
    pad_x: int | tuple[int, int] | None,
) -> tuple[int, int]:
    """Normalize horizontal crop padding into ``(pad_left, pad_right)``."""
    if pad_x is None:
        p = compute_adaptive_pad_x(pts)
        return (p, p)
    if isinstance(pad_x, tuple):
        return (max(0, int(pad_x[0])), max(0, int(pad_x[1])))
    p = max(0, int(pad_x))
    return (p, p)


def crop_masked_line(
    rgb_image: Image.Image,
    line: TextLine,
    pad_x: int | tuple[int, int] | None = None,
) -> Image.Image:
    """Crop a text line tightly around its polygon and fill outside pixels with paper tone."""
    w, h = rgb_image.size
    pts = line.polygon or line.baseline
    if not pts:
        return rgb_image
    pad_l, pad_r = _normalize_pad_x(pts, pad_x)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0 = max(0, min(xs) - pad_l)
    y0 = max(0, min(ys))
    x1 = min(w, max(xs) + 1 + pad_r)
    y1 = min(h, max(ys) + 1)
    cw, ch = max(1, x1 - x0), max(1, y1 - y0)
    region_crop = rgb_image.crop((x0, y0, x0 + cw, y0 + ch))
    if len(line.polygon) >= 3:
        mask = Image.new("L", (cw, ch), 0)
        poly_xs = [p[0] for p in line.polygon]
        px_min, px_max = min(poly_xs), max(poly_xs)
        shifted: list[tuple[int, int]] = []
        for px, py in line.polygon:
            sx = px - x0
            if px <= px_min + 2 and pad_l > 0:
                sx = max(0, sx - pad_l)
            elif px >= px_max - 2 and pad_r > 0:
                sx = min(cw - 1, sx + pad_r)
            shifted.append((sx, py - y0))
        ImageDraw.Draw(mask).polygon(shifted, fill=255)
        crop_np = np.asarray(region_crop, dtype=np.uint8)
        mask_np = np.asarray(mask, dtype=np.uint8) > 0
        bg = _estimate_mask_bg_rgb(crop_np, mask_np)
        canvas = Image.new("RGB", (cw, ch), bg)
        canvas.paste(region_crop, (0, 0), mask)
        return canvas
    return region_crop


def _sorted_unique_baseline(baseline: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Sort baseline points by x, averaging duplicate x coordinates."""
    by_x: dict[int, list[float]] = {}
    for x, y in baseline:
        by_x.setdefault(int(x), []).append(float(y))
    xs = sorted(by_x)
    ys = [sum(by_x[x]) / len(by_x[x]) for x in xs]
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def dewarp_baseline_crop(
    rgb_image: Image.Image,
    line: TextLine,
    *,
    pad_x: int | tuple[int, int] | None = None,
    min_bend_px: float = 2.0,
) -> tuple[Image.Image, bool]:
    """Straighten curved or tilted line crops along their baseline, passing straight lines untouched."""
    pts = line.polygon or line.baseline
    pad_norm = _normalize_pad_x(pts, pad_x)
    pad_l, pad_r = pad_norm
    crop = crop_masked_line(rgb_image, line, pad_x=pad_norm)
    if len(line.baseline) < 2:
        return crop, False

    base_ys = [p[1] for p in line.baseline]
    if float(max(base_ys) - min(base_ys)) < float(min_bend_px):
        return crop, False

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    w, h = rgb_image.size
    x0 = max(0, min(xs) - pad_l)
    y0 = max(0, min(ys))
    x1 = min(w, max(xs) + 1 + pad_r)
    y1 = min(h, max(ys) + 1)
    cw, ch = crop.size
    if cw < 2 or ch < 2 or x1 <= x0 or y1 <= y0:
        return crop, False

    bx_abs, by_abs = _sorted_unique_baseline(line.baseline)
    bx_rel = bx_abs - float(x0)
    by_rel = by_abs - float(y0)
    col_x = np.arange(cw, dtype=np.float32)
    y_base = np.interp(col_x, bx_rel, by_rel).astype(np.float32)

    if len(line.polygon) >= 3:
        rel_dys = [
            float(py - y0) - float(y_base[min(cw - 1, max(0, px - x0))])
            for px, py in line.polygon
        ]
        min_dy = min(-8, int(math.floor(min(rel_dys))))
        max_dy = max(4, int(math.ceil(max(rel_dys))))
    else:
        min_dy = min(-8, -int(math.ceil(float(np.max(y_base)))))
        max_dy = max(4, int(math.ceil(float(ch - 1) - float(np.min(y_base)))))

    out_h = max(8, min(max(ch * 2, 256), max_dy - min_dy + 1))
    ref_y = float(-min_dy)

    crop_rgb = crop if crop.mode == "RGB" else crop.convert("RGB")
    src_u8 = np.asarray(crop_rgb, dtype=np.uint8)
    bg_tuple = _estimate_mask_bg_rgb(src_u8)

    y_out = np.arange(out_h, dtype=np.float32)[:, np.newaxis]
    y_src = y_base[np.newaxis, :] + (y_out - ref_y)
    valid = (y_src >= 0.0) & (y_src <= float(ch - 1))

    if _cv2 is not None:
        map_x = np.ascontiguousarray(np.broadcast_to(col_x[np.newaxis, :], (out_h, cw)), dtype=np.float32)
        map_y = np.ascontiguousarray(y_src, dtype=np.float32)
        out_u8 = _cv2.remap(
            np.ascontiguousarray(src_u8),
            map_x,
            map_y,
            _cv2.INTER_LINEAR,
            borderMode=_cv2.BORDER_REPLICATE,
        )
        if not np.all(valid):
            out_u8[~valid] = np.asarray(bg_tuple, dtype=np.uint8)
        return Image.fromarray(out_u8, mode="RGB"), True

    src_f = src_u8.astype(np.float32)
    bg_rgb = np.asarray(bg_tuple, dtype=np.float32)

    y0_idx = np.clip(np.floor(y_src).astype(np.int32), 0, ch - 1)
    y1_idx = np.clip(y0_idx + 1, 0, ch - 1)
    wy = np.clip(y_src - y0_idx.astype(np.float32), 0.0, 1.0)[:, :, np.newaxis]
    col_idx = np.arange(cw, dtype=np.int32)[np.newaxis, :]

    sampled = src_f[y0_idx, col_idx] * (1.0 - wy) + src_f[y1_idx, col_idx] * wy
    warped = np.where(valid[:, :, np.newaxis], sampled, bg_rgb[np.newaxis, np.newaxis, :])
    out_u8 = np.clip(np.rint(warped), 0, 255).astype(np.uint8)
    return Image.fromarray(out_u8, mode="RGB"), True


def _estimate_local_background(rgb_u8: np.ndarray) -> np.ndarray:
    """Estimate smooth 2D RGB paper background quickly via column 88th-percentile and box smoothing."""
    h, w = rgb_u8.shape[:2]
    fg = _non_mask_pixels(rgb_u8)
    if np.any(fg) and not np.all(fg):
        paper_rgb = np.percentile(rgb_u8[fg], 85.0, axis=0).astype(np.float32)
        work_f = np.where(fg[:, :, np.newaxis], rgb_u8.astype(np.float32), paper_rgb[np.newaxis, np.newaxis, :])
    else:
        work_f = rgb_u8.astype(np.float32)

    col_bg = np.percentile(work_f, 88.0, axis=0)  # (W, 3)
    k = max(2, min(32, max(8, w // 10)))
    padded = np.pad(col_bg, ((k, k), (0, 0)), mode="edge")
    cs = np.cumsum(padded, axis=0, dtype=np.float64)
    # Moving average across width: window (2*k) centered on each column
    smoothed = ((cs[2 * k :] - cs[:-2 * k]) / float(2 * k)).astype(np.float32)
    return np.broadcast_to(smoothed[np.newaxis, :, :], (h, w, 3)).copy()


def flatten_illumination_crop(
    crop: Image.Image,
    *,
    mode: RestoreMode = "auto",
    target_bg: float = 232.0,
    uneven_span_threshold: float = 28.0,
    dark_p90_threshold: float = 135.0,
    max_gain: float = 2.0,
) -> tuple[Image.Image, bool]:
    """Flatten shadows and uneven paper brightness while preserving RGB ratios for cinnabar ink."""
    if mode == "off" or mode not in ("auto", "restore"):
        return crop, False
    if crop.mode not in ("L", "RGB", "RGBA"):
        return crop, False

    was_gray = crop.mode == "L"
    rgb_img = crop.convert("RGB") if crop.mode != "RGB" else crop
    rgb_u8 = np.asarray(rgb_img, dtype=np.uint8)
    fg = _non_mask_pixels(rgb_u8)
    if not np.any(fg):
        fg = np.ones(rgb_u8.shape[:2], dtype=bool)

    bg_map = _estimate_local_background(rgb_u8)
    bg_lum = 0.299 * bg_map[:, :, 0] + 0.587 * bg_map[:, :, 1] + 0.114 * bg_map[:, :, 2]

    bg_p05, bg_p90, bg_p95 = np.percentile(bg_lum[fg], [5.0, 90.0, 95.0])
    span = float(bg_p95 - bg_p05)
    if mode == "auto" and span < float(uneven_span_threshold) and float(bg_p90) >= float(dark_p90_threshold):
        return crop, False

    gain = np.clip(float(target_bg) / np.maximum(bg_lum, 35.0), 0.88, float(max_gain))
    out_f = rgb_u8.astype(np.float32) * gain[:, :, np.newaxis]
    out_u8 = np.clip(np.rint(out_f), 0, 255).astype(np.uint8)
    out_img = Image.fromarray(out_u8, mode="RGB")
    if was_gray:
        out_img = out_img.convert("L")
    return out_img, True


def suppress_bleedthrough_crop(
    crop: Image.Image,
    *,
    mode: RestoreMode = "auto",
    strength: float = 0.72,
) -> tuple[Image.Image, bool]:
    """Gently attenuate faint verso show-through toward local paper tone while protecting ink and cinnabar."""
    if mode == "off" or mode not in ("auto", "restore"):
        return crop, False
    if crop.mode not in ("L", "RGB", "RGBA"):
        return crop, False

    was_gray = crop.mode == "L"
    rgb_img = crop.convert("RGB") if crop.mode != "RGB" else crop
    rgb_u8 = np.asarray(rgb_img, dtype=np.uint8)
    fg = _non_mask_pixels(rgb_u8)
    if not np.any(fg):
        fg = np.ones(rgb_u8.shape[:2], dtype=bool)

    alpha_red, _, _, _ = detect_cinnabar_strength(rgb_u8)
    bg_map = _estimate_local_background(rgb_u8)
    bg_lum = 0.299 * bg_map[:, :, 0] + 0.587 * bg_map[:, :, 1] + 0.114 * bg_map[:, :, 2]

    rgb_f = rgb_u8.astype(np.float32)
    loc_dr = np.maximum(0.0, bg_map[:, :, 0] - rgb_f[:, :, 0])
    loc_dg = np.maximum(0.0, bg_map[:, :, 1] - rgb_f[:, :, 1])
    loc_db = np.maximum(0.0, bg_map[:, :, 2] - rgb_f[:, :, 2])
    loc_min_gb = np.minimum(loc_dg, loc_db)
    loc_max_gb = np.maximum(loc_dg, loc_db)
    loc_ex = loc_min_gb - loc_dr
    local_alpha_red = np.where(
        (rgb_f[:, :, 0] > rgb_f[:, :, 1])
        & (rgb_f[:, :, 0] > rgb_f[:, :, 2])
        & (loc_max_gb > 14.0)
        & (loc_ex >= 0.22 * np.maximum(loc_max_gb, 1.0)),
        np.clip((loc_ex - 10.0) / 18.0, 0.0, 1.0),
        0.0,
    ).astype(np.float32)
    prot_red = np.maximum(alpha_red, local_alpha_red)
    if np.any(prot_red > 0.05):
        prot_pil = Image.fromarray(np.clip(np.rint(prot_red * 255.0), 0, 255).astype(np.uint8), mode="L")
        prot_red = np.asarray(prot_pil.filter(ImageFilter.MaxFilter(size=3)), dtype=np.float32) / 255.0

    lum = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]
    ink_depth = np.maximum(0.0, bg_lum - lum)

    ink_p98 = float(np.percentile(ink_depth[fg], 98.0))
    if ink_p98 < 65.0:
        return crop, False

    low_thr = float(np.clip(0.14 * ink_p98, 12.0, 32.0))
    high_thr = float(np.clip(0.32 * ink_p98, 30.0, 64.0))

    if mode == "auto":
        faint_mask = (ink_depth > 12.0) & (ink_depth < high_thr) & (prot_red < 0.2) & fg
        faint_frac = float(np.sum(faint_mask)) / float(max(1, int(np.sum(fg))))
        if faint_frac <= 0.05 or ink_p98 < 80.0:
            return crop, False

    t = np.clip((ink_depth - low_thr) / max(1.0, high_thr - low_thr), 0.0, 1.0)
    smooth = t * t * (3.0 - 2.0 * t)
    keep = np.maximum(smooth, prot_red)
    blend = np.where(ink_depth > 8.0, float(strength) * (1.0 - keep), 0.0)[:, :, np.newaxis]

    out_f = rgb_f * (1.0 - blend) + bg_map * blend
    out_u8 = np.clip(np.rint(out_f), 0, 255).astype(np.uint8)
    out_img = Image.fromarray(out_u8, mode="RGB")
    if was_gray:
        out_img = out_img.convert("L")
    return out_img, True


def restore_line_crop(
    crop: Image.Image,
    *,
    mode: RestoreMode = "auto",
    bleedthrough_in_auto: bool = False,
) -> tuple[Image.Image, dict[str, bool]]:
    """Run local illumination flattening and bleed-through suppression on a line crop."""
    if mode == "neural":
        from typolith.engines.restore_onnx import restore_image_neural

        restored_img, neural_applied = restore_image_neural(crop)
        if neural_applied:
            return restored_img, {"illumination": True, "bleedthrough": True, "neural": True}
        fallback_img, fallback_flags = restore_line_crop(crop, mode="restore")
        return fallback_img, {**fallback_flags, "neural": False}

    if mode == "off" or mode not in ("auto", "restore"):
        return crop, {"illumination": False, "bleedthrough": False}

    work, illum_applied = flatten_illumination_crop(crop, mode=mode)
    if mode == "auto" and not bleedthrough_in_auto:
        bleed_applied = False
    else:
        work, bleed_applied = suppress_bleedthrough_crop(work, mode=mode)
    return work, {"illumination": illum_applied, "bleedthrough": bleed_applied}


def detect_cinnabar_strength(rgb: np.ndarray) -> tuple[np.ndarray, float, int, np.ndarray]:
    """Estimate per-pixel cinnabar strength, coverage fraction, pixel count, and paper background RGB.

    Uses relative absorption against estimated paper background (90th percentile
    of non-mask pixels) and requires true red dominance (``r > g`` and ``r > b``)
    so aged cream/sepia paper and neutral dark ink receive weight 0.
    """
    arr = np.asarray(rgb, dtype=np.float32)
    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]

    fg_mask = _non_mask_pixels(arr)
    if not np.any(fg_mask):
        fg_mask = np.ones(r.shape, dtype=bool)

    bg_r = float(np.percentile(r[fg_mask], 90.0))
    bg_g = float(np.percentile(g[fg_mask], 90.0))
    bg_b = float(np.percentile(b[fg_mask], 90.0))

    d_r = np.maximum(0.0, bg_r - r)
    d_g = np.maximum(0.0, bg_g - g)
    d_b = np.maximum(0.0, bg_b - b)

    min_gb = np.minimum(d_g, d_b)
    max_gb = np.maximum(d_g, d_b)
    excess_red = min_gb - d_r
    red_ratio = excess_red / np.maximum(max_gb, 1.0)

    raw_alpha = np.clip((excess_red - 18.0) / 27.0, 0.0, 1.0)
    alpha = np.where(
        (r > g) & (r > b) & (max_gb > 20.0) & (red_ratio >= 0.25),
        raw_alpha,
        0.0,
    ).astype(np.float32)

    rubric_pixel_count = int((alpha > 0.35).sum())
    rubric_fraction = float(rubric_pixel_count) / float(max(1, alpha.size))
    bg_rgb = np.array([bg_r, bg_g, bg_b], dtype=np.float32)
    return alpha, rubric_fraction, rubric_pixel_count, bg_rgb


def enhance_cinnabar_crop(
    crop: Image.Image,
    *,
    mode: Literal["auto", "off", "cinnabar"] = "auto",
    min_rubric_pixels: int = 12,
) -> tuple[Image.Image, bool]:
    """Convert cinnabar/rubric ink into high-contrast neutral ink matching dark-ink luminance depth.

    In ``auto`` mode, neutral/grayscale or non-rubric sepia crops bypass conversion
    with zero modification.
    """
    if mode == "off" or crop.mode not in ("RGB", "RGBA"):
        return crop, False

    rgb_img = crop if crop.mode == "RGB" else crop.convert("RGB")
    rgb_u8 = np.asarray(rgb_img, dtype=np.uint8)
    rgb_i16 = rgb_u8.astype(np.int16)
    r_i, g_i, b_i = rgb_i16[:, :, 0], rgb_i16[:, :, 1], rgb_i16[:, :, 2]

    if mode == "auto":
        if int(np.max(np.abs(r_i - g_i))) + int(np.max(np.abs(r_i - b_i))) <= 15:
            return crop, False
        if int(((r_i - g_i >= 18) & (r_i - b_i >= 18)).sum()) < min_rubric_pixels:
            return crop, False

    alpha, _frac, rubric_px, bg_rgb = detect_cinnabar_strength(rgb_u8)
    if mode == "auto" and rubric_px < min_rubric_pixels:
        return crop, False

    rgb_f = rgb_u8.astype(np.float32)
    d_r = np.maximum(0.0, float(bg_rgb[0]) - rgb_f[:, :, 0])
    d_g = np.maximum(0.0, float(bg_rgb[1]) - rgb_f[:, :, 1])
    d_b = np.maximum(0.0, float(bg_rgb[2]) - rgb_f[:, :, 2])

    bg_l = 0.299 * float(bg_rgb[0]) + 0.587 * float(bg_rgb[1]) + 0.114 * float(bg_rgb[2])
    ink_abs = np.maximum(d_r, np.maximum(d_g, d_b))
    cinnabar_gain = 1.0
    red_fg = alpha > 0.25
    dark_fg = (alpha < 0.08) & (ink_abs >= 20.0)
    if np.any(red_fg) and np.any(dark_fg):
        red_p90 = float(np.percentile(ink_abs[red_fg], 90.0))
        dark_p95 = float(np.percentile(ink_abs[dark_fg], 95.0))
        if dark_p95 >= 85.0 and red_p90 < 0.72 * dark_p95:
            cinnabar_gain = float(np.clip((0.78 * dark_p95) / max(red_p90, 24.0), 1.0, 1.75))
    cinnabar_l = np.clip(bg_l - ink_abs * cinnabar_gain, 0.0, 255.0)

    a3 = alpha[:, :, np.newaxis]
    blended = rgb_f * (1.0 - a3) + cinnabar_l[:, :, np.newaxis] * a3
    out_u8 = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    return Image.fromarray(out_u8, mode="RGB"), True


def normalize_dark_crop(
    crop: Image.Image,
    *,
    dark_p95_threshold: float = 165.0,
    target_bg: float = 232.0,
    min_dynamic_range: float = 25.0,
) -> tuple[Image.Image, bool]:
    """Lift underexposed/dark-background line crops toward standard paper brightness.

    Preserves relative stroke contrast linearly (capped scale <= 2.2) so shadow
    ink is not crushed while leaving normal bright crops untouched.
    """
    if crop.mode == "L":
        arr = np.asarray(crop, dtype=np.float32)
        lum = arr
        out_mode = "L"
    elif crop.mode in ("RGB", "RGBA"):
        rgb_img = crop if crop.mode == "RGB" else crop.convert("RGB")
        arr = np.asarray(rgb_img, dtype=np.float32)
        lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        out_mode = "RGB"
    else:
        return crop, False

    non_white = lum < 254.0
    if float(np.mean(non_white)) >= 0.20:
        sample = lum[non_white]
    else:
        sample = lum.ravel()

    p05, p95 = np.percentile(sample, [5.0, 95.0])
    if float(p95) >= dark_p95_threshold or float(p95 - p05) < min_dynamic_range:
        return crop, False

    scale = min(2.2, float(target_bg) / max(float(p95), 1.0))
    if scale <= 1.02:
        return crop, False

    lifted = np.clip(np.rint(arr * scale), 0, 255).astype(np.uint8)
    return Image.fromarray(lifted, mode=out_mode), True


def normalize_pale_crop(
    crop: Image.Image,
    *,
    contrast_threshold: float = 90.0,
    min_span: float = 12.0,
    target_span: float = 128.0,
    max_gain: float = 1.65,
) -> tuple[Image.Image, bool]:
    """Apply gentle single-pass local contrast stretch to pale low-contrast line crops.

    Expands ink depth linearly below the estimated paper tone while leaving normal
    contrast crops (``p95 - p05 >= contrast_threshold``) and blank crops untouched,
    and preserving RGB ratios for cinnabar ink.
    """
    if crop.mode not in ("L", "RGB", "RGBA"):
        return crop, False

    was_gray = crop.mode == "L"
    rgb_img = crop.convert("RGB") if crop.mode != "RGB" else crop
    rgb_u8 = np.asarray(rgb_img, dtype=np.uint8)
    if rgb_u8.size == 0:
        return crop, False

    fg = _non_mask_pixels(rgb_u8)
    if not np.any(fg):
        fg = np.ones(rgb_u8.shape[:2], dtype=bool)

    rgb_f = rgb_u8.astype(np.float32)
    lum = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]
    p05, p95 = np.percentile(lum[fg], [5.0, 95.0])
    span = float(p95 - p05)
    if span >= float(contrast_threshold) or span < float(min_span):
        return crop, False

    gain = float(np.clip(float(target_span) / max(span, 18.0), 1.0, float(max_gain)))
    if gain <= 1.02:
        return crop, False

    bg_rgb = np.percentile(rgb_f[fg], 92.0, axis=0).astype(np.float32)
    out_f = bg_rgb[np.newaxis, np.newaxis, :] - (bg_rgb[np.newaxis, np.newaxis, :] - rgb_f) * gain
    out_u8 = np.clip(np.rint(out_f), 0, 255).astype(np.uint8)
    out_img = Image.fromarray(out_u8, mode="RGB")
    if was_gray:
        out_img = out_img.convert("L")
    return out_img, True


def _estimate_page_background_2d(rgb_img: Image.Image) -> np.ndarray:
    """Estimate smooth 2D RGB paper illumination map for a full page."""
    w, h = rgb_img.size
    if w <= 0 or h <= 0:
        return np.zeros((max(1, h), max(1, w), 3), dtype=np.float32)

    scale = 160.0 / float(max(w, h))
    sw = max(16, int(round(w * scale))) if scale < 1.0 else w
    sh = max(16, int(round(h * scale))) if scale < 1.0 else h
    small = rgb_img.resize((sw, sh), Image.Resampling.BILINEAR) if (sw, sh) != (w, h) else rgb_img
    dilated = small.filter(ImageFilter.MaxFilter(size=9))
    blurred = dilated.filter(ImageFilter.GaussianBlur(radius=4))
    bg_full = blurred.resize((w, h), Image.Resampling.BILINEAR) if blurred.size != (w, h) else blurred
    return np.asarray(bg_full, dtype=np.float32)


def analyze_page_scan_quality(image: Image.Image) -> dict[str, Any]:
    """Quickly inspect a page image for dark background, uneven lighting, show-through, and rubric ink."""
    rgb_img = image if image.mode == "RGB" else image.convert("RGB")
    w, h = rgb_img.size
    scale = min(1.0, 512.0 / float(max(1, w, h)))
    if scale < 1.0:
        sw = max(32, int(round(w * scale)))
        sh = max(32, int(round(h * scale)))
        work = rgb_img.resize((sw, sh), Image.Resampling.BILINEAR)
    else:
        work = rgb_img

    rgb_u8 = np.asarray(work, dtype=np.uint8)
    bg_map = _estimate_page_background_2d(work)
    bg_lum = 0.299 * bg_map[:, :, 0] + 0.587 * bg_map[:, :, 1] + 0.114 * bg_map[:, :, 2]

    bg_p05, bg_p90, bg_p95 = np.percentile(bg_lum, [5.0, 90.0, 95.0])
    uneven_span = float(bg_p95 - bg_p05)

    rgb_f = rgb_u8.astype(np.float32)
    lum = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]
    ink_depth = np.maximum(0.0, bg_lum - lum)
    ink_p98 = float(np.percentile(ink_depth, 98.0))

    alpha_red, _frac, rubric_px, _ = detect_cinnabar_strength(rgb_u8)
    has_cinnabar = bool(rubric_px >= 24)

    if ink_p98 >= 75.0:
        high_thr = min(64.0, 0.34 * ink_p98)
        strong_pil = Image.fromarray(
            np.where(ink_depth >= high_thr, 255, 0).astype(np.uint8),
            mode="L",
        )
        near_strong = np.asarray(strong_pil.filter(ImageFilter.MaxFilter(size=5)), dtype=np.uint8) > 0
        faint_mask = (ink_depth > 14.0) & (ink_depth < high_thr) & (~near_strong) & (alpha_red < 0.2)
        bleed_fraction = float(np.mean(faint_mask))
    else:
        bleed_fraction = 0.0

    deg = assess_page_degradation(rgb_img)
    bleed_thr = compute_bleed_threshold(
        has_cinnabar=has_cinnabar,
        edge_sharpness=float(deg["edge_sharpness"]),
        ink_contrast=float(deg["ink_contrast"]),
    )

    issues: list[str] = []
    if float(bg_p90) < 165.0:
        issues.append("dark")
    if uneven_span >= 32.0:
        issues.append("uneven_light")
    if bleed_fraction >= bleed_thr:
        issues.append("bleedthrough")

    recommended_mode = deg["recommended_mode"]

    return {
        "issues": issues,
        "recommended_mode": recommended_mode,
        "has_cinnabar": has_cinnabar,
        "bg_p90": round(float(bg_p90), 1),
        "uneven_span": round(uneven_span, 1),
        "bleed_fraction": round(bleed_fraction, 4),
    }


def assess_page_degradation(image: Image.Image) -> dict[str, Any]:
    """Classify page degradation via brightness, uneven lighting, speckle, ink contrast, and stroke sharpness."""
    rgb_img = image if image.mode == "RGB" else image.convert("RGB")
    w, h = rgb_img.size
    scale = min(1.0, 640.0 / float(max(1, w, h)))
    if scale < 1.0:
        sw = max(32, int(round(w * scale)))
        sh = max(32, int(round(h * scale)))
        work = rgb_img.resize((sw, sh), Image.Resampling.BILINEAR)
    else:
        work = rgb_img

    rgb_u8 = np.asarray(work, dtype=np.uint8)
    bg_map = _estimate_page_background_2d(work)
    bg_lum = 0.299 * bg_map[:, :, 0] + 0.587 * bg_map[:, :, 1] + 0.114 * bg_map[:, :, 2]

    bg_p10, bg_p90, bg_p95 = np.percentile(bg_lum, [10.0, 90.0, 95.0])
    bg_std = float(np.std(bg_lum))
    bg_unevenness = float(bg_p95 - bg_p10)

    rgb_f = rgb_u8.astype(np.float32)
    lum = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]
    ink_depth = np.maximum(0.0, bg_lum - lum)
    ink_contrast = float(np.percentile(ink_depth, 98.0))

    gx = np.abs(np.diff(lum, axis=1, prepend=lum[:, :1]))
    gy = np.abs(np.diff(lum, axis=0, prepend=lum[:1, :]))
    grad_mag = np.maximum(gx, gy)
    grad_p98 = 0.5 * (float(np.percentile(gx, 98.0)) + float(np.percentile(gy, 98.0)))
    ink_mask = ink_depth >= max(12.0, 0.25 * ink_contrast)
    edge_mask = ink_mask & (grad_mag >= max(6.0, 0.08 * ink_contrast))
    if np.any(edge_mask):
        edge_grad = float(np.percentile(grad_mag[edge_mask], 90.0))
        edge_sharpness = edge_grad / max(1.0, ink_contrast)
    else:
        edge_sharpness = 1.0 if ink_contrast >= 60.0 else (grad_p98 / max(1.0, ink_contrast))
    bg_speckle_ratio = float(np.mean((ink_depth >= 15.0) & (ink_depth <= 55.0)))

    alpha_red, _frac, rubric_px, _ = detect_cinnabar_strength(rgb_u8)
    has_cinnabar = bool(rubric_px >= 24)

    if ink_contrast >= 75.0:
        high_thr = min(64.0, 0.34 * ink_contrast)
        strong_pil = Image.fromarray(
            np.where(ink_depth >= high_thr, 255, 0).astype(np.uint8),
            mode="L",
        )
        near_strong = np.asarray(strong_pil.filter(ImageFilter.MaxFilter(size=5)), dtype=np.uint8) > 0
        faint_mask = (ink_depth > 14.0) & (ink_depth < high_thr) & (~near_strong) & (alpha_red < 0.2)
        bleed_fraction = float(np.mean(faint_mask))
    else:
        bleed_fraction = 0.0

    bleed_thr = compute_bleed_threshold(
        has_cinnabar=has_cinnabar,
        edge_sharpness=edge_sharpness,
        ink_contrast=ink_contrast,
    )
    needs_deep = bool(
        ink_contrast < 60.0
        or edge_sharpness < 0.48
        or (grad_p98 < 48.0 and ink_contrast < 120.0)
        or bleed_fraction >= bleed_thr
    )
    needs_light = bool(
        not needs_deep and (bg_unevenness >= 32.0 or float(bg_p90) < 125.0)
    )

    if needs_deep:
        recommended_mode: Literal["none", "light", "deep"] = "deep"
    elif needs_light:
        recommended_mode = "light"
    else:
        recommended_mode = "none"

    return {
        "recommended_mode": recommended_mode,
        "has_cinnabar": has_cinnabar,
        "bg_luma_p90": round(float(bg_p90), 1),
        "bg_std": round(bg_std, 2),
        "bg_unevenness": round(bg_unevenness, 1),
        "ink_contrast": round(ink_contrast, 1),
        "grad_p98": round(grad_p98, 1),
        "edge_sharpness": round(edge_sharpness, 3),
        "bg_speckle_ratio": round(bg_speckle_ratio, 4),
        "bleed_fraction": round(bleed_fraction, 4),
    }


def _ink_retention_ok(src_rgb: Image.Image, out_rgb: Image.Image) -> tuple[bool, float]:
    """Verify deep scan restoration preserved genuine dark-stroke ink contrast."""
    w, h = src_rgb.size
    scale = min(1.0, 512.0 / float(max(1, w, h)))
    if scale < 1.0:
        sw = max(32, int(round(w * scale)))
        sh = max(32, int(round(h * scale)))
        src_s = src_rgb.resize((sw, sh), Image.Resampling.BILINEAR)
        out_s = out_rgb.resize((sw, sh), Image.Resampling.BILINEAR)
    else:
        src_s = src_rgb
        out_s = out_rgb

    bg_src = _estimate_page_background_2d(src_s)
    bg_out = _estimate_page_background_2d(out_s)
    bg_src_lum = 0.299 * bg_src[:, :, 0] + 0.587 * bg_src[:, :, 1] + 0.114 * bg_src[:, :, 2]
    bg_out_lum = 0.299 * bg_out[:, :, 0] + 0.587 * bg_out[:, :, 1] + 0.114 * bg_out[:, :, 2]

    src_f = np.asarray(src_s, dtype=np.float32)
    out_f = np.asarray(out_s, dtype=np.float32)
    src_lum = 0.299 * src_f[:, :, 0] + 0.587 * src_f[:, :, 1] + 0.114 * src_f[:, :, 2]
    out_lum = 0.299 * out_f[:, :, 0] + 0.587 * out_f[:, :, 1] + 0.114 * out_f[:, :, 2]

    ink_src = np.maximum(0.0, bg_src_lum - src_lum)
    ink_out = np.maximum(0.0, bg_out_lum - out_lum)
    p98_src = float(np.percentile(ink_src, 98.0))
    p98_out = float(np.percentile(ink_out, 98.0))
    if p98_src < 28.0:
        return True, 1.0

    strong = ink_src >= max(24.0, 0.45 * p98_src)
    if np.any(strong):
        ratio = float(np.mean(ink_out[strong])) / max(1.0, float(np.mean(ink_src[strong])))
    else:
        ratio = 1.0
    return (p98_out >= 0.55 * p98_src and ratio >= 0.50), ratio


def enhance_page_image(
    image: Image.Image,
    *,
    mode: PageEnhanceMode,
    power_mode: Literal["quiet", "normal", "max"] = "normal",
) -> tuple[Image.Image, dict[str, Any]]:
    """Apply automatic ('auto'), illumination flattening ('light'), or deep neural ('deep') restoration."""
    if mode not in ("auto", "light", "deep"):
        raise ValueError(f"Unsupported page enhance mode: {mode!r}")

    rgb_img = image if image.mode == "RGB" else image.convert("RGB")
    rgb_u8 = np.asarray(rgb_img, dtype=np.uint8)
    rgb_f = rgb_u8.astype(np.float32)
    luma_before = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]
    bg_before = float(np.percentile(luma_before, 90.0))

    degradation: dict[str, Any] | None = None
    effective_mode: Literal["none", "light", "deep"]
    if mode == "auto":
        degradation = assess_page_degradation(rgb_img)
        effective_mode = degradation["recommended_mode"]
        if effective_mode == "none":
            return rgb_img.copy(), {
                "mode": "none",
                "requested_mode": "auto",
                "resolved_mode": "none",
                "applied": False,
                "used_neural": False,
                "ink_guard_triggered": False,
                "bg_luma_before": round(bg_before, 1),
                "bg_luma_after": round(bg_before, 1),
                "degradation": degradation,
                "discrepancy": {
                    "has_warning": False,
                    "thin_stroke_loss_ratio": 0.0,
                    "color_loss_ratio": 0.0,
                    "flagged_regions": [],
                },
            }
    else:
        effective_mode = mode

    used_neural = False
    ink_guard_triggered = False
    out_img: Image.Image

    if effective_mode == "light":
        bg_map = _estimate_page_background_2d(rgb_img)
        gain_c = np.clip(246.0 / np.maximum(bg_map, 38.0), 0.95, 2.25)
        flat_f = np.clip(rgb_f * gain_c, 0.0, 255.0)
        flat_u8 = np.rint(flat_f).astype(np.uint8)
        alpha_red, _, _, _ = detect_cinnabar_strength(flat_u8)
        lum2 = 0.299 * flat_f[:, :, 0] + 0.587 * flat_f[:, :, 1] + 0.114 * flat_f[:, :, 2]
        bg2 = _estimate_page_background_2d(Image.fromarray(flat_u8, mode="RGB"))
        bg2_lum = 0.299 * bg2[:, :, 0] + 0.587 * bg2[:, :, 1] + 0.114 * bg2[:, :, 2]
        ink_depth = np.maximum(0.0, bg2_lum - lum2)
        bg_clean_w = (1.0 - np.clip((ink_depth - 6.0) / 14.0, 0.0, 1.0)) * (1.0 - alpha_red)
        bg_clean_w = bg_clean_w * bg_clean_w * (3.0 - 2.0 * bg_clean_w)
        clean_f = flat_f * (1.0 - 0.65 * bg_clean_w[:, :, np.newaxis]) + 248.0 * (0.65 * bg_clean_w[:, :, np.newaxis])
        ink_w = np.clip((ink_depth - 20.0) / 28.0, 0.0, 1.0) * (1.0 - alpha_red)
        ink_w = ink_w * ink_w * (3.0 - 2.0 * ink_w)
        delta = np.maximum(0.0, bg2 - clean_f)
        out_f = np.clip(clean_f - 0.20 * delta * ink_w[:, :, np.newaxis], 0.0, 255.0)
        out_img = Image.fromarray(np.clip(np.rint(out_f), 0, 255).astype(np.uint8), mode="RGB")
    else:
        from typolith.engines.restore_onnx import restore_image_neural

        restored_img, applied = restore_image_neural(rgb_img, power_mode=power_mode)
        cand_ok = False
        if applied:
            cand_img = restored_img if restored_img.mode == "RGB" else restored_img.convert("RGB")
            cand_ok, _ = _ink_retention_ok(rgb_img, cand_img)
            if cand_ok:
                out_img = cand_img
                used_neural = True
            else:
                ink_guard_triggered = True
        if not cand_ok:
            bg_map = _estimate_page_background_2d(rgb_img)
            bg_lum = 0.299 * bg_map[:, :, 0] + 0.587 * bg_map[:, :, 1] + 0.114 * bg_map[:, :, 2]
            gain = np.clip(240.0 / np.maximum(bg_lum, 38.0), 0.90, 2.15)
            light_u8 = np.clip(np.rint(rgb_f * gain[:, :, np.newaxis]), 0, 255).astype(np.uint8)
            light_img = Image.fromarray(light_u8, mode="RGB")
            bg2 = _estimate_page_background_2d(light_img)
            bg2_lum = 0.299 * bg2[:, :, 0] + 0.587 * bg2[:, :, 1] + 0.114 * bg2[:, :, 2]
            light_f = light_u8.astype(np.float32)
            lum2 = 0.299 * light_f[:, :, 0] + 0.587 * light_f[:, :, 1] + 0.114 * light_f[:, :, 2]
            ink_depth = np.maximum(0.0, bg2_lum - lum2)
            ink_p98 = float(np.percentile(ink_depth, 98.0))
            if ink_guard_triggered or ink_p98 < 145.0:
                boost = float(np.clip(175.0 / max(ink_p98, 45.0), 1.15, 1.85))
                delta = np.maximum(0.0, bg2 - light_f)
                w = np.clip((ink_depth - 14.0) / 26.0, 0.0, 1.0)
                w = w * w * (3.0 - 2.0 * w)
                out_f = np.clip(bg2 - delta * (1.0 + (boost - 1.0) * w[:, :, np.newaxis]), 0.0, 255.0)
                out_img = Image.fromarray(np.clip(np.rint(out_f), 0, 255).astype(np.uint8), mode="RGB")
            elif ink_p98 >= 110.0:
                alpha_red, _, _, _ = detect_cinnabar_strength(light_u8)
                low_thr = float(np.clip(0.14 * ink_p98, 12.0, 32.0))
                high_thr = float(np.clip(0.32 * ink_p98, 30.0, 64.0))
                t = np.clip((ink_depth - low_thr) / max(1.0, high_thr - low_thr), 0.0, 1.0)
                smooth = t * t * (3.0 - 2.0 * t)
                keep = np.maximum(smooth, alpha_red)
                blend = np.where(ink_depth > 8.0, 0.72 * (1.0 - keep), 0.0)[:, :, np.newaxis]
                out_f = light_f * (1.0 - blend) + bg2 * blend
                out_img = Image.fromarray(np.clip(np.rint(out_f), 0, 255).astype(np.uint8), mode="RGB")
            else:
                out_img = light_img

    out_f_after = np.asarray(out_img, dtype=np.float32)
    luma_after = 0.299 * out_f_after[:, :, 0] + 0.587 * out_f_after[:, :, 1] + 0.114 * out_f_after[:, :, 2]
    bg_after = float(np.percentile(luma_after, 90.0))

    out_meta: dict[str, Any] = {
        "mode": effective_mode,
        "requested_mode": mode,
        "resolved_mode": effective_mode,
        "applied": True,
        "used_neural": used_neural,
        "ink_guard_triggered": ink_guard_triggered,
        "bg_luma_before": round(bg_before, 1),
        "bg_luma_after": round(bg_after, 1),
        "discrepancy": assess_enhanced_discrepancy(rgb_img, out_img),
    }
    if degradation is not None:
        out_meta["degradation"] = degradation
    return out_img, out_meta


def clean_page_bleedthrough_and_shadows(
    image: Image.Image,
    *,
    remove_spine_shadow: bool = True,
    suppress_bleedthrough: bool = True,
    preserve_cinnabar: bool = True,
    bleed_strength: float = 0.78,
) -> tuple[Image.Image, dict[str, Any]]:
    """Suppress gutter shadows and verso bleed-through while preserving primary ink and cinnabar."""
    rgb = image.convert("RGB") if image.mode != "RGB" else image
    w, h = rgb.size
    empty_discrepancy: dict[str, Any] = {
        "has_warning": False,
        "thin_stroke_loss_ratio": 0.0,
        "color_loss_ratio": 0.0,
        "flagged_regions": [],
    }
    empty_protected = {
        "cinnabar": 0.0,
        "thin_stroke": 0.0,
        "marginalia": 0.0,
        "ornament": 0.0,
    }
    if w < 16 or h < 16 or (not remove_spine_shadow and not suppress_bleedthrough):
        return rgb.copy(), {
            "applied": False,
            "shadow_removed": False,
            "bleed_suppressed": False,
            "shadow_drop_before": 0.0,
            "bleed_fraction_before": 0.0,
            "protected_fractions": dict(empty_protected),
            "discrepancy": dict(empty_discrepancy),
        }

    arr_u8 = np.asarray(rgb, dtype=np.uint8)
    arr_f = arr_u8.astype(np.float32)

    # Dual-scale paper surface: ~240px max-filter removes ink strokes while tracking spine shadow ramp
    bg_scale = min(1.0, 240.0 / float(max(w, h)))
    sw = max(16, int(round(w * bg_scale)))
    sh = max(16, int(round(h * bg_scale)))
    small = rgb.resize((sw, sh), Image.Resampling.BILINEAR) if (sw, sh) != (w, h) else rgb
    bg_small = small.filter(ImageFilter.MaxFilter(size=7)).filter(ImageFilter.GaussianBlur(radius=3))
    bg_map = np.asarray(
        bg_small.resize((w, h), Image.Resampling.BILINEAR) if bg_small.size != (w, h) else bg_small,
        dtype=np.float32,
    )
    bg_lum = 0.299 * bg_map[:, :, 0] + 0.587 * bg_map[:, :, 1] + 0.114 * bg_map[:, :, 2]

    lum = 0.299 * arr_f[:, :, 0] + 0.587 * arr_f[:, :, 1] + 0.114 * arr_f[:, :, 2]
    center_bg = float(np.percentile(bg_lum[int(0.1 * h) : max(int(0.1 * h) + 1, int(0.9 * h)), int(0.25 * w) : max(int(0.25 * w) + 1, int(0.75 * w))], 85.0))
    bg_p05 = float(np.percentile(bg_lum, 5.0))
    shadow_drop_before = max(0.0, center_bg - bg_p05)

    # Protect cinnabar pixels so red initials and rubrication keep full chromaticity
    if preserve_cinnabar:
        alpha_red, _, rubric_px, _ = detect_cinnabar_strength(arr_u8)
        if rubric_px > 0:
            prot_pil = Image.fromarray(np.clip(np.rint(alpha_red * 255.0), 0, 255).astype(np.uint8), mode="L")
            prot_red = np.asarray(prot_pil.filter(ImageFilter.MaxFilter(size=3)), dtype=np.float32) / 255.0
        else:
            prot_red = np.zeros((h, w), dtype=np.float32)
    else:
        prot_red = np.zeros((h, w), dtype=np.float32)

    work_f = arr_f.copy()
    shadow_removed = False
    if remove_spine_shadow and shadow_drop_before >= 18.0:
        target_bg = max(228.0, min(246.0, center_bg + 4.0))
        # Preserve RGB ratios using scalar luminance gain so red cinnabar never washes out to pink
        gain = np.clip(target_bg / np.maximum(bg_lum, 36.0), 0.94, 2.35)
        work_f = np.clip(work_f * gain[:, :, np.newaxis], 0.0, 255.0)
        bg_map = np.clip(bg_map * gain[:, :, np.newaxis], 0.0, 255.0)
        bg_lum = 0.299 * bg_map[:, :, 0] + 0.587 * bg_map[:, :, 1] + 0.114 * bg_map[:, :, 2]
        shadow_removed = True

    work_lum = 0.299 * work_f[:, :, 0] + 0.587 * work_f[:, :, 1] + 0.114 * work_f[:, :, 2]
    ink_depth = np.maximum(0.0, bg_lum - work_lum)
    ink_p98 = float(np.percentile(ink_depth, 98.0))

    bleed_fraction_before = 0.0
    bleed_suppressed = False
    protected_fractions = dict(empty_protected)
    if suppress_bleedthrough and ink_p98 >= 65.0:
        high_thr = float(np.clip(0.36 * ink_p98, 28.0, 68.0))
        low_thr = float(np.clip(0.13 * ink_p98, 10.0, 28.0))

        work_u8 = np.clip(np.rint(work_f), 0, 255).astype(np.uint8)
        prot = build_cleanup_protection_mask(
            work_u8,
            ink_depth,
            ink_p98,
            preserve_cinnabar=preserve_cinnabar,
        )
        protected_fractions = {
            "cinnabar": round(float(np.mean(prot["cinnabar_mask"] > 0.2)), 4),
            "thin_stroke": round(float(np.mean(prot["thin_stroke_mask"] > 0.2)), 4),
            "marginalia": round(float(np.mean(prot["marginalia_mask"] > 0.2)), 4),
            "ornament": round(float(np.mean(prot["ornament_mask"] > 0.2)), 4),
        }

        # Protect pixels adjacent to strong primary strokes (thin serifs, diacritics, titlos)
        strong_pil = Image.fromarray(
            np.where(ink_depth >= high_thr, 255, 0).astype(np.uint8),
            mode="L",
        )
        near_strong = np.asarray(strong_pil.filter(ImageFilter.MaxFilter(size=3)), dtype=np.float32) / 255.0

        gx = np.abs(np.diff(work_lum, axis=1, prepend=work_lum[:, :1]))
        gy = np.abs(np.diff(work_lum, axis=0, prepend=work_lum[:1, :]))
        grad_mag = np.maximum(gx, gy)
        sharp_stroke = np.clip((grad_mag - 0.14 * ink_p98) / max(8.0, 0.16 * ink_p98), 0.0, 1.0)

        faint_ghost = (ink_depth > 10.0) & (ink_depth < high_thr) & (near_strong < 0.5) & (prot_red < 0.2)
        bleed_fraction_before = float(np.mean(faint_ghost))

        if bleed_fraction_before >= 0.025:
            t = np.clip((ink_depth - low_thr) / max(1.0, high_thr - low_thr), 0.0, 1.0)
            smooth = t * t * (3.0 - 2.0 * t)
            keep = np.maximum(
                smooth,
                np.maximum(
                    prot_red,
                    np.maximum(prot["keep_mask"], np.maximum(0.85 * near_strong, 0.75 * sharp_stroke)),
                ),
            )
            blend = np.where(ink_depth > 7.0, float(np.clip(bleed_strength, 0.0, 0.95)) * (1.0 - keep), 0.0)
            work_f = work_f * (1.0 - blend[:, :, np.newaxis]) + bg_map * blend[:, :, np.newaxis]
            bleed_suppressed = True

    applied = bool(shadow_removed or bleed_suppressed)
    if not applied:
        return rgb.copy(), {
            "applied": False,
            "shadow_removed": False,
            "bleed_suppressed": False,
            "shadow_drop_before": round(shadow_drop_before, 1),
            "bleed_fraction_before": round(bleed_fraction_before, 4),
            "protected_fractions": protected_fractions,
            "discrepancy": dict(empty_discrepancy),
        }

    out_u8 = np.clip(np.rint(work_f), 0, 255).astype(np.uint8)
    out_img = Image.fromarray(out_u8, mode="RGB")
    return out_img, {
        "applied": True,
        "shadow_removed": shadow_removed,
        "bleed_suppressed": bleed_suppressed,
        "shadow_drop_before": round(shadow_drop_before, 1),
        "bleed_fraction_before": round(bleed_fraction_before, 4),
        "protected_fractions": protected_fractions,
        "discrepancy": assess_enhanced_discrepancy(rgb, out_img),
    }


def add_vertical_paper_padding(
    crop: Image.Image,
    *,
    pad_top_ratio: float = 0.07,
    min_pad_top: int = 5,
    pad_bot_ratio: float = 0.04,
    min_pad_bot: int = 3,
) -> Image.Image:
    """Pad a crop vertically with estimated paper tone so lofts/descenders survive tight cuts."""
    cw, ch = crop.size
    pad_top = max(int(min_pad_top), int(round(float(pad_top_ratio) * float(ch))))
    pad_bot = max(int(min_pad_bot), int(round(float(pad_bot_ratio) * float(ch))))
    if pad_top <= 0 and pad_bot <= 0:
        return crop
    arr = np.asarray(crop.convert("RGB"), dtype=np.uint8)
    bg = _estimate_mask_bg_rgb(arr, None)
    out = Image.new("RGB", (cw, ch + pad_top + pad_bot), bg)
    out.paste(crop.convert("RGB"), (0, pad_top))
    return out


def build_neighbor_aware_crops(
    rgb_image: Image.Image,
    lines: Sequence[TextLine],
    *,
    only_line_ids: set[str] | None = None,
    dewarp: bool = True,
    pad_x: int | tuple[int, int] | None = None,
    pad_top_ratio: float = 0.07,
    min_pad_top: int = 5,
    pad_bot_ratio: float = 0.04,
    min_pad_bot: int = 3,
    separator_boxes: Sequence[tuple[int, int, int, int]] | None = None,
    erase_separators: bool = True,
    detect_ink_rules: bool | None = None,
) -> dict[str, Image.Image]:
    """Crop lines using neighbor-bounded polygons while leaving the input lines untouched."""
    if not lines:
        return {}

    eff_seps: list[tuple[int, int, int, int]] = list(separator_boxes) if separator_boxes is not None else []
    should_detect_ink = (
        bool(erase_separators)
        if detect_ink_rules is None
        else (bool(erase_separators) and bool(detect_ink_rules))
    )
    if should_detect_ink:
        ink_rules = detect_ink_vertical_rules(rgb_image, lines)
        if ink_rules:
            eff_seps.extend(ink_rules)
    work_img = erase_vertical_separators(rgb_image, eff_seps) if (erase_separators and eff_seps) else rgb_image

    poly_infos = compute_neighbor_aware_polygons(list(lines), work_img.size[1])
    result: dict[str, Image.Image] = {}
    for ln, pinfo in zip(lines, poly_infos):
        if only_line_ids is not None and ln.id not in only_line_ids:
            continue
        tmp_ln = ln.model_copy(
            update={
                "raw_polygon": list(ln.raw_polygon) if ln.raw_polygon else list(ln.polygon),
                "polygon": list(pinfo["polygon"]),
            }
        )
        eff_pad_x: int | tuple[int, int] = (
            compute_neighbor_bounded_pad_x(tmp_ln, lines, work_img.size[0], separator_boxes=eff_seps)
            if pad_x is None
            else _normalize_pad_x(tmp_ln.polygon or tmp_ln.baseline, pad_x)
        )
        if dewarp:
            cropped = dewarp_baseline_crop(work_img, tmp_ln, pad_x=eff_pad_x)[0]
        else:
            cropped = crop_masked_line(work_img, tmp_ln, pad_x=eff_pad_x)
        result[ln.id] = add_vertical_paper_padding(
            cropped,
            pad_top_ratio=pad_top_ratio,
            min_pad_top=min_pad_top,
            pad_bot_ratio=pad_bot_ratio,
            min_pad_bot=min_pad_bot,
        )
    return result


def apply_normalized_crop_box(
    image: Image.Image,
    crop_box: Sequence[float],
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Crop an image using normalized (x0, y0, x1, y1) bounds in [0.0, 1.0]."""
    if len(crop_box) != 4:
        raise ValueError(f"crop_box must contain exactly 4 values, got {len(crop_box)}")
    try:
        x0, y0, x1, y1 = (float(v) for v in crop_box)
    except (TypeError, ValueError) as exc:
        raise ValueError("crop_box values must be finite numbers") from exc
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
        raise ValueError("crop_box values must be finite numbers")
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise ValueError(
            f"crop_box must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1, got {(x0, y0, x1, y1)}"
        )

    w, h = image.size
    if w < 1 or h < 1:
        raise ValueError(f"image dimensions must be positive, got {(w, h)}")

    px0 = max(0, min(w - 1, int(round(x0 * w))))
    py0 = max(0, min(h - 1, int(round(y0 * h))))
    px1 = max(px0 + 1, min(w, int(round(x1 * w))))
    py1 = max(py0 + 1, min(h, int(round(y1 * h))))
    crop_px = (px0, py0, px1, py1)
    return image.crop(crop_px), crop_px


def remap_bbox_from_crop(
    bbox: Sequence[float],
    crop_px: tuple[int, int, int, int],
) -> tuple[float, float, float, float]:
    """Map a bbox in cropped-image pixel coordinates back to full-page coordinates."""
    if len(bbox) != 4:
        raise ValueError(f"bbox must contain exactly 4 values, got {len(bbox)}")
    px0, py0, _px1, _py1 = crop_px
    return (
        float(bbox[0]) + px0,
        float(bbox[1]) + py0,
        float(bbox[2]) + px0,
        float(bbox[3]) + py0,
    )
