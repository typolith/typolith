"""Protection masks and discrepancy checks for enhanced page images."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from typolith.engines.memory_budget import downsample_for_analysis

BLEED_THRESHOLD_DEFAULT = 0.080
BLEED_THRESHOLD_CINNABAR_SHARP = 0.140

_MAX_REGIONS = 12


def compute_bleed_threshold(*, has_cinnabar: bool, edge_sharpness: float, ink_contrast: float) -> float:
    """Unified bleed-through threshold: higher for sharp high-contrast cinnabar."""
    if has_cinnabar and edge_sharpness >= 0.50 and ink_contrast >= 75.0:
        return BLEED_THRESHOLD_CINNABAR_SHARP
    return BLEED_THRESHOLD_DEFAULT


def _as_u8(arr: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(arr, dtype=np.float32), 0.0, 255.0).astype(np.uint8)


def _max_filter(arr: np.ndarray, size: int) -> np.ndarray:
    img = Image.fromarray(_as_u8(arr), mode="L")
    return np.asarray(img.filter(ImageFilter.MaxFilter(size)), dtype=np.float32)


def _max_filter_bin(mask: np.ndarray, size: int) -> np.ndarray:
    img = Image.fromarray(((mask > 0.5).astype(np.uint8) * 255), mode="L")
    out = np.asarray(img.filter(ImageFilter.MaxFilter(size)), dtype=np.float32)
    return (out > 127.0).astype(np.float32)


def _luminance(rgb: np.ndarray) -> np.ndarray:
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)


def _gradient(lum: np.ndarray) -> np.ndarray:
    if lum.shape[0] < 2 or lum.shape[1] < 2:
        return np.zeros_like(lum, dtype=np.float32)
    gy, gx = np.gradient(lum)
    return np.maximum(np.abs(gx), np.abs(gy)).astype(np.float32)


def _box_mean(mask: np.ndarray, win: int) -> np.ndarray:
    hh, ww = mask.shape
    win = max(1, min(int(win), hh, ww))
    pad = win // 2
    padded = np.pad(mask.astype(np.float32), pad, mode="edge")
    cs = np.cumsum(np.cumsum(padded, axis=0), axis=1)
    cs = np.pad(cs, ((1, 0), (1, 0)), mode="constant")
    total = (
        cs[win : win + hh, win : win + ww]
        - cs[:hh, win : win + ww]
        - cs[win : win + hh, :ww]
        + cs[:hh, :ww]
    )
    return (total / float(win * win)).astype(np.float32)


def _keep_large_blocks(mask: np.ndarray, min_area: int) -> np.ndarray:
    h, w = mask.shape
    out = np.zeros((h, w), dtype=np.float32)
    seen = np.zeros((h, w), dtype=bool)
    for sy in range(h):
        for sx in range(w):
            if mask[sy, sx] <= 0 or seen[sy, sx]:
                continue
            stack = [(sy, sx)]
            seen[sy, sx] = True
            cells: list[tuple[int, int]] = []
            while stack:
                y, x = stack.pop()
                cells.append((y, x))
                for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if 0 <= ny < h and 0 <= nx < w and not seen[ny, nx] and mask[ny, nx] > 0:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
            if len(cells) >= min_area:
                for y, x in cells:
                    out[y, x] = 1.0
    return out


def _ornament_mask(depth: np.ndarray, cinnabar: np.ndarray, ref: float, h: int, w: int) -> np.ndarray:
    step = max(4, min(h, w) // 96)
    gh = max(1, h // step)
    gw = max(1, w // step)
    # Require clear ink contrast or cinnabar so faint verso bleed-through never forms ornament blocks.
    ink = depth[: gh * step, : gw * step] >= max(24.0, 0.30 * ref)
    cin = cinnabar[: gh * step, : gw * step] > 0.2
    coarse = ink.reshape(gh, step, gw, step).mean(axis=(1, 3)) >= 0.35
    cinn = cin.reshape(gh, step, gw, step).mean(axis=(1, 3)) > 0.2
    seed = (coarse | cinn).astype(np.float32)
    if seed.size == 0 or float(seed.max()) <= 0.0:
        return np.zeros((h, w), dtype=np.float32)
    closed = _max_filter_bin(seed, 3)
    win = max(1, int(round(48.0 / step)))
    dens = _box_mean(seed, win)
    dense = (closed > 0.5) & (dens >= 0.35)
    blocks = _keep_large_blocks(dense, max(1, (48 * 48) // (step * step)))
    up = np.repeat(np.repeat(blocks, step, axis=0), step, axis=1)
    if up.shape != (h, w):
        img = Image.fromarray(_as_u8(up * 255.0), mode="L").resize((w, h), Image.Resampling.NEAREST)
        up = np.asarray(img, dtype=np.float32) / 255.0
    # Gate ornament protection on ink presence so enclosed paper stays cleanable.
    return ((up > 0.5) & ((depth >= max(20.0, 0.24 * ref)) | (cinnabar > 0.2))).astype(np.float32)


def build_cleanup_protection_mask(
    rgb_u8: np.ndarray,
    ink_depth: np.ndarray,
    ink_p98: float,
    *,
    preserve_cinnabar: bool = True,
) -> dict[str, np.ndarray]:
    """Build protection masks for cinnabar/colored ink, thin 1px strokes, marginalia, and ornaments."""
    rgb = np.asarray(rgb_u8, dtype=np.float32)
    depth = np.asarray(ink_depth, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError("rgb_u8 must have shape (H, W, 3)")
    h, w = depth.shape[:2]
    ref = max(1.0, float(ink_p98))

    channels = rgb[..., :3]
    max_c = channels.max(axis=2)
    min_c = channels.min(axis=2)
    chroma = max_c - min_c
    lum = _luminance(channels)

    if preserve_cinnabar:
        seed = ((chroma >= 24.0) & (depth >= 12.0)).astype(np.float32)
        cinnabar = np.maximum(seed, 0.85 * _max_filter_bin(seed, 3))
    else:
        cinnabar = np.zeros((h, w), dtype=np.float32)

    grad = _gradient(lum)
    bg_local = _max_filter(lum, 5)
    excess = bg_local - lum
    stroke_ref = 0.12 * ref
    thin = ((excess >= max(10.0, stroke_ref)) & (grad >= max(8.0, stroke_ref))).astype(np.float32)
    thin = np.maximum(thin, 0.85 * _max_filter_bin(thin, 3))

    ys = np.arange(h, dtype=np.float32)[:, None]
    xs = np.arange(w, dtype=np.float32)[None, :]
    border = (xs < 0.16 * w) | (xs > 0.84 * w) | (ys < 0.09 * h) | (ys > 0.91 * h)
    marg = border & (depth >= max(8.0, 0.08 * ref)) & ((excess >= 6.0) | (grad >= 5.0))
    marginalia = _max_filter_bin(marg.astype(np.float32), 3)

    ornament = _ornament_mask(depth, cinnabar, ref, h, w)

    keep = np.maximum.reduce([cinnabar, thin, marginalia, ornament])
    return {
        "cinnabar_mask": np.clip(cinnabar, 0.0, 1.0).astype(np.float32),
        "thin_stroke_mask": np.clip(thin, 0.0, 1.0).astype(np.float32),
        "marginalia_mask": np.clip(marginalia, 0.0, 1.0).astype(np.float32),
        "ornament_mask": np.clip(ornament, 0.0, 1.0).astype(np.float32),
        "keep_mask": np.clip(keep, 0.0, 1.0).astype(np.float32),
    }


def _empty_report() -> dict[str, Any]:
    return {
        "has_warning": False,
        "thin_stroke_loss_ratio": 0.0,
        "color_loss_ratio": 0.0,
        "flagged_regions": [],
    }


def _ink_fields(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Local ink depth against 2D background surface and luminance gradient."""
    lum = _luminance(rgb)
    h, w = lum.shape
    scale = min(1.0, 256.0 / float(max(h, w)))
    sw = max(1, int(round(w * scale)))
    sh = max(1, int(round(h * scale)))
    small = Image.fromarray(_as_u8(lum), mode="L").resize((sw, sh), Image.Resampling.BILINEAR)
    bg = small.filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.GaussianBlur(2))
    bg_full = np.asarray(bg.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)
    ink = np.clip(bg_full - lum, 0.0, None).astype(np.float32)
    return ink, _gradient(lum)


def assess_enhanced_discrepancy(
    orig_rgb: Image.Image,
    enh_rgb: Image.Image,
    *,
    grid_rows: int = 12,
    grid_cols: int = 8,
) -> dict[str, Any]:
    """Compare original and enhanced copies to detect thin-stroke or color ink loss."""
    if orig_rgb is None or enh_rgb is None:
        return _empty_report()
    try:
        orig_w, orig_h = orig_rgb.size
        if orig_w < 8 or orig_h < 8:
            return _empty_report()
        orig = downsample_for_analysis(orig_rgb, max_side=1536)
        if orig.mode != "RGB":
            orig = orig.convert("RGB")
        w, h = orig.size
        enh = enh_rgb if enh_rgb.size == (w, h) else enh_rgb.resize((w, h), Image.Resampling.BILINEAR)
        if enh.mode != "RGB":
            enh = enh.convert("RGB")
    except Exception:
        return _empty_report()

    scale_x = float(orig_w) / float(max(1, w))
    scale_y = float(orig_h) / float(max(1, h))

    o = np.asarray(orig, dtype=np.float32)
    ink_o, grad_o = _ink_fields(o)
    chroma_o = o.max(axis=2) - o.min(axis=2)
    del o

    e = np.asarray(enh, dtype=np.float32)
    ink_e, grad_e = _ink_fields(e)
    chroma_e = e.max(axis=2) - e.min(axis=2)
    del e

    p98 = float(np.percentile(ink_o, 98)) if ink_o.size else 0.0

    thin = (ink_o >= max(18.0, 0.22 * p98)) & (grad_o >= max(10.0, 0.14 * p98))
    thin_count = int(thin.sum())
    lost_thin = thin & (ink_e < 0.40 * ink_o) & (grad_e < 0.45 * grad_o)
    thin_ratio = float(int(lost_thin.sum())) / max(1, thin_count)

    color = (chroma_o >= 28.0) & (ink_o >= 16.0)
    color_count = int(color.sum())
    lost_color = color & (chroma_e < 0.40 * chroma_o)
    color_ratio = float(int(lost_color.sum())) / max(1, color_count)

    rows = max(1, int(grid_rows))
    cols = max(1, int(grid_cols))
    ys = np.linspace(0, h, rows + 1).astype(int)
    xs = np.linspace(0, w, cols + 1).astype(int)
    flagged: list[dict[str, Any]] = []
    for r in range(rows):
        y0, y1 = int(ys[r]), int(ys[r + 1])
        if y1 <= y0:
            continue
        for c in range(cols):
            x0, x1 = int(xs[c]), int(xs[c + 1])
            if x1 <= x0:
                continue
            cell = (slice(y0, y1), slice(x0, x1))
            t_px = int(thin[cell].sum())
            c_px = int(color[cell].sum())
            t_loss = float(int(lost_thin[cell].sum())) / max(1, t_px)
            c_loss = float(int(lost_color[cell].sum())) / max(1, c_px)
            kind = None
            sev = 0.0
            if t_px >= 6 and t_loss >= 0.18:
                kind, sev = "thin_stroke_loss", t_loss
            if c_px >= 6 and c_loss >= 0.25 and c_loss >= sev:
                kind, sev = "color_loss", c_loss
            if kind is None:
                continue
            bbox = [
                int(round(x0 * scale_x)),
                int(round(y0 * scale_y)),
                int(round(x1 * scale_x)),
                int(round(y1 * scale_y)),
            ]
            flagged.append({"bbox": bbox, "kind": kind, "severity": round(float(sev), 4)})

    flagged.sort(key=lambda item: item["severity"], reverse=True)
    flagged = flagged[:_MAX_REGIONS]

    has_warning = bool(
        (thin_count >= 12 and thin_ratio >= 0.08)
        or (color_count >= 12 and color_ratio >= 0.12)
        or len(flagged) > 0
    )
    return {
        "has_warning": has_warning,
        "thin_stroke_loss_ratio": round(float(thin_ratio), 4),
        "color_loss_ratio": round(float(color_ratio), 4),
        "flagged_regions": flagged,
    }


_TIFF_SUFFIXES = {".tif", ".tiff"}
_COMPRESSION_CODES = {
    1: "raw",
    5: "tiff_lzw",
    7: "tiff_lzw",
    8: "tiff_adobe_deflate",
    32946: "tiff_deflate",
    32773: "packbits",
    3: "group3",
    4: "group4",
}
_COMPRESSION_NAMES = {
    "raw",
    "tiff_lzw",
    "tiff_adobe_deflate",
    "tiff_deflate",
    "packbits",
    "group3",
    "group4",
}


def _info(src_img: Image.Image) -> dict[str, Any]:
    info = getattr(src_img, "info", None)
    return info if isinstance(info, dict) else {}


def _read_dpi(src_img: Image.Image) -> tuple[float, float] | None:
    dpi = _info(src_img).get("dpi")
    if dpi is None:
        tags = getattr(src_img, "tag_v2", None)
        if tags is not None:
            try:
                dpi = (float(tags.get(282)), float(tags.get(283)))
            except Exception:
                dpi = None
    try:
        if isinstance(dpi, (tuple, list)) and len(dpi) >= 2:
            x, y = float(dpi[0]), float(dpi[1])
            if x > 0 and y > 0:
                return (x, y)
    except Exception:
        pass
    return None


def _read_icc(src_img: Image.Image) -> bytes | None:
    prof = _info(src_img).get("icc_profile")
    if isinstance(prof, (bytes, bytearray)) and len(prof) > 0:
        return bytes(prof)
    return None


def _read_compression(src_img: Image.Image, mode: str) -> str | None:
    code = _info(src_img).get("compression")
    if code is None:
        tags = getattr(src_img, "tag_v2", None)
        if tags is not None:
            try:
                code = tags.get(259)
            except Exception:
                code = None

    name: str | None = None
    if isinstance(code, str):
        key = code.lower()
        if key in _COMPRESSION_NAMES:
            name = key
    elif isinstance(code, (int, np.integer)) and not isinstance(code, bool):
        name = _COMPRESSION_CODES.get(int(code))

    if name in ("group3", "group4") and mode in ("RGB", "RGBA"):
        name = None
    return name


def extract_image_save_metadata(src_path: Path | None, src_img: Image.Image | None) -> dict[str, Any]:
    """Safely extract dpi, icc_profile, and TIFF compression parameters for saving."""
    meta: dict[str, Any] = {}
    if src_img is None:
        return meta

    dpi = _read_dpi(src_img)
    if dpi is not None:
        meta["dpi"] = dpi

    icc = _read_icc(src_img)
    if icc is not None:
        meta["icc_profile"] = icc

    is_tiff = getattr(src_img, "format", None) == "TIFF"
    if not is_tiff and isinstance(src_path, Path):
        is_tiff = src_path.suffix.lower() in _TIFF_SUFFIXES
    if is_tiff:
        name = _read_compression(src_img, str(getattr(src_img, "mode", "")))
        if name:
            meta["compression"] = name
    return meta
