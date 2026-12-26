"""Local neural inline typography & script detection via ONNX Runtime (Typolith-Style)."""

from __future__ import annotations

import atexit
import importlib.util
import json
import math
import os
import re
import threading
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from typolith.engines.geometry import snap_span_to_words
from typolith.engines.optical import PowerMode, resolve_onnx_threads, select_onnx_providers
from typolith.engines.preprocess import crop_masked_line
from typolith.engines.quantize import (
    build_ort_provider_specs,
    configure_ort_session_options,
    resolve_requested_device,
)
from typolith.ir.models import Page, TextLine

IMG_H = 48
WIDTH_MULTIPLE = 8
OUT_STRIDE = 4

STYLE_CLASSES: tuple[str, ...] = (
    "bold",
    "italic",
    "spaced",
    "rubric",
    "superscript",
)

SCRIPT_CLASSES: tuple[str, ...] = (
    "other",
    "cu",
    "ru",
    "el",
    "la",
)

SCRIPT_TO_TYPOLITH_KIND: dict[str, str] = {
    "cu": "cs",
    "el": "greek",
    "la": "latin",
}

_SESSION_CACHE_LOCK = threading.Lock()
_SESSION_CACHE: dict[tuple[Any, ...], tuple[Any, dict[str, Any]]] = {}

_STYLE_POOLS: dict[int, ThreadPoolExecutor] = {}
_STYLE_POOLS_LOCK = threading.Lock()


def _get_style_pool(max_workers: int) -> ThreadPoolExecutor:
    """Return a shared bounded ThreadPoolExecutor keyed by ``max_workers``."""
    workers = max(1, int(max_workers))
    with _STYLE_POOLS_LOCK:
        pool = _STYLE_POOLS.get(workers)
        if pool is None or getattr(pool, "_shutdown", False):
            pool = ThreadPoolExecutor(
                max_workers=workers, thread_name_prefix=f"typolith-style-{workers}"
            )
            _STYLE_POOLS[workers] = pool
        return pool


def _shutdown_style_pools() -> None:
    with _STYLE_POOLS_LOCK:
        pools = list(_STYLE_POOLS.values())
        _STYLE_POOLS.clear()
    for pool in pools:
        try:
            pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass


atexit.register(_shutdown_style_pools)


def clear_style_session_cache() -> None:
    """Clear cached ONNX Runtime sessions for Typolith-Style."""
    with _SESSION_CACHE_LOCK:
        _SESSION_CACHE.clear()


def _sigmoid(arr: np.ndarray) -> np.ndarray:
    clipped = np.clip(arr.astype(np.float32, copy=False), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _softmax(arr: np.ndarray, axis: int = 0) -> np.ndarray:
    shifted = arr.astype(np.float32, copy=False) - np.max(arr, axis=axis, keepdims=True)
    ex = np.exp(np.clip(shifted, -40.0, 40.0))
    return ex / np.maximum(np.sum(ex, axis=axis, keepdims=True), 1e-8)


def resolve_default_style_model_path(model_path: Path | None = None) -> Path | None:
    """Resolve typolith_style_v2.onnx or v1 from explicit argument, env, models/, or assets/models/."""
    if model_path is not None:
        cand = Path(model_path)
        return cand if cand.is_file() else None

    env_val = os.environ.get("TYPOLITH_STYLE_MODEL", "").strip()
    if env_val:
        env_p = Path(env_val)
        return env_p if env_p.is_file() else None

    models_dir = Path(__file__).resolve().parents[3] / "models"
    cwd_models_dir = Path.cwd() / "models"
    bundled_models_dir = Path(__file__).resolve().parent.parent / "assets" / "models"
    for cand in (
        cwd_models_dir / "typolith_style_v2.onnx",
        cwd_models_dir / "typolith_style_v1.onnx",
        models_dir / "typolith_style_v2.onnx",
        models_dir / "typolith_style_v1.onnx",
        bundled_models_dir / "typolith_style_v2.onnx",
        bundled_models_dir / "typolith_style_v1.onnx",
    ):
        if cand.is_file():
            return cand
    return None


def _load_style_meta(model_path: Path) -> dict[str, Any]:
    for cand in (
        model_path.with_suffix(".meta.json"),
        model_path.with_name(f"{model_path.stem}.meta.json"),
    ):
        if cand.is_file():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
    return {}


def _u8_percentile_linear(arr_u8: np.ndarray, q: float) -> float:
    """Compute exact linear-interpolated percentile over a uint8 array via histogram."""
    flat = arr_u8.ravel()
    n = int(flat.size)
    if n == 0:
        return 0.0
    if n == 1:
        return float(flat[0])
    counts = np.bincount(flat, minlength=256)
    cdf = np.cumsum(counts)
    pos = (q / 100.0) * float(n - 1)
    lo_rank = int(math.floor(pos))
    hi_rank = lo_rank + 1 if lo_rank + 1 < n else lo_rank
    frac = pos - float(lo_rank)
    lo_val = int(np.searchsorted(cdf, lo_rank, side="right"))
    if hi_rank == lo_rank or frac == 0.0:
        return float(lo_val)
    hi_val = int(np.searchsorted(cdf, hi_rank, side="right"))
    return float(lo_val) + frac * float(hi_val - lo_val)


def preprocess_line_strip(
    crop: Image.Image,
    *,
    target_height: int = IMG_H,
    width_multiple: int = WIDTH_MULTIPLE,
    norm_mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
    norm_std: tuple[float, float, float] = (0.5, 0.5, 0.5),
) -> tuple[np.ndarray, int, int, int, int]:
    """Resize a line crop proportionally to height=48, pad right to multiple of 8, and find ink span.

    Returns ``(tensor_nchw, new_w, padded_w, ink_left, ink_right)``.
    """
    rgb_img = crop if crop.mode == "RGB" else crop.convert("RGB")
    orig_w, orig_h = rgb_img.size
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError(f"Invalid line crop dimensions: {orig_w}x{orig_h}")

    scale = float(target_height) / float(orig_h)
    new_w = max(8, int(round(orig_w * scale)))
    resized = rgb_img.resize((new_w, target_height), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.uint8)

    bg_sample = arr[::2, ::2] if (arr.shape[0] * arr.shape[1] > 4096) else arr
    bg_r = _u8_percentile_linear(bg_sample[:, :, 0], 82.0)
    bg_g = _u8_percentile_linear(bg_sample[:, :, 1], 82.0)
    bg_b = _u8_percentile_linear(bg_sample[:, :, 2], 82.0)
    bg_u8 = (
        int(min(255, max(0, round(bg_r)))),
        int(min(255, max(0, round(bg_g)))),
        int(min(255, max(0, round(bg_b)))),
    )

    padded_w = max(32, ((new_w + width_multiple - 1) // width_multiple) * width_multiple)

    arr_f = arr.astype(np.float32)
    r_f = arr_f[:, :, 0]
    g_f = arr_f[:, :, 1]
    b_f = arr_f[:, :, 2]
    lum = np.float32(0.299) * r_f + np.float32(0.587) * g_f + np.float32(0.114) * b_f
    bg_lum = np.float32(0.299 * bg_r + 0.587 * bg_g + 0.114 * bg_b)
    red_ink = (r_f - np.maximum(g_f, b_f) > np.float32(28.0)) & (r_f > np.float32(90.0))
    dark_ink = lum < (bg_lum - np.float32(30.0))
    col_ink = np.any(red_ink | dark_ink, axis=0)
    ink_cols = np.flatnonzero(col_ink)
    if ink_cols.size >= 2:
        ink_left = int(ink_cols[0])
        ink_right = int(ink_cols[-1]) + 1
    else:
        ink_left = 0
        ink_right = new_w

    inv_255 = np.float32(1.0 / 255.0)
    tensor = np.empty((1, 3, target_height, padded_w), dtype=np.float32)
    for c in range(3):
        m_c = np.float32(norm_mean[c])
        s_c = np.float32(max(float(norm_std[c]), 1e-6))
        ch_out = tensor[0, c]
        ch_out[:, :new_w] = (arr_f[:, :, c] / np.float32(255.0) - m_c) / s_c
        if padded_w > new_w:
            ch_out[:, new_w:] = np.float32((float(bg_u8[c]) * float(inv_255) - float(m_c)) / float(s_c))
    return tensor, new_w, padded_w, ink_left, ink_right


def _extract_frame_runs(
    mask: np.ndarray,
    probs: np.ndarray,
    *,
    max_gap: int = 1,
    min_frames: int = 2,
) -> list[tuple[int, int, float]]:
    """Extract contiguous [t0, t1) frame intervals from boolean mask, bridging tiny gaps."""
    n = int(mask.shape[0])
    if n == 0 or not np.any(mask):
        return []
    padded = np.empty(n + 2, dtype=np.int8)
    padded[0] = 0
    padded[1 : n + 1] = mask.astype(np.int8)
    padded[n + 1] = 0
    diffs = np.diff(padded)
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)

    runs: list[tuple[int, int]] = [(int(s), int(e)) for s, e in zip(starts.tolist(), ends.tolist())]
    merged: list[tuple[int, int]] = [runs[0]]
    for s, e in runs[1:]:
        ps, pe = merged[-1]
        if s - pe <= max_gap:
            merged[-1] = (ps, e)
        else:
            merged.append((s, e))

    out: list[tuple[int, int, float]] = []
    for s, e in merged:
        if (e - s) < min_frames:
            continue
        active = probs[s:e]
        score = float(np.mean(active)) if active.size > 0 else 0.0
        out.append((s, e, score))
    return out


def _is_letter_char(ch: str) -> bool:
    return unicodedata.category(ch).startswith("L")


def _is_alnum_char(ch: str) -> bool:
    return unicodedata.category(ch)[:1] in ("L", "N")


def _letter_count(text: str) -> int:
    return sum(1 for ch in text if _is_letter_char(ch))


def _has_alnum_or_superscript(text: str) -> bool:
    return any(_is_alnum_char(ch) for ch in text)


def _has_greek_letter(text: str) -> bool:
    for ch in text:
        if not _is_letter_char(ch):
            continue
        code = ord(ch)
        if 0x0370 <= code <= 0x03FF or 0x1F00 <= code <= 0x1FFF:
            return True
    return False


def _has_latin_letter(text: str) -> bool:
    for ch in text:
        if not _is_letter_char(ch):
            continue
        code = ord(ch)
        if (
            0x0041 <= code <= 0x005A
            or 0x0061 <= code <= 0x007A
            or 0x00C0 <= code <= 0x024F
            or 0x1E00 <= code <= 0x1EFF
        ):
            return True
    return False


def _has_cyrillic_letter(text: str) -> bool:
    for ch in text:
        if not _is_letter_char(ch):
            continue
        code = ord(ch)
        if 0x0400 <= code <= 0x052F or 0x2DE0 <= code <= 0x2DFF or 0xA640 <= code <= 0xA69F:
            return True
    return False


_CS_SPECIFIC_CHARS = frozenset("ѧѦꙋꙊѡѠѿѾѹѸѯѮѱѰѕЅѻѺꙍꙌѥѤꙗꙖ")


def _has_cs_specific_char(text: str) -> bool:
    for ch in text:
        if ch in _CS_SPECIFIC_CHARS:
            return True
        code = ord(ch)
        if (
            0x0483 <= code <= 0x0489
            or 0x2DE0 <= code <= 0x2DFF
            or 0xA640 <= code <= 0xA69F
            or 0xFE2E <= code <= 0xFE2F
            or code in (0x030F, 0x0311)
        ):
            return True
    return False


_SUPERSCRIPT_FOOTNOTE_SYMBOLS = frozenset("*†‡§")


def _has_superscript_text_cue(text: str) -> bool:
    for ch in text:
        if ch.isascii() and ch.isdigit():
            return True
        if unicodedata.category(ch) in ("No", "Lm"):
            return True
        code = ord(ch)
        if 0x2DE0 <= code <= 0x2DFF or 0xA674 <= code <= 0xA67F:
            return True
        if ch in _SUPERSCRIPT_FOOTNOTE_SYMBOLS:
            return True
    return False


def _is_visually_elevated_span(
    crop: Image.Image,
    s_off: int,
    e_off: int,
    text: str,
    char_positions: list[float] | None,
    *,
    new_w: int,
    ink_left: int,
    ink_right: int,
) -> bool:
    """Verify dark ink for an ambiguous superscript span actually sits high above the baseline."""
    if crop.width < 2 or crop.height < 4 or not text.strip():
        return False

    nfc_len = len(text)
    if char_positions is not None and len(char_positions) == nfc_len and nfc_len > 0:
        p0 = float(char_positions[max(0, min(nfc_len - 1, s_off))])
        p1 = float(char_positions[max(0, min(nfc_len - 1, max(s_off, e_off - 1)))])
        x0 = max(0, int(round(min(p0, p1) * float(crop.width))) - 3)
        x1 = min(crop.width, int(round(max(p0, p1) * float(crop.width))) + 3)
    else:
        lstrip_len = len(text) - len(text.lstrip())
        rstrip_len = len(text.rstrip())
        trimmed_len = max(1, rstrip_len - lstrip_len)
        rel0 = max(0.0, min(1.0, float(s_off - lstrip_len) / float(trimmed_len)))
        rel1 = max(0.0, min(1.0, float(e_off - lstrip_len) / float(trimmed_len)))
        ink_span = float(max(1, ink_right - ink_left))
        denom_w = float(max(1, new_w))
        frac0 = (float(ink_left) + rel0 * ink_span) / denom_w
        frac1 = (float(ink_left) + rel1 * ink_span) / denom_w
        x0 = max(0, int(round(frac0 * float(crop.width))) - 3)
        x1 = min(crop.width, int(round(frac1 * float(crop.width))) + 3)

    if x1 - x0 < 6:
        mid = (x0 + x1) // 2
        x0 = max(0, mid - 3)
        x1 = min(crop.width, x0 + 6)
        x0 = max(0, x1 - 6)
    if x1 <= x0:
        return False

    full_gray = np.asarray(crop.convert("L"), dtype=np.float32)
    if full_gray.size < 4:
        return False
    bg = float(np.percentile(full_gray, 85.0))
    slice_arr = full_gray[:, x0:x1]
    ink = slice_arr < (bg - 30.0)
    total_ink = int(np.sum(ink))
    if total_ink < 4:
        return False

    h = int(slice_arr.shape[0])
    y_coords = np.nonzero(ink)[0]
    cy_ratio = float(np.mean(y_coords)) / float(max(1, h - 1))
    lower_frac = float(np.sum(ink[int(h * 0.65) :, :])) / float(total_ink)
    return cy_ratio < 0.44 and lower_frac < 0.15


_snap_span_to_words = snap_span_to_words


def _estimate_stroke_width(crop: Image.Image) -> float:
    """Estimate average dark-ink stroke thickness in pixels for a line or span crop."""
    if crop.width < 2 or crop.height < 2:
        return 0.0
    arr = np.asarray(crop.convert("L"), dtype=np.float32)
    if arr.size < 4:
        return 0.0
    bg = float(np.percentile(arr, 85.0))
    ink = arr < (bg - 35.0)
    area = int(np.sum(ink))
    if area < 4:
        return 0.0
    ink_i = ink.astype(np.int8)
    h_trans = int(np.sum(np.abs(np.diff(ink_i, axis=1))))
    v_trans = int(np.sum(np.abs(np.diff(ink_i, axis=0))))
    denom = float(h_trans + v_trans)
    if denom <= 0.0:
        return 0.0
    return float((2.0 * float(area)) / denom)


def _decode_runs_to_char_spans(
    runs: list[tuple[int, int, float]],
    text: str,
    *,
    t_out: int,
    new_w: int,
    padded_w: int,
    out_stride: int,
    ink_left: int,
    ink_right: int,
    char_positions: list[float] | None = None,
) -> list[tuple[int, int, float]]:
    """Map frame runs [t0, t1) to trimmed NFC character intervals [(offset, end, score)]."""
    if not runs or not text.strip():
        return []

    lstrip_len = len(text) - len(text.lstrip())
    rstrip_len = len(text.rstrip())
    trimmed_len = max(1, rstrip_len - lstrip_len)
    ink_span = float(max(1, ink_right - ink_left))
    expected_t = max(1, padded_w // max(1, out_stride))
    use_pixel_grid = t_out == expected_t
    use_char_pos = char_positions is not None and len(char_positions) == len(text)

    char_intervals: list[tuple[int, int, float]] = []
    for t0, t1, score in runs:
        if use_char_pos and char_positions is not None:
            if use_pixel_grid:
                frac0 = max(0.0, min(1.0, float(t0 * out_stride) / float(max(1, new_w))))
                frac1 = max(0.0, min(1.0, float(min(new_w, t1 * out_stride)) / float(max(1, new_w))))
            else:
                frac0 = max(0.0, min(1.0, float(t0) / float(max(1, t_out))))
                frac1 = max(0.0, min(1.0, float(t1) / float(max(1, t_out))))

            tol = min(0.03, 0.45 / float(max(1, trimmed_len)))
            hit_idx = [
                i
                for i in range(lstrip_len, rstrip_len)
                if (frac0 - tol) <= float(char_positions[i]) <= (frac1 + tol)
            ]
            if hit_idx:
                c0 = hit_idx[0]
                c1 = hit_idx[-1] + 1
            else:
                mid = 0.5 * (frac0 + frac1)
                non_space = [i for i in range(lstrip_len, rstrip_len) if not text[i].isspace()]
                if not non_space:
                    continue
                nearest = min(non_space, key=lambda idx: abs(float(char_positions[idx]) - mid))
                if abs(float(char_positions[nearest]) - mid) > 0.08:
                    continue
                c0, c1 = nearest, nearest + 1
        else:
            if use_pixel_grid:
                x0 = float(t0 * out_stride)
                x1 = float(min(new_w, t1 * out_stride))
                frac0 = max(0.0, min(1.0, (x0 - float(ink_left)) / ink_span))
                frac1 = max(0.0, min(1.0, (x1 - float(ink_left)) / ink_span))
            else:
                frac0 = max(0.0, min(1.0, float(t0) / float(max(1, t_out))))
                frac1 = max(0.0, min(1.0, float(t1) / float(max(1, t_out))))

            c0 = lstrip_len + int(round(frac0 * trimmed_len))
            c1 = lstrip_len + int(round(frac1 * trimmed_len))
            c0 = max(lstrip_len, min(rstrip_len - 1, c0))
            c1 = max(c0 + 1, min(rstrip_len, c1))

        while c0 < c1 and text[c0].isspace():
            c0 += 1
        while c1 > c0 and text[c1 - 1].isspace():
            c1 -= 1
        if c1 > c0:
            char_intervals.append((c0, c1, score))

    if not char_intervals:
        return []

    char_intervals.sort(key=lambda it: (it[0], it[1]))
    merged: list[tuple[int, int, float]] = [char_intervals[0]]
    for s_off, e_off, score in char_intervals[1:]:
        ps, pe, pscore = merged[-1]
        if s_off <= pe:
            merged[-1] = (ps, max(pe, e_off), max(pscore, score))
        else:
            gap = text[pe:s_off]
            if len(gap) <= 2 and not any(_is_letter_char(c) for c in gap):
                merged[-1] = (ps, e_off, max(pscore, score))
            else:
                merged.append((s_off, e_off, score))
    return merged


def decode_frame_predictions(
    style_logits: np.ndarray,
    script_logits: np.ndarray,
    line: TextLine,
    *,
    new_w: int,
    padded_w: int,
    ink_left: int,
    ink_right: int,
    out_stride: int = OUT_STRIDE,
    style_classes: tuple[str, ...] = STYLE_CLASSES,
    script_classes: tuple[str, ...] = SCRIPT_CLASSES,
    style_threshold: float = 0.50,
    script_threshold: float = 0.55,
    min_frames: int = 2,
    script_profile: str | None = None,
) -> list[dict[str, Any]]:
    """Decode (5, T) style_logits and (5, T) script_logits into detect_page_styles() suggestion dicts."""
    text = unicodedata.normalize("NFC", line.text)
    if not text.strip():
        return []

    t_out = int(style_logits.shape[1]) if style_logits.ndim == 2 else 0
    if t_out <= 0:
        return []

    valid_t = min(t_out, max(1, int(math.ceil(new_w / float(max(1, out_stride)))))) if t_out == (padded_w // max(1, out_stride)) else t_out
    eff_min_frames = 1 if valid_t <= 8 else max(1, int(min_frames))

    st_probs = _sigmoid(style_logits[:, :valid_t])
    sc_probs = _softmax(script_logits[:, :valid_t], axis=0)

    style_thr_map: dict[str, float] = {
        "bold": max(style_threshold, 0.72),
        "italic": max(style_threshold, 0.65),
        "spaced": max(style_threshold, 0.72),
        "rubric": max(style_threshold, 0.60),
        "superscript": max(style_threshold, 0.75),
    }

    suggestions: list[dict[str, Any]] = []

    for c_idx, kind in enumerate(style_classes):
        if c_idx >= st_probs.shape[0]:
            break
        probs = st_probs[c_idx]
        thr = style_thr_map.get(kind, style_threshold)
        if kind == "bold":
            min_f = max(eff_min_frames, 4) if valid_t > 12 else eff_min_frames
        elif kind == "italic":
            min_f = max(eff_min_frames, 3) if valid_t > 12 else eff_min_frames
        elif kind == "spaced":
            min_f = max(eff_min_frames, 5) if valid_t > 16 else eff_min_frames
        else:
            min_f = eff_min_frames

        runs = _extract_frame_runs(probs >= thr, probs, max_gap=1, min_frames=min_f)
        spans = _decode_runs_to_char_spans(
            runs,
            text,
            t_out=t_out,
            new_w=new_w,
            padded_w=padded_w,
            out_stride=out_stride,
            ink_left=ink_left,
            ink_right=ink_right,
            char_positions=line.char_positions,
        )
        for s_off, e_off, score in spans:
            if kind in ("bold", "italic", "spaced"):
                snapped = _snap_span_to_words(text, s_off, e_off)
                if snapped is not None:
                    s_off, e_off = snapped
            snippet = text[s_off:e_off]
            if not snippet.strip():
                continue
            if kind == "bold" and _letter_count(snippet) < 2:
                continue
            if kind == "italic" and (len(snippet.strip()) < 2 or _letter_count(snippet) < 1):
                continue
            if kind == "spaced" and _letter_count(snippet) < 3:
                continue
            if kind in ("rubric", "superscript") and not _has_alnum_or_superscript(snippet):
                continue
            if kind == "superscript" and not _has_superscript_text_cue(snippet):
                if (
                    s_off > 0
                    and _is_letter_char(text[s_off - 1])
                    and e_off < len(text)
                    and _is_letter_char(text[e_off])
                ):
                    continue

            suggestions.append(
                {
                    "line_id": line.id,
                    "offset": s_off,
                    "length": e_off - s_off,
                    "kind": kind,
                    "snippet": snippet,
                    "method": "neural_style",
                    "score": round(score, 3),
                }
            )

    sc_pred = np.argmax(sc_probs, axis=0)
    sc_max = np.max(sc_probs, axis=0)
    for k_idx, sc_name in enumerate(script_classes):
        mapped_kind = SCRIPT_TO_TYPOLITH_KIND.get(sc_name)
        if mapped_kind is None or k_idx >= sc_probs.shape[0]:
            continue
        if mapped_kind == "cs" and script_profile in {"cu-synodal", "cu-prenikon", "belarusian-hist"}:
            continue

        if mapped_kind == "cs":
            thr = max(script_threshold, 0.92 if valid_t > 16 else 0.80)
            min_f = max(eff_min_frames, 6) if valid_t > 16 else eff_min_frames
        else:
            thr = script_threshold
            min_f = eff_min_frames

        mask = (sc_pred == k_idx) & (sc_max >= thr)
        runs = _extract_frame_runs(mask, sc_probs[k_idx], max_gap=1, min_frames=min_f)
        spans = _decode_runs_to_char_spans(
            runs,
            text,
            t_out=t_out,
            new_w=new_w,
            padded_w=padded_w,
            out_stride=out_stride,
            ink_left=ink_left,
            ink_right=ink_right,
            char_positions=line.char_positions,
        )
        for s_off, e_off, score in spans:
            if mapped_kind == "cs":
                snapped = _snap_span_to_words(text, s_off, e_off, require_match=True)
                if snapped is None:
                    continue
                s_off, e_off = snapped
            snippet = text[s_off:e_off]
            if not snippet.strip():
                continue
            if mapped_kind == "greek" and not _has_greek_letter(snippet):
                continue
            if mapped_kind == "latin" and not _has_latin_letter(snippet):
                continue
            if mapped_kind == "cs" and (
                not _has_cyrillic_letter(snippet)
                or not _has_cs_specific_char(snippet)
            ):
                continue

            suggestions.append(
                {
                    "line_id": line.id,
                    "offset": s_off,
                    "length": e_off - s_off,
                    "kind": mapped_kind,
                    "snippet": snippet,
                    "method": "neural_style",
                    "score": round(score, 3),
                }
            )

    # Deduplicate overlapping spans of the same kind within a line
    deduped: list[dict[str, Any]] = []
    suggestions.sort(key=lambda item: (str(item["kind"]), int(item["offset"]), -int(item["length"])))
    for item in suggestions:
        s0 = int(item["offset"])
        s1 = s0 + int(item["length"])
        merged = False
        for prev in deduped:
            if prev["kind"] != item["kind"] or prev["line_id"] != item["line_id"]:
                continue
            p0 = int(prev["offset"])
            p1 = p0 + int(prev["length"])
            if s0 <= p1 and s1 >= p0:
                u0 = min(p0, s0)
                u1 = max(p1, s1)
                prev["offset"] = u0
                prev["length"] = u1 - u0
                prev["snippet"] = text[u0:u1]
                prev["score"] = max(float(prev["score"]), float(item["score"]))
                merged = True
                break
        if not merged:
            deduped.append(item)

    # Trim wider italic spans where an upright bold headword sits at the overlapping prefix
    italic_idx = style_classes.index("italic") if "italic" in style_classes and style_classes.index("italic") < st_probs.shape[0] else None
    bold_items = [it for it in deduped if it["kind"] == "bold"]
    if bold_items:
        trimmed_deduped: list[dict[str, Any]] = []
        trimmed_len = max(1, len(text.strip()))
        for item in deduped:
            if item["kind"] != "italic":
                trimmed_deduped.append(item)
                continue
            i0 = int(item["offset"])
            i1 = i0 + int(item["length"])
            for b_it in bold_items:
                b0 = int(b_it["offset"])
                b1 = b0 + int(b_it["length"])
                if max(i0, b0) >= min(i1, b1):
                    continue
                ov_len = min(i1, b1) - max(i0, b0)
                if b0 <= i0 + 1 and b1 < i1 and (ov_len < 0.60 * max(1, i1 - i0) or b0 == 0):
                    mean_it = 0.0
                    if italic_idx is not None and valid_t > 0:
                        f0 = max(0, min(valid_t - 1, int(round((b0 / float(trimmed_len)) * valid_t))))
                        f1 = max(f0 + 1, min(valid_t, int(round((b1 / float(trimmed_len)) * valid_t))))
                        mean_it = float(np.mean(st_probs[italic_idx, f0:f1]))
                    if mean_it < 0.85:
                        i0 = max(i0, b1)
                        while i0 < i1 and (text[i0].isspace() or unicodedata.category(text[i0]).startswith("P")):
                            i0 += 1
            if i1 > i0 and len(text[i0:i1].strip()) >= 2 and _letter_count(text[i0:i1]) >= 1:
                item["offset"] = i0
                item["length"] = i1 - i0
                item["snippet"] = text[i0:i1]
                trimmed_deduped.append(item)
        deduped = trimmed_deduped

    deduped.sort(key=lambda item: (int(item["offset"]), str(item["kind"])))
    return deduped


def classify_script_logits(
    script_logits: np.ndarray,
    *,
    new_w: int,
    padded_w: int,
    out_stride: int = OUT_STRIDE,
    script_classes: tuple[str, ...] = SCRIPT_CLASSES,
) -> dict[str, Any]:
    """Summarize frame-level script logits into a pre-OCR line script classification."""
    if script_logits.ndim != 2:
        return {"script": "other", "confidence": 0.0, "probs": {}, "active_frames": 0}
    t_out = int(script_logits.shape[1])
    if t_out <= 0:
        return {"script": "other", "confidence": 0.0, "probs": {}, "active_frames": 0}

    expected_t = padded_w // max(1, out_stride)
    valid_t = min(t_out, max(1, int(math.ceil(new_w / float(max(1, out_stride)))))) if t_out == expected_t else t_out
    sc_probs = _softmax(script_logits[:, :valid_t], axis=0)

    other_idx = script_classes.index("other") if "other" in script_classes and script_classes.index("other") < sc_probs.shape[0] else None
    if other_idx is not None:
        active_mask = sc_probs[other_idx] < 0.70
        if int(np.sum(active_mask)) < 2:
            active_mask = np.ones(valid_t, dtype=bool)
    else:
        active_mask = np.ones(valid_t, dtype=bool)

    active_count = int(np.sum(active_mask))
    probs_map: dict[str, float] = {}
    for k_idx, sc_name in enumerate(script_classes):
        if k_idx >= sc_probs.shape[0] or sc_name == "other":
            continue
        probs_map[sc_name] = round(float(np.mean(sc_probs[k_idx, active_mask])), 4)

    non_other_mass = 1.0 - float(np.mean(sc_probs[other_idx, active_mask])) if other_idx is not None else 1.0
    if non_other_mass < 0.25 or not probs_map:
        return {"script": "other", "confidence": 0.0, "probs": probs_map, "active_frames": active_count}

    best_cls = max(probs_map, key=lambda k: probs_map[k])
    best_prob = float(probs_map[best_cls])
    return {
        "script": best_cls,
        "confidence": round(best_prob, 4),
        "probs": probs_map,
        "active_frames": active_count,
    }


class OnnxStyleEngine:
    """Standalone ONNX Runtime engine for line-level inline style and script detection."""

    name = "onnx-style"

    def __init__(
        self,
        model_path: Path | None = None,
        *,
        power_mode: PowerMode = "normal",
        style_threshold: float = 0.50,
        script_threshold: float = 0.55,
        min_frames: int = 2,
        allow_missing: bool = True,
        device: str = "auto",
    ) -> None:
        self.power_mode: PowerMode = power_mode
        self.requested_device = resolve_requested_device(device)
        self.style_threshold = float(style_threshold)
        self.script_threshold = float(script_threshold)
        self.min_frames = int(min_frames)
        self.session: Any = None
        self.meta: dict[str, Any] = {}
        self.model_path: Path | None = None
        self.input_name = "strip"
        self.output_names: list[str] = ["style_logits", "script_logits"]
        self.target_height = IMG_H
        self.width_multiple = WIDTH_MULTIPLE
        self.out_stride = OUT_STRIDE
        self.style_classes = STYLE_CLASSES
        self.script_classes = SCRIPT_CLASSES
        self.norm_mean = (0.5, 0.5, 0.5)
        self.norm_std = (0.5, 0.5, 0.5)
        self.providers: list[str] = []
        self._has_gpu_ep = False
        self._dynamic_batch = False
        self._batch_rejected = False

        if importlib.util.find_spec("onnxruntime") is None:
            if not allow_missing:
                raise RuntimeError("onnxruntime is not installed.")
            return

        resolved = resolve_default_style_model_path(model_path)
        if resolved is None or not resolved.is_file():
            if not allow_missing:
                raise FileNotFoundError(
                    "Typolith-Style ONNX model not found (expected typolith_style_v1.onnx or TYPOLITH_STYLE_MODEL)."
                )
            return

        self.model_path = resolved.resolve()
        st = self.model_path.stat()
        cache_key = (
            str(self.model_path),
            st.st_mtime_ns,
            st.st_size,
            power_mode,
            self.requested_device,
        )
        with _SESSION_CACHE_LOCK:
            cached = _SESSION_CACHE.get(cache_key)
        if cached is not None:
            self.session, self.meta = cached
            if hasattr(self.session, "get_providers"):
                providers = list(self.session.get_providers())
            else:
                import onnxruntime as ort

                providers = select_onnx_providers(
                    ort.get_available_providers(), device=self.requested_device
                )
        else:
            import onnxruntime as ort

            intra_threads, inter_threads = resolve_onnx_threads(power_mode)
            sess_options = ort.SessionOptions()
            providers = select_onnx_providers(
                ort.get_available_providers(), device=self.requested_device
            )
            configure_ort_session_options(sess_options, providers, intra_threads, inter_threads)
            created_session = ort.InferenceSession(
                str(self.model_path),
                sess_options=sess_options,
                providers=build_ort_provider_specs(providers, device=self.requested_device, tune_cuda=True),
            )
            created_meta = _load_style_meta(self.model_path)
            with _SESSION_CACHE_LOCK:
                existing = _SESSION_CACHE.get(cache_key)
                if existing is not None:
                    self.session, self.meta = existing
                    if hasattr(self.session, "get_providers"):
                        providers = list(self.session.get_providers())
                else:
                    _SESSION_CACHE[cache_key] = (created_session, created_meta)
                    self.session, self.meta = created_session, created_meta

        self.providers = list(providers)
        self._has_gpu_ep = any(
            p in self.providers for p in ("CUDAExecutionProvider", "DmlExecutionProvider")
        )
        inp_info = self.session.get_inputs()[0]
        self.input_name = inp_info.name
        self.output_names = [o.name for o in self.session.get_outputs()]
        inp_shape = list(getattr(inp_info, "shape", None) or [])
        self._dynamic_batch = bool(inp_shape) and (
            inp_shape[0] is None or isinstance(inp_shape[0], str)
        )
        self.target_height = int(self.meta.get("input_height", IMG_H))
        self.width_multiple = int(self.meta.get("width_multiple", WIDTH_MULTIPLE))
        self.out_stride = int(self.meta.get("out_stride", OUT_STRIDE))
        if isinstance(self.meta.get("style_classes"), list) and len(self.meta["style_classes"]) > 0:
            self.style_classes = tuple(str(x) for x in self.meta["style_classes"])
        if isinstance(self.meta.get("script_classes"), list) and len(self.meta["script_classes"]) > 0:
            self.script_classes = tuple(str(x) for x in self.meta["script_classes"])
        if isinstance(self.meta.get("norm_mean"), list) and len(self.meta["norm_mean"]) == 3:
            self.norm_mean = tuple(float(v) for v in self.meta["norm_mean"])  # type: ignore[assignment]
        if isinstance(self.meta.get("norm_std"), list) and len(self.meta["norm_std"]) == 3:
            self.norm_std = tuple(float(v) for v in self.meta["norm_std"])  # type: ignore[assignment]

    @property
    def available(self) -> bool:
        return self.session is not None

    @classmethod
    def is_available(cls, model_path: Path | None = None) -> bool:
        if importlib.util.find_spec("onnxruntime") is None:
            return False
        resolved = resolve_default_style_model_path(model_path)
        return resolved is not None and resolved.is_file()

    def _resolve_batch_size(self) -> int:
        raw = os.environ.get("TYPOLITH_ONNX_BATCH_SIZE", "").strip()
        if raw:
            try:
                return max(1, min(64, int(raw)))
            except ValueError:
                pass
        if "CUDAExecutionProvider" in self.providers:
            return 24
        if "DmlExecutionProvider" in self.providers:
            return 8
        return 1

    def _run_strip_single(self, tensor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raw_outputs = self.session.run(self.output_names, {self.input_name: tensor})
        return (
            np.asarray(raw_outputs[0][0], dtype=np.float32),
            np.asarray(raw_outputs[1][0], dtype=np.float32),
        )

    def _run_strip_chunk(
        self,
        items: list[tuple[np.ndarray, int, int, int, int]],
        idxs: list[int],
        results: list[tuple[np.ndarray, np.ndarray] | None],
    ) -> None:
        if len(idxs) == 1 or self._batch_rejected:
            for i in idxs:
                results[i] = self._run_strip_single(items[i][0])
            return

        chunk_tensors = [items[i][0] for i in idxs]
        orig_ws = [int(t.shape[3]) for t in chunk_tensors]
        max_w = max(orig_ws)
        c_dim = int(chunk_tensors[0].shape[1])
        h_dim = int(chunk_tensors[0].shape[2])
        batch_arr = np.empty((len(chunk_tensors), c_dim, h_dim, max_w), dtype=np.float32)
        for k, (ten, ow) in enumerate(zip(chunk_tensors, orig_ws)):
            batch_arr[k, :, :, :ow] = ten[0]
            if ow < max_w:
                batch_arr[k, :, :, ow:] = ten[0, :, :, -1:]

        try:
            raw_outputs = self.session.run(self.output_names, {self.input_name: batch_arr})
            if len(raw_outputs) < 2:
                raise ValueError("unexpected batched output count")
            st_batch = np.asarray(raw_outputs[0], dtype=np.float32)
            sc_batch = np.asarray(raw_outputs[1], dtype=np.float32)
            if (
                st_batch.ndim != 3
                or sc_batch.ndim != 3
                or st_batch.shape[0] != len(chunk_tensors)
                or sc_batch.shape[0] != len(chunk_tensors)
                or st_batch.shape[2] != sc_batch.shape[2]
            ):
                raise ValueError("unexpected batched output shape")
        except ValueError:
            self._batch_rejected = True
            for i in idxs:
                results[i] = self._run_strip_single(items[i][0])
            return
        except Exception:
            if len(idxs) <= 2:
                self._batch_rejected = True
                for i in idxs:
                    results[i] = self._run_strip_single(items[i][0])
                return
            mid = len(idxs) // 2
            self._run_strip_chunk(items, idxs[:mid], results)
            self._run_strip_chunk(items, idxs[mid:], results)
            return

        out_t = int(st_batch.shape[2])
        for k, i in enumerate(idxs):
            ow = orig_ws[k]
            orig_t = max(1, min(out_t, int(round(ow * out_t / max_w)))) if ow < max_w else out_t
            results[i] = (st_batch[k, :, :orig_t], sc_batch[k, :, :orig_t])

    def _run_strip_batch(
        self,
        items: list[tuple[np.ndarray, int, int, int, int]],
        batch_size: int = 8,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Run width-sorted micro-batches on a dynamic-batch session; falls back to single strips."""
        if not items:
            return []
        bs = max(1, int(batch_size))
        if bs <= 1 or not self._dynamic_batch or self._batch_rejected or len(items) <= 1:
            return [self._run_strip_single(it[0]) for it in items]

        order = sorted(range(len(items)), key=lambda i: (-int(items[i][0].shape[3]), i))
        results: list[tuple[np.ndarray, np.ndarray] | None] = [None] * len(items)
        for start in range(0, len(order), bs):
            self._run_strip_chunk(items, order[start : start + bs], results)

        return [r for r in results if r is not None]

    def _decode_and_filter_line(
        self,
        line: TextLine,
        crop: Image.Image,
        style_logits: np.ndarray,
        script_logits: np.ndarray,
        *,
        new_w: int,
        padded_w: int,
        ink_left: int,
        ink_right: int,
        script_profile: str | None = None,
    ) -> list[dict[str, Any]]:
        suggestions = decode_frame_predictions(
            style_logits,
            script_logits,
            line,
            new_w=new_w,
            padded_w=padded_w,
            ink_left=ink_left,
            ink_right=ink_right,
            out_stride=self.out_stride,
            style_classes=self.style_classes,
            script_classes=self.script_classes,
            style_threshold=self.style_threshold,
            script_threshold=self.script_threshold,
            min_frames=self.min_frames,
            script_profile=script_profile,
        )
        text = unicodedata.normalize("NFC", line.text)
        filtered: list[dict[str, Any]] = []
        for item in suggestions:
            if item.get("kind") == "superscript":
                snippet = str(item.get("snippet", ""))
                if not _has_superscript_text_cue(snippet):
                    s0 = int(item.get("offset", 0))
                    s1 = s0 + int(item.get("length", 0))
                    if not _is_visually_elevated_span(
                        crop,
                        s0,
                        s1,
                        text,
                        line.char_positions,
                        new_w=new_w,
                        ink_left=ink_left,
                        ink_right=ink_right,
                    ):
                        continue
            filtered.append(item)
        return filtered

    def predict_line(
        self,
        line: TextLine,
        crop: Image.Image,
        *,
        script_profile: str | None = None,
    ) -> list[dict[str, Any]]:
        """Run neural style & script prediction on a cropped RGB line image."""
        if self.session is None or not line.text.strip():
            return []

        tensor, new_w, padded_w, ink_left, ink_right = preprocess_line_strip(
            crop,
            target_height=self.target_height,
            width_multiple=self.width_multiple,
            norm_mean=self.norm_mean,
            norm_std=self.norm_std,
        )
        style_logits, script_logits = self._run_strip_single(tensor)
        return self._decode_and_filter_line(
            line,
            crop,
            style_logits,
            script_logits,
            new_w=new_w,
            padded_w=padded_w,
            ink_left=ink_left,
            ink_right=ink_right,
            script_profile=script_profile,
        )

    def classify_line_script(self, crop: Image.Image) -> dict[str, Any]:
        """Classify the dominant script of a line strip pre-OCR without requiring text."""
        if self.session is None:
            return {"script": "other", "confidence": 0.0, "probs": {}, "active_frames": 0}
        tensor, new_w, padded_w, _, _ = preprocess_line_strip(
            crop,
            target_height=self.target_height,
            width_multiple=self.width_multiple,
            norm_mean=self.norm_mean,
            norm_std=self.norm_std,
        )
        _, script_logits = self._run_strip_single(tensor)
        return classify_script_logits(
            script_logits,
            new_w=new_w,
            padded_w=padded_w,
            out_stride=self.out_stride,
            script_classes=self.script_classes,
        )

    def classify_page_scripts(
        self,
        lines: list[TextLine],
        page_image: Image.Image | Path,
    ) -> dict[str, dict[str, Any]]:
        """Classify dominant scripts across unverified page lines pre-OCR."""
        if self.session is None:
            return {}
        if isinstance(page_image, (str, Path)):
            img_path = Path(page_image)
            if not img_path.is_file():
                return {}
            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
                rgb.load()
        else:
            rgb = page_image if page_image.mode == "RGB" else page_image.convert("RGB")

        pending: list[tuple[TextLine, Image.Image]] = []
        for ln in lines:
            if ln.status == "verified" or not (ln.polygon or ln.baseline):
                continue
            pending.append((ln, crop_masked_line(rgb, ln, pad_x=4)))
        if not pending:
            return {}

        out: dict[str, dict[str, Any]] = {}
        if self._has_gpu_ep and self._dynamic_batch:
            prep = [
                preprocess_line_strip(
                    crop,
                    target_height=self.target_height,
                    width_multiple=self.width_multiple,
                    norm_mean=self.norm_mean,
                    norm_std=self.norm_std,
                )
                for _, crop in pending
            ]
            batch_out = self._run_strip_batch(prep, batch_size=self._resolve_batch_size())
            for (ln, _), (_, new_w, padded_w, _, _), (_, script_logits) in zip(pending, prep, batch_out):
                out[ln.id] = classify_script_logits(
                    script_logits,
                    new_w=new_w,
                    padded_w=padded_w,
                    out_stride=self.out_stride,
                    script_classes=self.script_classes,
                )
            return out

        if len(pending) >= 4 and self.power_mode != "quiet":
            max_workers = min(6, os.cpu_count() or 2, len(pending))
            if max_workers > 1:
                executor = _get_style_pool(max_workers)
                results = list(executor.map(lambda item: self.classify_line_script(item[1]), pending))
                for (ln, _), res in zip(pending, results):
                    out[ln.id] = res
                return out

        for ln, crop in pending:
            out[ln.id] = self.classify_line_script(crop)
        return out

    def predict_page(
        self,
        page: Page,
        page_image: Image.Image | Path,
        *,
        script_profile: str | None = None,
    ) -> list[dict[str, Any]]:
        """Detect inline styles and script switches across all geometric lines on a page."""
        if self.session is None:
            return []

        if isinstance(page_image, (str, Path)):
            img_path = Path(page_image)
            if not img_path.is_file():
                return []
            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
                rgb.load()
        else:
            rgb = page_image if page_image.mode == "RGB" else page_image.convert("RGB")

        line_crops: list[tuple[TextLine, Image.Image, float]] = []
        for reg in sorted(page.regions, key=lambda r: r.reading_order):
            for ln in sorted(reg.lines, key=lambda item: item.reading_order):
                if not ln.text.strip() or not (ln.polygon or ln.baseline):
                    continue
                crop = crop_masked_line(rgb, ln, pad_x=4)
                line_crops.append((ln, crop, _estimate_stroke_width(crop)))

        if not line_crops:
            return []

        valid_strokes = sorted(sw for _, _, sw in line_crops if sw > 0.0)
        page_med_stroke = valid_strokes[len(valid_strokes) // 2] if len(valid_strokes) >= 3 else 0.0

        if self._has_gpu_ep and self._dynamic_batch:
            prep = [
                preprocess_line_strip(
                    crop,
                    target_height=self.target_height,
                    width_multiple=self.width_multiple,
                    norm_mean=self.norm_mean,
                    norm_std=self.norm_std,
                )
                for _, crop, _ in line_crops
            ]
            batch_out = self._run_strip_batch(prep, batch_size=self._resolve_batch_size())
            per_line_sugs = [
                self._decode_and_filter_line(
                    ln,
                    crop,
                    st_logits,
                    sc_logits,
                    new_w=new_w,
                    padded_w=padded_w,
                    ink_left=ink_left,
                    ink_right=ink_right,
                    script_profile=script_profile,
                )
                for (ln, crop, _), (_, new_w, padded_w, ink_left, ink_right), (st_logits, sc_logits) in zip(
                    line_crops, prep, batch_out
                )
            ]
        elif len(line_crops) >= 4 and self.power_mode != "quiet":
            max_workers = min(6, os.cpu_count() or 2, len(line_crops))
            if max_workers > 1:
                per_line_sugs = list(
                    _get_style_pool(max_workers).map(
                        lambda item: self.predict_line(item[0], item[1], script_profile=script_profile),
                        line_crops,
                    )
                )
            else:
                per_line_sugs = [
                    self.predict_line(ln, crop, script_profile=script_profile) for ln, crop, _ in line_crops
                ]
        else:
            per_line_sugs = [
                self.predict_line(ln, crop, script_profile=script_profile) for ln, crop, _ in line_crops
            ]

        suggestions: list[dict[str, Any]] = []
        for (ln, crop, line_sw), line_sugs in zip(line_crops, per_line_sugs):
            if page_med_stroke <= 0.0:
                suggestions.extend(line_sugs)
                continue

            nfc_len = max(1, len(unicodedata.normalize("NFC", ln.text)))
            has_pos = ln.char_positions is not None and len(ln.char_positions) == nfc_len
            for item in line_sugs:
                if item.get("kind") == "bold":
                    s0 = int(item.get("offset", 0))
                    ln_chars = int(item.get("length", 1))
                    if has_pos and ln.char_positions is not None:
                        p0 = float(ln.char_positions[max(0, min(nfc_len - 1, s0))])
                        p1 = float(ln.char_positions[max(0, min(nfc_len - 1, s0 + ln_chars - 1))])
                        x0 = max(0, int(round(min(p0, p1) * float(crop.width))) - 6)
                        x1 = min(crop.width, int(round(max(p0, p1) * float(crop.width))) + 6)
                    else:
                        x0 = max(0, int(round((float(s0) / float(nfc_len)) * float(crop.width))) - 4)
                        x1 = min(crop.width, int(round((float(s0 + ln_chars) / float(nfc_len)) * float(crop.width))) + 4)
                    if x1 - x0 < 8:
                        mid = (x0 + x1) // 2
                        x0 = max(0, mid - 4)
                        x1 = min(crop.width, x0 + 8)
                    sub_crop = crop.crop((x0, 0, x1, crop.height))
                    span_sw = _estimate_stroke_width(sub_crop)
                    eff_sw = span_sw if span_sw > 0.0 else line_sw
                    if script_profile == "cu-synodal":
                        if eff_sw < page_med_stroke * 1.22:
                            continue
                    elif eff_sw < page_med_stroke * 1.12 and float(item.get("score", 0.0)) < 0.94:
                        continue
                suggestions.append(item)
        return suggestions


def detect_line_styles_onnx(
    line: TextLine,
    crop: Image.Image,
    *,
    model_path: Path | None = None,
    style_threshold: float = 0.50,
    script_threshold: float = 0.55,
    script_profile: str | None = None,
    device: str = "auto",
) -> list[dict[str, Any]]:
    """Detect inline styles/scripts for a single line, returning [] if the ONNX model is missing."""
    engine = OnnxStyleEngine(
        model_path=model_path,
        style_threshold=style_threshold,
        script_threshold=script_threshold,
        allow_missing=True,
        device=device,
    )
    return engine.predict_line(line, crop, script_profile=script_profile)


def detect_page_styles_onnx(
    page: Page,
    page_image: Image.Image | Path,
    *,
    model_path: Path | None = None,
    style_threshold: float = 0.50,
    script_threshold: float = 0.55,
    script_profile: str | None = None,
    device: str = "auto",
) -> list[dict[str, Any]]:
    """Detect inline styles/scripts for a page, returning [] if the ONNX model is missing."""
    engine = OnnxStyleEngine(
        model_path=model_path,
        style_threshold=style_threshold,
        script_threshold=script_threshold,
        allow_missing=True,
        device=device,
    )
    return engine.predict_page(page, page_image, script_profile=script_profile)
