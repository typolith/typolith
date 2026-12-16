"""Standalone neural document restoration engine via ONNX Runtime (Typolith-Restore v1)."""

from __future__ import annotations

import importlib.util
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
from PIL import Image

from typolith.engines.optical import PowerMode, resolve_onnx_threads, select_onnx_providers
from typolith.engines.quantize import (
    build_ort_provider_specs,
    configure_ort_session_options,
    resolve_requested_device,
)

INPUT_MULTIPLE = 8
DEFAULT_TILE_SIZE = 512
DEFAULT_OVERLAP = 48
MODEL_FILENAME = "typolith_restore_v1.onnx"
MODEL_FILENAMES: tuple[str, ...] = (
    "typolith_restore_v22.onnx",
    "typolith_restore_v2.2.onnx",
    "typolith_restore_v2.onnx",
    "typolith_restore_v1.onnx",
)

RestorePowerMode = Literal["auto", "quiet", "normal", "max"]

_MAX_CACHED_SESSIONS = 4
_SESSION_CACHE_LOCK = threading.Lock()
_SESSION_CACHE: OrderedDict[tuple[str, int, int, PowerMode, str], Any] = OrderedDict()


def clear_restore_session_cache() -> None:
    """Clear cached ONNX Runtime restoration sessions."""
    with _SESSION_CACHE_LOCK:
        _SESSION_CACHE.clear()


def resolve_default_restore_model_path(model_path: Path | str | None = None) -> Path | None:
    """Resolve Typolith-Restore ONNX model path from argument, env, models/, or assets/models/."""
    if model_path is not None:
        cand = Path(model_path)
        return cand if cand.is_file() else None

    env_val = os.environ.get("TYPOLITH_RESTORE_MODEL", "").strip()
    if env_val:
        env_p = Path(env_val)
        return env_p if env_p.is_file() else None

    models_dir = Path(__file__).resolve().parents[3] / "models"
    cwd_models_dir = Path.cwd() / "models"
    bundled_models_dir = Path(__file__).resolve().parent.parent / "assets" / "models"
    for base_dir in (cwd_models_dir, models_dir, bundled_models_dir):
        for fname in MODEL_FILENAMES:
            cand = base_dir / fname
            if cand.is_file():
                return cand
    return None


def _normalize_power_mode(power_mode: RestorePowerMode) -> PowerMode:
    if power_mode == "auto":
        return "normal"
    if power_mode in ("quiet", "normal", "max"):
        return power_mode
    raise ValueError(f"Unknown power_mode: {power_mode!r}")


def _get_restore_session(
    model_path: Path,
    power_mode: RestorePowerMode,
    device: str = "auto",
) -> Any:
    effective_mode = _normalize_power_mode(power_mode)
    req_device = resolve_requested_device(device)
    resolved_path = model_path.resolve()
    resolved = str(resolved_path)
    st = resolved_path.stat()
    cache_key = (resolved, st.st_mtime_ns, st.st_size, effective_mode, req_device)
    with _SESSION_CACHE_LOCK:
        cached = _SESSION_CACHE.get(cache_key)
        if cached is not None:
            _SESSION_CACHE.move_to_end(cache_key)
            return cached

    import onnxruntime as ort

    intra_threads, inter_threads = resolve_onnx_threads(effective_mode)
    sess_options = ort.SessionOptions()
    providers = select_onnx_providers(ort.get_available_providers(), device=req_device)
    configure_ort_session_options(sess_options, providers, intra_threads, inter_threads)
    session = ort.InferenceSession(
        resolved,
        sess_options=sess_options,
        providers=build_ort_provider_specs(providers, device=req_device, tune_cuda=True),
    )
    with _SESSION_CACHE_LOCK:
        existing = _SESSION_CACHE.get(cache_key)
        if existing is not None:
            _SESSION_CACHE.move_to_end(cache_key)
            return existing
        _SESSION_CACHE[cache_key] = session
        while len(_SESSION_CACHE) > _MAX_CACHED_SESSIONS:
            _SESSION_CACHE.popitem(last=False)
    return session


def _resolve_restore_batch_size(providers: Sequence[str], effective_mode: PowerMode) -> int:
    raw = os.environ.get("TYPOLITH_RESTORE_BATCH_SIZE", "").strip()
    if raw:
        try:
            return max(1, min(32, int(raw)))
        except ValueError:
            pass
    if any(p in providers for p in ("CUDAExecutionProvider", "DmlExecutionProvider")):
        return 8
    if effective_mode != "quiet" and (os.cpu_count() or 1) >= 4:
        return 4
    return 1


def _run_padded_patch(
    patch_f32: np.ndarray,
    session: Any,
    input_name: str,
    output_name: str,
    multiple: int = INPUT_MULTIPLE,
) -> np.ndarray:
    """Run ONNX inference on an HxWx3 float32 [0, 1] patch, edge-padded to a multiple of 8."""
    h, w = patch_f32.shape[:2]
    pad_h = (multiple - (h % multiple)) % multiple
    pad_w = (multiple - (w % multiple)) % multiple
    if pad_h > 0 or pad_w > 0:
        padded = np.pad(patch_f32, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    else:
        padded = patch_f32

    tensor = np.transpose(padded, (2, 0, 1))[np.newaxis, :, :, :].astype(np.float32, copy=False)
    raw_out = session.run([output_name], {input_name: tensor})[0]
    out_chw = np.asarray(raw_out[0], dtype=np.float32)
    out_hwc = np.transpose(out_chw, (1, 2, 0))[:h, :w, :]
    return np.clip(out_hwc, 0.0, 1.0)


def _run_padded_patches_batch(
    patches_f32: list[np.ndarray],
    session: Any,
    input_name: str,
    output_name: str,
    batch_size: int,
    multiple: int = INPUT_MULTIPLE,
) -> list[np.ndarray]:
    """Run ONNX restoration over HxWx3 float32 patches using dynamic batching when supported."""
    if not patches_f32:
        return []
    bs = max(1, int(batch_size))
    is_dynamic_batch = False
    try:
        inp_shape = list(getattr(session.get_inputs()[0], "shape", None) or [])
        is_dynamic_batch = bool(inp_shape) and (
            inp_shape[0] is None or isinstance(inp_shape[0], str)
        )
    except Exception:
        is_dynamic_batch = False

    if bs <= 1 or not is_dynamic_batch or len(patches_f32) <= 1:
        return [
            _run_padded_patch(p, session, input_name, output_name, multiple=multiple)
            for p in patches_f32
        ]

    groups: dict[tuple[int, int], list[int]] = {}
    padded_info: list[tuple[int, int, int, int]] = []
    for idx, patch in enumerate(patches_f32):
        h, w = patch.shape[:2]
        pad_h = (multiple - (h % multiple)) % multiple
        pad_w = (multiple - (w % multiple)) % multiple
        ph, pw = h + pad_h, w + pad_w
        padded_info.append((h, w, ph, pw))
        groups.setdefault((ph, pw), []).append(idx)

    results: list[np.ndarray | None] = [None] * len(patches_f32)
    batch_failed = False
    for (ph, pw), idxs in groups.items():
        for start in range(0, len(idxs), bs):
            chunk_idxs = idxs[start : start + bs]
            if len(chunk_idxs) == 1 or batch_failed:
                for i in chunk_idxs:
                    results[i] = _run_padded_patch(
                        patches_f32[i], session, input_name, output_name, multiple=multiple
                    )
                continue

            batch_arr = np.empty((len(chunk_idxs), 3, ph, pw), dtype=np.float32)
            for k, i in enumerate(chunk_idxs):
                patch = patches_f32[i]
                h, w, _, _ = padded_info[i]
                pad_h = ph - h
                pad_w = pw - w
                if pad_h > 0 or pad_w > 0:
                    padded = np.pad(patch, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
                else:
                    padded = patch
                batch_arr[k] = np.transpose(padded, (2, 0, 1))

            try:
                raw_out = session.run([output_name], {input_name: batch_arr})[0]
                out_arr = np.asarray(raw_out, dtype=np.float32)
                if out_arr.ndim != 4 or out_arr.shape[0] != len(chunk_idxs):
                    raise ValueError("unexpected batched restore output shape")
                for k, i in enumerate(chunk_idxs):
                    h, w, _, _ = padded_info[i]
                    out_hwc = np.transpose(out_arr[k], (1, 2, 0))[:h, :w, :]
                    results[i] = np.clip(out_hwc, 0.0, 1.0)
            except Exception:
                batch_failed = True
                for i in chunk_idxs:
                    results[i] = _run_padded_patch(
                        patches_f32[i], session, input_name, output_name, multiple=multiple
                    )

    return [r for r in results if r is not None]


def _compute_tile_intervals(full_len: int, tile_len: int, overlap: int) -> list[tuple[int, int]]:
    if full_len <= tile_len:
        return [(0, full_len)]
    stride = max(INPUT_MULTIPLE, tile_len - overlap)
    intervals: list[tuple[int, int]] = []
    pos = 0
    while pos + tile_len < full_len:
        intervals.append((pos, pos + tile_len))
        pos += stride
    last_start = max(0, full_len - tile_len)
    if not intervals or intervals[-1][0] != last_start:
        intervals.append((last_start, full_len))
    return intervals


def _feather_weights_1d(start: int, end: int, full_len: int, overlap: int) -> np.ndarray:
    span = end - start
    w = np.ones(span, dtype=np.float32)
    ov = min(int(overlap), span // 2)
    if ov <= 0:
        return w
    if start > 0:
        ramp_in = 0.5 * (1.0 - np.cos(np.pi * (np.arange(ov, dtype=np.float32) + 0.5) / float(ov)))
        w[:ov] *= ramp_in
    if end < full_len:
        ramp_out = 0.5 * (1.0 + np.cos(np.pi * (np.arange(ov, dtype=np.float32) + 0.5) / float(ov)))
        w[-ov:] *= ramp_out
    return w


def restore_image_neural(
    image: Image.Image,
    *,
    model_path: Path | str | None = None,
    tile_size: int = DEFAULT_TILE_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    power_mode: RestorePowerMode = "auto",
    device: str = "auto",
) -> tuple[Image.Image, bool]:
    """Restore a scanned or photographed document image using the Typolith-Restore ONNX model.

    Uses direct multiple-of-8 padded inference for small crops and cosine-feathered tiled
    overlap-blending for large pages. Returns ``(image, False)`` gracefully if ONNX Runtime
    or the model file is unavailable.
    """
    eff_mode = _normalize_power_mode(power_mode)
    if image.width <= 0 or image.height <= 0:
        return image, False
    if importlib.util.find_spec("onnxruntime") is None:
        return image, False

    resolved = resolve_default_restore_model_path(model_path)
    if resolved is None or not resolved.is_file():
        return image, False

    tile_px = max(INPUT_MULTIPLE * 2, ((int(tile_size) + INPUT_MULTIPLE - 1) // INPUT_MULTIPLE) * INPUT_MULTIPLE)
    ov_px = max(0, min(int(overlap), tile_px // 2 - 1))

    session = _get_restore_session(resolved, power_mode=power_mode, device=device)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    orig_mode = image.mode
    rgb_img = image if orig_mode == "RGB" else image.convert("RGB")
    src_f32 = np.asarray(rgb_img, dtype=np.float32) / 255.0
    h, w = src_f32.shape[:2]

    if w <= tile_px and h <= tile_px:
        out_f32 = _run_padded_patch(src_f32, session, input_name, output_name)
    else:
        ys = _compute_tile_intervals(h, tile_px, ov_px)
        xs = _compute_tile_intervals(w, tile_px, ov_px)
        tiles: list[tuple[int, int, int, int, np.ndarray]] = []
        patches: list[np.ndarray] = []
        for y0, y1 in ys:
            wy = _feather_weights_1d(y0, y1, h, ov_px)[:, None]
            for x0, x1 in xs:
                wx = _feather_weights_1d(x0, x1, w, ov_px)[None, :]
                tiles.append((y0, y1, x0, x1, (wy * wx)[:, :, None]))
                patches.append(src_f32[y0:y1, x0:x1])

        try:
            sess_providers = list(session.get_providers())
        except Exception:
            sess_providers = []
        batch_size = _resolve_restore_batch_size(sess_providers, eff_mode)
        tile_outs = _run_padded_patches_batch(
            patches,
            session,
            input_name,
            output_name,
            batch_size=batch_size,
        )

        acc = np.zeros((h, w, 3), dtype=np.float32)
        weight_sum = np.zeros((h, w, 1), dtype=np.float32)
        for (y0, y1, x0, x1, tile_w), tile_out in zip(tiles, tile_outs):
            acc[y0:y1, x0:x1] += tile_out * tile_w
            weight_sum[y0:y1, x0:x1] += tile_w
        out_f32 = np.clip(acc / np.maximum(weight_sum, 1e-6), 0.0, 1.0)

    out_u8 = np.clip(np.rint(out_f32 * 255.0), 0, 255).astype(np.uint8)
    out_img: Image.Image = Image.fromarray(out_u8, mode="RGB")
    if orig_mode == "L":
        out_img = out_img.convert("L")
    elif orig_mode == "RGBA":
        rgba = out_img.convert("RGBA")
        rgba.putalpha(image.getchannel("A"))
        out_img = rgba
    return out_img, True
