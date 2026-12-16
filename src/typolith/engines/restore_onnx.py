"""Standalone neural document restoration engine via ONNX Runtime (Typolith-Restore v1)."""

from __future__ import annotations

import importlib.util
import os
import sys
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
from PIL import Image

from typolith.engines.optical import (
    PowerMode,
    _file_sha256_prefix,
    _resolve_coreml_cache_root,
    _resolve_coreml_compute_units,
    _resolve_coreml_mode,
    resolve_onnx_threads,
    select_onnx_providers,
)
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
_COREML_RESTORE_CACHE: OrderedDict[tuple[str, int, int, int, str], tuple[Any, str, str]] = OrderedDict()
_COREML_RESTORE_FAILED: set[tuple[str, int, int, int, str]] = set()


def clear_restore_session_cache() -> None:
    """Clear cached ONNX Runtime restoration sessions."""
    with _SESSION_CACHE_LOCK:
        _SESSION_CACHE.clear()
        _COREML_RESTORE_CACHE.clear()
        _COREML_RESTORE_FAILED.clear()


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
    for fname in MODEL_FILENAMES:
        for base_dir in (cwd_models_dir, models_dir, bundled_models_dir):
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


def _should_use_restore_coreml(
    req_device: str,
    effective_mode: PowerMode,
    avail_providers: Sequence[str],
) -> bool:
    """Return True when static CoreML MLProgram should accelerate Typolith-Restore on Apple Silicon."""
    if sys.platform != "darwin" or req_device == "cpu" or effective_mode == "quiet":
        return False
    if "CoreMLExecutionProvider" not in avail_providers:
        return False
    selected = select_onnx_providers(avail_providers, device=req_device)
    if any(p in selected for p in ("CUDAExecutionProvider", "DmlExecutionProvider")):
        return False
    if _resolve_coreml_mode() == "off":
        return False
    raw_override = os.environ.get("TYPOLITH_RESTORE_COREML", "").strip().lower()
    if raw_override in {"0", "false", "off", "no"}:
        return False
    if "PYTEST_CURRENT_TEST" in os.environ:
        return raw_override in {"1", "true", "on", "yes"} or _resolve_coreml_mode() == "on"
    return True


def _build_static_restore_coreml_model(model_path: Path, tile_px: int, out_path: Path) -> Path:
    """Specialize a restore ONNX graph to a fixed ``(1, 3, tile_px, tile_px)`` input shape."""
    import onnx
    from onnx import shape_inference

    model = onnx.load(str(model_path), load_external_data=True)
    in_dims = model.graph.input[0].type.tensor_type.shape.dim
    target_shape = (1, 3, int(tile_px), int(tile_px))
    for i, dim_val in enumerate(target_shape):
        if i < len(in_dims):
            in_dims[i].ClearField("dim_param")
            in_dims[i].dim_value = dim_val
    if model.graph.output:
        out_dims = model.graph.output[0].type.tensor_type.shape.dim
        if len(out_dims) == 4:
            for i, dim_val in enumerate(target_shape):
                out_dims[i].ClearField("dim_param")
                out_dims[i].dim_value = dim_val
    del model.graph.value_info[:]
    model = shape_inference.infer_shapes(model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(model, str(out_path), save_as_external_data=False)
    return out_path


def _get_restore_coreml_session(model_path: Path, tile_px: int) -> tuple[Any, str, str] | None:
    """Return a cached static-shape CoreML restoration session or ``None`` if unavailable."""
    resolved_path = model_path.resolve()
    resolved = str(resolved_path)
    st = resolved_path.stat()
    compute_units = _resolve_coreml_compute_units()
    cache_key = (resolved, st.st_mtime_ns, st.st_size, int(tile_px), compute_units)
    with _SESSION_CACHE_LOCK:
        if cache_key in _COREML_RESTORE_FAILED:
            return None
        cached = _COREML_RESTORE_CACHE.get(cache_key)
        if cached is not None:
            _COREML_RESTORE_CACHE.move_to_end(cache_key)
            return cached

    try:
        import onnxruntime as ort

        sha16 = _file_sha256_prefix(resolved_path)
        cache_dir = _resolve_coreml_cache_root() / f"restore_{sha16}_t{int(tile_px)}"
        static_onnx = cache_dir / "static.onnx"
        ml_cache_dir = cache_dir / "mlmodelc"
        ml_cache_dir.mkdir(parents=True, exist_ok=True)
        if not static_onnx.is_file():
            _build_static_restore_coreml_model(resolved_path, int(tile_px), static_onnx)

        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        coreml_opts = {
            "ModelFormat": "MLProgram",
            "MLComputeUnits": compute_units,
            "RequireStaticInputShapes": "1",
            "ModelCacheDirectory": str(ml_cache_dir),
        }
        sess = ort.InferenceSession(
            str(static_onnx),
            sess_options=so,
            providers=[("CoreMLExecutionProvider", coreml_opts), "CPUExecutionProvider"],
        )
        entry = (sess, sess.get_inputs()[0].name, sess.get_outputs()[0].name)
    except Exception:
        with _SESSION_CACHE_LOCK:
            _COREML_RESTORE_FAILED.add(cache_key)
        return None

    with _SESSION_CACHE_LOCK:
        if cache_key in _COREML_RESTORE_FAILED:
            return None
        existing = _COREML_RESTORE_CACHE.get(cache_key)
        if existing is not None:
            _COREML_RESTORE_CACHE.move_to_end(cache_key)
            return existing
        _COREML_RESTORE_CACHE[cache_key] = entry
        while len(_COREML_RESTORE_CACHE) > _MAX_CACHED_SESSIONS:
            _COREML_RESTORE_CACHE.popitem(last=False)
        return entry


def _run_static_coreml_tile(
    patch_f32: np.ndarray,
    session: Any,
    input_name: str,
    output_name: str,
    tile_px: int,
) -> np.ndarray:
    """Run static ``(1, 3, tile_px, tile_px)`` CoreML inference on an HxWx3 float32 tile."""
    h, w = patch_f32.shape[:2]
    pad_h = max(0, int(tile_px) - h)
    pad_w = max(0, int(tile_px) - w)
    if pad_h > 0 or pad_w > 0:
        padded = np.pad(patch_f32, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    else:
        padded = patch_f32[:tile_px, :tile_px]
    tensor = np.transpose(padded, (2, 0, 1))[np.newaxis, :, :, :].astype(np.float32, copy=False)
    raw_out = session.run([output_name], {input_name: tensor})[0]
    out_chw = np.asarray(raw_out[0], dtype=np.float32)
    out_hwc = np.transpose(out_chw, (1, 2, 0))[:h, :w, :]
    return np.clip(out_hwc, 0.0, 1.0)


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

    req_device = resolve_requested_device(device)
    cm_bundle: tuple[Any, str, str] | None = None
    try:
        import onnxruntime as ort

        avail_providers = list(ort.get_available_providers())
    except Exception:
        avail_providers = []
    if _should_use_restore_coreml(req_device, eff_mode, avail_providers):
        cm_bundle = _get_restore_coreml_session(resolved, tile_px)

    cpu_state: dict[str, Any] = {}

    def _get_cpu_bundle() -> tuple[Any, str, str, int]:
        if "sess" not in cpu_state:
            sess = _get_restore_session(resolved, power_mode=power_mode, device=device)
            try:
                sess_providers = list(sess.get_providers())
            except Exception:
                sess_providers = []
            cpu_state["sess"] = sess
            cpu_state["in"] = sess.get_inputs()[0].name
            cpu_state["out"] = sess.get_outputs()[0].name
            cpu_state["bs"] = _resolve_restore_batch_size(sess_providers, eff_mode)
        return cpu_state["sess"], cpu_state["in"], cpu_state["out"], cpu_state["bs"]

    def _mark_coreml_failed() -> None:
        nonlocal cm_bundle
        cm_bundle = None
        try:
            res_p = resolved.resolve()
            st = res_p.stat()
            fkey = (str(res_p), st.st_mtime_ns, st.st_size, int(tile_px), _resolve_coreml_compute_units())
            with _SESSION_CACHE_LOCK:
                _COREML_RESTORE_FAILED.add(fkey)
        except OSError:
            pass

    def _run_patches(patches_f32: list[np.ndarray]) -> list[np.ndarray]:
        nonlocal cm_bundle
        if cm_bundle is not None:
            cm_sess, cm_in, cm_out = cm_bundle
            try:
                return [
                    _run_static_coreml_tile(p, cm_sess, cm_in, cm_out, tile_px)
                    for p in patches_f32
                ]
            except Exception:
                _mark_coreml_failed()
        sess, in_name, out_name, bs = _get_cpu_bundle()
        return _run_padded_patches_batch(
            patches_f32,
            sess,
            in_name,
            out_name,
            batch_size=bs,
        )

    orig_mode = image.mode
    rgb_img = image if orig_mode == "RGB" else image.convert("RGB")
    src_u8 = np.asarray(rgb_img, dtype=np.uint8)
    h, w = src_u8.shape[:2]

    if w <= tile_px and h <= tile_px:
        patch_f32 = src_u8.astype(np.float32) * (1.0 / 255.0)
        out_f32: np.ndarray | None = None
        if cm_bundle is not None:
            cm_sess, cm_in, cm_out = cm_bundle
            try:
                out_f32 = _run_static_coreml_tile(patch_f32, cm_sess, cm_in, cm_out, tile_px)
            except Exception:
                _mark_coreml_failed()
        if out_f32 is None:
            sess, in_name, out_name, _ = _get_cpu_bundle()
            out_f32 = _run_padded_patch(patch_f32, sess, in_name, out_name)
        out_u8 = np.clip(np.rint(out_f32 * 255.0), 0, 255).astype(np.uint8)
    else:
        ys = _compute_tile_intervals(h, tile_px, ov_px)
        xs = _compute_tile_intervals(w, tile_px, ov_px)
        wx_list = [_feather_weights_1d(x0, x1, w, ov_px)[None, :] for x0, x1 in xs]
        out_u8 = np.empty((h, w, 3), dtype=np.uint8)
        carry_y0 = 0
        carry_y1 = 0
        carry_acc: np.ndarray | None = None
        carry_w: np.ndarray | None = None

        for row_idx, (y0, y1) in enumerate(ys):
            wy = _feather_weights_1d(y0, y1, h, ov_px)[:, None]
            row_patches = [
                src_u8[y0:y1, x0:x1].astype(np.float32) * (1.0 / 255.0)
                for x0, x1 in xs
            ]
            row_outs = _run_patches(row_patches)

            strip_h = y1 - y0
            strip_acc = np.zeros((strip_h, w, 3), dtype=np.float32)
            strip_w = np.zeros((strip_h, w, 1), dtype=np.float32)
            if carry_acc is not None and carry_w is not None and carry_y1 > y0:
                ov_len = carry_y1 - y0
                c_off = y0 - carry_y0
                strip_acc[:ov_len] += carry_acc[c_off : c_off + ov_len]
                strip_w[:ov_len] += carry_w[c_off : c_off + ov_len]

            for (x0, x1), wx, tile_out in zip(xs, wx_list, row_outs):
                tile_w = (wy * wx)[:, :, None]
                strip_acc[:, x0:x1] += tile_out * tile_w
                strip_w[:, x0:x1] += tile_w

            finalize_end = y1 if row_idx + 1 >= len(ys) else ys[row_idx + 1][0]
            fin_len = max(0, finalize_end - y0)
            if fin_len > 0:
                norm_strip = np.clip(
                    strip_acc[:fin_len] / np.maximum(strip_w[:fin_len], 1e-6),
                    0.0,
                    1.0,
                )
                out_u8[y0:finalize_end] = np.clip(
                    np.rint(norm_strip * 255.0),
                    0,
                    255,
                ).astype(np.uint8)

            if finalize_end < y1:
                carry_y0 = finalize_end
                carry_y1 = y1
                carry_acc = strip_acc[fin_len:].copy()
                carry_w = strip_w[fin_len:].copy()
            else:
                carry_y0 = 0
                carry_y1 = 0
                carry_acc = None
                carry_w = None

    out_img: Image.Image = Image.fromarray(out_u8, mode="RGB")
    if orig_mode == "L":
        out_img = out_img.convert("L")
    elif orig_mode == "RGBA":
        rgba = out_img.convert("RGBA")
        rgba.putalpha(image.getchannel("A"))
        out_img = rgba
    return out_img, True
