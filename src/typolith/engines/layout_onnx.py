"""Local neural page layout segmentation via ONNX Runtime (Typolith-Layout)."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import threading
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

try:
    import cv2 as _cv2
except ImportError:
    _cv2 = None

from typolith.engines.geometry import raise_polygon_top
from typolith.engines.layout_column_cleanup import (
    _fast_uint8_percentile,
    detect_ink_vertical_rule_barrier,
    detect_virtual_column_gutters,
    filter_bleedthrough_ghost_lines,
    split_pre_lines_at_virtual_gutters,
)
from typolith.engines.memory_budget import register_session_cache_clearer
from typolith.engines.optical import (
    PowerMode,
    _file_sha256_prefix,
    _normalize_device_from_providers,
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
from typolith.ir.models import TextLine, TextRegion

OUT_STRIDE = 4
INPUT_MULTIPLE = 32
DEFAULT_MAX_SIDE = 1024
GEOM_SCALE_PX = 64.0

REGION_CLASSES: tuple[str, ...] = (
    "paragraph",
    "heading",
    "header",
    "page-number",
    "marginalia",
    "footnote",
    "drop-capital",
    "ornament",
    "table",
    "separator",
)
RUBRIC_CHANNEL_IDX = len(REGION_CLASSES)
PAGE_FRAME_CHANNEL_IDX = len(REGION_CLASSES) + 1

_MAX_SESSION_CACHE = 8
_SESSION_CACHE_LOCK = threading.Lock()
_SESSION_CACHE: OrderedDict[tuple[Any, ...], tuple[Any, dict[str, Any]]] = OrderedDict()
_COREML_LAYOUT_CACHE: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
_COREML_LAYOUT_FAILED: set[tuple[Any, ...]] = set()


def clear_layout_session_cache() -> int:
    """Clear cached ONNX Runtime layout sessions and return the count cleared."""
    with _SESSION_CACHE_LOCK:
        count = len(_SESSION_CACHE) + len(_COREML_LAYOUT_CACHE)
        _SESSION_CACHE.clear()
        _COREML_LAYOUT_CACHE.clear()
        _COREML_LAYOUT_FAILED.clear()
        return count


register_session_cache_clearer(clear_layout_session_cache)


def _sigmoid(arr: np.ndarray) -> np.ndarray:
    clipped = np.clip(arr.astype(np.float32, copy=False), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def resolve_default_layout_model_path(model_path: Path | None = None) -> Path | None:
    """Resolve the local Typolith-Layout ONNX model path from argument, env, or models/."""
    if model_path is not None:
        cand = Path(model_path)
        return cand if cand.is_file() else None

    env_val = os.environ.get("TYPOLITH_LAYOUT_MODEL", "").strip()
    if env_val:
        env_p = Path(env_val)
        if env_p.is_file():
            return env_p

    models_dir = Path(__file__).resolve().parents[3] / "models"
    cwd_models_dir = Path.cwd() / "models"
    bundled_models_dir = Path(__file__).resolve().parent.parent / "assets" / "models"
    candidates = [
        models_dir / "typolith_layout_v4.onnx",
        cwd_models_dir / "typolith_layout_v4.onnx",
        bundled_models_dir / "typolith_layout_v4.onnx",
        models_dir / "typolith_layout_v3.onnx",
        cwd_models_dir / "typolith_layout_v3.onnx",
        bundled_models_dir / "typolith_layout_v3.onnx",
        models_dir / "typolith_layout_v2.onnx",
        cwd_models_dir / "typolith_layout_v2.onnx",
        bundled_models_dir / "typolith_layout_v2.onnx",
        models_dir / "typolith_layout_v1.onnx",
        cwd_models_dir / "typolith_layout_v1.onnx",
        bundled_models_dir / "typolith_layout_v1.onnx",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def discover_layout_models(project_root: Path | None = None) -> list[dict[str, Any]]:
    """Discover available ONNX layout models across env, project, bundled, repo, and cwd directories."""
    default_resolved = resolve_default_layout_model_path()
    default_res = default_resolved.resolve() if default_resolved is not None else None
    search_dirs: list[tuple[str, Path]] = []
    if project_root is not None:
        search_dirs.append(("project", Path(project_root) / "models"))
    search_dirs.extend(
        [
            ("bundled", Path(__file__).resolve().parent.parent / "assets" / "models"),
            ("repo", Path(__file__).resolve().parents[3] / "models"),
            ("cwd", Path.cwd() / "models"),
        ]
    )

    found: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    seen_ids: set[str] = set()

    def _maybe_add(cand: Path, source: str) -> None:
        if not cand.is_file() or cand.suffix.lower() != ".onnx":
            return
        res = cand.resolve()
        s = str(res)
        if s in seen_paths:
            return
        meta = _load_layout_meta(res)
        low_name = res.name.lower()
        arch_low = str(meta.get("arch") or "").lower()
        if (
            "style" in low_name
            or "restore" in low_name
            or "style_classes" in meta
            or "script_classes" in meta
            or arch_low.startswith(("style", "restore"))
        ):
            return
        is_layout = (
            "layout" in low_name
            or "region_classes" in meta
            or "line_channels" in meta
            or "max_side" in meta
        )
        if not is_layout:
            return
        model_id = str(meta.get("model_id") or res.stem).strip()
        dedup_keys = {res.stem.lower()}
        if model_id:
            dedup_keys.add(model_id.lower())
        if any(k in seen_ids for k in dedup_keys):
            return
        seen_paths.add(s)
        seen_ids.update(dedup_keys)
        found.append(
            {
                "id": res.stem,
                "name": model_id or res.stem,
                "path": s,
                "source": source,
                "is_default": default_res is not None and res == default_res,
            }
        )

    env_val = os.environ.get("TYPOLITH_LAYOUT_MODEL", "").strip()
    if env_val:
        _maybe_add(Path(env_val), "env")
    for source, d in search_dirs:
        if not d.is_dir():
            continue
        for item in sorted(d.iterdir()):
            _maybe_add(item, source)
    found.sort(key=lambda m: (not bool(m["is_default"]),))
    return found


def _load_layout_meta(model_path: Path) -> dict[str, Any]:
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


def preprocess_page_for_layout(
    image: Image.Image,
    max_side: int = DEFAULT_MAX_SIDE,
    multiple: int = INPUT_MULTIPLE,
) -> tuple[np.ndarray, float, float, int, int, int, int]:
    """Resize preserving aspect ratio and pad bottom-right to a multiple of 32."""
    rgb_img = image.convert("RGB")
    orig_w, orig_h = rgb_img.size
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError(f"Invalid image dimensions: {orig_w}x{orig_h}")

    scale = float(max_side) / float(max(orig_w, orig_h))
    resized_w = max(multiple, int(round(orig_w * scale)))
    resized_h = max(multiple, int(round(orig_h * scale)))
    resized = rgb_img.resize((resized_w, resized_h), Image.Resampling.BILINEAR)

    scale_x = float(resized_w) / float(orig_w)
    scale_y = float(resized_h) / float(orig_h)

    inp_w = ((resized_w + multiple - 1) // multiple) * multiple
    inp_h = ((resized_h + multiple - 1) // multiple) * multiple

    arr = np.asarray(resized, dtype=np.uint8)
    border = np.concatenate([arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]], axis=0)
    pad_rgb = np.median(border, axis=0).astype(np.uint8)

    canvas = np.empty((inp_h, inp_w, 3), dtype=np.uint8)
    canvas[:, :, :] = pad_rgb[None, None, :]
    canvas[:resized_h, :resized_w, :] = arr

    norm = (canvas.astype(np.float32) / 255.0 - 0.5) / 0.5
    tensor = np.transpose(norm, (2, 0, 1))[None, :, :, :].copy()
    return tensor, scale_x, scale_y, resized_w, resized_h, orig_w, orig_h


def _connected_components_2d_python(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Pure-NumPy 8-connected components via scanline run-length union-find."""
    h, w = mask.shape
    if not np.any(mask):
        return np.zeros((h, w), dtype=np.int32), 0

    runs_per_row: list[list[tuple[int, int, int]]] = []
    parent: list[int] = [0]

    for y in range(h):
        row = mask[y]
        if not np.any(row):
            runs_per_row.append([])
            continue
        padded = np.empty(w + 2, dtype=np.uint8)
        padded[0] = 0
        padded[1 : w + 1] = row.astype(np.uint8)
        padded[w + 1] = 0
        diffs = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(diffs == 1)
        ends = np.flatnonzero(diffs == -1) - 1
        row_runs: list[tuple[int, int, int]] = []
        for s, e in zip(starts.tolist(), ends.tolist()):
            rid = len(parent)
            parent.append(rid)
            row_runs.append((s, e, rid))
        runs_per_row.append(row_runs)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for y in range(1, h):
        cur = runs_per_row[y]
        prev = runs_per_row[y - 1]
        if not cur or not prev:
            continue
        pi = 0
        for cs, ce, crid in cur:
            while pi < len(prev) and prev[pi][1] < cs - 1:
                pi += 1
            pj = pi
            while pj < len(prev) and prev[pj][0] <= ce + 1:
                union(crid, prev[pj][2])
                pj += 1

    root_to_label: dict[int, int] = {}
    labels = np.zeros((h, w), dtype=np.int32)
    next_lbl = 1
    for y in range(h):
        for s, e, rid in runs_per_row[y]:
            r = find(rid)
            lbl = root_to_label.get(r)
            if lbl is None:
                lbl = next_lbl
                root_to_label[r] = lbl
                next_lbl += 1
            labels[y, s : e + 1] = lbl
    return labels, next_lbl - 1


def connected_components_2d(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """8-connected components via OpenCV when available, pure-NumPy fallback otherwise."""
    h, w = mask.shape
    if mask.size == 0 or not np.any(mask):
        return np.zeros((h, w), dtype=np.int32), 0
    if _cv2 is not None:
        if mask.dtype == np.bool_ or mask.dtype == np.uint8:
            u8 = np.ascontiguousarray(mask, dtype=np.uint8)
        else:
            u8 = np.ascontiguousarray(mask != 0, dtype=np.uint8)
        num_labels, labels = _cv2.connectedComponents(u8, connectivity=8, ltype=_cv2.CV_32S)
        return labels, int(num_labels - 1)
    return _connected_components_2d_python(mask)


def _point_line_dist(pt: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    denom = dx * dx + dy * dy
    if denom <= 1e-9:
        return math.hypot(pt[0] - a[0], pt[1] - a[1])
    t = max(0.0, min(1.0, ((pt[0] - a[0]) * dx + (pt[1] - a[1]) * dy) / denom))
    proj_x = a[0] + t * dx
    proj_y = a[1] + t * dy
    return math.hypot(pt[0] - proj_x, pt[1] - proj_y)


def _simplify_polyline(pts: list[tuple[float, float]], eps: float = 1.5) -> list[tuple[float, float]]:
    if len(pts) <= 2:
        return list(pts)
    a, b = pts[0], pts[-1]
    max_d = -1.0
    max_i = 0
    for i in range(1, len(pts) - 1):
        d = _point_line_dist(pts[i], a, b)
        if d > max_d:
            max_d = d
            max_i = i
    if max_d > eps:
        left = _simplify_polyline(pts[: max_i + 1], eps=eps)
        right = _simplify_polyline(pts[max_i:], eps=eps)
        return left[:-1] + right
    return [a, b]


def _smooth_1d(vals: list[float], win: int = 3) -> list[float]:
    n = len(vals)
    if n <= 2 or win <= 1:
        return list(vals)
    half = win // 2
    out: list[float] = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(sum(vals[lo:hi]) / float(hi - lo))
    return out


def _bbox_from_mask(
    ys: np.ndarray,
    xs: np.ndarray,
    sx: float,
    sy: float,
    stride: int,
    ow: int,
    oh: int,
) -> list[tuple[int, int]]:
    x0 = max(0, min(ow - 1, int(round(float(xs.min()) * stride / sx))))
    x1 = max(x0 + 1, min(ow, int(round(float(xs.max() + 1) * stride / sx))))
    y0 = max(0, min(oh - 1, int(round(float(ys.min()) * stride / sy))))
    y1 = max(y0 + 1, min(oh, int(round(float(ys.max() + 1) * stride / sy))))
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _extract_polyline_from_component(
    ys: np.ndarray,
    xs: np.ndarray,
    p_base: np.ndarray,
) -> list[tuple[float, float]]:
    x_min = int(xs.min())
    x_max = int(xs.max())
    if x_max == x_min:
        ym = float(np.median(ys))
        return [(float(x_min), ym), (float(x_min) + 0.5, ym)]

    col_pts: list[tuple[float, float]] = []
    for x in range(x_min, x_max + 1):
        col_y = ys[xs == x]
        if len(col_y) == 0:
            continue
        w = np.clip(p_base[col_y, x], 0.05, 1.0)
        y_center = float(np.sum(col_y.astype(np.float64) * w) / np.sum(w))
        col_pts.append((float(x) + 0.5, y_center + 0.5))

    if len(col_pts) < 2:
        ym = float(np.median(ys)) + 0.5
        return [(float(x_min), ym), (float(x_max) + 1.0, ym)]

    col_pts[0] = (float(x_min), col_pts[0][1])
    col_pts[-1] = (float(x_max) + 1.0, col_pts[-1][1])
    simplified = _simplify_polyline(col_pts, eps=0.35)
    if len(simplified) == 2 and (simplified[-1][0] - simplified[0][0]) >= 8.0:
        n_samples = min(10, max(3, len(col_pts) // 6))
        idxs = np.linspace(0, len(col_pts) - 1, n_samples, dtype=int)
        simplified = [col_pts[int(i)] for i in idxs]
    return simplified


def _detect_vertical_separators(
    sep_probs: np.ndarray,
    grid_h: int,
    grid_w: int,
    min_height_frac: float = 0.18,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    vert_raw = sep_probs >= 0.36
    vert_col = vert_raw.copy()
    max_vgap = max(4, int(round(grid_h * 0.05)))
    for x in range(grid_w):
        ys = np.flatnonzero(vert_raw[:, x])
        if len(ys) == 0:
            continue
        for k in range(len(ys) - 1):
            if ys[k + 1] - ys[k] <= max_vgap:
                vert_col[ys[k] : ys[k + 1] + 1, x] = True
        near_col = vert_raw[:, max(0, x - 1) : min(grid_w, x + 2)].any(axis=1)
        for y0 in ys.tolist():
            hi = min(grid_h, y0 + max_vgap + 1)
            ys_near = np.flatnonzero(near_col[y0 + 1 : hi])
            if len(ys_near) > 0:
                y1 = y0 + 1 + int(ys_near[-1])
                vert_col[y0 : y1 + 1, x] = True

    v_labels, v_n_cc = connected_components_2d(vert_col)
    vert_boxes: list[tuple[int, int, int, int]] = []
    barrier = np.zeros_like(vert_raw, dtype=bool)
    min_h = max(6, int(round(grid_h * min_height_frac)))

    for cid in range(1, v_n_cc + 1):
        ys, xs = np.nonzero(v_labels == cid)
        if len(ys) == 0:
            continue
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        bw = x1 - x0 + 1
        bh = y1 - y0 + 1
        if bh >= min_h and bh > bw * 2.5:
            active_rows = int((sep_probs[y0 : y1 + 1, x0 : x1 + 1].max(axis=1) >= 0.30).sum())
            if active_rows >= max(6, int(round(0.45 * bh))):
                vert_boxes.append((x0, y0, x1, y1))
                barrier[y0 : y1 + 1, max(0, x0 - 1) : min(grid_w, x1 + 2)] = True

    sep_mask = sep_probs >= 0.40
    h_labels, h_n_cc = connected_components_2d(sep_mask)
    min_w = max(8, int(round(grid_w * 0.15)))
    for cid in range(1, h_n_cc + 1):
        ys, xs = np.nonzero(h_labels == cid)
        if len(ys) == 0:
            continue
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        bw = x1 - x0 + 1
        bh = y1 - y0 + 1
        if bw >= min_w and bw > bh * 2.5:
            barrier[max(0, y0) : min(grid_h, y1 + 1), x0 : x1 + 1] = True
    return barrier, vert_boxes


def _split_wide_or_multi_row_component(
    ys: np.ndarray,
    xs: np.ndarray,
    p_base: np.ndarray | None = None,
    p_start: np.ndarray | None = None,
    p_end: np.ndarray | None = None,
    p_sep: np.ndarray | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())

    # 1. Horizontal endpoint-pair / gutter split for cross-column merged baselines
    if p_base is not None and p_start is not None and p_end is not None and (x_max - x_min + 1) >= 20:
        gh, gw = p_base.shape
        cut_xs: list[int] = []
        y_lo = max(0, y_min - 1)
        y_hi = min(gh, y_max + 2)
        for x in range(x_min + 4, x_max - 3):
            col_m = xs == x
            if not np.any(col_m):
                continue
            col_ys = ys[col_m]
            b_val = float(p_base[col_ys, x].max())
            e_near = float(p_end[y_lo:y_hi, max(0, x - 3) : x + 1].max())
            s_near = float(p_start[y_lo:y_hi, x : min(gw, x + 4)].max())
            sep_near = float(p_sep[y_lo:y_hi, max(0, x - 1) : min(gw, x + 2)].max()) if p_sep is not None else 0.0
            if (e_near >= 0.55 and s_near >= 0.55 and b_val < 0.70) or (
                sep_near >= 0.45 and (e_near >= 0.35 or s_near >= 0.35)
            ):
                if not cut_xs or (x - cut_xs[-1]) >= 8:
                    cut_xs.append(x)
        if cut_xs:
            parts: list[tuple[np.ndarray, np.ndarray]] = []
            prev_x = x_min - 1
            for cx in cut_xs + [x_max + 1]:
                sel = (xs > prev_x) & (xs < cx)
                if int(sel.sum()) >= 2:
                    parts.extend(
                        _split_wide_or_multi_row_component(ys[sel], xs[sel], p_base, p_start, p_end, p_sep)
                    )
                prev_x = cx
            if parts:
                return parts

    # 2. Vertical two-row stack split
    if (y_max - y_min + 1) < 4:
        return [(ys, xs)]

    two_peak_cols = 0
    split_ys: list[float] = []
    for x in range(x_min, x_max + 1):
        cy = np.sort(ys[xs == x])
        if len(cy) < 2:
            continue
        diffs = np.diff(cy)
        big = np.flatnonzero(diffs >= 3)
        if len(big) > 0:
            two_peak_cols += 1
            gap_idx = int(big[0])
            split_ys.append(0.5 * (float(cy[gap_idx]) + float(cy[gap_idx + 1])))
            continue
        if p_base is not None and len(cy) >= 3:
            col_probs = p_base[cy, x]
            for k in range(1, len(cy) - 1):
                left_max = float(col_probs[:k].max())
                right_max = float(col_probs[k + 1 :].max())
                val = float(col_probs[k])
                if val < 0.50 * min(left_max, right_max) and min(left_max, right_max) >= 0.45:
                    two_peak_cols += 1
                    split_ys.append(float(cy[k]))
                    break

    if two_peak_cols >= max(4, int(0.35 * (x_max - x_min + 1))) and split_ys:
        ymid = float(np.median(split_ys))
        top_m = ys <= ymid
        bot_m = ys > ymid
        res = []
        if int(top_m.sum()) >= 2:
            res.append((ys[top_m], xs[top_m]))
        if int(bot_m.sum()) >= 2:
            res.append((ys[bot_m], xs[bot_m]))
        if len(res) == 2:
            if abs(float(np.median(res[1][0])) - float(np.median(res[0][0]))) < 2.0:
                return [(ys, xs)]
            return res
        if res:
            return res
    return [(ys, xs)]


def _stitch_collinear_baselines(
    items: list[dict[str, Any]],
    barrier_grid: np.ndarray,
    p_start: np.ndarray,
    p_end: np.ndarray,
    p_sep: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    if len(items) < 2:
        return items

    gh, gw = barrier_grid.shape
    items = sorted(items, key=lambda it: (it["y_med"], it["x0"]))
    used = [False] * len(items)
    merged: list[dict[str, Any]] = []

    for i in range(len(items)):
        if used[i]:
            continue
        cur = items[i]
        changed = True
        while changed:
            changed = False
            c_rx, c_ry = cur["grid_pts"][-1]
            for j in range(len(items)):
                if i == j or used[j]:
                    continue
                cand = items[j]
                if cand["region_type"] != cur["region_type"]:
                    continue
                cand_lx, cand_ly = cand["grid_pts"][0]
                dx = cand_lx - c_rx
                max_dx = 2.0 if cur["region_type"] in ("table", "page-number") else 5.0
                max_dy = 1.8 if cur["region_type"] in ("table", "page-number") else 2.0
                if 0.0 < dx <= max_dx and abs(cand_ly - c_ry) <= max_dy:
                    gx0 = max(0, min(gw - 1, int(round(c_rx))))
                    gx1 = max(0, min(gw - 1, int(round(cand_lx))))
                    gy = max(0, min(gh - 1, int(round(0.5 * (c_ry + cand_ly)))))
                    if gx1 >= gx0 and np.any(barrier_grid[max(0, gy - 1) : min(gh, gy + 2), gx0 : gx1 + 1]):
                        continue
                    end_peak = float(
                        p_end[max(0, gy - 2) : min(gh, gy + 3), max(0, gx0 - 3) : min(gw, gx0 + 2)].max()
                    )
                    start_peak = float(
                        p_start[max(0, gy - 2) : min(gh, gy + 3), max(0, gx1 - 1) : min(gw, gx1 + 4)].max()
                    )
                    if end_peak >= 0.45 and start_peak >= 0.45:
                        continue
                    if max(end_peak, start_peak) >= 0.68 and min(end_peak, start_peak) >= 0.25:
                        continue
                    if (
                        p_sep is not None
                        and gx1 >= gx0
                        and float(p_sep[max(0, gy - 1) : min(gh, gy + 2), gx0 : gx1 + 1].max()) >= 0.30
                    ):
                        continue
                    cur = {
                        **cur,
                        "grid_pts": cur["grid_pts"] + cand["grid_pts"],
                        "x0": min(cur["x0"], cand["x0"]),
                        "x1": max(cur["x1"], cand["x1"]),
                        "rubric_votes": cur["rubric_votes"] + cand["rubric_votes"],
                        "rubric_count": cur["rubric_count"] + cand["rubric_count"],
                        "base_score": max(cur.get("base_score", 0.7), cand.get("base_score", 0.7)),
                    }
                    used[j] = True
                    changed = True
                    break
        merged.append(cur)
    return merged


def _assign_lines_reading_order(
    lines: list[dict[str, Any]],
    page_w: int,
    page_h: int,
    vert_seps_orig: list[tuple[int, int, int, int]],
) -> tuple[bool, list[dict[str, Any]], list[dict[str, Any]]]:
    if not lines:
        return False, [], []

    def _is_valid_spread_split(cand_x: float) -> bool:
        meta_cross = sum(
            1
            for ln in lines
            if ln["region_type"] in ("header", "footnote")
            and ln["x0"] < cand_x - 18
            and ln["x1"] > cand_x + 18
        )
        if meta_cross > 0:
            return False
        if page_w >= page_h * 1.05:
            return True
        if page_w >= page_h * 0.98:
            pn_or_hdr = [ln for ln in lines if ln["region_type"] in ("header", "page-number")]
            left_hdr = any(ln["x1"] < cand_x - 8 for ln in pn_or_hdr)
            right_hdr = any(ln["x0"] > cand_x + 8 for ln in pn_or_hdr)
            return left_hdr and right_hdr
        return False

    spread_split_x: float | None = None
    body_lines = [ln for ln in lines if ln["region_type"] in ("paragraph", "heading", "table")]
    if len(body_lines) >= 6:
        mid_lo, mid_hi = 0.42 * page_w, 0.58 * page_w
        mid_seps = [
            0.5 * (sx0 + sx1)
            for sx0, sy0, sx1, sy1 in vert_seps_orig
            if mid_lo <= 0.5 * (sx0 + sx1) <= mid_hi and (sy1 - sy0) >= 0.45 * page_h
        ]
        if mid_seps:
            sx = float(np.median(mid_seps))
            left_n = sum(1 for ln in body_lines if ln["x1"] <= sx + 12)
            right_n = sum(1 for ln in body_lines if ln["x0"] >= sx - 12)
            cross_n = sum(1 for ln in body_lines if ln["x0"] < sx - 18 and ln["x1"] > sx + 18)
            if left_n >= 3 and right_n >= 3 and cross_n <= 1 and _is_valid_spread_split(sx):
                spread_split_x = sx
        else:
            best_gx = None
            best_score = 0
            for gx in np.linspace(0.45 * page_w, 0.55 * page_w, 21):
                cross = sum(1 for ln in body_lines if ln["x0"] < gx + 8 and ln["x1"] > gx - 8)
                left_n = sum(1 for ln in body_lines if ln["x1"] < gx - 8)
                right_n = sum(1 for ln in body_lines if ln["x0"] > gx + 8)
                if cross == 0 and left_n >= 4 and right_n >= 4:
                    score = min(left_n, right_n)
                    if score > best_score:
                        best_score = score
                        best_gx = float(gx)
            if best_gx is not None and _is_valid_spread_split(best_gx):
                spread_split_x = best_gx

    is_spread = spread_split_x is not None
    if is_spread and spread_split_x is not None:
        sx_i = int(round(spread_split_x))
        left_lines = [ln for ln in lines if ln["x_mid"] < spread_split_x]
        right_lines = [ln for ln in lines if ln["x_mid"] >= spread_split_x]
        halves = [(0, sx_i, left_lines), (sx_i, page_w, right_lines)]
    else:
        halves = [(0, page_w, list(lines))]

    ordered_all: list[dict[str, Any]] = []
    regions_out: list[dict[str, Any]] = []
    reg_counter = 0

    for hx0, hx1, half_lines in halves:
        if not half_lines:
            continue
        hw = max(1, hx1 - hx0)

        top_meta = sorted(
            [
                ln
                for ln in half_lines
                if ln["region_type"] in ("header", "page-number") and ln["y_med"] < 0.5 * page_h
            ],
            key=lambda ln: (ln["y_med"], ln["x0"]),
        )
        bot_meta = sorted(
            [
                ln
                for ln in half_lines
                if ln["region_type"] in ("header", "page-number") and ln["y_med"] >= 0.5 * page_h
            ],
            key=lambda ln: (ln["y_med"], ln["x0"]),
        )
        footnotes = sorted(
            [ln for ln in half_lines if ln["region_type"] == "footnote"],
            key=lambda ln: (ln["y_med"], ln["x0"]),
        )
        marginalia = sorted(
            [ln for ln in half_lines if ln["region_type"] == "marginalia"],
            key=lambda ln: (ln["y_med"], ln["x0"]),
        )
        main_pool = [
            ln for ln in half_lines if ln["region_type"] in ("paragraph", "heading", "table")
        ]

        local_seps = sorted(
            0.5 * (sx0 + sx1)
            for sx0, sy0, sx1, sy1 in vert_seps_orig
            if (hx0 + 0.18 * hw) <= 0.5 * (sx0 + sx1) <= (hx0 + 0.82 * hw)
            and (sy1 - sy0) >= 0.22 * page_h
        )
        col_splits: list[float] = []
        for sx in local_seps:
            if not col_splits or (sx - col_splits[-1]) > 0.08 * hw:
                col_splits.append(sx)

        if not col_splits and len(main_pool) >= 4:
            col_cands = [
                ln
                for ln in main_pool
                if ln["region_type"] == "paragraph" and (ln["x1"] - ln["x0"]) < 0.62 * hw
            ]
            if len(col_cands) >= 4:
                bins = np.zeros(hw, dtype=np.int32)
                for ln in col_cands:
                    bx0 = max(0, ln["x0"] - hx0)
                    bx1 = min(hw, ln["x1"] - hx0)
                    if bx1 > bx0:
                        bins[bx0:bx1] += 1
                gx_lo = int(0.22 * hw)
                gx_hi = int(0.78 * hw)
                min_gap = max(8, int(round(0.015 * hw)))
                run_s: int | None = None
                for gx in range(gx_lo, gx_hi):
                    if bins[gx] == 0:
                        if run_s is None:
                            run_s = gx
                    elif run_s is not None:
                        if gx - run_s >= min_gap:
                            split_x = float(hx0) + 0.5 * float(run_s + gx - 1)
                            l_cnt = sum(1 for ln in col_cands if ln["x1"] <= split_x + 4)
                            r_cnt = sum(1 for ln in col_cands if ln["x0"] >= split_x - 4)
                            if l_cnt >= 2 and r_cnt >= 2:
                                if not col_splits or (split_x - col_splits[-1]) > 0.14 * hw:
                                    col_splits.append(split_x)
                        run_s = None
                if run_s is not None and (gx_hi - run_s) >= min_gap:
                    split_x = float(hx0) + 0.5 * float(run_s + gx_hi - 1)
                    l_cnt = sum(1 for ln in col_cands if ln["x1"] <= split_x + 4)
                    r_cnt = sum(1 for ln in col_cands if ln["x0"] >= split_x - 4)
                    if l_cnt >= 2 and r_cnt >= 2:
                        if not col_splits or (split_x - col_splits[-1]) > 0.14 * hw:
                            col_splits.append(split_x)

        spanning_top: list[dict[str, Any]] = []
        col_buckets: list[list[dict[str, Any]]] = [[] for _ in range(len(col_splits) + 1)]
        spanning_bot: list[dict[str, Any]] = []

        if col_splits:
            non_span_ys = [
                ln["y_med"]
                for ln in main_pool
                if not any(ln["x0"] < sx - 12 and ln["x1"] > sx + 12 for sx in col_splits)
            ]
            col_mid_y = float(np.median(non_span_ys)) if non_span_ys else 0.5 * page_h
            para_ys = [ln["y_med"] for ln in main_pool if ln["region_type"] == "paragraph"]
            min_para_y = min(para_ys) if para_ys else None
            for ln in main_pool:
                crosses = any(ln["x0"] < sx - 12 and ln["x1"] > sx + 12 for sx in col_splits)
                is_centered_top_heading = (
                    ln["region_type"] == "heading"
                    and min_para_y is not None
                    and ln["y_med"] < min_para_y - 4.0
                    and (hx0 + 0.25 * hw) <= ln["x_mid"] <= (hx0 + 0.75 * hw)
                )
                if crosses:
                    if ln["y_med"] <= col_mid_y:
                        spanning_top.append(ln)
                    else:
                        spanning_bot.append(ln)
                elif is_centered_top_heading:
                    spanning_top.append(ln)
                else:
                    b_idx = 0
                    while b_idx < len(col_splits) and ln["x_mid"] >= col_splits[b_idx]:
                        b_idx += 1
                    col_buckets[b_idx].append(ln)
        else:
            col_buckets[0] = list(main_pool)

        spanning_top.sort(key=lambda ln: (ln["y_med"], ln["x0"]))
        spanning_bot.sort(key=lambda ln: (ln["y_med"], ln["x0"]))

        def _sort_bucket(bucket: list[dict[str, Any]]) -> list[dict[str, Any]]:
            if len(bucket) <= 1:
                return bucket
            tbl_lines = [ln for ln in bucket if ln["region_type"] == "table"]
            if len(tbl_lines) >= 2:
                heights = [max(8.0, ln["roof_avg"] + ln["desc_avg"]) for ln in bucket]
                row_tol = 0.45 * float(np.median(heights))
                by_y = sorted(bucket, key=lambda ln: (ln["y_med"], ln["x0"]))
                rows: list[list[dict[str, Any]]] = [[by_y[0]]]
                for ln in by_y[1:]:
                    cur_row_y = sum(x["y_med"] for x in rows[-1]) / float(len(rows[-1]))
                    if abs(ln["y_med"] - cur_row_y) <= row_tol and (
                        ln["region_type"] == "table" or rows[-1][-1]["region_type"] == "table"
                    ):
                        rows[-1].append(ln)
                    else:
                        rows.append([ln])
                out: list[dict[str, Any]] = []
                for row in rows:
                    row.sort(key=lambda x: x["x0"])
                    out.extend(row)
                return out
            return sorted(bucket, key=lambda ln: (ln["y_med"], ln["x0"]))

        def _push_group(group_lines: list[dict[str, Any]], default_type: str | None = None) -> None:
            nonlocal reg_counter
            if not group_lines:
                return
            for ln in group_lines:
                ln["reading_order"] = len(ordered_all)
                ordered_all.append(ln)
            reg_counter += 1
            pts_all = [pt for ln in group_lines for pt in ln["polygon"]]
            xs_r = [p[0] for p in pts_all]
            ys_r = [p[1] for p in pts_all]
            if default_type is not None:
                rtype = default_type
            else:
                rtype = Counter(ln["region_type"] for ln in group_lines).most_common(1)[0][0]
            regions_out.append(
                {
                    "id": f"r{reg_counter}",
                    "reading_order": reg_counter - 1,
                    "region_type": rtype,
                    "polygon": [
                        (min(xs_r), min(ys_r)),
                        (max(xs_r), min(ys_r)),
                        (max(xs_r), max(ys_r)),
                        (min(xs_r), max(ys_r)),
                    ],
                    "lines": group_lines,
                }
            )

        _push_group(top_meta)
        _push_group(spanning_top)
        for bucket in col_buckets:
            _push_group(_sort_bucket(bucket))
        _push_group(spanning_bot)
        _push_group(footnotes, default_type="footnote")
        left_marg = [ln for ln in marginalia if ln["x_mid"] < hx0 + 0.35 * hw]
        mid_marg = [ln for ln in marginalia if hx0 + 0.35 * hw <= ln["x_mid"] <= hx0 + 0.65 * hw]
        right_marg = [ln for ln in marginalia if ln["x_mid"] > hx0 + 0.65 * hw]
        _push_group(left_marg, default_type="marginalia")
        _push_group(mid_marg, default_type="marginalia")
        _push_group(right_marg, default_type="marginalia")
        _push_group(bot_meta)

    return is_spread, ordered_all, regions_out


def _interp_y(bl: list[tuple[int, int]], x: float) -> float:
    """Linearly interpolate baseline Y at horizontal coordinate x."""
    if not bl:
        return 0.0
    if len(bl) == 1 or x <= bl[0][0]:
        return float(bl[0][1])
    for (x0, y0), (x1, y1) in zip(bl, bl[1:]):
        if x <= x1:
            dx = float(x1 - x0)
            if dx <= 1e-6:
                return float(y0)
            return float(y0) + float(y1 - y0) * ((x - float(x0)) / dx)
    return float(bl[-1][1])


def _deduplicate_overlapping_baselines(pre_lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Suppress duplicate or ghost baselines overlapping a stronger baseline on the same text row."""
    if len(pre_lines) < 2:
        return pre_lines

    metrics: list[tuple[float, float, float]] = []
    for pl in pre_lines:
        w = max(1.0, float(pl["x1"] - pl["x0"]))
        r_avg = sum(pl["roofs_sm"]) / float(max(1, len(pl["roofs_sm"])))
        d_avg = sum(pl["descs_sm"]) / float(max(1, len(pl["descs_sm"])))
        h = max(8.0, r_avg + d_avg)
        base_score = float(pl["it"].get("base_score", 0.7))
        score = w * (0.5 + 0.5 * base_score)
        metrics.append((w, h, score))

    order = sorted(range(len(pre_lines)), key=lambda idx: metrics[idx][2], reverse=True)
    kept_indices: list[int] = []
    kept_set: set[int] = set()

    for idx in order:
        cand = pre_lines[idx]
        cand_w, cand_h, _ = metrics[idx]
        suppressed = False
        for k_idx in kept_indices:
            kept = pre_lines[k_idx]
            ix = min(cand["x1"], kept["x1"]) - max(cand["x0"], kept["x0"])
            if ix <= 0:
                continue
            k_w, k_h, _ = metrics[k_idx]
            x_ov_ratio = float(ix) / max(1.0, min(cand_w, k_w))
            if x_ov_ratio < 0.45:
                continue
            x_mid_ov = 0.5 * float(max(cand["x0"], kept["x0"]) + min(cand["x1"], kept["x1"]))
            dy = abs(_interp_y(cand["bl_orig"], x_mid_ov) - _interp_y(kept["bl_orig"], x_mid_ov))
            ref_h = min(cand_h, k_h)
            if dy <= max(6.0, 0.48 * ref_h):
                suppressed = True
                break
        if not suppressed:
            kept_indices.append(idx)
            kept_set.add(idx)

    return [pl for i, pl in enumerate(pre_lines) if i in kept_set]


def _build_line_polygon(
    baseline: list[tuple[int, int]],
    roofs: list[float],
    descs: list[float],
    orig_h: int,
) -> list[tuple[int, int]]:
    top_pts = [
        (ox, max(0, int(round(float(oy) - rk))))
        for (ox, oy), rk in zip(baseline, roofs)
    ]
    bot_pts = [
        (ox, min(orig_h - 1, int(round(float(oy) + dk))))
        for (ox, oy), dk in zip(baseline, descs)
    ]
    return top_pts + list(reversed(bot_pts))


def _snap_line_endpoints_to_ink(
    built_lines: list[dict[str, Any]],
    page_gray: np.ndarray,
    vert_seps_orig: list[tuple[int, int, int, int]],
    orig_w: int,
    orig_h: int,
    paper_p88: float | None = None,
) -> None:
    """Snap clipped left/right line endpoints onto adjacent glyph ink without crossing column rules."""
    if not built_lines or page_gray.ndim != 2 or page_gray.shape != (orig_h, orig_w):
        return

    global_bg = _fast_uint8_percentile(page_gray, 88.0) if paper_p88 is None else float(paper_p88)
    n_lines = len(built_lines)

    for i in range(n_lines):
        ln = built_lines[i]
        if ln["region_type"] in ("ornament", "separator", "table"):
            continue
        if (ln["x1"] - ln["x0"]) < 16 or len(ln["baseline"]) < 2:
            continue

        bl = list(ln["baseline"])
        roofs = list(ln["roof_pts"])
        descs = list(ln["desc_pts"])

        lx_body0 = max(0, min(orig_w - 1, int(ln["x0"])))
        lx_body1 = max(lx_body0 + 1, min(orig_w, int(ln["x1"])))
        ly_med = int(round(ln["y_med"]))
        r_avg = max(10.0, float(ln["roof_avg"]))
        by0 = max(0, int(round(ly_med - r_avg)))
        by1 = min(orig_h, int(round(ly_med + max(4.0, float(ln["desc_avg"])))))
        if by1 > by0 and lx_body1 > lx_body0:
            local_bg = _fast_uint8_percentile(page_gray[by0:by1, lx_body0:lx_body1], 85.0)
        else:
            local_bg = global_bg
        ink_thr = max(40.0, min(205.0, min(global_bg, local_bg) * 0.78))

        changed = False

        # --- Left endpoint snap (captures hanging-indent dictionary capitals) ---
        x0, y0 = bl[0]
        roof_l = max(10.0, float(roofs[0]))
        desc_l = max(3.0, float(descs[0]))
        yt = max(0, int(round(y0 - 0.88 * roof_l)))
        yb = min(orig_h, int(round(y0 + min(0.35 * desc_l, 0.20 * roof_l) + 2)))
        if yb - yt >= 6 and x0 > 2:
            max_ext = int(round(min(max(24.0, 1.85 * roof_l), 0.06 * orig_w)))
            hard_left = max(2, x0 - max_ext)
            min_sep = max(4, int(round(0.20 * roof_l)))
            for j in range(n_lines):
                if j == i:
                    continue
                other = built_lines[j]
                if abs(other["y_med"] - float(y0)) > 0.75 * max(roof_l, float(other["roof_avg"])):
                    continue
                if other["x1"] <= x0:
                    hard_left = max(hard_left, int(other["x1"]) + min_sep)
            for sx0, sy0, sx1, sy1 in vert_seps_orig:
                if sy0 <= yb and sy1 >= yt and sx0 < x0 and sx1 <= x0 + int(round(0.5 * roof_l)):
                    hard_left = max(hard_left, max(2, sx0 - 2))

            if x0 - hard_left >= 4:
                col_ink = (page_gray[yt:yb, hard_left:x0] < ink_thr).sum(axis=0)
                tall_yt = max(0, int(round(y0 - 2.4 * roof_l)))
                tall_yb = min(orig_h, int(round(y0 + 1.8 * roof_l)))
                tall_frac = (page_gray[tall_yt:tall_yb, hard_left:x0] < ink_thr).mean(axis=0)
                min_col_ink = max(2, int(round(0.08 * (yb - yt))))
                max_gap = max(6, int(round(0.35 * roof_l)))

                wall_left = hard_left
                best_x: int | None = None
                dark_cols = 0
                ink_area = 0
                gap = 0
                for x in range(x0 - 1, hard_left - 1, -1):
                    idx = x - hard_left
                    if tall_frac[idx] >= 0.52:
                        wall_left = max(wall_left, x + 3)
                        break
                    c_cnt = int(col_ink[idx])
                    if c_cnt >= min_col_ink:
                        best_x = x
                        dark_cols += 1
                        ink_area += c_cnt
                        gap = 0
                    else:
                        gap += 1
                        if gap > max_gap:
                            break

                if (
                    best_x is not None
                    and dark_cols >= 3
                    and ink_area >= max(10, int(round(0.35 * roof_l)))
                ):
                    pad = min(4, max(2, int(round(0.08 * roof_l))))
                    new_x0 = max(wall_left, hard_left, best_x - pad)
                    if new_x0 < x0 - 1:
                        # Raise left roof only if contiguous ink on the captured cap extends higher.
                        new_roof_l = roof_l
                        min_gap_above = roof_l * 1.25
                        for j in range(n_lines):
                            if j == i:
                                continue
                            other = built_lines[j]
                            if min(x0, other["x1"]) - max(new_x0, other["x0"]) <= 2:
                                continue
                            if other["y_med"] < float(y0) - 2.0:
                                min_gap_above = min(min_gap_above, float(y0) - other["y_med"] - 3.0)
                        cap_yt = max(0, int(round(y0 - min(roof_l * 1.25, max(roof_l, min_gap_above)))))
                        cap_base = max(cap_yt, int(round(y0 - 0.75 * roof_l)))
                        if cap_base > cap_yt:
                            row_has_ink = (page_gray[cap_yt:cap_base, new_x0:x0] < ink_thr).any(axis=1)
                            empty_run = 0
                            highest_y = int(round(y0 - roof_l))
                            for ry in range(cap_base - 1, cap_yt - 1, -1):
                                if row_has_ink[ry - cap_yt]:
                                    highest_y = ry
                                    empty_run = 0
                                else:
                                    empty_run += 1
                                    if empty_run >= 3:
                                        break
                            needed_roof = float(y0 - highest_y) + 2.0
                            if needed_roof > roof_l:
                                new_roof_l = min(needed_roof, max(roof_l, min_gap_above))

                        if float(x0 - new_x0) > roof_l:
                            bl.insert(0, (new_x0, y0))
                            roofs.insert(0, new_roof_l)
                            descs.insert(0, desc_l)
                        else:
                            bl[0] = (new_x0, y0)
                            roofs[0] = new_roof_l
                        ln["x0"] = new_x0
                        changed = True

        # --- Right endpoint snap ---
        x1, y1 = bl[-1]
        roof_r = max(10.0, float(roofs[-1]))
        desc_r = max(3.0, float(descs[-1]))
        yt_r = max(0, int(round(y1 - 0.88 * roof_r)))
        yb_r = min(orig_h, int(round(y1 + min(0.35 * desc_r, 0.20 * roof_r) + 2)))
        if yb_r - yt_r >= 6 and x1 < orig_w - 2:
            max_ext_r = int(round(min(max(18.0, 1.15 * roof_r), 0.04 * orig_w)))
            hard_right = min(orig_w - 2, x1 + max_ext_r)
            min_sep_r = max(4, int(round(0.20 * roof_r)))
            for j in range(n_lines):
                if j == i:
                    continue
                other = built_lines[j]
                if abs(other["y_med"] - float(y1)) > 0.75 * max(roof_r, float(other["roof_avg"])):
                    continue
                if other["x0"] >= x1:
                    hard_right = min(hard_right, int(other["x0"]) - min_sep_r)
            for sx0, sy0, sx1, sy1 in vert_seps_orig:
                if sy0 <= yb_r and sy1 >= yt_r and sx1 > x1 and sx0 >= x1 - int(round(0.5 * roof_r)):
                    hard_right = min(hard_right, min(orig_w - 2, sx1 + 2))

            if hard_right - x1 >= 4:
                col_ink_r = (page_gray[yt_r:yb_r, x1:hard_right] < ink_thr).sum(axis=0)
                tall_yt_r = max(0, int(round(y1 - 2.4 * roof_r)))
                tall_yb_r = min(orig_h, int(round(y1 + 1.8 * roof_r)))
                tall_frac_r = (page_gray[tall_yt_r:tall_yb_r, x1:hard_right] < ink_thr).mean(axis=0)
                min_col_ink_r = max(2, int(round(0.08 * (yb_r - yt_r))))
                max_gap_r = max(5, int(round(0.24 * roof_r)))

                wall_right = hard_right
                best_x_r: int | None = None
                dark_cols_r = 0
                ink_area_r = 0
                gap_r = 0
                for x in range(x1, hard_right):
                    idx = x - x1
                    if tall_frac_r[idx] >= 0.52:
                        wall_right = min(wall_right, x - 3)
                        break
                    c_cnt = int(col_ink_r[idx])
                    if c_cnt >= min_col_ink_r:
                        best_x_r = x + 1
                        dark_cols_r += 1
                        ink_area_r += c_cnt
                        gap_r = 0
                    else:
                        gap_r += 1
                        if gap_r > max_gap_r:
                            break

                if (
                    best_x_r is not None
                    and dark_cols_r >= 2
                    and ink_area_r >= max(6, int(round(0.20 * roof_r)))
                ):
                    pad_r = min(4, max(2, int(round(0.08 * roof_r))))
                    new_x1 = min(wall_right, hard_right, best_x_r + pad_r)
                    if new_x1 > x1 + 1:
                        if float(new_x1 - x1) > roof_r:
                            bl.append((new_x1, y1))
                            roofs.append(roof_r)
                            descs.append(desc_r)
                        else:
                            bl[-1] = (new_x1, y1)
                        ln["x1"] = new_x1
                        changed = True

        if changed:
            ln["baseline"] = bl
            ln["roof_pts"] = roofs
            ln["desc_pts"] = descs
            ln["roof_avg"] = sum(roofs) / float(len(roofs))
            ln["x_mid"] = 0.5 * float(ln["x0"] + ln["x1"])
            ln["polygon"] = _build_line_polygon(bl, roofs, descs, orig_h)


def vectorize_layout(
    line_probs: np.ndarray,
    geom_pred: np.ndarray,
    region_probs: np.ndarray,
    orig_w: int,
    orig_h: int,
    scale_x: float,
    scale_y: float,
    out_stride: int = OUT_STRIDE,
    geom_scale_px: float = GEOM_SCALE_PX,
    baseline_thresh: float = 0.40,
    page_gray: np.ndarray | None = None,
) -> dict[str, Any]:
    """Convert raw multi-task layout probabilities into baselines, polygons, regions, and reading order."""
    _, gh, gw = line_probs.shape
    p_base = line_probs[0]
    p_start = line_probs[1]
    p_end = line_probs[2]

    sep_probs = region_probs[REGION_CLASSES.index("separator")]
    barrier, vert_seps_grid = _detect_vertical_separators(sep_probs, gh, gw)
    vert_seps_orig = [
        (
            max(0, min(orig_w - 1, int(round(sx0 * out_stride / scale_x)))),
            max(0, min(orig_h - 1, int(round(sy0 * out_stride / scale_y)))),
            max(1, min(orig_w, int(round((sx1 + 1) * out_stride / scale_x)))),
            max(1, min(orig_h, int(round((sy1 + 1) * out_stride / scale_y)))),
        )
        for sx0, sy0, sx1, sy1 in vert_seps_grid
    ]
    ink_vert_seps_orig = list(vert_seps_orig)
    v_gutters_orig: list[dict[str, float]] = []
    paper_p88: float | None = None
    if page_gray is not None:
        if page_gray.ndim == 2 and page_gray.size > 0:
            paper_p88 = _fast_uint8_percentile(page_gray, 88.0)
        eff_vert_seps_grid = list(vert_seps_grid)
        r_barrier, r_seps_grid, r_gutters_orig = detect_ink_vertical_rule_barrier(
            page_gray, p_base, scale_x, scale_y, out_stride, paper_p88=paper_p88
        )
        if r_seps_grid:
            barrier = barrier | r_barrier
            r_boxes_orig = [
                (
                    max(0, min(orig_w - 1, int(round(sx0 * out_stride / scale_x)))),
                    max(0, min(orig_h - 1, int(round(sy0 * out_stride / scale_y)))),
                    max(1, min(orig_w, int(round((sx1 + 1) * out_stride / scale_x)))),
                    max(1, min(orig_h, int(round((sy1 + 1) * out_stride / scale_y)))),
                )
                for sx0, sy0, sx1, sy1 in r_seps_grid
            ]
            vert_seps_orig.extend(r_boxes_orig)
            ink_vert_seps_orig.extend(r_boxes_orig)
            eff_vert_seps_grid.extend(r_seps_grid)
            v_gutters_orig.extend(r_gutters_orig)
        v_barrier, v_seps_grid, vg_orig = detect_virtual_column_gutters(
            page_gray, p_base, scale_x, scale_y, out_stride, eff_vert_seps_grid, paper_p88=paper_p88
        )
        if v_seps_grid:
            barrier = barrier | v_barrier
            vert_seps_orig.extend(
                (
                    max(0, min(orig_w - 1, int(round(sx0 * out_stride / scale_x)))),
                    max(0, min(orig_h - 1, int(round(sy0 * out_stride / scale_y)))),
                    max(1, min(orig_w, int(round((sx1 + 1) * out_stride / scale_x)))),
                    max(1, min(orig_h, int(round((sy1 + 1) * out_stride / scale_y)))),
                )
                for sx0, sy0, sx1, sy1 in v_seps_grid
            )
            v_gutters_orig.extend(vg_orig)

    # Optional 12th channel (page_frame) suppresses desk / adjacent-page FPs outside the folio.
    # Guarded so a degenerate/empty map (<10% coverage) disables gating instead of wiping the page.
    frame_gate = np.ones((gh, gw), dtype=bool)
    if region_probs.shape[0] > PAGE_FRAME_CHANNEL_IDX:
        pf = region_probs[PAGE_FRAME_CHANNEL_IDX]
        cand_gate = pf >= 0.35
        if float(cand_gate.mean()) >= 0.10:
            frame_gate = cand_gate

    paired_ends = (p_start >= 0.58) & (p_end >= 0.58)
    base_mask = (p_base >= baseline_thresh) & (~barrier) & frame_gate & ~((p_base < 0.58) & paired_ends)
    labels, n_cc = connected_components_2d(base_mask)

    rubric_probs = region_probs[RUBRIC_CHANNEL_IDX]
    ornament_probs = region_probs[REGION_CLASSES.index("ornament")]
    line_zone_channels = [0, 1, 2, 3, 4, 5, 8]

    raw_items: list[dict[str, Any]] = []
    for cid in range(1, n_cc + 1):
        ys, xs = np.nonzero(labels == cid)
        if len(ys) < 2:
            continue
        sub_ccs = _split_wide_or_multi_row_component(ys, xs, p_base, p_start, p_end, p_sep=sep_probs)
        for sys_, sxs_ in sub_ccs:
            gw_cc = int(sxs_.max()) - int(sxs_.min()) + 1
            if gw_cc < 2:
                continue
            zone_scores = [float(region_probs[ch, sys_, sxs_].mean()) for ch in line_zone_channels]
            best_pos = int(np.argmax(zone_scores))
            best_zone_score = zone_scores[best_pos]
            orn_score = float(ornament_probs[sys_, sxs_].mean())
            sep_score = float(sep_probs[sys_, sxs_].mean())
            if orn_score >= 0.35 or (orn_score >= 0.28 and orn_score > best_zone_score):
                continue
            if sep_score >= 0.45 and sep_score > best_zone_score:
                continue
            grid_pts = _extract_polyline_from_component(sys_, sxs_, p_base)
            rtype = REGION_CLASSES[line_zone_channels[best_pos]]
            if best_zone_score < 0.15:
                rtype = "paragraph"
            base_score = float(p_base[sys_, sxs_].mean())
            if gw_cc < 3 and rtype not in ("page-number", "drop-capital", "table"):
                continue
            if gw_cc < 4 and base_score < 0.50 and rtype not in ("page-number", "drop-capital", "table"):
                continue

            rub_vals = rubric_probs[sys_, sxs_]
            raw_items.append(
                {
                    "grid_pts": grid_pts,
                    "region_type": rtype,
                    "x0": float(sxs_.min()),
                    "x1": float(sxs_.max() + 1),
                    "y_med": float(np.median(sys_)),
                    "rubric_votes": float(rub_vals.sum()),
                    "rubric_count": int(len(rub_vals)),
                    "base_score": base_score,
                }
            )

    raw_items = _stitch_collinear_baselines(
        raw_items,
        barrier_grid=barrier,
        p_start=p_start,
        p_end=p_end,
        p_sep=sep_probs,
    )

    pre_lines: list[dict[str, Any]] = []
    roof_grid = geom_pred[0]
    desc_grid = geom_pred[1]

    for idx, it in enumerate(raw_items):
        gpts = it["grid_pts"]
        cc_x0 = max(0, min(gw - 1, int(round(it["x0"]))))
        cc_x1 = max(cc_x0, min(gw - 1, int(round(it["x1"])) - 1))
        roofs_orig: list[float] = []
        descs_orig: list[float] = []
        bl_orig: list[tuple[int, int]] = []

        for gx, gy in gpts:
            ix = max(cc_x0, min(cc_x1, int(gx)))
            iy = max(0, min(gh - 1, int(round(gy - 0.5))))
            y_lo = max(0, iy - 1)
            y_hi = min(gh, iy + 2)
            x_lo = max(cc_x0, ix - 1)
            x_hi = min(cc_x1 + 1, ix + 2)
            r_px_in = float(np.max(roof_grid[y_lo:y_hi, x_lo:x_hi])) * geom_scale_px
            d_px_in = float(np.max(desc_grid[y_lo:y_hi, x_lo:x_hi])) * geom_scale_px
            r_px_in = max(4.0, min(128.0, r_px_in))
            d_px_in = max(1.0, min(64.0, d_px_in))

            ox = max(0, min(orig_w - 1, int(round(gx * out_stride / scale_x))))
            oy = max(0, min(orig_h - 1, int(round(gy * out_stride / scale_y))))
            bl_orig.append((ox, oy))
            roofs_orig.append(r_px_in / scale_y)
            descs_orig.append(d_px_in / scale_y)

        for k in range(1, len(bl_orig)):
            if bl_orig[k][0] < bl_orig[k - 1][0]:
                bl_orig[k] = (bl_orig[k - 1][0], bl_orig[k][1])

        roofs_sm = _smooth_1d(roofs_orig, win=3)
        descs_sm = _smooth_1d(descs_orig, win=3)
        xs_l = [p[0] for p in bl_orig]
        ys_l = [p[1] for p in bl_orig]
        x0_o, x1_o = min(xs_l), max(xs_l)
        if (x1_o - x0_o) < 4:
            continue
        if (
            orig_w >= 800
            and it["region_type"] in ("paragraph", "heading")
            and (x1_o - x0_o) < 0.032 * float(orig_w)
            and float(it.get("base_score", 0.0)) < 0.68
        ):
            continue

        pre_lines.append(
            {
                "idx": idx,
                "it": it,
                "bl_orig": bl_orig,
                "roofs_sm": roofs_sm,
                "descs_sm": descs_sm,
                "x0": x0_o,
                "x1": x1_o,
                "y_med": float(np.median(ys_l)),
            }
        )

    if page_gray is not None and v_gutters_orig:
        pre_lines = split_pre_lines_at_virtual_gutters(
            pre_lines, v_gutters_orig, page_gray, orig_w, paper_p88=paper_p88
        )

    pre_lines = _deduplicate_overlapping_baselines(pre_lines)

    # Apply titlo-safe +1.5px roof cushion clamped below the baseline above.
    for i, pl in enumerate(pre_lines):
        min_gap = float(orig_h)
        for j, other in enumerate(pre_lines):
            if i == j:
                continue
            if min(pl["x1"], other["x1"]) - max(pl["x0"], other["x0"]) <= 4:
                continue
            if other["y_med"] < pl["y_med"] - 2.0:
                gap = pl["y_med"] - other["y_med"] - 3.0
                if gap < min_gap:
                    min_gap = gap
        pl["roofs_sm"] = [min(r + 1.5, max(r, min_gap)) for r in pl["roofs_sm"]]

    built_lines: list[dict[str, Any]] = []
    for pl in pre_lines:
        bl_orig = pl["bl_orig"]
        roofs_sm = pl["roofs_sm"]
        descs_sm = pl["descs_sm"]
        it = pl["it"]
        poly = _build_line_polygon(bl_orig, roofs_sm, descs_sm, orig_h)

        built_lines.append(
            {
                "id": f"l_{pl['idx'] + 1:04d}",
                "region_type": it["region_type"],
                "baseline": bl_orig,
                "polygon": poly,
                "roof_pts": roofs_sm,
                "desc_pts": descs_sm,
                "roof_avg": sum(roofs_sm) / float(len(roofs_sm)),
                "desc_avg": sum(descs_sm) / float(len(descs_sm)),
                "x0": pl["x0"],
                "x1": pl["x1"],
                "x_mid": 0.5 * float(pl["x0"] + pl["x1"]),
                "y_med": pl["y_med"],
                "rubric_ratio": float(it["rubric_votes"]) / float(max(1, it["rubric_count"])),
            }
        )

    if page_gray is not None:
        _snap_line_endpoints_to_ink(
            built_lines,
            page_gray=page_gray,
            vert_seps_orig=vert_seps_orig,
            orig_w=orig_w,
            orig_h=orig_h,
            paper_p88=paper_p88,
        )
        built_lines = filter_bleedthrough_ghost_lines(built_lines, page_gray)

    struct_regions: list[dict[str, Any]] = []
    for cls_name in ("drop-capital", "ornament", "separator"):
        ch_idx = REGION_CLASSES.index(cls_name)
        thresh = 0.42 if cls_name == "drop-capital" else 0.48
        cmask = (region_probs[ch_idx] >= thresh) & frame_gate
        clabels, cn = connected_components_2d(cmask)
        for cid in range(1, cn + 1):
            cys, cxs = np.nonzero(clabels == cid)
            if len(cys) < 6:
                continue
            poly = _bbox_from_mask(cys, cxs, scale_x, scale_y, out_stride, orig_w, orig_h)
            bw = poly[1][0] - poly[0][0]
            bh = poly[2][1] - poly[0][1]
            if cls_name == "drop-capital":
                if min(bw, bh) < 18 or max(bw, bh) > int(0.45 * orig_w):
                    continue
            elif max(bw, bh) < 28 or min(bw, bh) < 4:
                continue
            struct_regions.append({"region_type": cls_name, "polygon": poly})

    existing_sep_polys = [
        sr["polygon"] for sr in struct_regions if sr.get("region_type") == "separator"
    ]
    for sx0, sy0, sx1, sy1 in ink_vert_seps_orig:
        if any(
            min(sx1, max(p[0] for p in ep)) > max(sx0, min(p[0] for p in ep))
            and min(sy1, max(p[1] for p in ep)) > max(sy0, min(p[1] for p in ep))
            for ep in existing_sep_polys
        ):
            continue
        struct_regions.append(
            {
                "region_type": "separator",
                "polygon": [(sx0, sy0), (sx1, sy0), (sx1, sy1), (sx0, sy1)],
            }
        )

    is_spread, ordered_lines, regions = _assign_lines_reading_order(
        built_lines,
        page_w=orig_w,
        page_h=orig_h,
        vert_seps_orig=vert_seps_orig,
    )

    return {
        "width": orig_w,
        "height": orig_h,
        "is_spread": is_spread,
        "lines": ordered_lines,
        "regions": regions,
        "structural_regions": struct_regions,
        "vert_separators": ink_vert_seps_orig,
    }


def _should_use_layout_coreml(
    req_device: str,
    power_mode: PowerMode,
    avail_providers: Sequence[str],
    selected_providers: Sequence[str],
) -> bool:
    """Return True when static CoreML MLProgram should accelerate Typolith-Layout on macOS."""
    if sys.platform != "darwin" or req_device == "cpu" or power_mode == "quiet":
        return False
    if "CoreMLExecutionProvider" not in avail_providers:
        return False
    if any(p in selected_providers for p in ("CUDAExecutionProvider", "DmlExecutionProvider")):
        return False
    if _resolve_coreml_mode() == "off":
        return False
    raw_override = os.environ.get("TYPOLITH_LAYOUT_COREML", "").strip().lower()
    if raw_override in {"0", "false", "off", "no"}:
        return False
    if "PYTEST_CURRENT_TEST" in os.environ:
        return raw_override in {"1", "true", "on", "yes"} or _resolve_coreml_mode() == "on"
    return True


def _decompose_hardswish_for_coreml(model: Any) -> Any:
    """Replace ``HardSwish(x)`` with ``x * clip(x + 3, 0, 6) / 6`` for single-partition CoreML."""
    if not any(node.op_type == "HardSwish" for node in model.graph.node):
        return model
    from onnx import helper, numpy_helper

    existing = {init.name for init in model.graph.initializer} | {
        inp.name for inp in model.graph.input
    }
    suffix = 0
    while (
        f"_layout_hs_c3_{suffix}" in existing
        or f"_layout_hs_c0_{suffix}" in existing
        or f"_layout_hs_c6_{suffix}" in existing
    ):
        suffix += 1
    c3 = f"_layout_hs_c3_{suffix}"
    c0 = f"_layout_hs_c0_{suffix}"
    c6 = f"_layout_hs_c6_{suffix}"
    model.graph.initializer.extend(
        [
            numpy_helper.from_array(np.array(3.0, dtype=np.float32), name=c3),
            numpy_helper.from_array(np.array(0.0, dtype=np.float32), name=c0),
            numpy_helper.from_array(np.array(6.0, dtype=np.float32), name=c6),
        ]
    )
    new_nodes = []
    for idx, node in enumerate(model.graph.node):
        if node.op_type == "HardSwish":
            x_name = node.input[0]
            y_name = node.output[0]
            add_out = f"_layout_hs_add_{suffix}_{idx}"
            clip_out = f"_layout_hs_clip_{suffix}_{idx}"
            div_out = f"_layout_hs_div_{suffix}_{idx}"
            new_nodes.append(helper.make_node("Add", [x_name, c3], [add_out]))
            new_nodes.append(helper.make_node("Clip", [add_out, c0, c6], [clip_out]))
            new_nodes.append(helper.make_node("Div", [clip_out, c6], [div_out]))
            new_nodes.append(helper.make_node("Mul", [x_name, div_out], [y_name]))
        else:
            new_nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    return model


def _build_static_layout_coreml_model(
    model_path: Path,
    inp_h: int,
    inp_w: int,
    out_path: Path,
) -> Path:
    """Specialize a layout ONNX graph to static ``(1, 3, inp_h, inp_w)`` with decomposed HardSwish."""
    import onnx
    from onnx import shape_inference

    model = onnx.load(str(model_path), load_external_data=True)
    in_dims = model.graph.input[0].type.tensor_type.shape.dim
    for i, dim_val in enumerate((1, 3, int(inp_h), int(inp_w))):
        if i < len(in_dims):
            in_dims[i].ClearField("dim_param")
            in_dims[i].dim_value = dim_val
    model = _decompose_hardswish_for_coreml(model)
    del model.graph.value_info[:]
    model = shape_inference.infer_shapes(model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(model, str(out_path), save_as_external_data=False)
    return out_path


class OnnxLayoutEngine:
    """Fast local ONNX neural page layout segmenter (Typolith-Layout)."""

    name = "onnx-layout"

    def __init__(
        self,
        model_path: Path | None = None,
        power_mode: PowerMode = "normal",
        baseline_thresh: float = 0.40,
        fallback_to_projection: bool = False,
        device: str = "auto",
    ) -> None:
        if importlib.util.find_spec("onnxruntime") is None:
            raise RuntimeError(
                "onnxruntime is not installed. Install with `pip install 'typolith[onnx]'`."
            )
        resolved = resolve_default_layout_model_path(model_path)
        if resolved is None or not resolved.is_file():
            raise FileNotFoundError(
                "Typolith-Layout ONNX model not found (expected models/typolith_layout_v4.onnx, "
                "models/typolith_layout_v3.onnx, models/typolith_layout_v2.onnx, "
                "models/typolith_layout_v1.onnx, or TYPOLITH_LAYOUT_MODEL)."
            )
        self.model_path = resolved.resolve()
        self.power_mode: PowerMode = power_mode
        self.requested_device = resolve_requested_device(device)
        self.baseline_thresh = float(baseline_thresh)
        self.fallback_to_projection = bool(fallback_to_projection)

        import onnxruntime as ort

        providers = select_onnx_providers(
            ort.get_available_providers(),
            device=self.requested_device,
        )
        self.providers = providers

        st = self.model_path.stat()
        cache_key = (
            str(self.model_path),
            st.st_mtime_ns,
            st.st_size,
            power_mode,
            tuple(providers),
            self.requested_device,
        )
        with _SESSION_CACHE_LOCK:
            cached = _SESSION_CACHE.get(cache_key)
            if cached is not None and isinstance(_SESSION_CACHE, OrderedDict):
                _SESSION_CACHE.move_to_end(cache_key)
        if cached is not None:
            self.session, self.meta = cached
        else:
            intra_threads, inter_threads = resolve_onnx_threads(power_mode)
            has_gpu_ep = any(
                p in providers for p in ("CUDAExecutionProvider", "DmlExecutionProvider")
            )
            eff_intra = min(intra_threads, 4) if (has_gpu_ep or power_mode != "max") else intra_threads
            sess_options = ort.SessionOptions()
            configure_ort_session_options(
                sess_options,
                providers,
                eff_intra,
                inter_threads,
            )
            session = ort.InferenceSession(
                str(self.model_path),
                sess_options=sess_options,
                providers=build_ort_provider_specs(providers, device=self.requested_device, tune_cuda=True),
            )
            meta = _load_layout_meta(self.model_path)
            with _SESSION_CACHE_LOCK:
                existing = _SESSION_CACHE.get(cache_key)
                if existing is not None:
                    if isinstance(_SESSION_CACHE, OrderedDict):
                        _SESSION_CACHE.move_to_end(cache_key)
                    self.session, self.meta = existing
                else:
                    _SESSION_CACHE[cache_key] = (session, meta)
                    while len(_SESSION_CACHE) > _MAX_SESSION_CACHE:
                        if isinstance(_SESSION_CACHE, OrderedDict):
                            _SESSION_CACHE.popitem(last=False)
                        else:
                            _SESSION_CACHE.pop(next(iter(_SESSION_CACHE)))
                    self.session, self.meta = session, meta

        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.max_side = int(self.meta.get("max_side", DEFAULT_MAX_SIDE))
        self.input_multiple = int(self.meta.get("input_multiple", INPUT_MULTIPLE))
        self.out_stride = int(self.meta.get("out_stride", OUT_STRIDE))
        self.geom_scale_px = float(self.meta.get("geom_scale_px", GEOM_SCALE_PX))
        self._model_sha16: str | None = None
        self._coreml_lock = threading.Lock()
        self._coreml_enabled = _should_use_layout_coreml(
            self.requested_device,
            self.power_mode,
            ort.get_available_providers(),
            self.providers,
        )

    def _coreml_cache_key(self, inp_h: int, inp_w: int) -> tuple[Any, ...]:
        st = self.model_path.stat()
        return (
            str(self.model_path),
            st.st_mtime_ns,
            st.st_size,
            int(inp_h),
            int(inp_w),
            _resolve_coreml_compute_units(),
        )

    def _get_coreml_session(self, inp_h: int, inp_w: int) -> Any:
        import onnxruntime as ort

        key = self._coreml_cache_key(inp_h, inp_w)
        with _SESSION_CACHE_LOCK:
            if key in _COREML_LAYOUT_FAILED:
                raise RuntimeError("CoreML layout session previously failed for this shape")
            cached = _COREML_LAYOUT_CACHE.get(key)
            if cached is not None:
                _COREML_LAYOUT_CACHE.move_to_end(key)
                return cached

        with self._coreml_lock:
            with _SESSION_CACHE_LOCK:
                if key in _COREML_LAYOUT_FAILED:
                    raise RuntimeError("CoreML layout session previously failed for this shape")
                cached = _COREML_LAYOUT_CACHE.get(key)
                if cached is not None:
                    _COREML_LAYOUT_CACHE.move_to_end(key)
                    return cached

            if self._model_sha16 is None:
                self._model_sha16 = _file_sha256_prefix(self.model_path)

            cache_dir = _resolve_coreml_cache_root() / f"layout_{self._model_sha16}_{int(inp_h)}x{int(inp_w)}"
            static_onnx = cache_dir / "static.onnx"
            ml_cache_dir = cache_dir / "mlmodelc"
            ml_cache_dir.mkdir(parents=True, exist_ok=True)
            if not static_onnx.is_file():
                _build_static_layout_coreml_model(
                    self.model_path,
                    inp_h=int(inp_h),
                    inp_w=int(inp_w),
                    out_path=static_onnx,
                )

            so = ort.SessionOptions()
            so.intra_op_num_threads = 1
            so.inter_op_num_threads = 1
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            coreml_opts = {
                "ModelFormat": "MLProgram",
                "MLComputeUnits": _resolve_coreml_compute_units(),
                "RequireStaticInputShapes": "1",
                "ModelCacheDirectory": str(ml_cache_dir),
            }
            try:
                cm_sess = ort.InferenceSession(
                    str(static_onnx),
                    sess_options=so,
                    providers=[("CoreMLExecutionProvider", coreml_opts), "CPUExecutionProvider"],
                )
            except Exception:
                with _SESSION_CACHE_LOCK:
                    _COREML_LAYOUT_FAILED.add(key)
                raise

            with _SESSION_CACHE_LOCK:
                _COREML_LAYOUT_CACHE[key] = cm_sess
                while len(_COREML_LAYOUT_CACHE) > _MAX_SESSION_CACHE:
                    _COREML_LAYOUT_CACHE.popitem(last=False)
                return cm_sess

    def runtime_info(self) -> dict[str, Any]:
        """Return resolved backend, model metadata, and actual execution providers."""
        try:
            active_providers = list(self.session.get_providers())
        except Exception:
            active_providers = list(self.providers)
        return {
            "backend": self.name,
            "model_id": str(self.meta.get("model_id") or self.model_path.stem),
            "model_file": self.model_path.name,
            "precision": "fp32",
            "requested_device": self.requested_device,
            "device": _normalize_device_from_providers(active_providers),
            "providers": active_providers,
            "coreml_enabled": bool(self._coreml_enabled),
        }

    @classmethod
    def is_available(cls, model_path: Path | None = None) -> bool:
        if importlib.util.find_spec("onnxruntime") is None:
            return False
        resolved = resolve_default_layout_model_path(model_path)
        return resolved is not None and resolved.is_file()

    def segment_page(
        self,
        image_path: Path,
        page_id: str,
        raise_top_px: int = 52,
        auto_raise_top: bool = True,
        *,
        page_image: Image.Image | None = None,
        filter_noise: bool = False,
    ) -> list[TextRegion]:
        loaded_rgb: Image.Image | None = None
        if page_image is not None:
            if filter_noise:
                loaded_rgb = page_image.convert("RGB")
            page_gray = np.asarray(page_image.convert("L"), dtype=np.uint8)
            tensor, scale_x, scale_y, resized_w, resized_h, orig_w, orig_h = preprocess_page_for_layout(
                page_image,
                max_side=self.max_side,
                multiple=self.input_multiple,
            )
        else:
            with Image.open(image_path) as im:
                if filter_noise:
                    loaded_rgb = im.convert("RGB")
                page_gray = np.asarray(im.convert("L"), dtype=np.uint8)
                tensor, scale_x, scale_y, resized_w, resized_h, orig_w, orig_h = preprocess_page_for_layout(
                    im,
                    max_side=self.max_side,
                    multiple=self.input_multiple,
                )

        raw_outputs: list[Any] | None = None
        if self._coreml_enabled and tensor.ndim == 4:
            inp_h = int(tensor.shape[2])
            inp_w = int(tensor.shape[3])
            try:
                cm_sess = self._get_coreml_session(inp_h, inp_w)
                raw_outputs = cm_sess.run(self.output_names, {self.input_name: tensor})
            except Exception:
                self._coreml_enabled = False
                try:
                    with _SESSION_CACHE_LOCK:
                        _COREML_LAYOUT_FAILED.add(self._coreml_cache_key(inp_h, inp_w))
                except OSError:
                    pass
                raw_outputs = None
        if raw_outputs is None:
            raw_outputs = self.session.run(self.output_names, {self.input_name: tensor})
        line_logits = np.asarray(raw_outputs[0][0], dtype=np.float32)
        geom_pred = np.asarray(raw_outputs[1][0], dtype=np.float32)
        region_logits = np.asarray(raw_outputs[2][0], dtype=np.float32)

        valid_gh = max(1, min(line_logits.shape[1], int(math.ceil(resized_h / float(self.out_stride)))))
        valid_gw = max(1, min(line_logits.shape[2], int(math.ceil(resized_w / float(self.out_stride)))))

        line_probs = _sigmoid(line_logits[:, :valid_gh, :valid_gw])
        geom_crop = geom_pred[:, :valid_gh, :valid_gw]
        region_probs = _sigmoid(region_logits[:, :valid_gh, :valid_gw])

        vec = vectorize_layout(
            line_probs=line_probs,
            geom_pred=geom_crop,
            region_probs=region_probs,
            orig_w=orig_w,
            orig_h=orig_h,
            scale_x=scale_x,
            scale_y=scale_y,
            out_stride=self.out_stride,
            geom_scale_px=self.geom_scale_px,
            baseline_thresh=self.baseline_thresh,
            page_gray=page_gray,
        )

        regions: list[TextRegion] = []
        line_idx = 0
        for reg_idx, reg in enumerate(vec["regions"], start=1):
            built_lines: list[TextLine] = []
            for ln in reg["lines"]:
                line_idx += 1
                baseline = [(int(x), int(y)) for x, y in ln["baseline"]]
                raw_poly = [(int(x), int(y)) for x, y in ln["polygon"]]
                if not auto_raise_top and raise_top_px > 0:
                    poly = raise_polygon_top(
                        raw_poly,
                        baseline,
                        min_above_baseline_px=raise_top_px,
                        image_height=orig_h,
                    )
                else:
                    poly = list(raw_poly)
                built_lines.append(
                    TextLine(
                        id=f"{page_id}_l{line_idx:03d}",
                        reading_order=line_idx - 1,
                        baseline=baseline,
                        polygon=poly,
                        raw_polygon=raw_poly,
                        text="",
                        conf=None,
                        status="ok",
                    )
                )
            if built_lines:
                regions.append(
                    TextRegion(
                        id=f"r{reg_idx}",
                        reading_order=len(regions),
                        region_type=str(reg["region_type"]),
                        polygon=[(int(x), int(y)) for x, y in reg["polygon"]],
                        lines=built_lines,
                    )
                )

        if not regions and self.fallback_to_projection:
            from typolith.engines.layout import ProjectionLayoutEngine

            return ProjectionLayoutEngine().segment_page(
                image_path=image_path,
                page_id=page_id,
                raise_top_px=raise_top_px,
                auto_raise_top=auto_raise_top,
            )

        next_reg = len(regions) + 1
        for sr in vec.get("structural_regions", []):
            regions.append(
                TextRegion(
                    id=f"r{next_reg}",
                    reading_order=len(regions),
                    region_type=str(sr["region_type"]),
                    polygon=[(int(x), int(y)) for x, y in sr["polygon"]],
                    lines=[],
                )
            )
            next_reg += 1

        if filter_noise and loaded_rgb is not None:
            from typolith.engines.noise_filter import filter_noise_regions

            regions, _ = filter_noise_regions(regions, loaded_rgb)

        return regions
