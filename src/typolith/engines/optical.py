"""Local optical CTC recognition via ONNX Runtime and optional Kraken bridge."""

from __future__ import annotations

import atexit
import difflib
import hashlib
import importlib.util
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from typolith.engines.base import OpticalEngine
from typolith.engines.cascade_12in1 import (
    TIER0_MAX_BLANK_AMB,
    TIER0_MIN_CHAR_CONF,
    TIER0_MIN_MARGIN,
    BidirAedRescorer,
    BookRidgeHeadAdapter,
    MondrianConformalGate,
    _norm_unicode,
    align_tier1_words,
    arbitrate_book_m7_line,
    build_stratum_a_features,
    build_stratum_b_features,
    build_tier0_student_spans,
    classify_review_span_severity,
    collect_review_candidates,
    compute_lexical_risk_multiplier,
    decode_ctc_word_metrics,
    extract_center_char_metrics,
    extract_center_span,
    generate_micro_tta_views,
    is_tier0_student_confident,
    measure_crop_contrast,
    needs_edge_expansion,
    normalize_profile_script_homoglyphs,
    recrop_word_window,
    resolve_review_target_cer,
    score_arbiter_candidates,
    select_best_dual_view,
    should_use_full_line_teacher,
    word_spans,
    word_structural_penalty,
)
from typolith.engines.decoder import (
    BlendedCharLM,
    CharNgramLM,
    DecoderMode,
    _to_probs_only,
    compute_structural_penalty,
    ctc_align_char_positions,
    ctc_greedy_decode,
    selective_ctc_decode,
    selective_ctc_decode_detailed,
)
from typolith.engines.geometry import CANONICAL_SPAN_COLORS, coalesce_color_spans, detect_rubric_spans, is_rubric_mask
from typolith.engines.lex_checker import (
    CompactLexicon,
    DocumentLexiconPrior,
    VisualLexicalChecker,
)
from typolith.engines.memory_budget import (
    bucket_line_width,
    is_low_ram_host,
    make_ort_run_options,
    register_session_cache_clearer,
    should_allow_dynamic_int8_on_cpu,
)
from typolith.engines.quantize import (
    build_ort_provider_specs,
    configure_ort_session_options,
    detect_torch_device,
    resolve_cached_int8_model,
    resolve_requested_device,
)
from typolith.engines.preprocess import (
    DEFAULT_RESTORE_MODE,
    RestoreMode,
    build_neighbor_aware_crops,
    crop_masked_line,
    dewarp_baseline_crop,
    enhance_cinnabar_crop,
    flatten_illumination_crop,
    normalize_dark_crop,
    normalize_pale_crop,
    restore_line_crop,
)
from typolith.ir.models import ColorSpan, Hypothesis, LexicalEdit, Page, ReviewSpan, SpanKind, TextLine, TextRegion
from typolith.proofread.book_state import build_pass1_wave2_fields
from typolith.storage.pagexml import read_page_xml, write_page_xml

PowerMode = Literal["quiet", "normal", "max"]
RecognitionMode = Literal["auto", "fast", "quality"]


def compute_alphabet_sha(alphabet: list[str]) -> str:
    """Return a short stable hash identifying the character vocabulary."""
    return hashlib.sha256("\n".join(alphabet).encode("utf-8")).hexdigest()[:16]


class OnnxModelMeta(BaseModel):
    """Sidecar schema stored alongside an exported ONNX optical recognition model."""

    model_id: str
    alphabet: list[str] = Field(min_length=2)
    blank_index: int = Field(default=0, ge=0)
    input_height: int = Field(default=48, gt=0)
    channels: Literal[1, 3] = 1
    mean: float = 0.5
    std: float = Field(default=0.5, gt=0.0)
    input_layout: Literal["NCHW", "NHWC"] = "NCHW"
    normalize_unicode: Literal["NFC", "NFD"] = "NFC"
    max_width: int = Field(default=2048, gt=8)
    invert: bool = False
    pad_x: int = Field(default=0, ge=0)
    pad_y: int = Field(default=0, ge=0)
    pad_value: float | None = None
    pad_mode: Literal["constant", "edge_bg"] = "constant"
    width_multiple: int = Field(default=1, ge=1)
    temperature: float = Field(default=1.0, gt=0.0)
    preferred_batch_size: int | None = Field(default=None, ge=1)
    prefer_coreml: bool | None = None
    int8_model: str | None = None
    auto_int8_cpu: bool = False
    student_model: str | None = None
    skeptic_model: str | None = None
    arbiter_model: str | None = None
    conformal_gate: str | None = None
    crc_target_cer: float = Field(default=0.10, gt=0.0, le=5.0)
    student_escalate_mean_conf: float = Field(default=0.92, ge=0.0, le=1.0)
    student_escalate_min_char_conf: float = Field(default=0.78, ge=0.0, le=1.0)
    student_escalate_max_blank_ambiguity: float = Field(default=1.0, ge=0.0, le=1.0)
    width_buckets: list[int] | None = None
    lexicon_model: str | None = None
    aux_style_labels: list[str] | None = None
    script_profile: str | None = None
    crop_mode: Literal["standard", "neighbor_aware_v2"] | None = None


_COREML_UNFRIENDLY_OPS = frozenset(
    {"Attention", "MultiHeadAttention", "LSTM", "GRU"}
)
_GPU_DEFAULT_BATCH_SIZE = 8
_CUDA_DEFAULT_BATCH_SIZE = 24
_MAX_BATCH_SIZE = 64


def _onnx_has_coreml_unfriendly_ops(model_path: Path) -> bool:
    """Return True when the graph has Attention/LSTM/GRU ops that fall back to CPU on CoreML."""
    try:
        import onnx

        model = onnx.load(str(model_path), load_external_data=False)
        return any(node.op_type in _COREML_UNFRIENDLY_OPS for node in model.graph.node)
    except Exception:
        return False


COREML_WIDTH_BUCKETS: tuple[int, ...] = (256, 384, 512, 640, 768, 1024, 1280, 1536, 1664, 1792, 2048)
_COREML_MIN_AUTO_MODEL_BYTES = 1_000_000
_DEFAULT_COREML_BATCH_SIZE = 1


def _page_has_cinnabar_candidates(rgb_np: np.ndarray) -> bool:
    """Quickly screen a downsampled page image for true cinnabar/rubric ink pixels."""
    if rgb_np.ndim < 3 or rgb_np.shape[2] < 3 or rgb_np.size == 0:
        return False
    from typolith.engines.geometry import is_rubric_mask

    h, w = rgb_np.shape[:2]
    stride = max(2, max(h, w) // 512)
    sub = np.asarray(rgb_np[::stride, ::stride, :3], dtype=np.uint8)
    if sub.size == 0:
        return False
    return int(is_rubric_mask(sub).sum()) >= 3


def _load_page_rgb(
    image_path: Path,
    page_image: Image.Image | None = None,
) -> tuple[Image.Image, np.ndarray]:
    """Load an RGB PIL image and uint8 array, reusing ``page_image`` when provided."""
    if page_image is not None:
        rgb_img = page_image if page_image.mode == "RGB" else page_image.convert("RGB")
        rgb_img.load()
        return rgb_img, np.asarray(rgb_img, dtype=np.uint8)
    with Image.open(image_path) as im:
        rgb_img = im.convert("RGB")
        rgb_img.load()
        return rgb_img, np.asarray(rgb_img, dtype=np.uint8)


def _resolve_coreml_mode() -> Literal["auto", "on", "off"]:
    """Resolve CoreML bucket acceleration mode from ``TYPOLITH_ONNX_USE_COREML``."""
    raw = os.environ.get("TYPOLITH_ONNX_USE_COREML", "").strip().lower()
    if raw in {"0", "false", "off", "no"}:
        return "off"
    if raw in {"1", "true", "on", "yes"}:
        return "on"
    return "auto"


_COREML_COMPUTE_UNIT_ALIASES: dict[str, str] = {
    "all": "ALL",
    "cpuandgpu": "CPUAndGPU",
    "cpuandneuralengine": "CPUAndNeuralEngine",
    "cpuonly": "CPUOnly",
}


def _resolve_coreml_compute_units() -> str:
    """Resolve CoreML compute units from ``TYPOLITH_COREML_COMPUTE_UNITS`` (default ``CPUAndGPU``)."""
    raw = os.environ.get("TYPOLITH_COREML_COMPUTE_UNITS", "").strip()
    if raw:
        canonical = _COREML_COMPUTE_UNIT_ALIASES.get(raw.lower())
        if canonical is not None:
            return canonical
    return "CPUAndGPU"


def _resolve_precision_mode() -> Literal["auto", "fp32", "int8"]:
    """Resolve ONNX model precision mode from ``TYPOLITH_ONNX_PRECISION`` (or ``TYPOLITH_PRECISION``)."""
    raw = (
        os.environ.get("TYPOLITH_ONNX_PRECISION")
        or os.environ.get("TYPOLITH_PRECISION")
        or ""
    ).strip().lower()
    if raw in {"fp32", "float32"}:
        return "fp32"
    if raw in {"int8", "uint8", "quant"}:
        return "int8"
    return "auto"


def _resolve_cascade_aed_enabled() -> bool:
    """Return True when the Bidir AED arbiter is enabled in Stratum-B word windows."""
    raw = os.environ.get("TYPOLITH_CASCADE_AED", "0").strip().lower()
    return raw in {"1", "true", "on", "yes"}


def _resolve_dual_view_restore_enabled() -> bool:
    """Return True when low-contrast dual-view illumination restore second pass is enabled."""
    raw = os.environ.get("TYPOLITH_DUAL_VIEW_RESTORE", "0").strip().lower()
    return raw in {"1", "true", "on", "yes"}


def _resolve_pale_contrast_norm_enabled() -> bool:
    """Return True when single-pass local contrast stretching is enabled for pale line crops."""
    raw = os.environ.get("TYPOLITH_PALE_CONTRAST_NORM", "0").strip().lower()
    return raw in {"1", "true", "on", "yes"}


def _resolve_recognition_mode(mode: str | None) -> RecognitionMode:
    """Normalize explicit recognition mode into ``auto``, ``fast``, or ``quality``."""
    raw = (mode or "auto").strip().lower()
    if raw == "quality":
        return "quality"
    if raw == "fast":
        return "fast"
    return "auto"


_BENCH_WIDTHS_V1: tuple[int, ...] = (192, 256, 320, 384, 448, 512, 576, 640, 320, 448)


def _select_auto_cpu_precision(
    fp32_path: Path,
    int8_path: Path,
    meta: OnnxModelMeta,
    *,
    cpu_providers: list[str],
    eff_intra_threads: int,
    inter_threads: int,
    requested_device: str,
) -> Literal["fp32", "int8"]:
    """Pick ``int8`` on CPU only when a cached micro-benchmark shows >= 5% speedup over ``fp32``."""
    if not should_allow_dynamic_int8_on_cpu():
        return "fp32"
    heuristic: Literal["fp32", "int8"] = (
        "int8"
        if (sys.platform == "darwin" and platform.machine().lower() in {"arm64", "aarch64"})
        else "fp32"
    )
    bench_env = os.environ.get("TYPOLITH_PRECISION_BENCH", "").strip().lower()
    if bench_env in {"0", "false", "off", "no"} or (
        "PYTEST_CURRENT_TEST" in os.environ and bench_env not in {"1", "true", "on", "yes"}
    ):
        return heuristic

    try:
        import onnxruntime as ort

        fp32_st = fp32_path.stat()
        int8_st = int8_path.stat()
        cache_key = (
            f"{sys.platform}|{platform.machine().lower()}|{ort.__version__}|"
            f"{fp32_path.name}|{fp32_st.st_size}|{int8_st.st_size}|{int(eff_intra_threads)}"
        )
    except Exception:
        return heuristic

    cache_override = os.environ.get("TYPOLITH_PRECISION_CACHE", "").strip()
    cache_path = (
        Path(cache_override)
        if cache_override
        else (Path.home() / ".cache" / "typolith" / "precision_bench_v1.json")
    )
    cached_data: dict[str, str] = {}
    if cache_path.is_file():
        try:
            loaded = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cached_data = {str(k): str(v) for k, v in loaded.items()}
        except (OSError, json.JSONDecodeError):
            cached_data = {}
    cached_choice = cached_data.get(cache_key)
    if cached_choice == "int8":
        return "int8"
    if cached_choice == "fp32":
        return "fp32"

    def _time_cpu_model(model_file: Path) -> float:
        so = ort.SessionOptions()
        configure_ort_session_options(so, cpu_providers, eff_intra_threads, inter_threads)
        sess = ort.InferenceSession(
            str(model_file),
            sess_options=so,
            providers=build_ort_provider_specs(cpu_providers, device=requested_device, tune_cuda=True),
        )
        in_name = sess.get_inputs()[0].name
        out_name = sess.get_outputs()[0].name
        ch = int(meta.channels)
        ih = int(meta.input_height)
        is_nchw = meta.input_layout == "NCHW"
        dummies = {
            w: (
                np.zeros((1, ch, ih, w), dtype=np.float32)
                if is_nchw
                else np.zeros((1, ih, w, ch), dtype=np.float32)
            )
            for w in set(_BENCH_WIDTHS_V1)
        }
        for warm_w in (192, 320):
            sess.run([out_name], {in_name: dummies[warm_w]})
        t0 = time.perf_counter()
        for bw in _BENCH_WIDTHS_V1:
            sess.run([out_name], {in_name: dummies[bw]})
        return (time.perf_counter() - t0) * 1000.0 / float(len(_BENCH_WIDTHS_V1))

    try:
        fp32_ms = _time_cpu_model(fp32_path)
        int8_ms = _time_cpu_model(int8_path)
        decision: Literal["fp32", "int8"] = "int8" if int8_ms < fp32_ms * 0.95 else "fp32"
    except Exception:
        return heuristic

    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cached_data[cache_key] = decision
        tmp_path = cache_path.with_suffix(".tmp")
        tmp_path.write_text(
            json.dumps(cached_data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, cache_path)
    except OSError:
        pass
    return decision


def _select_auto_coreml_backend(
    model_path: Path,
    meta: OnnxModelMeta,
    *,
    cpu_session: Any,
    active_precision: Literal["fp32", "int8"],
    eff_intra_threads: int,
    buckets: tuple[int, ...],
    get_coreml_session_fn: Callable[[int], tuple[Any, int, str, str]],
) -> bool:
    """Pick CoreML only when a cached micro-benchmark beats CPU by >= 10%, else keep CPU."""
    if not buckets:
        return False
    bench_env = os.environ.get("TYPOLITH_COREML_BENCH", "").strip().lower()
    if bench_env in {"0", "false", "off", "no"} or (
        "PYTEST_CURRENT_TEST" in os.environ and bench_env not in {"1", "true", "on", "yes"}
    ):
        return active_precision != "int8"

    try:
        import onnxruntime as ort

        st = model_path.stat()
        compute_units = _resolve_coreml_compute_units()
        cache_key = (
            f"{sys.platform}|{platform.machine().lower()}|{ort.__version__}|"
            f"{compute_units}|{model_path.name}|{st.st_size}|{active_precision}|{int(eff_intra_threads)}"
        )
    except Exception:
        return False

    cache_override = os.environ.get("TYPOLITH_COREML_BENCH_CACHE", "").strip()
    cache_path = (
        Path(cache_override)
        if cache_override
        else (Path.home() / ".cache" / "typolith" / "coreml_bench_v1.json")
    )
    cached_data: dict[str, str] = {}
    if cache_path.is_file():
        try:
            loaded = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cached_data = {str(k): str(v) for k, v in loaded.items()}
        except (OSError, json.JSONDecodeError):
            cached_data = {}
    cached_choice = cached_data.get(cache_key)
    if cached_choice == "coreml":
        return True
    if cached_choice == "cpu":
        return False

    bw = min(buckets, key=lambda b: abs(int(b) - 512))
    ch = int(meta.channels)
    ih = int(meta.input_height)
    dummy = (
        np.zeros((1, ch, ih, bw), dtype=np.float32)
        if meta.input_layout == "NCHW"
        else np.zeros((1, ih, bw, ch), dtype=np.float32)
    )

    try:
        cpu_in = cpu_session.get_inputs()[0].name
        cpu_out = cpu_session.get_outputs()[0].name
        cpu_session.run([cpu_out], {cpu_in: dummy})
        t0 = time.perf_counter()
        for _ in range(5):
            cpu_session.run([cpu_out], {cpu_in: dummy})
        cpu_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

        cm_sess, _, cm_in, cm_out = get_coreml_session_fn(bw)
        cm_sess.run([cm_out], {cm_in: dummy})
        t1 = time.perf_counter()
        for _ in range(5):
            cm_sess.run([cm_out], {cm_in: dummy})
        cm_ms = (time.perf_counter() - t1) * 1000.0 / 5.0

        decision = "coreml" if cm_ms < cpu_ms * 0.90 else "cpu"
    except Exception:
        return False

    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cached_data[cache_key] = decision
        tmp_path = cache_path.with_suffix(".tmp")
        tmp_path.write_text(
            json.dumps(cached_data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, cache_path)
    except OSError:
        pass
    return decision == "coreml"


def _resolve_safe_sidecar_path(
    model_path: Path,
    rel: str | None,
    fallback_suffixes: tuple[str, ...],
) -> Path | None:
    """Resolve a path-safe sidecar beside ``model_path`` rejecting directory escapes."""
    base_dir = model_path.parent.resolve()
    rel_clean = (rel or "").strip()
    if rel_clean:
        try:
            cand = (base_dir / rel_clean).resolve()
        except (OSError, ValueError):
            return None
        if cand == base_dir or not cand.is_relative_to(base_dir):
            return None
        return cand if cand.is_file() else None
    for sfx in fallback_suffixes:
        comp = model_path.with_name(f"{model_path.stem}{sfx}")
        if comp.is_file():
            return comp
        full = model_path.with_suffix(model_path.suffix + sfx)
        if full.is_file():
            return full
    return None


def resolve_companion_int8_path(model_path: Path, meta: OnnxModelMeta) -> Path | None:
    """Locate a safe companion INT8 ONNX model beside ``model_path``."""
    return _resolve_safe_sidecar_path(model_path, meta.int8_model, (".int8.onnx",))


def resolve_companion_student_path(model_path: Path, meta: OnnxModelMeta) -> Path | None:
    """Locate a safe companion distilled student ONNX model beside ``model_path``."""
    return _resolve_safe_sidecar_path(model_path, meta.student_model, (".student.onnx", ".student_bigru.onnx"))


def resolve_companion_skeptic_path(model_path: Path, meta: OnnxModelMeta) -> Path | None:
    """Locate a safe companion orthogonal skeptic ONNX model beside ``model_path``."""
    return _resolve_safe_sidecar_path(model_path, meta.skeptic_model, (".skeptic_conv.onnx", ".skeptic.onnx"))


def resolve_companion_arbiter_path(model_path: Path, meta: OnnxModelMeta) -> Path | None:
    """Locate a safe companion bidir AED arbiter ONNX model beside ``model_path``."""
    return _resolve_safe_sidecar_path(model_path, meta.arbiter_model, (".aed.int8.onnx", ".aed.onnx"))


def resolve_companion_gate_path(model_path: Path, meta: OnnxModelMeta) -> Path | None:
    """Locate a safe companion Mondrian conformal gate JSON beside ``model_path``."""
    return _resolve_safe_sidecar_path(model_path, meta.conformal_gate, (".gate.json",))


def resolve_companion_lexicon_path(model_path: Path, meta: OnnxModelMeta) -> Path | None:
    """Locate a safe companion lexicon table beside ``model_path``."""
    return _resolve_safe_sidecar_path(
        model_path, meta.lexicon_model, (".lexicon.tsv.gz", ".lexicon.tsv")
    )


def _resolve_coreml_batch_size() -> int:
    """Resolve CoreML bucket batch size from ``TYPOLITH_COREML_BATCH_SIZE`` (default 1)."""
    raw = os.environ.get("TYPOLITH_COREML_BATCH_SIZE", "").strip()
    if not raw:
        return _DEFAULT_COREML_BATCH_SIZE
    try:
        return max(1, min(8, int(raw)))
    except ValueError:
        return _DEFAULT_COREML_BATCH_SIZE


def _resolve_decoder_mode(has_char_lm: bool = False) -> DecoderMode:
    """Resolve CTC decoding mode from ``TYPOLITH_CTC_DECODER`` (greedy by default unless LM loaded)."""
    raw = os.environ.get("TYPOLITH_CTC_DECODER", "").strip().lower()
    if raw in {"greedy", "off", "0"}:
        return "greedy"
    if raw in {"beam", "always"}:
        return "beam"
    if raw == "auto":
        return "auto"
    return "auto" if has_char_lm else "greedy"


def resolve_char_lm_path(model_path: Path) -> Path | None:
    """Locate optional companion character n-gram LM archive beside an ONNX model."""
    for cand in (
        model_path.with_name(f"{model_path.stem}.charlm.json.gz"),
        model_path.with_suffix(model_path.suffix + ".charlm.json.gz"),
    ):
        if cand.is_file():
            return cand
    return None


def _pick_coreml_bucket(width: int, buckets: tuple[int, ...] = COREML_WIDTH_BUCKETS) -> int | None:
    """Return the smallest width bucket >= width, or None if width exceeds all buckets."""
    for bucket in buckets:
        if width <= bucket:
            return bucket
    return None


def _compute_line_pad_value(meta: OnnxModelMeta) -> float:
    """Compute exact normalized fill value matching blank paper background."""
    if meta.pad_value is not None:
        return float(meta.pad_value)
    return ((0.0 if meta.invert else 1.0) - float(meta.mean)) / float(meta.std)


def _same_tensor_prep_meta(a: OnnxModelMeta, b: OnnxModelMeta) -> bool:
    """Return True when two models share identical line tensor preprocessing parameters."""
    return (
        a.input_height == b.input_height
        and a.channels == b.channels
        and a.mean == b.mean
        and a.std == b.std
        and a.input_layout == b.input_layout
        and a.max_width == b.max_width
        and a.invert == b.invert
        and a.pad_x == b.pad_x
        and a.pad_y == b.pad_y
        and a.pad_value == b.pad_value
        and getattr(a, "pad_mode", "constant") == getattr(b, "pad_mode", "constant")
        and a.width_multiple == b.width_multiple
    )


def _compute_tensor_content_span(
    crop_w: int,
    crop_h: int,
    meta: OnnxModelMeta,
) -> tuple[float, float]:
    """Compute normalized ``[start, end]`` of unpadded crop inside the padded input tensor."""
    scale = float(meta.input_height) / float(max(1, crop_h))
    target_w = max(8, min(meta.max_width, int(round(crop_w * scale))))
    pad_x = int(meta.pad_x)
    right_extra = 0
    if meta.width_multiple > 1:
        padded_w = target_w + 2 * pad_x
        rem = padded_w % meta.width_multiple
        if rem != 0:
            right_extra = meta.width_multiple - rem
    total_w = float(max(1, target_w + 2 * pad_x + right_extra))
    return (float(pad_x) / total_w, float(pad_x + target_w) / total_w)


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


def prepare_onnx_line_tensor(
    crop: Image.Image,
    meta: OnnxModelMeta,
    *,
    rubric_preprocess: Literal["auto", "off", "cinnabar"] = "auto",
    normalize_dark: bool = False,
    restore_scan: RestoreMode = DEFAULT_RESTORE_MODE,
) -> np.ndarray:
    """Preprocess a cropped text line PIL image into a 4D float32 ONNX input tensor."""
    work_crop, _ = restore_line_crop(crop, mode=restore_scan)
    if restore_scan == "off" and _resolve_pale_contrast_norm_enabled():
        work_crop, _ = normalize_pale_crop(work_crop)
    if rubric_preprocess == "cinnabar" or (rubric_preprocess == "auto" and meta.channels == 1):
        work_crop, _ = enhance_cinnabar_crop(work_crop, mode=rubric_preprocess)
    if normalize_dark:
        work_crop, _ = normalize_dark_crop(work_crop)
    mode = "L" if meta.channels == 1 else "RGB"
    converted = work_crop if work_crop.mode == mode else work_crop.convert(mode)
    cw, ch = converted.size
    target_h = meta.input_height
    scale = float(target_h) / float(max(1, ch))
    target_w = max(8, min(meta.max_width, int(round(cw * scale))))
    resized = converted.resize((target_w, target_h), Image.Resampling.BILINEAR)
    u8 = np.asarray(resized, dtype=np.uint8)
    arr = u8.astype(np.float32) / np.float32(255.0)
    if meta.invert:
        arr = np.float32(1.0) - arr
    mean_f = float(meta.mean)
    std_f = float(meta.std)
    arr = (arr - mean_f) / std_f
    pad_x = int(meta.pad_x)
    pad_y = int(meta.pad_y)
    right_extra = 0
    if meta.width_multiple > 1:
        padded_w = target_w + 2 * pad_x
        rem = padded_w % meta.width_multiple
        if rem != 0:
            right_extra = meta.width_multiple - rem
    if pad_x > 0 or pad_y > 0 or right_extra > 0:
        pad_mode = getattr(meta, "pad_mode", "constant")
        if pad_mode == "edge_bg" and arr.size > 0:
            if meta.channels == 1:
                v = _u8_percentile_linear(u8, 80.0) / 255.0
                if meta.invert:
                    v = 1.0 - v
                fill_val = float((v - mean_f) / std_f)
                arr = np.pad(arr, ((pad_y, pad_y), (pad_x, pad_x + right_extra)), mode="constant", constant_values=fill_val)
            else:
                n_ch = arr.shape[2]
                bg_vals = []
                for c in range(n_ch):
                    vc = _u8_percentile_linear(u8[:, :, c], 80.0) / 255.0
                    if meta.invert:
                        vc = 1.0 - vc
                    bg_vals.append((vc - mean_f) / std_f)
                bg_vec = np.asarray(bg_vals, dtype=np.float32)
                out_h = arr.shape[0] + 2 * pad_y
                out_w = arr.shape[1] + 2 * pad_x + right_extra
                padded = np.empty((out_h, out_w, n_ch), dtype=np.float32)
                padded[:, :, :] = bg_vec[None, None, :]
                padded[pad_y : pad_y + arr.shape[0], pad_x : pad_x + arr.shape[1], :] = arr
                arr = padded
        else:
            fill = _compute_line_pad_value(meta)
            pad_spec = (
                ((pad_y, pad_y), (pad_x, pad_x + right_extra))
                if meta.channels == 1
                else ((pad_y, pad_y), (pad_x, pad_x + right_extra), (0, 0))
            )
            arr = np.pad(arr, pad_spec, mode="constant", constant_values=fill)
    if meta.channels == 1:
        if meta.input_layout == "NCHW":
            return arr[np.newaxis, np.newaxis, :, :]
        return arr[np.newaxis, :, :, np.newaxis]
    if meta.input_layout == "NCHW":
        return np.transpose(arr, (2, 0, 1))[np.newaxis, :, :, :]
    return arr[np.newaxis, :, :, :]


def _normalize_device_from_providers(providers: list[str]) -> str:
    for p in providers:
        if p == "CUDAExecutionProvider":
            return "cuda"
        if p == "DmlExecutionProvider":
            return "directml"
        if p == "OpenVINOExecutionProvider":
            return "openvino"
        if p == "CoreMLExecutionProvider":
            return "coreml"
    return "cpu"


def select_onnx_providers(
    available: list[str] | None = None,
    device: str | None = None,
) -> list[str]:
    """Order ONNX Runtime execution providers from compatible accelerators to CPU.

    CoreMLExecutionProvider is excluded by default for dynamic-shape CPU sessions
    because variable-width CTC crops trigger per-width CoreML subgraph recompilation
    stalls on macOS; bucketed static CoreML sessions are managed separately, or set
    ``TYPOLITH_ONNX_USE_COREML=1`` to include CoreML directly.
    """
    if available is None:
        import onnxruntime as ort

        available = list(ort.get_available_providers())

    req_device = resolve_requested_device(device)
    if req_device == "cpu":
        if "CPUExecutionProvider" in available:
            return ["CPUExecutionProvider"]
        return list(available)

    preferred = [
        "CUDAExecutionProvider",
        "DmlExecutionProvider",
        "OpenVINOExecutionProvider",
        "CPUExecutionProvider",
    ]
    if _resolve_coreml_mode() == "on":
        preferred.insert(0, "CoreMLExecutionProvider")
    if req_device.startswith("cuda") and "CUDAExecutionProvider" in preferred:
        preferred = ["CUDAExecutionProvider", *[p for p in preferred if p != "CUDAExecutionProvider"]]
    chosen = [p for p in preferred if p in available]
    if "CPUExecutionProvider" not in chosen and "CPUExecutionProvider" in available:
        chosen.append("CPUExecutionProvider")
    return chosen or [p for p in available if p != "CoreMLExecutionProvider"] or list(available)


def _resolve_coreml_cache_root() -> Path:
    """Resolve a writable directory for cached static ONNX graphs and CoreML bundles."""
    env_dir = os.environ.get("TYPOLITH_COREML_CACHE_DIR", "").strip()
    candidates = [
        Path(env_dir) if env_dir else (Path.home() / ".cache" / "typolith" / "coreml"),
        Path(tempfile.gettempdir()) / "typolith_coreml_cache",
    ]
    for cand in candidates:
        try:
            cand.mkdir(parents=True, exist_ok=True)
            probe = cand / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            return cand
        except OSError:
            continue
    return Path(tempfile.gettempdir()) / "typolith_coreml_cache"


def _file_sha256_prefix(path: Path, length: int = 16) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()[:length]


def _build_coreml_static_model(
    model_path: Path,
    bucket_w: int,
    input_height: int,
    channels: int,
    input_layout: str,
    cpu_session: Any,
    out_path: Path,
    batch_size: int = 1,
) -> tuple[Path, int]:
    """Specialize a dynamic-width CTC ONNX graph to a static shape for single-partition CoreML."""
    import onnx
    import onnxruntime as ort
    from onnx import helper, numpy_helper, shape_inference

    bs = max(1, int(batch_size))
    static_shape = (
        (bs, channels, input_height, bucket_w)
        if input_layout == "NCHW"
        else (bs, input_height, bucket_w, channels)
    )
    input_name = cpu_session.get_inputs()[0].name
    output_names = [o.name for o in cpu_session.get_outputs()]
    dummy_x = np.zeros(static_shape, dtype=np.float32)
    dummy_outs = [np.asarray(o) for o in cpu_session.run(output_names, {input_name: dummy_x})]
    out_shape = [int(d) for d in dummy_outs[0].shape]
    out_t = out_shape[1] if len(out_shape) >= 3 else out_shape[0]

    model = onnx.load(str(model_path), load_external_data=True)
    in_dims = model.graph.input[0].type.tensor_type.shape.dim
    for i, dim_val in enumerate(static_shape):
        if i < len(in_dims):
            in_dims[i].ClearField("dim_param")
            in_dims[i].dim_value = int(dim_val)
    for out_idx, d_out in enumerate(dummy_outs):
        if out_idx >= len(model.graph.output):
            break
        out_dims = model.graph.output[out_idx].type.tensor_type.shape.dim
        for i, dim_val in enumerate(int(d) for d in d_out.shape):
            if i < len(out_dims):
                out_dims[i].ClearField("dim_param")
                out_dims[i].dim_value = dim_val

    del model.graph.value_info[:]
    model = shape_inference.infer_shapes(model)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        pre_fold = tmp_root / "pre_fold.onnx"
        post_fold = tmp_root / "post_fold.onnx"
        onnx.save_model(model, str(pre_fold), save_as_external_data=False)

        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        so.optimized_model_filepath = str(post_fold)
        ort.InferenceSession(str(pre_fold), sess_options=so, providers=["CPUExecutionProvider"])
        folded = onnx.load(str(post_fold), load_external_data=True)

    opset_ver = max(
        (int(op.version) for op in folded.opset_import if op.domain in {"", "ai.onnx"}),
        default=17,
    )
    if opset_ver >= 13:
        inits = {init.name: numpy_helper.to_array(init) for init in folded.graph.initializer}
        const_vals: dict[str, np.ndarray] = {}
        for node in folded.graph.node:
            if node.op_type == "Constant":
                for attr in node.attribute:
                    if attr.name == "value":
                        const_vals[node.output[0]] = numpy_helper.to_array(attr.t)

        new_nodes = []
        extra_inits = []
        for idx, node in enumerate(folded.graph.node):
            if node.op_type == "Gather" and len(node.input) >= 2:
                axis = 0
                for attr in node.attribute:
                    if attr.name == "axis":
                        axis = int(attr.i)
                idx_name = node.input[1]
                idx_val = inits.get(idx_name, const_vals.get(idx_name))
                if idx_val is not None and idx_val.ndim == 0:
                    k = int(idx_val.item())
                    s_name = f"_coreml_slice_start_{idx}"
                    e_name = f"_coreml_slice_end_{idx}"
                    a_name = f"_coreml_slice_axes_{idx}"
                    sl_out = f"_coreml_slice_out_{idx}"
                    extra_inits.append(numpy_helper.from_array(np.array([k], dtype=np.int64), name=s_name))
                    extra_inits.append(numpy_helper.from_array(np.array([k + 1], dtype=np.int64), name=e_name))
                    extra_inits.append(numpy_helper.from_array(np.array([axis], dtype=np.int64), name=a_name))
                    new_nodes.append(
                        helper.make_node("Slice", [node.input[0], s_name, e_name, a_name], [sl_out], name=f"_coreml_sl_{idx}")
                    )
                    new_nodes.append(
                        helper.make_node("Squeeze", [sl_out, a_name], list(node.output), name=f"_coreml_sq_{idx}")
                    )
                    continue
            new_nodes.append(node)

        del folded.graph.node[:]
        folded.graph.node.extend(new_nodes)
        folded.graph.initializer.extend(extra_inits)

    del folded.graph.value_info[:]
    folded = shape_inference.infer_shapes(folded)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    onnx.save_model(folded, str(tmp_out), save_as_external_data=False)
    tmp_out.replace(out_path)
    return out_path, int(out_t)


_PERF_CORE_COUNT_CACHE: tuple[int, int] | None = None


def _default_cpu_cores(*, prefer_perf_cores: bool = False) -> int:
    """Return physical performance cores on macOS when requested, respecting os.cpu_count()."""
    global _PERF_CORE_COUNT_CACHE
    logical_now = max(1, int(os.cpu_count() or 4))
    if not prefer_perf_cores:
        return logical_now
    if _PERF_CORE_COUNT_CACHE is not None:
        cached_logical, cached_perf = _PERF_CORE_COUNT_CACHE
        if logical_now == cached_logical:
            return cached_perf
        return logical_now
    if sys.platform == "darwin":
        try:
            proc_log = subprocess.run(
                ["sysctl", "-n", "hw.ncpu"],
                capture_output=True,
                text=True,
                timeout=1.0,
            )
            proc_perf = subprocess.run(
                ["sysctl", "-n", "hw.perflevel0.physicalcpu"],
                capture_output=True,
                text=True,
                timeout=1.0,
            )
            if proc_log.returncode == 0 and proc_perf.returncode == 0:
                real_logical = int(proc_log.stdout.strip())
                perf_cores = int(proc_perf.stdout.strip())
                if real_logical >= 1 and perf_cores >= 1:
                    eff_perf = min(perf_cores, real_logical)
                    _PERF_CORE_COUNT_CACHE = (real_logical, eff_perf)
                    return eff_perf if logical_now == real_logical else logical_now
        except Exception:
            pass
    _PERF_CORE_COUNT_CACHE = (logical_now, logical_now)
    return logical_now


def resolve_onnx_threads(
    power_mode: PowerMode = "normal",
    cpu_count: int | None = None,
) -> tuple[int, int]:
    """Resolve (intra_op_num_threads, inter_op_num_threads) for an ONNX Runtime power mode."""
    cores = max(
        1,
        int(
            cpu_count
            if cpu_count is not None
            else _default_cpu_cores(prefer_perf_cores=(power_mode == "max"))
        ),
    )
    if power_mode == "quiet":
        intra = 1 if cores <= 3 else min(2, max(1, cores // 4))
        return (intra, 1)
    if power_mode == "normal":
        return (max(1, cores // 2), 1)
    if power_mode == "max":
        inter = 1 if cores <= 4 else min(2, max(1, cores // 4))
        return (cores, inter)
    raise ValueError(f"Unknown power_mode: {power_mode!r}")


def resolve_onnx_line_workers(
    power_mode: PowerMode = "normal",
    cpu_count: int | None = None,
) -> tuple[int, int]:
    """Resolve (line_workers, intra_op_num_threads) for parallel ONNX CTC line inference."""
    cores = max(
        1,
        int(
            cpu_count
            if cpu_count is not None
            else _default_cpu_cores(prefer_perf_cores=(power_mode == "max"))
        ),
    )
    if power_mode == "quiet":
        intra, _ = resolve_onnx_threads("quiet", cpu_count=cores)
        return (1, intra)
    if power_mode == "normal":
        workers = max(1, (cores * 3) // 4) if cores >= 4 else max(1, cores // 2)
        return (workers, 1)
    if power_mode == "max":
        return (cores, 1)
    raise ValueError(f"Unknown power_mode: {power_mode!r}")


_OPTICAL_SESSION_CACHE: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
_OPTICAL_SESSION_CACHE_LOCK = threading.Lock()
_OPTICAL_SESSION_CACHE_MAX = 12

_COREML_BUCKET_CACHE: OrderedDict[tuple[Any, ...], tuple[Any, int, str, str]] = OrderedDict()
_COREML_BUCKET_CACHE_LOCK = threading.Lock()
_COREML_BUCKET_CACHE_MAX = 32

_OPTICAL_POOLS: dict[int, ThreadPoolExecutor] = {}
_OPTICAL_POOLS_LOCK = threading.Lock()


def _get_optical_pool(max_workers: int) -> ThreadPoolExecutor:
    """Return a shared bounded ThreadPoolExecutor keyed by ``max_workers``."""
    workers = max(1, int(max_workers))
    with _OPTICAL_POOLS_LOCK:
        pool = _OPTICAL_POOLS.get(workers)
        if pool is None or getattr(pool, "_shutdown", False):
            pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix=f"typolith-opt-{workers}")
            _OPTICAL_POOLS[workers] = pool
        return pool


def _shutdown_optical_pools() -> None:
    with _OPTICAL_POOLS_LOCK:
        pools = list(_OPTICAL_POOLS.values())
        _OPTICAL_POOLS.clear()
    for pool in pools:
        try:
            pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass


atexit.register(_shutdown_optical_pools)


def clear_optical_session_cache() -> None:
    """Clear cached ONNX Runtime CPU and CoreML optical inference sessions."""
    with _OPTICAL_SESSION_CACHE_LOCK:
        _OPTICAL_SESSION_CACHE.clear()
    with _COREML_BUCKET_CACHE_LOCK:
        _COREML_BUCKET_CACHE.clear()


def _clear_optical_session_cache_count() -> int:
    with _OPTICAL_SESSION_CACHE_LOCK:
        cpu_count = len(_OPTICAL_SESSION_CACHE)
        _OPTICAL_SESSION_CACHE.clear()
    with _COREML_BUCKET_CACHE_LOCK:
        cm_count = len(_COREML_BUCKET_CACHE)
        _COREML_BUCKET_CACHE.clear()
    return cpu_count + cm_count


register_session_cache_clearer(_clear_optical_session_cache_count)


def resolve_model_meta_path(model_path: Path, meta_path: Path | None = None) -> Path:
    """Resolve sidecar `.typolith-model.json` metadata path for an `.onnx` file."""
    if meta_path is not None:
        return meta_path
    stem_candidate = model_path.with_name(f"{model_path.stem}.typolith-model.json")
    if stem_candidate.is_file():
        return stem_candidate
    full_candidate = model_path.with_suffix(model_path.suffix + ".typolith-model.json")
    if full_candidate.is_file():
        return full_candidate
    return stem_candidate


def _crop_masked_line(rgb_image: Image.Image, line: TextLine, pad_x: int | None = None) -> Image.Image:
    return crop_masked_line(rgb_image, line, pad_x=pad_x)


def _upsert_optical_hypothesis(line: TextLine, text: str, conf: float, model_id: str) -> None:
    preserved = [h for h in line.hypotheses if h.source not in {"optical", "optical_alt"}]
    opt = Hypothesis(source="optical", text=text, conf=round(conf, 4), model_id=model_id)
    line.hypotheses = [opt, *preserved]


def _extract_optical_hypothesis(line: TextLine) -> Hypothesis | None:
    for hyp in line.hypotheses:
        if hyp.source == "optical":
            return hyp
    return None


def arbitrate_optical_lines(
    original_lines: list[TextLine],
    primary_lines: list[TextLine],
    secondary_lines: list[TextLine],
    *,
    low_conf_threshold: float = 0.85,
    auto_verify_agree: bool = False,
    auto_verify_min_conf: float = 0.90,
) -> tuple[list[TextLine], dict[str, Any]]:
    """Combine primary and secondary optical predictions line-by-line via strict NFC equality."""
    by_primary = {ln.id: ln for ln in primary_lines}
    by_secondary = {ln.id: ln for ln in secondary_lines}

    merged_lines: list[TextLine] = []
    agreed = 0
    disagreed = 0
    auto_verified = 0
    skipped_verified = 0
    primary_model: str | None = None
    secondary_model: str | None = None

    for orig in original_lines:
        if orig.status == "verified":
            skipped_verified += 1
            merged_lines.append(orig)
            continue

        la = by_primary.get(orig.id, orig)
        lb = by_secondary.get(orig.id, orig)

        hyp_a = _extract_optical_hypothesis(la)
        hyp_b = _extract_optical_hypothesis(lb)
        text_a = unicodedata.normalize("NFC", hyp_a.text if hyp_a is not None else la.text)
        text_b = unicodedata.normalize("NFC", hyp_b.text if hyp_b is not None else lb.text)
        conf_a = float(
            hyp_a.conf if (hyp_a is not None and hyp_a.conf is not None) else (la.conf or 0.0)
        )
        conf_b = float(
            hyp_b.conf if (hyp_b is not None and hyp_b.conf is not None) else (lb.conf or 0.0)
        )
        if primary_model is None and hyp_a is not None and hyp_a.model_id:
            primary_model = hyp_a.model_id
        if secondary_model is None and hyp_b is not None and hyp_b.model_id:
            secondary_model = hyp_b.model_id

        opt_a = Hypothesis(
            source="optical",
            text=text_a,
            conf=round(conf_a, 4),
            model_id=hyp_a.model_id if hyp_a is not None else None,
        )
        opt_b = Hypothesis(
            source="optical_alt",
            text=text_b,
            conf=round(conf_b, 4),
            model_id=hyp_b.model_id if hyp_b is not None else None,
        )
        preserved = [
            h
            for h in orig.hypotheses
            if h.source not in {"active", "optical", "optical_alt"}
        ]

        merged = la.model_copy(deep=True)
        merged.hypotheses = [opt_a, opt_b, *preserved]

        norm_a = text_a.strip()
        norm_b = text_b.strip()
        if not norm_a and not norm_b:
            merged.text = ""
            merged.conf = 0.0
            merged.status = "low_conf"
        elif norm_a == norm_b:
            agreed += 1
            merged.text = text_a
            merged.conf = round(max(conf_a, conf_b), 4)
            if (
                auto_verify_agree
                and conf_a >= auto_verify_min_conf
                and conf_b >= auto_verify_min_conf
                and la.status != "low_conf"
                and lb.status != "low_conf"
            ):
                merged.status = "verified"
                auto_verified += 1
            elif conf_a < low_conf_threshold and conf_b < low_conf_threshold:
                merged.status = "low_conf"
            else:
                merged.status = "ok"
        else:
            disagreed += 1
            merged.text = text_a
            merged.conf = round(min(conf_a, conf_b), 4)
            merged.status = "disagree"

        merged_lines.append(merged)

    report = {
        "total": len(original_lines),
        "agreed": agreed,
        "disagreed": disagreed,
        "auto_verified": auto_verified,
        "skipped_verified": skipped_verified,
        "primary_model": primary_model,
        "secondary_model": secondary_model,
    }
    return merged_lines, report


class OnnxCtcOpticalEngine:
    """Fast local optical line recognizer powered by ONNX Runtime."""

    name = "onnx-ctc"

    def __init__(
        self,
        model_path: Path,
        meta_path: Path | None = None,
        power_mode: PowerMode = "normal",
        device: str = "auto",
        _allow_student: bool = True,
        cascade_mode: str | None = None,
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "onnxruntime is not installed. Install with `pip install 'typolith[onnx]'`."
            ) from exc

        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")

        resolved_meta = resolve_model_meta_path(self.model_path, meta_path)
        if not resolved_meta.is_file():
            raise FileNotFoundError(f"ONNX model metadata not found: {resolved_meta}")
        self.meta = OnnxModelMeta.model_validate_json(resolved_meta.read_text(encoding="utf-8"))

        line_workers, intra_threads = resolve_onnx_line_workers(power_mode)
        inter_threads = 1
        self.power_mode: PowerMode = power_mode
        self.requested_device = resolve_requested_device(device)
        self.line_workers = line_workers
        self.intra_op_num_threads = intra_threads
        self.inter_op_num_threads = inter_threads

        self.providers = select_onnx_providers(ort.get_available_providers(), device=self.requested_device)
        cpu_providers = [p for p in self.providers if p != "CoreMLExecutionProvider"] or [
            "CPUExecutionProvider"
        ]
        resolved_model = self.model_path.resolve()
        st = resolved_model.stat()
        self._model_stat = (str(resolved_model), st.st_mtime_ns, st.st_size)

        precision_mode = _resolve_precision_mode()
        has_gpu_ep = any(p in cpu_providers for p in ("CUDAExecutionProvider", "DmlExecutionProvider"))
        has_openvino = "OpenVINOExecutionProvider" in cpu_providers
        eff_intra_threads = min(4, max(1, (os.cpu_count() or 4) // 2)) if has_gpu_ep else intra_threads

        active_model_path = resolved_model
        self.precision: Literal["fp32", "int8"] = "fp32"
        if not has_gpu_ep and precision_mode != "fp32":
            int8_cand = resolve_companion_int8_path(resolved_model, self.meta)
            if int8_cand is None and (
                precision_mode == "int8"
                or (
                    precision_mode == "auto"
                    and self.meta.auto_int8_cpu
                    and not has_openvino
                )
            ):
                try:
                    int8_cand = resolve_cached_int8_model(resolved_model)
                except Exception:
                    int8_cand = None
            if int8_cand is not None:
                if precision_mode == "int8":
                    active_model_path = int8_cand
                    self.precision = "int8"
                elif not has_openvino:
                    chosen_prec = _select_auto_cpu_precision(
                        resolved_model,
                        int8_cand,
                        self.meta,
                        cpu_providers=cpu_providers,
                        eff_intra_threads=eff_intra_threads,
                        inter_threads=inter_threads,
                        requested_device=self.requested_device,
                    )
                    if chosen_prec == "int8":
                        active_model_path = int8_cand
                        self.precision = "int8"

        def _load_or_get_session(model_file: Path) -> Any:
            model_resolved = model_file.resolve()
            active_st = model_resolved.stat()
            cache_key = (
                str(model_resolved),
                active_st.st_mtime_ns,
                active_st.st_size,
                eff_intra_threads,
                inter_threads,
                tuple(cpu_providers),
                self.requested_device,
            )
            with _OPTICAL_SESSION_CACHE_LOCK:
                cached_sess = _OPTICAL_SESSION_CACHE.get(cache_key)
                if cached_sess is not None:
                    _OPTICAL_SESSION_CACHE.move_to_end(cache_key)
                    return cached_sess
            sess_options = ort.SessionOptions()
            configure_ort_session_options(sess_options, cpu_providers, eff_intra_threads, inter_threads)
            created = ort.InferenceSession(
                str(model_resolved),
                sess_options=sess_options,
                providers=build_ort_provider_specs(cpu_providers, device=self.requested_device, tune_cuda=True),
            )
            with _OPTICAL_SESSION_CACHE_LOCK:
                existing = _OPTICAL_SESSION_CACHE.get(cache_key)
                if existing is not None:
                    _OPTICAL_SESSION_CACHE.move_to_end(cache_key)
                    return existing
                _OPTICAL_SESSION_CACHE[cache_key] = created
                while len(_OPTICAL_SESSION_CACHE) > _OPTICAL_SESSION_CACHE_MAX:
                    _OPTICAL_SESSION_CACHE.popitem(last=False)
                return created

        if active_model_path != resolved_model:
            try:
                session = _load_or_get_session(active_model_path)
            except Exception:
                active_model_path = resolved_model
                self.precision = "fp32"
                session = _load_or_get_session(resolved_model)
        else:
            session = _load_or_get_session(resolved_model)

        self.session = session
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        coreml_mode = _resolve_coreml_mode()
        avail_providers = list(ort.get_available_providers())
        configured_buckets = (
            tuple(sorted({int(b) for b in self.meta.width_buckets if int(b) > 0}))
            if self.meta.width_buckets
            else COREML_WIDTH_BUCKETS
        )
        self._model_sha16: str | None = None
        self._coreml_init_lock = threading.Lock()
        self._coreml_buckets = tuple(
            b
            for b in configured_buckets
            if b <= self.meta.max_width and b % max(1, int(self.meta.width_multiple)) == 0
        )
        coreml_base_ok = (
            self.requested_device != "cpu"
            and power_mode != "quiet"
            and "CoreMLExecutionProvider" in avail_providers
            and not has_gpu_ep
            and bool(self._coreml_buckets)
        )
        if not coreml_base_ok:
            self._coreml_enabled = False
        elif coreml_mode == "on":
            self._coreml_enabled = True
        elif (
            coreml_mode == "auto"
            and sys.platform == "darwin"
            and st.st_size >= _COREML_MIN_AUTO_MODEL_BYTES
        ):
            if self.meta.prefer_coreml is False:
                self._coreml_enabled = False
            elif self.meta.prefer_coreml is True and self.precision != "int8":
                self._coreml_enabled = True
            elif self.meta.prefer_coreml is None and _onnx_has_coreml_unfriendly_ops(resolved_model):
                self._coreml_enabled = False
            else:
                self._coreml_enabled = _select_auto_coreml_backend(
                    resolved_model,
                    self.meta,
                    cpu_session=self.session,
                    active_precision=self.precision,
                    eff_intra_threads=eff_intra_threads,
                    buckets=self._coreml_buckets,
                    get_coreml_session_fn=lambda bw: self._get_coreml_bucket_session(bw, batch_size=1),
                )
        else:
            self._coreml_enabled = False
        self._has_gpu_ep = has_gpu_ep
        inp_shape = list(self.session.get_inputs()[0].shape)
        self._dynamic_batch = bool(inp_shape) and (
            inp_shape[0] is None or isinstance(inp_shape[0], str)
        )
        self._batch_rejected = False
        self._coreml_batch_size = _resolve_coreml_batch_size()
        self.char_lm: CharNgramLM | None = None
        lm_path = resolve_char_lm_path(resolved_model)
        if lm_path is not None:
            try:
                self.char_lm = CharNgramLM.load(lm_path)
            except Exception:
                self.char_lm = None
        self._decoder_mode: DecoderMode = _resolve_decoder_mode(has_char_lm=self.char_lm is not None)
        self.lexicon: CompactLexicon | None = None
        lex_path = resolve_companion_lexicon_path(resolved_model, self.meta)
        if lex_path is not None:
            try:
                self.lexicon = CompactLexicon.load(lex_path)
            except Exception:
                self.lexicon = None
        self.has_aux_style_head: bool = bool(
            len(self.session.get_outputs()) >= 2 and self.meta.aux_style_labels
        )
        self.has_enc_feat_output: bool = any(
            o.name == "enc_feat" for o in self.session.get_outputs()[1:]
        )
        self.last_cascade_stats: dict[str, int] | None = None
        self.last_pass1_line_records: dict[str, dict[str, Any]] = {}
        self.last_aux_styled_line_ids: set[str] = set()
        self._student_engine: OnnxCtcOpticalEngine | None = None
        self._skeptic_engine: OnnxCtcOpticalEngine | None = None
        self._arbiter: BidirAedRescorer | None = None
        self._conformal_gate: MondrianConformalGate | None = None
        self._last_min_char_confs: dict[str, float] = {}
        self._last_max_blank_ambiguities: dict[str, float] = {}
        book_adapt_env = os.environ.get("TYPOLITH_BOOK_ADAPT", "0").strip().lower()
        self._book_adapter: BookRidgeHeadAdapter | None = (
            BookRidgeHeadAdapter(
                vocab_size=len(self.meta.alphabet),
                blank_index=self.meta.blank_index,
            )
            if (self.has_enc_feat_output and book_adapt_env in {"1", "true", "on", "yes"})
            else None
        )
        cascade_env = (
            str(cascade_mode)
            if cascade_mode is not None
            else os.environ.get("TYPOLITH_CASCADE_MODE", "")
        ).strip().lower()
        if _allow_student and cascade_env not in {"off", "0", "false"}:
            stu_path = resolve_companion_student_path(resolved_model, self.meta)
            if stu_path is not None and stu_path.resolve() != resolved_model:
                try:
                    self._student_engine = OnnxCtcOpticalEngine(
                        model_path=stu_path,
                        power_mode=power_mode,
                        device=self.requested_device,
                        _allow_student=False,
                    )
                except Exception:
                    self._student_engine = None
            skep_path = resolve_companion_skeptic_path(resolved_model, self.meta)
            if skep_path is not None and skep_path.resolve() != resolved_model:
                try:
                    self._skeptic_engine = OnnxCtcOpticalEngine(
                        model_path=skep_path,
                        power_mode=power_mode,
                        device=self.requested_device,
                        _allow_student=False,
                    )
                except Exception:
                    self._skeptic_engine = None
            arb_path = (
                resolve_companion_arbiter_path(resolved_model, self.meta)
                if _resolve_cascade_aed_enabled()
                else None
            )
            if arb_path is not None and arb_path.resolve() != resolved_model:
                try:
                    self._arbiter = BidirAedRescorer(
                        model_path=arb_path,
                        intra_threads=eff_intra_threads,
                        device=self.requested_device,
                    )
                except Exception:
                    self._arbiter = None
            gate_path = resolve_companion_gate_path(resolved_model, self.meta)
            if gate_path is not None:
                try:
                    self._conformal_gate = MondrianConformalGate.from_json(
                        gate_path,
                        target_cer=float(self.meta.crc_target_cer),
                    )
                except Exception:
                    self._conformal_gate = None

    def runtime_info(self) -> dict[str, Any]:
        """Return resolved backend, model metadata, and actual execution providers."""
        try:
            active_providers = list(self.session.get_providers())
        except Exception:
            active_providers = list(self.providers)
        info: dict[str, Any] = {
            "backend": self.name,
            "model_id": self.meta.model_id,
            "model_file": self.model_path.name,
            "precision": self.precision,
            "requested_device": self.requested_device,
            "device": _normalize_device_from_providers(active_providers),
            "providers": active_providers,
            "coreml_enabled": bool(self._coreml_enabled),
            "is_12in1": bool(self._student_engine is not None or self._skeptic_engine is not None),
            "aed_enabled": bool(self._arbiter is not None),
        }
        if self._student_engine is not None:
            info["student_providers"] = list(self._student_engine.providers)
        if self._skeptic_engine is not None:
            info["skeptic_providers"] = list(self._skeptic_engine.providers)
        if self._arbiter is not None:
            info["arbiter_providers"] = list(getattr(self._arbiter, "providers", []))
        return info

    def _get_coreml_bucket_session(
        self,
        bucket_w: int,
        batch_size: int = 1,
    ) -> tuple[Any, int, str, str]:
        import onnxruntime as ort

        bs = max(1, int(batch_size))
        model_str, mtime_ns, size_bytes = self._model_stat
        cache_key = (model_str, mtime_ns, size_bytes, int(bucket_w), bs)
        with _COREML_BUCKET_CACHE_LOCK:
            cached = _COREML_BUCKET_CACHE.get(cache_key)
            if cached is not None:
                _COREML_BUCKET_CACHE.move_to_end(cache_key)
                return cached

        with self._coreml_init_lock:
            with _COREML_BUCKET_CACHE_LOCK:
                cached = _COREML_BUCKET_CACHE.get(cache_key)
                if cached is not None:
                    _COREML_BUCKET_CACHE.move_to_end(cache_key)
                    return cached

            if self._model_sha16 is None:
                self._model_sha16 = _file_sha256_prefix(Path(model_str))

            suffix = "" if bs == 1 else f"_b{bs}"
            bucket_dir = _resolve_coreml_cache_root() / f"{self._model_sha16}_w{int(bucket_w)}{suffix}"
            static_onnx = bucket_dir / "static.onnx"
            meta_file = bucket_dir / "bucket.json"
            ml_cache_dir = bucket_dir / "mlmodelc"
            ml_cache_dir.mkdir(parents=True, exist_ok=True)

            out_t = 0
            if static_onnx.is_file() and meta_file.is_file():
                try:
                    info = json.loads(meta_file.read_text(encoding="utf-8"))
                    out_t = int(info.get("out_t", 0))
                except Exception:
                    out_t = 0

            if not static_onnx.is_file() or out_t <= 0:
                _, out_t = _build_coreml_static_model(
                    Path(model_str),
                    bucket_w=int(bucket_w),
                    input_height=self.meta.input_height,
                    channels=self.meta.channels,
                    input_layout=self.meta.input_layout,
                    cpu_session=self.session,
                    out_path=static_onnx,
                    batch_size=bs,
                )
                meta_file.write_text(json.dumps({"out_t": out_t, "batch_size": bs}) + "\n", encoding="utf-8")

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
            cm_sess = ort.InferenceSession(
                str(static_onnx),
                sess_options=so,
                providers=[("CoreMLExecutionProvider", coreml_opts), "CPUExecutionProvider"],
            )
            cm_in = cm_sess.get_inputs()[0].name
            cm_out = cm_sess.get_outputs()[0].name
            entry = (cm_sess, out_t, cm_in, cm_out)
            with _COREML_BUCKET_CACHE_LOCK:
                _COREML_BUCKET_CACHE[cache_key] = entry
                while len(_COREML_BUCKET_CACHE) > _COREML_BUCKET_CACHE_MAX:
                    _COREML_BUCKET_CACHE.popitem(last=False)
            return entry

    def _prepare_tensor(
        self,
        crop: Image.Image,
        *,
        rubric_preprocess: Literal["auto", "off", "cinnabar"] = "auto",
        normalize_dark: bool = False,
        restore_scan: RestoreMode = DEFAULT_RESTORE_MODE,
    ) -> np.ndarray:
        return prepare_onnx_line_tensor(
            crop,
            self.meta,
            rubric_preprocess=rubric_preprocess,
            normalize_dark=normalize_dark,
            restore_scan=restore_scan,
        )

    def _run_logits(self, tensor: np.ndarray) -> np.ndarray:
        """Run optical inference on CoreML bucket if enabled, falling back cleanly to CPU."""
        if self._coreml_enabled:
            w_axis = 3 if self.meta.input_layout == "NCHW" else 2
            orig_w = int(tensor.shape[w_axis])
            bucket_w = _pick_coreml_bucket(orig_w, self._coreml_buckets)
            if bucket_w is not None:
                try:
                    cm_sess, out_t, cm_in, cm_out = self._get_coreml_bucket_session(bucket_w)
                    if orig_w < bucket_w:
                        pad_widths = [(0, 0)] * tensor.ndim
                        pad_widths[w_axis] = (0, bucket_w - orig_w)
                        if getattr(self.meta, "pad_mode", "constant") == "edge_bg":
                            padded = np.pad(tensor, pad_widths, mode="edge")
                        else:
                            padded = np.pad(
                                tensor,
                                pad_widths,
                                mode="constant",
                                constant_values=_compute_line_pad_value(self.meta),
                            )
                    else:
                        padded = tensor
                    raw = np.asarray(cm_sess.run([cm_out], {cm_in: padded})[0], dtype=np.float32)
                    orig_t = max(1, min(out_t, int(round(orig_w * out_t / bucket_w))))
                    if raw.ndim >= 3:
                        return raw[:, :orig_t, :]
                    return raw[:orig_t, :]
                except Exception:
                    self._coreml_enabled = False

        w_axis = 3 if self.meta.input_layout == "NCHW" else 2
        ten_w = int(tensor.shape[w_axis]) if tensor.ndim >= 4 else 0
        if ten_w >= 2048:
            try:
                outputs = self.session.run(
                    [self.output_name],
                    {self.input_name: tensor},
                    run_options=make_ort_run_options(shrink_arena=True),
                )
            except TypeError:
                outputs = self.session.run([self.output_name], {self.input_name: tensor})
        else:
            outputs = self.session.run([self.output_name], {self.input_name: tensor})
        return np.asarray(outputs[0], dtype=np.float32)

    def _uses_neighbor_aware_crop(self) -> bool:
        """Return True when the loaded optical pack expects neighbor-aware v2 cropping."""
        if self.meta.crop_mode == "neighbor_aware_v2":
            return True
        if self.meta.crop_mode == "standard":
            return False
        profile = (self.meta.script_profile or "").strip().lower()
        if profile in ("cu_early_print", "acad_dict", "acad-dict"):
            return True
        model_id = (self.meta.model_id or "").lower()
        return any(
            tok in model_id
            for tok in (
                "early_cyrillic",
                "early-cyrillic",
                "cu_early_print",
            )
        )

    def _has_active_book_adapter(self) -> bool:
        """Return True when a calibrated non-noop book adapter is ready on Teacher enc_feat."""
        return bool(
            self._book_adapter is not None
            and self._book_adapter.is_ready
            and float(self._book_adapter.blend_alpha) > 0.0
            and self.has_enc_feat_output
        )

    def _aux_style_output_names(self, session: Any | None = None) -> list[str]:
        """Return ``[primary_logits, aux_style_logits]`` skipping any intermediate ``enc_feat`` output."""
        sess = self.session if session is None else session
        outs = list(sess.get_outputs())
        if not outs:
            return [self.output_name]
        primary = outs[0].name
        aux = [o.name for o in outs[1:] if o.name != "enc_feat"][:1]
        return [primary, *aux]

    def _run_outputs(self, tensor: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """Run inference returning primary CTC logits and optional aux style logits."""
        use_book_adapter = self._has_active_book_adapter()
        if use_book_adapter:
            assert self._book_adapter is not None
            aux_names = (
                [
                    o.name
                    for o in self.session.get_outputs()[1:]
                    if o.name != "enc_feat"
                ][:1]
                if self.has_aux_style_head
                else []
            )
            req_names = [self.output_name, "enc_feat", *aux_names]
            outs = self.session.run(req_names, {self.input_name: tensor})
            raw_logits = np.asarray(outs[0], dtype=np.float32)
            enc_feat = np.asarray(outs[1], dtype=np.float32)
            logits = self._book_adapter.adapt_logits(enc_feat, raw_logits)
            style_logits = (
                np.asarray(outs[2], dtype=np.float32)
                if (aux_names and len(outs) >= 3)
                else None
            )
            return logits, style_logits

        if self.has_aux_style_head:
            if self._coreml_enabled:
                w_axis = 3 if self.meta.input_layout == "NCHW" else 2
                orig_w = int(tensor.shape[w_axis])
                bucket_w = _pick_coreml_bucket(orig_w, self._coreml_buckets)
                if bucket_w is not None:
                    try:
                        cm_sess, out_t, cm_in, _ = self._get_coreml_bucket_session(bucket_w)
                        out_names = self._aux_style_output_names(cm_sess)
                        if orig_w < bucket_w:
                            pad_widths = [(0, 0)] * tensor.ndim
                            pad_widths[w_axis] = (0, bucket_w - orig_w)
                            if getattr(self.meta, "pad_mode", "constant") == "edge_bg":
                                padded = np.pad(tensor, pad_widths, mode="edge")
                            else:
                                padded = np.pad(
                                    tensor,
                                    pad_widths,
                                    mode="constant",
                                    constant_values=_compute_line_pad_value(self.meta),
                                )
                        else:
                            padded = tensor
                        outs = cm_sess.run(out_names, {cm_in: padded})
                        orig_t = max(1, min(out_t, int(round(orig_w * out_t / bucket_w))))
                        raw0 = np.asarray(outs[0], dtype=np.float32)
                        logits = raw0[:, :orig_t, :] if raw0.ndim >= 3 else raw0[:orig_t, :]
                        style_logits: np.ndarray | None = None
                        if len(outs) >= 2:
                            raw1 = np.asarray(outs[1], dtype=np.float32)
                            style_logits = raw1[:, :orig_t, :] if raw1.ndim >= 3 else raw1[:orig_t, :]
                        return logits, style_logits
                    except Exception:
                        self._coreml_enabled = False
            out_names = self._aux_style_output_names()
            outs = self.session.run(out_names, {self.input_name: tensor})
            logits = np.asarray(outs[0], dtype=np.float32)
            style_logits = np.asarray(outs[1], dtype=np.float32) if len(outs) >= 2 else None
            return logits, style_logits
        return self._run_logits(tensor), None

    def _run_teacher_with_enc(self, tensor: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """Run Teacher session returning ``(logits, enc_feat)`` when ``enc_feat`` output is present."""
        if self.has_enc_feat_output:
            outs = self.session.run([self.output_name, "enc_feat"], {self.input_name: tensor})
            logits = np.asarray(outs[0], dtype=np.float32)
            enc_feat = np.asarray(outs[1], dtype=np.float32) if len(outs) >= 2 else None
            return logits, enc_feat
        return self._run_logits(tensor), None

    @property
    def book_adapter(self) -> BookRidgeHeadAdapter | None:
        """Optional zero-gradient analytical book adapter backed by Teacher ``enc_feat``."""
        return self._book_adapter

    def model_adapter_fingerprint(self) -> dict[str, Any]:
        """Return compatibility fingerprint matching persisted book adapters to this model."""
        return {
            "model_name": self.model_path.name,
            "vocab_size": len(self.meta.alphabet),
            "blank_index": int(self.meta.blank_index),
            "alphabet_sha": compute_alphabet_sha(self.meta.alphabet),
            "has_enc_feat": bool(self.has_enc_feat_output),
        }

    def load_book_adapter_file(self, path: str | Path) -> bool:
        """Load a persisted book adapter from disk if compatible with this model."""
        if self._book_adapter is None or not self.has_enc_feat_output:
            return False
        try:
            loaded, extra_meta = BookRidgeHeadAdapter.load(path)
        except Exception:
            return False
        fp = self.model_adapter_fingerprint()
        if loaded.vocab_size != fp["vocab_size"] or loaded.blank_index != fp["blank_index"]:
            return False
        saved_sha = extra_meta.get("alphabet_sha")
        if saved_sha and str(saved_sha) != str(fp["alphabet_sha"]):
            return False
        self._book_adapter = loaded
        return True

    def save_book_adapter_file(
        self,
        path: str | Path,
        *,
        extra_meta: dict[str, Any] | None = None,
    ) -> Path:
        """Save the active book adapter atomically alongside compatibility metadata."""
        if self._book_adapter is None:
            raise RuntimeError("This model does not support optical book adaptation")
        merged_meta = {**self.model_adapter_fingerprint(), **(dict(extra_meta) if extra_meta else {})}
        return self._book_adapter.save(path, extra_meta=merged_meta)

    def extract_teacher_features_for_crop(
        self,
        crop: Image.Image,
        *,
        rubric_preprocess: Literal["auto", "off", "cinnabar"] = "auto",
        normalize_dark: bool = False,
        restore_scan: RestoreMode = "off",
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Run base Teacher session returning ``(logits_2d, enc_feat_2d)`` when ``enc_feat`` is available."""
        if not self.has_enc_feat_output:
            return None
        ten = self._prepare_tensor(
            crop,
            rubric_preprocess=rubric_preprocess,
            normalize_dark=normalize_dark,
            restore_scan=restore_scan,
        )
        raw_logits, enc_feat = self._run_teacher_with_enc(ten)
        if enc_feat is None:
            return None
        lg_2d = np.asarray(raw_logits[0] if raw_logits.ndim == 3 else raw_logits, dtype=np.float32)
        ef_2d = np.asarray(enc_feat[0] if enc_feat.ndim == 3 else enc_feat, dtype=np.float32)
        return lg_2d, ef_2d

    def reset_book_adapter(self) -> None:
        """Reset accumulated book adaptation statistics when switching books."""
        if self._book_adapter is not None:
            self._book_adapter.reset()

    def recompute_book_adapter(self) -> bool:
        """Recompute the analytical book adapter head from accumulated frames."""
        if self._book_adapter is None:
            return False
        return self._book_adapter.recompute()

    def observe_verified_crop(
        self,
        crop: Image.Image,
        verified_text: str,
        *,
        weight: float = 4.0,
        error_weight_mult: float | None = None,
        line_id: str | None = None,
        rubric_preprocess: Literal["auto", "off", "cinnabar"] = "auto",
        normalize_dark: bool = False,
        restore_scan: RestoreMode = "off",
        recompute: bool = True,
    ) -> int:
        """Feed one human-verified line crop into the analytical book adapter."""
        if self._book_adapter is None or not verified_text.strip():
            return 0
        ten = self._prepare_tensor(
            crop,
            rubric_preprocess=rubric_preprocess,
            normalize_dark=normalize_dark,
            restore_scan=restore_scan,
        )
        raw_logits, enc_feat = self._run_teacher_with_enc(ten)
        if enc_feat is None:
            return 0
        observed = self._book_adapter.observe_ctc_aligned(
            enc_feat,
            raw_logits,
            text=verified_text,
            alphabet=self.meta.alphabet,
            normalize_unicode=self.meta.normalize_unicode,
            weight=weight,
            is_verified=True,
            error_weight_mult=error_weight_mult,
            line_id=line_id,
        )
        if observed > 0 and recompute:
            self._book_adapter.recompute()
        return observed

    def _collect_raw_outputs_for_crops(
        self,
        items: list[tuple[int, TextLine]],
        crops_by_id: dict[str, Image.Image],
        *,
        rubric_preprocess: Literal["auto", "off", "cinnabar"],
        normalize_dark: bool,
        restore_scan: RestoreMode,
        precomputed_tensors: dict[str, tuple[np.ndarray, tuple[float, float]]] | None = None,
        max_workers: int | None = None,
    ) -> dict[str, tuple[np.ndarray, np.ndarray | None, tuple[float, float]]]:
        """Run raw ONNX/CoreML inference over ``items`` returning ``{line_id: (logits, aux, x_span)}``."""
        if not items:
            return {}
        eff_workers = (
            self.line_workers
            if max_workers is None
            else max(1, min(self.line_workers, int(max_workers)))
        )
        missing_prep: list[tuple[int, TextLine, Image.Image]] = []
        prepared_map: dict[str, tuple[int, TextLine, np.ndarray, tuple[float, float]]] = {}
        for idx, line in items:
            cached_t = precomputed_tensors.get(line.id) if precomputed_tensors is not None else None
            if cached_t is not None:
                prepared_map[line.id] = (idx, line, cached_t[0], cached_t[1])
            else:
                crop = crops_by_id[line.id]
                crop.load()
                missing_prep.append((idx, line, crop))

        if missing_prep:
            def _prep_item(entry: tuple[int, TextLine, Image.Image]) -> tuple[int, TextLine, np.ndarray, tuple[float, float]]:
                idx, line, crop = entry
                x_span = _compute_tensor_content_span(crop.size[0], crop.size[1], self.meta)
                ten = self._prepare_tensor(
                    crop,
                    rubric_preprocess=rubric_preprocess,
                    normalize_dark=normalize_dark,
                    restore_scan=restore_scan,
                )
                return idx, line, ten, x_span

            if len(missing_prep) >= 8 and eff_workers > 1:
                for res_item in _get_optical_pool(min(4, eff_workers)).map(_prep_item, missing_prep):
                    prepared_map[res_item[1].id] = res_item
            else:
                for entry in missing_prep:
                    res_item = _prep_item(entry)
                    prepared_map[res_item[1].id] = res_item

        prepared = [prepared_map[line.id] for _, line in items]

        use_book_adapter = self._has_active_book_adapter()
        results: dict[str, tuple[np.ndarray, np.ndarray | None, tuple[float, float]]] = {}
        if not use_book_adapter and self._coreml_enabled and self._coreml_batch_size > 1:
            w_axis = 3 if self.meta.input_layout == "NCHW" else 2
            by_bucket: dict[int, list[tuple[int, TextLine, np.ndarray, tuple[float, float]]]] = {}
            cpu_overflow: list[tuple[int, TextLine, np.ndarray, tuple[float, float]]] = []
            for it in prepared:
                bw = _pick_coreml_bucket(int(it[2].shape[w_axis]), self._coreml_buckets)
                if bw is None:
                    cpu_overflow.append(it)
                else:
                    by_bucket.setdefault(bw, []).append(it)
            try:
                bs_target = self._coreml_batch_size
                for bw in sorted(by_bucket):
                    grp = by_bucket[bw]
                    for pos in range(0, len(grp), bs_target):
                        chunk = grp[pos : pos + bs_target]
                        chunk_bs = bs_target if len(chunk) >= 3 else 1
                        if chunk_bs == 1 and len(chunk) > 1:
                            for sub in chunk:
                                lg, aux_lg = self._run_outputs_batch_coreml([sub[2]], bucket_w=bw, batch_size=1)[0]
                                results[sub[1].id] = (lg, aux_lg, sub[3])
                        else:
                            pairs = self._run_outputs_batch_coreml([c[2] for c in chunk], bucket_w=bw, batch_size=chunk_bs)
                            for c_it, (lg, aux_lg) in zip(chunk, pairs):
                                results[c_it[1].id] = (lg, aux_lg, c_it[3])
                cpu_outs_names = [o.name for o in self.session.get_outputs()[:2]] if self.has_aux_style_head else [self.output_name]
                for _, line, ten, x_span in cpu_overflow:
                    cpu_outs = self.session.run(cpu_outs_names, {self.input_name: ten})
                    lg = np.asarray(cpu_outs[0], dtype=np.float32)
                    aux_lg = np.asarray(cpu_outs[1], dtype=np.float32) if (self.has_aux_style_head and len(cpu_outs) >= 2) else None
                    results[line.id] = (lg, aux_lg, x_span)
                return results
            except Exception:
                self._coreml_enabled = False
                results.clear()

        batch_size = (
            self._resolve_batch_size()
            if (self._dynamic_batch and not self._coreml_enabled and not use_book_adapter)
            else 1
        )
        if batch_size > 1 and len(prepared) > 1:
            ordered = sorted(prepared, key=lambda item: (-int(item[2].shape[-1]), item[0]))
            outs_all = self._run_outputs_batch([it[2] for it in ordered], batch_size)
            if len(outs_all) == len(ordered):
                for (_, line, _, x_span), (lg, aux_lg) in zip(ordered, outs_all):
                    results[line.id] = (lg, aux_lg, x_span)
                return results

        run_workers = min(2, eff_workers) if self._coreml_enabled else eff_workers
        if run_workers > 1 and len(prepared) > 1:
            scheduled = sorted(prepared, key=lambda item: (-int(item[2].shape[-1]), item[0]))

            def _run_one(item: tuple[int, TextLine, np.ndarray, tuple[float, float]]) -> tuple[str, np.ndarray, np.ndarray | None, tuple[float, float]]:
                _, ln, ten, xs = item
                lg, aux_lg = self._run_outputs(ten)
                return ln.id, lg, aux_lg, xs

            for lid, lg, aux_lg, xs in _get_optical_pool(min(run_workers, len(scheduled))).map(_run_one, scheduled):
                results[lid] = (lg, aux_lg, xs)
            return results

        for _, line, ten, x_span in prepared:
            lg, aux_lg = self._run_outputs(ten)
            results[line.id] = (lg, aux_lg, x_span)
        return results

    def _recognize_lines_book_adapter_direct(
        self,
        *,
        out: list[TextLine | None],
        pending_items: list[tuple[int, TextLine]],
        crops_by_id: dict[str, Image.Image],
        rgb_np: np.ndarray,
        low_conf_threshold: float,
        effective_detect_rubric: bool,
        effective_rubric_preprocess: Literal["auto", "off", "cinnabar"],
        normalize_dark: bool,
        restore_scan: RestoreMode,
        char_lm_override: CharNgramLM | BlendedCharLM | None,
        doc_prior: DocumentLexiconPrior | None,
        enable_lexical_checker: bool,
        lexicon_override: CompactLexicon | None,
    ) -> list[TextLine]:
        """Run Teacher + active book optical adapter directly without Student/Skeptic bypass."""
        assert self._book_adapter is not None
        min_char_confs: dict[str, float] = {}
        max_blank_ambs: dict[str, float] = {}
        aux_styled_ids: set[str] = set()
        crc_flagged_spans = 0
        crc_flagged_letter_spans = 0
        crc_flagged_minor_spans = 0
        crc_flagged_lines = 0

        for orig_idx, orig_line in pending_items:
            base_crop = crops_by_id[orig_line.id]
            x_span = _compute_tensor_content_span(base_crop.size[0], base_crop.size[1], self.meta)
            ten = self._prepare_tensor(
                base_crop,
                rubric_preprocess=effective_rubric_preprocess,
                normalize_dark=normalize_dark,
                restore_scan=restore_scan,
            )
            lg_raw, enc = self._run_teacher_with_enc(ten)
            adapted_lg = (
                self._book_adapter.adapt_logits(enc, lg_raw)
                if enc is not None
                else lg_raw
            )

            if _resolve_dual_view_restore_enabled() and restore_scan == "off" and measure_crop_contrast(base_crop) < 90.0:
                flat_crop, flat_ok = flatten_illumination_crop(base_crop, mode="restore")
                if flat_ok:
                    alt_ten = self._prepare_tensor(
                        flat_crop,
                        rubric_preprocess=effective_rubric_preprocess,
                        normalize_dark=normalize_dark,
                        restore_scan="off",
                    )
                    alt_raw, alt_enc = self._run_teacher_with_enc(alt_ten)
                    alt_adapted = (
                        self._book_adapter.adapt_logits(alt_enc, alt_raw)
                        if alt_enc is not None
                        else alt_raw
                    )
                    raw_m = decode_ctc_word_metrics(
                        adapted_lg,
                        self.meta.alphabet,
                        blank_index=self.meta.blank_index,
                        normalize_unicode=self.meta.normalize_unicode,
                        temperature=float(self.meta.temperature),
                        with_beam=False,
                    )
                    alt_m = decode_ctc_word_metrics(
                        alt_adapted,
                        self.meta.alphabet,
                        blank_index=self.meta.blank_index,
                        normalize_unicode=self.meta.normalize_unicode,
                        temperature=float(self.meta.temperature),
                        with_beam=False,
                    )
                    if float(alt_m.get("mean_conf", 0.0)) > float(raw_m.get("mean_conf", 0.0)) + 1e-4:
                        adapted_lg = alt_adapted

            updated = self._decode_logits_to_line(
                orig_line,
                adapted_lg,
                rgb_np=rgb_np,
                low_conf_threshold=low_conf_threshold,
                detect_rubric=effective_detect_rubric,
                content_x_span=x_span,
                char_lm_override=char_lm_override,
                doc_prior=doc_prior,
                enable_lexical_checker=enable_lexical_checker,
                lexicon_override=lexicon_override,
                min_char_conf_out=min_char_confs,
                max_blank_amb_out=max_blank_ambs,
                aux_styled_out=aux_styled_ids,
            )

            review_spans: list[ReviewSpan] = []
            norm_mode = str(self.meta.normalize_unicode or "NFC")
            if updated.text:
                tea_dec = decode_ctc_word_metrics(
                    adapted_lg,
                    self.meta.alphabet,
                    blank_index=self.meta.blank_index,
                    normalize_unicode=self.meta.normalize_unicode,
                    temperature=float(self.meta.temperature),
                    with_beam=False,
                )
                tea_text = str(tea_dec.get("text") or "")
                tea_confs = [float(c) for c in (tea_dec.get("char_confs") or [])]
                exact_align = tea_text == updated.text and len(tea_confs) == len(updated.text)
                for w_str, s_off, e_off in word_spans(updated.text):
                    if exact_align:
                        w_confs = tea_confs[s_off:e_off]
                        min_cc = float(min(w_confs)) if w_confs else float(tea_dec.get("min_char_conf", 0.0))
                        w_for_confs = w_str
                    else:
                        min_cc, _, w_confs, _, w_for_confs = extract_center_char_metrics(
                            tea_dec,
                            w_str,
                            normalize_unicode=norm_mode,
                        )
                    if min_cc < float(low_conf_threshold):
                        sev = classify_review_span_severity(w_str, (), w_confs, w_for_confs)
                        if sev == "letter":
                            crc_flagged_letter_spans += 1
                        else:
                            crc_flagged_minor_spans += 1
                        cands = collect_review_candidates(w_str, (), normalize_unicode=norm_mode)
                        review_spans.append(
                            ReviewSpan(
                                offset=s_off,
                                length=max(1, e_off - s_off),
                                severity=sev,
                                risk=round(max(0.0, 1.0 - min_cc), 5),
                                stratum="B",
                                candidates=cands,
                            )
                        )
            updated.review_spans = review_spans
            if review_spans:
                crc_flagged_spans += len(review_spans)
                crc_flagged_lines += 1
                if updated.status == "ok":
                    updated.status = "low_conf"
            out[orig_idx] = updated

        adapter_stats = self._book_adapter.stats()
        self.last_cascade_stats = {
            "mode": "book_adapter_direct",
            "lines": len(pending_items),
            "student_accepted": 0,
            "tier0_skipped_skeptic": 0,
            "teacher_escalated": len(pending_items),
            "total": len(pending_items),
            "crc_flagged_spans": crc_flagged_spans,
            "crc_flagged_letter_spans": crc_flagged_letter_spans,
            "crc_flagged_minor_spans": crc_flagged_minor_spans,
            "crc_flagged_lines": crc_flagged_lines,
            "book_adapter": adapter_stats,
            "book_adapter_frames": int(adapter_stats["total_frames"]),
            "book_adapter_ready": int(bool(adapter_stats["ready"])),
        }
        self._last_min_char_confs = min_char_confs
        self._last_max_blank_ambiguities = max_blank_ambs
        self.last_aux_styled_line_ids = aux_styled_ids
        return [ln for ln in out if ln is not None]

    def _build_full_teacher_review_spans(
        self,
        tea_lg: np.ndarray,
        line_text: str,
        *,
        active_gate: MondrianConformalGate | None,
        eff_lexicon: CompactLexicon | None,
        doc_prior: DocumentLexiconPrior | None,
        low_conf_threshold: float,
        alt_words_seq: tuple[list[tuple[str, int, int]], ...] = (),
        precomputed_dec: dict[str, Any] | None = None,
    ) -> tuple[list[ReviewSpan], int, int, int]:
        """Build word-level ReviewSpans from full-line Teacher logits without Student slicing or AED."""
        if not line_text:
            return [], 0, 0, 0
        tea_dec = precomputed_dec or decode_ctc_word_metrics(
            tea_lg,
            self.meta.alphabet,
            blank_index=self.meta.blank_index,
            normalize_unicode=self.meta.normalize_unicode,
            temperature=float(self.meta.temperature),
            with_beam=False,
        )
        tea_text = str(tea_dec.get("text") or "")
        tea_confs = [float(c) for c in (tea_dec.get("char_confs") or [])]
        tea_margins = [float(m) for m in (tea_dec.get("char_margins") or [])]
        exact_align = tea_text == line_text and len(tea_confs) == len(line_text)

        line_ws = word_spans(line_text)
        total_w = len(line_ws)
        norm_mode = str(self.meta.normalize_unicode or "NFC")
        flagged_letter = 0
        flagged_minor = 0
        review_spans: list[ReviewSpan] = []
        for w_idx, (w_str, s_off, e_off) in enumerate(line_ws):
            if exact_align:
                w_confs = tea_confs[s_off:e_off]
                w_margs = tea_margins[s_off:e_off] if len(tea_margins) == len(line_text) else []
                min_cc = float(min(w_confs)) if w_confs else float(tea_dec.get("min_char_conf", 0.0))
                min_m12 = float(min(w_margs)) if w_margs else float(tea_dec.get("min_margin", 0.0))
                w_for_confs = w_str
            else:
                min_cc, min_m12, w_confs, _, w_for_confs = extract_center_char_metrics(
                    tea_dec,
                    w_str,
                    normalize_unicode=norm_mode,
                )

            lex_mult = compute_lexical_risk_multiplier(
                w_str,
                lexicon=eff_lexicon,
                doc_prior=doc_prior,
            )
            if active_gate is not None:
                u_b = build_stratum_b_features(
                    tea_win_cc=min_cc,
                    tea_win_m12=min_m12,
                    aed_margin=2.0,
                    l2r_disagree=0.0,
                    tea_differs_winner=False,
                    stu_cc=min_cc,
                    skep_cc=min_cc,
                )
                raw_risk_b, _ = active_gate.evaluate_stratum_b(u_b)
                eff_risk = float(raw_risk_b) * lex_mult
                span_ok = eff_risk <= active_gate.tau_b
            else:
                eff_risk = max(0.0, 1.0 - min_cc) * lex_mult
                span_ok = min_cc >= float(low_conf_threshold)

            if not span_ok:
                alts: list[str] = []
                for alt_ws in alt_words_seq:
                    if len(alt_ws) == total_w:
                        aw = str(alt_ws[w_idx][0] or "").strip()
                        if aw and aw not in alts:
                            alts.append(aw)
                alt_tup = tuple(alts)
                sev = classify_review_span_severity(w_str, alt_tup, w_confs, w_for_confs)
                if sev == "letter":
                    flagged_letter += 1
                else:
                    flagged_minor += 1
                cands = collect_review_candidates(w_str, alt_tup, max_items=4, normalize_unicode=norm_mode)
                review_spans.append(
                    ReviewSpan(
                        offset=s_off,
                        length=max(1, e_off - s_off),
                        severity=sev,
                        risk=round(eff_risk, 5),
                        stratum="B",
                        candidates=cands,
                    )
                )
        return review_spans, total_w, flagged_letter, flagged_minor

    def _recognize_lines_quality(
        self,
        *,
        out: list[TextLine | None],
        pending_items: list[tuple[int, TextLine]],
        crops_by_id: dict[str, Image.Image],
        rgb_img: Image.Image,
        rgb_np: np.ndarray,
        low_conf_threshold: float,
        effective_detect_rubric: bool,
        effective_rubric_preprocess: Literal["auto", "off", "cinnabar"],
        normalize_dark: bool,
        restore_scan: RestoreMode,
        char_lm_override: CharNgramLM | BlendedCharLM | None,
        doc_prior: DocumentLexiconPrior | None,
        enable_lexical_checker: bool,
        lexicon_override: CompactLexicon | None,
        review_strictness: str | float | None = None,
        book_m7_context: Any | None = None,
    ) -> list[TextLine]:
        """Run direct full-line Teacher recognition with beam+LM+lexicon and zero Student/Skeptic calls."""
        for _, orig_line in pending_items:
            crops_by_id[orig_line.id].load()

        if (
            self._book_adapter is not None
            and self._book_adapter._dirty
            and self._book_adapter._total_frames >= self._book_adapter.min_total_frames
        ):
            self._book_adapter.recompute()

        eff_lexicon = lexicon_override if lexicon_override is not None else self.lexicon
        active_gate = self._conformal_gate
        if active_gate is not None and review_strictness is not None:
            req_target_cer = resolve_review_target_cer(
                review_strictness,
                default_target=float(active_gate.target_cer_pct),
            )
            active_gate = active_gate.with_target_cer(req_target_cer)
        active_target_cer = (
            float(active_gate.target_cer_pct)
            if active_gate is not None
            else float(self.meta.crc_target_cer)
        )

        def _infer_quality_one(
            entry: tuple[int, TextLine],
        ) -> tuple[int, TextLine, np.ndarray, np.ndarray | None, tuple[float, float], int]:
            orig_idx, orig_line = entry
            base_crop = crops_by_id[orig_line.id]
            tx_span = _compute_tensor_content_span(base_crop.size[0], base_crop.size[1], self.meta)
            ten = self._prepare_tensor(
                base_crop,
                rubric_preprocess=effective_rubric_preprocess,
                normalize_dark=normalize_dark,
                restore_scan=restore_scan,
            )
            aux_2d: np.ndarray | None = None
            if self.has_aux_style_head:
                lg_raw, aux_raw = self._run_outputs(ten)
                tea_lg_2d = lg_raw[0] if lg_raw.ndim == 3 else lg_raw
                if aux_raw is not None:
                    aux_2d = aux_raw[0] if aux_raw.ndim == 3 else aux_raw
            else:
                lg_raw, enc = self._run_teacher_with_enc(ten)
                lg_2d = lg_raw[0] if lg_raw.ndim == 3 else lg_raw
                enc_2d = (enc[0] if enc.ndim == 3 else enc) if enc is not None else None
                tea_lg_2d = (
                    self._book_adapter.adapt_logits(enc_2d, lg_2d)
                    if (self._book_adapter is not None and enc_2d is not None)
                    else lg_2d
                )
            dual_win = 0
            if _resolve_dual_view_restore_enabled() and restore_scan == "off" and measure_crop_contrast(base_crop) < 90.0:
                flat_base, flat_ok = flatten_illumination_crop(base_crop, mode="restore")
                if flat_ok:
                    aft_ten = self._prepare_tensor(
                        flat_base,
                        rubric_preprocess=effective_rubric_preprocess,
                        normalize_dark=normalize_dark,
                        restore_scan="off",
                    )
                    aft_aux_2d: np.ndarray | None = None
                    if self.has_aux_style_head:
                        aft_raw, aft_aux_raw = self._run_outputs(aft_ten)
                        aft_2d = aft_raw[0] if aft_raw.ndim == 3 else aft_raw
                        if aft_aux_raw is not None:
                            aft_aux_2d = aft_aux_raw[0] if aft_aux_raw.ndim == 3 else aft_aux_raw
                    else:
                        aft_raw, aft_enc = self._run_teacher_with_enc(aft_ten)
                        aft_raw_2d = aft_raw[0] if aft_raw.ndim == 3 else aft_raw
                        aft_enc_2d = (aft_enc[0] if aft_enc.ndim == 3 else aft_enc) if aft_enc is not None else None
                        aft_2d = (
                            self._book_adapter.adapt_logits(aft_enc_2d, aft_raw_2d)
                            if (self._book_adapter is not None and aft_enc_2d is not None)
                            else aft_raw_2d
                        )
                    raw_dec = decode_ctc_word_metrics(
                        tea_lg_2d,
                        self.meta.alphabet,
                        blank_index=self.meta.blank_index,
                        normalize_unicode=self.meta.normalize_unicode,
                        temperature=float(self.meta.temperature),
                        with_beam=False,
                    )
                    alt_dec = decode_ctc_word_metrics(
                        aft_2d,
                        self.meta.alphabet,
                        blank_index=self.meta.blank_index,
                        normalize_unicode=self.meta.normalize_unicode,
                        temperature=float(self.meta.temperature),
                        with_beam=False,
                    )
                    _, v_src = select_best_dual_view(raw_dec, alt_dec)
                    if v_src == "restored":
                        tea_lg_2d = aft_2d
                        aux_2d = aft_aux_2d
                        dual_win = 1
            return orig_idx, orig_line, tea_lg_2d, aux_2d, tx_span, dual_win

        can_batch_quality = (
            self._book_adapter is None
            and self._has_gpu_ep
            and self.precision == "fp32"
            and self._dynamic_batch
            and not self._batch_rejected
            and len(pending_items) > 1
        )
        if can_batch_quality:
            q_batch = max(1, min(16, self._resolve_batch_size(True)))
            prepped: list[tuple[int, TextLine, Image.Image, tuple[float, float], np.ndarray]] = []
            for orig_idx, orig_line in pending_items:
                base_crop = crops_by_id[orig_line.id]
                tx_span = _compute_tensor_content_span(base_crop.size[0], base_crop.size[1], self.meta)
                ten = self._prepare_tensor(
                    base_crop,
                    rubric_preprocess=effective_rubric_preprocess,
                    normalize_dark=normalize_dark,
                    restore_scan=restore_scan,
                )
                prepped.append((orig_idx, orig_line, base_crop, tx_span, ten))

            if self.has_aux_style_head:
                raw_pairs = self._run_outputs_batch([item[4] for item in prepped], batch_size=q_batch)
                logits_2d_list = [lg[0] if lg.ndim == 3 else lg for lg, _ in raw_pairs]
                aux_2d_list: list[np.ndarray | None] = [
                    (aux[0] if aux.ndim == 3 else aux) if aux is not None else None
                    for _, aux in raw_pairs
                ]
            else:
                raw_logits_list = self._run_logits_batch([item[4] for item in prepped], batch_size=q_batch)
                logits_2d_list = [lg[0] if lg.ndim == 3 else lg for lg in raw_logits_list]
                aux_2d_list = [None] * len(prepped)
            dual_wins = [0] * len(prepped)

            if _resolve_dual_view_restore_enabled() and restore_scan == "off":
                cand_indices: list[int] = []
                aft_tensors: list[np.ndarray] = []
                for pos, (_orig_idx, _orig_line, base_crop, _tx_span, _ten) in enumerate(prepped):
                    if measure_crop_contrast(base_crop) < 90.0:
                        flat_base, flat_ok = flatten_illumination_crop(base_crop, mode="restore")
                        if flat_ok:
                            aft_ten = self._prepare_tensor(
                                flat_base,
                                rubric_preprocess=effective_rubric_preprocess,
                                normalize_dark=normalize_dark,
                                restore_scan="off",
                            )
                            cand_indices.append(pos)
                            aft_tensors.append(aft_ten)
                if aft_tensors:
                    if self.has_aux_style_head:
                        aft_pairs = self._run_outputs_batch(aft_tensors, batch_size=q_batch)
                        aft_iter = [
                            (
                                aft_raw[0] if aft_raw.ndim == 3 else aft_raw,
                                (aft_aux[0] if aft_aux.ndim == 3 else aft_aux) if aft_aux is not None else None,
                            )
                            for aft_raw, aft_aux in aft_pairs
                        ]
                    else:
                        aft_logits_list = self._run_logits_batch(aft_tensors, batch_size=q_batch)
                        aft_iter = [
                            (aft_raw[0] if aft_raw.ndim == 3 else aft_raw, None)
                            for aft_raw in aft_logits_list
                        ]
                    for pos, (aft_2d, aft_aux_2d) in zip(cand_indices, aft_iter):
                        tea_lg_2d = logits_2d_list[pos]
                        raw_dec = decode_ctc_word_metrics(
                            tea_lg_2d,
                            self.meta.alphabet,
                            blank_index=self.meta.blank_index,
                            normalize_unicode=self.meta.normalize_unicode,
                            temperature=float(self.meta.temperature),
                            with_beam=False,
                        )
                        alt_dec = decode_ctc_word_metrics(
                            aft_2d,
                            self.meta.alphabet,
                            blank_index=self.meta.blank_index,
                            normalize_unicode=self.meta.normalize_unicode,
                            temperature=float(self.meta.temperature),
                            with_beam=False,
                        )
                        _, v_src = select_best_dual_view(raw_dec, alt_dec)
                        if v_src == "restored":
                            logits_2d_list[pos] = aft_2d
                            aux_2d_list[pos] = aft_aux_2d
                            dual_wins[pos] = 1

            q_results = [
                (orig_idx, orig_line, tea_lg_2d, aux_2d, tx_span, dual_win)
                for (orig_idx, orig_line, _base_crop, tx_span, _ten), tea_lg_2d, aux_2d, dual_win in zip(
                    prepped, logits_2d_list, aux_2d_list, dual_wins
                )
            ]
        else:
            q_workers = (
                1
                if self.power_mode == "quiet"
                else (min(2, self.line_workers) if self._coreml_enabled else self.line_workers)
            )
            if q_workers > 1 and len(pending_items) > 1:
                q_results = list(_get_optical_pool(min(q_workers, len(pending_items))).map(_infer_quality_one, pending_items))
            else:
                q_results = [_infer_quality_one(entry) for entry in pending_items]

        min_char_confs: dict[str, float] = {}
        max_blank_ambs: dict[str, float] = {}
        aux_styled_ids: set[str] = set()
        pass1_records: dict[str, dict[str, Any]] = {}
        total_words = 0
        crc_flagged_spans = 0
        crc_flagged_letter_spans = 0
        crc_flagged_minor_spans = 0
        crc_flagged_lines = 0
        dual_view_restored_wins = 0
        m7_arbitrated = 0
        m7_changed = 0

        for orig_idx, orig_line, tea_lg_2d, aux_lg_2d, tx_span, dual_win in q_results:
            dual_view_restored_wins += dual_win
            updated = self._decode_logits_to_line(
                orig_line,
                tea_lg_2d,
                rgb_np=rgb_np,
                low_conf_threshold=low_conf_threshold,
                detect_rubric=effective_detect_rubric,
                content_x_span=tx_span,
                char_lm_override=char_lm_override,
                doc_prior=doc_prior,
                enable_lexical_checker=enable_lexical_checker,
                lexicon_override=lexicon_override,
                aux_style_logits=aux_lg_2d,
                min_char_conf_out=min_char_confs,
                max_blank_amb_out=max_blank_ambs,
                aux_styled_out=aux_styled_ids,
            )
            if book_m7_context is not None:
                m7_arbitrated += 1
                m7_txt, _ = arbitrate_book_m7_line(
                    line_id=orig_line.id,
                    cascade_text=updated.text,
                    stu_text="",
                    skep_text="",
                    tea_logits=tea_lg_2d,
                    stu_logits=None,
                    skep_logits=None,
                    alphabet=self.meta.alphabet,
                    blank_index=self.meta.blank_index,
                    normalize_unicode=self.meta.normalize_unicode,
                    static_lm=self.char_lm,
                    book_m7_context=book_m7_context,
                )
                m7_norm = normalize_profile_script_homoglyphs(m7_txt, self.meta.script_profile)
                if m7_norm and m7_norm != updated.text:
                    m7_changed += 1
                    updated.hypotheses.append(
                        Hypothesis(
                            source="optical_alt",
                            text=updated.text,
                            conf=updated.conf,
                            model_id=f"{self.meta.model_id}:quality_raw",
                        )
                    )
                    updated.text = m7_norm
                    _upsert_optical_hypothesis(
                        updated,
                        text=m7_norm,
                        conf=float(updated.conf or 0.0),
                        model_id=self.meta.model_id,
                    )

            r_spans, n_w, n_let, n_min = self._build_full_teacher_review_spans(
                tea_lg_2d,
                updated.text,
                active_gate=active_gate,
                eff_lexicon=eff_lexicon,
                doc_prior=doc_prior,
                low_conf_threshold=low_conf_threshold,
            )
            updated.review_spans = r_spans
            total_words += n_w
            crc_flagged_spans += len(r_spans)
            crc_flagged_letter_spans += n_let
            crc_flagged_minor_spans += n_min
            if r_spans:
                crc_flagged_lines += 1
                if updated.status == "ok":
                    updated.status = "low_conf"

            min_cc_val = float(min_char_confs.get(orig_line.id, updated.conf or 0.0))
            pass1_records[orig_line.id] = {
                "line_id": orig_line.id,
                "cascade_pred": updated.text,
                "tea_pred": updated.text,
                "stu_pred": "",
                "skep_pred": "",
                "tea_min_char_conf": min_cc_val,
                "conf": round(max(0.0, min(1.0, float(updated.conf or 0.0))), 4),
                "status": updated.status,
                **build_pass1_wave2_fields(
                    updated.text,
                    conf=float(updated.conf or 0.0),
                    hypotheses=updated.hypotheses,
                    review_spans=updated.review_spans,
                    lexical_edits=updated.lexical_edits,
                    char_lm=char_lm_override or self.char_lm,
                ),
            }
            out[orig_idx] = updated

        self.last_pass1_line_records = pass1_records
        self.last_cascade_stats = {
            "mode": "quality",
            "student_accepted": 0,
            "tier0_skipped_skeptic": 0,
            "teacher_escalated": len(pending_items),
            "full_line_teacher": len(pending_items),
            "total": len(pending_items),
            "total_words": total_words,
            "stratum_a_spans": 0,
            "stratum_b_spans": total_words,
            "crc_flagged_spans": crc_flagged_spans,
            "crc_flagged_letter_spans": crc_flagged_letter_spans,
            "crc_flagged_minor_spans": crc_flagged_minor_spans,
            "crc_flagged_lines": crc_flagged_lines,
            "review_target_cer": round(active_target_cer, 4),
            "edge_expanded_spans": 0,
            "dual_view_restored_wins": dual_view_restored_wins,
            "fast_draft": 0,
            "m7_arbitrated": m7_arbitrated,
            "m7_changed": m7_changed,
        }
        self._last_min_char_confs = min_char_confs
        self._last_max_blank_ambiguities = max_blank_ambs
        self.last_aux_styled_line_ids = aux_styled_ids
        return [ln for ln in out if ln is not None]

    def _recognize_lines_12in1(
        self,
        *,
        out: list[TextLine | None],
        pending_items: list[tuple[int, TextLine]],
        crops_by_id: dict[str, Image.Image],
        rgb_img: Image.Image,
        rgb_np: np.ndarray,
        low_conf_threshold: float,
        effective_detect_rubric: bool,
        effective_rubric_preprocess: Literal["auto", "off", "cinnabar"],
        normalize_dark: bool,
        restore_scan: RestoreMode,
        char_lm_override: CharNgramLM | BlendedCharLM | None,
        doc_prior: DocumentLexiconPrior | None,
        enable_lexical_checker: bool,
        lexicon_override: CompactLexicon | None,
        fast_draft: bool = False,
        review_strictness: str | float | None = None,
        book_m7_context: Any | None = None,
    ) -> list[TextLine]:
        """Run full 12-in-1 v2 cascade: multi-core Student||Skeptic -> parallel Word-Window Teacher+AED -> Mondrian CRC."""
        stu = self._student_engine
        skep = self._skeptic_engine
        assert stu is not None and skep is not None

        for _, orig_line in pending_items:
            crops_by_id[orig_line.id].load()

        if (
            self._book_adapter is not None
            and self._book_adapter._dirty
            and self._book_adapter._total_frames >= self._book_adapter.min_total_frames
        ):
            self._book_adapter.recompute()

        if self._has_active_book_adapter() and not fast_draft:
            return self._recognize_lines_book_adapter_direct(
                out=out,
                pending_items=pending_items,
                crops_by_id=crops_by_id,
                rgb_np=rgb_np,
                low_conf_threshold=low_conf_threshold,
                effective_detect_rubric=effective_detect_rubric,
                effective_rubric_preprocess=effective_rubric_preprocess,
                normalize_dark=normalize_dark,
                restore_scan=restore_scan,
                char_lm_override=char_lm_override,
                doc_prior=doc_prior,
                enable_lexical_checker=enable_lexical_checker,
                lexicon_override=lexicon_override,
            )

        share_stu_skep = _same_tensor_prep_meta(stu.meta, skep.meta)
        share_tea = share_stu_skep and _same_tensor_prep_meta(stu.meta, self.meta)
        shared_tensors: dict[str, tuple[np.ndarray, tuple[float, float]]] | None = None
        unpatched_collect = (
            "_collect_raw_outputs_for_crops" not in stu.__dict__
            and "_collect_raw_outputs_for_crops" not in skep.__dict__
            and type(stu)._collect_raw_outputs_for_crops is OnnxCtcOpticalEngine._collect_raw_outputs_for_crops
            and type(skep)._collect_raw_outputs_for_crops is OnnxCtcOpticalEngine._collect_raw_outputs_for_crops
        )

        if share_stu_skep and unpatched_collect:
            def _prep_shared(entry: tuple[int, TextLine]) -> tuple[str, np.ndarray, tuple[float, float]]:
                _, ln = entry
                crop = crops_by_id[ln.id]
                x_span = _compute_tensor_content_span(crop.size[0], crop.size[1], stu.meta)
                ten = stu._prepare_tensor(
                    crop,
                    rubric_preprocess=effective_rubric_preprocess,
                    normalize_dark=normalize_dark,
                    restore_scan=restore_scan,
                )
                return ln.id, ten, x_span

            if self.power_mode != "quiet" and self.line_workers > 1 and len(pending_items) >= 8:
                shared_tensors = {
                    lid: (ten, xs)
                    for lid, ten, xs in _get_optical_pool(min(4, self.line_workers)).map(_prep_shared, pending_items)
                }
            else:
                shared_tensors = {lid: (ten, xs) for lid, ten, xs in map(_prep_shared, pending_items)}

        tier0_enabled = os.environ.get("TYPOLITH_CASCADE_TIER0", "1").strip().lower() not in {"0", "false", "off"}

        stu_outputs: dict[str, tuple[np.ndarray, np.ndarray | None, tuple[float, float]]] = {}
        stu_decs: dict[str, dict[str, Any]] = {}

        if (
            unpatched_collect
            and self.power_mode != "quiet"
            and self.line_workers > 1
            and len(pending_items) > 1
            and not stu._coreml_enabled
            and stu._resolve_batch_size() <= 1
        ):
            stu_jobs: list[tuple[int, int, str, np.ndarray, tuple[float, float]]] = []
            for pos, (_, orig_line) in enumerate(pending_items):
                lid = orig_line.id
                if share_stu_skep and shared_tensors is not None:
                    stu_ten, stu_xs = shared_tensors[lid]
                else:
                    crop = crops_by_id[lid]
                    stu_xs = _compute_tensor_content_span(crop.size[0], crop.size[1], stu.meta)
                    stu_ten = stu._prepare_tensor(
                        crop,
                        rubric_preprocess=effective_rubric_preprocess,
                        normalize_dark=normalize_dark,
                        restore_scan=restore_scan,
                    )
                stu_jobs.append((-int(stu_ten.shape[-1]), pos, lid, stu_ten, stu_xs))
            stu_jobs.sort(key=lambda item: (item[0], item[1]))

            def _run_stu_job(
                job: tuple[int, int, str, np.ndarray, tuple[float, float]],
            ) -> tuple[str, np.ndarray, np.ndarray | None, tuple[float, float], dict[str, Any]]:
                _, _, lid, ten, xs = job
                lg, aux_lg = stu._run_outputs(ten)
                dec = decode_ctc_word_metrics(
                    lg,
                    stu.meta.alphabet,
                    blank_index=stu.meta.blank_index,
                    normalize_unicode=stu.meta.normalize_unicode,
                    temperature=float(stu.meta.temperature),
                    with_beam=False,
                )
                return lid, lg, aux_lg, xs, dec

            for lid, lg, aux_lg, xs, dec in _get_optical_pool(min(self.line_workers, len(stu_jobs))).map(
                _run_stu_job, stu_jobs
            ):
                stu_outputs[lid] = (lg, aux_lg, xs)
                stu_decs[lid] = dec
        else:
            if unpatched_collect:
                stu_outputs = stu._collect_raw_outputs_for_crops(
                    pending_items,
                    crops_by_id,
                    rubric_preprocess=effective_rubric_preprocess,
                    normalize_dark=normalize_dark,
                    restore_scan=restore_scan,
                    precomputed_tensors=shared_tensors,
                )
            else:
                stu_outputs = stu._collect_raw_outputs_for_crops(
                    pending_items,
                    crops_by_id,
                    rubric_preprocess=effective_rubric_preprocess,
                    normalize_dark=normalize_dark,
                    restore_scan=restore_scan,
                )

            def _decode_stu_line(item: tuple[int, TextLine]) -> tuple[str, dict[str, Any]]:
                lid = item[1].id
                stu_lg, _, _ = stu_outputs[lid]
                return lid, decode_ctc_word_metrics(
                    stu_lg,
                    stu.meta.alphabet,
                    blank_index=stu.meta.blank_index,
                    normalize_unicode=stu.meta.normalize_unicode,
                    temperature=float(stu.meta.temperature),
                    with_beam=False,
                )

            if self.power_mode != "quiet" and self.line_workers > 1 and len(pending_items) >= 8:
                stu_dec_iter = _get_optical_pool(min(self.line_workers, len(pending_items))).map(
                    _decode_stu_line, pending_items
                )
            else:
                stu_dec_iter = map(_decode_stu_line, pending_items)
            for lid, dec in stu_dec_iter:
                stu_decs[lid] = dec

        eff_lm = char_lm_override if char_lm_override is not None else self.char_lm
        eff_lexicon = lexicon_override if lexicon_override is not None else self.lexicon
        use_checker = bool(enable_lexical_checker and (eff_lexicon is not None or doc_prior is not None or eff_lm is not None))
        checker = VisualLexicalChecker(lexicon=eff_lexicon, char_lm=eff_lm, doc_prior=doc_prior) if use_checker else None
        disable_tta = bool(os.environ.get("TYPOLITH_DISABLE_MICRO_TTA", "").strip().lower() in {"1", "true", "on"})

        active_gate = self._conformal_gate
        if active_gate is not None and review_strictness is not None:
            req_target_cer = resolve_review_target_cer(
                review_strictness,
                default_target=float(active_gate.target_cer_pct),
            )
            active_gate = active_gate.with_target_cer(req_target_cer)
        active_target_cer = (
            float(active_gate.target_cer_pct)
            if active_gate is not None
            else float(self.meta.crc_target_cer)
        )

        # Ensure analytical adapter head is finalized before read-only concurrent Tier-2 reads.
        if (
            self._book_adapter is not None
            and self._book_adapter._dirty
            and self._book_adapter._total_frames >= self._book_adapter.min_total_frames
        ):
            self._book_adapter.recompute()

        t1_decoded_opt: list[tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[bool], int, bool] | None] = [
            None
        ] * len(pending_items)
        skep_pending_positions: list[int] = []
        tier0_skipped_cnt = 0
        t0_min_cc = (
            active_gate.tier0_min_char_conf
            if active_gate is not None
            else TIER0_MIN_CHAR_CONF
        )
        t0_max_ba = (
            active_gate.tier0_max_blank_amb
            if active_gate is not None
            else TIER0_MAX_BLANK_AMB
        )
        t0_min_m = (
            active_gate.tier0_min_margin
            if active_gate is not None
            else TIER0_MIN_MARGIN
        )
        for line_pos, (_, orig_line) in enumerate(pending_items):
            stu_dec = stu_decs[orig_line.id]
            if tier0_enabled and is_tier0_student_confident(
                stu_dec,
                min_char_conf=t0_min_cc,
                max_blank_amb=t0_max_ba,
                min_margin=t0_min_m,
            ):
                spans = build_tier0_student_spans(stu_dec)
                stratum_a_flags = [True] * len(spans)
                t1_decoded_opt[line_pos] = (stu_dec, stu_dec, spans, stratum_a_flags, 0, False)
                tier0_skipped_cnt += 1
            else:
                skep_pending_positions.append(line_pos)

        def _align_line_with_skep(
            line_pos: int, skep_lg: np.ndarray
        ) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[bool], int, bool]:
            _, orig_line = pending_items[line_pos]
            stu_dec = stu_decs[orig_line.id]
            skep_dec = decode_ctc_word_metrics(
                skep_lg,
                skep.meta.alphabet,
                blank_index=skep.meta.blank_index,
                normalize_unicode=skep.meta.normalize_unicode,
                temperature=float(skep.meta.temperature),
                with_beam=False,
            )
            spans = align_tier1_words(
                stu_dec,
                skep_dec,
                normalize_unicode=str(self.meta.normalize_unicode or "NFC"),
            )
            if not spans:
                return stu_dec, skep_dec, spans, [], 0, False
            stratum_a_flags = [
                bool(
                    sp["agree"]
                    and sp["stu_cc"] >= 0.85
                    and sp["skep_cc"] >= 0.85
                    and sp["b_amb"] <= 0.35
                )
                for sp in spans
            ]
            n_stratum_b_est = sum(1 for ok in stratum_a_flags if not ok)
            if not fast_draft and n_stratum_b_est > 0:
                line_low_contrast = measure_crop_contrast(crops_by_id[orig_line.id]) < 90.0
            else:
                line_low_contrast = False
            return stu_dec, skep_dec, spans, stratum_a_flags, n_stratum_b_est, line_low_contrast

        skep_logits_by_pos: dict[int, np.ndarray] = {}
        if skep_pending_positions:
            if (
                unpatched_collect
                and self.power_mode != "quiet"
                and self.line_workers > 1
                and len(skep_pending_positions) > 1
                and not skep._coreml_enabled
                and skep._resolve_batch_size() <= 1
            ):
                skep_jobs: list[tuple[int, int, np.ndarray]] = []
                for line_pos in skep_pending_positions:
                    lid = pending_items[line_pos][1].id
                    if share_stu_skep and shared_tensors is not None:
                        skep_ten, _ = shared_tensors[lid]
                    else:
                        skep_ten = skep._prepare_tensor(
                            crops_by_id[lid],
                            rubric_preprocess=effective_rubric_preprocess,
                            normalize_dark=normalize_dark,
                            restore_scan=restore_scan,
                        )
                    skep_jobs.append((-int(skep_ten.shape[-1]), line_pos, skep_ten))
                skep_jobs.sort(key=lambda item: (item[0], item[1]))

                def _run_skep_job(
                    job: tuple[int, int, np.ndarray],
                ) -> tuple[int, tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[bool], int, bool], np.ndarray | None]:
                    _, line_pos, ten = job
                    skep_lg, _ = skep._run_outputs(ten)
                    keep_lg = skep_lg if (not fast_draft and book_m7_context is not None) else None
                    return line_pos, _align_line_with_skep(line_pos, skep_lg), keep_lg

                for line_pos, aligned, keep_lg in _get_optical_pool(min(self.line_workers, len(skep_jobs))).map(
                    _run_skep_job, skep_jobs
                ):
                    t1_decoded_opt[line_pos] = aligned
                    if keep_lg is not None:
                        skep_logits_by_pos[line_pos] = keep_lg
            else:
                skep_pending_items = [pending_items[p] for p in skep_pending_positions]
                if unpatched_collect:
                    skep_outputs = skep._collect_raw_outputs_for_crops(
                        skep_pending_items,
                        crops_by_id,
                        rubric_preprocess=effective_rubric_preprocess,
                        normalize_dark=normalize_dark,
                        restore_scan=restore_scan,
                        precomputed_tensors=shared_tensors,
                    )
                else:
                    skep_outputs = skep._collect_raw_outputs_for_crops(
                        skep_pending_items,
                        crops_by_id,
                        rubric_preprocess=effective_rubric_preprocess,
                        normalize_dark=normalize_dark,
                        restore_scan=restore_scan,
                    )

                def _decode_skep_pos(
                    line_pos: int,
                ) -> tuple[int, tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[bool], int, bool], np.ndarray | None]:
                    lid = pending_items[line_pos][1].id
                    skep_lg, _, _ = skep_outputs[lid]
                    keep_lg = skep_lg if (not fast_draft and book_m7_context is not None) else None
                    return line_pos, _align_line_with_skep(line_pos, skep_lg), keep_lg

                if self.power_mode != "quiet" and self.line_workers > 1 and len(skep_pending_positions) >= 8:
                    skep_iter = _get_optical_pool(min(self.line_workers, len(skep_pending_positions))).map(
                        _decode_skep_pos, skep_pending_positions
                    )
                else:
                    skep_iter = map(_decode_skep_pos, skep_pending_positions)
                for line_pos, aligned, keep_lg in skep_iter:
                    t1_decoded_opt[line_pos] = aligned
                    if keep_lg is not None:
                        skep_logits_by_pos[line_pos] = keep_lg

        t1_decoded: list[tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[bool], int, bool]] = [
            item for item in t1_decoded_opt if item is not None
        ]

        def _get_teacher_line_tensor(line_id: str, crop: Image.Image) -> tuple[np.ndarray, tuple[float, float]]:
            if share_tea and shared_tensors is not None and line_id in shared_tensors:
                return shared_tensors[line_id]
            tx_span = _compute_tensor_content_span(crop.size[0], crop.size[1], self.meta)
            ten = self._prepare_tensor(
                crop,
                rubric_preprocess=effective_rubric_preprocess,
                normalize_dark=normalize_dark,
                restore_scan=restore_scan,
            )
            return ten, tx_span

        def _maybe_precompute_arbiter(
            *,
            spans: list[dict[str, Any]],
            stratum_a_flags: list[bool],
            si: int,
            tea_w_dec: dict[str, Any],
            tea_w_enc: np.ndarray | None,
        ) -> tuple[list[float], list[float], list[float]] | None:
            if self._arbiter is None or tea_w_enc is None:
                return None
            if si > 0 and not stratum_a_flags[si - 1]:
                return None
            sp = spans[si]
            left_sp = spans[si - 1] if si > 0 else None
            right_sp = spans[si + 1] if si + 1 < len(spans) else None
            left_ctx = (left_sp["stu_text"] if left_sp is not None else "").strip()
            right_ctx = (right_sp["stu_text"] if right_sp is not None else "").strip()
            parts_stu = [p for p in (left_ctx, str(sp["stu_text"]).strip(), right_ctx) if p]
            parts_skep = [p for p in (left_ctx, str(sp["skep_text"]).strip(), right_ctx) if p]
            stu_win = " ".join(parts_stu)
            skep_win = " ".join(parts_skep)
            tea_win_greedy = tea_w_dec["text"]
            cands_raw = tea_w_dec["candidates"][:4]
            unique_wins: list[str] = []
            for cand_txt in [tea_win_greedy, stu_win, skep_win] + [c for c, _ in cands_raw]:
                if cand_txt and cand_txt not in unique_wins:
                    unique_wins.append(cand_txt)
                    if len(unique_wins) >= 6:
                        break
            if len(unique_wins) < 2:
                return None
            return self._arbiter.score_candidates(tea_w_enc, unique_wins)

        def _run_span_word_window(
            *,
            orig_line: TextLine,
            base_crop: Image.Image,
            stu_x_span: tuple[float, float],
            total_frames: int,
            spans: list[dict[str, Any]],
            stratum_a_flags: list[bool],
            si: int,
            exp_l: bool,
            exp_r: bool,
            exp_t: int,
        ) -> dict[str, Any]:
            left_sp = spans[si - 1] if si > 0 else None
            right_sp = spans[si + 1] if si + 1 < len(spans) else None
            f_lo = left_sp["frame_lo"] if left_sp is not None else spans[si]["frame_lo"]
            f_hi = right_sp["frame_hi"] if right_sp is not None else spans[si]["frame_hi"]
            win_crop = recrop_word_window(
                rgb_img,
                orig_line,
                base_crop,
                f_lo,
                f_hi,
                total_frames,
                stu_x_span,
                num_spans=len(spans),
                expand_left_px=16 if exp_l else 0,
                expand_right_px=16 if exp_r else 0,
                expand_top_px=exp_t,
            )
            win_ten = self._prepare_tensor(
                win_crop,
                rubric_preprocess=effective_rubric_preprocess,
                normalize_dark=normalize_dark,
                restore_scan=restore_scan,
            )
            tea_w_lg_raw, tea_w_enc = self._run_teacher_with_enc(win_ten)
            tea_w_lg = (
                self._book_adapter.adapt_logits(tea_w_enc, tea_w_lg_raw)
                if (self._book_adapter is not None and tea_w_enc is not None)
                else tea_w_lg_raw
            )
            tea_w_dec = decode_ctc_word_metrics(
                tea_w_lg,
                self.meta.alphabet,
                blank_index=self.meta.blank_index,
                normalize_unicode=self.meta.normalize_unicode,
                temperature=float(self.meta.temperature),
                with_beam=True,
            )
            dual_win = 0
            win_contrast = measure_crop_contrast(win_crop)
            if _resolve_dual_view_restore_enabled() and restore_scan == "off" and win_contrast < 90.0:
                flat_win, flat_applied = flatten_illumination_crop(win_crop, mode="restore")
                if flat_applied:
                    alt_ten = self._prepare_tensor(
                        flat_win,
                        rubric_preprocess=effective_rubric_preprocess,
                        normalize_dark=normalize_dark,
                        restore_scan="off",
                    )
                    alt_lg_raw, alt_enc = self._run_teacher_with_enc(alt_ten)
                    alt_lg = (
                        self._book_adapter.adapt_logits(alt_enc, alt_lg_raw)
                        if (self._book_adapter is not None and alt_enc is not None)
                        else alt_lg_raw
                    )
                    alt_dec = decode_ctc_word_metrics(
                        alt_lg,
                        self.meta.alphabet,
                        blank_index=self.meta.blank_index,
                        normalize_unicode=self.meta.normalize_unicode,
                        temperature=float(self.meta.temperature),
                        with_beam=True,
                    )
                    chosen_dec, view_src = select_best_dual_view(tea_w_dec, alt_dec)
                    if view_src == "restored":
                        tea_w_dec = chosen_dec
                        tea_w_lg_raw = alt_lg_raw
                        tea_w_lg = alt_lg
                        tea_w_enc = alt_enc
                        dual_win = 1

            if not disable_tta and tea_w_dec["min_char_conf"] < 0.82:
                tta_views = generate_micro_tta_views(
                    win_crop,
                    include_sharpen=(win_contrast < 130.0),
                )
                p_base = _to_probs_only(tea_w_lg, temperature=float(self.meta.temperature))
                prob_acc = p_base.copy()
                n_tta = 1
                for view_img in tta_views[1:]:
                    v_ten = self._prepare_tensor(
                        view_img,
                        rubric_preprocess=effective_rubric_preprocess,
                        normalize_dark=normalize_dark,
                        restore_scan=restore_scan,
                    )
                    if (
                        self._book_adapter is not None
                        and self._book_adapter.is_ready
                        and self.has_enc_feat_output
                    ):
                        v_lg_raw, v_enc = self._run_teacher_with_enc(v_ten)
                        v_lg = (
                            self._book_adapter.adapt_logits(v_enc, v_lg_raw)
                            if v_enc is not None
                            else v_lg_raw
                        )
                    else:
                        v_lg = self._run_logits(v_ten)
                    p_v = _to_probs_only(v_lg, temperature=float(self.meta.temperature))
                    if p_v.shape == prob_acc.shape:
                        prob_acc += p_v
                        n_tta += 1
                if n_tta > 1:
                    avg_log_logits = np.log(np.clip(prob_acc / float(n_tta), 1e-7, 1.0)).astype(np.float32)
                    tea_w_dec = decode_ctc_word_metrics(
                        avg_log_logits,
                        self.meta.alphabet,
                        blank_index=self.meta.blank_index,
                        normalize_unicode=self.meta.normalize_unicode,
                        temperature=1.0,
                        with_beam=True,
                    )

            arb_scores = _maybe_precompute_arbiter(
                spans=spans,
                stratum_a_flags=stratum_a_flags,
                si=si,
                tea_w_dec=tea_w_dec,
                tea_w_enc=tea_w_enc,
            )
            return {
                "tea_w_lg_raw": tea_w_lg_raw,
                "tea_w_lg": tea_w_lg,
                "tea_w_enc": tea_w_enc,
                "tea_w_dec": tea_w_dec,
                "dual_win": dual_win,
                "arb_scores": arb_scores,
            }

        # Build independent Tier-2 jobs across all lines in the batch
        # Job tuples: (priority_group, neg_width, line_pos, kind, payload)
        # priority_group: 0=empty/full_line, 1=span_win
        tier2_jobs: list[tuple[int, int, int, str, Any]] = []
        span_edge_flags: dict[tuple[int, int], tuple[bool, bool, int]] = {}
        line_use_full: list[bool] = [False] * len(pending_items)

        if not fast_draft:
            for line_pos, (_, orig_line) in enumerate(pending_items):
                stu_dec, skep_dec, spans, stratum_a_flags, n_stratum_b_est, line_low_contrast = t1_decoded[line_pos]
                base_crop = crops_by_id[orig_line.id]
                if not spans:
                    tier2_jobs.append((0, -int(base_crop.size[0]), line_pos, "empty", None))
                    continue
                use_full = should_use_full_line_teacher(
                    num_spans=len(spans),
                    n_stratum_b=n_stratum_b_est,
                    line_low_contrast=line_low_contrast,
                    book_m7_active=(book_m7_context is not None),
                )
                line_use_full[line_pos] = use_full
                if use_full:
                    tier2_jobs.append((0, -int(base_crop.size[0]), line_pos, "full_line", None))
                    continue
                for si, sp in enumerate(spans):
                    if stratum_a_flags[si]:
                        continue
                    exp_l, exp_r = needs_edge_expansion(si, len(spans), sp)
                    exp_t = 8 if word_structural_penalty(sp["stu_text"] or sp["skep_text"]) > 0 else 0
                    span_edge_flags[(line_pos, si)] = (exp_l, exp_r, exp_t)
                    left_sp = spans[si - 1] if si > 0 else None
                    right_sp = spans[si + 1] if si + 1 < len(spans) else None
                    f_lo = left_sp["frame_lo"] if left_sp is not None else sp["frame_lo"]
                    f_hi = right_sp["frame_hi"] if right_sp is not None else sp["frame_hi"]
                    tier2_jobs.append((1, -(int(f_hi) - int(f_lo) + 1), line_pos, "span_win", si))

        empty_results: dict[int, tuple[np.ndarray, tuple[float, float]]] = {}
        full_results: dict[int, dict[str, Any]] = {}
        span_results: dict[tuple[int, int], dict[str, Any]] = {}

        def _run_t2_job(job: tuple[int, int, int, str, Any]) -> tuple[str, int, Any, Any]:
            _, _, line_pos, kind, payload = job
            _, orig_line = pending_items[line_pos]
            base_crop = crops_by_id[orig_line.id]
            _, _, stu_x_span = stu_outputs[orig_line.id]
            stu_dec, skep_dec, spans, stratum_a_flags, _, line_low_contrast = t1_decoded[line_pos]

            if kind == "empty":
                t_ten, t_x_span = _get_teacher_line_tensor(orig_line.id, base_crop)
                t_lg_raw, t_enc = self._run_teacher_with_enc(t_ten)
                t_lg = (
                    self._book_adapter.adapt_logits(t_enc, t_lg_raw)
                    if (self._book_adapter is not None and t_enc is not None)
                    else t_lg_raw
                )
                return kind, line_pos, None, (t_lg, t_x_span)

            if kind == "full_line":
                ft_ten, full_tea_x_span = _get_teacher_line_tensor(orig_line.id, base_crop)
                ft_lg_raw, ft_enc = self._run_teacher_with_enc(ft_ten)
                full_tea_lg_raw_2d = ft_lg_raw[0] if ft_lg_raw.ndim == 3 else ft_lg_raw
                full_tea_enc_2d = (ft_enc[0] if ft_enc.ndim == 3 else ft_enc) if ft_enc is not None else None
                full_tea_lg_2d = (
                    self._book_adapter.adapt_logits(full_tea_enc_2d, full_tea_lg_raw_2d)
                    if (self._book_adapter is not None and full_tea_enc_2d is not None)
                    else full_tea_lg_raw_2d
                )
                dual_win = 0
                if _resolve_dual_view_restore_enabled() and restore_scan == "off" and line_low_contrast:
                    flat_base, flat_ok = flatten_illumination_crop(base_crop, mode="restore")
                    if flat_ok:
                        aft_ten = self._prepare_tensor(
                            flat_base,
                            rubric_preprocess=effective_rubric_preprocess,
                            normalize_dark=normalize_dark,
                            restore_scan="off",
                        )
                        aft_lg_raw, aft_enc = self._run_teacher_with_enc(aft_ten)
                        aft_lg_raw_2d = aft_lg_raw[0] if aft_lg_raw.ndim == 3 else aft_lg_raw
                        aft_enc_2d = (aft_enc[0] if aft_enc.ndim == 3 else aft_enc) if aft_enc is not None else None
                        aft_lg_2d = (
                            self._book_adapter.adapt_logits(aft_enc_2d, aft_lg_raw_2d)
                            if (self._book_adapter is not None and aft_enc_2d is not None)
                            else aft_lg_raw_2d
                        )
                        raw_f_dec = decode_ctc_word_metrics(
                            full_tea_lg_2d,
                            self.meta.alphabet,
                            blank_index=self.meta.blank_index,
                            normalize_unicode=self.meta.normalize_unicode,
                            temperature=float(self.meta.temperature),
                            with_beam=False,
                        )
                        alt_f_dec = decode_ctc_word_metrics(
                            aft_lg_2d,
                            self.meta.alphabet,
                            blank_index=self.meta.blank_index,
                            normalize_unicode=self.meta.normalize_unicode,
                            temperature=float(self.meta.temperature),
                            with_beam=False,
                        )
                        _, f_src = select_best_dual_view(raw_f_dec, alt_f_dec)
                        if f_src == "restored":
                            full_tea_lg_2d = aft_lg_2d
                            dual_win = 1

                return kind, line_pos, None, {
                    "dual_win": dual_win,
                    "full_tea_lg": full_tea_lg_2d,
                    "full_tea_x_span": full_tea_x_span,
                }

            si = int(payload)
            total_frames = max(1, len(stu_dec["blank_amb_frames"]), len(skep_dec["blank_amb_frames"]))
            exp_l, exp_r, exp_t = span_edge_flags[(line_pos, si)]
            res_sw = _run_span_word_window(
                orig_line=orig_line,
                base_crop=base_crop,
                stu_x_span=stu_x_span,
                total_frames=total_frames,
                spans=spans,
                stratum_a_flags=stratum_a_flags,
                si=si,
                exp_l=exp_l,
                exp_r=exp_r,
                exp_t=exp_t,
            )
            return kind, line_pos, si, res_sw

        if tier2_jobs:
            tier2_jobs.sort(key=lambda item: (item[0], item[1], item[2]))
            t2_workers = (
                1
                if self.power_mode == "quiet"
                else (min(2, self.line_workers) if self._coreml_enabled else self.line_workers)
            )
            if t2_workers > 1 and len(tier2_jobs) > 1:
                t2_outputs = _get_optical_pool(min(t2_workers, len(tier2_jobs))).map(_run_t2_job, tier2_jobs)
            else:
                t2_outputs = (_run_t2_job(job) for job in tier2_jobs)
            for kind, line_pos, payload, res in t2_outputs:
                if kind == "empty":
                    empty_results[line_pos] = res
                elif kind == "full_line":
                    full_results[line_pos] = res
                else:
                    span_results[(line_pos, int(payload))] = res

        min_char_confs: dict[str, float] = {}
        max_blank_ambs: dict[str, float] = {}
        aux_styled_ids: set[str] = set()
        accepted_cnt = 0
        escalated_lines = 0
        full_line_teacher_cnt = 0
        stratum_a_spans = 0
        stratum_b_spans = 0
        total_words = 0
        crc_flagged_spans = 0
        crc_flagged_letter_spans = 0
        crc_flagged_minor_spans = 0
        crc_flagged_lines = 0
        edge_expanded_spans = 0
        dual_view_restored_wins = 0
        m7_arbitrated = 0
        m7_changed = 0
        pass1_records: dict[str, dict[str, Any]] = {}

        for line_pos, (orig_idx, orig_line) in enumerate(pending_items):
            stu_lg, stu_aux, stu_x_span = stu_outputs[orig_line.id]
            stu_dec, skep_dec, spans, stratum_a_flags, _, line_low_contrast = t1_decoded[line_pos]

            if not spans:
                escalated_lines += 1
                if fast_draft:
                    draft_txt = normalize_profile_script_homoglyphs(
                        stu_dec["text"] or skep_dec["text"],
                        self.meta.script_profile,
                    )
                    draft_conf = float(stu_dec["mean_conf"] or skep_dec["mean_conf"] or 0.0)
                    upd_draft = orig_line.model_copy(deep=True)
                    _upsert_optical_hypothesis(upd_draft, text=draft_txt, conf=draft_conf, model_id=stu.meta.model_id)
                    upd_draft.text = draft_txt
                    upd_draft.conf = round(max(0.0, min(1.0, draft_conf)), 4)
                    upd_draft.status = "disagree" if draft_txt else "low_conf"
                    upd_draft.review_spans = []
                    out[orig_idx] = upd_draft
                    crc_flagged_lines += 1
                    continue
                t_lg, t_x_span = empty_results[line_pos]
                res_empty_ln = self._decode_logits_to_line(
                    orig_line,
                    t_lg,
                    rgb_np=rgb_np,
                    low_conf_threshold=low_conf_threshold,
                    detect_rubric=effective_detect_rubric,
                    content_x_span=t_x_span,
                    char_lm_override=char_lm_override,
                    doc_prior=doc_prior,
                    enable_lexical_checker=enable_lexical_checker,
                    lexicon_override=lexicon_override,
                    min_char_conf_out=min_char_confs,
                    max_blank_amb_out=max_blank_ambs,
                    aux_styled_out=aux_styled_ids,
                )
                if book_m7_context is not None:
                    m7_arbitrated += 1
                    m7_txt, _ = arbitrate_book_m7_line(
                        line_id=orig_line.id,
                        cascade_text=res_empty_ln.text,
                        stu_text=str(stu_dec.get("text") or ""),
                        skep_text=str(skep_dec.get("text") or ""),
                        tea_logits=t_lg,
                        stu_logits=stu_lg,
                        skep_logits=skep_logits_by_pos.get(line_pos),
                        alphabet=self.meta.alphabet,
                        blank_index=self.meta.blank_index,
                        normalize_unicode=self.meta.normalize_unicode,
                        static_lm=self.char_lm,
                        book_m7_context=book_m7_context,
                    )
                    m7_norm = normalize_profile_script_homoglyphs(m7_txt, self.meta.script_profile)
                    if m7_norm and m7_norm != res_empty_ln.text:
                        m7_changed += 1
                        res_empty_ln.hypotheses.append(
                            Hypothesis(
                                source="optical_alt",
                                text=res_empty_ln.text,
                                conf=res_empty_ln.conf,
                                model_id=f"{self.meta.model_id}:cascade",
                            )
                        )
                        res_empty_ln.text = m7_norm
                        _upsert_optical_hypothesis(
                            res_empty_ln,
                            text=m7_norm,
                            conf=float(res_empty_ln.conf or 0.0),
                            model_id=self.meta.model_id,
                        )
                out[orig_idx] = res_empty_ln
                continue

            if not fast_draft and line_use_full[line_pos] and line_pos in full_results:
                fr = full_results[line_pos]
                full_tea_lg_2d = fr["full_tea_lg"]
                dual_view_restored_wins += int(fr["dual_win"])
                escalated_lines += 1
                full_line_teacher_cnt += 1
                updated = self._decode_logits_to_line(
                    orig_line,
                    full_tea_lg_2d,
                    rgb_np=rgb_np,
                    low_conf_threshold=low_conf_threshold,
                    detect_rubric=effective_detect_rubric,
                    content_x_span=fr["full_tea_x_span"],
                    char_lm_override=char_lm_override,
                    doc_prior=doc_prior,
                    enable_lexical_checker=enable_lexical_checker,
                    lexicon_override=lexicon_override,
                    min_char_conf_out=min_char_confs,
                    max_blank_amb_out=max_blank_ambs,
                    aux_styled_out=aux_styled_ids,
                )
                if book_m7_context is not None:
                    m7_arbitrated += 1
                    m7_txt, _ = arbitrate_book_m7_line(
                        line_id=orig_line.id,
                        cascade_text=updated.text,
                        stu_text=str(stu_dec.get("text") or ""),
                        skep_text=str(skep_dec.get("text") or ""),
                        tea_logits=full_tea_lg_2d,
                        stu_logits=stu_lg,
                        skep_logits=skep_logits_by_pos.get(line_pos),
                        alphabet=self.meta.alphabet,
                        blank_index=self.meta.blank_index,
                        normalize_unicode=self.meta.normalize_unicode,
                        static_lm=self.char_lm,
                        book_m7_context=book_m7_context,
                    )
                    m7_norm = normalize_profile_script_homoglyphs(m7_txt, self.meta.script_profile)
                    if m7_norm and m7_norm != updated.text:
                        m7_changed += 1
                        updated.hypotheses.append(
                            Hypothesis(
                                source="optical_alt",
                                text=updated.text,
                                conf=updated.conf,
                                model_id=f"{self.meta.model_id}:optical_raw",
                            )
                        )
                        updated.text = m7_norm
                        _upsert_optical_hypothesis(
                            updated,
                            text=m7_norm,
                            conf=float(updated.conf or 0.0),
                            model_id=self.meta.model_id,
                        )
                elif stu_dec["text"] and _norm_unicode(stu_dec["text"], self.meta.normalize_unicode) != _norm_unicode(updated.text, self.meta.normalize_unicode):
                    updated.hypotheses.append(
                        Hypothesis(
                            source="optical_alt",
                            text=stu_dec["text"],
                            conf=round(float(stu_dec["mean_conf"]), 4),
                            model_id=stu.meta.model_id,
                        )
                    )

                alt_ws_seq = (
                    word_spans(str(stu_dec.get("text") or "")),
                    word_spans(str(skep_dec.get("text") or "")),
                )
                r_spans, n_w, n_let, n_min = self._build_full_teacher_review_spans(
                    full_tea_lg_2d,
                    updated.text,
                    active_gate=active_gate,
                    eff_lexicon=eff_lexicon,
                    doc_prior=doc_prior,
                    low_conf_threshold=low_conf_threshold,
                    alt_words_seq=alt_ws_seq,
                )
                updated.review_spans = r_spans
                total_words += n_w
                stratum_b_spans += n_w
                crc_flagged_spans += len(r_spans)
                crc_flagged_letter_spans += n_let
                crc_flagged_minor_spans += n_min
                line_disagreed_stu = (
                    _norm_unicode(updated.text, self.meta.normalize_unicode)
                    != _norm_unicode(str(stu_dec.get("text") or ""), self.meta.normalize_unicode)
                )
                if r_spans:
                    crc_flagged_lines += 1
                    updated.status = "disagree" if line_disagreed_stu else "low_conf"
                elif not updated.text or float(updated.conf or 0.0) < low_conf_threshold:
                    updated.status = "low_conf"

                if stu_aux is not None and orig_line.id not in aux_styled_ids:
                    aux_styled_ids.add(orig_line.id)
                    stu_char_pos = (
                        ctc_align_char_positions(
                            stu_lg,
                            stu_dec["text"],
                            alphabet=stu.meta.alphabet,
                            blank_index=stu.meta.blank_index,
                            normalize_unicode=stu.meta.normalize_unicode,
                            content_x_start=stu_x_span[0],
                            content_x_end=stu_x_span[1],
                        )
                        if stu_dec["text"]
                        else None
                    )
                    raw_styles = stu._decode_aux_styles(stu_aux, stu_char_pos, stu_dec["text"], stu_x_span)
                    if raw_styles:
                        tmp_stu = orig_line.model_copy(deep=True)
                        tmp_stu.text = stu_dec["text"]
                        tmp_stu.styles = raw_styles
                        transferred = self._transfer_aux_styles(tmp_stu, updated)
                        if transferred:
                            merged_styles = list(updated.styles) + list(transferred)
                            updated.styles = coalesce_color_spans(merged_styles, text=updated.text)

                pass1_records[orig_line.id] = {
                    "line_id": orig_line.id,
                    "cascade_pred": updated.text,
                    "stu_pred": str(stu_dec.get("text") or ""),
                    "skep_pred": str(skep_dec.get("text") or ""),
                    "stu_min_char_conf": float(stu_dec.get("min_char_conf", 0.0)),
                    "skep_min_char_conf": float(skep_dec.get("min_char_conf", 0.0)),
                    "conf": round(max(0.0, min(1.0, float(updated.conf or 0.0))), 4),
                    "status": updated.status,
                    **build_pass1_wave2_fields(
                        updated.text,
                        conf=float(updated.conf or 0.0),
                        hypotheses=updated.hypotheses,
                        review_spans=updated.review_spans,
                        lexical_edits=updated.lexical_edits,
                        stu_pred=str(stu_dec.get("text") or ""),
                        skep_pred=str(skep_dec.get("text") or ""),
                        stu_min_char_conf=float(stu_dec.get("min_char_conf", 0.0)),
                        skep_min_char_conf=float(skep_dec.get("min_char_conf", 0.0)),
                        char_lm=char_lm_override or self.char_lm,
                    ),
                }
                out[orig_idx] = updated
                continue

            line_escalated = False
            line_crc_flagged = False
            line_had_disagreement = False
            pred_words: list[str] = []
            span_confs: list[float] = []
            word_review_meta: list[tuple[Literal["letter", "minor"], float, Literal["A", "B"], list[str]] | None] = []
            norm_mode = str(self.meta.normalize_unicode or "NFC")
            stu_ws_list = word_spans(stu_dec["text"])
            stu_ws_cursor = 0

            def _slice_student_word_confs(w_txt: str) -> tuple[list[float], str]:
                nonlocal stu_ws_cursor
                target_norm = _norm_unicode(w_txt or "", norm_mode)
                for w_idx in range(stu_ws_cursor, len(stu_ws_list)):
                    cand_w, a0, a1 = stu_ws_list[w_idx]
                    if _norm_unicode(cand_w, norm_mode) == target_norm:
                        stu_ws_cursor = w_idx + 1
                        return [float(x) for x in stu_dec["char_confs"][a0:a1]], cand_w
                _, _, sub_c, _, sub_txt = extract_center_char_metrics(
                    stu_dec,
                    w_txt,
                    normalize_unicode=norm_mode,
                )
                return sub_c, sub_txt

            for si, sp in enumerate(spans):
                if not sp["agree"]:
                    line_had_disagreement = True
                is_stratum_a = stratum_a_flags[si]
                if is_stratum_a:
                    stratum_a_spans += 1
                    total_words += 1
                    st_word = sp["stu_text"]
                    stu_w_confs, stu_w_txt = _slice_student_word_confs(st_word)
                    u_a = build_stratum_a_features(sp, normalize_unicode=norm_mode)
                    lex_mult = compute_lexical_risk_multiplier(
                        st_word,
                        lexicon=eff_lexicon,
                        doc_prior=doc_prior,
                    )
                    if active_gate is not None:
                        raw_risk_a, _ = active_gate.evaluate_stratum_a(u_a)
                        eff_risk_a = float(raw_risk_a) * lex_mult
                        span_ok = eff_risk_a <= active_gate.tau_a
                    else:
                        eff_risk_a = 0.0
                        span_ok = True
                    if not span_ok:
                        sev = classify_review_span_severity(
                            st_word,
                            (),
                            stu_w_confs,
                            stu_w_txt,
                        )
                        cands_a = collect_review_candidates(
                            st_word,
                            (str(sp.get("skep_text") or ""),),
                            normalize_unicode=norm_mode,
                        )
                        crc_flagged_spans += 1
                        if sev == "letter":
                            crc_flagged_letter_spans += 1
                        else:
                            crc_flagged_minor_spans += 1
                        line_crc_flagged = True
                        word_review_meta.append((sev, round(eff_risk_a, 5), "A", cands_a))
                    else:
                        word_review_meta.append(None)
                    pred_words.append(st_word)
                    span_confs.append(max(float(sp["stu_cc"]), float(sp["skep_cc"])))
                    continue

                stratum_b_spans += 1
                total_words += 1
                line_escalated = True
                if fast_draft:
                    line_crc_flagged = True
                    crc_flagged_spans += 1
                    st_txt = str(sp["stu_text"] or "").strip()
                    sk_txt = str(sp["skep_text"] or "").strip()
                    if st_txt and (not sk_txt or float(sp["stu_cc"]) >= float(sp["skep_cc"])):
                        chosen_txt = st_txt
                        chosen_conf = float(sp["stu_cc"])
                    else:
                        chosen_txt = sk_txt or st_txt
                        chosen_conf = float(sp["skep_cc"])
                    sev = classify_review_span_severity(
                        chosen_txt,
                        tuple(w for w in (st_txt, sk_txt) if w),
                    )
                    cands_fd = collect_review_candidates(chosen_txt, (st_txt, sk_txt), normalize_unicode=norm_mode)
                    if sev == "letter":
                        crc_flagged_letter_spans += 1
                    else:
                        crc_flagged_minor_spans += 1
                    word_review_meta.append((sev, 1.0, "B", cands_fd))
                    pred_words.append(chosen_txt)
                    span_confs.append(chosen_conf)
                    continue

                exp_l, exp_r, exp_t = span_edge_flags[(line_pos, si)]
                if exp_l or exp_r or exp_t:
                    edge_expanded_spans += 1

                sp_res = span_results[(line_pos, si)]
                dual_view_restored_wins += int(sp_res["dual_win"])
                tea_w_lg_raw = sp_res["tea_w_lg_raw"]
                tea_w_enc = sp_res["tea_w_enc"]
                tea_w_dec = sp_res["tea_w_dec"]
                arb_scores = sp_res["arb_scores"]

                left_sp = spans[si - 1] if si > 0 else None
                right_sp = spans[si + 1] if si + 1 < len(spans) else None
                left_stu = (left_sp["stu_text"] if left_sp is not None else "").strip()
                left_ctx = (
                    pred_words[-1].strip()
                    if (left_sp is not None and pred_words and pred_words[-1].strip())
                    else left_stu
                )
                right_ctx = (right_sp["stu_text"] if right_sp is not None else "").strip()
                left_alts = (
                    tuple(x for x in (left_sp["stu_text"], left_sp["skep_text"]) if x)
                    if left_sp is not None
                    else ()
                )
                right_alts = (
                    tuple(x for x in (right_sp["stu_text"], right_sp["skep_text"]) if x)
                    if right_sp is not None
                    else ()
                )
                center_alts = tuple(x for x in (sp["stu_text"], sp["skep_text"]) if x)

                def _compose_win(center: str) -> str:
                    parts = [p for p in (left_ctx, center.strip(), right_ctx) if p]
                    return " ".join(parts)

                stu_win = _compose_win(sp["stu_text"])
                skep_win = _compose_win(sp["skep_text"])
                tea_win_greedy = tea_w_dec["text"]
                cands_raw = tea_w_dec["candidates"][:4]
                ctc_lp_map = {t: lp for t, lp in cands_raw}

                unique_wins: list[str] = []
                for cand_txt in [tea_win_greedy, stu_win, skep_win] + [c for c, _ in cands_raw]:
                    if cand_txt and cand_txt not in unique_wins:
                        unique_wins.append(cand_txt)
                        if len(unique_wins) >= 6:
                            break

                winner_win = tea_win_greedy or sp["stu_text"] or sp["skep_text"]
                aed_margin = 2.0
                l2r_disagree = 0.0
                ranked_wins: list[str] = list(unique_wins)
                if len(unique_wins) >= 2:
                    if self._arbiter is not None and tea_w_enc is not None:
                        if arb_scores is not None and left_ctx == left_stu:
                            mean_lps, l2r_lps, r2l_lps = arb_scores
                        else:
                            mean_lps, l2r_lps, r2l_lps = self._arbiter.score_candidates(tea_w_enc, unique_wins)
                        l2r_top = unique_wins[int(np.argmax(l2r_lps))]
                        r2l_top = unique_wins[int(np.argmax(r2l_lps))]
                        l2r_disagree = (
                            1.0
                            if _norm_unicode(l2r_top, norm_mode) != _norm_unicode(r2l_top, norm_mode)
                            else 0.0
                        )
                        token_lens = [len(self._arbiter._encode_nfd(c)) + 1 for c in unique_wins]
                        winner_win, aed_margin, scored_wins = score_arbiter_candidates(
                            unique_wins,
                            mean_lps,
                            ctc_lp_map=ctc_lp_map,
                            tea_win_greedy=tea_win_greedy,
                            stu_win=stu_win,
                            skep_win=skep_win,
                            stu_cc=float(sp["stu_cc"]),
                            skep_cc=float(sp["skep_cc"]),
                            low_contrast=line_low_contrast,
                            token_lens=token_lens,
                            char_lm=eff_lm,
                            lexicon=eff_lexicon,
                            doc_prior=doc_prior,
                            use_aed=True,
                            normalize_unicode=norm_mode,
                        )
                    else:
                        winner_win, aed_margin, scored_wins = score_arbiter_candidates(
                            unique_wins,
                            [],
                            ctc_lp_map=ctc_lp_map,
                            tea_win_greedy=tea_win_greedy,
                            stu_win=stu_win,
                            skep_win=skep_win,
                            stu_cc=float(sp["stu_cc"]),
                            skep_cc=float(sp["skep_cc"]),
                            low_contrast=line_low_contrast,
                            token_lens=None,
                            char_lm=eff_lm,
                            lexicon=eff_lexicon,
                            doc_prior=doc_prior,
                            use_aed=False,
                            normalize_unicode=norm_mode,
                        )
                    if scored_wins:
                        ranked_wins = [cand_txt for _, cand_txt in scored_wins]

                tea_center = extract_center_span(
                    tea_win_greedy,
                    left_ctx,
                    right_ctx,
                    sp["stu_text"] or sp["skep_text"],
                    left_alts=left_alts,
                    right_alts=right_alts,
                    center_alts=center_alts,
                    normalize_unicode=norm_mode,
                )
                pred_center = extract_center_span(
                    winner_win,
                    left_ctx,
                    right_ctx,
                    tea_center,
                    left_alts=left_alts,
                    right_alts=right_alts,
                    center_alts=center_alts,
                    normalize_unicode=norm_mode,
                )
                tea_win_cc, tea_win_m12, center_confs, _center_margs, center_txt_for_confs = extract_center_char_metrics(
                    tea_w_dec,
                    pred_center or tea_center,
                    normalize_unicode=norm_mode,
                )
                tea_differs_winner = (
                    _norm_unicode(tea_win_greedy, norm_mode) != _norm_unicode(winner_win, norm_mode)
                )
                tea_differs_stu = (
                    _norm_unicode(tea_win_greedy, norm_mode) != _norm_unicode(stu_win, norm_mode)
                )
                if l2r_disagree > 0.0 or tea_differs_winner or tea_differs_stu:
                    line_had_disagreement = True
                u_b = build_stratum_b_features(
                    tea_win_cc=tea_win_cc,
                    tea_win_m12=tea_win_m12,
                    aed_margin=aed_margin,
                    l2r_disagree=l2r_disagree,
                    tea_differs_winner=tea_differs_winner,
                    stu_cc=float(sp["stu_cc"]),
                    skep_cc=float(sp["skep_cc"]),
                )
                lex_mult = compute_lexical_risk_multiplier(
                    pred_center,
                    lexicon=eff_lexicon,
                    doc_prior=doc_prior,
                )
                if active_gate is not None:
                    raw_risk_b, _ = active_gate.evaluate_stratum_b(u_b)
                    eff_risk_b = float(raw_risk_b) * lex_mult
                    span_ok = eff_risk_b <= active_gate.tau_b
                else:
                    eff_risk_b = max(0.0, 1.0 - tea_win_cc) * lex_mult
                    span_ok = tea_win_cc >= 0.85
                if not span_ok:
                    alt_words = tuple(w for w in (sp["stu_text"], sp["skep_text"], tea_center) if w)
                    sev = classify_review_span_severity(
                        pred_center,
                        alt_words,
                        center_confs,
                        center_txt_for_confs,
                    )
                    raw_word_cands: list[str] = []
                    for cand_win in ranked_wins:
                        cw = extract_center_span(
                            cand_win,
                            left_ctx,
                            right_ctx,
                            tea_center,
                            left_alts=left_alts,
                            right_alts=right_alts,
                            center_alts=center_alts,
                            normalize_unicode=norm_mode,
                        )
                        if cw:
                            raw_word_cands.append(cw)
                    raw_word_cands.extend([tea_center, sp["stu_text"], sp["skep_text"]])
                    cands_b = collect_review_candidates(
                        pred_center,
                        raw_word_cands,
                        max_items=4,
                        normalize_unicode=norm_mode,
                    )
                    crc_flagged_spans += 1
                    if sev == "letter":
                        crc_flagged_letter_spans += 1
                    else:
                        crc_flagged_minor_spans += 1
                    line_crc_flagged = True
                    word_review_meta.append((sev, round(eff_risk_b, 5), "B", cands_b))
                else:
                    word_review_meta.append(None)
                    if (
                        self._book_adapter is not None
                        and tea_w_enc is not None
                        and tea_win_cc >= 0.92
                    ):
                        self._book_adapter.observe_ctc_aligned(
                            tea_w_enc,
                            tea_w_lg_raw,
                            min_frame_prob=0.92,
                            weight=1.0,
                        )
                pred_words.append(pred_center)
                span_confs.append(tea_win_cc if tea_win_cc > 0.0 else float(sp["stu_cc"]))

            if line_escalated:
                escalated_lines += 1
            else:
                accepted_cnt += 1
            if line_crc_flagged:
                crc_flagged_lines += 1

            joined_chunks: list[str] = []
            raw_review_items: list[tuple[int, int, Literal["letter", "minor"], float, Literal["A", "B"], list[str]]] = []
            cursor_pos = 0
            for raw_w, r_meta in zip(pred_words, word_review_meta):
                w_norm = unicodedata.normalize(self.meta.normalize_unicode, raw_w or "")
                if not w_norm:
                    continue
                if joined_chunks:
                    cursor_pos += 1
                s_off = cursor_pos
                e_off = s_off + len(w_norm)
                joined_chunks.append(w_norm)
                cursor_pos = e_off
                if r_meta is not None:
                    raw_review_items.append((s_off, e_off, r_meta[0], r_meta[1], r_meta[2], r_meta[3]))
            raw_joined_text = " ".join(joined_chunks)
            line_text = unicodedata.normalize(self.meta.normalize_unicode, raw_joined_text)
            mean_conf = float(sum(span_confs) / len(span_confs)) if span_confs else 0.0
            min_ch_conf = float(min(span_confs)) if span_confs else 0.0
            max_b_amb = float(max(stu_dec["max_blank_ambiguity"], skep_dec["max_blank_ambiguity"]))
            min_char_confs[orig_line.id] = min_ch_conf
            max_blank_ambs[orig_line.id] = max_b_amb

            lexical_edits: list[LexicalEdit] = []
            raw_text_for_alt: str | None = None
            if checker is not None and line_text:
                char_confs_line = (
                    stu_dec["char_confs"]
                    if len(stu_dec["char_confs"]) == len(line_text)
                    else [min_ch_conf] * len(line_text)
                )
                checked_text, edits = checker.check_line(line_text, char_confs_line, [])
                if edits and checked_text != line_text:
                    lexical_edits = edits
                    raw_text_for_alt = line_text
                    line_text = checked_text

            line_text = normalize_profile_script_homoglyphs(line_text, self.meta.script_profile)

            if not fast_draft and book_m7_context is not None and (line_escalated or line_crc_flagged):
                full_tea_lg = (
                    full_results[line_pos].get("full_tea_lg")
                    if line_pos in full_results
                    else None
                )
                if full_tea_lg is None:
                    ft_ten, _ = _get_teacher_line_tensor(orig_line.id, crops_by_id[orig_line.id])
                    ft_lg_raw, ft_enc = self._run_teacher_with_enc(ft_ten)
                    full_tea_lg_raw_2d = ft_lg_raw[0] if ft_lg_raw.ndim == 3 else ft_lg_raw
                    full_tea_enc_2d = (
                        (ft_enc[0] if ft_enc.ndim == 3 else ft_enc)
                        if ft_enc is not None
                        else None
                    )
                    full_tea_lg = (
                        self._book_adapter.adapt_logits(full_tea_enc_2d, full_tea_lg_raw_2d)
                        if (self._book_adapter is not None and self._book_adapter.is_ready and full_tea_enc_2d is not None)
                        else full_tea_lg_raw_2d
                    )
                m7_arbitrated += 1
                m7_txt, _m7_margin = arbitrate_book_m7_line(
                    line_id=orig_line.id,
                    cascade_text=line_text,
                    stu_text=str(stu_dec.get("text") or ""),
                    skep_text=str(skep_dec.get("text") or ""),
                    tea_logits=full_tea_lg,
                    stu_logits=stu_lg,
                    skep_logits=skep_logits_by_pos.get(line_pos),
                    alphabet=self.meta.alphabet,
                    blank_index=self.meta.blank_index,
                    normalize_unicode=self.meta.normalize_unicode,
                    static_lm=self.char_lm,
                    book_m7_context=book_m7_context,
                )
                m7_norm = normalize_profile_script_homoglyphs(m7_txt, self.meta.script_profile)
                if m7_norm and m7_norm != line_text:
                    m7_changed += 1
                    if raw_text_for_alt is None:
                        raw_text_for_alt = line_text
                    line_text = m7_norm

            final_review_spans: list[ReviewSpan] = []
            if raw_review_items and line_text:
                if line_text == raw_joined_text:
                    for s_off, e_off, sev, r_val, strat, r_cands in raw_review_items:
                        s_c = max(0, min(len(line_text), s_off))
                        e_c = max(s_c, min(len(line_text), e_off))
                        if e_c > s_c:
                            final_review_spans.append(
                                ReviewSpan(
                                    offset=s_c,
                                    length=e_c - s_c,
                                    severity=sev,
                                    risk=r_val,
                                    stratum=strat,
                                    candidates=r_cands,
                                )
                            )
                else:
                    n_raw = len(raw_joined_text)
                    n_fin = len(line_text)
                    c_map: list[int | None] = [None] * n_raw
                    sm_rev = difflib.SequenceMatcher(a=raw_joined_text, b=line_text, autojunk=False)
                    for tag, i1, i2, j1, j2 in sm_rev.get_opcodes():
                        if tag == "equal":
                            for k in range(i2 - i1):
                                c_map[i1 + k] = j1 + k
                        elif tag == "replace" and i2 > i1 and j2 > j1:
                            s_len = i2 - i1
                            t_len = j2 - j1
                            for k in range(s_len):
                                c_map[i1 + k] = j1 + min(t_len - 1, (k * t_len) // max(1, s_len))
                    for s_off, e_off, sev, r_val, strat, r_cands in raw_review_items:
                        mapped_pts = [
                            c_map[p]
                            for p in range(max(0, s_off), min(n_raw, e_off))
                            if c_map[p] is not None
                        ]
                        if not mapped_pts:
                            continue
                        ns = max(0, min(n_fin, min(mapped_pts)))
                        ne = max(ns, min(n_fin, max(mapped_pts) + 1))
                        if ne > ns:
                            final_review_spans.append(
                                ReviewSpan(
                                    offset=ns,
                                    length=ne - ns,
                                    severity=sev,
                                    risk=r_val,
                                    stratum=strat,
                                    candidates=r_cands,
                                )
                            )

            updated = orig_line.model_copy(deep=True)
            _upsert_optical_hypothesis(updated, text=line_text, conf=mean_conf, model_id=self.meta.model_id)
            if raw_text_for_alt is not None and raw_text_for_alt != line_text:
                updated.hypotheses.append(
                    Hypothesis(
                        source="optical_alt",
                        text=raw_text_for_alt,
                        conf=round(mean_conf, 4),
                        model_id=f"{self.meta.model_id}:optical_raw",
                    )
                )
            elif stu_dec["text"] and unicodedata.normalize("NFC", stu_dec["text"]) != line_text:
                updated.hypotheses.append(
                    Hypothesis(
                        source="optical_alt",
                        text=stu_dec["text"],
                        conf=round(float(stu_dec["mean_conf"]), 4),
                        model_id=stu.meta.model_id,
                    )
                )

            updated.text = line_text
            updated.conf = round(max(0.0, min(1.0, mean_conf)), 4)
            updated.lexical_edits = lexical_edits
            updated.review_spans = final_review_spans
            updated.char_positions = (
                ctc_align_char_positions(
                    stu_lg,
                    line_text,
                    alphabet=stu.meta.alphabet,
                    blank_index=stu.meta.blank_index,
                    normalize_unicode=stu.meta.normalize_unicode,
                    content_x_start=stu_x_span[0],
                    content_x_end=stu_x_span[1],
                )
                if line_text
                else None
            )
            if line_crc_flagged and line_had_disagreement:
                updated.status = "disagree"
            elif line_crc_flagged or not line_text or mean_conf < low_conf_threshold or min_ch_conf < 0.65:
                updated.status = "low_conf"
            else:
                updated.status = "ok"

            styles: list[ColorSpan] = []
            if stu_aux is not None:
                aux_styled_ids.add(orig_line.id)
                if stu_dec["text"] == line_text:
                    stu_char_pos = updated.char_positions
                elif stu_dec["text"]:
                    stu_char_pos = ctc_align_char_positions(
                        stu_lg,
                        stu_dec["text"],
                        alphabet=stu.meta.alphabet,
                        blank_index=stu.meta.blank_index,
                        normalize_unicode=stu.meta.normalize_unicode,
                        content_x_start=stu_x_span[0],
                        content_x_end=stu_x_span[1],
                    )
                else:
                    stu_char_pos = None
                raw_styles = stu._decode_aux_styles(stu_aux, stu_char_pos, stu_dec["text"], stu_x_span)
                if raw_styles:
                    tmp_stu = orig_line.model_copy(deep=True)
                    tmp_stu.text = stu_dec["text"]
                    tmp_stu.styles = raw_styles
                    styles = self._transfer_aux_styles(tmp_stu, updated)
            if effective_detect_rubric:
                rubrics = detect_rubric_spans(rgb_np, updated)
                if rubrics:
                    styles.extend(rubrics)
            if styles or effective_detect_rubric or stu_aux is not None:
                # Gate neural rubric spans on B&W/yellowed lines without actual cinnabar ink
                if any(sp.kind == "rubric" for sp in styles):
                    pts_l = updated.polygon or updated.baseline
                    if pts_l:
                        xs_l = [p[0] for p in pts_l]
                        ys_l = [p[1] for p in pts_l]
                        x0_l = max(0, min(xs_l))
                        y0_l = max(0, min(ys_l))
                        x1_l = min(rgb_np.shape[1], max(xs_l) + 1)
                        y1_l = min(rgb_np.shape[0], max(ys_l) + 1)
                        if x1_l > x0_l and y1_l > y0_l:
                            if int(is_rubric_mask(rgb_np[y0_l:y1_l, x0_l:x1_l]).sum()) < 8:
                                styles = [sp for sp in styles if sp.kind != "rubric"]
                updated.styles = coalesce_color_spans(styles, text=updated.text)
            if doc_prior is not None and line_text:
                doc_prior.observe_line(line_text, mean_conf, min_ch_conf, verified=False)
            pass1_records[orig_line.id] = {
                "line_id": orig_line.id,
                "cascade_pred": line_text,
                "stu_pred": str(stu_dec.get("text") or ""),
                "skep_pred": str(skep_dec.get("text") or ""),
                "stu_min_char_conf": float(stu_dec.get("min_char_conf", 0.0)),
                "skep_min_char_conf": float(skep_dec.get("min_char_conf", 0.0)),
                "conf": round(max(0.0, min(1.0, mean_conf)), 4),
                "status": updated.status,
                **build_pass1_wave2_fields(
                    line_text,
                    conf=mean_conf,
                    hypotheses=updated.hypotheses,
                    review_spans=updated.review_spans,
                    lexical_edits=updated.lexical_edits,
                    stu_pred=str(stu_dec.get("text") or ""),
                    skep_pred=str(skep_dec.get("text") or ""),
                    stu_min_char_conf=float(stu_dec.get("min_char_conf", 0.0)),
                    skep_min_char_conf=float(skep_dec.get("min_char_conf", 0.0)),
                    char_lm=char_lm_override or self.char_lm,
                ),
            }
            out[orig_idx] = updated

        adapter_stats = self._book_adapter.stats() if self._book_adapter is not None else None
        self.last_pass1_line_records = pass1_records
        self.last_cascade_stats = {
            "student_accepted": accepted_cnt,
            "tier0_skipped_skeptic": tier0_skipped_cnt,
            "teacher_escalated": escalated_lines,
            "full_line_teacher": full_line_teacher_cnt,
            "total": len(pending_items),
            "total_words": total_words,
            "stratum_a_spans": stratum_a_spans,
            "stratum_b_spans": stratum_b_spans,
            "crc_flagged_spans": crc_flagged_spans,
            "crc_flagged_letter_spans": crc_flagged_letter_spans,
            "crc_flagged_minor_spans": crc_flagged_minor_spans,
            "crc_flagged_lines": crc_flagged_lines,
            "review_target_cer": round(active_target_cer, 4),
            "edge_expanded_spans": edge_expanded_spans,
            "dual_view_restored_wins": dual_view_restored_wins,
            "fast_draft": int(bool(fast_draft)),
            "m7_arbitrated": m7_arbitrated,
            "m7_changed": m7_changed,
            "book_adapter_frames": int(adapter_stats["total_frames"]) if adapter_stats is not None else 0,
            "book_adapter_ready": int(bool(adapter_stats["ready"])) if adapter_stats is not None else 0,
        }
        self._last_min_char_confs = min_char_confs
        self._last_max_blank_ambiguities = max_blank_ambs
        self.last_aux_styled_line_ids = aux_styled_ids
        return [ln for ln in out if ln is not None]

    def _decode_aux_styles(
        self,
        style_logits: np.ndarray | None,
        char_positions: list[float] | None,
        text: str,
        content_x_span: tuple[float, float],
    ) -> list[ColorSpan]:
        if style_logits is None or not text or not self.meta.aux_style_labels:
            return []
        from typolith.engines.geometry import snap_span_to_words

        arr = np.asarray(style_logits, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] != len(self.meta.aux_style_labels):
            return []
        shifted = arr - np.max(arr, axis=-1, keepdims=True)
        exps = np.exp(shifted)
        probs = exps / np.maximum(np.sum(exps, axis=-1, keepdims=True), 1e-12)
        # Apply 3-frame [0.25, 0.5, 0.25] moving average along T to suppress 1-frame spikes.
        if probs.shape[0] >= 3:
            smoothed = probs.copy()
            smoothed[1:-1] = 0.25 * probs[:-2] + 0.5 * probs[1:-1] + 0.25 * probs[2:]
            probs = smoothed
        thr_by_kind: dict[str, float] = {
            "bold": 0.68,
            "italic": 0.62,
            "spaced": 0.70,
            "rubric": 0.60,
        }
        valid_kinds: set[str] = {"rubric", "bold", "italic", "cs", "spaced", "greek", "latin", "superscript"}
        default_colors = CANONICAL_SPAN_COLORS
        t_steps = int(probs.shape[0])
        x0, x1 = float(content_x_span[0]), float(content_x_span[1])
        span_w = max(1e-6, x1 - x0)
        n_ch = len(text)
        pos_list = (
            char_positions
            if (char_positions is not None and len(char_positions) == n_ch)
            else [(i + 0.5) / float(max(1, n_ch)) for i in range(n_ch)]
        )
        per_char_kind: list[str | None] = []
        for pos in pos_list:
            fx = x0 + max(0.0, min(1.0, float(pos))) * span_w
            t_idx = max(0, min(t_steps - 1, int(round(fx * max(0, t_steps - 1)))))
            cls_idx = int(np.argmax(probs[t_idx]))
            p_val = float(probs[t_idx, cls_idx])
            lbl = str(self.meta.aux_style_labels[cls_idx]).strip().lower()
            min_p = thr_by_kind.get(lbl, 0.65)
            if p_val >= min_p and lbl in valid_kinds:
                per_char_kind.append(lbl)
            else:
                per_char_kind.append(None)

        raw_spans: list[tuple[int, int, str]] = []
        cur_kind: str | None = None
        cur_start = 0
        for i, k in enumerate(per_char_kind):
            if k == cur_kind:
                continue
            if cur_kind is not None:
                raw_spans.append((cur_start, i, cur_kind))
            cur_kind = k
            cur_start = i
        if cur_kind is not None:
            raw_spans.append((cur_start, n_ch, cur_kind))

        merged_raw: list[tuple[int, int, str]] = []
        for s0, e0, kind in raw_spans:
            if merged_raw and merged_raw[-1][2] == kind:
                ps, pe, _ = merged_raw[-1]
                gap = text[pe:s0]
                if len(gap) <= 2 and not any(unicodedata.category(c).startswith("L") for c in gap):
                    merged_raw[-1] = (ps, e0, kind)
                    continue
            merged_raw.append((s0, e0, kind))

        spans: list[ColorSpan] = []
        for s0, e0, kind in merged_raw:
            if kind in ("bold", "italic", "spaced"):
                snapped = snap_span_to_words(text, s0, e0)
                if snapped is not None:
                    s0, e0 = snapped
            snippet = text[s0:e0]
            if not snippet.strip():
                continue
            letters = sum(1 for c in snippet if unicodedata.category(c).startswith("L"))
            if kind == "bold" and letters < 2:
                continue
            if kind == "italic" and (len(snippet.strip()) < 2 or letters < 1):
                continue
            if kind == "spaced" and letters < 3:
                continue
            spans.append(
                ColorSpan(
                    offset=s0,
                    length=e0 - s0,
                    color=default_colors.get(kind, "#111111"),
                    kind=kind,  # type: ignore[arg-type]
                )
            )
        return spans

    def _resolve_batch_size(self, has_gpu_ep: bool | None = None) -> int:
        """Resolve micro-batch size: env, then model meta, then 24 on CUDA / 8 on other GPU / 1 on CPU."""
        if has_gpu_ep is None:
            has_gpu_ep = self._has_gpu_ep
        raw = os.environ.get("TYPOLITH_ONNX_BATCH_SIZE", "").strip()
        if raw:
            try:
                return max(1, min(_MAX_BATCH_SIZE, int(raw)))
            except ValueError:
                pass
        if self.meta.preferred_batch_size is not None:
            return max(1, min(_MAX_BATCH_SIZE, int(self.meta.preferred_batch_size)))
        if has_gpu_ep:
            providers = getattr(self, "providers", ())
            if "CUDAExecutionProvider" in providers:
                return _CUDA_DEFAULT_BATCH_SIZE
            return _GPU_DEFAULT_BATCH_SIZE
        return 1

    def _run_logits_chunk(
        self,
        tensors: list[np.ndarray],
        idxs: list[int],
        results: list[np.ndarray | None],
        *,
        w_axis: int,
        use_edge_bg: bool,
        pad_val: float,
        mult: int,
    ) -> None:
        chunk = [tensors[i] for i in idxs]
        if len(chunk) == 1 or self._batch_rejected:
            for i in idxs:
                results[i] = self._run_logits(tensors[i])
            return
        orig_ws = [int(t.shape[w_axis]) for t in chunk]
        raw_batch_w = max(orig_ws)
        if raw_batch_w <= 4096 and (self._has_gpu_ep or (is_low_ram_host() and not use_edge_bg)):
            batch_w = bucket_line_width(
                raw_batch_w,
                width_multiple=mult,
                max_width=max(raw_batch_w, int(self.meta.max_width)),
            )
        else:
            batch_w = raw_batch_w
            if batch_w % mult:
                batch_w += mult - batch_w % mult
        sample_shape = list(chunk[0].shape[1:])
        sample_shape[w_axis - 1] = batch_w
        if use_edge_bg:
            batch_arr = np.empty((len(chunk), *sample_shape), dtype=np.float32)
        else:
            batch_arr = np.full((len(chunk), *sample_shape), pad_val, dtype=np.float32)
        for k, (ten, ow) in enumerate(zip(chunk, orig_ws)):
            if self.meta.input_layout == "NCHW":
                batch_arr[k, :, :, :ow] = ten[0]
                if use_edge_bg and ow < batch_w:
                    batch_arr[k, :, :, ow:] = ten[0, :, :, -1:]
            else:
                batch_arr[k, :, :ow, :] = ten[0]
                if use_edge_bg and ow < batch_w:
                    batch_arr[k, :, ow:, :] = ten[0, :, -1:, :]
        try:
            if batch_w >= 2048:
                try:
                    run_out = self.session.run(
                        [self.output_name],
                        {self.input_name: batch_arr},
                        run_options=make_ort_run_options(shrink_arena=True, shrink_gpu=bool(self._has_gpu_ep)),
                    )
                except TypeError:
                    run_out = self.session.run([self.output_name], {self.input_name: batch_arr})
            else:
                run_out = self.session.run([self.output_name], {self.input_name: batch_arr})
            raw = np.asarray(run_out[0], dtype=np.float32)
            if raw.ndim != 3 or raw.shape[0] != len(chunk):
                raise ValueError("unexpected batched output shape")
        except ValueError:
            self._batch_rejected = True
            for i in idxs:
                results[i] = self._run_logits(tensors[i])
            return
        except Exception:
            if len(idxs) <= 2:
                self._batch_rejected = True
                for i in idxs:
                    results[i] = self._run_logits(tensors[i])
                return
            mid = len(idxs) // 2
            self._run_logits_chunk(
                tensors, idxs[:mid], results,
                w_axis=w_axis, use_edge_bg=use_edge_bg, pad_val=pad_val, mult=mult,
            )
            self._run_logits_chunk(
                tensors, idxs[mid:], results,
                w_axis=w_axis, use_edge_bg=use_edge_bg, pad_val=pad_val, mult=mult,
            )
            return
        out_t = int(raw.shape[1])
        for k, i in enumerate(idxs):
            orig_t = max(1, min(out_t, int(round(orig_ws[k] * out_t / batch_w))))
            results[i] = raw[k : k + 1, :orig_t, :]

    def _run_logits_batch(self, tensors: list[np.ndarray], batch_size: int) -> list[np.ndarray]:
        """Run width-sorted micro-batches on a dynamic-batch session; falls back to B=1."""
        bs = max(1, int(batch_size))
        if bs <= 1 or not self._dynamic_batch or self._batch_rejected or len(tensors) <= 1:
            return [self._run_logits(t) for t in tensors]

        w_axis = 3 if self.meta.input_layout == "NCHW" else 2
        use_edge_bg = getattr(self.meta, "pad_mode", "constant") == "edge_bg"
        pad_val = _compute_line_pad_value(self.meta)
        mult = max(1, int(self.meta.width_multiple))
        order = sorted(range(len(tensors)), key=lambda i: -int(tensors[i].shape[w_axis]))
        results: list[np.ndarray | None] = [None] * len(tensors)
        for start in range(0, len(order), bs):
            self._run_logits_chunk(
                tensors,
                order[start : start + bs],
                results,
                w_axis=w_axis,
                use_edge_bg=use_edge_bg,
                pad_val=pad_val,
                mult=mult,
            )
        return [r for r in results if r is not None]

    def _run_logits_batch_coreml(
        self,
        tensors: list[np.ndarray],
        bucket_w: int,
        batch_size: int,
    ) -> list[np.ndarray]:
        """Run a batch of tensors on a static ``(batch_size, ..., bucket_w)`` CoreML session."""
        if not tensors:
            return []
        bs = max(1, int(batch_size))
        if len(tensors) > bs:
            raise ValueError(f"Chunk size {len(tensors)} exceeds static batch_size {bs}")

        w_axis = 3 if self.meta.input_layout == "NCHW" else 2
        use_edge_bg = getattr(self.meta, "pad_mode", "constant") == "edge_bg"
        pad_val = _compute_line_pad_value(self.meta)
        sample_shape = list(tensors[0].shape[1:])
        sample_shape[w_axis - 1] = int(bucket_w)

        batch_arr = np.full((bs, *sample_shape), pad_val, dtype=np.float32)
        orig_ws: list[int] = []
        for idx, ten in enumerate(tensors):
            ow = int(ten.shape[w_axis])
            orig_ws.append(ow)
            if self.meta.input_layout == "NCHW":
                batch_arr[idx, :, :, :ow] = ten[0]
                if use_edge_bg and ow < bucket_w:
                    batch_arr[idx, :, :, ow:] = ten[0, :, :, -1:]
            else:
                batch_arr[idx, :, :ow, :] = ten[0]
                if use_edge_bg and ow < bucket_w:
                    batch_arr[idx, :, ow:, :] = ten[0, :, -1:, :]

        cm_sess, out_t, cm_in, cm_out = self._get_coreml_bucket_session(int(bucket_w), batch_size=bs)
        raw = np.asarray(cm_sess.run([cm_out], {cm_in: batch_arr})[0], dtype=np.float32)
        if raw.ndim == 2:
            raw = raw[np.newaxis, :, :]

        sliced: list[np.ndarray] = []
        for idx, ow in enumerate(orig_ws):
            orig_t = max(1, min(out_t, int(round(ow * out_t / bucket_w))))
            sliced.append(raw[idx : idx + 1, :orig_t, :])
        return sliced

    def _run_outputs_chunk(
        self,
        tensors: list[np.ndarray],
        idxs: list[int],
        results: list[tuple[np.ndarray, np.ndarray | None] | None],
        *,
        out_names: list[str],
        w_axis: int,
        use_edge_bg: bool,
        pad_val: float,
        mult: int,
    ) -> None:
        chunk = [tensors[i] for i in idxs]
        if len(chunk) == 1 or self._batch_rejected:
            for i in idxs:
                results[i] = self._run_outputs(tensors[i])
            return
        orig_ws = [int(t.shape[w_axis]) for t in chunk]
        raw_batch_w = max(orig_ws)
        if raw_batch_w <= 4096 and (self._has_gpu_ep or (is_low_ram_host() and not use_edge_bg)):
            batch_w = bucket_line_width(
                raw_batch_w,
                width_multiple=mult,
                max_width=max(raw_batch_w, int(self.meta.max_width)),
            )
        else:
            batch_w = raw_batch_w
            if batch_w % mult:
                batch_w += mult - batch_w % mult
        sample_shape = list(chunk[0].shape[1:])
        sample_shape[w_axis - 1] = batch_w
        if use_edge_bg:
            batch_arr = np.empty((len(chunk), *sample_shape), dtype=np.float32)
        else:
            batch_arr = np.full((len(chunk), *sample_shape), pad_val, dtype=np.float32)
        for k, (ten, ow) in enumerate(zip(chunk, orig_ws)):
            if self.meta.input_layout == "NCHW":
                batch_arr[k, :, :, :ow] = ten[0]
                if use_edge_bg and ow < batch_w:
                    batch_arr[k, :, :, ow:] = ten[0, :, :, -1:]
            else:
                batch_arr[k, :, :ow, :] = ten[0]
                if use_edge_bg and ow < batch_w:
                    batch_arr[k, :, ow:, :] = ten[0, :, -1:, :]
        try:
            if batch_w >= 2048:
                try:
                    outs = self.session.run(
                        out_names,
                        {self.input_name: batch_arr},
                        run_options=make_ort_run_options(shrink_arena=True, shrink_gpu=bool(self._has_gpu_ep)),
                    )
                except TypeError:
                    outs = self.session.run(out_names, {self.input_name: batch_arr})
            else:
                outs = self.session.run(out_names, {self.input_name: batch_arr})
            raw0 = np.asarray(outs[0], dtype=np.float32)
            if raw0.ndim != 3 or raw0.shape[0] != len(chunk):
                raise ValueError("unexpected batched output shape")
            raw1 = np.asarray(outs[1], dtype=np.float32) if len(outs) >= 2 else None
            if raw1 is not None and (raw1.ndim != 3 or raw1.shape[0] != len(chunk)):
                raw1 = None
        except ValueError:
            self._batch_rejected = True
            for i in idxs:
                results[i] = self._run_outputs(tensors[i])
            return
        except Exception:
            if len(idxs) <= 2:
                self._batch_rejected = True
                for i in idxs:
                    results[i] = self._run_outputs(tensors[i])
                return
            mid = len(idxs) // 2
            self._run_outputs_chunk(
                tensors, idxs[:mid], results,
                out_names=out_names, w_axis=w_axis, use_edge_bg=use_edge_bg, pad_val=pad_val, mult=mult,
            )
            self._run_outputs_chunk(
                tensors, idxs[mid:], results,
                out_names=out_names, w_axis=w_axis, use_edge_bg=use_edge_bg, pad_val=pad_val, mult=mult,
            )
            return
        out_t = int(raw0.shape[1])
        for k, i in enumerate(idxs):
            orig_t = max(1, min(out_t, int(round(orig_ws[k] * out_t / batch_w))))
            aux_k = None
            if raw1 is not None:
                aux_t = int(raw1.shape[1])
                aux_orig_t = max(1, min(aux_t, int(round(orig_ws[k] * aux_t / batch_w))))
                aux_k = raw1[k : k + 1, :aux_orig_t, :]
            results[i] = (raw0[k : k + 1, :orig_t, :], aux_k)

    def _run_outputs_batch(
        self,
        tensors: list[np.ndarray],
        batch_size: int,
    ) -> list[tuple[np.ndarray, np.ndarray | None]]:
        """Run width-sorted micro-batches returning primary CTC logits and optional aux style logits."""
        if not self.has_aux_style_head:
            return [(lg, None) for lg in self._run_logits_batch(tensors, batch_size)]
        bs = max(1, int(batch_size))
        if bs <= 1 or not self._dynamic_batch or self._batch_rejected or len(tensors) <= 1:
            return [self._run_outputs(t) for t in tensors]

        w_axis = 3 if self.meta.input_layout == "NCHW" else 2
        use_edge_bg = getattr(self.meta, "pad_mode", "constant") == "edge_bg"
        pad_val = _compute_line_pad_value(self.meta)
        mult = max(1, int(self.meta.width_multiple))
        out_names = self._aux_style_output_names()
        order = sorted(range(len(tensors)), key=lambda i: -int(tensors[i].shape[w_axis]))
        results: list[tuple[np.ndarray, np.ndarray | None] | None] = [None] * len(tensors)
        for start in range(0, len(order), bs):
            self._run_outputs_chunk(
                tensors,
                order[start : start + bs],
                results,
                out_names=out_names,
                w_axis=w_axis,
                use_edge_bg=use_edge_bg,
                pad_val=pad_val,
                mult=mult,
            )
        return [r for r in results if r is not None]

    def _run_outputs_batch_coreml(
        self,
        tensors: list[np.ndarray],
        bucket_w: int,
        batch_size: int,
    ) -> list[tuple[np.ndarray, np.ndarray | None]]:
        """Run a batch on a static CoreML session returning primary CTC logits and optional aux style logits."""
        if not self.has_aux_style_head:
            return [(lg, None) for lg in self._run_logits_batch_coreml(tensors, bucket_w=bucket_w, batch_size=batch_size)]
        if not tensors:
            return []
        bs = max(1, int(batch_size))
        if len(tensors) > bs:
            raise ValueError(f"Chunk size {len(tensors)} exceeds static batch_size {bs}")

        w_axis = 3 if self.meta.input_layout == "NCHW" else 2
        use_edge_bg = getattr(self.meta, "pad_mode", "constant") == "edge_bg"
        pad_val = _compute_line_pad_value(self.meta)
        sample_shape = list(tensors[0].shape[1:])
        sample_shape[w_axis - 1] = int(bucket_w)

        batch_arr = np.full((bs, *sample_shape), pad_val, dtype=np.float32)
        orig_ws: list[int] = []
        for idx, ten in enumerate(tensors):
            ow = int(ten.shape[w_axis])
            orig_ws.append(ow)
            if self.meta.input_layout == "NCHW":
                batch_arr[idx, :, :, :ow] = ten[0]
                if use_edge_bg and ow < bucket_w:
                    batch_arr[idx, :, :, ow:] = ten[0, :, :, -1:]
            else:
                batch_arr[idx, :, :ow, :] = ten[0]
                if use_edge_bg and ow < bucket_w:
                    batch_arr[idx, :, ow:, :] = ten[0, :, -1:, :]

        cm_sess, out_t, cm_in, _ = self._get_coreml_bucket_session(int(bucket_w), batch_size=bs)
        out_names = self._aux_style_output_names(cm_sess)
        outs = cm_sess.run(out_names, {cm_in: batch_arr})
        raw0 = np.asarray(outs[0], dtype=np.float32)
        if raw0.ndim == 2:
            raw0 = raw0[np.newaxis, :, :]
        raw1 = np.asarray(outs[1], dtype=np.float32) if len(outs) >= 2 else None
        if raw1 is not None and raw1.ndim == 2:
            raw1 = raw1[np.newaxis, :, :]

        sliced: list[tuple[np.ndarray, np.ndarray | None]] = []
        for idx, ow in enumerate(orig_ws):
            orig_t = max(1, min(out_t, int(round(ow * out_t / bucket_w))))
            aux_k = None
            if raw1 is not None:
                aux_t = int(raw1.shape[1])
                aux_orig_t = max(1, min(aux_t, int(round(ow * aux_t / bucket_w))))
                aux_k = raw1[idx : idx + 1, :aux_orig_t, :]
            sliced.append((raw0[idx : idx + 1, :orig_t, :], aux_k))
        return sliced

    def _decode_logits_to_line(
        self,
        line: TextLine,
        logits: np.ndarray,
        *,
        rgb_np: np.ndarray,
        low_conf_threshold: float,
        detect_rubric: bool,
        content_x_span: tuple[float, float] = (0.0, 1.0),
        char_lm_override: CharNgramLM | BlendedCharLM | None = None,
        doc_prior: DocumentLexiconPrior | None = None,
        enable_lexical_checker: bool = True,
        lexicon_override: CompactLexicon | None = None,
        aux_style_logits: np.ndarray | None = None,
        min_char_conf_out: dict[str, float] | None = None,
        max_blank_amb_out: dict[str, float] | None = None,
        aux_styled_out: set[str] | None = None,
    ) -> TextLine:
        eff_lm = char_lm_override if char_lm_override is not None else self.char_lm
        eff_lexicon = lexicon_override if lexicon_override is not None else self.lexicon
        eff_mode: DecoderMode = (
            "auto" if (char_lm_override is not None and self._decoder_mode == "greedy") else self._decoder_mode
        )
        use_checker = bool(
            enable_lexical_checker
            and (eff_lexicon is not None or doc_prior is not None or eff_lm is not None)
        )
        lexical_edits: list[LexicalEdit] = []
        raw_text_for_alt: str | None = None
        if use_checker or max_blank_amb_out is not None:
            dec = selective_ctc_decode_detailed(
                logits,
                alphabet=self.meta.alphabet,
                blank_index=self.meta.blank_index,
                normalize_unicode=self.meta.normalize_unicode,
                mode=eff_mode,
                char_lm=eff_lm,
                temperature=float(self.meta.temperature),
                force_beam_for_uncertain=use_checker,
            )
            text = dec.text
            mean_conf = dec.mean_conf
            min_char_conf = dec.min_char_conf
            if max_blank_amb_out is not None:
                max_blank_amb_out[line.id] = float(dec.max_blank_ambiguity)
            if use_checker and text:
                checker = VisualLexicalChecker(
                    lexicon=eff_lexicon,
                    char_lm=eff_lm,
                    doc_prior=doc_prior,
                )
                checked_text, edits = checker.check_line(text, dec.char_confs, dec.candidates)
                if edits and checked_text != text:
                    lexical_edits = edits
                    raw_text_for_alt = text
                    text = checked_text
        else:
            text, mean_conf, min_char_conf = selective_ctc_decode(
                logits,
                alphabet=self.meta.alphabet,
                blank_index=self.meta.blank_index,
                normalize_unicode=self.meta.normalize_unicode,
                mode=eff_mode,
                char_lm=eff_lm,
                temperature=float(self.meta.temperature),
            )
        if min_char_conf_out is not None:
            min_char_conf_out[line.id] = float(min_char_conf)
        text = normalize_profile_script_homoglyphs(text, self.meta.script_profile)

        updated = line.model_copy(deep=True)
        _upsert_optical_hypothesis(updated, text=text, conf=mean_conf, model_id=self.meta.model_id)
        if lexical_edits and raw_text_for_alt is not None:
            updated.hypotheses.append(
                Hypothesis(
                    source="optical_alt",
                    text=raw_text_for_alt,
                    conf=round(mean_conf, 4),
                    model_id=f"{self.meta.model_id}:optical_raw",
                )
            )
        updated.text = text
        updated.conf = round(mean_conf, 4)
        updated.lexical_edits = lexical_edits
        updated.char_positions = (
            ctc_align_char_positions(
                logits,
                text,
                alphabet=self.meta.alphabet,
                blank_index=self.meta.blank_index,
                normalize_unicode=self.meta.normalize_unicode,
                content_x_start=content_x_span[0],
                content_x_end=content_x_span[1],
            )
            if text
            else None
        )
        updated.status = (
            "low_conf"
            if (not text or mean_conf < low_conf_threshold or min_char_conf < 0.65)
            else "ok"
        )
        styles: list[ColorSpan] = []
        if aux_style_logits is not None:
            if aux_styled_out is not None:
                aux_styled_out.add(line.id)
            styles = self._decode_aux_styles(
                aux_style_logits,
                updated.char_positions,
                text,
                content_x_span,
            )
        if detect_rubric:
            rubrics = detect_rubric_spans(rgb_np, updated)
            if rubrics:
                styles.extend(rubrics)
        if styles or detect_rubric or aux_style_logits is not None:
            if any(sp.kind == "rubric" for sp in styles):
                pts_l = updated.polygon or updated.baseline
                if pts_l:
                    xs_l = [p[0] for p in pts_l]
                    ys_l = [p[1] for p in pts_l]
                    x0_l = max(0, min(xs_l))
                    y0_l = max(0, min(ys_l))
                    x1_l = min(rgb_np.shape[1], max(xs_l) + 1)
                    y1_l = min(rgb_np.shape[0], max(ys_l) + 1)
                    if x1_l > x0_l and y1_l > y0_l:
                        if int(is_rubric_mask(rgb_np[y0_l:y1_l, x0_l:x1_l]).sum()) < 8:
                            styles = [sp for sp in styles if sp.kind != "rubric"]
            updated.styles = coalesce_color_spans(styles, text=updated.text)
        if doc_prior is not None and text:
            doc_prior.observe_line(text, mean_conf, min_char_conf, verified=False)
        return updated

    @staticmethod
    def _transfer_aux_styles(stu_line: TextLine, teacher_line: TextLine) -> list[ColorSpan]:
        """Map non-rubric aux style spans from a student line onto a re-recognized teacher line."""
        stu_text = stu_line.text or ""
        tea_text = teacher_line.text or ""
        if not stu_text or not tea_text or not stu_line.styles:
            return []
        if stu_text == tea_text:
            return [sp.model_copy(deep=True) for sp in stu_line.styles]

        n_stu = len(stu_text)
        n_tea = len(tea_text)
        char_map: list[int | None] = [None] * n_stu
        sm = difflib.SequenceMatcher(a=stu_text, b=tea_text, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for k in range(i2 - i1):
                    char_map[i1 + k] = j1 + k
            elif tag == "replace" and (i2 > i1) and (j2 > j1):
                s_len = i2 - i1
                t_len = j2 - j1
                for k in range(s_len):
                    char_map[i1 + k] = j1 + min(t_len - 1, (k * t_len) // max(1, s_len))

        out: list[ColorSpan] = []
        for sp in stu_line.styles:
            s0 = max(0, int(sp.offset))
            s1 = min(n_stu, s0 + max(0, int(sp.length)))
            if s1 <= s0:
                continue
            mapped = [char_map[pos] for pos in range(s0, s1) if char_map[pos] is not None]
            if not mapped:
                continue
            t0 = max(0, min(n_tea - 1, min(mapped)))
            t1 = max(t0 + 1, min(n_tea, max(mapped) + 1))
            out.append(
                ColorSpan(
                    offset=t0,
                    length=t1 - t0,
                    color=sp.color,
                    kind=sp.kind,
                )
            )
        return out

    def recognize_lines(
        self,
        image_path: Path,
        lines: list[TextLine],
        low_conf_threshold: float = 0.85,
        detect_rubric: bool = True,
        rubric_preprocess: Literal["auto", "off", "cinnabar"] = "auto",
        normalize_dark: bool = False,
        restore_scan: RestoreMode = DEFAULT_RESTORE_MODE,
        page_image: Image.Image | None = None,
        char_lm_override: CharNgramLM | BlendedCharLM | None = None,
        doc_prior: DocumentLexiconPrior | None = None,
        enable_lexical_checker: bool = True,
        lexicon_override: CompactLexicon | None = None,
        precomputed_crops: dict[str, Image.Image] | None = None,
        _track_blank_ambiguity: bool = False,
        fast_draft: bool = False,
        only_line_ids: set[str] | None = None,
        review_strictness: str | float | None = None,
        book_m7_context: Any | None = None,
        recognition_mode: RecognitionMode = "auto",
        separator_boxes: Sequence[tuple[int, int, int, int]] | None = None,
    ) -> list[TextLine]:
        self.last_pass1_line_records = {}
        rgb_img, rgb_np = _load_page_rgb(image_path, page_image)
        if book_m7_context is not None and not bool(getattr(book_m7_context, "active", True)):
            book_m7_context = None
        eff_recognition_mode = _resolve_recognition_mode(recognition_mode)
        min_char_confs: dict[str, float] = {}
        max_blank_ambs: dict[str, float] = {}
        aux_styled_ids: set[str] = set()
        need_blank_amb = bool(_track_blank_ambiguity or self.meta.student_escalate_max_blank_ambiguity < 1.0)
        blank_amb_target: dict[str, float] | None = max_blank_ambs if need_blank_amb else None

        effective_rubric_preprocess = rubric_preprocess
        effective_detect_rubric = detect_rubric
        if rubric_preprocess == "auto" and not _page_has_cinnabar_candidates(rgb_np):
            effective_rubric_preprocess = "off"
            effective_detect_rubric = False

        out: list[TextLine | None] = [None] * len(lines)
        pending_items: list[tuple[int, TextLine]] = []
        for idx, line in enumerate(lines):
            if line.status == "verified" or (only_line_ids is not None and line.id not in only_line_ids):
                out[idx] = line
            else:
                pending_items.append((idx, line))

        crops_by_id: dict[str, Image.Image] = dict(precomputed_crops) if precomputed_crops is not None else {}
        if pending_items and self._uses_neighbor_aware_crop():
            missing_ids = {it[1].id for it in pending_items if it[1].id not in crops_by_id}
            if missing_ids:
                crops_by_id.update(
                    build_neighbor_aware_crops(
                        rgb_img,
                        lines,
                        only_line_ids=missing_ids,
                        separator_boxes=separator_boxes,
                    )
                )
        if eff_recognition_mode == "quality" and not fast_draft and pending_items and not self._has_active_book_adapter():
            missing_crop_lines = [it[1] for it in pending_items if it[1].id not in crops_by_id]
            if missing_crop_lines:
                crop_workers = min(4, self.line_workers) if (len(missing_crop_lines) >= 8 and self.line_workers > 1) else 1
                if crop_workers > 1:
                    for ln, (cr, _) in zip(
                        missing_crop_lines,
                        _get_optical_pool(crop_workers).map(lambda l: dewarp_baseline_crop(rgb_img, l), missing_crop_lines),
                    ):
                        crops_by_id[ln.id] = cr
                else:
                    for ln in missing_crop_lines:
                        crops_by_id[ln.id] = dewarp_baseline_crop(rgb_img, ln)[0]
            return self._recognize_lines_quality(
                out=out,
                pending_items=pending_items,
                crops_by_id=crops_by_id,
                rgb_img=rgb_img,
                rgb_np=rgb_np,
                low_conf_threshold=low_conf_threshold,
                effective_detect_rubric=effective_detect_rubric,
                effective_rubric_preprocess=effective_rubric_preprocess,
                normalize_dark=normalize_dark,
                restore_scan=restore_scan,
                char_lm_override=char_lm_override,
                doc_prior=doc_prior,
                enable_lexical_checker=enable_lexical_checker,
                lexicon_override=lexicon_override,
                review_strictness=review_strictness,
                book_m7_context=book_m7_context,
            )

        escalated_stu_by_id: dict[str, TextLine] = {}
        if self._student_engine is not None and self._skeptic_engine is not None and pending_items:
            missing_crop_lines = [it[1] for it in pending_items if it[1].id not in crops_by_id]
            if missing_crop_lines:
                crop_workers = min(4, self.line_workers) if (len(missing_crop_lines) >= 8 and self.line_workers > 1) else 1
                if crop_workers > 1:
                    for ln, (cr, _) in zip(
                        missing_crop_lines,
                        _get_optical_pool(crop_workers).map(lambda l: dewarp_baseline_crop(rgb_img, l), missing_crop_lines),
                    ):
                        crops_by_id[ln.id] = cr
                else:
                    for ln in missing_crop_lines:
                        crops_by_id[ln.id] = dewarp_baseline_crop(rgb_img, ln)[0]
            return self._recognize_lines_12in1(
                out=out,
                pending_items=pending_items,
                crops_by_id=crops_by_id,
                rgb_img=rgb_img,
                rgb_np=rgb_np,
                low_conf_threshold=low_conf_threshold,
                effective_detect_rubric=effective_detect_rubric,
                effective_rubric_preprocess=effective_rubric_preprocess,
                normalize_dark=normalize_dark,
                restore_scan=restore_scan,
                char_lm_override=char_lm_override,
                doc_prior=doc_prior,
                enable_lexical_checker=enable_lexical_checker,
                lexicon_override=lexicon_override,
                fast_draft=fast_draft,
                review_strictness=review_strictness,
                book_m7_context=book_m7_context,
            )

        if self._student_engine is not None and pending_items and not (self._has_active_book_adapter() and not fast_draft):
            missing_crop_lines = [it[1] for it in pending_items if it[1].id not in crops_by_id]
            if missing_crop_lines:
                crop_workers = min(4, self.line_workers) if (len(missing_crop_lines) >= 8 and self.line_workers > 1) else 1
                if crop_workers > 1:
                    for ln, (cr, _) in zip(
                        missing_crop_lines,
                        _get_optical_pool(crop_workers).map(lambda l: dewarp_baseline_crop(rgb_img, l), missing_crop_lines),
                    ):
                        crops_by_id[ln.id] = cr
                else:
                    for ln in missing_crop_lines:
                        crops_by_id[ln.id] = dewarp_baseline_crop(rgb_img, ln)[0]

            stu_lines = self._student_engine.recognize_lines(
                image_path=image_path,
                lines=[it[1] for it in pending_items],
                low_conf_threshold=low_conf_threshold,
                detect_rubric=effective_detect_rubric,
                rubric_preprocess=effective_rubric_preprocess,
                normalize_dark=normalize_dark,
                restore_scan=restore_scan,
                page_image=rgb_img,
                char_lm_override=char_lm_override or self.char_lm,
                doc_prior=doc_prior,
                enable_lexical_checker=enable_lexical_checker,
                lexicon_override=lexicon_override or self.lexicon,
                precomputed_crops=crops_by_id,
                _track_blank_ambiguity=self.meta.student_escalate_max_blank_ambiguity < 1.0,
            )
            escalate_items: list[tuple[int, TextLine]] = []
            accepted_cnt = 0
            for (orig_idx, orig_line), stu_line in zip(pending_items, stu_lines):
                stu_conf = float(stu_line.conf if stu_line.conf is not None else 0.0)
                stu_min_ch = float(self._student_engine._last_min_char_confs.get(stu_line.id, 1.0))
                stu_blank_amb = float(self._student_engine._last_max_blank_ambiguities.get(stu_line.id, 0.0))
                if (
                    stu_line.text
                    and stu_line.status != "low_conf"
                    and stu_conf >= self.meta.student_escalate_mean_conf
                    and stu_min_ch >= self.meta.student_escalate_min_char_conf
                    and stu_blank_amb <= self.meta.student_escalate_max_blank_ambiguity
                    and compute_structural_penalty(stu_line.text) <= 0.0
                ):
                    out[orig_idx] = stu_line
                    accepted_cnt += 1
                    min_char_confs[stu_line.id] = stu_min_ch
                    max_blank_ambs[stu_line.id] = stu_blank_amb
                    if stu_line.id in self._student_engine.last_aux_styled_line_ids:
                        aux_styled_ids.add(stu_line.id)
                else:
                    escalate_items.append((orig_idx, orig_line))
                    if stu_line.id in self._student_engine.last_aux_styled_line_ids:
                        escalated_stu_by_id[stu_line.id] = stu_line
            self.last_cascade_stats = {
                "student_accepted": accepted_cnt,
                "teacher_escalated": len(escalate_items),
                "total": len(pending_items),
            }
            pending_items = escalate_items
        elif pending_items:
            self.last_cascade_stats = None

        def _prep_one(item: tuple[int, TextLine]) -> tuple[int, TextLine, np.ndarray, tuple[float, float]]:
            idx, line = item
            crop = crops_by_id.get(line.id)
            if crop is None:
                crop, _ = dewarp_baseline_crop(rgb_img, line)
            content_x_span = _compute_tensor_content_span(crop.size[0], crop.size[1], self.meta)
            tensor = self._prepare_tensor(
                crop,
                rubric_preprocess=effective_rubric_preprocess,
                normalize_dark=normalize_dark,
                restore_scan=restore_scan,
            )
            return idx, line, tensor, content_x_span

        prep_workers = min(4, self.line_workers) if (len(pending_items) >= 8 and self.line_workers > 1) else 1
        if prep_workers > 1:
            pending = list(_get_optical_pool(prep_workers).map(_prep_one, pending_items))
        else:
            pending = [_prep_one(item) for item in pending_items]

        if not pending:
            self._last_min_char_confs = min_char_confs
            self._last_max_blank_ambiguities = max_blank_ambs
            self.last_aux_styled_line_ids = aux_styled_ids
            return [ln for ln in out if ln is not None]

        def _apply_escalated_styles(updated: TextLine) -> TextLine:
            stu_line = escalated_stu_by_id.get(updated.id)
            if stu_line is None:
                return updated
            if stu_line.styles and not (updated.id in aux_styled_ids):
                transferred = self._transfer_aux_styles(stu_line, updated)
                if transferred:
                    seen = {(s.offset, s.length, s.kind) for s in updated.styles}
                    merged = list(updated.styles)
                    for sp in transferred:
                        k = (sp.offset, sp.length, sp.kind)
                        if k not in seen:
                            merged.append(sp)
                            seen.add(k)
                    updated.styles = merged
            aux_styled_ids.add(updated.id)
            return updated

        # CoreML bucket batching path (B=4 by default on dominant buckets, B=1 for remainders 1..2).
        use_book_adapter = self._has_active_book_adapter()
        if not use_book_adapter and self._coreml_enabled and self._coreml_batch_size > 1:
            w_axis = 3 if self.meta.input_layout == "NCHW" else 2
            by_bucket: dict[int, list[tuple[int, TextLine, np.ndarray, tuple[float, float]]]] = {}
            cpu_overflow: list[tuple[int, TextLine, np.ndarray, tuple[float, float]]] = []
            for item in pending:
                bw = _pick_coreml_bucket(int(item[2].shape[w_axis]), self._coreml_buckets)
                if bw is None:
                    cpu_overflow.append(item)
                else:
                    by_bucket.setdefault(bw, []).append(item)

            batch_plan: list[tuple[int, int, list[tuple[int, TextLine, np.ndarray, tuple[float, float]]]]] = []
            warmup_keys: set[tuple[int, int]] = set()
            bs_target = self._coreml_batch_size
            for bw in sorted(by_bucket):
                group = by_bucket[bw]
                pos = 0
                n_grp = len(group)
                while pos < n_grp:
                    rem = n_grp - pos
                    if rem >= bs_target:
                        chunk = group[pos : pos + bs_target]
                        chunk_bs = bs_target
                        pos += bs_target
                    elif rem >= 3:
                        chunk = group[pos:]
                        chunk_bs = bs_target
                        pos = n_grp
                    else:
                        for sub in group[pos:]:
                            batch_plan.append((bw, 1, [sub]))
                            warmup_keys.add((bw, 1))
                        pos = n_grp
                        continue
                    batch_plan.append((bw, chunk_bs, chunk))
                    warmup_keys.add((bw, chunk_bs))

            coreml_ok = True
            for bw, bs in sorted(warmup_keys):
                try:
                    self._get_coreml_bucket_session(bw, batch_size=bs)
                except Exception:
                    self._coreml_enabled = False
                    coreml_ok = False
                    break

            if coreml_ok:
                raw_results: list[tuple[int, TextLine, np.ndarray, np.ndarray | None, tuple[float, float]]] = []
                try:
                    for bw, bs, chunk in batch_plan:
                        out_pairs = self._run_outputs_batch_coreml(
                            [c[2] for c in chunk],
                            bucket_w=bw,
                            batch_size=bs,
                        )
                        for (idx, line, _, x_span), (lg, aux_lg) in zip(chunk, out_pairs):
                            raw_results.append((idx, line, lg, aux_lg, x_span))
                    cpu_out_names = self._aux_style_output_names() if self.has_aux_style_head else [self.output_name]
                    for idx, line, ten, x_span in cpu_overflow:
                        cpu_outs = self.session.run(cpu_out_names, {self.input_name: ten})
                        lg = np.asarray(cpu_outs[0], dtype=np.float32)
                        aux_lg = np.asarray(cpu_outs[1], dtype=np.float32) if (self.has_aux_style_head and len(cpu_outs) >= 2) else None
                        raw_results.append((idx, line, lg, aux_lg, x_span))
                except Exception:
                    self._coreml_enabled = False
                    coreml_ok = False

                if coreml_ok:
                    for idx, line, lg, aux_lg, x_span in raw_results:
                        updated = self._decode_logits_to_line(
                            line,
                            lg,
                            rgb_np=rgb_np,
                            low_conf_threshold=low_conf_threshold,
                            detect_rubric=effective_detect_rubric,
                            content_x_span=x_span,
                            char_lm_override=char_lm_override,
                            doc_prior=doc_prior,
                            enable_lexical_checker=enable_lexical_checker,
                            lexicon_override=lexicon_override,
                            aux_style_logits=aux_lg,
                            min_char_conf_out=min_char_confs,
                            max_blank_amb_out=blank_amb_target,
                            aux_styled_out=aux_styled_ids,
                        )
                        out[idx] = _apply_escalated_styles(updated)
                    self._last_min_char_confs = min_char_confs
                    self._last_max_blank_ambiguities = max_blank_ambs
                    self.last_aux_styled_line_ids = aux_styled_ids
                    return [ln for ln in out if ln is not None]

        batch_size = (
            self._resolve_batch_size()
            if (self._dynamic_batch and not self._coreml_enabled and not use_book_adapter)
            else 1
        )
        if batch_size > 1 and len(pending) > 1:
            ordered = sorted(pending, key=lambda item: (-int(item[2].shape[-1]), item[0]))
            async_overlap = (
                self._has_gpu_ep
                and len(ordered) > batch_size
                and os.environ.get("TYPOLITH_ASYNC_GPU_DECODE", "1").strip().lower()
                not in {"0", "false", "off", "no"}
            )
            if async_overlap:
                chunks = [ordered[i : i + batch_size] for i in range(0, len(ordered), batch_size)]
                with ThreadPoolExecutor(max_workers=1) as gpu_pool:
                    next_fut = gpu_pool.submit(
                        self._run_outputs_batch,
                        [it[2] for it in chunks[0]],
                        batch_size,
                    )
                    try:
                        for c_idx, chunk in enumerate(chunks):
                            chunk_outs = next_fut.result()
                            next_fut = (
                                gpu_pool.submit(
                                    self._run_outputs_batch,
                                    [it[2] for it in chunks[c_idx + 1]],
                                    batch_size,
                                )
                                if c_idx + 1 < len(chunks)
                                else None
                            )
                            if len(chunk_outs) != len(chunk):
                                raise RuntimeError("unexpected batched output count")
                            for (idx, line, _, x_span), (lg, aux_lg) in zip(chunk, chunk_outs):
                                updated = self._decode_logits_to_line(
                                    line,
                                    lg,
                                    rgb_np=rgb_np,
                                    low_conf_threshold=low_conf_threshold,
                                    detect_rubric=effective_detect_rubric,
                                    content_x_span=x_span,
                                    char_lm_override=char_lm_override,
                                    doc_prior=doc_prior,
                                    enable_lexical_checker=enable_lexical_checker,
                                    lexicon_override=lexicon_override,
                                    aux_style_logits=aux_lg,
                                    min_char_conf_out=min_char_confs,
                                    max_blank_amb_out=blank_amb_target,
                                    aux_styled_out=aux_styled_ids,
                                )
                                out[idx] = _apply_escalated_styles(updated)
                    finally:
                        if next_fut is not None and not next_fut.done():
                            next_fut.cancel()
                            try:
                                next_fut.result()
                            except Exception:
                                pass
                self._last_min_char_confs = min_char_confs
                self._last_max_blank_ambiguities = max_blank_ambs
                self.last_aux_styled_line_ids = aux_styled_ids
                return [ln for ln in out if ln is not None]

            outs_all = self._run_outputs_batch([it[2] for it in ordered], batch_size)
            if len(outs_all) == len(ordered):
                for (idx, line, _, x_span), (lg, aux_lg) in zip(ordered, outs_all):
                    updated = self._decode_logits_to_line(
                        line,
                        lg,
                        rgb_np=rgb_np,
                        low_conf_threshold=low_conf_threshold,
                        detect_rubric=effective_detect_rubric,
                        content_x_span=x_span,
                        char_lm_override=char_lm_override,
                        doc_prior=doc_prior,
                        enable_lexical_checker=enable_lexical_checker,
                        lexicon_override=lexicon_override,
                        aux_style_logits=aux_lg,
                        min_char_conf_out=min_char_confs,
                        max_blank_amb_out=blank_amb_target,
                        aux_styled_out=aux_styled_ids,
                    )
                    out[idx] = _apply_escalated_styles(updated)
                self._last_min_char_confs = min_char_confs
                self._last_max_blank_ambiguities = max_blank_ambs
                self.last_aux_styled_line_ids = aux_styled_ids
                return [ln for ln in out if ln is not None]

        def _infer_one(item: tuple[int, TextLine, np.ndarray, tuple[float, float]]) -> tuple[int, TextLine]:
            idx, line, tensor, x_span = item
            logits, aux_style = self._run_outputs(tensor)
            updated = self._decode_logits_to_line(
                line,
                logits,
                rgb_np=rgb_np,
                low_conf_threshold=low_conf_threshold,
                detect_rubric=effective_detect_rubric,
                content_x_span=x_span,
                char_lm_override=char_lm_override,
                doc_prior=doc_prior,
                enable_lexical_checker=enable_lexical_checker,
                lexicon_override=lexicon_override,
                aux_style_logits=aux_style,
                min_char_conf_out=min_char_confs,
                max_blank_amb_out=blank_amb_target,
                aux_styled_out=aux_styled_ids,
            )
            return idx, _apply_escalated_styles(updated)

        if self._coreml_enabled:
            w_axis = 3 if self.meta.input_layout == "NCHW" else 2
            needed_buckets = sorted(
                {
                    b
                    for _, _, ten, _ in pending
                    if (b := _pick_coreml_bucket(int(ten.shape[w_axis]), self._coreml_buckets)) is not None
                }
            )
            for bw in needed_buckets:
                try:
                    self._get_coreml_bucket_session(bw, batch_size=1)
                except Exception:
                    self._coreml_enabled = False
                    break

        effective_workers = min(2, self.line_workers) if self._coreml_enabled else self.line_workers
        if effective_workers > 1 and len(pending) > 1:
            scheduled = sorted(pending, key=lambda item: (-int(item[2].shape[-1]), item[0]))
            for idx, updated in _get_optical_pool(effective_workers).map(_infer_one, scheduled):
                out[idx] = updated
        else:
            for item in pending:
                idx, updated = _infer_one(item)
                out[idx] = updated

        self._last_min_char_confs = min_char_confs
        self._last_max_blank_ambiguities = max_blank_ambs
        self.last_aux_styled_line_ids = aux_styled_ids
        return [ln for ln in out if ln is not None]


class KrakenOpticalEngine:
    """Fallback optical engine wrapping Kraken recognition checkpoints (.safetensors/.mlmodel)."""

    name = "kraken"

    def __init__(
        self,
        weights_path: Path,
        kraken_bin: str | None = None,
        device: str = "auto",
    ) -> None:
        self.weights_path = Path(weights_path)
        if not self.weights_path.is_file():
            raise FileNotFoundError(f"Kraken model weights not found: {self.weights_path}")
        self.kraken_bin = kraken_bin or shutil.which("kraken")
        self.requested_device = resolve_requested_device(device)
        torch_dev, torch_dev_name = detect_torch_device()
        if self.requested_device == "cpu":
            resolved = "cpu"
        elif self.requested_device.startswith("cuda"):
            resolved = "cuda:0" if self.requested_device == "cuda" else self.requested_device
        elif self.requested_device == "mps":
            resolved = "mps"
        else:
            resolved = torch_dev
        self.resolved_device = resolved
        self.active_device = resolved
        self.device_name = torch_dev_name if (resolved != "cpu" and torch_dev != "cpu") else None

    def runtime_info(self) -> dict[str, Any]:
        """Return resolved Kraken device and checkpoint metadata."""
        return {
            "backend": self.name,
            "model_id": self.weights_path.stem,
            "model_file": self.weights_path.name,
            "precision": "fp32",
            "requested_device": self.requested_device,
            "device": self.active_device,
            "device_name": self.device_name,
            "providers": [f"PyTorch:{self.active_device}"],
            "is_12in1": False,
        }

    @classmethod
    def is_available(cls, kraken_bin: str | None = None) -> bool:
        return bool(kraken_bin or shutil.which("kraken")) or importlib.util.find_spec("kraken") is not None

    def recognize_lines(
        self,
        image_path: Path,
        lines: list[TextLine],
        low_conf_threshold: float = 0.85,
        detect_rubric: bool = True,
        rubric_preprocess: Literal["auto", "off", "cinnabar"] = "auto",
        normalize_dark: bool = False,
        restore_scan: RestoreMode = DEFAULT_RESTORE_MODE,
        page_image: Image.Image | None = None,
        char_lm_override: CharNgramLM | BlendedCharLM | None = None,
    ) -> list[TextLine]:
        exe = self.kraken_bin or shutil.which("kraken")
        if not exe:
            raise RuntimeError(
                "Kraken CLI ('kraken') is not installed. Install with `pip install 'typolith[kraken]'`."
            )

        _, rgb_np = _load_page_rgb(image_path, page_image)
        h, w = rgb_np.shape[:2]
        effective_detect_rubric = detect_rubric and (
            rubric_preprocess != "auto" or _page_has_cinnabar_candidates(rgb_np)
        )

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            img_copy = td_path / image_path.name
            shutil.copy2(image_path, img_copy)
            in_xml = td_path / "in.xml"
            out_xml = td_path / "out.xml"

            page = Page(
                id="p0001",
                index=0,
                image_filename=img_copy.name,
                width=w,
                height=h,
                regions=[TextRegion(id="r1", reading_order=0, lines=lines)],
                status="segmented",
            )
            write_page_xml(page, in_xml)

            def _run_kraken(dev: str) -> subprocess.CompletedProcess[str]:
                return subprocess.run(
                    [
                        exe,
                        "-d",
                        dev,
                        "-x",
                        "-f",
                        "page",
                        "-i",
                        str(in_xml),
                        str(out_xml),
                        "ocr",
                        "-m",
                        str(self.weights_path),
                    ],
                    capture_output=True,
                    text=True,
                )

            used_dev = self.resolved_device
            proc = _run_kraken(used_dev)
            if used_dev != "cpu" and (proc.returncode != 0 or not out_xml.is_file()):
                err_txt = f"{proc.stderr or ''}\n{proc.stdout or ''}".lower()
                if any(tok in err_txt for tok in ("cuda", "mps", "device", "gpu", "backend")):
                    used_dev = "cpu"
                    proc = _run_kraken("cpu")
            self.active_device = used_dev

            if proc.returncode != 0 or not out_xml.is_file():
                msg = (proc.stderr or proc.stdout or "").strip()
                raise RuntimeError(f"Kraken OCR failed (rc={proc.returncode}): {msg[:400]}")

            parsed = read_page_xml(out_xml, page_id="p0001")

        parsed_by_id = {ln.id: ln for reg in parsed.regions for ln in reg.lines}
        out: list[TextLine] = []
        for line in lines:
            if line.status == "verified":
                out.append(line)
                continue
            rec = parsed_by_id.get(line.id)
            updated = line.model_copy(deep=True)
            if rec is not None:
                conf = float(rec.conf if rec.conf is not None else 0.0)
                text = unicodedata.normalize("NFC", rec.text)
                _upsert_optical_hypothesis(updated, text=text, conf=conf, model_id=self.weights_path.stem)
                updated.text = text
                updated.conf = round(conf, 4) if rec.conf is not None else None
                updated.status = "low_conf" if (not text or conf < low_conf_threshold) else "ok"
            if effective_detect_rubric:
                updated.styles = detect_rubric_spans(rgb_np, updated)
            out.append(updated)
        return out


def warm_up_optical_model(
    model_path: Path,
    power_mode: PowerMode = "normal",
    buckets: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Load an ONNX optical engine and pre-warm CoreML buckets when enabled."""
    engine = OnnxCtcOpticalEngine(model_path=Path(model_path), power_mode=power_mode)
    warmed: list[int] = []
    if engine._coreml_enabled:
        wanted = tuple(buckets) if buckets is not None else engine._coreml_buckets
        for bw in wanted:
            try:
                engine._get_coreml_bucket_session(int(bw), batch_size=1)
                warmed.append(int(bw))
            except Exception:
                engine._coreml_enabled = False
                break
    return {
        "ready": True,
        "model_id": engine.meta.model_id,
        "precision": engine.precision,
        "providers": list(engine.providers),
        "coreml_enabled": bool(engine._coreml_enabled),
        "warmed_buckets": warmed,
        "batch_size": engine._resolve_batch_size() if engine._dynamic_batch else 1,
        "has_char_lm": engine.char_lm is not None,
        "has_skeptic": engine._skeptic_engine is not None,
        "has_arbiter": engine._arbiter is not None,
        "has_conformal_gate": engine._conformal_gate is not None,
    }


def available_optical_backends(kraken_bin: str | None = None) -> dict[str, Any]:
    """Report available optical recognition backends and ONNX Runtime providers."""
    ort_spec = importlib.util.find_spec("onnxruntime")
    providers: list[str] = []
    if ort_spec is not None:
        import onnxruntime as ort

        providers = list(ort.get_available_providers())
    return {
        "onnxruntime": ort_spec is not None,
        "onnx_providers": providers,
        "kraken": KrakenOpticalEngine.is_available(kraken_bin=kraken_bin),
        "kraken_onnx_export": all(
            importlib.util.find_spec(mod) is not None for mod in ("torch", "kraken", "onnx")
        ),
    }


def load_optical_engine(
    model_path: Path,
    backend: str = "auto",
    meta_path: Path | None = None,
    kraken_bin: str | None = None,
    power_mode: PowerMode = "normal",
    device: str = "auto",
    cascade_mode: str | None = None,
) -> OpticalEngine:
    """Instantiate an OpticalEngine from an ONNX or Kraken checkpoint path."""
    path = Path(model_path)
    suffix = path.suffix.lower()
    if backend == "onnx" or (backend == "auto" and suffix == ".onnx"):
        return OnnxCtcOpticalEngine(
            model_path=path,
            meta_path=meta_path,
            power_mode=power_mode,
            device=device,
            cascade_mode=cascade_mode,
        )
    if backend == "kraken" or (backend == "auto" and suffix in {".safetensors", ".mlmodel"}):
        return KrakenOpticalEngine(weights_path=path, kraken_bin=kraken_bin, device=device)
    if backend == "auto":
        raise ValueError(
            f"Cannot infer optical backend from extension '{path.suffix}'. Expected .onnx, .safetensors, or .mlmodel."
        )
    raise ValueError(f"Unknown optical backend: {backend}")
