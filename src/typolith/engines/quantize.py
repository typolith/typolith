"""Cross-platform ONNX Runtime tuning, hardware detection, and safe INT8 quantization."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import platform
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

from PIL import Image, ImageDraw

if TYPE_CHECKING:
    from typolith.engines.optical import PowerMode

from typolith.engines.memory_budget import (
    MemoryBudgetConfig,
    configure_low_ram_ort_options,
    detect_cpu_isa_features,
    detect_total_ram_gb,
    is_low_ram_host,
    read_process_rss_mb,
    should_allow_dynamic_int8_on_cpu,
)

_INT8_LOCKS_GUARD = threading.Lock()
_INT8_LOCKS: dict[str, threading.Lock] = {}


def _get_key_lock(key: str) -> threading.Lock:
    with _INT8_LOCKS_GUARD:
        lock = _INT8_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _INT8_LOCKS[key] = lock
        return lock


def resolve_requested_device(device: str | None = None) -> str:
    """Resolve normalized compute device preference from argument or ``TYPOLITH_DEVICE``."""
    arg_raw = (device or "").strip().lower()
    raw = arg_raw if (arg_raw and arg_raw != "auto") else os.environ.get("TYPOLITH_DEVICE", "").strip().lower()
    if not raw or raw == "auto":
        return "auto"
    if raw in {"cpu"}:
        return "cpu"
    if raw in {"gpu", "cuda"}:
        return "cuda"
    if raw.startswith("cuda:") and raw[5:].isdigit():
        return raw
    if raw == "mps":
        return "mps"
    return "auto"


def build_ort_provider_specs(
    providers: Sequence[str],
    device: str | None = None,
    *,
    tune_cuda: bool = False,
) -> list[str | tuple[str, dict[str, Any]]]:
    """Attach CUDA device/runtime options for ONNX Runtime providers."""
    req = resolve_requested_device(device)
    cuda_dev_id: int | None = None
    if req.startswith("cuda:") and req[5:].isdigit():
        cuda_dev_id = int(req[5:])
    specs: list[str | tuple[str, dict[str, Any]]] = []
    for p in providers:
        if p == "CUDAExecutionProvider":
            opts: dict[str, Any] = {}
            if tune_cuda:
                opts["cudnn_conv_algo_search"] = "HEURISTIC"
                opts["arena_extend_strategy"] = "kSameAsRequested"
            if cuda_dev_id is not None:
                opts["device_id"] = cuda_dev_id
            if opts:
                specs.append(("CUDAExecutionProvider", opts))
            else:
                specs.append(p)
        else:
            specs.append(p)
    return specs


def detect_torch_device() -> tuple[str, str | None]:
    """Detect available PyTorch compute device for Kraken/SafeTensors without failing if absent."""
    if importlib.util.find_spec("torch") is None:
        return "cpu", None
    try:
        import torch  # type: ignore

        if hasattr(torch, "cuda") and torch.cuda.is_available():
            try:
                name = str(torch.cuda.get_device_name(0))
            except Exception:
                name = "CUDA GPU"
            return "cuda:0", name
        backends = getattr(torch, "backends", None)
        mps = getattr(backends, "mps", None) if backends is not None else None
        if mps is not None and getattr(mps, "is_available", lambda: False)():
            return "mps", "Apple MPS"
    except Exception:
        return "cpu", None
    return "cpu", None


def configure_ort_session_options(
    sess_options: Any,
    providers: Sequence[str],
    intra_threads: int,
    inter_threads: int = 1,
) -> None:
    """Configure cross-platform ONNX Runtime SessionOptions safely (CPU, CUDA, DirectML, OpenVINO)."""
    import onnxruntime as ort

    sess_options.intra_op_num_threads = max(1, int(intra_threads))
    sess_options.inter_op_num_threads = max(1, int(inter_threads))
    if hasattr(ort, "GraphOptimizationLevel"):
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if hasattr(sess_options, "enable_cpu_mem_arena"):
        sess_options.enable_cpu_mem_arena = True
    if "DmlExecutionProvider" in providers:
        # Windows DirectML requires sequential execution and disabled mem_pattern on dynamic shapes.
        sess_options.enable_mem_pattern = False
        if hasattr(ort, "ExecutionMode"):
            sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    configure_low_ram_ort_options(sess_options, dynamic_shape=True)


def detect_hardware_profile() -> dict[str, Any]:
    """Detect local OS, CPU cores, ONNX Runtime providers, and recommended runtime settings."""
    ort_spec = importlib.util.find_spec("onnxruntime")
    quant_spec = importlib.util.find_spec("onnxruntime.quantization")
    ort_version: str | None = None
    available_providers: list[str] = []
    if ort_spec is not None:
        import onnxruntime as ort

        ort_version = getattr(ort, "__version__", None)
        available_providers = list(ort.get_available_providers())

    from typolith.engines.optical import select_onnx_providers

    configured_device = resolve_requested_device()
    selected_providers = (
        select_onnx_providers(available_providers, device=configured_device)
        if available_providers
        else []
    )
    if "CUDAExecutionProvider" in selected_providers:
        accelerator = "cuda"
        rec_batch = 24
    elif "DmlExecutionProvider" in selected_providers:
        accelerator = "directml"
        rec_batch = 8
    elif "OpenVINOExecutionProvider" in selected_providers:
        accelerator = "openvino"
        rec_batch = 1
    else:
        accelerator = "cpu"
        rec_batch = 1

    torch_available = importlib.util.find_spec("torch") is not None
    torch_device, torch_device_name = detect_torch_device() if torch_available else ("cpu", None)
    torch_cuda_available = torch_device.startswith("cuda")
    torch_mps_available = torch_device == "mps"
    if configured_device == "cpu":
        kraken_default_device = "cpu"
    elif configured_device.startswith("cuda"):
        kraken_default_device = (
            "cuda:0" if configured_device == "cuda" else configured_device
        ) if torch_cuda_available else torch_device
    elif configured_device == "mps":
        kraken_default_device = "mps" if torch_mps_available else "cpu"
    else:
        kraken_default_device = torch_device

    cpu_isa = detect_cpu_isa_features()
    total_ram_gb = detect_total_ram_gb()
    budget_cfg = MemoryBudgetConfig.from_env()
    return {
        "platform": sys.platform,
        "system": platform.system(),
        "machine": platform.machine(),
        "cpu_count": max(1, int(os.cpu_count() or 1)),
        "cpu_isa": cpu_isa,
        "total_ram_gb": round(total_ram_gb, 2) if total_ram_gb is not None else None,
        "low_ram_host": is_low_ram_host(budget_cfg.low_ram_threshold_gb),
        "memory_budget_mb": budget_cfg.hard_budget_mb,
        "process_rss_mb": round(read_process_rss_mb(), 1),
        "dynamic_int8_recommended": should_allow_dynamic_int8_on_cpu(cpu_isa),
        "onnxruntime_available": ort_spec is not None,
        "onnxruntime_version": ort_version,
        "available_providers": available_providers,
        "selected_providers": selected_providers,
        "accelerator": accelerator,
        "int8_supported": quant_spec is not None,
        "recommended_batch_size": rec_batch,
        "recommended_power_mode": "normal",
        "torch_available": torch_available,
        "torch_cuda_available": torch_cuda_available,
        "torch_mps_available": torch_mps_available,
        "torch_device": torch_device,
        "torch_device_name": torch_device_name,
        "kraken_default_device": kraken_default_device,
        "configured_device": configured_device,
    }


def find_stem_and_head_nodes(
    model_path: Path,
    stem_conv_count: int = 2,
    head_matmul_count: int = 2,
) -> list[str]:
    """Return names of sensitive stem Conv nodes and head MatMul/Gemm nodes to keep in FP32."""
    import onnx

    model = onnx.load(str(model_path), load_external_data=False)
    convs = [n.name for n in model.graph.node if n.op_type == "Conv" and n.name]
    matmuls = [n.name for n in model.graph.node if n.op_type in ("MatMul", "Gemm") and n.name]
    stem = convs[: max(0, int(stem_conv_count))]
    head = matmuls[-max(0, int(head_matmul_count)) :] if head_matmul_count > 0 else []
    seen: set[str] = set()
    excluded: list[str] = []
    for name in [*stem, *head]:
        if name not in seen:
            seen.add(name)
            excluded.append(name)
    return excluded


def build_turbo_int8_model(
    src_path: Path,
    dst_path: Path,
    *,
    exclude_stem_head: bool = True,
    per_channel: bool = True,
    include_conv: bool = True,
) -> dict[str, Any]:
    """Quantize an ONNX optical model to per-channel dynamic QUInt8 while keeping stem/head in FP32."""
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.shape_inference import quant_pre_process

    src = Path(src_path).resolve()
    dst = Path(dst_path)
    if not src.is_file():
        raise FileNotFoundError(f"Source ONNX model not found: {src}")

    op_types = ["MatMul", "Gemm", "Conv"] if include_conv else ["MatMul", "Gemm"]
    raw_model = onnx.load(str(src), load_external_data=False)
    if not any(n.op_type in op_types for n in raw_model.graph.node):
        raise ValueError(f"ONNX model {src.name} contains none of {op_types} to quantize")

    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(dst.parent)) as tmp_dir:
        tmp_root = Path(tmp_dir)
        pre_path = tmp_root / "preprocessed.onnx"
        work_src = src
        try:
            quant_pre_process(str(src), str(pre_path), skip_symbolic_shape=True)
            if pre_path.is_file() and pre_path.stat().st_size > 0:
                work_src = pre_path
        except Exception:
            work_src = src

        excluded = find_stem_and_head_nodes(work_src) if exclude_stem_head else []
        tmp_out = tmp_root / "quantized.onnx"
        quantize_dynamic(
            str(work_src),
            str(tmp_out),
            weight_type=QuantType.QUInt8,
            per_channel=bool(per_channel),
            op_types_to_quantize=op_types,
            nodes_to_exclude=excluded,
        )

        # Validate quantized graph runs cleanly in ONNX Runtime before atomic install.
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        ort.InferenceSession(str(tmp_out), sess_options=so, providers=["CPUExecutionProvider"])

        final_tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
        try:
            os.replace(tmp_out, final_tmp)
            os.replace(final_tmp, dst)
        except BaseException:
            if final_tmp.exists():
                final_tmp.unlink(missing_ok=True)
            raise

    src_bytes = src.stat().st_size
    dst_bytes = dst.stat().st_size
    return {
        "src_bytes": src_bytes,
        "dst_bytes": dst_bytes,
        "compression_ratio": round(float(src_bytes) / float(max(1, dst_bytes)), 3),
        "excluded_nodes": excluded,
        "per_channel": bool(per_channel),
        "include_conv": bool(include_conv),
        "path": str(dst),
    }


def resolve_int8_cache_root() -> Path:
    """Resolve a writable cache directory for auto-quantized INT8 ONNX graphs."""
    env_dir = os.environ.get("TYPOLITH_INT8_CACHE_DIR", "").strip()
    candidates = [
        Path(env_dir) if env_dir else (Path.home() / ".cache" / "typolith" / "int8"),
        Path(tempfile.gettempdir()) / "typolith_int8_cache",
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
    return Path(tempfile.gettempdir()) / "typolith_int8_cache"


def _file_sha256_prefix(path: Path, length: int = 16) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()[:length]


def resolve_cached_int8_model(
    model_path: Path,
    *,
    cache_root: Path | None = None,
) -> Path | None:
    """Return cached per-channel QUInt8 variant for model_path, building it once if needed."""
    try:
        src = Path(model_path).resolve()
        if not src.is_file():
            return None
        sha16 = _file_sha256_prefix(src)
        root = Path(cache_root) if cache_root is not None else resolve_int8_cache_root()
        target = root / f"{sha16}_qu8_pc_conv_v1.onnx"
        if target.is_file() and target.stat().st_size > 0:
            return target
        with _get_key_lock(str(target)):
            if target.is_file() and target.stat().st_size > 0:
                return target
            build_turbo_int8_model(src, target, exclude_stem_head=True, per_channel=True, include_conv=True)
            return target if target.is_file() and target.stat().st_size > 0 else None
    except Exception:
        return None


def _make_synthetic_line_crops(num_lines: int) -> list[Image.Image]:
    widths = (1200, 900, 600)
    base = Image.new("RGB", (1400, 72), (242, 236, 224))
    draw = ImageDraw.Draw(base)
    for x in range(20, 1360, 18):
        draw.rectangle([x, 18, x + 9, 54], fill=(35, 30, 28))
    return [base.resize((widths[idx % len(widths)], 72), Image.Resampling.BILINEAR) for idx in range(num_lines)]


def benchmark_optical_model(
    model_path: Path,
    *,
    power_mode: PowerMode = "normal",
    num_lines: int = 45,
    lines_per_page: int = 45,
    device: str = "auto",
) -> dict[str, Any]:
    """Benchmark actual optical engine throughput (ms/line, ms/page, pages/min, ETAs)."""
    from concurrent.futures import ThreadPoolExecutor

    from typolith.engines.optical import OnnxCtcOpticalEngine, prepare_onnx_line_tensor

    n_lines = max(1, int(num_lines))
    per_page = max(1, int(lines_per_page))
    engine = OnnxCtcOpticalEngine(model_path=Path(model_path), power_mode=power_mode, device=device)
    crops = _make_synthetic_line_crops(n_lines)
    tensors = [prepare_onnx_line_tensor(crop, engine.meta) for crop in crops]

    # Warm up session(s) before timing.
    engine._run_logits(tensors[0])

    batch_size = engine._resolve_batch_size() if (engine._dynamic_batch and not engine._coreml_enabled) else 1
    t0 = time.perf_counter()
    if batch_size > 1 and len(tensors) > 1:
        ordered = sorted(tensors, key=lambda arr: -int(arr.shape[-1]))
        engine._run_logits_batch(ordered, batch_size)
    else:
        effective_workers = min(2, engine.line_workers) if engine._coreml_enabled else engine.line_workers
        if effective_workers > 1 and len(tensors) > 1:
            with ThreadPoolExecutor(max_workers=min(effective_workers, len(tensors))) as executor:
                list(executor.map(engine._run_logits, tensors))
        else:
            for tensor in tensors:
                engine._run_logits(tensor)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    ms_per_line = elapsed_ms / float(n_lines)
    ms_per_page = ms_per_line * float(per_page)
    pages_per_min = 60_000.0 / max(1e-6, ms_per_page)
    eta_1000_min = 1000.0 / max(1e-6, pages_per_min)
    eta_10000_hours = (10_000.0 / max(1e-6, pages_per_min)) / 60.0

    hw = detect_hardware_profile()
    return {
        "model_id": engine.meta.model_id,
        "precision": getattr(engine, "precision", "fp32"),
        "providers": list(engine.providers),
        "accelerator": hw["accelerator"],
        "power_mode": power_mode,
        "line_workers": int(engine.line_workers),
        "batch_size": int(batch_size),
        "num_lines": n_lines,
        "ms_per_line": round(ms_per_line, 2),
        "ms_per_page": round(ms_per_page, 1),
        "pages_per_min": round(pages_per_min, 2),
        "eta_1000_pages_min": round(eta_1000_min, 1),
        "eta_10000_pages_hours": round(eta_10000_hours, 2),
    }
