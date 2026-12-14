from __future__ import annotations

import gc
import importlib
import inspect
import os
import pkgutil
import sys
import tracemalloc
import types
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from typolith.engines import memory_budget as mb


_ATTR_CACHE: dict[str, Any] = {}


def _heavy_square_task(x: int) -> tuple[int, int]:
    return (x * x, os.getpid())


def _resolve_attr(name: str, candidates: tuple[str, ...]) -> Any:
    cached = _ATTR_CACHE.get(name)
    if cached is not None:
        return cached
    for module_name in candidates:
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        attr = getattr(module, name, None)
        if callable(attr):
            _ATTR_CACHE[name] = attr
            return attr
    try:
        import typolith.engines as engines_pkg
    except Exception as exc:
        raise AttributeError(name) from exc
    for info in pkgutil.iter_modules(engines_pkg.__path__):
        module_name = f"typolith.engines.{info.name}"
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        attr = getattr(module, name, None)
        if callable(attr):
            _ATTR_CACHE[name] = attr
            return attr
    raise AttributeError(name)


class _RecordingSessionOptions:
    def __init__(self) -> None:
        self.entries: dict[str, str] = {}
        self.enable_mem_pattern = True

    def add_session_config_entry(self, key: str, value: str) -> None:
        self.entries[key] = value


class _FakeRunOptions:
    def __init__(self) -> None:
        self.entries: dict[str, str] = {}

    def add_run_config_entry(self, key: str, value: str) -> None:
        self.entries[key] = value


def _make_gradient_text_image() -> Image.Image:
    width, height = 800, 600
    x = np.linspace(0.0, 255.0, width, dtype=np.float32)
    y = np.linspace(0.0, 80.0, height, dtype=np.float32)
    base = (x[None, :] + y[:, None]).astype(np.uint8)
    rgb = np.stack([base, base, base], axis=-1)
    img = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(img)
    for row in range(40, 560, 44):
        draw.text(
            (40, row),
            "STAGE 22 MEMORY BUDGET 600 DPI TEXT SAMPLE",
            fill=(0, 0, 0),
        )
    return img


def _make_giant_spread_with_patch() -> tuple[Image.Image, Image.Image]:
    orig = Image.new("RGB", (6000, 4000), (242, 242, 242))
    draw = ImageDraw.Draw(orig)
    draw.rectangle((800, 700, 1700, 1300), fill=(15, 15, 15))
    draw.rectangle((2800, 1800, 3500, 2200), fill=(190, 30, 30))
    for y in range(2600, 3600, 120):
        draw.rectangle((600, y, 5200, y + 35), fill=(30, 30, 30))
    enhanced = orig.copy()
    enh_draw = ImageDraw.Draw(enhanced)
    enh_draw.rectangle((800, 700, 1700, 1300), fill=(242, 242, 242))
    enh_draw.rectangle((2800, 1800, 3500, 2200), fill=(242, 242, 242))
    return orig, enhanced


def _make_ordinary_page(index: int) -> Image.Image:
    img = Image.new("RGB", (1200, 1800), (248, 248, 244))
    draw = ImageDraw.Draw(img)
    for y in range(90, 1700, 130):
        draw.rectangle((80, y, 1120, y + 18), fill=(25, 25, 25))
        draw.rectangle((80, y + 28, 650, y + 38), fill=(70, 70, 70))
    draw.rectangle(
        (80, 850 + index * 15, 460, 900 + index * 15),
        fill=(180, 40, 40),
    )
    return img


def _collect_bboxes(regions: Any) -> list[tuple[float, float, float, float]]:
    boxes: list[tuple[float, float, float, float]] = []

    def parse(value: Any) -> tuple[float, float, float, float] | None:
        if isinstance(value, dict):
            for key in ("bbox", "box", "bounds", "rect"):
                if key in value:
                    parsed = parse(value[key])
                    if parsed is not None:
                        return parsed
            if all(k in value for k in ("x0", "y0", "x1", "y1")):
                return (
                    float(value["x0"]),
                    float(value["y0"]),
                    float(value["x1"]),
                    float(value["y1"]),
                )
            if all(k in value for k in ("x", "y", "width", "height")):
                x = float(value["x"])
                y = float(value["y"])
                w = float(value["width"])
                h = float(value["height"])
                return (x, y, x + w, y + h)
            if all(k in value for k in ("left", "top", "right", "bottom")):
                return (
                    float(value["left"]),
                    float(value["top"]),
                    float(value["right"]),
                    float(value["bottom"]),
                )
            return None
        if isinstance(value, (list, tuple)):
            if len(value) == 4 and all(
                isinstance(v, (int, float)) for v in value
            ):
                return (
                    float(value[0]),
                    float(value[1]),
                    float(value[2]),
                    float(value[3]),
                )
            return None
        box_attr = getattr(value, "bbox", None)
        if box_attr is not None and box_attr is not value:
            return parse(box_attr)
        return None

    def walk(value: Any) -> None:
        if value is None:
            return
        parsed = parse(value)
        if parsed is not None:
            boxes.append(parsed)
            return
        if isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                walk(item)

    walk(regions)
    return boxes


def test_memory_budget_config_from_env(monkeypatch) -> None:
    monkeypatch.delenv("TYPOLITH_MEMORY_BUDGET_MB", raising=False)
    monkeypatch.delenv("TYPOLITH_LOW_RAM", raising=False)

    defaults = mb.MemoryBudgetConfig.from_env()
    assert defaults.soft_budget_mb == 2200
    assert defaults.hard_budget_mb == 2500

    monkeypatch.setenv("TYPOLITH_MEMORY_BUDGET_MB", "1800")
    budgeted = mb.MemoryBudgetConfig.from_env()
    assert budgeted.hard_budget_mb == 1800
    assert budgeted.soft_budget_mb <= budgeted.hard_budget_mb

    monkeypatch.delenv("TYPOLITH_MEMORY_BUDGET_MB", raising=False)
    monkeypatch.setenv("TYPOLITH_LOW_RAM", "1")
    assert mb.is_low_ram_host() is True
    low_ram = mb.MemoryBudgetConfig.from_env()
    assert low_ram.hard_budget_mb < 2500
    assert low_ram.soft_budget_mb <= low_ram.hard_budget_mb

    monkeypatch.setenv("TYPOLITH_LOW_RAM", "0")
    assert mb.is_low_ram_host() is False


def test_cpu_isa_and_dynamic_int8_policy(tmp_path, monkeypatch) -> None:
    avx2_only = {
        "arch": "x86_64",
        "is_x86_64": True,
        "is_arm64": False,
        "has_avx2": True,
        "has_vnni": False,
    }
    assert mb.should_allow_dynamic_int8_on_cpu(avx2_only) is False
    assert (
        mb.should_allow_dynamic_int8_on_cpu(
            avx2_only, static_s8s8_approved=True
        )
        is True
    )
    avx2_vnni = dict(avx2_only, has_vnni=True)
    assert mb.should_allow_dynamic_int8_on_cpu(avx2_vnni) is True
    arm64 = {
        "arch": "arm64",
        "is_x86_64": False,
        "is_arm64": True,
        "has_avx2": False,
        "has_vnni": False,
    }
    assert mb.should_allow_dynamic_int8_on_cpu(arm64) is True

    detect_profile = _resolve_attr(
        "detect_hardware_profile", ("typolith.engines.quantize",)
    )
    profile = detect_profile()
    for key in (
        "cpu_isa",
        "low_ram_host",
        "memory_budget_mb",
        "process_rss_mb",
        "dynamic_int8_recommended",
    ):
        assert key in profile

    fake_isa = {
        "arch": "x86_64",
        "is_x86_64": True,
        "is_arm64": False,
        "has_avx2": True,
        "has_vnni": False,
    }
    monkeypatch.setattr(mb, "detect_cpu_isa_features", lambda: dict(fake_isa))
    optical = importlib.import_module("typolith.engines.optical")
    monkeypatch.setattr(
        optical,
        "should_allow_dynamic_int8_on_cpu",
        lambda isa=None, *, static_s8s8_approved=False: mb.should_allow_dynamic_int8_on_cpu(
            fake_isa, static_s8s8_approved=static_s8s8_approved
        ),
    )
    select_precision = _resolve_attr(
        "_select_auto_cpu_precision", ("typolith.engines.optical",)
    )
    fp32_p = tmp_path / "m.onnx"
    int8_p = tmp_path / "m.int8.onnx"
    fp32_p.write_bytes(b"fp32")
    int8_p.write_bytes(b"int8")
    meta = optical.OnnxModelMeta(model_id="m", alphabet=["", "a", " "], input_height=32, channels=1)
    assert (
        select_precision(
            fp32_p,
            int8_p,
            meta,
            cpu_providers=["CPUExecutionProvider"],
            eff_intra_threads=2,
            inter_threads=1,
            requested_device="cpu",
        )
        == "fp32"
    )


def test_bucket_line_width_properties() -> None:
    widths = [10, 128, 129, 250, 512, 1000, 3900, 5000]
    results = [mb.bucket_line_width(w) for w in widths]
    assert results == sorted(results)
    for requested, result in zip(widths, results):
        assert result >= min(requested, 4096)
        assert result % 4 == 0
        assert result <= 4096


def test_ort_low_ram_options_and_run_options(monkeypatch) -> None:
    so = _RecordingSessionOptions()
    applied = mb.configure_low_ram_ort_options(
        so, low_ram=True, dynamic_shape=True
    )
    assert applied["low_ram"] is True
    assert so.entries["session.set_denormal_as_zero"] == "1"
    assert so.entries["session.intra_op.allow_spinning"] == "0"
    assert so.enable_mem_pattern is False

    monkeypatch.setenv("TYPOLITH_LOW_RAM", "1")
    safe_so = _RecordingSessionOptions()
    configure_session = _resolve_attr(
        "configure_ort_session_options",
        (
            "typolith.engines.memory_budget",
            "typolith.engines.quantize",
            "typolith.engines.optical",
            "typolith.engines.runtime",
            "typolith.engines.ort_utils",
        ),
    )
    signature = inspect.signature(configure_session)
    kwargs: dict[str, Any] = {}
    if "low_ram" in signature.parameters:
        kwargs["low_ram"] = True
    if "dynamic_shape" in signature.parameters:
        kwargs["dynamic_shape"] = True
    if "providers" in signature.parameters and "intra_threads" in signature.parameters:
        configure_session(safe_so, ["CPUExecutionProvider"], 2, **kwargs)
    else:
        configure_session(safe_so, **kwargs)
    assert safe_so.entries["session.set_denormal_as_zero"] == "1"
    assert safe_so.entries["session.intra_op.allow_spinning"] == "0"
    assert safe_so.enable_mem_pattern is False

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.RunOptions = _FakeRunOptions
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    run_options = mb.make_ort_run_options(shrink_arena=True)
    assert (
        run_options.entries["memory.enable_memory_arena_shrinkage"]
        == "cpu:0"
    )

    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    fallback_options = mb.make_ort_run_options(shrink_arena=True)
    assert (
        fallback_options.entries["memory.enable_memory_arena_shrinkage"]
        == "cpu:0"
    )

    called: list[int] = []

    def clearer() -> int:
        called.append(1)
        return 3

    mb.register_session_cache_clearer(clearer)
    report = mb.release_ort_session_caches()
    assert called
    assert report["cleared_sessions"] >= 3
    assert "rss_before_mb" in report
    assert "rss_after_mb" in report


def test_downsampled_luma_p90_accuracy_and_peak_memory() -> None:
    img = _make_gradient_text_image()
    array = np.asarray(img, dtype=np.float32)
    full_luma = (
        0.299 * array[..., 0]
        + 0.587 * array[..., 1]
        + 0.114 * array[..., 2]
    )
    full_p90 = float(np.percentile(full_luma, 90.0))
    approx_p90 = mb.compute_downsampled_luma_p90(img)
    assert abs(approx_p90 - full_p90) <= 2.0

    giant = Image.new("RGB", (6000, 4000), (200, 200, 200))
    gc.collect()
    tracemalloc.start()
    try:
        value = mb.compute_downsampled_luma_p90(giant)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert 0.0 <= value <= 255.0
    assert peak < 60 * 1024 * 1024


def test_assess_enhanced_discrepancy_giant_spread_bounded_memory() -> None:
    orig, enhanced = _make_giant_spread_with_patch()
    assess = _resolve_attr(
        "assess_enhanced_discrepancy",
        (
            "typolith.engines.memory_budget",
            "typolith.engines.enhance",
            "typolith.engines.enhancement",
            "typolith.engines.analysis",
            "typolith.engines.optical",
            "typolith.engines.pipeline",
        ),
    )
    gc.collect()
    tracemalloc.start()
    try:
        result = assess(orig, enhanced)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 90 * 1024 * 1024

    if isinstance(result, dict):
        has_warning = result.get("has_warning")
        flagged = result.get("flagged_regions")
    else:
        has_warning = getattr(result, "has_warning", None)
        flagged = getattr(result, "flagged_regions", None)
    assert has_warning is True
    boxes = _collect_bboxes(flagged)
    assert boxes
    for x0, y0, x1, y1 in boxes:
        assert 0.0 <= min(x0, x1) and max(x0, x1) <= 6000.0
        assert 0.0 <= min(y0, y1) and max(y0, y1) <= 4000.0


def test_heavy_worker_pool_spawn_and_recycle() -> None:
    config = mb.MemoryBudgetConfig(
        max_tasks_per_worker=2, giant_spread_mp=20.0
    )
    pool = mb.HeavyWorkerPool(config)
    try:
        value1, pid1 = pool.run(_heavy_square_task, 7)
        assert value1 == 49
        value2, pid2 = pool.run(_heavy_square_task, 8)
        assert value2 == 64
        assert pid2 == pid1
        stats = pool.stats()
        assert stats["restarts"] == 1
        assert stats["worker_pid"] is None

        value3, pid3 = pool.run(_heavy_square_task, 9)
        assert value3 == 81
        assert pid3 != pid1

        pool.recycle()
        stats = pool.stats()
        assert stats["restarts"] == 2
        assert stats["worker_pid"] is None

        value4, pid4 = pool.run(_heavy_square_task, 10)
        assert value4 == 100
        assert pid4 != pid3

        before_giant = pool.stats()["restarts"]
        value5, _ = pool.run(_heavy_square_task, 11, megapixels=24.0)
        assert value5 == 121
        after_giant = pool.stats()
        assert after_giant["restarts"] >= before_giant + 1
        assert after_giant["worker_pid"] is None
    finally:
        pool.close()


def test_stage22_stress_500_giant_spread_500(monkeypatch) -> None:
    pages = [_make_ordinary_page(0), _make_ordinary_page(1)]
    giant = Image.new("RGB", (6000, 4000), (205, 205, 205))
    assert mb.is_giant_spread(6000, 4000) is True
    assess = _resolve_attr(
        "assess_enhanced_discrepancy",
        (
            "typolith.engines.memory_budget",
            "typolith.engines.enhance",
            "typolith.engines.enhancement",
            "typolith.engines.analysis",
            "typolith.engines.optical",
            "typolith.engines.pipeline",
        ),
    )
    gc.collect()

    tracemalloc.start()
    try:
        for i in range(500):
            mb.compute_downsampled_luma_p90(pages[i % 2])
            mb.bucket_line_width(300 + (i % 600))
        current_500, _ = tracemalloc.get_traced_memory()

        mb.compute_downsampled_luma_p90(giant)
        mb.downsample_for_analysis(giant)
        assess(giant, giant)
        mb.release_ort_session_caches()
        gc.collect()

        for i in range(500):
            mb.compute_downsampled_luma_p90(pages[i % 2])
            mb.bucket_line_width(300 + (i % 600))
        current_after, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 120 * 1024 * 1024
    assert current_after - current_500 < 5 * 1024 * 1024
    assert mb.read_process_rss_mb() < 2200.0
