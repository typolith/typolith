"""Tests for Phase C optimizations: Apple Silicon CoreML, GPU/decode overlap, and strip restore."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper
from PIL import Image

from typolith.engines import optical, restore_onnx
from typolith.engines.layout_onnx import (
    OnnxLayoutEngine,
    _decompose_hardswish_for_coreml,
    clear_layout_session_cache,
    resolve_default_layout_model_path,
)
from typolith.engines.optical import (
    OnnxCtcOpticalEngine,
    OnnxModelMeta,
    _onnx_has_coreml_unfriendly_ops,
    _resolve_coreml_compute_units,
    _select_auto_coreml_backend,
    clear_optical_session_cache,
)
from typolith.engines.restore_onnx import (
    clear_restore_session_cache,
    resolve_default_restore_model_path,
    restore_image_neural,
)
from typolith.ir.models import TextLine, TextRegion
from typolith.storage.project import TypolithProject


def _build_simple_ctc_model(out_onnx: Path, *, ops: tuple[str, ...] = ("Softmax",)) -> Path:
    weights = np.array([[[0.4, -0.1, 0.3]]], dtype=np.float32)
    nodes = [
        helper.make_node("ReduceMean", ["input"], ["m"], axes=[1, 2], keepdims=0),
        helper.make_node("Unsqueeze", ["m", "ax"], ["mu"]),
        helper.make_node("Mul", ["mu", "w"], ["raw"]),
    ]
    inits = [
        helper.make_tensor("ax", TensorProto.INT64, [1], [2]),
        helper.make_tensor("w", TensorProto.FLOAT, list(weights.shape), weights.flatten().tolist()),
    ]
    cur = "raw"
    if "LogSoftmax" in ops:
        nodes.append(helper.make_node("LogSoftmax", [cur], ["logits"], axis=-1))
    elif "Softmax" in ops:
        nodes.append(helper.make_node("Softmax", [cur], ["logits"], axis=-1))
    elif "Attention" in ops:
        nodes.append(helper.make_node("Softmax", [cur], ["s0"], axis=-1))
        nodes.append(helper.make_node("Attention", ["s0", "s0", "s0"], ["logits"]))
    else:
        nodes.append(helper.make_node("Identity", [cur], ["logits"]))
    graph = helper.make_graph(
        nodes,
        "TestCTC",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", 1, 48, "width"])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", "width", 3])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    out_onnx.write_bytes(model.SerializeToString())
    meta = {
        "model_id": out_onnx.stem,
        "alphabet": ["_", "a", "b"],
        "input_height": 48,
        "max_width": 2048,
    }
    out_onnx.with_name(f"{out_onnx.stem}.typolith-model.json").write_text(json.dumps(meta), encoding="utf-8")
    return out_onnx


def _build_identity_restore_model(out_onnx: Path, *, scale: float = 1.0, bias: float = 0.0) -> Path:
    scale_t = helper.make_tensor("scale_val", TensorProto.FLOAT, [1, 1, 1, 1], [float(scale)])
    bias_t = helper.make_tensor("bias_val", TensorProto.FLOAT, [1, 1, 1, 1], [float(bias)])
    zero_t = helper.make_tensor("clip_min", TensorProto.FLOAT, [], [0.0])
    one_t = helper.make_tensor("clip_max", TensorProto.FLOAT, [], [1.0])
    graph = helper.make_graph(
        [
            helper.make_node("Mul", ["image", "scale_val"], ["scaled"]),
            helper.make_node("Add", ["scaled", "bias_val"], ["shifted"]),
            helper.make_node("Clip", ["shifted", "clip_min", "clip_max"], ["restored"]),
        ],
        "DummyRestore",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, ["batch", 3, "height", "width"])],
        [helper.make_tensor_value_info("restored", TensorProto.FLOAT, ["batch", 3, "height", "width"])],
        initializer=[scale_t, bias_t, zero_t, one_t],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    out_onnx.write_bytes(model.SerializeToString())
    return out_onnx


def test_coreml_compute_units_and_logsoftmax_allowed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TYPOLITH_COREML_COMPUTE_UNITS", raising=False)
    assert _resolve_coreml_compute_units() == "CPUAndGPU"
    monkeypatch.setenv("TYPOLITH_COREML_COMPUTE_UNITS", "all")
    assert _resolve_coreml_compute_units() == "ALL"
    monkeypatch.setenv("TYPOLITH_COREML_COMPUTE_UNITS", "invalid_unit")
    assert _resolve_coreml_compute_units() == "CPUAndGPU"

    logsm = _build_simple_ctc_model(tmp_path / "lsm.onnx", ops=("LogSoftmax",))
    attn = _build_simple_ctc_model(tmp_path / "attn.onnx", ops=("Attention",))
    assert not _onnx_has_coreml_unfriendly_ops(logsm)
    assert _onnx_has_coreml_unfriendly_ops(attn)


def test_select_auto_coreml_backend_benchmarks_caches_and_recovers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_path = _build_simple_ctc_model(tmp_path / "ctc.onnx", ops=("Softmax",))
    meta = OnnxModelMeta.model_validate_json(
        model_path.with_name("ctc.typolith-model.json").read_text(encoding="utf-8")
    )
    cache_file = tmp_path / "coreml_bench.json"
    monkeypatch.setenv("TYPOLITH_COREML_BENCH", "1")
    monkeypatch.setenv("TYPOLITH_COREML_BENCH_CACHE", str(cache_file))

    class _FakeIO:
        def __init__(self, name: str) -> None:
            self.name = name

    class _TimedSess:
        def __init__(self, delay_s: float) -> None:
            self.delay_s = delay_s
            self.calls = 0

        def get_inputs(self) -> list[_FakeIO]:
            return [_FakeIO("input")]

        def get_outputs(self) -> list[_FakeIO]:
            return [_FakeIO("logits")]

        def run(self, _outs: Any, _feed: dict[str, Any]) -> list[np.ndarray]:
            self.calls += 1
            if self.delay_s > 0:
                time.sleep(self.delay_s)
            return [np.zeros((1, 10, 3), dtype=np.float32)]

    # Failing CoreML session must return False and NOT poison cache
    assert (
        _select_auto_coreml_backend(
            model_path,
            meta,
            cpu_session=_TimedSess(0.0),
            active_precision="fp32",
            eff_intra_threads=4,
            buckets=(256, 512),
            get_coreml_session_fn=lambda _bw: (_ for _ in ()).throw(RuntimeError("coreml error")),
        )
        is False
    )
    assert not cache_file.exists()

    # Fast CoreML beats slower CPU -> cached True
    fast_cm = _TimedSess(0.0005)
    slow_cpu = _TimedSess(0.004)
    assert (
        _select_auto_coreml_backend(
            model_path,
            meta,
            cpu_session=slow_cpu,
            active_precision="fp32",
            eff_intra_threads=4,
            buckets=(256, 512),
            get_coreml_session_fn=lambda bw: (fast_cm, bw, "input", "logits"),
        )
        is True
    )
    assert cache_file.is_file()

    # Subsequent call hits cache without touching get_coreml_session_fn
    assert (
        _select_auto_coreml_backend(
            model_path,
            meta,
            cpu_session=_TimedSess(0.0),
            active_precision="fp32",
            eff_intra_threads=4,
            buckets=(256, 512),
            get_coreml_session_fn=lambda _bw: (_ for _ in ()).throw(AssertionError("should use cache")),
        )
        is True
    )

    # Slower CoreML than CPU -> cached False (for different thread key)
    slow_cm = _TimedSess(0.004)
    fast_cpu = _TimedSess(0.0005)
    assert (
        _select_auto_coreml_backend(
            model_path,
            meta,
            cpu_session=fast_cpu,
            active_precision="fp32",
            eff_intra_threads=2,
            buckets=(256, 512),
            get_coreml_session_fn=lambda bw: (slow_cm, bw, "input", "logits"),
        )
        is False
    )


def test_optical_async_gpu_decode_overlap_parity_and_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_optical_session_cache()
    eng = OnnxCtcOpticalEngine(_build_simple_ctc_model(tmp_path / "ctc.onnx", ops=()))
    eng._has_gpu_ep = True
    monkeypatch.setenv("TYPOLITH_ONNX_BATCH_SIZE", "2")

    lines = [
        TextLine(
            id=f"p1_l{i:03d}",
            reading_order=i - 1,
            baseline=[(10, 40 * i), (110 + i * 25, 40 * i)],
            polygon=[(10, 40 * i - 20), (110 + i * 25, 40 * i - 20), (110 + i * 25, 40 * i + 5), (10, 40 * i + 5)],
        )
        for i in range(1, 6)
    ]
    img = Image.new("RGB", (400, 260), (240, 235, 220))

    monkeypatch.setenv("TYPOLITH_ASYNC_GPU_DECODE", "0")
    ref = eng.recognize_lines(Path("p1.png"), lines, page_image=img, detect_rubric=False)

    monkeypatch.setenv("TYPOLITH_ASYNC_GPU_DECODE", "1")
    got = eng.recognize_lines(Path("p1.png"), lines, page_image=img, detect_rubric=False)

    assert [ln.id for ln in got] == [ln.id for ln in ref]
    assert [ln.text for ln in got] == [ln.text for ln in ref]

    def _boom(_tensors: list[np.ndarray], _bs: int) -> list[tuple[np.ndarray, Any]]:
        raise RuntimeError("cuda batch crash")

    monkeypatch.setattr(eng, "_run_outputs_batch", _boom)
    with pytest.raises(RuntimeError, match="cuda batch crash"):
        eng.recognize_lines(Path("p1.png"), lines, page_image=img, detect_rubric=False)


def test_project_chunk_batch_async_gpu_decode_overlap_and_fault_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_optical_session_cache()
    scans_dir = tmp_path / "scans"
    scans_dir.mkdir()
    for p_idx in range(1, 3):
        Image.new("RGB", (320, 240), (245, 240, 225)).save(scans_dir / f"p{p_idx:02d}.png")

    class _StubLayout:
        name = "stub-layout"

        def segment_page(self, image_path: Path, page_id: str, **_kw: Any) -> list[TextRegion]:
            return [
                TextRegion(
                    id="r1",
                    reading_order=0,
                    region_type="paragraph",
                    polygon=[(5, 5), (300, 5), (300, 220), (5, 220)],
                    lines=[
                        TextLine(
                            id=f"{page_id}_l{i:03d}",
                            reading_order=i - 1,
                            baseline=[(10, 40 * i), (140 + i * 20, 40 * i)],
                            polygon=[(10, 40 * i - 18), (140 + i * 20, 40 * i - 18), (140 + i * 20, 40 * i + 6), (10, 40 * i + 6)],
                        )
                        for i in range(1, 5)
                    ],
                )
            ]

    eng = OnnxCtcOpticalEngine(_build_simple_ctc_model(tmp_path / "ctc.onnx", ops=()))
    eng._has_gpu_ep = True
    monkeypatch.setenv("TYPOLITH_ONNX_BATCH_SIZE", "2")
    monkeypatch.setattr("typolith.engines.layout.get_layout_engine", lambda **_kw: _StubLayout())
    monkeypatch.setattr("typolith.engines.optical.load_optical_engine", lambda **_kw: eng)

    proj_seq = TypolithProject.create_project(tmp_path / "proj_seq", name="Seq")
    proj_seq.import_source(scans_dir / "p01.png")
    proj_seq.import_source(scans_dir / "p02.png")
    proj_seq = TypolithProject.open_project(tmp_path / "proj_seq")
    monkeypatch.setenv("TYPOLITH_ASYNC_GPU_DECODE", "0")
    proj_seq.segment_and_recognize_pages(
        list(proj_seq.manifest.pages),
        model_path=eng.model_path,
        continue_on_error=True,
    )

    proj_async = TypolithProject.create_project(tmp_path / "proj_async", name="Async")
    proj_async.import_source(scans_dir / "p01.png")
    proj_async.import_source(scans_dir / "p02.png")
    proj_async = TypolithProject.open_project(tmp_path / "proj_async")
    monkeypatch.setenv("TYPOLITH_ASYNC_GPU_DECODE", "1")
    proj_async.segment_and_recognize_pages(
        list(proj_async.manifest.pages),
        model_path=eng.model_path,
        continue_on_error=True,
    )

    for pid in proj_seq.manifest.pages:
        s_lines = [ln for reg in proj_seq.get_page(pid).regions for ln in reg.lines]
        a_lines = [ln for reg in proj_async.get_page(pid).regions for ln in reg.lines]
        assert [ln.id for ln in a_lines] == [ln.id for ln in s_lines]
        assert [ln.text for ln in a_lines] == [ln.text for ln in s_lines]

    # Per-page fallback when _run_logits_batch crashes during chunk batch
    calls = {"n": 0}
    orig_batch = eng._run_logits_batch

    def _flaky_batch(tensors: list[np.ndarray], bs: int) -> list[np.ndarray]:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("transient gpu chunk error")
        return orig_batch(tensors, bs)

    monkeypatch.setattr(eng, "_run_logits_batch", _flaky_batch)
    proj_fb = TypolithProject.create_project(tmp_path / "proj_fb", name="FB")
    proj_fb.import_source(scans_dir / "p01.png")
    proj_fb.import_source(scans_dir / "p02.png")
    proj_fb = TypolithProject.open_project(tmp_path / "proj_fb")
    errors: list[str] = []
    proj_fb.segment_and_recognize_pages(
        list(proj_fb.manifest.pages),
        model_path=eng.model_path,
        continue_on_error=True,
        on_page_error=lambda pid, _exc: errors.append(pid),
    )
    assert errors == []
    assert calls["n"] >= 2


def test_restore_version_priority_and_strip_accumulation_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_restore_session_cache()
    monkeypatch.delenv("TYPOLITH_RESTORE_MODEL", raising=False)
    # Bundled v2 (in src/typolith/assets/models) must beat older v1 in cwd/models
    cwd_dir = tmp_path / "old_cwd" / "models"
    _build_identity_restore_model(cwd_dir / "typolith_restore_v1.onnx")
    monkeypatch.chdir(tmp_path / "old_cwd")
    resolved = resolve_default_restore_model_path()
    assert resolved is not None and resolved.name == "typolith_restore_v2.onnx"

    # Strip accumulation on non-multiple 700x640 RGB image vs exact full-page reference
    model_path = _build_identity_restore_model(tmp_path / "lift.onnx", scale=0.85, bias=0.12)
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 256, size=(640, 700, 3), dtype=np.uint8)
    src = Image.fromarray(arr, mode="RGB")

    # Compute exact reference using full-page float32 accumulation
    tile_px, ov_px = 256, 32
    src_f32 = arr.astype(np.float32) / 255.0
    ref_out = np.clip(src_f32 * 0.85 + 0.12, 0.0, 1.0)
    ref_u8 = np.clip(np.rint(ref_out * 255.0), 0, 255).astype(np.uint8)

    got_img, ok = restore_image_neural(
        src,
        model_path=model_path,
        tile_size=tile_px,
        overlap=ov_px,
        power_mode="normal",
        device="cpu",
    )
    assert ok is True
    got_u8 = np.asarray(got_img, dtype=np.uint8)
    assert got_u8.shape == ref_u8.shape
    assert int(np.max(np.abs(got_u8.astype(np.int16) - ref_u8.astype(np.int16)))) <= 1


def test_restore_coreml_fallback_to_cpu_on_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_restore_session_cache()
    model_path = _build_identity_restore_model(tmp_path / "r.onnx", scale=1.0, bias=0.1)
    monkeypatch.setattr(restore_onnx.sys, "platform", "darwin")
    monkeypatch.setenv("TYPOLITH_RESTORE_COREML", "1")
    monkeypatch.setattr("onnxruntime.get_available_providers", lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"])

    class _BrokenCmSess:
        def get_inputs(self) -> list[Any]:
            return [type("IO", (), {"name": "image"})()]

        def get_outputs(self) -> list[Any]:
            return [type("IO", (), {"name": "restored"})()]

        def run(self, *_a: Any, **_kw: Any) -> Any:
            raise RuntimeError("simulated coreml tile error")

    monkeypatch.setattr(
        restore_onnx,
        "_get_restore_coreml_session",
        lambda _p, _t: (_BrokenCmSess(), "image", "restored"),
    )
    src = Image.new("RGB", (120, 90), (100, 120, 140))
    out, ok = restore_image_neural(src, model_path=model_path, power_mode="normal", device="auto")
    assert ok is True
    assert out.size == (120, 90)
    assert len(restore_onnx._COREML_RESTORE_FAILED) == 1


def test_layout_decompose_hardswish_parity_and_coreml_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_layout_session_cache()
    layout_path = resolve_default_layout_model_path()
    if layout_path is not None and layout_path.is_file():
        import onnxruntime as ort

        m = onnx.load(str(layout_path), load_external_data=True)
        decomposed = _decompose_hardswish_for_coreml(m)
        assert not any(n.op_type == "HardSwish" for n in decomposed.graph.node)
        out_onnx = tmp_path / "layout_no_hs.onnx"
        onnx.save_model(decomposed, str(out_onnx), save_as_external_data=False)

        ref_sess = ort.InferenceSession(str(layout_path), providers=["CPUExecutionProvider"])
        new_sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
        x = np.random.default_rng(1).random((1, 3, 256, 256), dtype=np.float32)
        in_name = ref_sess.get_inputs()[0].name
        out_names = [o.name for o in ref_sess.get_outputs()]
        ref_outs = ref_sess.run(out_names, {in_name: x})
        new_outs = new_sess.run(out_names, {in_name: x})
        max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(ref_outs, new_outs))
        assert max_diff < 1e-5

        # Test runtime fallback in OnnxLayoutEngine.segment_page when CoreML fails
        eng = OnnxLayoutEngine(model_path=layout_path, power_mode="normal", device="cpu")
        eng._coreml_enabled = True
        monkeypatch.setattr(
            eng,
            "_get_coreml_session",
            lambda _h, _w: (_ for _ in ()).throw(RuntimeError("coreml layout error")),
        )
        img_path = tmp_path / "page.png"
        Image.new("RGB", (200, 200), (240, 240, 240)).save(img_path)
        regions = eng.segment_page(img_path, "p0001")
        assert isinstance(regions, list)
        assert eng._coreml_enabled is False
    elif sys.platform:
        pytest.skip("No bundled layout model found on disk")
