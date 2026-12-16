"""Tests for optical engine micro-batching, CoreML auto-gating, meta fields and warm-up."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from typolith.engines import optical
from typolith.engines.optical import (
    OnnxCtcOpticalEngine,
    OnnxModelMeta,
    _onnx_has_coreml_unfriendly_ops,
    _resolve_precision_mode,
    clear_optical_session_cache,
    resolve_companion_int8_path,
    select_onnx_providers,
    warm_up_optical_model,
)
from typolith.engines.quantize import build_turbo_int8_model

ALPHABET = ["_", "a", "b"]


def _build_dynamic_model(
    out_onnx: Path,
    *,
    softmax: bool = False,
    lstm: bool = False,
    dynamic_batch: bool = True,
    meta_extra: dict[str, Any] | None = None,
) -> Path:
    """Columnwise model: (N,1,48,W) -> (N,W,3); each output column depends only on its input column."""
    weights = np.array([[[0.3, -0.2, 0.5]]], dtype=np.float32)
    nodes = [
        helper.make_node("ReduceMean", ["input"], ["m"], axes=[1, 2], keepdims=0),
        helper.make_node("Unsqueeze", ["m", "ax"], ["mu"]),
    ]
    inits = [
        helper.make_tensor("ax", TensorProto.INT64, [1], [2]),
        helper.make_tensor("w", TensorProto.FLOAT, list(weights.shape), weights.flatten().tolist()),
    ]
    if lstm:
        inits.extend(
            [
                helper.make_tensor("ax1", TensorProto.INT64, [1], [1]),
                helper.make_tensor("lstm_w", TensorProto.FLOAT, [1, 12, 1], [0.05] * 12),
                helper.make_tensor("lstm_r", TensorProto.FLOAT, [1, 12, 3], [0.02] * 36),
            ]
        )
        nodes.extend(
            [
                helper.make_node("Transpose", ["mu"], ["mu_t"], perm=[1, 0, 2]),
                helper.make_node("LSTM", ["mu_t", "lstm_w", "lstm_r"], ["lstm_y"], hidden_size=3),
                helper.make_node("Squeeze", ["lstm_y", "ax1"], ["lstm_sq"]),
                helper.make_node("Transpose", ["lstm_sq"], ["logits"], perm=[1, 0, 2]),
            ]
        )
    elif softmax:
        nodes.extend(
            [
                helper.make_node("Mul", ["mu", "w"], ["raw"]),
                helper.make_node("Softmax", ["raw"], ["logits"], axis=-1),
            ]
        )
    else:
        nodes.extend(
            [
                helper.make_node("Mul", ["mu", "w"], ["raw"]),
                helper.make_node("Identity", ["raw"], ["logits"]),
            ]
        )
    batch_dim: Any = "batch" if dynamic_batch else 1
    graph = helper.make_graph(
        nodes,
        "ColumnCTC",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [batch_dim, 1, 48, "width"])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [batch_dim, "width", 3])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    out_onnx.write_bytes(model.SerializeToString())
    meta = {
        "model_id": out_onnx.stem,
        "alphabet": ALPHABET,
        "input_height": 48,
        "max_width": 2048,
        **(meta_extra or {}),
    }
    out_onnx.with_name(f"{out_onnx.stem}.typolith-model.json").write_text(json.dumps(meta), encoding="utf-8")
    return out_onnx


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_optical_session_cache()
    for var in (
        "TYPOLITH_ONNX_USE_COREML",
        "TYPOLITH_ONNX_BATCH_SIZE",
        "TYPOLITH_ONNX_PRECISION",
        "TYPOLITH_INT8_CACHE_DIR",
    ):
        monkeypatch.delenv(var, raising=False)


def _tensors() -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    widths = [64, 200, 96, 130, 64, 310]
    return [rng.random((1, 1, 48, w), dtype=np.float32) for w in widths]


def test_meta_defaults_and_json_parsing() -> None:
    meta = OnnxModelMeta.model_validate_json(json.dumps({"model_id": "m", "alphabet": ALPHABET}))
    assert meta.temperature == 1.0
    assert meta.preferred_batch_size is None
    assert meta.prefer_coreml is None
    meta2 = OnnxModelMeta.model_validate_json(
        json.dumps(
            {
                "model_id": "m",
                "alphabet": ALPHABET,
                "temperature": 1.5,
                "preferred_batch_size": 4,
                "prefer_coreml": True,
            }
        )
    )
    assert (meta2.temperature, meta2.preferred_batch_size, meta2.prefer_coreml) == (1.5, 4, True)
    with pytest.raises(ValueError):
        OnnxModelMeta(model_id="m", alphabet=ALPHABET, temperature=0.0)
    with pytest.raises(ValueError):
        OnnxModelMeta(model_id="m", alphabet=ALPHABET, preferred_batch_size=0)


def test_batch_size_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = OnnxCtcOpticalEngine(_build_dynamic_model(tmp_path / "a.onnx"))
    assert eng._dynamic_batch is True
    assert eng._resolve_batch_size(False) == 1
    assert eng._resolve_batch_size(True) == 8
    eng.meta.preferred_batch_size = 3
    assert eng._resolve_batch_size(True) == 3
    monkeypatch.setenv("TYPOLITH_ONNX_BATCH_SIZE", "5")
    assert eng._resolve_batch_size(False) == 5


def test_microbatch_matches_b1(tmp_path: Path) -> None:
    eng = OnnxCtcOpticalEngine(_build_dynamic_model(tmp_path / "a.onnx"))
    tensors = _tensors()
    ref = [eng._run_logits(t) for t in tensors]
    got = eng._run_logits_batch(tensors, 4)
    assert len(got) == len(ref)
    for r, g in zip(ref, got):
        assert r.shape == g.shape
        assert float(np.max(np.abs(r - g))) < 1e-4
    assert eng._batch_rejected is False


def test_microbatch_falls_back_when_batch_rejected(tmp_path: Path) -> None:
    eng = OnnxCtcOpticalEngine(_build_dynamic_model(tmp_path / "a.onnx"))
    tensors = _tensors()
    ref = [eng._run_logits(t) for t in tensors]
    real = eng.session

    class _StaticBatch:
        def get_inputs(self) -> Any:
            return real.get_inputs()

        def get_outputs(self) -> Any:
            return real.get_outputs()

        def run(self, names: Any, feed: dict[str, np.ndarray]) -> Any:
            if next(iter(feed.values())).shape[0] > 1:
                raise RuntimeError("static batch")
            return real.run(names, feed)

    eng.session = _StaticBatch()
    got = eng._run_logits_batch(tensors, 4)
    assert eng._batch_rejected is True
    for r, g in zip(ref, got):
        assert float(np.max(np.abs(r - g))) < 1e-4


def test_static_batch_model_is_not_dynamic(tmp_path: Path) -> None:
    eng = OnnxCtcOpticalEngine(_build_dynamic_model(tmp_path / "s.onnx", dynamic_batch=False))
    assert eng._dynamic_batch is False
    tensors = _tensors()
    got = eng._run_logits_batch(tensors, 4)
    assert [g.shape[1] for g in got] == [t.shape[3] for t in tensors]


def _force_darwin_coreml(monkeypatch: pytest.MonkeyPatch) -> None:
    import onnxruntime as ort

    real = ort.get_available_providers
    monkeypatch.setattr(ort, "get_available_providers", lambda: [*real(), "CoreMLExecutionProvider"])
    monkeypatch.setattr(optical.sys, "platform", "darwin")
    monkeypatch.setattr(optical, "_COREML_MIN_AUTO_MODEL_BYTES", 0)


def test_unfriendly_op_detection(tmp_path: Path) -> None:
    assert _onnx_has_coreml_unfriendly_ops(_build_dynamic_model(tmp_path / "lstm.onnx", lstm=True))
    assert not _onnx_has_coreml_unfriendly_ops(_build_dynamic_model(tmp_path / "sm.onnx", softmax=True))
    assert not _onnx_has_coreml_unfriendly_ops(_build_dynamic_model(tmp_path / "plain.onnx"))
    assert not _onnx_has_coreml_unfriendly_ops(tmp_path / "missing.onnx")


def test_coreml_auto_allows_softmax_blocks_lstm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _force_darwin_coreml(monkeypatch)
    lstm_m = _build_dynamic_model(tmp_path / "lstm.onnx", lstm=True)
    assert OnnxCtcOpticalEngine(lstm_m)._coreml_enabled is False
    sm_m = _build_dynamic_model(tmp_path / "sm.onnx", softmax=True)
    assert OnnxCtcOpticalEngine(sm_m)._coreml_enabled is True
    plain = _build_dynamic_model(tmp_path / "plain.onnx")
    assert OnnxCtcOpticalEngine(plain)._coreml_enabled is True


def test_coreml_prefer_and_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _force_darwin_coreml(monkeypatch)
    pref = _build_dynamic_model(tmp_path / "pref.onnx", lstm=True, meta_extra={"prefer_coreml": True})
    assert OnnxCtcOpticalEngine(pref)._coreml_enabled is True
    nope = _build_dynamic_model(tmp_path / "nope.onnx", meta_extra={"prefer_coreml": False})
    assert OnnxCtcOpticalEngine(nope)._coreml_enabled is False
    lstm_m = _build_dynamic_model(tmp_path / "lstm.onnx", lstm=True)
    monkeypatch.setenv("TYPOLITH_ONNX_USE_COREML", "1")
    assert OnnxCtcOpticalEngine(lstm_m)._coreml_enabled is True


def test_temperature_passed_to_decoder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from typolith.ir.models import TextLine

    model = _build_dynamic_model(tmp_path / "t.onnx", meta_extra={"temperature": 2.5})
    eng = OnnxCtcOpticalEngine(model)
    seen: dict[str, Any] = {}

    def fake(logits: Any, **kw: Any) -> tuple[str, float, float]:
        seen.update(kw)
        return ("", 0.0, 0.0)

    monkeypatch.setattr(optical, "selective_ctc_decode", fake)
    line = TextLine(
        id="l1", reading_order=0, baseline=[(0, 10), (50, 10)], polygon=[(0, 0), (50, 0), (50, 20), (0, 20)], text=""
    )
    eng._decode_logits_to_line(
        line,
        np.zeros((1, 4, 3), dtype=np.float32),
        rgb_np=np.zeros((20, 50, 3), dtype=np.uint8),
        low_conf_threshold=0.85,
        detect_rubric=False,
    )
    assert seen["temperature"] == 2.5


def test_warm_up_optical_model(tmp_path: Path) -> None:
    model = _build_dynamic_model(tmp_path / "w.onnx")
    info = warm_up_optical_model(model, power_mode="quiet")
    assert info["ready"] is True
    assert info["precision"] == "fp32"
    assert info["has_char_lm"] is False
    assert info["coreml_enabled"] is False
    assert info["warmed_buckets"] == []


def test_layout_session_uses_enable_all(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import onnxruntime as ort

    from typolith.engines.layout_onnx import OnnxLayoutEngine

    captured: dict[str, Any] = {}

    class _Stop(Exception):
        pass

    def fake_session(path: str, sess_options: Any = None, providers: Any = None) -> Any:
        captured["opts"] = sess_options
        raise _Stop

    model = tmp_path / "layout.onnx"
    model.write_bytes(b"x")
    monkeypatch.setattr(ort, "InferenceSession", fake_session)
    with pytest.raises(_Stop):
        OnnxLayoutEngine(model_path=model)
    opts = captured["opts"]
    assert opts.graph_optimization_level == ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    assert opts.intra_op_num_threads <= 4


def _build_matmul_model(
    out_onnx: Path,
    *,
    meta_extra: dict[str, Any] | None = None,
) -> Path:
    """Valid dynamic-batch ONNX CTC graph with MatMul weights for INT8 quantization tests."""
    num_classes = len(ALPHABET)
    w_proj = np.zeros((48, 2 * num_classes), dtype=np.float32)
    bias_vals = np.full((1, 2, num_classes), -2.0, dtype=np.float32)
    bias_vals[0, 0, 1] = 8.0
    bias_vals[0, 1, 2] = 8.0

    nodes = [
        helper.make_node("ReduceMean", ["input"], ["pooled"], axes=[1, 3], keepdims=0),
        helper.make_node("MatMul", ["pooled", "w_proj"], ["mm"]),
        helper.make_node("Reshape", ["mm", "out_shape"], ["reshaped"]),
        helper.make_node("Add", ["reshaped", "bias_logits"], ["logits"]),
    ]
    graph = helper.make_graph(
        nodes,
        "MatMulCTC",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", 1, 48, "width"])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 2, num_classes])],
        initializer=[
            helper.make_tensor("w_proj", TensorProto.FLOAT, list(w_proj.shape), w_proj.flatten().tolist()),
            helper.make_tensor("out_shape", TensorProto.INT64, [3], [1, 2, num_classes]),
            helper.make_tensor("bias_logits", TensorProto.FLOAT, list(bias_vals.shape), bias_vals.flatten().tolist()),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    out_onnx.write_bytes(model.SerializeToString())
    meta = {
        "model_id": out_onnx.stem,
        "alphabet": ALPHABET,
        "input_height": 48,
        "max_width": 2048,
        **(meta_extra or {}),
    }
    out_onnx.with_name(f"{out_onnx.stem}.typolith-model.json").write_text(json.dumps(meta), encoding="utf-8")
    return out_onnx


def test_select_onnx_providers_openvino_ordering(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TYPOLITH_ONNX_USE_COREML", raising=False)
    ordered = select_onnx_providers(
        ["CPUExecutionProvider", "OpenVINOExecutionProvider", "DmlExecutionProvider", "CUDAExecutionProvider"]
    )
    assert ordered == [
        "CUDAExecutionProvider",
        "DmlExecutionProvider",
        "OpenVINOExecutionProvider",
        "CPUExecutionProvider",
    ]
    assert select_onnx_providers(["CPUExecutionProvider", "OpenVINOExecutionProvider"]) == [
        "OpenVINOExecutionProvider",
        "CPUExecutionProvider",
    ]
    monkeypatch.setenv("TYPOLITH_ONNX_USE_COREML", "1")
    assert select_onnx_providers(
        ["CoreMLExecutionProvider", "OpenVINOExecutionProvider", "CPUExecutionProvider"]
    ) == [
        "CoreMLExecutionProvider",
        "OpenVINOExecutionProvider",
        "CPUExecutionProvider",
    ]


def test_precision_mode_env_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _resolve_precision_mode() == "auto"
    for raw, expected in (
        ("", "auto"),
        ("auto", "auto"),
        ("unknown", "auto"),
        ("fp32", "fp32"),
        ("FLOAT32", "fp32"),
        ("int8", "int8"),
        ("uint8", "int8"),
        ("quant", "int8"),
    ):
        monkeypatch.setenv("TYPOLITH_ONNX_PRECISION", raw)
        assert _resolve_precision_mode() == expected


def test_companion_int8_autoselect_and_precision_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = _build_matmul_model(tmp_path / "m.onnx")
    comp = tmp_path / "m.int8.onnx"
    build_turbo_int8_model(model, comp, exclude_stem_head=False, include_conv=False)

    eng_auto = OnnxCtcOpticalEngine(model)
    assert eng_auto.precision == "int8"

    info = warm_up_optical_model(model, power_mode="quiet")
    assert info["precision"] == "int8"

    monkeypatch.setenv("TYPOLITH_ONNX_PRECISION", "fp32")
    eng_fp32 = OnnxCtcOpticalEngine(model)
    assert eng_fp32.precision == "fp32"
    assert eng_fp32.session is not eng_auto.session


def test_companion_int8_corrupt_falls_back_to_fp32(tmp_path: Path) -> None:
    model = _build_matmul_model(tmp_path / "badcomp.onnx")
    (tmp_path / "badcomp.int8.onnx").write_bytes(b"not a valid onnx model")

    eng = OnnxCtcOpticalEngine(model)
    assert eng.precision == "fp32"
    assert eng.session is not None


def test_auto_int8_cpu_caching_and_gpu_openvino_bypass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import onnxruntime as ort

    cache_dir = tmp_path / "int8_cache"
    monkeypatch.setenv("TYPOLITH_INT8_CACHE_DIR", str(cache_dir))
    model = _build_matmul_model(tmp_path / "auto_m.onnx", meta_extra={"auto_int8_cpu": True})

    # CPU auto_int8_cpu=True builds cached INT8 graph and sets precision="int8"
    eng_cpu = OnnxCtcOpticalEngine(model)
    assert eng_cpu.precision == "int8"
    cached_files = list(cache_dir.glob("*_qu8_pc_conv_v1.onnx"))
    assert len(cached_files) == 1

    # Bypass INT8 on CUDA / DirectML GPU EPs even if precision=int8 and companion exists
    (tmp_path / "auto_m.int8.onnx").write_bytes(cached_files[0].read_bytes())
    real_session_cls = ort.InferenceSession
    captured_calls: list[tuple[str, Any, Any]] = []

    class _DummyTensorInfo:
        def __init__(self, name: str, shape: list[Any]) -> None:
            self.name = name
            self.shape = shape

    class _DummySession:
        def get_inputs(self) -> list[Any]:
            return [_DummyTensorInfo("input", ["batch", 1, 48, "width"])]

        def get_outputs(self) -> list[Any]:
            return [_DummyTensorInfo("logits", ["batch", 2, len(ALPHABET)])]

    def fake_session(path: str, sess_options: Any = None, providers: Any = None) -> Any:
        captured_calls.append((path, sess_options, providers))
        return _DummySession()

    monkeypatch.setattr(ort, "InferenceSession", fake_session)
    for gpu_ep in ("CUDAExecutionProvider", "DmlExecutionProvider"):
        clear_optical_session_cache()
        captured_calls.clear()
        monkeypatch.setenv("TYPOLITH_ONNX_PRECISION", "int8")
        monkeypatch.setattr(ort, "get_available_providers", lambda ep=gpu_ep: [ep, "CPUExecutionProvider"])
        eng_gpu = OnnxCtcOpticalEngine(model)
        assert eng_gpu.precision == "fp32"
        assert len(captured_calls) == 1
        assert Path(captured_calls[0][0]).resolve() == model.resolve()
        assert captured_calls[0][1].intra_op_num_threads <= 4
        if gpu_ep == "DmlExecutionProvider":
            assert captured_calls[0][1].enable_mem_pattern is False

    # OpenVINO in auto mode skips auto_int8_cpu cache quantization (stays fp32 unless companion/int8 forced)
    clear_optical_session_cache()
    monkeypatch.delenv("TYPOLITH_ONNX_PRECISION", raising=False)
    (tmp_path / "auto_m.int8.onnx").unlink()
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["OpenVINOExecutionProvider", "CPUExecutionProvider"])
    captured_calls.clear()
    eng_ov = OnnxCtcOpticalEngine(model)
    assert eng_ov.precision == "fp32"
    assert Path(captured_calls[0][0]).resolve() == model.resolve()
    del real_session_cls


def test_meta_int8_model_path_traversal_rejected(tmp_path: Path) -> None:
    evil = _build_matmul_model(tmp_path / "evil.onnx")
    sub = tmp_path / "sub"
    sub.mkdir()
    model = _build_matmul_model(sub / "m.onnx", meta_extra={"int8_model": "../evil.onnx"})
    meta = OnnxModelMeta.model_validate_json(model.with_name("m.typolith-model.json").read_text(encoding="utf-8"))

    assert resolve_companion_int8_path(model, meta) is None
    assert OnnxCtcOpticalEngine(model).precision == "fp32"

    # Absolute path outside parent is also rejected
    meta_abs = meta.model_copy(update={"int8_model": str(evil.resolve())})
    assert resolve_companion_int8_path(model, meta_abs) is None

    # Valid nested relative path inside model_path.parent is accepted
    nested = sub / "nested" / "m.int8.onnx"
    build_turbo_int8_model(model, nested, exclude_stem_head=False, include_conv=False)
    meta_ok = meta.model_copy(update={"int8_model": "nested/m.int8.onnx"})
    assert resolve_companion_int8_path(model, meta_ok) == nested.resolve()


def test_shared_pool_reuse_across_recognize_lines(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from PIL import Image

    from typolith.ir.models import TextLine

    model = _build_dynamic_model(tmp_path / "pool.onnx")
    eng = OnnxCtcOpticalEngine(model, power_mode="max")
    # Ensure line_workers >= 2 even on 1-core CI runners
    eng.line_workers = 4

    img_path = tmp_path / "page.png"
    Image.new("RGB", (200, 300), (255, 255, 255)).save(img_path)
    lines = [
        TextLine(
            id=f"l{i}",
            reading_order=i,
            baseline=[(10, 20 + i * 20), (180, 20 + i * 20)],
            polygon=[(10, 5 + i * 20), (180, 5 + i * 20), (180, 22 + i * 20), (10, 22 + i * 20)],
        )
        for i in range(10)
    ]

    seen_pools: list[tuple[int, Any]] = []
    real_get_pool = optical._get_optical_pool

    def spy_get_pool(max_workers: int) -> Any:
        pool = real_get_pool(max_workers)
        seen_pools.append((max_workers, pool))
        return pool

    monkeypatch.setattr(optical, "_get_optical_pool", spy_get_pool)

    eng.recognize_lines(img_path, lines, detect_rubric=False)
    first_call_pools = list(seen_pools)
    assert len(first_call_pools) == 2  # prep_workers (4) and effective_workers (4)

    seen_pools.clear()
    eng.recognize_lines(img_path, lines, detect_rubric=False)
    second_call_pools = list(seen_pools)
    assert len(second_call_pools) == 2
    assert second_call_pools[0][1] is first_call_pools[0][1]
    assert second_call_pools[1][1] is first_call_pools[1][1]
    assert not getattr(second_call_pools[0][1], "_shutdown", False)


def test_cu_synodal_v3_meta_enables_auto_int8_cpu() -> None:
    meta_path = Path(__file__).resolve().parents[1] / "models" / "cu_synodal_v3.typolith-model.json"
    meta = OnnxModelMeta.model_validate_json(meta_path.read_text(encoding="utf-8"))
    assert meta.auto_int8_cpu is True


def test_microbatch_edge_bg_vs_constant_padding(tmp_path: Path) -> None:
    eng_edge = OnnxCtcOpticalEngine(
        _build_dynamic_model(tmp_path / "edge.onnx", meta_extra={"pad_mode": "edge_bg"})
    )
    eng_const = OnnxCtcOpticalEngine(
        _build_dynamic_model(tmp_path / "const.onnx", meta_extra={"pad_mode": "constant"})
    )

    short = np.zeros((1, 1, 48, 40), dtype=np.float32)
    short[0, :, :, -1] = 0.25
    long = np.full((1, 1, 48, 80), 0.7, dtype=np.float32)

    captured: list[np.ndarray] = []

    def _capture(eng: OnnxCtcOpticalEngine) -> None:
        real_run = eng.session.run

        def _spy(names: Any, feed: dict[str, np.ndarray], **_kw: Any) -> Any:
            captured.append(next(iter(feed.values())).copy())
            return real_run(names, feed)

        eng.session = type(
            "_SpySess",
            (),
            {
                "get_inputs": eng.session.get_inputs,
                "get_outputs": eng.session.get_outputs,
                "run": staticmethod(_spy),
            },
        )()

    _capture(eng_edge)
    eng_edge._run_logits_batch([long, short], 4)
    assert len(captured) == 1
    assert np.allclose(captured[0][1, :, :, 40:], 0.25)

    captured.clear()
    _capture(eng_const)
    eng_const._run_logits_batch([long, short], 4)
    assert len(captured) == 1
    expected_pad = (1.0 - float(eng_const.meta.mean)) / float(eng_const.meta.std)
    assert np.allclose(captured[0][1, :, :, 40:], expected_pad)


def test_recognize_lines_quality_batched_gpu_fp32_and_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PIL import Image

    from typolith.ir.models import TextLine

    eng = OnnxCtcOpticalEngine(
        _build_dynamic_model(tmp_path / "q.onnx", meta_extra={"pad_mode": "edge_bg"})
    )
    img_path = tmp_path / "page.png"
    arr = np.full((180, 400, 3), 240, dtype=np.uint8)
    arr[22:32, 30:180] = 200  # low contrast line 1 (<90)
    arr[85:95, 30:180] = 20   # normal high-contrast line 2
    Image.fromarray(arr).save(img_path)

    lines = [
        TextLine(
            id="l1",
            reading_order=0,
            baseline=[(20, 45), (220, 45)],
            polygon=[(20, 10), (220, 10), (220, 50), (20, 50)],
            text="",
        ),
        TextLine(
            id="l2",
            reading_order=1,
            baseline=[(20, 110), (220, 110)],
            polygon=[(20, 75), (220, 75), (220, 115), (20, 115)],
            text="",
        ),
    ]

    monkeypatch.setattr(optical, "_resolve_dual_view_restore_enabled", lambda: True)
    monkeypatch.setattr(optical, "flatten_illumination_crop", lambda crop, mode="restore": (crop, True))
    monkeypatch.setattr(
        optical,
        "measure_crop_contrast",
        lambda c: 40.0 if float(np.min(np.asarray(c))) > 100.0 else 180.0,
    )

    batch_calls: list[int] = []
    single_calls = 0

    orig_batch = eng._run_logits_batch
    orig_single = eng._run_teacher_with_enc

    def _spy_batch(tensors: list[np.ndarray], batch_size: int) -> list[np.ndarray]:
        batch_calls.append(len(tensors))
        return orig_batch(tensors, batch_size)

    def _spy_single(ten: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        nonlocal single_calls
        single_calls += 1
        return orig_single(ten)

    monkeypatch.setattr(eng, "_run_logits_batch", _spy_batch)
    monkeypatch.setattr(eng, "_run_teacher_with_enc", _spy_single)

    # 1) GPU + fp32 + dynamic_batch + no book adapter -> batched main pass + batched dual_view
    eng._has_gpu_ep = True
    eng.precision = "fp32"
    eng._book_adapter = None
    out = eng.recognize_lines(img_path, lines, detect_rubric=False, recognition_mode="quality")
    assert len(out) == 2
    assert single_calls == 0
    assert batch_calls == [2, 1]

    # 2) int8 fallback -> uses single-line path
    batch_calls.clear()
    single_calls = 0
    eng.precision = "int8"
    eng.recognize_lines(img_path, lines, detect_rubric=False, recognition_mode="quality")
    assert batch_calls == []
    assert single_calls >= 2

    # 3) active book_adapter fallback -> uses single-line path
    from types import SimpleNamespace

    batch_calls.clear()
    single_calls = 0
    eng.precision = "fp32"
    eng._book_adapter = SimpleNamespace(
        is_ready=False,
        blend_alpha=0.0,
        _dirty=False,
        _total_frames=0,
        min_total_frames=999,
        adapt_logits=lambda _e, lg: lg,
    )  # type: ignore[assignment]
    eng.recognize_lines(img_path, lines, detect_rubric=False, recognition_mode="quality")
    assert batch_calls == []
    assert single_calls >= 2
