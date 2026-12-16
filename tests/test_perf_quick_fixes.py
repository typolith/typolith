"""Unit tests for performance, batching, hardware device, and edge-padding fixes."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper
from PIL import Image, ImageDraw

from typolith.engines import optical, quantize, restore_onnx, style_onnx
from typolith.engines.layout_onnx import OnnxLayoutEngine
from typolith.engines.optical import (
    OnnxCtcOpticalEngine,
    OnnxModelMeta,
    clear_optical_session_cache,
)
from typolith.engines.restore_onnx import (
    clear_restore_session_cache,
    restore_image_neural,
)
from typolith.engines.style_onnx import (
    OnnxStyleEngine,
    _get_style_pool,
    clear_style_session_cache,
)
from typolith.ir.models import Page, TextLine, TextRegion
from typolith.storage.project import TypolithProject


def _build_restore_onnx(out_onnx: Path, *, dynamic_batch: bool = True) -> Path:
    scale_t = helper.make_tensor("scale_val", TensorProto.FLOAT, [1, 1, 1, 1], [1.0])
    bias_t = helper.make_tensor("bias_val", TensorProto.FLOAT, [1, 1, 1, 1], [0.15])
    zero_t = helper.make_tensor("clip_min", TensorProto.FLOAT, [], [0.0])
    one_t = helper.make_tensor("clip_max", TensorProto.FLOAT, [], [1.0])

    mul_node = helper.make_node("Mul", inputs=["image", "scale_val"], outputs=["scaled"])
    add_node = helper.make_node("Add", inputs=["scaled", "bias_val"], outputs=["shifted"])
    clip_node = helper.make_node("Clip", inputs=["shifted", "clip_min", "clip_max"], outputs=["restored"])

    batch_dim: Any = "batch" if dynamic_batch else 1
    graph = helper.make_graph(
        [mul_node, add_node, clip_node],
        "PerfRestore",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, [batch_dim, 3, "height", "width"])],
        [helper.make_tensor_value_info("restored", TensorProto.FLOAT, [batch_dim, 3, "height", "width"])],
        initializer=[scale_t, bias_t, zero_t, one_t],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    out_onnx.write_bytes(model.SerializeToString())
    return out_onnx


def _build_dummy_optical_stub(
    *,
    pad_mode: str = "edge_bg",
    providers: tuple[str, ...] = ("CPUExecutionProvider",),
    has_aux: bool = False,
) -> tuple[OnnxCtcOpticalEngine, list[np.ndarray]]:
    captured_inputs: list[np.ndarray] = []

    class _DummyInfo:
        def __init__(self, name: str, shape: list[Any]) -> None:
            self.name = name
            self.shape = shape

    class _DummySession:
        def get_inputs(self) -> list[Any]:
            return [_DummyInfo("input", ["batch", 1, 16, "width"])]

        def get_outputs(self) -> list[Any]:
            outs = [_DummyInfo("logits", ["batch", "t", 5])]
            if has_aux:
                outs.append(_DummyInfo("aux_style", ["batch", "t", 3]))
            return outs

        def run(self, output_names: list[str], feed: dict[str, Any], run_options: Any = None) -> list[np.ndarray]:
            arr = next(iter(feed.values()))
            captured_inputs.append(np.array(arr, copy=True))
            bs = int(arr.shape[0])
            res = [np.zeros((bs, 4, 5), dtype=np.float32)]
            if len(output_names) >= 2:
                res.append(np.zeros((bs, 4, 3), dtype=np.float32))
            return res

    eng = object.__new__(OnnxCtcOpticalEngine)
    eng.meta = OnnxModelMeta(
        model_id="stub",
        alphabet=["", "а", "б", "в", "г"],
        input_height=16,
        channels=1,
        pad_mode=pad_mode,  # type: ignore[arg-type]
        width_multiple=4,
    )
    eng.session = _DummySession()
    eng.input_name = "input"
    eng.output_name = "logits"
    eng.providers = list(providers)
    eng._has_gpu_ep = any(p in providers for p in ("CUDAExecutionProvider", "DmlExecutionProvider"))
    eng._dynamic_batch = True
    eng._batch_rejected = False
    eng._coreml_enabled = False
    eng._coreml_buckets = (32,)
    eng.has_aux_style_head = has_aux
    eng.has_enc_feat_output = False
    eng._book_adapter = None
    return eng, captured_inputs


def test_optical_edge_bg_right_padding_for_aux_and_coreml_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Dynamic batch with aux_style head copies the rightmost column when pad_mode='edge_bg'.
    eng, captured = _build_dummy_optical_stub(pad_mode="edge_bg", has_aux=True)
    t_long = np.zeros((1, 1, 16, 20), dtype=np.float32)
    t_short = np.zeros((1, 1, 16, 12), dtype=np.float32)
    t_short[:, :, :, -1] = 0.73

    outs = eng._run_outputs_batch([t_long, t_short], batch_size=4)
    assert len(outs) == 2
    assert len(captured) == 1
    batch_arr = captured[0]
    assert batch_arr.shape == (2, 1, 16, 20)
    # Row 1 is the shorter tensor (width=12), padded to 20 using edge_bg.
    assert np.allclose(batch_arr[1, :, :, 12:], 0.73)

    # 2. CoreML static bucket batch copies the rightmost column for active rows.
    eng_cm, cap_cm = _build_dummy_optical_stub(pad_mode="edge_bg", has_aux=False)
    cm_sess = eng_cm.session
    monkeypatch.setattr(
        eng_cm,
        "_get_coreml_bucket_session",
        lambda bw, batch_size=1: (cm_sess, 4, "input", "logits"),
    )
    res_cm = eng_cm._run_logits_batch_coreml([t_short], bucket_w=24, batch_size=2)
    assert len(res_cm) == 1
    assert np.allclose(cap_cm[0][0, :, :, 12:24], 0.73)

    # 3. CoreML static bucket batch with aux_style head also honors edge_bg.
    eng_cm_aux, cap_cm_aux = _build_dummy_optical_stub(pad_mode="edge_bg", has_aux=True)
    cm_aux_sess = eng_cm_aux.session
    monkeypatch.setattr(
        eng_cm_aux,
        "_get_coreml_bucket_session",
        lambda bw, batch_size=1: (cm_aux_sess, 4, "input", "logits"),
    )
    res_cm_aux = eng_cm_aux._run_outputs_batch_coreml([t_short], bucket_w=24, batch_size=2)
    assert len(res_cm_aux) == 1
    assert np.allclose(cap_cm_aux[0][0, :, :, 12:24], 0.73)


def test_cuda_auto_batch_size_and_hardware_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TYPOLITH_ONNX_BATCH_SIZE", raising=False)

    eng_cuda, _ = _build_dummy_optical_stub(providers=("CUDAExecutionProvider", "CPUExecutionProvider"))
    assert eng_cuda._resolve_batch_size() == 24
    assert eng_cuda._resolve_batch_size(True) == 24
    assert eng_cuda._resolve_batch_size(False) == 1

    eng_dml, _ = _build_dummy_optical_stub(providers=("DmlExecutionProvider", "CPUExecutionProvider"))
    assert eng_dml._resolve_batch_size() == 8

    eng_cuda.meta.preferred_batch_size = 12
    assert eng_cuda._resolve_batch_size(True) == 12
    monkeypatch.setenv("TYPOLITH_ONNX_BATCH_SIZE", "6")
    assert eng_cuda._resolve_batch_size(True) == 6

    monkeypatch.delenv("TYPOLITH_ONNX_BATCH_SIZE", raising=False)
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    hw = quantize.detect_hardware_profile()
    assert hw["accelerator"] == "cuda"
    assert hw["recommended_batch_size"] == 24


def test_restore_onnx_batched_tiles_matches_single_and_handles_static_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_restore_session_cache()
    dyn_onnx = _build_restore_onnx(tmp_path / "restore_dyn.onnx", dynamic_batch=True)

    # Build a smooth gradient image larger than 64x64 so multiple 64x64 tiles are produced.
    w, h = 150, 140
    gx = np.linspace(30, 190, w, dtype=np.uint8)[None, :]
    gy = np.linspace(20, 140, h, dtype=np.uint8)[:, None]
    rgb = np.stack(
        [
            np.broadcast_to(gx, (h, w)),
            np.broadcast_to(gy, (h, w)),
            np.full((h, w), 100, dtype=np.uint8),
        ],
        axis=2,
    )
    src_img = Image.fromarray(rgb, mode="RGB")

    monkeypatch.setenv("TYPOLITH_RESTORE_BATCH_SIZE", "1")
    out_single, ok1 = restore_image_neural(
        src_img, model_path=dyn_onnx, tile_size=64, overlap=16, power_mode="normal", device="cpu"
    )
    assert ok1 is True

    monkeypatch.setenv("TYPOLITH_RESTORE_BATCH_SIZE", "4")
    # Spy on session.run to confirm B > 1 batches are actually dispatched.
    sess = restore_onnx._get_restore_session(dyn_onnx, power_mode="normal", device="cpu")
    batch_sizes_seen: list[int] = []
    orig_run = sess.run

    def spy_run(output_names: Any, feed: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        arr = next(iter(feed.values()))
        batch_sizes_seen.append(int(arr.shape[0]))
        return orig_run(output_names, feed, *args, **kwargs)

    monkeypatch.setattr(sess, "run", spy_run)
    out_batched, ok2 = restore_image_neural(
        src_img, model_path=dyn_onnx, tile_size=64, overlap=16, power_mode="normal", device="cpu"
    )
    assert ok2 is True
    assert any(b > 1 for b in batch_sizes_seen)
    assert np.array_equal(np.asarray(out_single), np.asarray(out_batched))

    # Static B=1 session must fall back cleanly without errors.
    clear_restore_session_cache()
    stat_onnx = _build_restore_onnx(tmp_path / "restore_static.onnx", dynamic_batch=False)
    out_static, ok3 = restore_image_neural(
        src_img, model_path=stat_onnx, tile_size=64, overlap=16, power_mode="normal", device="cpu"
    )
    assert ok3 is True
    assert np.array_equal(np.asarray(out_single), np.asarray(out_static))


def test_layout_onnx_max_mode_unthrottled_and_device_cache_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typolith.engines import layout_onnx

    layout_onnx._SESSION_CACHE.clear()
    model = tmp_path / "layout.onnx"
    model.write_bytes(b"stub")

    monkeypatch.setattr(os, "cpu_count", lambda: 12)
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])

    calls: list[tuple[int, str]] = []

    class _DummyInfo:
        def __init__(self, name: str) -> None:
            self.name = name

    class _DummySess:
        def get_inputs(self) -> list[Any]:
            return [_DummyInfo("in")]

        def get_outputs(self) -> list[Any]:
            return [_DummyInfo("o0"), _DummyInfo("o1"), _DummyInfo("o2")]

    def fake_session(path: str, sess_options: Any = None, providers: Any = None) -> Any:
        calls.append((int(sess_options.intra_op_num_threads), str(providers)))
        return _DummySess()

    monkeypatch.setattr(ort, "InferenceSession", fake_session)

    OnnxLayoutEngine(model_path=model, power_mode="normal", device="auto")
    OnnxLayoutEngine(model_path=model, power_mode="max", device="auto")
    OnnxLayoutEngine(model_path=model, power_mode="max", device="cpu")
    # Re-calling same key hits cache.
    OnnxLayoutEngine(model_path=model, power_mode="max", device="cpu")

    assert len(calls) == 3
    assert calls[0][0] == 4  # normal caps at <= 4
    assert calls[1][0] == 12  # max unlocks full CPU cores
    assert calls[2][0] == 12  # separate device cache entry


def test_style_onnx_device_cuda_batch_and_shared_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_style_session_cache()
    monkeypatch.delenv("TYPOLITH_ONNX_BATCH_SIZE", raising=False)
    style_onnx._STYLE_POOLS.clear()

    model = tmp_path / "style.onnx"
    model.write_bytes(b"stub")
    meta_file = tmp_path / "style.meta.json"
    meta_file.write_text(json.dumps({"model_id": "s"}), encoding="utf-8")

    created_specs: list[Any] = []

    class _DummyInfo:
        def __init__(self, name: str, shape: list[Any]) -> None:
            self.name = name
            self.shape = shape

    class _DummyStyleSess:
        def get_inputs(self) -> list[Any]:
            return [_DummyInfo("strip", ["batch", 3, 48, "width"])]

        def get_outputs(self) -> list[Any]:
            return [_DummyInfo("style_logits", ["batch", 5, 4]), _DummyInfo("script_logits", ["batch", 5, 4])]

        def get_providers(self) -> list[str]:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

    monkeypatch.setattr(
        ort,
        "get_available_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    monkeypatch.setattr(
        ort,
        "InferenceSession",
        lambda path, sess_options=None, providers=None: (created_specs.append(providers), _DummyStyleSess())[1],
    )

    eng = OnnxStyleEngine(model_path=model, device="cuda:1", allow_missing=False)
    assert eng.requested_device == "cuda:1"
    assert eng._resolve_batch_size() == 24
    assert created_specs == [
        [
            (
                "CUDAExecutionProvider",
                {
                    "cudnn_conv_algo_search": "HEURISTIC",
                    "arena_extend_strategy": "kSameAsRequested",
                    "device_id": 1,
                },
            ),
            "CPUExecutionProvider",
        ]
    ]

    # CPU device creates separate cache entry.
    OnnxStyleEngine(model_path=model, device="cpu", allow_missing=False)
    assert len(created_specs) == 2

    # Shared pool helper returns identical instance for the same worker count.
    assert _get_style_pool(3) is _get_style_pool(3)


def test_state_db_verified_prior_skip_and_neighbor_crop_gpu_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = TypolithProject.create_project(tmp_path / "proj", name="Perf Test")
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    for idx in range(3):
        p = img_dir / f"{idx + 1:03d}.png"
        im = Image.new("RGB", (240, 120), (240, 235, 225))
        draw = ImageDraw.Draw(im)
        draw.rectangle([20, 20 + idx * 5, 200, 40 + idx * 5], fill=(20, 20, 20))
        im.save(p)
        proj.import_source(p)

    p1_id, p2_id, p3_id = proj.manifest.pages
    # Persist snapshots for all pages in SQLite (as happens after layout/OCR or save).
    for pid in (p2_id, p3_id):
        proj.save_page(proj.get_page(pid))
    # Mark page 1 as verified with a stable word, leave pages 2 and 3 unverified.
    pg1 = proj.get_page(p1_id)
    pg1.regions = [
        TextRegion(
            id="r1",
            reading_order=0,
            polygon=[(10, 10), (220, 10), (220, 90), (10, 90)],
            lines=[
                TextLine(
                    id=f"{p1_id}_l1",
                    reading_order=0,
                    baseline=[(15, 40), (210, 40)],
                    polygon=[(15, 15), (210, 15), (210, 45), (15, 45)],
                    text="словесица",
                    status="verified",
                    conf=1.0,
                )
            ],
        )
    ]
    proj.save_page(pg1)

    snap_count, verified_pids = proj.state_db.list_verified_snapshot_page_ids()
    assert snap_count == 3
    assert verified_pids == [p1_id]

    # Spy get_page to ensure unverified pages in manifest are not loaded during DocumentLexiconPrior warmup.
    orig_get_page = proj.get_page
    loaded_before_process: list[str] = []

    class _StubLayout:
        name = "stub-layout"

        def segment_page(self, image_path: Path, page_id: str, **kwargs: Any) -> list[TextRegion]:
            return [
                TextRegion(
                    id="r1",
                    reading_order=0,
                    polygon=[(10, 10), (220, 10), (220, 90), (10, 90)],
                    lines=[
                        TextLine(
                            id=f"{page_id}_l1",
                            reading_order=0,
                            baseline=[(15, 40), (210, 40)],
                            polygon=[(15, 15), (210, 15), (210, 45), (15, 45)],
                            text="",
                        )
                    ],
                )
            ]

    seen_doc_priors: list[int] = []
    neighbor_calls: list[set[str]] = []

    class _GpuNeighborStub:
        name = "onnx-ctc"
        _has_gpu_ep = True
        _dynamic_batch = True
        has_aux_style_head = False
        char_lm = None
        meta = OnnxModelMeta(
            model_id="early-cyrillic-test",
            alphabet=["", "а", "б", "в"],
            input_height=16,
            channels=3,
            crop_mode="neighbor_aware_v2",
        )

        def _uses_neighbor_aware_crop(self) -> bool:
            return True

        def _has_active_book_adapter(self) -> bool:
            return False

        def _resolve_batch_size(self) -> int:
            return 24

        def _run_logits_batch(self, tensors: list[np.ndarray], batch_size: int) -> list[np.ndarray]:
            return [np.zeros((1, 4, 4), dtype=np.float32) for _ in tensors]

        def _decode_logits_to_line(
            self,
            line: TextLine,
            logits: np.ndarray,
            *,
            doc_prior: Any = None,
            **kwargs: Any,
        ) -> TextLine:
            if doc_prior is not None:
                seen_doc_priors.append(doc_prior.count("словесица"))
            cp = line.model_copy(deep=True)
            cp.text = "абв"
            cp.conf = 0.99
            cp.status = "ok"
            return cp

        def recognize_lines(self, *args: Any, **kwargs: Any) -> list[TextLine]:
            raise AssertionError("recognize_lines should be bypassed by cross-page GPU batching")

    def spy_get_page(pid: str) -> Page:
        loaded_before_process.append(pid)
        return orig_get_page(pid)

    monkeypatch.setattr(proj, "get_page", spy_get_page)
    monkeypatch.setattr("typolith.engines.layout.get_layout_engine", lambda backend="auto": _StubLayout())
    monkeypatch.setattr("typolith.engines.optical.load_optical_engine", lambda **kw: _GpuNeighborStub())

    from typolith.engines import optical as opt_mod

    orig_neighbor = opt_mod.build_neighbor_aware_crops

    def spy_neighbor(rgb_img: Image.Image, lines: list[TextLine], only_line_ids: set[str] | None = None) -> dict[str, Image.Image]:
        neighbor_calls.append(set(only_line_ids or set()))
        return orig_neighbor(rgb_img, lines, only_line_ids=only_line_ids)

    monkeypatch.setattr(opt_mod, "build_neighbor_aware_crops", spy_neighbor)

    model_stub = tmp_path / "m.onnx"
    model_stub.write_bytes(b"stub")
    proj.segment_and_recognize_pages([p2_id, p3_id], model_path=model_stub, use_book_lm=False)

    # Prior warmup loads ONLY p1_id (first call), skipping unverified p2_id/p3_id before loading target pages.
    assert loaded_before_process[:3] == [p1_id, p2_id, p3_id]
    assert loaded_before_process.count(p1_id) == 1
    assert seen_doc_priors == [2, 2]
    assert neighbor_calls == [{f"{p2_id}_l1"}, {f"{p3_id}_l1"}]
