"""Tests for standalone neural document restoration ONNX engine."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper
from PIL import Image

from typolith.engines.restore_onnx import (
    MODEL_FILENAME,
    MODEL_FILENAMES,
    clear_restore_session_cache,
    resolve_default_restore_model_path,
    restore_image_neural,
)


def _build_dummy_restore_onnx(out_onnx: Path, *, scale: float = 1.0, bias: float = 0.0) -> Path:
    """Create a tiny dynamic-H/W ONNX graph: Clip(image * scale + bias, 0, 1)."""
    scale_t = helper.make_tensor("scale_val", TensorProto.FLOAT, [1, 1, 1, 1], [float(scale)])
    bias_t = helper.make_tensor("bias_val", TensorProto.FLOAT, [1, 1, 1, 1], [float(bias)])
    zero_t = helper.make_tensor("clip_min", TensorProto.FLOAT, [], [0.0])
    one_t = helper.make_tensor("clip_max", TensorProto.FLOAT, [], [1.0])

    mul_node = helper.make_node("Mul", inputs=["image", "scale_val"], outputs=["scaled"])
    add_node = helper.make_node("Add", inputs=["scaled", "bias_val"], outputs=["shifted"])
    clip_node = helper.make_node("Clip", inputs=["shifted", "clip_min", "clip_max"], outputs=["restored"])

    graph = helper.make_graph(
        [mul_node, add_node, clip_node],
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


def test_resolve_default_restore_model_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    explicit = _build_dummy_restore_onnx(tmp_path / "explicit.onnx")
    assert resolve_default_restore_model_path(explicit) == explicit
    assert resolve_default_restore_model_path(tmp_path / "missing.onnx") is None

    monkeypatch.setenv("TYPOLITH_RESTORE_MODEL", str(explicit))
    assert resolve_default_restore_model_path() == explicit

    monkeypatch.delenv("TYPOLITH_RESTORE_MODEL", raising=False)
    cwd_models = tmp_path / "cwd" / "models"
    cwd_model = _build_dummy_restore_onnx(cwd_models / MODEL_FILENAMES[0])
    monkeypatch.chdir(tmp_path / "cwd")
    assert resolve_default_restore_model_path() == cwd_model


def test_restore_image_neural_missing_model_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clear_restore_session_cache()
    img = Image.new("RGB", (64, 48), (180, 170, 160))

    monkeypatch.setenv("TYPOLITH_RESTORE_MODEL", str(tmp_path / "absent.onnx"))
    monkeypatch.chdir(tmp_path)
    out_missing_explicit, ok1 = restore_image_neural(img, model_path=tmp_path / "does_not_exist.onnx")
    assert ok1 is False
    assert out_missing_explicit is img

    out_missing_default, ok2 = restore_image_neural(img)
    assert ok2 is False
    assert out_missing_default is img


def test_restore_image_neural_direct_padded_crop_and_modes(tmp_path: Path) -> None:
    clear_restore_session_cache()
    # +0.2 brightness lift clamped to [0, 1] (~ +51 uint8)
    onnx_path = _build_dummy_restore_onnx(tmp_path / "lift.onnx", scale=1.0, bias=0.2)

    # Non-multiple-of-8 dimensions (123 x 77)
    arr = np.full((77, 123, 3), 100, dtype=np.uint8)
    arr[10:20, 20:40] = (169, 38, 38)
    src_rgb = Image.fromarray(arr, mode="RGB")

    out_rgb, ok = restore_image_neural(src_rgb, model_path=onnx_path, tile_size=512, overlap=48, power_mode="auto")
    assert ok is True
    assert out_rgb.size == (123, 77)
    assert out_rgb.mode == "RGB"
    out_arr = np.asarray(out_rgb, dtype=np.uint8)
    assert abs(int(out_arr[0, 0, 0]) - 151) <= 1
    assert abs(int(out_arr[15, 25, 0]) - 220) <= 1

    # Grayscale L mode preservation
    src_l = src_rgb.convert("L")
    out_l, ok_l = restore_image_neural(src_l, model_path=onnx_path, power_mode="quiet")
    assert ok_l is True
    assert out_l.mode == "L"
    assert out_l.size == (123, 77)

    # RGBA mode alpha preservation
    src_rgba = src_rgb.convert("RGBA")
    src_rgba.putalpha(Image.new("L", (123, 77), 128))
    out_rgba, ok_rgba = restore_image_neural(src_rgba, model_path=onnx_path, power_mode="normal")
    assert ok_rgba is True
    assert out_rgba.mode == "RGBA"
    assert np.all(np.asarray(out_rgba.getchannel("A")) == 128)


def test_restore_image_neural_tiled_overlap_blend_large_page(tmp_path: Path) -> None:
    clear_restore_session_cache()
    # Identity ONNX model: tiled overlap blend must reconstruct arbitrary gradients cleanly without seams
    onnx_path = _build_dummy_restore_onnx(tmp_path / "identity.onnx", scale=1.0, bias=0.0)

    h, w = 620, 680
    yy, xx = np.mgrid[0:h, 0:w]
    grad = np.stack(
        [
            ((xx * 255) // max(1, w - 1)).astype(np.uint8),
            ((yy * 255) // max(1, h - 1)).astype(np.uint8),
            (((xx + yy) * 127) // max(1, w + h - 2)).astype(np.uint8),
        ],
        axis=2,
    )
    src = Image.fromarray(grad, mode="RGB")

    out, ok = restore_image_neural(src, model_path=onnx_path, tile_size=256, overlap=32, power_mode="max")
    assert ok is True
    assert out.size == (w, h)
    out_np = np.asarray(out, dtype=np.int16)
    max_err = int(np.max(np.abs(out_np - grad.astype(np.int16))))
    assert max_err <= 1, f"Tile seam/reconstruction error too large: max_err={max_err}"


def test_restore_image_neural_invalid_power_mode(tmp_path: Path) -> None:
    onnx_path = _build_dummy_restore_onnx(tmp_path / "id.onnx")
    img = Image.new("RGB", (32, 32), (200, 200, 200))
    with pytest.raises(ValueError, match="Unknown power_mode"):
        restore_image_neural(img, model_path=onnx_path, power_mode="turbo")  # type: ignore[arg-type]


def test_resolve_default_restore_model_prefers_v2_over_v1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TYPOLITH_RESTORE_MODEL", raising=False)
    cwd_models = tmp_path / "cwd_v2" / "models"
    v1 = _build_dummy_restore_onnx(cwd_models / MODEL_FILENAME)
    v2 = _build_dummy_restore_onnx(cwd_models / "typolith_restore_v2.onnx")
    monkeypatch.chdir(tmp_path / "cwd_v2")
    resolved = resolve_default_restore_model_path()
    assert resolved == v2
    assert resolved != v1
