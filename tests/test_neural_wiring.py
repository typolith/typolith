"""Integration tests for opt-in ONNX restoration and style detection wiring."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import onnx
import pytest
from fastapi.testclient import TestClient
from lxml import etree
from onnx import TensorProto, helper
from PIL import Image, ImageDraw

from typolith.api.app import create_app
from typolith.engines.preprocess import DEFAULT_RESTORE_MODE, restore_line_crop
from typolith.engines.restore_onnx import clear_restore_session_cache, resolve_default_restore_model_path
from typolith.engines.style_onnx import (
    SCRIPT_CLASSES,
    STYLE_CLASSES,
    OnnxStyleEngine,
    clear_style_session_cache,
    resolve_default_style_model_path,
)
from typolith.exporters import export_project
from typolith.exporters.tei import TEI_NS
from typolith.ir.models import ColorSpan, Page, TextLine, TextRegion
from typolith.proofread.structure import detect_page_styles
from typolith.storage.pagexml import read_page_xml
from typolith.storage.project import TypolithProject


def _build_synthetic_restore_onnx(out_onnx: Path, *, scale: float = 1.0, bias: float = 0.25) -> Path:
    """Create a minimal valid ONNX graph: Clip(image * scale + bias, 0, 1)."""
    scale_t = helper.make_tensor("scale_val", TensorProto.FLOAT, [1, 1, 1, 1], [float(scale)])
    bias_t = helper.make_tensor("bias_val", TensorProto.FLOAT, [1, 1, 1, 1], [float(bias)])
    zero_t = helper.make_tensor("clip_min", TensorProto.FLOAT, [], [0.0])
    one_t = helper.make_tensor("clip_max", TensorProto.FLOAT, [], [1.0])

    mul_node = helper.make_node("Mul", inputs=["image", "scale_val"], outputs=["scaled"])
    add_node = helper.make_node("Add", inputs=["scaled", "bias_val"], outputs=["shifted"])
    clip_node = helper.make_node("Clip", inputs=["shifted", "clip_min", "clip_max"], outputs=["restored"])

    graph = helper.make_graph(
        [mul_node, add_node, clip_node],
        "SyntheticRestoreNet",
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


def _build_synthetic_style_onnx(
    out_onnx: Path,
    style_logits: np.ndarray,
    script_logits: np.ndarray,
) -> Path:
    """Create a valid ONNX graph accepting (1, 3, 48, W) and outputting (1, 5, T) logits."""
    t_steps = int(style_logits.shape[2])
    zero_const = helper.make_tensor("zero_scalar", TensorProto.FLOAT, [], [0.0])
    st_const = helper.make_tensor(
        "fixed_style_logits",
        TensorProto.FLOAT,
        list(style_logits.shape),
        style_logits.flatten().tolist(),
    )
    sc_const = helper.make_tensor(
        "fixed_script_logits",
        TensorProto.FLOAT,
        list(script_logits.shape),
        script_logits.flatten().tolist(),
    )

    graph = helper.make_graph(
        [
            helper.make_node("ReduceMean", inputs=["strip"], outputs=["mean_val"], axes=[1, 2, 3], keepdims=0),
            helper.make_node("Mul", inputs=["mean_val", "zero_scalar"], outputs=["masked"]),
            helper.make_node("Add", inputs=["fixed_style_logits", "masked"], outputs=["style_logits"]),
            helper.make_node("Add", inputs=["fixed_script_logits", "masked"], outputs=["script_logits"]),
        ],
        "SyntheticStyleNet",
        [helper.make_tensor_value_info("strip", TensorProto.FLOAT, [1, 3, 48, "width"])],
        [
            helper.make_tensor_value_info("style_logits", TensorProto.FLOAT, [1, 5, t_steps]),
            helper.make_tensor_value_info("script_logits", TensorProto.FLOAT, [1, 5, t_steps]),
        ],
        initializer=[zero_const, st_const, sc_const],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    out_onnx.write_bytes(model.SerializeToString())
    out_onnx.with_suffix(".meta.json").write_text(
        json.dumps(
            {
                "model_id": "typolith-style-v1-test",
                "arch": "style_strip_net_v1",
                "format": "onnx",
                "input_height": 48,
                "width_multiple": 8,
                "out_stride": 4,
                "style_classes": list(STYLE_CLASSES),
                "script_classes": list(SCRIPT_CLASSES),
            }
        ),
        encoding="utf-8",
    )
    return out_onnx


def _build_synthetic_ocr_onnx(out_onnx: Path, alphabet: list[str], seq: list[int]) -> Path:
    t_steps = len(seq)
    num_classes = len(alphabet)
    logits = np.full((1, t_steps, num_classes), -2.0, dtype=np.float32)
    for t_idx, cls_idx in enumerate(seq):
        logits[0, t_idx, cls_idx] = 8.0

    zero_const = helper.make_tensor("zero_scalar", TensorProto.FLOAT, [], [0.0])
    logits_const = helper.make_tensor("fixed_logits", TensorProto.FLOAT, list(logits.shape), logits.flatten().tolist())
    graph = helper.make_graph(
        [
            helper.make_node("ReduceMean", inputs=["input"], outputs=["mean_val"], axes=[1, 2, 3], keepdims=0),
            helper.make_node("Mul", inputs=["mean_val", "zero_scalar"], outputs=["masked"]),
            helper.make_node("Add", inputs=["fixed_logits", "masked"], outputs=["logits"]),
        ],
        "SyntheticOCR",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 48, "width"])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, t_steps, num_classes])],
        initializer=[zero_const, logits_const],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    out_onnx.write_bytes(model.SerializeToString())
    out_onnx.with_name(f"{out_onnx.stem}.typolith-model.json").write_text(
        json.dumps(
            {
                "model_id": out_onnx.stem,
                "alphabet": alphabet,
                "blank_index": 0,
                "input_height": 48,
                "channels": 1,
                "mean": 0.5,
                "std": 0.5,
                "input_layout": "NCHW",
                "normalize_unicode": "NFC",
                "max_width": 2048,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return out_onnx


def _create_style_project(tmp_path: Path, name: str = "StyleProj") -> TypolithProject:
    proj = TypolithProject.create_project(tmp_path / name, name=name, script_profile="pre-1918")
    img_path = proj.pages_dir / "p0001.png"
    im = Image.new("RGB", (460, 140), (244, 238, 224))
    dr = ImageDraw.Draw(im)
    for x in range(24, 390, 10):
        dr.rectangle((x, 26, x + 4, 52), fill=(25, 25, 25))
    im.save(img_path)

    page = Page(
        id="p0001",
        index=0,
        image_filename="p0001.png",
        width=460,
        height=140,
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                lines=[
                    TextLine(
                        id="l1",
                        reading_order=0,
                        polygon=[(20, 20), (410, 20), (410, 60), (20, 60)],
                        baseline=[(20, 52), (410, 52)],
                        text="Слово λόγος и прим.1",
                    )
                ],
            )
        ],
        status="ocr",
    )
    proj.manifest.pages.append("p0001")
    proj._write_manifest(proj.manifest)
    proj.save_page(page)
    return proj


def test_restore_line_crop_neural_fallback_and_onnx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_restore_session_cache()
    assert DEFAULT_RESTORE_MODE == "off"

    arr = np.full((56, 180, 3), 236, dtype=np.uint8)
    arr[10:42, 20:90] = 196
    arr[14:36, 105:155] = (20, 20, 20)
    crop = Image.fromarray(arr, mode="RGB")

    # Classic modes preserve exact existing flags dict shape
    off_img, off_flags = restore_line_crop(crop, mode="off")
    assert off_flags == {"illumination": False, "bleedthrough": False}
    assert np.array_equal(np.asarray(off_img), arr)

    # Missing model -> graceful fallback to classic restore with neural=False
    monkeypatch.setenv("TYPOLITH_RESTORE_MODEL", str(tmp_path / "missing_restore.onnx"))
    monkeypatch.chdir(tmp_path)
    fb_img, fb_flags = restore_line_crop(crop, mode="neural")
    assert fb_flags["neural"] is False
    assert set(fb_flags.keys()) == {"illumination", "bleedthrough", "neural"}
    expected_restore_img, expected_restore_flags = restore_line_crop(crop, mode="restore")
    assert fb_flags["illumination"] == expected_restore_flags["illumination"]
    assert fb_flags["bleedthrough"] == expected_restore_flags["bleedthrough"]
    assert np.array_equal(np.asarray(fb_img), np.asarray(expected_restore_img))

    # Present synthetic ONNX model -> neural=True and applies ONNX output
    dark_arr = np.full((48, 120, 3), 100, dtype=np.uint8)
    dark_crop = Image.fromarray(dark_arr, mode="RGB")
    restore_onnx = _build_synthetic_restore_onnx(
        tmp_path / "typolith_restore_v1.onnx", scale=1.0, bias=0.25
    )
    monkeypatch.setenv("TYPOLITH_RESTORE_MODEL", str(restore_onnx))
    out_img, out_flags = restore_line_crop(dark_crop, mode="neural")
    assert out_flags == {"illumination": True, "bleedthrough": True, "neural": True}
    out_np = np.asarray(out_img, dtype=np.uint8)
    assert abs(int(out_np[0, 0, 0]) - 164) <= 2


def test_detect_page_styles_neural_auto_fallback_and_dedup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_style_session_cache()
    proj = _create_style_project(tmp_path, "StyleTest")

    # Without model: auto (None), False, and True all fall back cleanly to heuristic
    monkeypatch.setenv("TYPOLITH_STYLE_MODEL", str(tmp_path / "absent_style.onnx"))
    monkeypatch.chdir(tmp_path)
    for opt in (None, False, True):
        res = detect_page_styles(proj, "p0001", analyze_visual=True, apply=False, use_neural=opt)
        assert res["style_engine"] == "heuristic"
        assert res["by_kind"]["greek"] >= 1

    # With synthetic style ONNX model emitting rubric, superscript, and greek overlapping text script
    t_steps = 20
    st = np.full((1, 5, t_steps), -6.0, dtype=np.float32)
    st[0, 3, 0:5] = 5.0    # rubric on start
    st[0, 4, 17:20] = 5.0  # superscript on end

    sc = np.full((1, 5, t_steps), -4.0, dtype=np.float32)
    sc[0, 2, :] = 4.0      # ru default
    sc[0, 3, 6:11] = 5.0   # el -> greek

    style_onnx = _build_synthetic_style_onnx(tmp_path / "typolith_style_v1.onnx", st, sc)
    monkeypatch.setenv("TYPOLITH_STYLE_MODEL", str(style_onnx))

    # use_neural=False forces heuristics even when model is present
    res_forced_heur = detect_page_styles(proj, "p0001", analyze_visual=True, apply=False, use_neural=False)
    assert res_forced_heur["style_engine"] == "heuristic"
    assert "superscript" not in res_forced_heur["by_kind"]

    # use_neural=None (auto) picks ONNX, merges with textual greek without duplicate (line_id, offset, length, kind)
    res_auto = detect_page_styles(proj, "p0001", analyze_visual=True, apply=True, use_neural=None)
    assert res_auto["style_engine"] == "onnx"
    assert res_auto["by_kind"]["rubric"] >= 1
    assert res_auto["by_kind"]["superscript"] >= 1
    assert res_auto["by_kind"]["greek"] >= 1

    keys = [
        (s["line_id"], s["offset"], s["length"], s["kind"])
        for s in res_auto["suggestions"]
    ]
    assert len(keys) == len(set(keys))

    # Applied ColorSpans include expected rubric & superscript colors and survive PAGE XML + exporters
    saved = proj.get_page("p0001")
    styles = saved.regions[0].lines[0].styles
    rubric_spans = [sp for sp in styles if sp.kind == "rubric"]
    super_spans = [sp for sp in styles if sp.kind == "superscript"]
    assert rubric_spans and rubric_spans[0].color == "#A82424"
    assert super_spans and super_spans[0].color == "#5B4B8A"

    reloaded = read_page_xml(proj.page_xml_dir / "p0001.xml", page_id="p0001")
    assert any(sp.kind == "superscript" for sp in reloaded.regions[0].lines[0].styles)

    # Mark line verified so exporters include it and verify TEI / DOCX / HTML Reader work with superscript
    proj.update_line("p0001", "l1", status="verified")
    tei_out = tmp_path / "out.tei.xml"
    export_project(proj, "tei", tei_out)
    tei_root = etree.fromstring(tei_out.read_bytes())
    rends = [el.attrib.get("rend", "") for el in tei_root.xpath(".//t:hi", namespaces={"t": TEI_NS})]
    assert any("superscript" in r for r in rends)

    docx_out = tmp_path / "out.docx"
    export_project(proj, "docx", docx_out)
    assert docx_out.is_file()

    reader_zip = tmp_path / "reader.zip"
    export_project(proj, "html-reader", reader_zip)
    with zipfile.ZipFile(reader_zip) as zf:
        assert ".sp-superscript" in zf.read("index.html").decode("utf-8")


def test_api_engines_detect_styles_and_recognize_neural(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_restore_session_cache()
    clear_style_session_cache()

    proj = _create_style_project(tmp_path, "ApiProj")
    shared_models = tmp_path / "shared_models"
    shared_models.mkdir(parents=True, exist_ok=True)
    ocr_onnx = _build_synthetic_ocr_onnx(shared_models / "demo_ocr.onnx", ["", "А", "Б"], [1, 2])

    monkeypatch.setenv("TYPOLITH_RESTORE_MODEL", str(tmp_path / "no_res.onnx"))
    monkeypatch.setenv("TYPOLITH_STYLE_MODEL", str(tmp_path / "no_sty.onnx"))
    monkeypatch.chdir(tmp_path)

    client = TestClient(create_app(project_dir=proj.root, shared_models_dir=shared_models))

    # 1. /api/engines reports False when models absent
    eng_off = client.get("/api/engines")
    assert eng_off.status_code == 200
    body_off = eng_off.json()
    assert body_off["restore_model_available"] is False
    assert body_off["style_model_available"] is False

    # 2. /api/pages/{page_id}/detect-styles falls back to heuristic cleanly when model absent
    ds_fallback = client.post(
        "/api/pages/p0001/detect-styles",
        json={"analyze_visual": True, "apply": False, "use_neural": True},
    )
    assert ds_fallback.status_code == 200
    assert ds_fallback.json()["style_engine"] == "heuristic"

    # 3. Put synthetic restore & style models in shared_models and wire env
    res_onnx = _build_synthetic_restore_onnx(shared_models / "typolith_restore_v1.onnx")
    st = np.full((1, 5, 16), -6.0, dtype=np.float32)
    st[0, 4, 12:16] = 5.0  # superscript
    sc = np.full((1, 5, 16), -4.0, dtype=np.float32)
    sc[0, 2, :] = 4.0
    sty_onnx = _build_synthetic_style_onnx(shared_models / "typolith_style_v1.onnx", st, sc)

    monkeypatch.setenv("TYPOLITH_RESTORE_MODEL", str(res_onnx))
    monkeypatch.setenv("TYPOLITH_STYLE_MODEL", str(sty_onnx))

    eng_on = client.get("/api/engines")
    assert eng_on.status_code == 200
    body_on = eng_on.json()
    assert body_on["restore_model_available"] is True
    assert body_on["style_model_available"] is True
    # Auxiliary restore/style models should not appear as optical OCR models in local_models
    assert str(ocr_onnx.resolve()) in body_on["local_models"]
    assert all("typolith_restore_" not in p and "typolith_style_" not in p for p in body_on["local_models"])

    # 4. /api/pages/{page_id}/detect-styles uses ONNX when available and respects use_neural=False
    ds_onnx = client.post(
        "/api/pages/p0001/detect-styles",
        json={"analyze_visual": True, "apply": True},
    )
    assert ds_onnx.status_code == 200
    ds_data = ds_onnx.json()
    assert ds_data["style_engine"] == "onnx"
    assert ds_data["by_kind"]["superscript"] >= 1
    assert ds_data["applied"] >= 1

    ds_heur = client.post(
        "/api/pages/p0001/detect-styles",
        json={"analyze_visual": True, "apply": False, "use_neural": False},
    )
    assert ds_heur.status_code == 200
    assert ds_heur.json()["style_engine"] == "heuristic"

    # 5. /api/pages/{page_id}/recognize accepts restore_scan="neural"
    rec_resp = client.post(
        "/api/pages/p0001/recognize",
        json={"model_path": str(ocr_onnx), "backend": "onnx", "restore_scan": "neural"},
    )
    assert rec_resp.status_code == 200
    assert rec_resp.json()["page"]["regions"][0]["lines"][0]["text"] == "АБ"


def test_bundled_restore_model_available_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_restore_session_cache()
    monkeypatch.delenv("TYPOLITH_RESTORE_MODEL", raising=False)
    monkeypatch.chdir(tmp_path)

    resolved = resolve_default_restore_model_path()
    assert resolved is not None and resolved.is_file()
    assert resolved.name == "typolith_restore_v2.onnx"

    bundled = Path(__file__).resolve().parents[1] / "src" / "typolith" / "assets" / "models" / "typolith_restore_v2.onnx"
    assert bundled.is_file()

    proj = _create_style_project(tmp_path, "BundledRestoreProj")
    shared_models = tmp_path / "shared_models"
    shared_models.mkdir(parents=True, exist_ok=True)
    client = TestClient(create_app(project_dir=proj.root, shared_models_dir=shared_models))
    resp = client.get("/api/engines")
    assert resp.status_code == 200
    assert resp.json()["restore_model_available"] is True


def test_bundled_style_model_available_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_style_session_cache()
    monkeypatch.delenv("TYPOLITH_STYLE_MODEL", raising=False)
    monkeypatch.chdir(tmp_path)

    resolved = resolve_default_style_model_path()
    assert resolved is not None and resolved.is_file()
    assert resolved.name == "typolith_style_v2.onnx"

    bundled = Path(__file__).resolve().parents[1] / "src" / "typolith" / "assets" / "models" / "typolith_style_v2.onnx"
    assert bundled.is_file()

    proj = _create_style_project(tmp_path, "BundledStyleProj")
    shared_models = tmp_path / "shared_models"
    shared_models.mkdir(parents=True, exist_ok=True)
    client = TestClient(create_app(project_dir=proj.root, shared_models_dir=shared_models))
    resp = client.get("/api/engines")
    assert resp.status_code == 200
    body = resp.json()
    assert body["style_model_available"] is True
    assert all("typolith_style_" not in p for p in body["local_models"])


def test_style_decoder_rejects_baseline_superscript_and_midword_cs(tmp_path: Path) -> None:
    clear_style_session_cache()
    t_steps = 40
    st = np.full((1, 5, t_steps), -6.0, dtype=np.float32)
    st[0, 4, 2:5] = 5.0    # interior "пад" inside "Западной" -> rejected
    st[0, 4, 7:8] = 5.0    # baseline edge "й" in "Западной" -> rejected by elevation check
    st[0, 4, 38:40] = 5.0  # trailing footnote digit "1" -> kept by text cue

    sc = np.full((1, 5, t_steps), -4.0, dtype=np.float32)
    sc[0, 2, :] = 4.0      # ru default
    sc[0, 1, 14:20] = 9.0  # mid-word cross-space blip across "складзе акадэмікаў" -> rejected
    sc[0, 1, 28:38] = 9.0  # full CS token "Благодать" -> kept

    style_onnx = _build_synthetic_style_onnx(tmp_path / "typolith_style_v2.onnx", st, sc)
    engine = OnnxStyleEngine(model_path=style_onnx, allow_missing=False)

    crop = Image.new("RGB", (320, 48), (244, 238, 224))
    dr = ImageDraw.Draw(crop)
    # Full baseline dark ink bars across the entire crop so baseline letters are never elevated
    for x in range(8, 312, 8):
        dr.rectangle((x, 18, x + 4, 40), fill=(25, 25, 25))

    line = TextLine(
        id="l_guard",
        reading_order=0,
        text="Западной складзе акадэмікаў Бл҃года́ть 1",
    )
    preds = engine.predict_line(line, crop, script_profile="pre-1918")
    super_snips = [p["snippet"] for p in preds if p["kind"] == "superscript"]
    cs_snips = [p["snippet"] for p in preds if p["kind"] == "cs"]

    assert super_snips == ["1"]
    assert cs_snips == ["Бл҃года́ть"]
    preds_bel = engine.predict_line(line, crop, script_profile="belarusian-hist")
    assert [p for p in preds_bel if p["kind"] == "cs"] == []
