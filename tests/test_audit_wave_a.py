"""Tests for Wave A audit fixes: CUDA/OOM tuning, quality aux styles, XML fast-path, and dictionary edge cases."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper
from PIL import Image

from typolith.engines.layout_onnx import _SESSION_CACHE, clear_layout_session_cache
from typolith.engines.memory_budget import make_ort_run_options
from typolith.engines.optical import OnnxCtcOpticalEngine
from typolith.engines.quantize import build_ort_provider_specs
from typolith.ir.models import ColorSpan, Page, TextLine, TextRegion
from typolith.proofread.dictionary import parse_dictionary_entries
from typolith.proofread.dictionary_engine import (
    detect_apparatus_line_ids,
    detect_dictionary_headwords_advanced,
    segment_alphabet_blocks,
)
from typolith.proofread.dictionary_overrides import (
    load_dictionary_overrides,
    update_dictionary_overrides,
)
from typolith.proofread.structure import _collation_plain_text, alphabet_sort_key
from typolith.storage import pagexml as pagexml_mod
from typolith.storage.project import TypolithProject


def _build_dummy_optical_model(path: Path, *, with_enc_and_style: bool = False) -> Path:
    rng = np.random.default_rng(11)
    w_c = rng.normal(0.0, 0.2, (8, 3, 3, 3)).astype(np.float32)
    w_mm = rng.normal(0.0, 0.2, (8, 6)).astype(np.float32)
    w_st = rng.normal(0.0, 0.2, (8, 4)).astype(np.float32)
    nodes = [
        helper.make_node("Conv", ["x", "w_c"], ["conv"], pads=[1, 1, 1, 1], name="/conv"),
        helper.make_node("ReduceMean", ["conv"], ["rm"], axes=[2], keepdims=0, name="/pool"),
        helper.make_node("Transpose", ["rm"], ["enc_feat"], perm=[0, 2, 1], name="/tr"),
        helper.make_node("MatMul", ["enc_feat", "w_mm"], ["logits"], name="/head"),
    ]
    outputs = [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", "width", 6])]
    inits = [
        helper.make_tensor("w_c", TensorProto.FLOAT, list(w_c.shape), w_c.flatten().tolist()),
        helper.make_tensor("w_mm", TensorProto.FLOAT, list(w_mm.shape), w_mm.flatten().tolist()),
    ]
    if with_enc_and_style:
        nodes.append(helper.make_node("MatMul", ["enc_feat", "w_st"], ["style_logits"], name="/style_head"))
        outputs.extend(
            [
                helper.make_tensor_value_info("enc_feat", TensorProto.FLOAT, ["batch", "width", 8]),
                helper.make_tensor_value_info("style_logits", TensorProto.FLOAT, ["batch", "width", 4]),
            ]
        )
        inits.append(helper.make_tensor("w_st", TensorProto.FLOAT, list(w_st.shape), w_st.flatten().tolist()))

    graph = helper.make_graph(
        nodes,
        "ToyOpt",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 3, 16, "width"])],
        outputs,
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    path.write_bytes(model.SerializeToString())

    meta = {
        "model_id": "toy-opt",
        "alphabet": ["", "а", "б", "в", "г", " "],
        "blank_index": 0,
        "input_height": 16,
        "channels": 3,
        "input_layout": "NCHW",
        "width_multiple": 4,
        "max_width": 512,
        "pad_mode": "edge_bg",
        "aux_style_labels": ["bold", "italic", "rubric", "superscript"] if with_enc_and_style else [],
    }
    import json

    path.with_suffix(".typolith-model.json").write_text(json.dumps(meta), encoding="utf-8")
    return path


def test_cuda_provider_specs_and_gpu_arena_options() -> None:
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert build_ort_provider_specs(providers, device="cuda") == providers
    tuned = build_ort_provider_specs(providers, device="cuda:1", tune_cuda=True)
    assert tuned[0] == (
        "CUDAExecutionProvider",
        {
            "cudnn_conv_algo_search": "HEURISTIC",
            "arena_extend_strategy": "kSameAsRequested",
            "device_id": 1,
        },
    )
    assert tuned[1] == "CPUExecutionProvider"

    opts = make_ort_run_options(shrink_arena=True, shrink_gpu=True)
    assert opts is not None


def test_optical_aux_selection_oom_halving_and_quality_mode(tmp_path: Path) -> None:
    mpath = _build_dummy_optical_model(tmp_path / "m.onnx", with_enc_and_style=True)
    eng = OnnxCtcOpticalEngine(mpath, power_mode="normal")

    # 1. Aux output selection skips intermediate enc_feat even when outputs are [logits, enc_feat, style_logits]
    assert eng._aux_style_output_names() == ["logits", "style_logits"]

    # 2. OOM batch halving keeps _batch_rejected False when sub-batches succeed
    tensors = [np.zeros((1, 3, 16, 40 + i * 8), dtype=np.float32) for i in range(6)]
    ref = [eng._run_logits(t) for t in tensors]
    real = eng.session

    class _OomOnLargeBatch:
        def get_inputs(self) -> Any:
            return real.get_inputs()

        def get_outputs(self) -> Any:
            return real.get_outputs()

        def run(self, names: Any, feed: dict[str, np.ndarray], **_kw: Any) -> Any:
            arr = next(iter(feed.values()))
            if arr.shape[0] > 3:
                raise RuntimeError("CUDA out of memory")
            return real.run(names, feed)

    eng.session = _OomOnLargeBatch()
    eng._has_gpu_ep = True
    got = eng._run_logits_batch(tensors, 6)
    assert eng._batch_rejected is False
    for r, g in zip(ref, got):
        assert float(np.max(np.abs(r - g))) < 1e-4

    # 3. _recognize_lines_quality requests aux style logits and passes them to _decode_logits_to_line
    eng.session = real
    captured_aux: list[Any] = []
    orig_decode = eng._decode_logits_to_line

    def _spy_decode(*args: Any, **kwargs: Any) -> Any:
        captured_aux.append(kwargs.get("aux_style_logits"))
        return orig_decode(*args, **kwargs)

    eng._decode_logits_to_line = _spy_decode  # type: ignore[method-assign]
    eng.last_pass1_line_records = {"stale": {"line_id": "stale"}}
    img_p = tmp_path / "p1.png"
    Image.new("RGB", (240, 80), (240, 236, 224)).save(img_p)
    lines = [
        TextLine(id="l1", reading_order=0, polygon=[(10, 10), (180, 10), (180, 35), (10, 35)]),
        TextLine(id="l2", reading_order=1, polygon=[(10, 42), (180, 42), (180, 68), (10, 68)]),
    ]
    eng.recognize_lines(img_p, lines, recognition_mode="quality")
    assert "stale" not in eng.last_pass1_line_records
    assert len(captured_aux) == 2
    assert all(a is not None for a in captured_aux)


def test_layout_session_cache_clearer() -> None:
    _SESSION_CACHE[("dummy",)] = (SimpleNamespace(), {})
    assert clear_layout_session_cache() >= 1
    assert ("dummy",) not in _SESSION_CACHE


def test_project_get_page_skips_xml_reparse_when_sha_matches(tmp_path: Path, monkeypatch) -> None:
    proj = TypolithProject.create_project(tmp_path / "p", name="P", script_profile="modern-ru")
    img = proj.pages_dir / "p0001.png"
    Image.new("RGB", (200, 120), (240, 240, 240)).save(img)
    page = Page(
        id="p0001",
        index=0,
        image_filename="p0001.png",
        width=200,
        height=120,
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                lines=[TextLine(id="l1", reading_order=0, text="Тест")],
            )
        ],
        status="ocr",
    )
    proj.manifest.pages.append("p0001")
    proj._write_manifest(proj.manifest)
    proj.save_page(page)

    xml_reads = 0
    orig_read = pagexml_mod.read_page_xml

    def _spy_read(*args: Any, **kwargs: Any) -> Any:
        nonlocal xml_reads
        xml_reads += 1
        return orig_read(*args, **kwargs)

    from typolith.storage import project as project_mod

    monkeypatch.setattr(project_mod, "read_page_xml", _spy_read)

    loaded = proj.get_page("p0001")
    assert loaded.regions[0].lines[0].text == "Тест"
    assert xml_reads == 0

    # External edit on XML invalidates sha check -> falls back to reading XML
    xml_path = proj.page_xml_dir / "p0001.xml"
    xml_path.write_text(xml_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    _ = proj.get_page("p0001")
    assert xml_reads == 1


def test_collation_apparatus_hyphen_homonyms_and_overrides_threadsafe(tmp_path: Path) -> None:
    # 1. й sorted strictly after и in modern-ru; ў, ї, ѷ, U+2DE0..2DFF preserved
    assert alphabet_sort_key("иван", "modern-ru") < alphabet_sort_key("йод", "modern-ru")
    assert _collation_plain_text("ў") == "ў"
    assert _collation_plain_text("ї") == "ї"
    assert _collation_plain_text("ѷ") == "ѷ"
    assert alphabet_sort_key("ⷠг", "cu-synodal") == alphabet_sort_key("бг", "cu-synodal")

    # 2. Normal-size 1) and ср. at bottom of page NOT excluded as apparatus; force overrides apparatus
    def _ln(lid: str, text: str, x0: int, y0: int, x1: int, y1: int, order: int) -> TextLine:
        return TextLine(
            id=lid,
            reading_order=order,
            polygon=[(x0, y0), (x1, y0), (x1, y1), (x0, y1)],
            text=text,
        )

    p = Page(
        id="p1",
        index=0,
        image_filename="p1.png",
        width=600,
        height=1000,
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                lines=[
                    _ln("h1", "¹БРАТЬ, беру, гл.", 80, 100, 480, 130, 0),
                    _ln("h2", "²БРАТЬ, брать, с. м.", 80, 140, 480, 170, 1),
                    _ln("s1", "1) значение въ нормальномъ кеглѣ.", 98, 820, 480, 850, 2),
                    _ln("s2", "ср. другое слово.", 98, 860, 480, 890, 3),
                    _ln("a1", "v.l. мелкое примечание.", 80, 910, 480, 926, 4),
                ],
            )
        ],
        status="ocr",
    )
    app_ids = detect_apparatus_line_ids([p])
    assert ("p1", "s1") not in app_ids
    assert ("p1", "s2") not in app_ids
    assert ("p1", "a1") in app_ids

    entries, _ = detect_dictionary_headwords_advanced([p], force_headwords={("p1", "a1")})
    assert any(e["line_id"] == "a1" for e in entries)
    qa = segment_alphabet_blocks([e for e in entries if e["line_id"] in {"h1", "h2"}])
    assert not any(a["kind"] == "duplicate_headword" for a in qa["anomalies"])

    # 3. Hyphenated headword line break expands to full merged token
    p_hyph = Page(
        id="p2",
        index=0,
        image_filename="p2.png",
        width=600,
        height=800,
        regions=[
            TextRegion(
                id="r1",
                reading_order=0,
                lines=[
                    _ln("l1", "БЛАГО-", 80, 100, 300, 130, 0),
                    _ln("l2", "ДАТЬ, и, с. ж. даръ.", 98, 135, 420, 165, 1),
                ],
            )
        ],
        status="ocr",
    )
    parsed = parse_dictionary_entries([p_hyph])
    assert parsed["entries"][0]["headword"] == "БЛАГОДАТЬ"

    # 4. Concurrent dictionary overrides do not lose updates
    proj_dir = tmp_path / "ov_proj"
    proj_dir.mkdir()
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [
            pool.submit(update_dictionary_overrides, proj_dir, action="force", page_id="p1", line_id=f"l{i}")
            for i in range(12)
        ]
        for fut in futs:
            fut.result()
    loaded = load_dictionary_overrides(proj_dir)
    assert len(loaded["force_headwords"]) == 12
