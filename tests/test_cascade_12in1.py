"""Tests for 12-in-1 v2 runtime cascade, packs, VLM contact sheets, prototypes, and decoder."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from PIL import Image

from typolith.engines.base import OpenAIVLMConfig
from typolith.engines.cascade_12in1 import (
    BookRidgeHeadAdapter,
    BookVisualPrototypeBank,
    MondrianConformalGate,
    align_tier1_words,
    ctc_sequence_log_prob,
    decode_ctc_word_metrics,
    detect_alphabet_norm_mode,
    encode_text_for_alphabet,
    extract_center_span,
    generate_micro_tta_views,
    normalize_profile_script_homoglyphs,
    recrop_word_window,
    run_book_retro_pass,
    score_arbiter_candidates,
    select_best_dual_view,
)
from typolith.engines.decoder import selective_ctc_decode_detailed
from typolith.engines.optical import (
    OnnxCtcOpticalEngine,
    OnnxModelMeta,
    _resolve_cascade_aed_enabled,
    _resolve_dual_view_restore_enabled,
    prepare_onnx_line_tensor,
    warm_up_optical_model,
)
from typolith.engines.registry import validate_safe_filename
from typolith.engines.vlm import (
    ContactSheetItem,
    OpenAIVLMVerifier,
    build_closed_choice_prompt,
    build_word_contact_sheet,
    parse_closed_choice_response,
)
from typolith.ir.models import Page, TextLine, TextRegion
from typolith.storage.packs import (
    create_pack,
    export_installed_model_as_pack,
    install_pack,
    uninstall_pack,
    verify_pack,
)


def _make_probs(steps: list[dict[int, float]], num_classes: int) -> np.ndarray:
    probs = np.full((len(steps), num_classes), 1e-4, dtype=np.float32)
    for t, mapping in enumerate(steps):
        for idx, p in mapping.items():
            probs[t, idx] = p
        rem = 1.0 - float(sum(mapping.values()))
        others = [c for c in range(num_classes) if c not in mapping]
        if others:
            fill = max(1e-6, rem / float(len(others)))
            for idx in others:
                probs[t, idx] = fill
        probs[t] /= probs[t].sum()
    return probs


def test_decoder_transition_boundary_suppression_and_min_folding() -> None:
    # 0='', 1='а', 2='\u0306' (breve -> NFC й when paired with и), 3='и', 4='ь'
    alphabet = ["", "а", "\u0306", "и", "ь"]
    # Transition blank at t=1 has top2='а' (adj_prev=1) -> suppressed!
    # Interior blank at t=3 has top2='ь' != adj_prev/adj_next -> preserved!
    probs_suppressed = _make_probs(
        [
            {1: 0.96},
            {0: 0.56, 1: 0.43},
            {3: 0.96},
            {2: 0.58, 3: 0.40},  # low-conf combining mark on high-conf base 'и'
        ],
        len(alphabet),
    )
    dec = selective_ctc_decode_detailed(probs_suppressed, alphabet, mode="auto")
    assert dec.text == "ай"
    assert dec.max_blank_ambiguity < 0.05
    assert dec.char_confs[1] < 0.65  # min(0.96, 0.58) preserved on NFC cluster 'й'

    w_dec = decode_ctc_word_metrics(np.log(probs_suppressed), alphabet, with_beam=True)
    assert w_dec["text"] == "ай"
    assert w_dec["max_blank_ambiguity"] < 0.05
    assert w_dec["char_confs"][1] < 0.65
    assert len(w_dec["candidates"]) >= 1


def test_align_tier1_words_space_spans_and_extract_center() -> None:
    # Student split a word into 2 tokens; Skeptic kept 1 merged token
    stu_dec = {
        "text": "сло во добро",
        "char_confs": [0.95] * 12,
        "char_margins": [3.0] * 12,
        "char_frame_ranges": [(i * 2, i * 2 + 1) for i in range(12)],
        "blank_amb_frames": [0.01] * 26,
        "max_blank_ambiguity": 0.01,
    }
    skep_dec = {
        "text": "слово добро",
        "char_confs": [0.96] * 11,
        "char_margins": [3.2] * 11,
        "char_frame_ranges": [(i * 2, i * 2 + 1) for i in range(11)],
        "blank_amb_frames": [0.01] * 24,
        "max_blank_ambiguity": 0.01,
    }
    spans = align_tier1_words(stu_dec, skep_dec)
    assert len(spans) == 2
    assert not spans[0]["agree"]
    assert spans[0]["stu_text"] == "сло во"
    assert spans[0]["skep_text"] == "слово"
    assert spans[1]["agree"]
    assert spans[1]["stu_text"] == "добро"

    center = extract_center_span("начало слово добро", "начало", "добро", "fallback")
    assert center == "слово"


def test_mondrian_gate_and_prototype_retro_pass(tmp_path: Path) -> None:
    gate_payload = {
        "crc_type": "mondrian_2stratum_clopper_pearson",
        "stratum_a": {"weights": [0.3, 0.3, 0.2, 0.1, 0.05, 0.05]},
        "stratum_b": {"weights": [0.3, 0.2, 0.2, 0.1, 0.1, 0.1]},
        "by_target": {
            "0.10": {
                "target_cer_pct": 0.10,
                "chosen_emp": {"tau_a": 0.12, "tau_b": 0.25},
                "chosen_ucb95": {"tau_a": 0.10, "tau_b": 0.20},
            }
        },
    }
    gpath = tmp_path / "m.gate.json"
    gpath.write_text(json.dumps(gate_payload), encoding="utf-8")
    gate = MondrianConformalGate.from_json(gpath, target_cer=0.10)
    assert gate.used_ucb95 is True
    assert gate.evaluate_stratum_a([0.02, 0.02, 0.02, 0.05, 0.0, 0.0])[1] is True
    assert gate.evaluate_stratum_a([0.50, 0.50, 0.50, 0.50, 0.0, 0.0])[1] is False
    assert gate.evaluate_stratum_b([0.05, 0.05, 0.05, 0.0, 0.0, 0.0])[1] is True
    assert gate.evaluate_stratum_b([0.80, 0.80, 0.80, 1.0, 1.0, 0.5])[1] is False

    bank = BookVisualPrototypeBank(min_count=2)
    bank.update("а", np.array([1.0, 0.0, 0.0], dtype=np.float32))
    bank.update("а", np.array([0.98, 0.05, 0.0], dtype=np.float32))
    bank.update("о", np.array([0.0, 1.0, 0.0], dtype=np.float32))
    bank.update("о", np.array([0.05, 0.98, 0.0], dtype=np.float32))
    delta = bank.proto_delta(np.array([0.02, 0.99, 0.0], dtype=np.float32), "а", "о")
    assert delta is not None and delta > 0.8

    pages = [
        Page(
            id="p1",
            index=0,
            image_filename="p1.png",
            width=400,
            height=100,
            regions=[
                TextRegion(
                    id="r1",
                    lines=[
                        TextLine(id="l1", text="слово слово слово"),
                        TextLine(id="l2", text="слѡво", status="ok"),
                    ],
                )
            ],
        )
    ]
    props = run_book_retro_pass(pages, min_canon_count=3)
    assert len(props) == 1
    assert props[0]["word"] == "слѡво"
    assert props[0]["suggested"] == "слово"


def test_boundary_clip_recrop_expands_top_on_page() -> None:
    page = Image.new("RGB", (300, 100), (245, 242, 236))
    line = TextLine(id="l1", baseline=[(20, 60), (260, 60)], polygon=[(20, 40), (260, 40), (260, 70), (20, 70)])
    base_crop = page.crop((16, 40, 265, 71))
    win = recrop_word_window(
        page,
        line,
        base_crop,
        f_lo=2,
        f_hi=8,
        total_frames=20,
        content_x_span=(0.0, 1.0),
        num_spans=2,
        pad_top_px=8,
        pad_side_px=12,
    )
    assert win.size[1] == base_crop.size[1] + 10  # +8 top +2 bottom


def test_pack_12in1_roles_roundtrip_and_export(tmp_path: Path) -> None:
    models_src = tmp_path / "src_models"
    models_src.mkdir()
    names = [
        "cs31.onnx",
        "cs31.int8.onnx",
        "cs31.typolith-model.json",
        "cs31.student_bigru.onnx",
        "cs31.student_bigru.int8.onnx",
        "cs31.student_bigru.typolith-model.json",
        "cs31.skeptic_conv.onnx",
        "cs31.skeptic_conv.int8.onnx",
        "cs31.skeptic_conv.typolith-model.json",
        "cs31.aed.onnx",
        "cs31.aed.int8.onnx",
        "cs31.aed.typolith-model.json",
        "cs31.gate.json",
    ]
    for fn in names:
        assert validate_safe_filename(fn) == fn
        if fn.endswith(".json"):
            if fn.endswith(".gate.json"):
                (models_src / fn).write_text(json.dumps({"by_target": {"0.10": {"chosen_emp": {"tau_a": 0.1, "tau_b": 0.2}}}}), encoding="utf-8")
            else:
                (models_src / fn).write_text(
                    json.dumps(
                        {
                            "model_id": "cs31",
                            "alphabet": ["", "а", "б"],
                            "student_model": "cs31.student_bigru.onnx",
                            "skeptic_model": "cs31.skeptic_conv.onnx",
                            "arbiter_model": "cs31.aed.onnx",
                            "conformal_gate": "cs31.gate.json",
                        }
                    ),
                    encoding="utf-8",
                )
        else:
            (models_src / fn).write_bytes(b"onnx-bytes-" + fn.encode())

    pack_path = tmp_path / "cs31.typolith-pack"
    manifest = export_installed_model_as_pack("cs31", models_src, pack_path, name="CS 12in1")
    roles = {f["role"] for f in manifest["files"]}
    assert {
        "ocr_model",
        "ocr_model_int8",
        "ocr_student",
        "ocr_student_int8",
        "ocr_student_meta",
        "ocr_skeptic",
        "ocr_skeptic_int8",
        "ocr_skeptic_meta",
        "ocr_arbiter",
        "ocr_arbiter_int8",
        "ocr_arbiter_meta",
        "conformal_gate",
        "ocr_meta",
    }.issubset(roles)
    assert verify_pack(pack_path)["ok"] is True

    inst_models = tmp_path / "inst_models"
    inst_packs = tmp_path / "inst_packs"
    res = install_pack(pack_path, inst_models, inst_packs)
    assert (inst_models / "cs31.skeptic_conv.onnx").is_file()
    assert (inst_models / "cs31.aed.int8.onnx").is_file()
    assert (inst_models / "cs31.gate.json").is_file()
    assert len(res["model_files"]) == len(names)

    un = uninstall_pack(manifest["id"], inst_models, inst_packs)
    assert len(un["removed_model_files"]) == len(names)
    for fn in names:
        assert not (inst_models / fn).exists()


def test_vlm_word_contact_sheet_and_closed_choice(tmp_path: Path) -> None:
    items = [
        ContactSheetItem(
            item_id=f"w{i}",
            crop=Image.new("RGB", (90, 32), (240, 240, 235)),
            choices={"A": "слово", "B": "слѡво", "C": "слава"},
            context="в начале",
        )
        for i in range(4)
    ]
    png_bytes = build_word_contact_sheet(items)
    sheet_img = Image.open(io.BytesIO(png_bytes))
    assert sheet_img.size[0] == 4 * 320
    prompt = build_closed_choice_prompt(items)
    assert "#1" in prompt and "A: слово" in prompt

    parsed = parse_closed_choice_response(
        '```json\n{"1": {"choice": "A", "text": "слово"}, "2": {"choice": "D:богъ"}}\n```',
        items,
    )
    assert parsed["w0"] == {"choice": "A", "text": "слово"}
    assert parsed["w1"] == {"choice": "D", "text": "богъ"}

    def _handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"1": {"choice": "B"}}'}}]},
        )

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    verifier = OpenAIVLMVerifier(
        OpenAIVLMConfig(base_url="http://127.0.0.1:8000/v1", model="test-vlm"),
        client=client,
    )
    res = verifier.verify_word_contact_sheets(items[:2])
    assert res["w0"]["choice"] == "B"
    assert res["w0"]["text"] == "слѡво"


def _build_ctc_onnx(path: Path, probs_seq: list[int], vocab: int, *, with_enc_feat: bool = False) -> None:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    # Deterministic input-shape-driven CTC logits (1, T, V) using Shape/AveragePool over X (B, 1, 16, W)
    # Build (1, 1, 1, T) via AveragePool(kernel=[16, 4], stride=[16, 4]) -> Reshape(B, T, 1) -> MatMul(W_cls)
    T_ref = len(probs_seq)
    base_logits = np.full((T_ref, vocab), -6.0, dtype=np.float32)
    for t, c in enumerate(probs_seq):
        base_logits[t, c] = 4.0

    # Pool input X (B, 1, 16, W) along H=16, W=1 -> (B, 1, 1, W); reduce via Slice to T_ref or Add constant
    w_enc = np.ones((1, 8), dtype=np.float32) * 0.01
    w_cls = np.zeros((8, vocab), dtype=np.float32)

    nodes = [
        helper.make_node("AveragePool", ["x"], ["pooled"], kernel_shape=[16, 4], strides=[16, 4]),
        helper.make_node("ReduceMean", ["pooled"], ["reduced"], axes=[1, 2], keepdims=0),  # (B, T)
        helper.make_node("Unsqueeze", ["reduced", "ax2"], ["feat_in"]),  # (B, T, 1)
        helper.make_node("MatMul", ["feat_in", "w_enc"], ["enc_raw"]),  # (B, T, 8)
        helper.make_node("Shape", ["enc_raw"], ["enc_shape"]),
        helper.make_node("Slice", ["enc_shape", "c1", "c2", "c0"], ["t_dim"]),
        helper.make_node("Concat", ["c0_1", "t_dim", "c8"], ["enc_zero_shape"], axis=0),
        helper.make_node("ConstantOfShape", ["enc_zero_shape"], ["zero_enc"]),
        helper.make_node("Add", ["enc_raw", "zero_enc"], ["enc_feat"]),  # (B, T, 8)
        helper.make_node("MatMul", ["enc_feat", "w_cls"], ["cls_zero"]),
        # Slice base_logits [:T] dynamically so arbitrary word crop widths work cleanly!
        helper.make_node("Concat", ["c0_0", "c0_0"], ["starts2"], axis=0),
        helper.make_node("Concat", ["t_dim", "cV"], ["ends2"], axis=0),
        helper.make_node("Slice", ["base_table", "starts2", "ends2"], ["sliced_logits"]),  # (T, V)
        helper.make_node("Add", ["cls_zero", "sliced_logits"], ["logits"]),
    ]
    # Pad base_table to 256 steps so longer crops don't truncate
    table = np.full((256, vocab), -6.0, dtype=np.float32)
    for t in range(256):
        c = probs_seq[t] if t < len(probs_seq) else 0
        table[t, c] = 4.0

    inits = [
        numpy_helper.from_array(np.array([2], dtype=np.int64), name="ax2"),
        numpy_helper.from_array(w_enc, name="w_enc"),
        numpy_helper.from_array(w_cls, name="w_cls"),
        numpy_helper.from_array(np.array([0], dtype=np.int64), name="c0"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), name="c1"),
        numpy_helper.from_array(np.array([2], dtype=np.int64), name="c2"),
        numpy_helper.from_array(np.array([0], dtype=np.int64), name="c0_0"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), name="c0_1"),
        numpy_helper.from_array(np.array([8], dtype=np.int64), name="c8"),
        numpy_helper.from_array(np.array([vocab], dtype=np.int64), name="cV"),
        numpy_helper.from_array(table, name="base_table"),
    ]
    inputs = [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["B", 1, 16, "W"])]
    outputs = [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["B", "T", vocab])]
    if with_enc_feat:
        outputs.append(helper.make_tensor_value_info("enc_feat", TensorProto.FLOAT, ["B", "T", 8]))

    graph = helper.make_graph(nodes, "ctc_test", inputs, outputs, initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def test_12in1_full_cascade_onnx_e2e(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("onnx")
    monkeypatch.setenv("TYPOLITH_ONNX_USE_COREML", "0")
    monkeypatch.setenv("TYPOLITH_DISABLE_MICRO_TTA", "1")
    monkeypatch.setenv("TYPOLITH_CASCADE_AED", "1")
    # Synthetic +4/-6 Student logits intentionally test Tier-1/Tier-2 disagreement escalation.
    monkeypatch.setenv("TYPOLITH_CASCADE_TIER0", "0")
    from onnx import TensorProto, helper, numpy_helper
    import onnx

    # Alphabet: 0='', 1='а', 2='б', 3=' '
    alphabet = ["", "а", "б", " "]
    # Line words: Student outputs "а а а б", Skeptic outputs "а а а бб" (3 words agree, word 4 disagrees -> Teacher + AED)
    _build_ctc_onnx(
        tmp_path / "m.student_bigru.onnx",
        [1, 1, 0, 3, 1, 0, 3, 1, 0, 3, 3, 2, 2],
        vocab=len(alphabet),
    )
    _build_ctc_onnx(
        tmp_path / "m.skeptic_conv.onnx",
        [1, 1, 0, 3, 1, 0, 3, 1, 0, 3, 3, 2, 0, 2],
        vocab=len(alphabet),
    )
    # Teacher outputs "а б" (when cropped on word 4, window covers "а" + " " + "б" -> extracts center "б")
    _build_ctc_onnx(tmp_path / "m.onnx", [1, 0, 3, 2, 0, 0], vocab=len(alphabet), with_enc_feat=True)

    # Tiny Bidir AED model: (enc_feat, enc_mask, token_ids) -> logits favouring 'б'
    aed_w = np.zeros((8, 6), dtype=np.float32)
    aed_bias = np.full((6,), -4.0, dtype=np.float32)
    aed_bias[2] = 3.0  # prefers token 2 ('б') over repeated token
    aed_graph = helper.make_graph(
        [
            helper.make_node("ReduceMean", ["enc_feat"], ["enc_pool"], axes=[1], keepdims=True),  # (B,1,8)
            helper.make_node("Cast", ["token_ids"], ["tok_f"], to=TensorProto.FLOAT),
            helper.make_node("Unsqueeze", ["tok_f", "ax_last"], ["tok_f3"]),  # (B,L,1)
            helper.make_node("MatMul", ["enc_pool", "aed_w"], ["base_l"]),  # (B,1,6)
            helper.make_node("Mul", ["tok_f3", "zero_scale"], ["tok_zero"]),  # (B,L,1)
            helper.make_node("Add", ["tok_zero", "base_l"], ["logits_0"]),  # (B,L,6)
            helper.make_node("Add", ["logits_0", "aed_bias"], ["logits"]),
        ],
        "aed_test",
        [
            helper.make_tensor_value_info("enc_feat", TensorProto.FLOAT, ["B", "T", 8]),
            helper.make_tensor_value_info("enc_mask", TensorProto.FLOAT, ["B", "T"]),
            helper.make_tensor_value_info("token_ids", TensorProto.INT64, ["B", "L"]),
        ],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["B", "L", 6])],
        initializer=[
            numpy_helper.from_array(np.array([2], dtype=np.int64), name="ax_last"),
            numpy_helper.from_array(np.array([0.0], dtype=np.float32), name="zero_scale"),
            numpy_helper.from_array(aed_w, name="aed_w"),
            numpy_helper.from_array(aed_bias, name="aed_bias"),
        ],
    )
    aed_model = helper.make_model(aed_graph, opset_imports=[helper.make_opsetid("", 14)])
    onnx.save(aed_model, str(tmp_path / "m.aed.onnx"))
    (tmp_path / "m.aed.typolith-model.json").write_text(
        json.dumps(
            {
                "alphabet": ["", "а", "б", " "],
                "blank_index": 0,
                "bos_l2r_id": 4,
                "bos_r2l_id": 4,
                "eos_id": 5,
                "pad_id": 0,
                "max_len": 32,
            }
        ),
        encoding="utf-8",
    )

    # Gate JSON that rejects high Stratum-B risk when tau_b is tiny, confirming status=='disagree' works cleanly
    (tmp_path / "m.gate.json").write_text(
        json.dumps(
            {
                "stratum_a": {"weights": [0.24, 0.24, 0.20, 0.16, 0.10, 0.06]},
                "stratum_b": {"weights": [0.22, 0.16, 0.24, 0.14, 0.12, 0.12]},
                "by_target": {"0.10": {"chosen_emp": {"tau_a": 0.50, "tau_b": 0.001}}},
            }
        ),
        encoding="utf-8",
    )

    for suffix, extra in [
        ("m.student_bigru.typolith-model.json", {}),
        ("m.skeptic_conv.typolith-model.json", {}),
        (
            "m.typolith-model.json",
            {
                "student_model": "m.student_bigru.onnx",
                "skeptic_model": "m.skeptic_conv.onnx",
                "arbiter_model": "m.aed.onnx",
                "conformal_gate": "m.gate.json",
            },
        ),
    ]:
        payload = {
            "model_id": suffix.split(".")[0],
            "alphabet": alphabet,
            "blank_index": 0,
            "input_height": 16,
            "channels": 1,
            "pad_x": 4,
            "width_multiple": 4,
            **extra,
        }
        (tmp_path / suffix).write_text(json.dumps(payload), encoding="utf-8")

    warm = warm_up_optical_model(tmp_path / "m.onnx", power_mode="normal")
    assert warm["has_skeptic"] is True
    assert warm["has_arbiter"] is True
    assert warm["has_conformal_gate"] is True

    img_path = tmp_path / "page.png"
    page_arr = np.full((64, 200, 3), 245, dtype=np.uint8)
    page_arr[20:42, 16:174] = 20
    Image.fromarray(page_arr, mode="RGB").save(img_path)
    lines = [
        TextLine(
            id="line1",
            baseline=[(10, 40), (180, 40)],
            polygon=[(10, 16), (180, 16), (180, 48), (10, 48)],
        )
    ]

    eng = OnnxCtcOpticalEngine(tmp_path / "m.onnx", power_mode="normal")
    out = eng.recognize_lines(img_path, lines, detect_rubric=False)
    assert len(out) == 1
    assert eng.last_cascade_stats is not None
    assert eng.last_cascade_stats["stratum_a_spans"] == 3
    assert eng.last_cascade_stats["stratum_b_spans"] == 1
    assert eng.last_cascade_stats["teacher_escalated"] == 1
    assert out[0].status == "disagree"  # Flagged by strict tau_b=0.001 CRC gate

    monkeypatch.setenv("TYPOLITH_CASCADE_MODE", "off")
    eng_off = OnnxCtcOpticalEngine(tmp_path / "m.onnx", power_mode="quiet")
    assert eng_off._student_engine is None and eng_off._skeptic_engine is None


def test_book_ridge_adapter_domain_shift_anti_collapse_and_speed() -> None:
    import time

    rng = np.random.default_rng(20261206)
    vocab = 8
    dim = 224
    # Simulate domain shift: class 1 and class 2 look swapped in base logits, while enc_feat cleanly separates them.
    adapter = BookRidgeHeadAdapter(
        vocab_size=vocab,
        blank_index=0,
        ridge_lambda=10.0,
        min_total_frames=20,
        min_class_frames=4,
        blend_alpha=0.35,
        residual_gain=6.0,
    )
    feat_small = rng.normal(0.0, 0.1, size=(12, dim)).astype(np.float32)
    cls_small = np.array([1] * 6 + [2] * 6, dtype=np.int64)
    logits_wrong = np.full((12, vocab), -4.0, dtype=np.float32)
    logits_wrong[:6, 1] = -0.8
    logits_wrong[:6, 2] = 0.4  # mistakenly favors class 2 over class 1 (realistic 1.2 confusion margin)
    logits_wrong[6:, 2] = -0.8
    logits_wrong[6:, 1] = 0.4  # mistakenly favors class 1 over class 2
    assert adapter.observe_frames(feat_small, cls_small, base_logits=logits_wrong) == 12
    assert adapter.recompute() is False  # Below min_total_frames guard

    # Construct orthogonal signals in enc_feat for class 1 (+e0) and class 2 (+e1), plus 2 rare frames of class 3 (< min_class_frames)
    feat_tr = rng.normal(0.0, 0.05, size=(62, dim)).astype(np.float32)
    feat_tr[:30, 0] += 2.0
    feat_tr[30:60, 1] += 2.0
    feat_tr[60:62, 2] += 2.0
    cls_tr = np.array([1] * 30 + [2] * 30 + [3] * 2, dtype=np.int64)
    logits_tr = np.full((62, vocab), -4.0, dtype=np.float32)
    logits_tr[:30, 1] = -0.8
    logits_tr[:30, 2] = 0.4
    logits_tr[30:60, 2] = -0.8
    logits_tr[30:60, 1] = 0.4
    logits_tr[60:62, 1] = 0.4

    # CTC forced-alignment verified update test
    seq_logits = np.full((8, vocab), -2.0, dtype=np.float32)
    seq_logits[:, 0] = -0.5
    seq_feat = rng.normal(0.0, 0.05, size=(8, dim)).astype(np.float32)
    seq_feat[1:3, 0] += 2.0
    seq_feat[5:7, 1] += 2.0
    obs_ver = adapter.observe_ctc_aligned(
        seq_feat,
        seq_logits,
        text="аб",
        alphabet=["", "а", "б", "в", "г", "д", "е", " "],
        weight=3.0,
        is_verified=True,
    )
    assert obs_ver == 8
    adapter.observe_frames(feat_tr, cls_tr, base_logits=logits_tr)

    t0 = time.perf_counter()
    assert adapter.recompute() is True
    solve_sec = time.perf_counter() - t0
    assert solve_sec < 0.20

    # Rare class 3 must remain strictly masked out (zero delta column)
    assert adapter._weights is not None
    assert np.allclose(adapter._weights[:, 3], 0.0)

    # New shifted samples should flip cleanly from wrong class to true class after adaptation
    adapted = adapter.adapt_logits(feat_tr[:60], logits_tr[:60])
    assert int(np.sum(np.argmax(adapted[:30], axis=-1) == 1)) == 30
    assert int(np.sum(np.argmax(adapted[30:60], axis=-1) == 2)) == 30
    assert adapter.stats()["verified_frames"] == 8


def test_12in1_engine_book_adapter_verified_update_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("onnx")
    monkeypatch.setenv("TYPOLITH_ONNX_USE_COREML", "0")
    monkeypatch.setenv("TYPOLITH_BOOK_ADAPT", "1")
    alphabet = ["", "а", "б", " "]
    _build_ctc_onnx(tmp_path / "m.onnx", [1, 0, 3, 2, 0, 0], vocab=len(alphabet), with_enc_feat=True)
    (tmp_path / "m.typolith-model.json").write_text(
        json.dumps(
            {
                "model_id": "m_book",
                "alphabet": alphabet,
                "blank_index": 0,
                "input_height": 16,
                "channels": 1,
                "pad_x": 4,
                "width_multiple": 4,
            }
        ),
        encoding="utf-8",
    )

    eng = OnnxCtcOpticalEngine(tmp_path / "m.onnx", power_mode="normal")
    assert eng.book_adapter is not None
    crop = Image.new("RGB", (64, 16), (242, 240, 235))
    obs = eng.observe_verified_crop(crop, "а б")
    assert obs > 0
    assert eng.book_adapter.stats()["verified_frames"] == obs
    eng.reset_book_adapter()
    assert eng.book_adapter.stats()["total_frames"] == 0


def test_project_warm_starts_book_adapter_from_verified_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("onnx")
    from typolith.storage.project import TypolithProject

    monkeypatch.setenv("TYPOLITH_ONNX_USE_COREML", "0")
    monkeypatch.setenv("TYPOLITH_BOOK_ADAPT", "1")
    monkeypatch.setenv("TYPOLITH_DISABLE_MICRO_TTA", "1")
    alphabet = ["", "а", "б", " "]
    m_path = tmp_path / "m.onnx"
    _build_ctc_onnx(m_path, [1, 0, 3, 2, 0, 0], vocab=len(alphabet), with_enc_feat=True)
    (tmp_path / "m.typolith-model.json").write_text(
        json.dumps(
            {
                "model_id": "m_proj",
                "alphabet": alphabet,
                "blank_index": 0,
                "input_height": 16,
                "channels": 1,
                "pad_x": 4,
                "width_multiple": 4,
            }
        ),
        encoding="utf-8",
    )

    proj = TypolithProject.create_project(tmp_path / "proj", name="Book Adapt WarmStart")
    page_ids: list[str] = []
    for idx in range(3):
        p_img = tmp_path / f"scan_{idx + 1}.png"
        im = Image.new("RGB", (220, 80), (242, 240, 235))
        if idx == 0:
            from PIL import ImageDraw

            ImageDraw.Draw(im).rectangle((10, 22, 180, 44), fill=(25, 25, 25))
        im.save(p_img)
        page_ids.append(proj.import_source(p_img)[0].id)

    p1 = proj.get_page(page_ids[0])
    p1.regions = [
        TextRegion(
            id="r1",
            lines=[
                TextLine(
                    id="l1",
                    baseline=[(10, 44), (180, 44)],
                    polygon=[(10, 18), (180, 18), (180, 50), (10, 50)],
                    text="а б",
                    conf=0.99,
                    status="verified",
                )
            ],
        )
    ]
    p1.status = "verified"
    proj.save_page(p1)

    p2 = proj.get_page(page_ids[1])
    p2.regions = [
        TextRegion(
            id="r2",
            lines=[
                TextLine(
                    id="l2",
                    baseline=[(10, 44), (180, 44)],
                    polygon=[(10, 18), (180, 18), (180, 50), (10, 50)],
                )
            ],
        )
    ]
    p2.status = "segmented"
    proj.save_page(p2)

    p3 = proj.get_page(page_ids[2])
    p3.regions = [
        TextRegion(
            id="r3",
            lines=[
                TextLine(
                    id="l3",
                    baseline=[(10, 44), (180, 44)],
                    polygon=[(10, 18), (180, 18), (180, 50), (10, 50)],
                    text="б а",
                    conf=0.80,
                    status="ok",
                )
            ],
        )
    ]
    p3.status = "ocr"
    proj.save_page(p3)

    events: list[tuple[str, object]] = []
    orig_observe = OnnxCtcOpticalEngine.observe_verified_crop
    orig_recompute = OnnxCtcOpticalEngine.recompute_book_adapter
    orig_recognize = OnnxCtcOpticalEngine.recognize_lines

    def tracked_observe(self, crop, verified_text, **kwargs):
        events.append(("observe", bool(kwargs.get("recompute", True)), verified_text))
        return orig_observe(self, crop, verified_text, **kwargs)

    def tracked_recompute(self):
        events.append(("recompute",))
        return orig_recompute(self)

    def tracked_recognize(self, image_path, lines, **kwargs):
        events.append(
            (
                "recognize",
                self.book_adapter.stats()["verified_frames"] if self.book_adapter else 0,
                kwargs.get("doc_prior") is not None,
            )
        )
        return orig_recognize(self, image_path, lines, **kwargs)

    monkeypatch.setattr(OnnxCtcOpticalEngine, "observe_verified_crop", tracked_observe)
    monkeypatch.setattr(OnnxCtcOpticalEngine, "recompute_book_adapter", tracked_recompute)
    monkeypatch.setattr(OnnxCtcOpticalEngine, "recognize_lines", tracked_recognize)

    # Page 3 has zero verified lines -> effective_page_image_path should not be opened for Page 3 during warm-start
    opened_in_warm: list[str] = []
    orig_open = Image.open

    def spying_open(fp, *args, **kwargs):
        if Path(fp).name.startswith("p") and ("recognize" not in [e[0] for e in events]):
            opened_in_warm.append(Path(fp).name)
        return orig_open(fp, *args, **kwargs)

    monkeypatch.setattr(Image, "open", spying_open)
    proj.recognize_page(page_ids[1], model_path=m_path, detect_rubric=False, restore_scan="off")

    assert any(ev[0] == "observe" and ev[1] is False and ev[2] == "а б" for ev in events)
    recompute_idx = next(i for i, ev in enumerate(events) if ev[0] == "recompute")
    recognize_idx = next(i for i, ev in enumerate(events) if ev[0] == "recognize")
    assert recompute_idx < recognize_idx
    assert events[recognize_idx][1] > 0  # verified_frames already loaded before recognize_lines!
    assert events[recognize_idx][2] is True  # doc_prior forwarded for single-page recognize
    assert len(opened_in_warm) == 1  # only Page 1 image opened during warm-start

    # Now verify segment_and_recognize_pages excludes target page_ids when overwrite_verified=True
    events.clear()
    proj.segment_and_recognize_pages(
        [page_ids[0]],
        layout_backend="projection",
        overwrite_verified=True,
        model_path=m_path,
        detect_rubric=False,
        restore_scan="off",
    )
    assert not any(ev[0] == "observe" for ev in events)
    assert events and events[0][0] == "recognize" and events[0][1] == 0


def test_extract_center_span_dp_and_edge_cases() -> None:
    assert (
        extract_center_span(
            "ственныхъ интересахъ.",
            "",
            "интересахъъ.",
            "ственныхъ",
        )
        == "ственныхъ"
    )
    assert (
        extract_center_span(
            "подозрительнаго вора» распопы",
            "одозрительнаго",
            "распопы",
            "вора»",
        )
        == "вора»"
    )
    assert (
        extract_center_span(
            "какомъ состоянїи безполезна",
            "Каком",
            "безиолезна",
            "состояніи",
        )
        == "состоянїи"
    )
    assert (
        extract_center_span(
            "«неправедный и взятколюбивый»",
            "«неправедныи",
            "",
            "ивзятколюбивыи»",
        )
        == "и взятколюбивый»"
    )
    assert (
        extract_center_span(
            "болѣзнїю имѣли",
            "болѣзнію",
            "инѣли",
            "»",
        )
        == ""
    )
    assert (
        extract_center_span(
            "иЦицеронъ [0e",
            "и",
            "[De",
            "Цицеронъ",
        )
        == "Цицеронъ"
    )
    assert (
        extract_center_span(
            "хх слово слѡво дѣло",
            "слово",
            "дѣло",
            "слѡво",
        )
        == "слѡво"
    )
    assert (
        extract_center_span(
            "въ домѣ въ",
            "въ",
            "въ",
            "домѣ",
        )
        == "домѣ"
    )


def test_detect_alphabet_norm_mode_and_smart_encode() -> None:
    nfd_alpha = ["<blank>", "а", "и", "і", "\u0306", "\u0308", "\u0301"]
    assert detect_alphabet_norm_mode(nfd_alpha) == "NFD"

    nfc_alpha = ["<blank>", "а", "д", "е", "г", "и", "й", "ї", "м", "о", "р", "т", "у", "\u0301"]
    assert detect_alphabet_norm_mode(nfc_alpha) == "NFC"

    c_map = {ch: i for i, ch in enumerate(nfc_alpha) if i > 0}
    mode = detect_alphabet_norm_mode(nfc_alpha)
    for word in ("другой", "матерїи", "а\u0301"):
        ids = encode_text_for_alphabet(word, c_map, norm_mode=mode)
        decoded = "".join(nfc_alpha[i] for i in ids)
        assert decoded == word


def test_ctc_sequence_log_prob_replaces_fake_greedy_score() -> None:
    alphabet = ["", "а", "б", "в"]
    probs = _make_probs(
        [
            {1: 0.55, 2: 0.40},
            {0: 0.90},
            {3: 0.92},
        ],
        len(alphabet),
    )
    log_probs = np.log(probs)
    lp_ab = ctc_sequence_log_prob(log_probs, "ав", alphabet, blank_index=0)
    lp_bv = ctc_sequence_log_prob(log_probs, "бв", alphabet, blank_index=0)
    assert lp_ab < -0.1
    assert lp_ab > lp_bv
    dec = decode_ctc_word_metrics(log_probs, alphabet, with_beam=True, beam_width=2, top_k_per_step=2)
    for cand_txt, cand_lp in dec["candidates"]:
        assert cand_lp < -1e-2, f"Unexpected fake score {cand_lp} for {cand_txt}"


def test_score_arbiter_candidates_anti_deletion_skeptic_and_lm_lexicon() -> None:
    # 1. Anti-deletion + length normalization prevents dropping chars ("боꙗръ" vs "боръ")
    # Even when shorter "боръ" has less negative raw AED sum (-3.2 vs -4.8), length normalization + anti-deletion wins for "боꙗръ".
    winner1, _, _ = score_arbiter_candidates(
        ["боꙗръ", "боръ"],
        [-4.8, -3.2],
        ctc_lp_map={"боꙗръ": -0.5, "боръ": -1.4},
        tea_win_greedy="боꙗръ",
        stu_win="боꙗръ",
        skep_win="боꙗръ",
    )
    assert winner1 == "боꙗръ"

    winner2, _, _ = score_arbiter_candidates(
        ["ПАДРЫХТОЎКІ", "ПАДЫХТОЎКІ"],
        [-8.0, -7.1],
        ctc_lp_map={"ПАДРЫХТОЎКІ": -0.6, "ПАДЫХТОЎКІ": -1.5},
        tea_win_greedy="ПАДРЫХТОЎКІ",
        stu_win="ПАДРЫХТОЎКІ",
        skep_win="ПАДРЫХТОЎКІ",
    )
    assert winner2 == "ПАДРЫХТОЎКІ"

    # 2. Low-contrast Skeptic boost + Lexicon tie-breaker
    class _FakeLexicon:
        def contains(self, w: str) -> bool:
            return w == "добро"

    winner3, _, _ = score_arbiter_candidates(
        ["дѡбро", "добро"],
        [-2.5, -2.55],
        ctc_lp_map={"дѡбро": -0.8, "добро": -0.9},
        tea_win_greedy="дѡбро",
        stu_win="дѡбро",
        skep_win="добро",
        stu_cc=0.70,
        skep_cc=0.92,
        low_contrast=True,
        lexicon=_FakeLexicon(),
    )
    assert winner3 == "добро"

    # 3. Low-contrast Teacher priority prevents weaker Student+Skeptic consensus from outvoting Teacher
    winner4, _, _ = score_arbiter_candidates(
        ["ѻ҆́гненнѣй", "ѻ҆́сненнѣй"],
        [-2.4, -2.42],
        ctc_lp_map={"ѻ҆́гненнѣй": -0.4, "ѻ҆́сненнѣй": -1.2},
        tea_win_greedy="ѻ҆́гненнѣй",
        stu_win="ѻ҆́сненнѣй",
        skep_win="ѻ҆́сненнѣй",
        stu_cc=0.74,
        skep_cc=0.75,
        low_contrast=True,
    )
    assert winner4 == "ѻ҆́гненнѣй"


def test_select_best_dual_view_length_guard_and_pad_mode_edge_bg() -> None:
    raw_dec = {"text": "добрословие", "min_char_conf": 0.72, "mean_conf": 0.85}
    collapsed_alt = {"text": "дбр", "min_char_conf": 0.99, "mean_conf": 0.99}
    chosen, src = select_best_dual_view(raw_dec, collapsed_alt)
    assert src == "raw"
    assert chosen["text"] == "добрословие"

    # High contrast should omit UnsharpMask when include_sharpen=False
    img_flat = Image.new("RGB", (60, 32), (120, 120, 120))
    assert len(generate_micro_tta_views(img_flat, include_sharpen=False)) == 2
    assert len(generate_micro_tta_views(img_flat, include_sharpen=True)) == 3

    meta_edge = OnnxModelMeta(
        model_id="m_edge",
        alphabet=["", "а", "б"],
        input_height=32,
        channels=3,
        mean=0.5,
        std=0.5,
        pad_x=16,
        pad_mode="edge_bg",
    )
    meta_const = meta_edge.model_copy(update={"pad_mode": "constant"})
    t_edge = prepare_onnx_line_tensor(img_flat, meta_edge, rubric_preprocess="off", restore_scan="off")
    t_const = prepare_onnx_line_tensor(img_flat, meta_const, rubric_preprocess="off", restore_scan="off")
    # Constant padding produces normalized 1.0 (= pixel 255) on left border, edge_bg produces ~ (120/255 - 0.5)/0.5 ~= -0.059
    assert float(t_const[0, 0, 16, 2]) == pytest.approx(1.0, abs=1e-4)
    assert float(t_edge[0, 0, 16, 2]) == pytest.approx((120.0 / 255.0 - 0.5) / 0.5, abs=0.02)


def test_dense_line_full_teacher_fast_path(monkeypatch, tmp_path: Path) -> None:
    import onnxruntime as ort
    from typolith.engines.cascade_12in1 import _fold_nfd_clusters_to_nfc

    alphabet = ["", "а", "б", "в", "г", " "]
    dummy = tmp_path / "t.onnx"
    dummy.write_bytes(b"0")
    meta = OnnxModelMeta(model_id="t", alphabet=alphabet, input_height=32, channels=1, pad_x=4)
    meta_path = tmp_path / "t.typolith-model.json"
    meta_path.write_text(meta.model_dump_json(), encoding="utf-8")

    class _FakeSess:
        def get_inputs(self):
            return [type("I", (), {"name": "x", "shape": [1, 1, 32, None]})()]

        def get_outputs(self):
            return [type("O", (), {"name": "logits"})()]

        def run(self, *_args, **_kwargs):
            return [np.zeros((1, 16, len(alphabet)), dtype=np.float32)]

    monkeypatch.setattr(ort, "InferenceSession", lambda *a, **kw: _FakeSess())
    monkeypatch.setattr("typolith.engines.optical.resolve_companion_student_path", lambda *a, **kw: None)
    monkeypatch.setattr("typolith.engines.optical.resolve_companion_skeptic_path", lambda *a, **kw: None)
    monkeypatch.setattr("typolith.engines.optical.resolve_companion_arbiter_path", lambda *a, **kw: None)
    monkeypatch.setattr("typolith.engines.optical.resolve_companion_gate_path", lambda *a, **kw: None)
    monkeypatch.setattr("typolith.engines.optical.resolve_companion_lexicon_path", lambda *a, **kw: None)
    monkeypatch.setattr("typolith.engines.optical.resolve_char_lm_path", lambda *a, **kw: None)

    eng_stu = OnnxCtcOpticalEngine(dummy, meta_path)
    eng_skep = OnnxCtcOpticalEngine(dummy, meta_path)
    eng_tea = OnnxCtcOpticalEngine(dummy, meta_path)
    eng_tea._student_engine = eng_stu
    eng_tea._skeptic_engine = eng_skep

    # Construct 6-word Student/Skeptic logits where all 6 words have blank_ambiguity / disagreement -> all Stratum B
    words = ["а", "б", "в", "а", "б", "г"]
    t_tot = 72
    stu_logits = np.full((t_tot, len(alphabet)), -6.0, dtype=np.float32)
    skep_logits = np.full((t_tot, len(alphabet)), -6.0, dtype=np.float32)
    for wi, w in enumerate(words):
        t0 = wi * 12 + 2
        idx_c = alphabet.index(w)
        alt_c = 2 if idx_c == 1 else 1
        stu_logits[t0, idx_c] = 4.0
        skep_logits[t0, alt_c] = 4.0  # force disagreement on every word
        if wi < len(words) - 1:
            stu_logits[t0 + 6, alphabet.index(" ")] = 4.0
            skep_logits[t0 + 6, alphabet.index(" ")] = 4.0
    for mat in (stu_logits, skep_logits):
        for t in range(t_tot):
            if np.max(mat[t, 1:]) < 0:
                mat[t, 0] = 4.0

    monkeypatch.setattr(
        eng_stu,
        "_collect_raw_outputs_for_crops",
        lambda items, *_a, **_kw: {ln.id: (stu_logits, None, (0.05, 0.95)) for _, ln in items},
    )
    monkeypatch.setattr(
        eng_skep,
        "_collect_raw_outputs_for_crops",
        lambda items, *_a, **_kw: {ln.id: (skep_logits, None, (0.05, 0.95)) for _, ln in items},
    )

    teacher_calls: list[int] = []
    full_tea_lg = stu_logits.copy()

    def _fake_tea_run(ten: np.ndarray):
        teacher_calls.append(int(ten.shape[-1]))
        return full_tea_lg, None

    monkeypatch.setattr(eng_tea, "_run_teacher_with_enc", _fake_tea_run)
    monkeypatch.setenv("TYPOLITH_DISABLE_MICRO_TTA", "1")
    # Synthetic +4/-6 Student logits intentionally test dense-line Teacher escalation.
    monkeypatch.setenv("TYPOLITH_CASCADE_TIER0", "0")

    page_path = tmp_path / "p.png"
    page_arr = np.full((60, 400, 3), 245, dtype=np.uint8)
    page_arr[20:42, 20:380] = 20  # High contrast ink region so low-contrast dual-view stays off
    page_img = Image.fromarray(page_arr, mode="RGB")
    page_img.save(page_path)
    ln = TextLine(id="l1", baseline=[(10, 42), (390, 42)], polygon=[(10, 10), (390, 10), (390, 50), (10, 50)])
    out_lines = eng_tea.recognize_lines(page_path, [ln], page_image=page_img, restore_scan="off")
    assert len(out_lines) == 1
    # Clean full-line Teacher path runs ONCE without extra span_win recrop calls
    assert len(teacher_calls) == 1
    assert eng_tea.last_cascade_stats is not None
    assert eng_tea.last_cascade_stats["full_line_teacher"] == 1


def test_mondrian_gate_chosen_robust_precedence(tmp_path: Path) -> None:
    gate_rob = tmp_path / "rob.gate.json"
    gate_rob.write_text(
        json.dumps(
            {
                "stratum_a": {"weights": [0.24, 0.24, 0.20, 0.16, 0.10, 0.06]},
                "stratum_b": {"weights": [0.22, 0.16, 0.24, 0.14, 0.12, 0.12]},
                "by_target": {
                    "0.10": {
                        "target_cer_pct": 0.10,
                        "chosen_emp": {"tau_a": 0.05, "tau_b": 0.15},
                        "chosen_ucb95": {"tau_a": 0.01, "tau_b": 0.08},
                        "chosen_robust": {"tau_a": 0.08, "tau_b": 0.20},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    g1 = MondrianConformalGate.from_json(gate_rob, target_cer=0.10)
    assert g1.tau_a == pytest.approx(0.08)
    assert g1.tau_b == pytest.approx(0.20)
    assert g1.used_ucb95 is True

    gate_legacy = tmp_path / "legacy.gate.json"
    gate_legacy.write_text(
        json.dumps(
            {
                "stratum_a": {"weights": [0.24, 0.24, 0.20, 0.16, 0.10, 0.06]},
                "stratum_b": {"weights": [0.22, 0.16, 0.24, 0.14, 0.12, 0.12]},
                "by_target": {
                    "0.10": {
                        "target_cer_pct": 0.10,
                        "chosen_emp": {"tau_a": 0.05, "tau_b": 0.15},
                        "chosen_ucb95": {"tau_a": 0.01, "tau_b": 0.08},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    g2 = MondrianConformalGate.from_json(gate_legacy, target_cer=0.10)
    assert g2.tau_a == pytest.approx(0.01)
    assert g2.tau_b == pytest.approx(0.08)


def test_score_arbiter_candidates_uses_doc_prior_tie_breaker() -> None:
    class _FakeDocPrior:
        def bonus(self, w: str) -> float:
            return 2.0 if w == "благодати" else 0.0

    # When CTC & AED probabilities are tied (both from Teacher N-best without Student/Skeptic preference),
    # doc_prior breaks the tie in favor of the word attested across the book.
    winner, _, _ = score_arbiter_candidates(
        ["благѡдати", "благодати"],
        [-3.0, -3.0],
        ctc_lp_map={"благѡдати": -0.5, "благодати": -0.5},
        tea_win_greedy="",
        stu_win="",
        skep_win="",
        doc_prior=_FakeDocPrior(),
    )
    assert winner == "благодати"


def test_decode_ctc_word_metrics_vectorized_tie_guard_and_blank_amb() -> None:
    alphabet = ["", "а", "б"]
    # Step 0: 'а' peak; Step 1: transition blank next to 'а' (suppressed -> 0.0);
    # Step 2: uncertain blank with competitor 'б' isolated by Step 3 confident blank -> amb > 0.3;
    # Step 4: 'б' peak.
    logits = np.array(
        [
            [-4.0, 5.0, -4.0],   # 0: 'а' peak
            [1.0, 0.8, -5.0],    # 1: blank adjacent to 'а' -> transition suppressed (amb=0.0)
            [0.4, -5.0, 0.3],    # 2: interior uncertain blank (adj=0,0, top2='б') -> amb > 0.3
            [5.0, -5.0, -5.0],   # 3: confident blank separator
            [-4.0, -4.0, 6.0],   # 4: 'б' peak
        ],
        dtype=np.float32,
    )
    dec = decode_ctc_word_metrics(logits, alphabet, blank_index=0, normalize_unicode="NFC", with_beam=False)
    assert dec["text"] == "аб"
    assert len(dec["char_confs"]) == 2
    assert len(dec["char_margins"]) == 2
    assert dec["char_frame_ranges"] == [(0, 0), (4, 4)]
    assert dec["blank_amb_frames"][1] == pytest.approx(0.0)
    assert dec["blank_amb_frames"][2] > 0.3


def test_normalize_profile_script_homoglyphs_belarusian_hist() -> None:
    src = "Киев, 187I, Жураўскі А. I., Вастокава, I. І. Сразнеўскага, XIX ст., Том I., I. Jan"
    fixed = normalize_profile_script_homoglyphs(src, "belarusian-hist")
    assert fixed == "Киев, 1871, Жураўскі А. І., Вастокава, І. І. Сразнеўскага, XIX ст., Том I., I. Jan"
    assert len(fixed) == len(src)
    # Other profiles remain untouched
    assert normalize_profile_script_homoglyphs(src, "cu-synodal") == src
    assert normalize_profile_script_homoglyphs(src, None) == src


def test_int8_engine_skips_auto_coreml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from typolith.engines import optical as opt_mod

    fp32_path = tmp_path / "m.onnx"
    int8_path = tmp_path / "m.int8.onnx"
    fp32_path.write_bytes(b"0" * 1_500_000)
    int8_path.write_bytes(b"0" * 800_000)
    meta_path = tmp_path / "m.typolith-model.json"
    meta_path.write_text(
        json.dumps(
            {
                "model_id": "test_int8",
                "alphabet": ["", "а", " "],
                "prefer_coreml": True,
                "auto_int8_cpu": True,
                "int8_model": "m.int8.onnx",
            }
        ),
        encoding="utf-8",
    )

    class _FakeIO:
        def __init__(self, name: str, shape: list[Any] | None = None) -> None:
            self.name = name
            self.shape = shape or ["N", 1, 48, "W"]

    class _FakeSess:
        def get_inputs(self):
            return [_FakeIO("input")]

        def get_outputs(self):
            return [_FakeIO("logits")]

    monkeypatch.setattr("onnxruntime.get_available_providers", lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr("onnxruntime.InferenceSession", lambda *a, **kw: _FakeSess())
    monkeypatch.setattr(opt_mod.sys, "platform", "darwin")
    monkeypatch.delenv("TYPOLITH_ONNX_USE_COREML", raising=False)
    monkeypatch.delenv("TYPOLITH_ONNX_PRECISION", raising=False)
    opt_mod.clear_optical_session_cache()

    eng_auto = OnnxCtcOpticalEngine(fp32_path, meta_path, power_mode="normal")
    assert eng_auto.precision == "int8"
    assert eng_auto._coreml_enabled is False

    monkeypatch.setenv("TYPOLITH_ONNX_USE_COREML", "1")
    eng_forced = OnnxCtcOpticalEngine(fp32_path, meta_path, power_mode="normal")
    assert eng_forced._coreml_enabled is True


def test_recognize_lines_12in1_normal_matches_quiet_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dummy = tmp_path / "tea.onnx"
    dummy.write_bytes(b"stub")
    alphabet = ["", "а", "б", "в", "г", " "]
    meta_path = tmp_path / "tea.typolith-model.json"
    meta_path.write_text(
        json.dumps(
            {
                "model_id": "tea_par",
                "alphabet": alphabet,
                "input_height": 32,
                "channels": 3,
                "pad_x": 4,
                "width_multiple": 4,
                "prefer_coreml": False,
                "script_profile": "belarusian-hist",
            }
        ),
        encoding="utf-8",
    )

    class _DummyIO:
        def __init__(self, name: str, shape: list[Any] | None = None) -> None:
            self.name = name
            self.shape = shape or ["N", 3, 32, "W"]

    class _FakeSession:
        def get_inputs(self):
            return [_DummyIO("input")]

        def get_outputs(self):
            return [_DummyIO("logits")]

    monkeypatch.setattr("onnxruntime.InferenceSession", lambda *a, **kw: _FakeSession())
    monkeypatch.setattr("typolith.engines.optical.resolve_char_lm_path", lambda *a, **kw: None)

    words = ["а", "б", "в", "г", "а", "б"]
    t_tot = 72
    stu_conf_logits = np.full((t_tot, len(alphabet)), -6.0, dtype=np.float32)
    stu_mod_logits = np.full((t_tot, len(alphabet)), -6.0, dtype=np.float32)
    skep_logits = np.full((t_tot, len(alphabet)), -6.0, dtype=np.float32)
    for wi, w in enumerate(words):
        t0 = wi * 12 + 2
        idx_c = alphabet.index(w)
        stu_conf_logits[t0, idx_c] = 4.0
        if wi in (1, 2, 5):
            # Moderate confidence (<0.97) on selected words so Tier-0 delegates these lines to Skeptic.
            stu_mod_logits[t0, idx_c] = 2.2
            stu_mod_logits[t0, (idx_c + 1) if idx_c + 1 < len(alphabet) else 1] = 0.2
        else:
            stu_mod_logits[t0, idx_c] = 4.0
        # Force adjacent disagreement on words 1 and 2, plus word 5
        skep_logits[t0, (idx_c + 1) if wi in (1, 2, 5) else idx_c] = 4.0
        if wi < len(words) - 1:
            stu_conf_logits[t0 + 6, alphabet.index(" ")] = 4.0
            stu_mod_logits[t0 + 6, alphabet.index(" ")] = 4.0
            skep_logits[t0 + 6, alphabet.index(" ")] = 4.0
    for mat in (stu_conf_logits, stu_mod_logits, skep_logits):
        for t in range(t_tot):
            if np.max(mat[t, 1:]) < 0:
                mat[t, 0] = 4.0

    page_path = tmp_path / "p.png"
    page_img = Image.fromarray(np.full((60, 420, 3), 245, dtype=np.uint8), mode="RGB")
    page_img.save(page_path)
    # l0, l1 are wider (380px -> normalized >= 260) and get ultra-confident Student logits;
    # l2, l3 are narrower (200px -> normalized < 260) and get moderate Student logits.
    lines = [
        TextLine(id="l0", baseline=[(10, 42), (390, 42)], polygon=[(10, 10), (390, 10), (390, 50), (10, 50)]),
        TextLine(id="l1", baseline=[(10, 42), (390, 42)], polygon=[(10, 10), (390, 10), (390, 50), (10, 50)]),
        TextLine(id="l2", baseline=[(10, 42), (210, 42)], polygon=[(10, 10), (210, 10), (210, 50), (10, 50)]),
        TextLine(id="l3", baseline=[(10, 42), (210, 42)], polygon=[(10, 10), (210, 10), (210, 50), (10, 50)]),
    ]

    results_by_mode = {}
    stats_by_mode = {}
    for mode in ("quiet", "normal"):
        eng_stu = OnnxCtcOpticalEngine(dummy, meta_path, power_mode=mode)
        eng_skep = OnnxCtcOpticalEngine(dummy, meta_path, power_mode=mode)
        eng_tea = OnnxCtcOpticalEngine(dummy, meta_path, power_mode=mode)
        eng_tea._student_engine = eng_stu
        eng_tea._skeptic_engine = eng_skep
        monkeypatch.setattr(
            eng_stu,
            "_run_outputs",
            lambda ten: ((stu_conf_logits if ten.shape[-1] >= 260 else stu_mod_logits)[None, :, :], None),
        )
        monkeypatch.setattr(eng_skep, "_run_outputs", lambda ten: (skep_logits[None, :, :], None))
        monkeypatch.setattr(eng_tea, "_run_teacher_with_enc", lambda ten: (stu_conf_logits[None, :, :], None))
        monkeypatch.setenv("TYPOLITH_DISABLE_MICRO_TTA", "1")
        monkeypatch.delenv("TYPOLITH_CASCADE_TIER0", raising=False)
        out_lns = eng_tea.recognize_lines(page_path, lines, page_image=page_img, restore_scan="off")
        results_by_mode[mode] = [(ln.id, ln.text, ln.conf, ln.status) for ln in out_lns]
        stats_by_mode[mode] = dict(eng_tea.last_cascade_stats or {})

    assert results_by_mode["normal"] == results_by_mode["quiet"]
    assert stats_by_mode["normal"] == stats_by_mode["quiet"]
    assert stats_by_mode["normal"]["tier0_skipped_skeptic"] == 2
    assert stats_by_mode["normal"]["teacher_escalated"] == 2


def test_decode_ctc_word_metrics_fast_matches_reference() -> None:
    from typolith.engines.decoder import _to_probs_and_log_probs, _to_probs_only

    rng = np.random.default_rng(20261208)
    alphabet = ["", "а", "б", "\u0306", "и", " "]

    for temp in (1.0, 1.35):
        logits = rng.normal(0.0, 2.5, size=(48, len(alphabet))).astype(np.float32)
        # Inject sharp character peaks, interior blank, boundary blank, and exact tie
        logits[3, 1] = 6.0
        logits[8, 0] = 0.6
        logits[8, 1] = 0.5
        logits[12, 0] = 0.5
        logits[12, 2] = 0.4
        logits[20, 4] = 5.0
        logits[22, 3] = 4.5
        logits[30, 1] = 4.0
        logits[30, 2] = 4.0

        p_only = _to_probs_only(logits, temperature=temp)
        p_ref, lp_ref = _to_probs_and_log_probs(logits, temperature=temp)
        assert np.allclose(p_only, p_ref, atol=1e-6)
        assert np.allclose(np.exp(lp_ref), p_ref, atol=1e-6)

        fast_dec = decode_ctc_word_metrics(logits, alphabet, blank_index=0, temperature=temp, with_beam=False)
        beam_dec = decode_ctc_word_metrics(logits, alphabet, blank_index=0, temperature=temp, with_beam=True)
        assert fast_dec["text"] == beam_dec["text"]
        assert fast_dec["char_frame_ranges"] == beam_dec["char_frame_ranges"]
        assert np.allclose(fast_dec["char_confs"], beam_dec["char_confs"], atol=1e-5)
        assert np.allclose(fast_dec["char_margins"], beam_dec["char_margins"], atol=1e-5)
        assert np.allclose(fast_dec["blank_amb_frames"], beam_dec["blank_amb_frames"], atol=1e-5)

    # Pre-normalized probability input path must also match identically
    probs_in = _make_probs([{1: 0.96}, {0: 0.55, 2: 0.40}, {0: 0.95}, {2: 0.94}], len(alphabet))
    p_pre = _to_probs_only(probs_in, temperature=1.0)
    assert np.allclose(p_pre, probs_in, atol=1e-6)


def test_12in1_tier0_skips_skeptic_and_respects_env_disable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dummy = tmp_path / "tea_t0.onnx"
    dummy.write_bytes(b"stub")
    alphabet = ["", "а", "б", " "]
    meta_path = tmp_path / "tea_t0.typolith-model.json"
    meta_path.write_text(
        json.dumps(
            {
                "model_id": "tea_t0",
                "alphabet": alphabet,
                "input_height": 32,
                "channels": 3,
                "pad_x": 4,
                "width_multiple": 4,
                "prefer_coreml": False,
            }
        ),
        encoding="utf-8",
    )

    class _DummyIO:
        def __init__(self, name: str, shape: list[Any] | None = None) -> None:
            self.name = name
            self.shape = shape or ["N", 3, 32, "W"]

    class _FakeSession:
        def get_inputs(self):
            return [_DummyIO("input")]

        def get_outputs(self):
            return [_DummyIO("logits")]

        def run(self, *_args, **_kwargs):
            return [stu_high[None, :, :]]

    monkeypatch.setattr("onnxruntime.InferenceSession", lambda *a, **kw: _FakeSession())
    monkeypatch.setattr("typolith.engines.optical.resolve_char_lm_path", lambda *a, **kw: None)

    t_tot = 28
    stu_high = np.full((t_tot, len(alphabet)), -6.0, dtype=np.float32)
    stu_uncert = np.full((t_tot, len(alphabet)), -6.0, dtype=np.float32)
    for mat in (stu_high, stu_uncert):
        mat[4, 1] = 4.5
        mat[12, 3] = 4.5
        mat[20, 2] = 4.5
    # Drop confidence on the second line's second word so min_char_conf < 0.97 -> triggers Skeptic
    stu_uncert[20, 2] = 2.0
    stu_uncert[20, 1] = 0.0
    for mat in (stu_high, stu_uncert):
        for t in range(t_tot):
            if np.max(mat[t, 1:]) < 0:
                mat[t, 0] = 4.0

    page_path = tmp_path / "p.png"
    page_img = Image.fromarray(np.full((60, 420, 3), 245, dtype=np.uint8), mode="RGB")
    page_img.save(page_path)
    lines = [
        TextLine(id="hi", baseline=[(10, 42), (390, 42)], polygon=[(10, 10), (390, 10), (390, 50), (10, 50)]),
        TextLine(id="lo", baseline=[(10, 42), (210, 42)], polygon=[(10, 10), (210, 10), (210, 50), (10, 50)]),
    ]

    for env_val, expected_skep_calls, expected_skips in [("1", 1, 1), ("0", 2, 0)]:
        eng_stu = OnnxCtcOpticalEngine(dummy, meta_path, power_mode="normal")
        eng_skep = OnnxCtcOpticalEngine(dummy, meta_path, power_mode="normal")
        eng_tea = OnnxCtcOpticalEngine(dummy, meta_path, power_mode="normal")
        eng_tea._student_engine = eng_stu
        eng_tea._skeptic_engine = eng_skep

        skep_calls: list[int] = []
        monkeypatch.setattr(
            eng_stu,
            "_run_outputs",
            lambda ten: ((stu_high if ten.shape[-1] >= 260 else stu_uncert)[None, :, :], None),
        )

        def _skep_run(ten: np.ndarray):
            skep_calls.append(int(ten.shape[-1]))
            return stu_high[None, :, :], None

        monkeypatch.setattr(eng_skep, "_run_outputs", _skep_run)
        monkeypatch.setattr(eng_tea, "_run_teacher_with_enc", lambda ten: (stu_high[None, :, :], None))
        monkeypatch.setenv("TYPOLITH_DISABLE_MICRO_TTA", "1")
        monkeypatch.setenv("TYPOLITH_CASCADE_TIER0", env_val)

        out = eng_tea.recognize_lines(page_path, lines, page_image=page_img, restore_scan="off")
        assert [ln.text for ln in out] == ["а б", "а б"]
        assert len(skep_calls) == expected_skep_calls
        assert eng_tea.last_cascade_stats is not None
        assert eng_tea.last_cascade_stats["tier0_skipped_skeptic"] == expected_skips


def test_stage_b1_shared_helpers_and_gate_validation() -> None:
    from typolith.engines.cascade_12in1 import (
        MondrianConformalGate,
        assign_book_grouped_folds,
        build_stratum_a_features,
        build_stratum_b_features,
        score_arbiter_candidates,
        should_use_full_line_teacher,
        validate_gate_dict,
    )

    # Critical guard: zero disputed spans NEVER triggers full-line Teacher
    assert not should_use_full_line_teacher(num_spans=2, n_stratum_b=0, line_low_contrast=True, book_m7_active=True)
    assert should_use_full_line_teacher(num_spans=6, n_stratum_b=2, line_low_contrast=False)
    assert should_use_full_line_teacher(num_spans=3, n_stratum_b=1, line_low_contrast=False)
    assert should_use_full_line_teacher(num_spans=6, n_stratum_b=1, line_low_contrast=True)
    assert should_use_full_line_teacher(num_spans=6, n_stratum_b=1, line_low_contrast=False, book_m7_active=True)
    assert not should_use_full_line_teacher(num_spans=6, n_stratum_b=1, line_low_contrast=False, book_m7_active=False)

    # Feature builders return 6 floats cleanly
    ua = build_stratum_a_features({"stu_text": "онъ", "stu_cc": 0.95, "skep_cc": 0.90, "b_amb": 0.1, "m12": 2.0})
    ub = build_stratum_b_features(
        tea_win_cc=0.9,
        tea_win_m12=1.5,
        aed_margin=0.4,
        l2r_disagree=0.0,
        tea_differs_winner=True,
        stu_cc=0.8,
        skep_cc=0.85,
    )
    assert len(ua) == 6 and len(ub) == 6

    # score_arbiter_candidates without AED uses Multi-CTC votes instead of short-circuiting
    win, margin, scored = score_arbiter_candidates(
        ["плохое", "верное"],
        [],
        ctc_lp_map={"плохое": -4.0, "верное": -0.2},
        tea_win_greedy="верное",
        stu_win="верное",
        skep_win="верное",
        stu_cc=0.92,
        skep_cc=0.93,
        use_aed=False,
    )
    assert win == "верное"
    assert margin > 0.0
    assert scored[0][1] == "верное"

    # Book-grouped fold assignment keeps lines of one book together
    words = [
        {"sid": f"bookA_p{i}", "gt": "а", "pred": "а"} for i in range(6)
    ] + [
        {"sid": f"bookB_p{i}", "gt": "б", "pred": "б"} for i in range(6)
    ]
    folds = assign_book_grouped_folds(words, n_folds=4)
    assert len(set(folds[:6])) == 1
    assert len(set(folds[6:])) == 1
    assert folds[0] != folds[6]

    # Gate validation + used_fallback flag
    bad_gate = {
        "stratum_a": {"weights": [0.24, 0.24, 0.20, 0.16, 0.10, 0.06]},
        "stratum_b": {"weights": [0.22, 0.16, 0.24, 0.14, 0.12, 0.12]},
        "by_target": {
            "0.25": {
                "target_cer_pct": 0.25,
                "chosen_robust": None,
                "chosen_ucb95": None,
                "chosen_emp": {"tau_a": 0.0096, "tau_b": 0.05, "dispute_words_pct": 12.0},
            }
        },
    }
    ok_bad, errs_bad = validate_gate_dict(bad_gate, 0.25)
    assert not ok_bad and errs_bad
    assert MondrianConformalGate._from_dict(bad_gate, target_cer=0.25).used_fallback is True

    good_gate = {
        "stratum_a": {"weights": [0.24, 0.24, 0.20, 0.16, 0.10, 0.06]},
        "stratum_b": {"weights": [0.22, 0.16, 0.24, 0.14, 0.12, 0.12]},
        "by_target": {
            "0.25": {
                "target_cer_pct": 0.25,
                "chosen_robust": {"tau_a": 0.08, "tau_b": 0.15, "dispute_words_pct": 10.0},
                "chosen_ucb95": None,
                "chosen_emp": None,
            }
        },
    }
    ok_good, errs_good = validate_gate_dict(good_gate, 0.25)
    assert ok_good and not errs_good
    assert MondrianConformalGate._from_dict(good_gate, target_cer=0.25).used_fallback is False
    # Missing target key triggers fallback flag
    assert MondrianConformalGate._from_dict(good_gate, target_cer=0.50).used_fallback is True


def test_auto_cpu_precision_selector_cache_and_threshold(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typolith.engines.optical import OnnxModelMeta, _select_auto_cpu_precision

    fp32_p = tmp_path / "m.onnx"
    int8_p = tmp_path / "m.int8.onnx"
    fp32_p.write_bytes(b"fp32_bytes_01")
    int8_p.write_bytes(b"int8_bytes_02")
    meta = OnnxModelMeta(model_id="m", alphabet=["", "a", " "], input_height=32, channels=1)
    cache_p = tmp_path / "prec_cache.json"

    monkeypatch.setenv("TYPOLITH_PRECISION_BENCH", "1")
    monkeypatch.setenv("TYPOLITH_PRECISION_CACHE", str(cache_p))

    class _DummyIO:
        def __init__(self, name: str) -> None:
            self.name = name

    class _FakeSess:
        def __init__(self, path: str, **_kw: Any) -> None:
            self.is_int8 = path.endswith(".int8.onnx")

        def get_inputs(self):
            return [_DummyIO("x")]

        def get_outputs(self):
            return [_DummyIO("logits")]

        def run(self, *_args: Any, **_kwargs: Any) -> list[np.ndarray]:
            return [np.zeros((1, 4, 3), dtype=np.float32)]

    monkeypatch.setattr("onnxruntime.InferenceSession", _FakeSess)

    # Simulate slow int8 -> must pick fp32 and cache it
    tick = {"v": 0.0}

    def _perf_slow() -> float:
        tick["v"] += 0.005
        return tick["v"]

    monkeypatch.setattr("typolith.engines.optical.time.perf_counter", _perf_slow)
    assert (
        _select_auto_cpu_precision(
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
    assert cache_p.is_file()

    # Subsequent call hits cache even if InferenceSession raises
    monkeypatch.setattr(
        "onnxruntime.InferenceSession",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("cache missed")),
    )
    assert (
        _select_auto_cpu_precision(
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


def test_cascade_aed_disabled_uses_multictc_lm_scorer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dummy = tmp_path / "tea_noaed.onnx"
    dummy.write_bytes(b"stub")
    aed_stub = tmp_path / "tea_noaed.aed.onnx"
    aed_stub.write_bytes(b"stub_aed")
    alphabet = ["", "а", "б", " "]
    meta_path = tmp_path / "tea_noaed.typolith-model.json"
    meta_path.write_text(
        json.dumps(
            {
                "model_id": "tea_noaed",
                "alphabet": alphabet,
                "input_height": 32,
                "channels": 3,
                "pad_x": 4,
                "width_multiple": 4,
                "prefer_coreml": False,
                "arbiter_model": "tea_noaed.aed.onnx",
            }
        ),
        encoding="utf-8",
    )

    class _DummyIO:
        def __init__(self, name: str) -> None:
            self.name = name
            self.shape = ["N", 3, 32, "W"]

    class _FakeSess:
        def get_inputs(self):
            return [_DummyIO("x")]

        def get_outputs(self):
            return [_DummyIO("logits")]

        def run(self, *_args: Any, **_kwargs: Any) -> list[np.ndarray]:
            return [np.zeros((1, 20, len(alphabet)), dtype=np.float32)]

    monkeypatch.delenv("TYPOLITH_CASCADE_AED", raising=False)
    monkeypatch.delenv("TYPOLITH_DUAL_VIEW_RESTORE", raising=False)
    assert _resolve_cascade_aed_enabled() is False
    assert _resolve_dual_view_restore_enabled() is False

    monkeypatch.setattr("onnxruntime.InferenceSession", lambda *a, **kw: _FakeSess())
    eng_default = OnnxCtcOpticalEngine(dummy, meta_path, power_mode="quiet")
    assert eng_default._arbiter is None
    assert eng_default.runtime_info()["aed_enabled"] is False

    monkeypatch.setenv("TYPOLITH_CASCADE_AED", "0")
    eng = OnnxCtcOpticalEngine(dummy, meta_path, power_mode="quiet")
    assert eng._arbiter is None
    assert eng.runtime_info()["aed_enabled"] is False


def test_clean_full_line_teacher_and_quality_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dummy = tmp_path / "tea_fl.onnx"
    dummy.write_bytes(b"stub")
    alphabet = ["", "а", "б", " "]
    meta_path = tmp_path / "tea_fl.typolith-model.json"
    meta_path.write_text(
        json.dumps(
            {
                "model_id": "tea_fl",
                "alphabet": alphabet,
                "input_height": 32,
                "channels": 3,
                "pad_x": 4,
                "width_multiple": 4,
                "prefer_coreml": False,
            }
        ),
        encoding="utf-8",
    )

    class _DummyIO:
        def __init__(self, name: str) -> None:
            self.name = name
            self.shape = ["N", 3, 32, "W"]

    class _FakeSess:
        def get_inputs(self):
            return [_DummyIO("x")]

        def get_outputs(self):
            return [_DummyIO("logits")]

    monkeypatch.setattr("onnxruntime.InferenceSession", lambda *a, **kw: _FakeSess())
    monkeypatch.setattr("typolith.engines.optical.resolve_char_lm_path", lambda *a, **kw: None)
    monkeypatch.setenv("TYPOLITH_DISABLE_MICRO_TTA", "1")
    monkeypatch.setenv("TYPOLITH_CASCADE_TIER0", "0")

    # 2 words ("а б") that both disagree -> should_use_full_line_teacher is True
    t_tot = 28
    stu_lg = np.full((t_tot, len(alphabet)), -6.0, dtype=np.float32)
    skep_lg = np.full((t_tot, len(alphabet)), -6.0, dtype=np.float32)
    tea_lg = np.full((t_tot, len(alphabet)), -6.0, dtype=np.float32)
    for pos, ch in [(4, 1), (12, 3), (20, 2)]:
        stu_lg[pos, 1 if ch != 3 else 3] = 3.0
        skep_lg[pos, 2 if ch != 3 else 3] = 3.0
        tea_lg[pos, ch] = 4.5
    for mat in (stu_lg, skep_lg, tea_lg):
        for t in range(t_tot):
            if np.max(mat[t, 1:]) < 0:
                mat[t, 0] = 4.0

    eng_stu = OnnxCtcOpticalEngine(dummy, meta_path, power_mode="quiet")
    eng_skep = OnnxCtcOpticalEngine(dummy, meta_path, power_mode="quiet")
    eng_tea = OnnxCtcOpticalEngine(dummy, meta_path, power_mode="quiet")
    eng_tea._student_engine = eng_stu
    eng_tea._skeptic_engine = eng_skep

    stu_calls = 0
    skep_calls = 0
    tea_calls = 0

    def _stu_run(ten: np.ndarray):
        nonlocal stu_calls
        stu_calls += 1
        return stu_lg[None, :, :], None

    def _skep_run(ten: np.ndarray):
        nonlocal skep_calls
        skep_calls += 1
        return skep_lg[None, :, :], None

    def _tea_run(ten: np.ndarray):
        nonlocal tea_calls
        tea_calls += 1
        return tea_lg[None, :, :], None

    monkeypatch.setattr(eng_stu, "_run_outputs", _stu_run)
    monkeypatch.setattr(eng_skep, "_run_outputs", _skep_run)
    monkeypatch.setattr(eng_tea, "_run_teacher_with_enc", _tea_run)
    monkeypatch.setattr(
        "typolith.engines.optical.arbitrate_book_m7_line",
        lambda **kw: (kw["cascade_text"], 0.5),
    )

    page_path = tmp_path / "p_fl.png"
    page_arr = np.full((60, 240, 3), 245, dtype=np.uint8)
    page_arr[20:42, 20:210] = 20
    page_img = Image.fromarray(page_arr, mode="RGB")
    page_img.save(page_path)
    line = TextLine(id="l1", baseline=[(10, 42), (220, 42)], polygon=[(10, 10), (220, 10), (220, 50), (10, 50)])

    # Even with book_m7_context active, Teacher runs ONCE on full line (no span_win, no double call)
    out_fast = eng_tea.recognize_lines(
        page_path,
        [line],
        page_image=page_img,
        restore_scan="off",
        book_m7_context=object(),
        recognition_mode="fast",
    )
    assert out_fast[0].text == "а б"
    assert tea_calls == 1
    assert eng_tea.last_cascade_stats is not None
    assert eng_tea.last_cascade_stats["full_line_teacher"] == 1
    assert eng_tea.last_cascade_stats["m7_arbitrated"] == 1

    # Quality mode bypasses Student & Skeptic completely
    stu_calls = 0
    skep_calls = 0
    tea_calls = 0
    out_qual = eng_tea.recognize_lines(
        page_path,
        [line],
        page_image=page_img,
        restore_scan="off",
        recognition_mode="quality",
    )
    assert out_qual[0].text == "а б"
    assert stu_calls == 0
    assert skep_calls == 0
    assert tea_calls == 1
    assert eng_tea.last_cascade_stats is not None
    assert eng_tea.last_cascade_stats["mode"] == "quality"


def test_cascade_scriptio_continua_titlo_penalty() -> None:
    from typolith.engines.cascade_12in1 import word_structural_penalty

    # Spaced titlos (>= 2 base letters apart) on a long scriptio-continua word stay clean.
    assert word_structural_penalty("г\u0483ивъсѣхьст\u0483ы\u2defі\u0486бцѫ") == 0.0
    # Adjacent titlos are still flagged as a structural anomaly.
    assert word_structural_penalty("Б\u0483г\u0483омыслности") > 0.0


def test_cascade_helpers_preserve_nfd_when_requested() -> None:
    import unicodedata

    from typolith.engines.cascade_12in1 import (
        collect_review_candidates,
        extract_center_char_metrics,
    )

    nfd_word = unicodedata.normalize("NFD", "й")  # "и\u0306" — two code points
    assert len(nfd_word) == 2

    # align_tier1_words keeps decomposed strings and marks identical NFD inputs as agreed.
    stu_dec = {
        "text": nfd_word,
        "char_confs": [0.95, 0.95],
        "char_margins": [3.0, 3.0],
        "char_frame_ranges": [(0, 1), (2, 3)],
        "blank_amb_frames": [0.01] * 8,
        "max_blank_ambiguity": 0.01,
    }
    skep_dec = {
        "text": nfd_word,
        "char_confs": [0.95, 0.95],
        "char_margins": [3.0, 3.0],
        "char_frame_ranges": [(0, 1), (2, 3)],
        "blank_amb_frames": [0.01] * 8,
        "max_blank_ambiguity": 0.01,
    }
    spans = align_tier1_words(stu_dec, skep_dec, normalize_unicode="NFD")
    assert len(spans) == 1
    assert spans[0]["agree"] is True
    assert spans[0]["stu_text"] == nfd_word
    assert len(spans[0]["stu_text"]) == 2

    # NFC("й") and NFD("и\u0306") compare equal in NFC mode.
    stu_nfc = {
        "text": "й",
        "char_confs": [0.9],
        "char_margins": [2.5],
        "char_frame_ranges": [(0, 1)],
        "blank_amb_frames": [0.0] * 4,
        "max_blank_ambiguity": 0.0,
    }
    skep_nfd = {
        "text": nfd_word,
        "char_confs": [0.9, 0.9],
        "char_margins": [2.5, 2.5],
        "char_frame_ranges": [(0, 1), (2, 3)],
        "blank_amb_frames": [0.0] * 4,
        "max_blank_ambiguity": 0.0,
    }
    spans_nfc = align_tier1_words(stu_nfc, skep_nfd, normalize_unicode="NFC")
    assert spans_nfc[0]["agree"] is True

    # extract_center_span returns the decomposed center span in NFD mode.
    center = extract_center_span(
        f"начало {nfd_word} конец",
        "начало",
        "конец",
        nfd_word,
        normalize_unicode="NFD",
    )
    assert center == nfd_word
    assert unicodedata.normalize("NFD", center) == nfd_word

    # extract_center_char_metrics slices per-character confidences over both NFD code points.
    tea_dec = {
        "text": nfd_word,
        "char_confs": [0.91, 0.92],
        "char_margins": [2.0, 2.1],
        "char_frame_ranges": [(0, 1), (2, 3)],
        "blank_amb_frames": [0.0] * 4,
        "max_blank_ambiguity": 0.0,
    }
    _min_c, _min_m, center_confs, _center_margs, center_text = extract_center_char_metrics(
        tea_dec, nfd_word, normalize_unicode="NFD"
    )
    assert len(center_confs) == 2
    assert center_text == nfd_word

    # collect_review_candidates keeps NFD form instead of folding back to NFC "й".
    cands = collect_review_candidates("и", ["й"], normalize_unicode="NFD")
    assert len(cands) == 1
    assert len(cands[0]) == 2
    assert cands[0] == nfd_word
    assert unicodedata.is_normalized("NFD", cands[0])

    # score_arbiter_candidates ranks NFD candidates and preserves the NFD form of the winner.
    winner, _margin, _scored = score_arbiter_candidates(
        [nfd_word, "и"],
        [-2.0, -3.0],
        ctc_lp_map={nfd_word: -0.2, "и": -1.5},
        tea_win_greedy=nfd_word,
        stu_win=nfd_word,
        skep_win=nfd_word,
        normalize_unicode="NFD",
    )
    assert winner == nfd_word
    assert unicodedata.is_normalized("NFD", winner)




