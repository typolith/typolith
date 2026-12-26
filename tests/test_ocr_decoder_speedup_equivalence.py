"""Equivalence tests and local micro-benchmarks for OCR, preprocess, decoder, and style CPU speedups."""

from __future__ import annotations

import json
import math
import time
import unicodedata
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper
from PIL import Image, ImageDraw

from typolith.engines import decoder as dec_mod
from typolith.engines import optical as opt_mod
from typolith.engines import preprocess as pre_mod
from typolith.engines import style_onnx as style_mod
from typolith.engines.decoder import (
    _NEG_INF,
    _apply_word_script_mask_core,
    _ctc_prefix_beam_from_probs,
    _logaddexp,
    _softmax,
    _to_probs_and_log_probs,
    alphabet_script_count,
    apply_word_script_logit_mask,
    selective_ctc_decode_detailed,
)
from typolith.engines.optical import (
    OnnxModelMeta,
    _u8_percentile_linear,
    load_optical_engine,
    prepare_onnx_line_tensor,
)
from typolith.engines.preprocess import build_neighbor_aware_crops, dewarp_baseline_crop
from typolith.engines.style_onnx import preprocess_line_strip
from typolith.ir.models import TextLine


def _make_multiscript_alphabet(n_cyr: int = 120, n_lat: int = 120, n_grc: int = 100) -> list[str]:
    """Build a realistic ~370-symbol NFD multilingual alphabet (Cyrillic + Latin + Greek + marks + punct)."""
    alpha = [""]
    cyr_base = [chr(c) for c in range(0x0410, 0x0450)] + [chr(c) for c in range(0x0460, 0x0490)]
    lat_base = [chr(c) for c in range(0x0041, 0x005B)] + [chr(c) for c in range(0x0061, 0x007B)] + [
        chr(c) for c in range(0x00C0, 0x0110)
    ]
    grc_base = [chr(c) for c in range(0x0391, 0x03CE)] + [chr(c) for c in range(0x1F00, 0x1F40)]
    for ch in cyr_base[:n_cyr]:
        alpha.append(unicodedata.normalize("NFD", ch))
    for ch in lat_base[:n_lat]:
        alpha.append(unicodedata.normalize("NFD", ch))
    for ch in grc_base[:n_grc]:
        alpha.append(unicodedata.normalize("NFD", ch))
    alpha.extend([" ", ".", ",", ":", ";", "-", "(", ")", "0", "1", "2", "\u0301", "\u0300", "\u0306", "\u0483"])
    return alpha


def _ref_alphabet_script_count(alphabet: list[str], blank_index: int = 0) -> int:
    cyr: set[str] = set()
    lat: set[str] = set()
    grc: set[str] = set()
    for idx, tok in enumerate(alphabet):
        if idx == blank_index:
            continue
        norm = unicodedata.normalize("NFC", str(tok))
        for ch in norm:
            cat = unicodedata.category(ch)
            if cat in ("Mn", "Me") or not cat.startswith("L"):
                continue
            if dec_mod._is_cyrillic_char(ch):
                cyr.add(ch)
            elif dec_mod._is_latin_char(ch):
                lat.add(ch)
            elif dec_mod._is_greek_char(ch):
                grc.add(ch)
    return int(len(cyr) >= 3) + int(len(lat) >= 3) + int(len(grc) >= 3)


def _ref_apply_word_script_logit_mask(
    logits: np.ndarray,
    alphabet: list[str],
    *,
    blank_index: int = 0,
    threshold: float = 0.68,
) -> np.ndarray:
    if threshold <= 0.0:
        return logits
    arr_in = np.asarray(logits, dtype=np.float32)
    if arr_in.size == 0:
        return logits
    if _ref_alphabet_script_count(alphabet, blank_index=blank_index) < 2:
        return logits
    if arr_in.ndim == 3:
        if arr_in.shape[0] != 1:
            return logits
        arr = arr_in[0]
        out_shape = arr_in.shape
    elif arr_in.ndim == 2:
        arr = arr_in
        out_shape = None
    else:
        return logits
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        return logits

    n_classes = int(arr.shape[1])
    cyr_idx: list[int] = []
    lat_idx: list[int] = []
    grc_idx: list[int] = []
    sep_idx: list[int] = []
    for idx, tok in enumerate(alphabet):
        if idx == blank_index or idx >= n_classes:
            continue
        norm = unicodedata.normalize("NFC", str(tok))
        if not norm:
            continue
        ch = norm[0]
        cat = unicodedata.category(ch)
        if cat in ("Mn", "Me"):
            continue
        if cat.startswith("L"):
            if dec_mod._is_cyrillic_char(ch):
                cyr_idx.append(idx)
            elif dec_mod._is_latin_char(ch):
                lat_idx.append(idx)
            elif dec_mod._is_greek_char(ch):
                grc_idx.append(idx)
            continue
        if ch.isspace() or ch.isdigit() or cat.startswith(("P", "S", "Z")):
            sep_idx.append(idx)

    letter_idx = cyr_idx + lat_idx + grc_idx
    if not letter_idx:
        return logits
    letter_set = set(letter_idx)
    sep_set = set(sep_idx)

    probs = _softmax(arr)
    argmax = np.argmax(probs, axis=-1)
    t_len = int(arr.shape[0])
    out = arr.copy()

    spans: list[tuple[int, int]] = []
    span_start = 0
    for t in range(t_len):
        if int(argmax[t]) in sep_set:
            if t > span_start:
                spans.append((span_start, t))
            span_start = t + 1
    if span_start < t_len:
        spans.append((span_start, t_len))

    for t0, t1 in spans:
        runs: list[int] = []
        t = t0
        while t < t1:
            cls = int(argmax[t])
            if cls not in letter_set:
                t += 1
                continue
            runs.append(cls)
            t += 1
            while t < t1 and int(argmax[t]) == cls:
                t += 1
        if len(runs) < 2:
            continue
        word_chars: list[str] = []
        for cls in runs:
            tok = unicodedata.normalize("NFC", str(alphabet[cls]))
            if tok:
                word_chars.append(tok[0])
        if dec_mod._ROMAN_WORD_RE.match("".join(word_chars)):
            continue
        letter_frames = [ft for ft in range(t0, t1) if int(argmax[ft]) in letter_set]
        if not letter_frames:
            continue
        frame_probs = probs[np.asarray(letter_frames, dtype=np.int64)]
        s_cyr = float(frame_probs[:, cyr_idx].sum()) if cyr_idx else 0.0
        s_lat = float(frame_probs[:, lat_idx].sum()) if lat_idx else 0.0
        s_grc = float(frame_probs[:, grc_idx].sum()) if grc_idx else 0.0
        s_tot = s_cyr + s_lat + s_grc
        if s_tot <= 0.0:
            continue
        scores = (s_cyr, s_lat, s_grc)
        s_max = max(scores)
        if (s_max / s_tot) < threshold:
            continue
        dom = scores.index(s_max)
        other_idx: list[int] = []
        for s_i, idxs in enumerate((cyr_idx, lat_idx, grc_idx)):
            if s_i != dom:
                other_idx.extend(idxs)
        if not other_idx:
            continue
        out[t0:t1, other_idx] = -1e9

    if out_shape is not None:
        return out.reshape(out_shape).astype(np.float32, copy=False)
    return out.astype(np.float32, copy=False)


def _ref_ctc_prefix_beam_from_probs(
    probs: np.ndarray,
    log_probs: np.ndarray,
    alphabet: list[str],
    *,
    blank_index: int = 0,
    normalize_unicode: str = "NFC",
    beam_width: int = 12,
    top_k_per_step: int = 8,
    blank_skip_prob: float = 0.995,
) -> list[tuple[str, float]]:
    if probs.ndim != 2 or probs.shape[0] == 0:
        return []
    t_steps, num_classes = log_probs.shape
    beam: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, _NEG_INF)}
    top_k = max(1, min(int(top_k_per_step), max(1, num_classes - 1)))
    frame_argmax = np.argmax(probs, axis=-1)
    frame_max = probs[np.arange(t_steps), frame_argmax]

    for t in range(t_steps):
        p_b_step = float(probs[t, blank_index])
        lp_row = log_probs[t]
        lp_blank = float(lp_row[blank_index])

        s_top = int(frame_argmax[t])
        if p_b_step >= blank_skip_prob and s_top == blank_index:
            next_beam: dict[tuple[int, ...], tuple[float, float]] = {}
            for prefix, (p_b, p_nb) in beam.items():
                next_beam[prefix] = (_logaddexp(p_b, p_nb) + lp_blank, _NEG_INF)
            beam = next_beam
            continue

        if s_top != blank_index and float(frame_max[t]) >= blank_skip_prob:
            cand_indices = [s_top]
        elif num_classes - 1 <= top_k:
            cand_indices = [idx for idx in range(num_classes) if idx != blank_index]
        else:
            top_indices = np.argpartition(lp_row, -min(num_classes, top_k + 1))[-(top_k + 1) :]
            cand_indices = [int(i) for i in top_indices if int(i) != blank_index]
            cand_indices.sort(key=lambda i: float(lp_row[i]), reverse=True)
            cand_indices = cand_indices[:top_k]

        next_beam = {}
        for prefix, (p_b, p_nb) in beam.items():
            nb_b, nb_nb = next_beam.get(prefix, (_NEG_INF, _NEG_INF))
            nb_b = _logaddexp(nb_b, _logaddexp(p_b, p_nb) + lp_blank)
            next_beam[prefix] = (nb_b, nb_nb)

            last_tok = prefix[-1] if prefix else -1
            p_total_prefix = _logaddexp(p_b, p_nb)
            for s in cand_indices:
                lp_s = float(lp_row[s])
                if lp_s < -14.0:
                    continue
                if s == last_tok:
                    cur_b, cur_nb = next_beam.get(prefix, (_NEG_INF, _NEG_INF))
                    next_beam[prefix] = (cur_b, _logaddexp(cur_nb, p_nb + lp_s))
                    n_pref = prefix + (s,)
                    ext_b, ext_nb = next_beam.get(n_pref, (_NEG_INF, _NEG_INF))
                    next_beam[n_pref] = (ext_b, _logaddexp(ext_nb, p_b + lp_s))
                else:
                    n_pref = prefix + (s,)
                    ext_b, ext_nb = next_beam.get(n_pref, (_NEG_INF, _NEG_INF))
                    next_beam[n_pref] = (ext_b, _logaddexp(ext_nb, p_total_prefix + lp_s))

        if len(next_beam) > beam_width:
            ranked = sorted(
                next_beam.items(),
                key=lambda kv: _logaddexp(kv[1][0], kv[1][1]),
                reverse=True,
            )[:beam_width]
            beam = dict(ranked)
        else:
            beam = next_beam

    merged: dict[str, float] = {}
    for prefix, (p_b, p_nb) in beam.items():
        score = _logaddexp(p_b, p_nb)
        chars: list[str] = []
        for cls_idx in prefix:
            if 0 <= cls_idx < len(alphabet):
                tok = alphabet[cls_idx]
                if tok:
                    chars.append(tok)
        text = unicodedata.normalize(normalize_unicode, "".join(chars))
        prev = merged.get(text)
        if prev is None or score > prev:
            merged[text] = score

    return sorted(merged.items(), key=lambda item: item[1], reverse=True)


def _ref_preprocess_line_strip(
    crop: Image.Image,
    *,
    target_height: int = 48,
    width_multiple: int = 8,
    norm_mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
    norm_std: tuple[float, float, float] = (0.5, 0.5, 0.5),
) -> tuple[np.ndarray, int, int, int, int]:
    rgb_img = crop.convert("RGB")
    orig_w, orig_h = rgb_img.size
    scale = float(target_height) / float(orig_h)
    new_w = max(8, int(round(orig_w * scale)))
    resized = rgb_img.resize((new_w, target_height), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.uint8)

    bg_sample = arr[::2, ::2] if (arr.shape[0] * arr.shape[1] > 4096) else arr
    bg_rgb = np.percentile(bg_sample.reshape(-1, 3), 82.0, axis=0)
    bg_u8 = np.clip(np.rint(bg_rgb), 0, 255).astype(np.uint8)

    padded_w = max(32, ((new_w + width_multiple - 1) // width_multiple) * width_multiple)
    canvas = np.empty((target_height, padded_w, 3), dtype=np.uint8)
    canvas[:, :, :] = bg_u8[None, None, :]
    canvas[:, :new_w, :] = arr

    arr_i = arr.astype(np.int16)
    r, g, b = arr_i[:, :, 0], arr_i[:, :, 1], arr_i[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    bg_lum = float(0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2])
    red_ink = (r - np.maximum(g, b) > 28) & (r > 90)
    dark_ink = lum < (bg_lum - 30.0)
    col_ink = np.any(red_ink | dark_ink, axis=0)
    ink_cols = np.flatnonzero(col_ink)
    if ink_cols.size >= 2:
        ink_left = int(ink_cols[0])
        ink_right = int(ink_cols[-1]) + 1
    else:
        ink_left = 0
        ink_right = new_w

    mean_arr = np.asarray(norm_mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(norm_std, dtype=np.float32).reshape(1, 1, 3)
    norm = (canvas.astype(np.float32) / 255.0 - mean_arr) / np.maximum(std_arr, 1e-6)
    tensor = np.transpose(norm, (2, 0, 1))[None, :, :, :].copy()
    return tensor, new_w, padded_w, ink_left, ink_right


def _make_realistic_logits(rng: np.random.Generator, t_len: int, alpha: list[str]) -> np.ndarray:
    n_cls = len(alpha)
    logits = rng.normal(-4.0, 0.8, size=(t_len, n_cls)).astype(np.float32)
    # Place blank-dominated stretches and strong Cyrillic/Latin/Greek word spans separated by spaces
    space_idx = alpha.index(" ")
    t = 0
    while t < t_len:
        # Blank stretch
        for _ in range(min(4, t_len - t)):
            logits[t, 0] = 6.0
            t += 1
        if t >= t_len:
            break
        # Word of 3-6 tokens
        w_len = int(rng.integers(3, 7))
        script_start = int(rng.choice([1, 121, 241]))
        for _ in range(min(w_len, t_len - t)):
            cls = min(n_cls - 1, script_start + int(rng.integers(0, 20)))
            logits[t, cls] = float(rng.uniform(4.0, 8.0))
            logits[t, min(n_cls - 1, cls + 1)] = float(rng.uniform(0.5, 3.8))
            t += 1
        if t < t_len:
            logits[t, space_idx] = 7.0
            t += 1
    return logits


def test_alphabet_script_count_and_mask_equivalence_and_speedup() -> None:
    rng = np.random.default_rng(42)
    alpha = _make_multiscript_alphabet()

    assert alphabet_script_count(alpha) == _ref_alphabet_script_count(alpha) == 3
    assert alphabet_script_count(["", "а", "б", "в", "г"]) == 1
    assert alphabet_script_count(["", "а", "б", "в", "a", "b", "c"]) == 2
    assert alphabet_script_count(["", "а", "б", "в", "a", "b", "c"], blank_index=1) == 1

    # Equivalence on 2D, 3D, Roman numerals, mixed-script, temp!=1, and prob inputs
    logits_batch = [_make_multiscript_alphabet()]
    del logits_batch
    test_cases = [_make_realistic_logits(rng, 120, alpha) for _ in range(12)]
    # Force a Roman numeral word "XVI"
    roman_lg = np.full((12, len(alpha)), -5.0, dtype=np.float32)
    for t, ch in enumerate(["X", "V", "I"]):
        roman_lg[t * 2 + 1, alpha.index(ch)] = 8.0
        roman_lg[t * 2, 0] = 8.0
    test_cases.append(roman_lg)
    # 3D input
    test_cases.append(test_cases[0][None, :, :])

    for lg in test_cases:
        ref = _ref_apply_word_script_logit_mask(lg, alpha, threshold=0.68)
        got = apply_word_script_logit_mask(lg, alpha, threshold=0.68)
        assert got.shape == ref.shape
        np.testing.assert_array_equal(got, ref)

        if lg.ndim == 2:
            ref_p, ref_lp = _to_probs_and_log_probs(ref, temperature=1.0)
            got_arr, got_p, got_lp = _apply_word_script_mask_core(
                lg, alpha, threshold=0.68, compute_log_probs=True, temperature=1.0
            )
            np.testing.assert_array_equal(got_arr, ref)
            assert got_p is not None and got_lp is not None
            np.testing.assert_allclose(got_p, ref_p, atol=1e-6)
            np.testing.assert_allclose(got_lp, ref_lp, atol=1e-6)

            # Temperature != 1.0 fallback exact match
            ref_pt, ref_lpt = _to_probs_and_log_probs(ref, temperature=1.3)
            _, got_pt, got_lpt = _apply_word_script_mask_core(
                lg, alpha, threshold=0.68, compute_log_probs=True, temperature=1.3
            )
            assert got_pt is not None and got_lpt is not None
            np.testing.assert_allclose(got_pt, ref_pt, atol=1e-6)
            np.testing.assert_allclose(got_lpt, ref_lpt, atol=1e-6)

    # Probability input edge case
    prob_in = _softmax(test_cases[0][:24])
    ref_p_out = _ref_apply_word_script_logit_mask(prob_in, alpha, threshold=0.68)
    got_p_arr, got_p_p, got_p_lp = _apply_word_script_mask_core(
        prob_in, alpha, threshold=0.68, compute_log_probs=True, temperature=1.0
    )
    np.testing.assert_array_equal(got_p_arr, ref_p_out)
    ref_pp, ref_plp = _to_probs_and_log_probs(ref_p_out, temperature=1.0)
    assert got_p_p is not None and got_p_lp is not None
    np.testing.assert_allclose(got_p_p, ref_pp, atol=1e-6)
    np.testing.assert_allclose(got_p_lp, ref_plp, atol=1e-6)

    # Benchmark: 80 realistic lines through fast-path
    lines_80 = [_make_realistic_logits(rng, 160, alpha) for _ in range(80)]
    t0 = time.perf_counter()
    for lg in lines_80:
        r = _ref_apply_word_script_logit_mask(lg, alpha, threshold=0.68)
        _to_probs_and_log_probs(r, temperature=1.0)
    t_ref = (time.perf_counter() - t0) * 1000.0

    # Warm cache
    _apply_word_script_mask_core(lines_80[0], alpha, threshold=0.68, compute_log_probs=True)
    t1 = time.perf_counter()
    for lg in lines_80:
        _apply_word_script_mask_core(lg, alpha, threshold=0.68, compute_log_probs=True)
    t_opt = (time.perf_counter() - t1) * 1000.0
    print(f"\n[bench] script_mask+softmax (80x160x{len(alpha)}): ref={t_ref:.2f}ms opt={t_opt:.2f}ms speedup={t_ref / max(t_opt, 1e-6):.2f}x")
    assert t_opt < t_ref


def test_ctc_prefix_beam_equivalence_and_speedup() -> None:
    rng = np.random.default_rng(123)
    alpha_small = ["", "а", "б", "в", "г", " "]
    alpha_full = _make_multiscript_alphabet()

    cases: list[tuple[str, np.ndarray, list[str], int, int]] = []
    # Random logits
    cases.append(("rand_small", rng.normal(0.0, 1.5, (40, len(alpha_small))).astype(np.float32), alpha_small, 12, 8))
    cases.append(("rand_full", rng.normal(-1.0, 1.8, (60, len(alpha_full))).astype(np.float32), alpha_full, 12, 8))
    # Realistic peaked with long blank stretches (p_blank > 0.999)
    peaked = np.full((120, len(alpha_full)), -10.0, dtype=np.float32)
    peaked[:, 0] = 6.0  # blank ~0.9999+
    for t in (10, 11, 25, 26, 27, 60, 61, 90):
        peaked[t, 0] = -4.0
        peaked[t, 1] = 2.0
        peaked[t, 2] = 1.9
        peaked[t, 3] = 1.5
    # Peaked non-blank frame
    peaked[40, 0] = -10.0
    peaked[40, 5] = 8.0
    cases.append(("peaked_blanks", peaked, alpha_full, 12, 8))
    # All blanks
    all_blank = np.full((30, len(alpha_small)), -10.0, dtype=np.float32)
    all_blank[:, 0] = 8.0
    cases.append(("all_blank", all_blank, alpha_small, 8, 5))
    # Single frame & empty
    cases.append(("single_frame", rng.normal(0.0, 2.0, (1, len(alpha_small))).astype(np.float32), alpha_small, 8, 5))
    cases.append(("empty", np.zeros((0, len(alpha_small)), dtype=np.float32), alpha_small, 8, 5))
    # Repeat same token without vs with blank
    rep_lg = np.full((8, len(alpha_small)), -10.0, dtype=np.float32)
    for t, c in enumerate([1, 1, 0, 1, 2, 2, 2, 0]):
        rep_lg[t, c] = 5.0
    rep_lg[2, 1] = 4.6
    cases.append(("repeats", rep_lg, alpha_small, 10, 5))

    for name, lg, alpha, bw, tk in cases:
        if lg.shape[0] == 0:
            assert _ctc_prefix_beam_from_probs(lg, lg, alpha, beam_width=bw, top_k_per_step=tk) == []
            continue
        probs, log_probs = _to_probs_and_log_probs(lg, temperature=1.0)
        ref = _ref_ctc_prefix_beam_from_probs(probs, log_probs, alpha, beam_width=bw, top_k_per_step=tk)
        # Exclude zero-probability phantom prefixes (-1e30) produced when extending a -inf branch
        ref = [(txt, sc) for txt, sc in ref if sc > _NEG_INF * 0.5]
        got = _ctc_prefix_beam_from_probs(probs, log_probs, alpha, beam_width=bw, top_k_per_step=tk)
        assert len(got) == len(ref), f"{name}: len mismatch {len(got)} vs {len(ref)}"
        for (rt, rs), (gt, gs) in zip(ref, got):
            assert gt == rt, f"{name}: text mismatch {gt!r} vs {rt!r}"
            assert math.isclose(gs, rs, rel_tol=1e-5, abs_tol=1e-5), f"{name}: score mismatch {gs} vs {rs}"

    # Verify selective_ctc_decode_detailed end-to-end works cleanly in all modes
    for mode in ("greedy", "auto", "beam"):
        res = selective_ctc_decode_detailed(peaked, alpha_full, mode=mode)
        assert isinstance(res.text, str)

    # Benchmark on 30 realistic ambiguous lines
    bench_lines = [_to_probs_and_log_probs(_make_realistic_logits(rng, 140, alpha_full)) for _ in range(30)]
    t0 = time.perf_counter()
    for p, lp in bench_lines:
        _ref_ctc_prefix_beam_from_probs(p, lp, alpha_full, beam_width=12, top_k_per_step=8)
    t_ref = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    for p, lp in bench_lines:
        _ctc_prefix_beam_from_probs(p, lp, alpha_full, beam_width=12, top_k_per_step=8)
    t_opt = (time.perf_counter() - t1) * 1000.0
    print(f"[bench] ctc_prefix_beam (30x140x{len(alpha_full)}): ref={t_ref:.2f}ms opt={t_opt:.2f}ms speedup={t_ref / max(t_opt, 1e-6):.2f}x")
    assert t_opt < t_ref


def test_dewarp_baseline_crop_cv2_and_fallback_equivalence(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(7)
    arr = rng.integers(20, 240, size=(160, 420, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")

    curved = TextLine(
        id="curved",
        polygon=[(20, 40), (210, 24), (400, 44), (400, 88), (210, 68), (20, 84)],
        baseline=[(20, 74), (120, 62), (210, 56), (300, 64), (400, 76)],
    )
    straight = TextLine(
        id="straight",
        polygon=[(20, 90), (400, 90), (400, 120), (20, 120)],
        baseline=[(20, 115), (400, 115)],
    )

    # Pure-NumPy fallback reference
    orig_cv2 = pre_mod._cv2
    monkeypatch.setattr(pre_mod, "_cv2", None)
    fb_img, fb_applied = dewarp_baseline_crop(img, curved, pad_x=10)
    assert fb_applied is True
    st_img, st_applied = dewarp_baseline_crop(img, straight, pad_x=10)
    assert st_applied is False
    assert isinstance(st_img, Image.Image)

    # Verify cv2.remap contract (either real cv2 if installed, or strict reference shim)
    if orig_cv2 is not None:
        monkeypatch.setattr(pre_mod, "_cv2", orig_cv2)
        cv_img, cv_applied = dewarp_baseline_crop(img, curved, pad_x=10)
    else:
        called: list[tuple[str, int, int]] = []

        class _FakeCv2:
            INTER_LINEAR = 1
            BORDER_REPLICATE = 1

            @staticmethod
            def remap(src: np.ndarray, map_x: np.ndarray, map_y: np.ndarray, interp: int, borderMode: int) -> np.ndarray:
                assert src.flags["C_CONTIGUOUS"]
                assert map_x.flags["C_CONTIGUOUS"] and map_x.dtype == np.float32
                assert map_y.flags["C_CONTIGUOUS"] and map_y.dtype == np.float32
                called.append(("remap", interp, borderMode))
                h, w = src.shape[:2]
                x = np.clip(map_x, 0.0, float(w - 1))
                y = np.clip(map_y, 0.0, float(h - 1))
                x0 = np.floor(x).astype(np.int32)
                y0 = np.floor(y).astype(np.int32)
                x1 = np.minimum(x0 + 1, w - 1)
                y1 = np.minimum(y0 + 1, h - 1)
                wx = (x - x0)[:, :, None]
                wy = (y - y0)[:, :, None]
                f = src.astype(np.float32)
                out = (
                    f[y0, x0] * (1.0 - wx) * (1.0 - wy)
                    + f[y0, x1] * wx * (1.0 - wy)
                    + f[y1, x0] * (1.0 - wx) * wy
                    + f[y1, x1] * wx * wy
                )
                return np.clip(np.rint(out), 0, 255).astype(np.uint8)

        monkeypatch.setattr(pre_mod, "_cv2", _FakeCv2)
        cv_img, cv_applied = dewarp_baseline_crop(img, curved, pad_x=10)
        assert called == [("remap", 1, 1)]

    assert cv_applied is True
    fb_arr = np.asarray(fb_img, dtype=np.int16)
    cv_arr = np.asarray(cv_img, dtype=np.int16)
    assert fb_arr.shape == cv_arr.shape
    diff = np.abs(fb_arr - cv_arr)
    assert int(diff.max()) <= 1
    assert float(diff.mean()) < 0.1


def test_build_neighbor_aware_crops_separator_skip(monkeypatch: pytest.MonkeyPatch) -> None:
    arr = np.full((120, 400, 3), 240, dtype=np.uint8)
    arr[:, 198:202] = 20
    img = Image.fromarray(arr, mode="RGB")
    lines = [
        TextLine(id="l1", polygon=[(20, 30), (180, 30), (180, 60), (20, 60)], baseline=[(20, 55), (180, 55)]),
        TextLine(id="l2", polygon=[(220, 30), (380, 30), (380, 60), (220, 60)], baseline=[(220, 55), (380, 55)]),
    ]
    calls = 0

    def _spy(rgb_image: Image.Image, lns: list[TextLine]) -> list[tuple[int, int, int, int]]:
        nonlocal calls
        calls += 1
        return []

    monkeypatch.setattr(pre_mod, "detect_ink_vertical_rules", _spy)
    seps = [(198, 0, 202, 120)]

    # Explicit separator_boxes + erase_separators=False must NOT run detect_ink_vertical_rules
    build_neighbor_aware_crops(img, lines, separator_boxes=seps, erase_separators=False, dewarp=False)
    assert calls == 0

    # Explicit separator_boxes + detect_ink_rules=False must NOT run detect_ink_vertical_rules
    build_neighbor_aware_crops(img, lines, separator_boxes=seps, erase_separators=True, detect_ink_rules=False, dewarp=False)
    assert calls == 0

    # Default separator_boxes=None preserves original behavior
    build_neighbor_aware_crops(img, lines, separator_boxes=None, dewarp=False)
    assert calls == 1


def test_prepare_tensor_edge_bg_equivalence_and_speedup() -> None:
    rng = np.random.default_rng(99)
    # Unit test _u8_percentile_linear across quantiles and shapes
    for shape in ((1,), (7,), (80, 600), (48, 319)):
        u8 = rng.integers(0, 256, size=shape, dtype=np.uint8)
        for q in (0.0, 20.0, 50.0, 80.0, 82.0, 100.0):
            ref_q = float(np.percentile(u8, q))
            got_q = _u8_percentile_linear(u8, q)
            assert math.isclose(got_q, ref_q, abs_tol=1e-9), f"{shape} q={q}: {got_q} vs {ref_q}"

    for channels in (1, 3):
        for invert in (False, True):
            meta = OnnxModelMeta(
                model_id="test",
                alphabet=["", "a", "b"],
                input_height=80,
                channels=channels,
                mean=0.5,
                std=0.5,
                invert=invert,
                pad_x=4,
                pad_y=2,
                width_multiple=16,
                pad_mode="edge_bg",
                input_layout="NCHW",
                max_width=2048,
            )
            arr = rng.integers(0, 256, size=(80, 513, 3), dtype=np.uint8)
            crop = Image.fromarray(arr, mode="RGB")

            got = prepare_onnx_line_tensor(crop, meta, rubric_preprocess="off", restore_scan="off")

            mode = "L" if channels == 1 else "RGB"
            converted = crop.convert(mode)
            target_w = max(8, min(meta.max_width, int(round(converted.size[0] * (80.0 / converted.size[1])))))
            resized = converted.resize((target_w, 80), Image.Resampling.BILINEAR)
            ref_arr = np.asarray(resized, dtype=np.float32) / 255.0
            if invert:
                ref_arr = 1.0 - ref_arr
            ref_arr = (ref_arr - 0.5) / 0.5
            q = 20.0 if invert else 80.0
            rem = (target_w + 8) % 16
            right_extra = (16 - rem) if rem else 0
            if channels == 1:
                fill_val = float(np.percentile(ref_arr, q))
                ref = np.pad(ref_arr, ((2, 2), (4, 4 + right_extra)), mode="constant", constant_values=fill_val)[None, None, :, :]
            else:
                bg_vec = np.percentile(ref_arr.reshape(-1, 3), q, axis=0).astype(np.float32)
                ref = np.empty((84, target_w + 8 + right_extra, 3), dtype=np.float32)
                ref[:, :, :] = bg_vec[None, None, :]
                ref[2:82, 4 : 4 + target_w, :] = ref_arr
                ref = np.transpose(ref, (2, 0, 1))[None, :, :, :]

            assert got.shape == ref.shape
            np.testing.assert_allclose(got, ref, atol=1e-5)

    # Benchmark edge_bg percentile calculation over 80 realistic crops
    crops_u8 = [rng.integers(0, 256, size=(80, 600, 3), dtype=np.uint8) for _ in range(80)]
    crops_f = [c.astype(np.float32) / np.float32(255.0) for c in crops_u8]
    t0 = time.perf_counter()
    for cf in crops_f:
        np.percentile(cf.reshape(-1, 3), 80.0, axis=0)
    t_ref = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    for cu in crops_u8:
        [_u8_percentile_linear(cu[:, :, c], 80.0) for c in range(3)]
    t_opt = (time.perf_counter() - t1) * 1000.0
    print(f"[bench] edge_bg p80 (80x80x600x3): ref={t_ref:.2f}ms opt={t_opt:.2f}ms speedup={t_ref / max(t_opt, 1e-6):.2f}x")
    assert t_opt < t_ref


def test_style_preprocess_line_strip_equivalence_and_speedup() -> None:
    rng = np.random.default_rng(2026)
    crops: list[Image.Image] = []
    # Small crop (<=4096 px)
    small = np.full((32, 80, 3), (242, 236, 220), dtype=np.uint8)
    small[8:24, 15:65] = (30, 28, 25)
    crops.append(Image.fromarray(small, mode="RGB"))
    # Large crop with black + cinnabar ink
    large = np.full((64, 620, 3), (240, 232, 212), dtype=np.uint8)
    large[16:48, 30:140] = (195, 38, 34)
    large[16:48, 220:570] = (28, 26, 24)
    crops.append(Image.fromarray(large, mode="RGB"))
    # Grayscale L mode crop
    crops.append(Image.fromarray(large, mode="RGB").convert("L"))
    # Blank page crop (no ink span)
    crops.append(Image.fromarray(np.full((48, 300, 3), (245, 245, 245), dtype=np.uint8), mode="RGB"))
    # Random noisy crops
    for _ in range(6):
        crops.append(Image.fromarray(rng.integers(0, 256, size=(52, 410, 3), dtype=np.uint8), mode="RGB"))

    for crop in crops:
        ref_t, ref_nw, ref_pw, ref_il, ref_ir = _ref_preprocess_line_strip(crop)
        got_t, got_nw, got_pw, got_il, got_ir = preprocess_line_strip(crop)
        assert (got_nw, got_pw, got_il, got_ir) == (ref_nw, ref_pw, ref_il, ref_ir)
        assert got_t.shape == ref_t.shape and got_t.dtype == np.float32
        np.testing.assert_allclose(got_t, ref_t, atol=1e-5)

    # Benchmark 80 realistic crops
    bench_crops = [
        Image.fromarray(rng.integers(180, 250, size=(56, 560, 3), dtype=np.uint8), mode="RGB")
        for _ in range(80)
    ]
    for c in bench_crops[:20]:
        ImageDraw.Draw(c).rectangle((30, 12, 480, 40), fill=(32, 28, 26))

    t0 = time.perf_counter()
    for c in bench_crops:
        _ref_preprocess_line_strip(c)
    t_ref = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    for c in bench_crops:
        preprocess_line_strip(c)
    t_opt = (time.perf_counter() - t1) * 1000.0
    print(f"[bench] style preprocess_line_strip (80x56x560x3): ref={t_ref:.2f}ms opt={t_opt:.2f}ms speedup={t_ref / max(t_opt, 1e-6):.2f}x")
    assert t_opt < t_ref


def _write_tiny_ctc_onnx(path: Path) -> None:
    logits = np.zeros((1, 4, 4), dtype=np.float32)
    logits[0, :, 0] = 5.0
    zero_const = helper.make_tensor("zero", TensorProto.FLOAT, [], [0.0])
    lg_const = helper.make_tensor("lg", TensorProto.FLOAT, [1, 4, 4], logits.flatten().tolist())
    graph = helper.make_graph(
        [
            helper.make_node("ReduceMean", ["input"], ["m"], axes=[1, 2, 3], keepdims=0),
            helper.make_node("Mul", ["m", "zero"], ["z"]),
            helper.make_node("Add", ["lg", "z"], ["logits"]),
        ],
        "TinyCTC",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 32, "width"])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 4, 4])],
        initializer=[zero_const, lg_const],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    path.write_bytes(model.SerializeToString())
    path.with_name(f"{path.stem}.typolith-model.json").write_text(
        json.dumps(
            {
                "model_id": path.stem,
                "alphabet": ["", "а", "б", "в"],
                "blank_index": 0,
                "input_height": 32,
                "channels": 1,
                "mean": 0.5,
                "std": 0.5,
                "input_layout": "NCHW",
                "normalize_unicode": "NFC",
                "max_width": 512,
            }
        ),
        encoding="utf-8",
    )


def test_cascade_mode_off_skips_student_and_skeptic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    teacher = tmp_path / "teacher.onnx"
    student = tmp_path / "student_bigru.onnx"
    skeptic = tmp_path / "skeptic_conv.onnx"
    _write_tiny_ctc_onnx(teacher)
    _write_tiny_ctc_onnx(student)
    _write_tiny_ctc_onnx(skeptic)

    monkeypatch.setattr(opt_mod, "resolve_companion_student_path", lambda m, meta: student)
    monkeypatch.setattr(opt_mod, "resolve_companion_skeptic_path", lambda m, meta: skeptic)
    monkeypatch.setattr(opt_mod, "resolve_companion_arbiter_path", lambda m, meta: None)
    monkeypatch.setattr(opt_mod, "resolve_companion_gate_path", lambda m, meta: None)

    # 1. Explicit cascade_mode="off"
    monkeypatch.delenv("TYPOLITH_CASCADE_MODE", raising=False)
    eng_off_kw = load_optical_engine(teacher, device="cpu", cascade_mode="off")
    assert eng_off_kw._student_engine is None
    assert eng_off_kw._skeptic_engine is None

    # 2. Environment variable TYPOLITH_CASCADE_MODE=off
    monkeypatch.setenv("TYPOLITH_CASCADE_MODE", "off")
    eng_off_env = load_optical_engine(teacher, device="cpu")
    assert eng_off_env._student_engine is None
    assert eng_off_env._skeptic_engine is None

    # 3. Default (not "off") still loads companion engines
    monkeypatch.delenv("TYPOLITH_CASCADE_MODE", raising=False)
    eng_on = load_optical_engine(teacher, device="cpu")
    assert eng_on._student_engine is not None
    assert eng_on._skeptic_engine is not None
