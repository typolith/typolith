"""Runtime inference components for the 12-in-1 v2 optical cascade.

Provides zero-PyTorch NumPy/ONNX Runtime implementations of:
- Detailed CTC word-span metric decoding with NFD->NFC min-confidence folding
  and transition-boundary blank ambiguity suppression
- Tier-1 Student || Skeptic alignment supporting 1<->2 space split/merge spans
- Word-window Boundary-Clip Re-crop & 3-view micro-TTA
- 1-pass shared-weight bidirectional L2R+R2L discriminative AED arbiter
- 2-stratum Mondrian conformal gate (Clopper-Pearson calibrated)
- Book-level visual prototype bank and cross-page retro-pass proposals
- Gradient-free analytical Ridge head book adaptation (BookRidgeHeadAdapter)
"""

from __future__ import annotations

import difflib
import json
import math
import os
import re
import tempfile
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from typolith.engines.decoder import (
    _ctc_prefix_beam_from_probs,
    _to_probs_and_log_probs,
    _to_probs_only,
    alphabet_script_count,
    apply_word_script_logit_mask,
    compute_structural_penalty,
)

try:
    from typolith.engines.preprocess import compute_adaptive_pad_x
except ImportError:

    def compute_adaptive_pad_x(  # type: ignore[misc]
        pts: Sequence[tuple[int, int]] | None,
        *,
        min_pad_x: int = 6,
        height_ratio: float = 0.18,
        max_pad_x: int = 24,
    ) -> int:
        if not pts:
            return int(max(0, min_pad_x))
        ys = [int(p[1]) for p in pts]
        line_h = max(1, max(ys) - min(ys) + 1)
        return int(min(max_pad_x, max(min_pad_x, round(float(height_ratio) * float(line_h)))))


try:
    from typolith.engines.quantize import (
        build_ort_provider_specs,
        configure_ort_session_options,
        resolve_requested_device,
    )
    from typolith.ir.models import Page, TextLine
except ImportError:
    build_ort_provider_specs = None  # type: ignore[assignment]
    configure_ort_session_options = None  # type: ignore[assignment]
    resolve_requested_device = None  # type: ignore[assignment]
    Page = Any  # type: ignore[misc,assignment]
    TextLine = Any  # type: ignore[misc,assignment]

STRATUM_A_NAMES: list[str] = [
    "low_stu_conf",
    "low_skep_conf",
    "blank_amb",
    "low_margin12",
    "struct_pen",
    "short_word",
]
STRATUM_B_NAMES: list[str] = [
    "low_tea_win_conf",
    "low_tea_win_margin12",
    "low_aed_bidir_margin",
    "bidir_disagree",
    "tea_vs_winner_diff",
    "low_tier1_conf",
]
PRIOR_WEIGHTS_A = np.array([0.24, 0.24, 0.20, 0.16, 0.10, 0.06], dtype=np.float64)
PRIOR_WEIGHTS_B = np.array([0.22, 0.16, 0.24, 0.14, 0.12, 0.12], dtype=np.float64)


def _norm_unicode(text: str, normalize_unicode: str = "NFC") -> str:
    mode = normalize_unicode if normalize_unicode in ("NFC", "NFD") else "NFC"
    return unicodedata.normalize(mode, text or "")


def _norm_nfc(text: str) -> str:
    return _norm_unicode(text, "NFC")


_RE_DIGIT_LATIN_I = re.compile(r"(?<=\d{2})I(?=$|[^\w])|(?<=\d)I(?=\d)")
_RE_CYR_INIT_AFTER = re.compile(r"(?<=[А-ЯЁІЎ]\.\s)I(?=\.)")
_RE_CYR_INIT_BEFORE = re.compile(r"(?<!\w)I(?=\.\s+[А-ЯЁІЎ]\.)")


def normalize_profile_script_homoglyphs(text: str, script_profile: str | None) -> str:
    """Fix unambiguous script-homoglyph confusions scoped to specific historical profiles."""
    if not text or (script_profile or "").strip().lower() != "belarusian-hist":
        return text
    out = _RE_DIGIT_LATIN_I.sub("1", text)
    out = _RE_CYR_INIT_AFTER.sub("І", out)
    out = _RE_CYR_INIT_BEFORE.sub("І", out)
    return out


def _norm_align_key(text: str) -> str:
    """Fold case, canonical decomposition, and combining marks for robust anchor matching."""
    return "".join(
        ch for ch in unicodedata.normalize("NFD", text or "").casefold() if unicodedata.combining(ch) == 0
    )


def _levenshtein(a: str, b: str) -> int:
    """Compute exact Levenshtein edit distance for short window strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def detect_alphabet_norm_mode(alphabet: list[str]) -> str:
    """Return ``'NFC'`` if NFD decomposition would drop characters from ``alphabet``, else ``'NFD'``."""
    cmap = {ch for i, ch in enumerate(alphabet) if i > 0 and ch}
    for ch in cmap:
        if len(ch) != 1:
            continue
        nfd = unicodedata.normalize("NFD", ch)
        if nfd != ch and any(piece not in cmap for piece in nfd):
            return "NFC"
    return "NFD"


def encode_text_for_alphabet(
    text: str,
    char_to_idx: dict[str, int],
    norm_mode: str = "NFD",
    max_len: int | None = None,
) -> list[int]:
    """Encode ``text`` using ``norm_mode`` with per-character NFD/NFC fallback for missing glyphs."""
    other_mode = "NFD" if norm_mode == "NFC" else "NFC"
    primary = unicodedata.normalize(norm_mode, text or "")
    ids: list[int] = []
    for ch in primary:
        idx = char_to_idx.get(ch)
        if idx is not None and idx > 0:
            ids.append(idx)
        else:
            for sub in unicodedata.normalize(other_mode, ch):
                sub_idx = char_to_idx.get(sub)
                if sub_idx is not None and sub_idx > 0:
                    ids.append(sub_idx)
    if max_len is not None and max_len > 0:
        return ids[:max_len]
    return ids


def _logsumexp2(a: float, b: float) -> float:
    if a == -float("inf"):
        return b
    if b == -float("inf"):
        return a
    m = a if a >= b else b
    return m + math.log1p(math.exp(-abs(a - b)))


def ctc_sequence_log_prob(
    log_probs: np.ndarray,
    text: str,
    alphabet: list[str],
    *,
    blank_index: int = 0,
    normalize_unicode: str = "NFC",
) -> float:
    """Compute exact CTC ``log P(text | log_probs)`` in log-space for fair greedy vs beam ranking."""
    arr = np.asarray(log_probs, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[0] == 0 or not text:
        return -1e9
    char_to_idx: dict[str, int] = {}
    for idx, ch in enumerate(alphabet):
        if idx != blank_index and ch:
            char_to_idx.setdefault(ch, idx)
    ids = encode_text_for_alphabet(text, char_to_idx, norm_mode=normalize_unicode)
    if not ids:
        return -1e9

    t_len, vocab = int(arr.shape[0]), int(arr.shape[1])
    if any(cid < 0 or cid >= vocab for cid in ids):
        return -1e9
    s_len = len(ids) * 2 + 1
    ext = np.full((s_len,), blank_index, dtype=np.int64)
    ext[1::2] = ids
    skip2 = np.zeros((s_len,), dtype=bool)
    if s_len > 2:
        skip2[2:] = (ext[2:] != blank_index) & (ext[2:] != ext[:-2])

    arr64 = arr.astype(np.float64, copy=False)
    dp = np.full((s_len,), -np.inf, dtype=np.float64)
    dp[0] = arr64[0, blank_index]
    if s_len > 1:
        dp[1] = arr64[0, ext[1]]

    for t in range(1, t_len):
        val = dp.copy()
        if s_len > 1:
            val[1:] = np.logaddexp(val[1:], dp[:-1])
        if s_len > 2:
            s2_vals = np.where(skip2[2:], dp[:-2], -np.inf)
            val[2:] = np.logaddexp(val[2:], s2_vals)
        dp = val + arr64[t, ext]

    ans = float(dp[-1])
    if s_len > 1:
        ans = float(np.logaddexp(ans, dp[-2]))
    return ans if math.isfinite(ans) else -1e9


def word_spans(text: str) -> list[tuple[str, int, int]]:
    """Split text into whitespace-delimited ``(word, start, end)`` spans."""
    spans: list[tuple[str, int, int]] = []
    n = len(text)
    i = 0
    while i < n:
        while i < n and text[i].isspace():
            i += 1
        if i >= n:
            break
        j = i
        while j < n and not text[j].isspace():
            j += 1
        spans.append((text[i:j], i, j))
        i = j
    return spans


def word_structural_penalty(word: str) -> float:
    """Detect obvious diacritic/combining anomalies matching training Stratum A."""
    if not word:
        return 1.0
    nfd = unicodedata.normalize("NFD", word)
    if unicodedata.combining(nfd[0]):
        return 1.0
    titlo_positions: list[int] = []
    base_idx = -1
    for ch in nfd:
        if unicodedata.combining(ch) == 0 and unicodedata.category(ch).startswith("L"):
            base_idx += 1
        elif ch == "\u0483" and base_idx >= 0:
            titlo_positions.append(base_idx)
    if len(titlo_positions) > 1:
        base_len = base_idx + 1
        min_gap_ok = all((b - a) >= 2 for a, b in zip(titlo_positions, titlo_positions[1:]))
        max_titlos = max(2, base_len // 7) if (base_len >= 12 and min_gap_ok) else 1
        if len(titlo_positions) > max_titlos:
            return 1.0
    run_mn = 0
    for ch in nfd:
        if unicodedata.category(ch) == "Mn":
            run_mn += 1
            if run_mn >= 4:
                return 0.7
        else:
            run_mn = 0
    return 0.0 if compute_structural_penalty(word) <= 0.0 else 1.0


def _fold_nfd_clusters_to_nfc(
    raw_chars: list[str],
    raw_confs: list[float],
    raw_margins: list[float],
    raw_frames: list[int],
    normalize_unicode: str = "NFC",
) -> tuple[str, list[float], list[float], list[tuple[int, int]]]:
    """Fold raw char arrays into normalized clusters preserving min conf/margin and frame bounds."""
    raw_str = "".join(raw_chars)
    if not raw_str:
        return "", [], [], []

    clusters: list[tuple[int, int]] = []
    cur_start = 0
    for idx, ch in enumerate(raw_str):
        if idx > 0 and unicodedata.category(ch) != "Mn":
            clusters.append((cur_start, idx))
            cur_start = idx
    clusters.append((cur_start, len(raw_str)))

    built: list[str] = []
    out_confs: list[float] = []
    out_margins: list[float] = []
    out_ranges: list[tuple[int, int]] = []
    for s, e in clusters:
        seg_norm = unicodedata.normalize(normalize_unicode, raw_str[s:e])
        if not seg_norm:
            continue
        c_min = float(min(raw_confs[s:e]))
        m_min = float(min(raw_margins[s:e]))
        f_lo = int(min(raw_frames[s:e]))
        f_hi = int(max(raw_frames[s:e]))
        for nch in seg_norm:
            built.append(nch)
            out_confs.append(c_min)
            out_margins.append(m_min)
            out_ranges.append((f_lo, f_hi))

    text = unicodedata.normalize(normalize_unicode, "".join(built))
    if len(out_confs) != len(text):
        # Safe fallback: linear resample if canonical reordering merged across clusters.
        n_src = max(1, len(out_confs))
        n_tgt = len(text)
        confs_rs: list[float] = []
        margs_rs: list[float] = []
        ranges_rs: list[tuple[int, int]] = []
        for i in range(n_tgt):
            src_idx = min(n_src - 1, max(0, int(round((i + 0.5) * n_src / max(1, n_tgt) - 0.5))))
            confs_rs.append(out_confs[src_idx])
            margs_rs.append(out_margins[src_idx])
            ranges_rs.append(out_ranges[src_idx])
        return text, confs_rs, margs_rs, ranges_rs
    return text, out_confs, out_margins, out_ranges


def decode_ctc_word_metrics(
    logits: np.ndarray,
    alphabet: list[str],
    *,
    blank_index: int = 0,
    normalize_unicode: str = "NFC",
    temperature: float = 1.0,
    with_beam: bool = False,
    beam_width: int = 8,
    top_k_per_step: int = 8,
    word_script_mask_threshold: float | None = None,
) -> dict[str, Any]:
    """Decode CTC logits returning per-character confidences, margins, frame bounds, and blank ambiguity."""
    arr = np.asarray(logits, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[0] == 0:
        return {
            "text": "",
            "mean_conf": 0.0,
            "min_char_conf": 0.0,
            "char_confs": [],
            "char_margins": [],
            "char_frame_ranges": [],
            "blank_amb_frames": [],
            "max_blank_ambiguity": 0.0,
            "candidates": [],
        }

    eff_mask_thresh = (
        (0.68 if alphabet_script_count(alphabet, blank_index=blank_index) >= 3 else 0.0)
        if word_script_mask_threshold is None
        else float(word_script_mask_threshold)
    )
    if eff_mask_thresh > 0.0:
        arr = apply_word_script_logit_mask(
            arr,
            alphabet,
            blank_index=blank_index,
            threshold=eff_mask_thresh,
        )

    if with_beam:
        probs, log_probs = _to_probs_and_log_probs(arr, temperature=temperature)
    else:
        probs = _to_probs_only(arr, temperature=temperature)
        log_probs = None
    t_len, vocab = probs.shape
    best_idx = np.argmax(probs, axis=-1)

    if t_len == 1:
        changes = np.empty(0, dtype=np.intp)
    else:
        changes = np.flatnonzero(best_idx[1:] != best_idx[:-1]) + 1
    starts = np.concatenate((np.array([0], dtype=np.intp), changes))
    ends = np.concatenate((changes, np.array([t_len], dtype=np.intp)))
    n_alpha = len(alphabet)

    valid_runs: list[tuple[str, int]] = []
    for t0_val, t1_val in zip(starts.tolist(), ends.tolist()):
        cls_id = int(best_idx[t0_val])
        if cls_id == blank_index or cls_id < 0 or cls_id >= n_alpha:
            continue
        tok = alphabet[cls_id]
        if not tok:
            continue
        pk = t0_val + int(np.argmax(probs[t0_val:t1_val, cls_id]))
        valid_runs.append((tok, pk))

    blank_amb_arr = np.zeros(t_len, dtype=np.float32)
    if 0 <= blank_index < vocab:
        blank_mask = best_idx == blank_index
        if bool(np.any(blank_mask)):
            if vocab >= 2:
                adj_prev = np.empty(t_len, dtype=best_idx.dtype)
                adj_prev[0] = blank_index
                if t_len > 1:
                    adj_prev[1:] = best_idx[:-1]
                adj_next = np.empty(t_len, dtype=best_idx.dtype)
                adj_next[-1] = blank_index
                if t_len > 1:
                    adj_next[:-1] = best_idx[1:]
                boundary_mask = blank_mask & ((adj_prev != blank_index) | (adj_next != blank_index))
                interior = blank_mask.copy()
                if bool(np.any(boundary_mask)):
                    b_idx = np.flatnonzero(boundary_mask)
                    b_top2 = np.argpartition(probs[b_idx], -2, axis=-1)[:, -2]
                    is_trans = (b_top2 != blank_index) & (
                        (b_top2 == adj_prev[b_idx]) | (b_top2 == adj_next[b_idx])
                    )
                    if bool(np.any(is_trans)):
                        interior[b_idx[is_trans]] = False
            else:
                interior = blank_mask
            if bool(np.any(interior)):
                blank_amb_arr[interior] = np.clip(1.0 - probs[interior, blank_index], 0.0, 1.0)
    blank_amb_frames: list[float] = blank_amb_arr.tolist()

    raw_chars: list[str] = []
    raw_confs: list[float] = []
    raw_margins: list[float] = []
    raw_frames: list[int] = []

    if valid_runs:
        if vocab >= 2:
            peak_arr = np.array([pk for _, pk in valid_runs], dtype=np.intp)
            peak_rows = probs[peak_arr]
            peak_top2_idx = np.argpartition(peak_rows, -2, axis=-1)[:, -2]
            peak_top2_probs = peak_rows[np.arange(len(valid_runs)), peak_top2_idx]
        else:
            peak_top2_probs = None
        for r_idx, (tok, pk) in enumerate(valid_runs):
            cls_id = int(best_idx[pk])
            p1 = float(probs[pk, cls_id])
            if peak_top2_probs is not None:
                top2_v = float(peak_top2_probs[r_idx])
                if abs(top2_v - p1) < 1e-7 and int(np.sum(probs[pk] >= p1 - 1e-7)) == 1:
                    top2_v = 1e-6
                p2 = max(1e-6, top2_v)
            else:
                p2 = 1e-6
            margin = math.log(max(1e-6, p1) / p2)
            for ch in tok:
                raw_chars.append(ch)
                raw_confs.append(p1)
                raw_margins.append(margin)
                raw_frames.append(pk)

    text, char_confs, char_margins, char_frame_ranges = _fold_nfd_clusters_to_nfc(
        raw_chars,
        raw_confs,
        raw_margins,
        raw_frames,
        normalize_unicode=normalize_unicode,
    )

    beam_cands: list[tuple[str, float]] = []
    if with_beam:
        beam_cands = _ctc_prefix_beam_from_probs(
            probs,
            log_probs,
            alphabet,
            blank_index=blank_index,
            normalize_unicode=normalize_unicode,
            beam_width=beam_width,
            top_k_per_step=top_k_per_step,
        )[:6]
        if text and all(cand_t != text for cand_t, _ in beam_cands):
            g_lp = ctc_sequence_log_prob(
                log_probs,
                text,
                alphabet,
                blank_index=blank_index,
                normalize_unicode=normalize_unicode,
            )
            beam_cands.append((text, g_lp))
            beam_cands.sort(key=lambda item: item[1], reverse=True)
            beam_cands = beam_cands[:6]

    return {
        "text": text,
        "char_confs": char_confs,
        "char_margins": char_margins,
        "char_frame_ranges": char_frame_ranges,
        "blank_amb_frames": blank_amb_frames,
        "min_char_conf": float(min(char_confs)) if char_confs else 0.0,
        "mean_conf": float(sum(char_confs) / len(char_confs)) if char_confs else 0.0,
        "max_blank_ambiguity": float(max(blank_amb_frames)) if blank_amb_frames else 0.0,
        "candidates": beam_cands,
    }


def _span_frame_bounds(rec: dict[str, Any], s0: int, s1: int) -> tuple[int, int]:
    ranges = rec["char_frame_ranges"]
    if not ranges or s1 <= s0 or s0 < 0 or s1 > len(ranges):
        return (0, max(1, len(rec["blank_amb_frames"])))
    f_lo = min(r[0] for r in ranges[s0:s1])
    f_hi = max(r[1] for r in ranges[s0:s1])
    return (int(f_lo), int(f_hi))


def _span_blank_amb(rec: dict[str, Any], s0: int, s1: int) -> float:
    frames = rec["blank_amb_frames"]
    if not frames or s1 <= s0 or s1 > len(rec["char_frame_ranges"]):
        return float(rec["max_blank_ambiguity"])
    f_lo, f_hi = _span_frame_bounds(rec, s0, s1)
    f0 = max(0, f_lo - 2)
    f1 = min(len(frames), f_hi + 3)
    return float(max(frames[f0:f1])) if f1 > f0 else 0.0


def align_tier1_words(
    stu_dec: dict[str, Any],
    skep_dec: dict[str, Any],
    *,
    normalize_unicode: str = "NFC",
) -> list[dict[str, Any]]:
    """Align Student and Skeptic words merging 1<->2 / replace blocks with exact frame bounds."""
    stu_ws = word_spans(stu_dec["text"])
    skep_ws = word_spans(skep_dec["text"])
    if not stu_ws and not skep_ws:
        return []
    if not stu_ws:
        return [
            {
                "stu_text": "",
                "skep_text": " ".join(w for w, _, _ in skep_ws),
                "agree": False,
                "stu_cc": 0.0,
                "skep_cc": min(skep_dec["char_confs"]) if skep_dec["char_confs"] else 0.0,
                "m12": min(skep_dec["char_margins"]) if skep_dec["char_margins"] else 0.0,
                "b_amb": float(skep_dec["max_blank_ambiguity"]),
                "frame_lo": 0,
                "frame_hi": max(1, len(skep_dec["blank_amb_frames"])),
            }
        ]
    if not skep_ws:
        return [
            {
                "stu_text": " ".join(w for w, _, _ in stu_ws),
                "skep_text": "",
                "agree": False,
                "stu_cc": min(stu_dec["char_confs"]) if stu_dec["char_confs"] else 0.0,
                "skep_cc": 0.0,
                "m12": min(stu_dec["char_margins"]) if stu_dec["char_margins"] else 0.0,
                "b_amb": float(stu_dec["max_blank_ambiguity"]),
                "frame_lo": 0,
                "frame_hi": max(1, len(stu_dec["blank_amb_frames"])),
            }
        ]

    s_strs = [_norm_unicode(w, normalize_unicode) for w, _, _ in stu_ws]
    k_strs = [_norm_unicode(w, normalize_unicode) for w, _, _ in skep_ws]
    sm = difflib.SequenceMatcher(a=s_strs, b=k_strs, autojunk=False)
    spans: list[dict[str, Any]] = []

    def _span_item(si0: int, si1: int, ki0: int, ki1: int) -> dict[str, Any]:
        st_txt = " ".join(stu_ws[i][0] for i in range(si0, si1))
        sk_txt = " ".join(skep_ws[i][0] for i in range(ki0, ki1))
        agree = (
            (si1 - si0 == 1)
            and (ki1 - ki0 == 1)
            and (_norm_unicode(st_txt, normalize_unicode) == _norm_unicode(sk_txt, normalize_unicode))
        )

        s_confs: list[float] = []
        s_margs: list[float] = []
        f_los: list[int] = []
        f_his: list[int] = []
        b_ambs: list[float] = []
        for i in range(si0, si1):
            _, a0, a1 = stu_ws[i]
            s_confs.extend(stu_dec["char_confs"][a0:a1])
            s_margs.extend(stu_dec["char_margins"][a0:a1])
            fl, fh = _span_frame_bounds(stu_dec, a0, a1)
            f_los.append(fl)
            f_his.append(fh)
            b_ambs.append(_span_blank_amb(stu_dec, a0, a1))

        k_confs: list[float] = []
        k_margs: list[float] = []
        for i in range(ki0, ki1):
            _, a0, a1 = skep_ws[i]
            k_confs.extend(skep_dec["char_confs"][a0:a1])
            k_margs.extend(skep_dec["char_margins"][a0:a1])
            fl, fh = _span_frame_bounds(skep_dec, a0, a1)
            f_los.append(fl)
            f_his.append(fh)
            b_ambs.append(_span_blank_amb(skep_dec, a0, a1))

        if si1 > si0 and ki1 == ki0:
            k_confs = [0.0]
        if ki1 > ki0 and si1 == si0:
            s_confs = [0.0]

        all_margs = s_margs + k_margs
        return {
            "stu_text": st_txt,
            "skep_text": sk_txt,
            "agree": agree,
            "stu_cc": float(min(s_confs)) if s_confs else 0.0,
            "skep_cc": float(min(k_confs)) if k_confs else 0.0,
            "m12": float(min(all_margs)) if all_margs else 0.0,
            "b_amb": float(max(b_ambs)) if b_ambs else 0.0,
            "frame_lo": int(min(f_los)) if f_los else 0,
            "frame_hi": int(max(f_his)) if f_his else max(1, len(stu_dec["blank_amb_frames"])),
        }

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal" or (tag == "replace" and (i2 - i1) == (j2 - j1)):
            for k in range(i2 - i1):
                spans.append(_span_item(i1 + k, i1 + k + 1, j1 + k, j1 + k + 1))
        elif tag == "insert" and spans:
            prev = spans.pop()
            merged_sk = (prev["skep_text"] + " " + " ".join(skep_ws[i][0] for i in range(j1, j2))).strip()
            k_lo, k_hi = _span_frame_bounds(skep_dec, skep_ws[j1][1], skep_ws[j2 - 1][2])
            k_slice = skep_dec["char_confs"][skep_ws[j1][1] : skep_ws[j2 - 1][2]] or [0.0]
            spans.append(
                {
                    "stu_text": prev["stu_text"],
                    "skep_text": merged_sk,
                    "agree": False,
                    "stu_cc": prev["stu_cc"],
                    "skep_cc": min(prev["skep_cc"], min(k_slice)),
                    "m12": prev["m12"],
                    "b_amb": max(prev["b_amb"], _span_blank_amb(skep_dec, skep_ws[j1][1], skep_ws[j2 - 1][2])),
                    "frame_lo": min(prev["frame_lo"], k_lo),
                    "frame_hi": max(prev["frame_hi"], k_hi),
                }
            )
        elif tag == "delete" and spans:
            prev = spans.pop()
            merged_st = (prev["stu_text"] + " " + " ".join(stu_ws[i][0] for i in range(i1, i2))).strip()
            s_lo, s_hi = _span_frame_bounds(stu_dec, stu_ws[i1][1], stu_ws[i2 - 1][2])
            s_slice = stu_dec["char_confs"][stu_ws[i1][1] : stu_ws[i2 - 1][2]] or [0.0]
            spans.append(
                {
                    "stu_text": merged_st,
                    "skep_text": prev["skep_text"],
                    "agree": False,
                    "stu_cc": min(prev["stu_cc"], min(s_slice)),
                    "skep_cc": prev["skep_cc"],
                    "m12": prev["m12"],
                    "b_amb": max(prev["b_amb"], _span_blank_amb(stu_dec, stu_ws[i1][1], stu_ws[i2 - 1][2])),
                    "frame_lo": min(prev["frame_lo"], s_lo),
                    "frame_hi": max(prev["frame_hi"], s_hi),
                }
            )
        else:
            spans.append(_span_item(i1, i2, j1, j2))
    return spans


TIER0_MIN_CHAR_CONF: float = 0.97
TIER0_MAX_BLANK_AMB: float = 0.20
TIER0_MIN_MARGIN: float = 4.0

REVIEW_STRICTNESS_TARGETS: dict[str, float] = {
    "strict": 0.05,
    "publishing": 0.05,
    "standard": 0.10,
    "fast": 0.15,
    "relaxed": 0.15,
}


def resolve_review_target_cer(
    strictness: str | float | None,
    default_target: float = 0.10,
) -> float:
    """Resolve a user-facing strictness preset or numeric target CER percentage."""
    if strictness is None:
        return float(default_target)
    if isinstance(strictness, (int, float)):
        return max(0.01, min(2.0, float(strictness)))
    raw = str(strictness).strip().lower()
    if raw in REVIEW_STRICTNESS_TARGETS:
        return float(REVIEW_STRICTNESS_TARGETS[raw])
    try:
        return max(0.01, min(2.0, float(raw)))
    except ValueError:
        return float(default_target)


def is_tier0_student_confident(
    stu_dec: dict[str, Any],
    *,
    min_char_conf: float = TIER0_MIN_CHAR_CONF,
    max_blank_amb: float = TIER0_MAX_BLANK_AMB,
    min_margin: float = TIER0_MIN_MARGIN,
) -> bool:
    """Return True when Student greedy CTC output is ultra-confident and structurally clean."""
    text = stu_dec.get("text") or ""
    if not text:
        return False
    ws = word_spans(text)
    if not ws:
        return False
    if float(stu_dec.get("min_char_conf", 0.0)) < min_char_conf:
        return False
    if float(stu_dec.get("max_blank_ambiguity", 1.0)) > max_blank_amb:
        return False
    margins = stu_dec.get("char_margins") or []
    if not margins or float(min(margins)) < min_margin:
        return False
    return all(word_structural_penalty(w) <= 0.0 for w, _, _ in ws)


def build_tier0_student_spans(stu_dec: dict[str, Any]) -> list[dict[str, Any]]:
    """Build agreed Stratum-A span descriptors directly from a Tier-0 Student decode."""
    spans: list[dict[str, Any]] = []
    confs = stu_dec["char_confs"]
    margs = stu_dec["char_margins"]
    for w, a0, a1 in word_spans(stu_dec["text"]):
        w_confs = confs[a0:a1]
        w_margs = margs[a0:a1]
        stu_cc = float(min(w_confs)) if w_confs else 0.0
        m12 = float(min(w_margs)) if w_margs else 0.0
        fl, fh = _span_frame_bounds(stu_dec, a0, a1)
        spans.append(
            {
                "stu_text": w,
                "skep_text": w,
                "agree": True,
                "stu_cc": stu_cc,
                "skep_cc": stu_cc,
                "m12": m12,
                "b_amb": _span_blank_amb(stu_dec, a0, a1),
                "frame_lo": fl,
                "frame_hi": fh,
            }
        )
    return spans


def extract_center_span(
    winner_win: str,
    left_ctx: str,
    right_ctx: str,
    fallback_center: str,
    *,
    left_alts: tuple[str, ...] = (),
    right_alts: tuple[str, ...] = (),
    center_alts: tuple[str, ...] = (),
    normalize_unicode: str = "NFC",
) -> str:
    """Extract the center target span from a winning +/-1 context window via 3-segment DP."""
    w_toks = [w for w, _, _ in word_spans(winner_win)]
    if not w_toks:
        return fallback_center

    def _dedup_refs(vals: tuple[str, ...]) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for v in vals:
            s = (v or "").strip()
            if s and s not in seen:
                seen.add(s)
                out.append(s)
        return out

    left_refs = _dedup_refs((left_ctx, *left_alts))
    right_refs = _dedup_refs((right_ctx, *right_alts))
    center_refs = _dedup_refs((fallback_center, *center_alts))
    has_left = bool(left_refs)
    has_right = bool(right_refs)
    if not has_left and not has_right:
        return " ".join(w_toks)

    def _seg_cost(seg: str, refs: list[str]) -> float:
        ak_seg = _norm_align_key(seg)
        u_seg = _norm_unicode(seg, normalize_unicode)
        return min(
            _levenshtein(ak_seg, _norm_align_key(r)) + 0.05 * _levenshtein(u_seg, _norm_unicode(r, normalize_unicode))
            for r in refs
        )

    expected_center_toks = max(1, len(word_spans(center_refs[0]))) if center_refs else 1
    lo_range = range(0, len(w_toks) + 1) if has_left else range(0, 1)

    nonempty_best: tuple[float, int, int, int] | None = None
    empty_cands: list[tuple[float, int, int, int]] = []

    min_left_len = max(1, min((len(_norm_align_key(r)) for r in left_refs), default=1))
    min_right_len = max(1, min((len(_norm_align_key(r)) for r in right_refs), default=1))
    center_is_short_or_punct = bool(center_refs) and all(
        len(_norm_align_key(r)) <= 2 or not any(ch.isalnum() for ch in r) for r in center_refs
    )

    for lo in lo_range:
        if not has_left:
            c_left = 0.0
        else:
            c_left = _seg_cost(" ".join(w_toks[:lo]), left_refs)
            if lo >= 2 and len(w_toks[0]) <= 3:
                c_left = min(c_left, _seg_cost(" ".join(w_toks[1:lo]), left_refs) + 1.5)

        hi_range = range(lo, len(w_toks) + 1) if has_right else range(len(w_toks), len(w_toks) + 1)
        for hi in hi_range:
            if not has_right:
                c_right = 0.0
            else:
                c_right = _seg_cost(" ".join(w_toks[hi:]), right_refs)
                if len(w_toks) - hi >= 2 and len(w_toks[-1]) <= 3:
                    c_right = min(c_right, _seg_cost(" ".join(w_toks[hi:-1]), right_refs) + 1.5)

            center_str = " ".join(w_toks[lo:hi])
            c_center = _seg_cost(center_str, center_refs) if center_refs else (0.0 if hi > lo else 1.0)
            total_cost = c_left + c_center + c_right
            tie_break = abs((hi - lo) - expected_center_toks)

            if lo == hi:
                # Allow deleting a spurious Tier-1 token only when neighbors align tightly.
                left_ok = (not has_left) or (lo > 0 and c_left <= max(1.0, 0.30 * min_left_len))
                right_ok = (not has_right) or (hi < len(w_toks) and c_right <= max(1.0, 0.30 * min_right_len))
                if left_ok and right_ok:
                    empty_cands.append((total_cost, tie_break, lo, hi))
            else:
                cand = (total_cost, tie_break, lo, hi)
                if nonempty_best is None or (total_cost, tie_break) < (nonempty_best[0], nonempty_best[1]):
                    nonempty_best = cand

    chosen = nonempty_best
    if empty_cands:
        best_empty = min(empty_cands, key=lambda x: (x[0], x[1]))
        if nonempty_best is None:
            chosen = best_empty
        elif center_is_short_or_punct and (best_empty[0], best_empty[1]) < (nonempty_best[0], nonempty_best[1]):
            chosen = best_empty
        elif best_empty[0] <= nonempty_best[0] - 2.0:
            chosen = best_empty

    if chosen is None:
        return fallback_center

    _, _, best_lo, best_hi = chosen
    if best_lo == best_hi:
        return ""

    out_toks = list(w_toks[best_lo:best_hi])
    if has_left and best_lo == 0 and out_toks and center_refs:
        t_norm = _norm_unicode(out_toks[0], normalize_unicode)
        before_c = _seg_cost(t_norm, center_refs)
        for l_ref in left_refs:
            l_norm = _norm_unicode(l_ref, normalize_unicode)
            kl = _norm_align_key(l_norm)
            if kl and len(t_norm) > len(l_norm) and _norm_align_key(t_norm[: len(l_norm)]) == kl:
                stripped = t_norm[len(l_norm) :].lstrip()
                if stripped and _seg_cost(stripped, center_refs) <= before_c - 1.0:
                    out_toks[0] = stripped
                    break

    if has_right and best_hi == len(w_toks) and out_toks and center_refs:
        t_norm = _norm_unicode(out_toks[-1], normalize_unicode)
        before_c = _seg_cost(t_norm, center_refs)
        for r_ref in right_refs:
            r_norm = _norm_unicode(r_ref, normalize_unicode)
            kr = _norm_align_key(r_norm)
            if kr and len(t_norm) > len(r_norm) and _norm_align_key(t_norm[-len(r_norm) :]) == kr:
                stripped = t_norm[: -len(r_norm)].rstrip()
                if stripped and _seg_cost(stripped, center_refs) <= before_c - 1.0:
                    out_toks[-1] = stripped
                    break

    return " ".join(t for t in out_toks if t)


_REVIEW_PUNCT_STRIP = ".,;:!?()[]«»\"'’—–-·•"


def _base_alnum_skeleton(text: str) -> str:
    return "".join(
        ch
        for ch in unicodedata.normalize("NFD", text or "")
        if unicodedata.category(ch)[0] in ("L", "N")
    )


def extract_center_char_metrics(
    tea_dec: dict[str, Any],
    center_text: str,
    *,
    normalize_unicode: str = "NFC",
) -> tuple[float, float, list[float], list[float], str]:
    """Slice per-character confidences and margins strictly to the center word span."""
    full_text = str(tea_dec.get("text") or "")
    confs = [float(x) for x in (tea_dec.get("char_confs") or [])]
    margins = [float(x) for x in (tea_dec.get("char_margins") or [])]
    fallback_cc = float(tea_dec.get("min_char_conf", 0.0))
    fallback_m12 = float(min(margins)) if margins else 0.0

    target = _norm_unicode(center_text, normalize_unicode).strip()
    if not full_text or len(confs) != len(full_text) or not target:
        return fallback_cc, fallback_m12, confs, margins, full_text

    mid = len(full_text) / 2.0
    ws = word_spans(full_text)
    has_margins = len(margins) == len(full_text)

    def _slice(s: int, e: int) -> tuple[float, float, list[float], list[float], str]:
        sub_c = confs[s:e]
        sub_m = margins[s:e] if has_margins else margins
        min_c = float(min(sub_c)) if sub_c else fallback_cc
        min_m = float(min(sub_m)) if sub_m else fallback_m12
        return min_c, min_m, sub_c, sub_m, full_text[s:e]

    # Step A: exact normalized word match closest to window midpoint.
    exact_ws = [(s, e) for w, s, e in ws if _norm_unicode(w, normalize_unicode) == target]
    if exact_ws:
        s, e = min(exact_ws, key=lambda item: abs(((item[0] + item[1]) * 0.5) - mid))
        return _slice(s, e)

    # Step B: exact substring match closest to window midpoint.
    norm_full = _norm_unicode(full_text, normalize_unicode)
    if len(norm_full) == len(full_text):
        hits: list[tuple[int, int]] = []
        pos = 0
        while True:
            idx = norm_full.find(target, pos)
            if idx < 0:
                break
            hits.append((idx, idx + len(target)))
            pos = idx + 1
        if hits:
            s, e = min(hits, key=lambda item: abs(((item[0] + item[1]) * 0.5) - mid))
            return _slice(s, e)

    # Step C: base-letter skeleton match against word spans (ignoring diacritics/outer punct).
    tgt_key = _base_alnum_skeleton(target.strip(_REVIEW_PUNCT_STRIP))
    if tgt_key:
        skel_ws = [
            (s, e)
            for w, s, e in ws
            if _base_alnum_skeleton(w.strip(_REVIEW_PUNCT_STRIP)) == tgt_key
        ]
        if skel_ws:
            s, e = min(skel_ws, key=lambda item: abs(((item[0] + item[1]) * 0.5) - mid))
            return _slice(s, e)

    return fallback_cc, fallback_m12, confs, margins, full_text


def classify_review_span_severity(
    pred_word: str,
    alt_words: Sequence[str] = (),
    char_confs: Sequence[float] = (),
    text_for_confs: str = "",
    *,
    letter_conf_threshold: float = 0.88,
) -> Literal["letter", "minor"]:
    """Classify a flagged word as 'letter' (base character doubt) or 'minor' (diacritic/punct only)."""
    pred_skel = _base_alnum_skeleton(pred_word)
    for alt in alt_words:
        if alt and _base_alnum_skeleton(alt) != pred_skel:
            return "letter"

    if text_for_confs and len(char_confs) == len(text_for_confs):
        for ch, conf in zip(text_for_confs, char_confs):
            nfd_ch = unicodedata.normalize("NFD", ch)
            if any(unicodedata.category(piece)[0] in ("L", "N") for piece in nfd_ch):
                if float(conf) < float(letter_conf_threshold):
                    return "letter"
    elif char_confs:
        if min(float(c) for c in char_confs) < float(letter_conf_threshold):
            return "letter"

    # If the word has neither combining marks nor punctuation, any uncertainty concerns letters.
    has_non_base = any(
        unicodedata.category(ch) == "Mn" or unicodedata.category(ch).startswith("P")
        for ch in unicodedata.normalize("NFD", pred_word or "")
    )
    if not has_non_base:
        return "letter"
    return "minor"


def compute_lexical_risk_multiplier(
    word: str,
    *,
    lexicon: Any = None,
    doc_prior: Any = None,
    lex_discount: float = 0.85,
    doc_discount: float = 0.80,
    min_doc_count: int = 3,
) -> float:
    """Return conservative CRC risk discount (< 1.0) only for clean multi-letter known words."""
    nfd = unicodedata.normalize("NFD", word or "")
    base_letters = sum(1 for ch in nfd if unicodedata.category(ch).startswith("L"))
    if base_letters < 3:
        return 1.0
    if word_structural_penalty(word) > 0.0:
        return 1.0
    clean = (word or "").strip(_REVIEW_PUNCT_STRIP)
    if not clean:
        return 1.0

    mult = 1.0
    if lexicon is not None:
        contains_fn = getattr(lexicon, "contains", None)
        if callable(contains_fn):
            try:
                if contains_fn(clean) or contains_fn(clean.lower()):
                    mult = min(mult, float(lex_discount))
            except Exception:
                pass
    if doc_prior is not None:
        count_fn = getattr(doc_prior, "count", None)
        if callable(count_fn):
            try:
                if int(count_fn(clean)) >= int(min_doc_count):
                    mult = min(mult, float(doc_discount))
            except Exception:
                pass
    return float(mult)


def collect_review_candidates(
    pred_word: str,
    raw_candidates: Sequence[str],
    max_items: int = 4,
    *,
    normalize_unicode: str = "NFC",
) -> list[str]:
    """Return up to ``max_items`` clean normalized candidate alternatives distinct from ``pred_word``."""
    pred_norm = _norm_unicode(pred_word, normalize_unicode).strip()
    out: list[str] = []
    seen: set[str] = set()
    for raw in raw_candidates:
        cand = _norm_unicode(raw, normalize_unicode).strip()
        if not cand or cand == pred_norm or cand in seen:
            continue
        seen.add(cand)
        out.append(cand)
        if len(out) >= max_items:
            break
    return out


def measure_crop_contrast(img: Image.Image) -> float:
    """Measure luminance spread (p95 - p05) of a crop to detect faded/low-contrast lines."""
    gray = np.asarray(img.convert("L"), dtype=np.float32)
    if gray.size == 0:
        return 0.0
    p05, p95 = np.percentile(gray, [5.0, 95.0])
    return float(max(0.0, float(p95) - float(p05)))


def needs_edge_expansion(
    span_idx: int,
    num_spans: int,
    span: dict[str, Any],
) -> tuple[bool, bool]:
    """Return ``(expand_left, expand_right)`` when an edge word shows clipping risk."""
    if num_spans <= 0 or span_idx < 0 or span_idx >= num_spans:
        return (False, False)
    is_left = span_idx == 0
    is_right = span_idx == (num_spans - 1)
    if not (is_left or is_right):
        return (False, False)
    uncertain = (
        not bool(span.get("agree", True))
        or min(float(span.get("stu_cc", 1.0)), float(span.get("skep_cc", 1.0))) < 0.85
        or float(span.get("b_amb", 0.0)) > 0.35
    )
    if not uncertain:
        return (False, False)
    return (is_left, is_right)


def select_best_dual_view(
    raw_dec: dict[str, Any],
    alt_dec: dict[str, Any],
    *,
    min_conf_gain: float = 0.03,
) -> tuple[dict[str, Any], str]:
    """Choose between raw and restored CTC decodes using structural sanity, length guard, and confidence."""
    raw_txt = str(raw_dec.get("text") or "")
    alt_txt = str(alt_dec.get("text") or "")
    if not alt_txt:
        return raw_dec, "raw"
    if not raw_txt:
        return alt_dec, "restored"

    raw_stripped = raw_txt.strip()
    alt_stripped = alt_txt.strip()
    if raw_stripped and len(alt_stripped) < max(1, int(0.80 * len(raw_stripped))):
        return raw_dec, "raw"

    raw_pen = word_structural_penalty(raw_txt)
    alt_pen = word_structural_penalty(alt_txt)
    raw_min = float(raw_dec.get("min_char_conf", 0.0))
    alt_min = float(alt_dec.get("min_char_conf", 0.0))
    raw_mean = float(raw_dec.get("mean_conf", 0.0))
    alt_mean = float(alt_dec.get("mean_conf", 0.0))

    if alt_pen < raw_pen and alt_min >= raw_min - 0.02:
        return alt_dec, "restored"
    eff_gain = max(float(min_conf_gain), 0.08) if (alt_pen == raw_pen and raw_min >= 0.70) else float(min_conf_gain)
    if alt_pen <= raw_pen:
        if alt_min >= raw_min + eff_gain:
            return alt_dec, "restored"
        if alt_min >= raw_min and alt_mean >= raw_mean + eff_gain:
            return alt_dec, "restored"
    return raw_dec, "raw"


def build_stratum_a_features(sp: dict[str, Any], *, normalize_unicode: str = "NFC") -> list[float]:
    """Build the 6-element Stratum-A conformal risk feature vector for an agreed Tier-1 word."""
    word = str(sp.get("stu_text") or "")
    return [
        max(0.0, 1.0 - float(sp.get("stu_cc", 0.0))),
        max(0.0, 1.0 - float(sp.get("skep_cc", 0.0))),
        min(1.0, float(sp.get("b_amb", 0.0))),
        max(0.0, 1.0 - min(float(sp.get("m12", 0.0)), 4.0) / 4.0),
        word_structural_penalty(word),
        1.0 if len(_norm_unicode(word, normalize_unicode)) <= 2 else 0.0,
    ]


def build_stratum_b_features(
    *,
    tea_win_cc: float,
    tea_win_m12: float,
    aed_margin: float,
    l2r_disagree: float,
    tea_differs_winner: bool,
    stu_cc: float,
    skep_cc: float,
) -> list[float]:
    """Build the 6-element Stratum-B conformal risk feature vector for an arbitrated word."""
    return [
        max(0.0, 1.0 - float(tea_win_cc)),
        max(0.0, 1.0 - min(float(tea_win_m12), 4.0) / 4.0),
        max(0.0, 1.0 - min(float(aed_margin), 2.5) / 2.5),
        float(l2r_disagree),
        1.0 if tea_differs_winner else 0.0,
        max(0.0, 1.0 - min(float(stu_cc), float(skep_cc))),
    ]


def should_use_full_line_teacher(
    *,
    num_spans: int,
    n_stratum_b: int,
    line_low_contrast: bool,
    book_m7_active: bool = False,
) -> bool:
    """Decide when a disputed line should bypass word windows and run Teacher once on the full line."""
    if int(n_stratum_b) <= 0:
        return False
    return bool(
        int(n_stratum_b) >= 2
        or int(num_spans) <= 3
        or (float(n_stratum_b) / float(max(1, int(num_spans)))) >= 0.35
        or bool(line_low_contrast)
        or bool(book_m7_active)
    )


def score_arbiter_candidates(
    unique_wins: list[str],
    mean_lps: list[float],
    *,
    ctc_lp_map: dict[str, float],
    tea_win_greedy: str,
    stu_win: str,
    skep_win: str,
    stu_cc: float = 0.0,
    skep_cc: float = 0.0,
    low_contrast: bool = False,
    token_lens: list[int] | None = None,
    aed_len_alpha: float = 0.75,
    aed_scale: float = 3.5,
    char_lm: Any = None,
    lexicon: Any = None,
    doc_prior: Any = None,
    use_aed: bool = True,
    normalize_unicode: str = "NFC",
) -> tuple[str, float, list[tuple[float, str]]]:
    """Rank Stratum-B candidates with optional AED, Multi-CTC votes, anti-deletion, and LM/lexicon."""
    if not unique_wins:
        return "", 2.0, []
    if len(unique_wins) == 1:
        top = unique_wins[0]
        return top, 2.0, [(1.0, top)]

    has_aed = bool(use_aed and len(mean_lps) == len(unique_wins))
    norm_lps: list[float] = []
    max_norm_lp = 0.0
    if has_aed:
        for idx, (cand_txt, a_lp) in enumerate(zip(unique_wins, mean_lps)):
            if token_lens is not None and idx < len(token_lens) and token_lens[idx] > 0:
                tl = int(token_lens[idx])
            else:
                tl = max(1, len(unicodedata.normalize("NFD", cand_txt)) + 1)
            norm_lps.append(float(a_lp) / (float(tl) ** float(aed_len_alpha)))
        max_norm_lp = max(norm_lps)
    else:
        norm_lps = [0.0] * len(unique_wins)

    max_ctc_lp = max(ctc_lp_map.values(), default=0.0)

    w_tea = 0.38 if low_contrast else 0.34
    if float(skep_cc) >= float(stu_cc) + 0.05:
        w_skep = 0.14 if low_contrast else 0.22
    else:
        w_skep = 0.08 if low_contrast else 0.14
    w_stu = 0.06 if low_contrast else 0.10

    len_tea = len(_norm_unicode(tea_win_greedy, normalize_unicode).strip())
    len_skep = len(_norm_unicode(skep_win, normalize_unicode).strip())
    len_stu = len(_norm_unicode(stu_win, normalize_unicode).strip())
    len_agreed = len_tea >= 4 and (len_tea == len_skep or len_tea == len_stu)

    tea_norm_lp: float | None = None
    if has_aed:
        tea_norm = _norm_unicode(tea_win_greedy, normalize_unicode)
        for cand_txt, n_lp in zip(unique_wins, norm_lps):
            if _norm_unicode(cand_txt, normalize_unicode) == tea_norm:
                tea_norm_lp = n_lp
                break

    lm_per_char: list[float] | None = None
    if char_lm is not None:
        try:
            vals = [float(char_lm.score_text(c)) / float(max(1, len(c))) for c in unique_wins]
            lm_per_char = vals
        except Exception:
            lm_per_char = None
    max_lm_pc = max(lm_per_char) if lm_per_char else 0.0

    scored: list[tuple[float, str]] = []
    for idx, (cand_txt, n_lp) in enumerate(zip(unique_wins, norm_lps)):
        d_aed = math.exp(max(-6.0, float(aed_scale) * (n_lp - max_norm_lp))) if has_aed else 0.0
        ctc_bonus = 0.0
        if cand_txt in ctc_lp_map:
            ctc_bonus = w_tea * math.exp(max(-5.0, float(ctc_lp_map[cand_txt]) - max_ctc_lp))
        if cand_txt == stu_win:
            ctc_bonus += w_stu
        if cand_txt == skep_win:
            ctc_bonus += w_skep

        anti_del_pen = 0.0
        if len_agreed:
            len_c = len(_norm_unicode(cand_txt, normalize_unicode).strip())
            if len_tea - 2 <= len_c < len_tea:
                if not has_aed or tea_norm_lp is None or (n_lp - tea_norm_lp) <= 0.25:
                    anti_del_pen = -0.12

        lm_bonus = 0.0
        if lm_per_char is not None:
            lm_bonus = 0.03 * math.exp(max(-4.0, (lm_per_char[idx] - max_lm_pc) * 2.0))

        lex_bonus = 0.0
        doc_bonus = 0.0
        if lexicon is not None or doc_prior is not None:
            try:
                words = [w for w, _, _ in word_spans(cand_txt) if any(ch.isalpha() for ch in w)]
                if words:
                    if lexicon is not None:
                        hits = sum(1 for w in words if lexicon.contains(w))
                        lex_bonus = 0.03 * (float(hits) / float(len(words)))
                    if doc_prior is not None:
                        bonuses = [min(1.0, float(doc_prior.bonus(w)) / 1.5) for w in words]
                        doc_bonus = 0.03 * (sum(bonuses) / float(len(words)))
            except Exception:
                lex_bonus = 0.0
                doc_bonus = 0.0

        total_score = (0.48 * d_aed if has_aed else 0.0) + ctc_bonus + lm_bonus + lex_bonus + doc_bonus + anti_del_pen
        scored.append((float(total_score), cand_txt))

    scored.sort(key=lambda item: item[0], reverse=True)
    margin = float(scored[0][0] - scored[1][0]) if len(scored) >= 2 else 2.0
    return scored[0][1], margin, scored


def recrop_word_window(
    rgb_img: Image.Image,
    line: TextLine,
    base_crop: Image.Image,
    f_lo: int,
    f_hi: int,
    total_frames: int,
    content_x_span: tuple[float, float],
    *,
    num_spans: int = 2,
    pad_top_px: int = 8,
    pad_side_px: int = 12,
    crop_pad_x: int | None = None,
    expand_left_px: int = 0,
    expand_right_px: int = 0,
    expand_top_px: int = 0,
) -> Image.Image:
    """Extract a boundary-clip-aware +/-1 neighbor word window directly from page or line PNG."""
    cw, ch = base_crop.size
    if cw <= 16 or ch <= 1:
        return base_crop

    x_start, x_end = float(content_x_span[0]), float(content_x_span[1])
    span_w = max(1e-6, x_end - x_start)
    t_tot = float(max(1, total_frames))

    if num_spans <= 1:
        x_frac_lo, x_frac_hi = 0.0, 1.0
    else:
        f_norm_lo = float(max(0, f_lo)) / t_tot
        f_norm_hi = float(min(total_frames, max(f_lo + 1, f_hi + 1))) / t_tot
        x_frac_lo = max(0.0, min(1.0, (f_norm_lo - x_start) / span_w))
        x_frac_hi = max(x_frac_lo, min(1.0, (f_norm_hi - x_start) / span_w))

    px0_crop = max(0, min(cw - 16, int(math.floor(x_frac_lo * cw)) - pad_side_px))
    px1_crop = min(cw, max(px0_crop + 16, int(math.ceil(x_frac_hi * cw)) + pad_side_px))

    pts = line.polygon or line.baseline
    is_straight = len(line.baseline) < 2 or (
        max(p[1] for p in line.baseline) - min(p[1] for p in line.baseline) < 2.0
    )
    if pts and is_straight and rgb_img.size[0] >= cw and rgb_img.size[1] >= ch:
        pw, ph = rgb_img.size
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        pad_candidates = (
            [compute_adaptive_pad_x(pts), 4]
            if crop_pad_x is None
            else [max(0, int(crop_pad_x))]
        )
        matched_bounds: tuple[int, int, int, int] | None = None
        for eff_pad in pad_candidates:
            cand_x0 = max(0, min(xs) - eff_pad)
            cand_y0 = max(0, min(ys))
            cand_x1 = min(pw, max(xs) + 1 + eff_pad)
            cand_y1 = min(ph, max(ys) + 1)
            if cand_x1 - cand_x0 == cw and cand_y1 - cand_y0 == ch:
                matched_bounds = (cand_x0, cand_y0, cand_x1, cand_y1)
                break
        if matched_bounds is not None:
            line_x0, line_y0, line_x1, line_y1 = matched_bounds
            if num_spans <= 1:
                rx0 = max(0, line_x0 - pad_side_px)
                rx1 = min(pw, line_x1 + pad_side_px)
            else:
                rx0 = max(0, line_x0 + px0_crop)
                rx1 = min(pw, max(rx0 + 16, line_x0 + px1_crop))
            rx0 = max(0, rx0 - max(0, int(expand_left_px)))
            rx1 = min(pw, max(rx0 + 16, rx1 + max(0, int(expand_right_px))))
            ry0 = max(0, line_y0 - max(0, pad_top_px) - max(0, int(expand_top_px)))
            ry1 = min(ph, line_y1 + 2)
            if rx1 > rx0 and ry1 > ry0:
                return rgb_img.crop((rx0, ry0, rx1, ry1))

    return base_crop.crop((px0_crop, 0, px1_crop, ch))


def generate_micro_tta_views(
    crop: Image.Image,
    *,
    include_sharpen: bool = True,
) -> list[Image.Image]:
    """Generate lightweight local views for uncertain Stratum B word windows."""
    rgb = crop if crop.mode == "RGB" else crop.convert("RGB")
    v2 = ImageEnhance.Contrast(rgb).enhance(1.12)
    if not include_sharpen:
        return [rgb, v2]
    v3 = rgb.filter(ImageFilter.UnsharpMask(radius=0.9, percent=110, threshold=3))
    return [rgb, v2, v3]


_BOOK_TAIL_RE = re.compile(r"(?:_p\d+.*|_page\d+.*|_l\d+.*)$")


def extract_book_group(sample_id: str, book_id: str | None = None) -> str:
    """Extract canonical book group key from explicit ``book_id`` or sample ID prefix."""
    raw_book = str(book_id or "").strip()
    if raw_book:
        return raw_book
    sid = str(sample_id or "").strip()
    stem = sid.split("__", 1)[0]
    for pref in ("bad_", "l1_", "l2_", "l3_", "l4_", "l5_"):
        if stem.startswith(pref):
            stem = stem[len(pref) :]
            break
    cleaned = _BOOK_TAIL_RE.sub("", stem).strip("_")
    return cleaned or stem or sid


def assign_book_grouped_folds(words: list[dict[str, Any]], n_folds: int = 5) -> list[int]:
    """Assign word items to greedy word-count-balanced folds grouped by book (fallback: sample ID)."""
    if not words:
        return []
    by_book: dict[str, int] = {}
    word_books: list[str] = []
    for w in words:
        bk = extract_book_group(str(w.get("sid") or ""), w.get("book_id"))
        word_books.append(bk)
        by_book[bk] = by_book.get(bk, 0) + 1

    if len(by_book) >= 2:
        eff_folds = min(max(2, int(n_folds)), len(by_book))
        fold_loads = [0] * eff_folds
        book_to_fold: dict[str, int] = {}
        for bk, cnt in sorted(by_book.items(), key=lambda item: (-item[1], item[0])):
            tgt_fold = min(range(eff_folds), key=lambda f: (fold_loads[f], f))
            book_to_fold[bk] = tgt_fold
            fold_loads[tgt_fold] += cnt
        return [book_to_fold[bk] for bk in word_books]

    eff_folds = max(2, int(n_folds))
    sids = sorted({str(w.get("sid") or "") for w in words})
    sid_to_fold = {sid: idx % eff_folds for idx, sid in enumerate(sids)}
    return [sid_to_fold[str(w.get("sid") or "")] for w in words]


def _is_valid_gate_entry(cand: object) -> bool:
    if not isinstance(cand, dict):
        return False
    ta = float(cand.get("tau_a", 0.0))
    tb = float(cand.get("tau_b", 0.0))
    disp = cand.get("dispute_words_pct")
    if not (math.isfinite(ta) and math.isfinite(tb)):
        return False
    if ta < 0.01 or tb < 0.02:
        return False
    if disp is not None and float(disp) > 50.0:
        return False
    return True


def validate_gate_dict(raw: dict[str, Any], target_cer: float) -> tuple[bool, list[str]]:
    """Validate a `.gate.json` structure and ensure ``target_cer`` resolves without silent fallback."""
    errors: list[str] = []
    if not isinstance(raw, dict):
        return False, ["gate payload is not a dict"]

    for stratum_key in ("stratum_a", "stratum_b"):
        st = raw.get(stratum_key)
        weights = st.get("weights") if isinstance(st, dict) else None
        if not isinstance(weights, list) or len(weights) != 6:
            errors.append(f"{stratum_key}.weights must be a 6-element list")
        else:
            for idx, val in enumerate(weights):
                try:
                    fval = float(val)
                except (TypeError, ValueError):
                    errors.append(f"{stratum_key}.weights[{idx}] is not numeric")
                    break
                if not math.isfinite(fval) or fval < 0.0:
                    errors.append(f"{stratum_key}.weights[{idx}]={fval} must be finite >= 0")
                    break

    by_target = raw.get("by_target")
    if not isinstance(by_target, dict) or not by_target:
        errors.append("by_target is missing or empty")
        return False, errors

    matched_key: str | None = None
    for k in by_target:
        try:
            if abs(float(k) - float(target_cer)) <= 1e-4:
                matched_key = str(k)
                break
        except (TypeError, ValueError):
            continue

    if matched_key is None:
        errors.append(f"target key {float(target_cer):.2f} missing from by_target keys={sorted(by_target.keys())}")
        return False, errors

    entry = by_target.get(matched_key)
    if not isinstance(entry, dict):
        errors.append(f"by_target[{matched_key}] is not a dict")
        return False, errors

    valid_cand = any(
        _is_valid_gate_entry(entry.get(fld))
        for fld in ("chosen_robust", "chosen_ucb95", "chosen_emp")
    )
    if not valid_cand:
        errors.append(
            f"by_target[{matched_key}] has no valid chosen_robust/chosen_ucb95/chosen_emp "
            "(requires tau_a >= 0.01, tau_b >= 0.02, dispute_words_pct <= 50.0)"
        )
    return len(errors) == 0, errors


class MondrianConformalGate:
    """Two-stratum risk calibration gate loaded from a `.gate.json` artifact."""

    def __init__(
        self,
        *,
        weights_a: np.ndarray,
        weights_b: np.ndarray,
        tau_a: float,
        tau_b: float,
        target_cer_pct: float = 0.10,
        used_ucb95: bool = False,
        used_fallback: bool = False,
        tier0_min_char_conf: float = TIER0_MIN_CHAR_CONF,
        tier0_max_blank_amb: float = TIER0_MAX_BLANK_AMB,
        tier0_min_margin: float = TIER0_MIN_MARGIN,
        raw_json: dict[str, Any] | None = None,
    ) -> None:
        self.weights_a = np.asarray(weights_a, dtype=np.float64)
        self.weights_b = np.asarray(weights_b, dtype=np.float64)
        self.tau_a = float(tau_a)
        self.tau_b = float(tau_b)
        self.target_cer_pct = float(target_cer_pct)
        self.used_ucb95 = bool(used_ucb95)
        self.used_fallback = bool(used_fallback)
        self.tier0_min_char_conf = float(tier0_min_char_conf)
        self.tier0_max_blank_amb = float(tier0_max_blank_amb)
        self.tier0_min_margin = float(tier0_min_margin)
        self._raw_json = dict(raw_json) if raw_json is not None else None

    @classmethod
    def _from_dict(cls, raw: dict[str, Any], target_cer: float = 0.10) -> "MondrianConformalGate":
        """Construct gate from parsed JSON dict for a given target CER%."""
        used_fallback = False
        w_a = np.array(
            (raw.get("stratum_a") or {}).get("weights") or PRIOR_WEIGHTS_A.tolist(),
            dtype=np.float64,
        )
        w_b = np.array(
            (raw.get("stratum_b") or {}).get("weights") or PRIOR_WEIGHTS_B.tolist(),
            dtype=np.float64,
        )
        if w_a.shape != PRIOR_WEIGHTS_A.shape:
            w_a = PRIOR_WEIGHTS_A.copy()
            used_fallback = True
        if w_b.shape != PRIOR_WEIGHTS_B.shape:
            w_b = PRIOR_WEIGHTS_B.copy()
            used_fallback = True

        by_target = raw.get("by_target") or {}
        key = f"{float(target_cer):.2f}"
        if key not in by_target and by_target:
            avail = []
            for k in by_target:
                try:
                    avail.append((abs(float(k) - float(target_cer)), k))
                except ValueError:
                    continue
            if avail:
                key = min(avail, key=lambda x: x[0])[1]
                try:
                    if abs(float(key) - float(target_cer)) > 1e-4:
                        used_fallback = True
                except ValueError:
                    used_fallback = True
            else:
                used_fallback = True
        elif key not in by_target:
            used_fallback = True

        entry = by_target.get(key) or {}
        chosen_rob = entry.get("chosen_robust")
        chosen_ucb = entry.get("chosen_ucb95")
        chosen_emp = entry.get("chosen_emp")

        chosen = None
        used_ucb = False
        for cand, is_ucb in (
            (chosen_rob, True),
            (chosen_ucb, True),
            (chosen_emp, False),
        ):
            if _is_valid_gate_entry(cand):
                chosen = cand
                used_ucb = is_ucb
                break
        if not isinstance(chosen, dict):
            fallback = (
                chosen_emp
                if isinstance(chosen_emp, dict)
                else (
                    chosen_rob
                    if isinstance(chosen_rob, dict)
                    else (chosen_ucb if isinstance(chosen_ucb, dict) else {})
                )
            )
            chosen = {
                "tau_a": max(0.12, float(fallback.get("tau_a", 0.15))),
                "tau_b": max(0.20, float(fallback.get("tau_b", 0.25))),
            }
            used_ucb = False
            used_fallback = True

        tier0_cfg = raw.get("tier0")
        tier0_map = tier0_cfg if isinstance(tier0_cfg, dict) else {}
        return cls(
            weights_a=w_a,
            weights_b=w_b,
            tau_a=max(0.01, float(chosen.get("tau_a", 0.15))),
            tau_b=max(0.02, float(chosen.get("tau_b", 0.25))),
            target_cer_pct=float(entry.get("target_cer_pct", target_cer)),
            used_ucb95=used_ucb,
            used_fallback=used_fallback,
            tier0_min_char_conf=float(tier0_map.get("min_char_conf", TIER0_MIN_CHAR_CONF)),
            tier0_max_blank_amb=float(tier0_map.get("max_blank_amb", TIER0_MAX_BLANK_AMB)),
            tier0_min_margin=float(tier0_map.get("min_margin", TIER0_MIN_MARGIN)),
            raw_json=raw,
        )

    @classmethod
    def from_json(cls, path: Path, target_cer: float = 0.10) -> "MondrianConformalGate":
        """Load weights and thresholds from a `mondrian_2stratum_clopper_pearson` JSON file."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls._from_dict(raw, target_cer=target_cer)

    def with_target_cer(self, target_cer: float) -> "MondrianConformalGate":
        """Return a gate calibrated for `target_cer` without re-reading JSON from disk."""
        if abs(float(target_cer) - float(self.target_cer_pct)) < 1e-6 or self._raw_json is None:
            return self
        return type(self)._from_dict(self._raw_json, target_cer=float(target_cer))

    def evaluate_stratum_a(self, u_feats: list[float] | np.ndarray) -> tuple[float, bool]:
        """Return ``(risk_score, accepted)`` for a Stratum A agreed Tier-1 word."""
        vec = np.asarray(u_feats, dtype=np.float64)
        risk = float(np.dot(vec, self.weights_a))
        return risk, risk <= self.tau_a

    def evaluate_stratum_b(self, u_feats: list[float] | np.ndarray) -> tuple[float, bool]:
        """Return ``(risk_score, accepted)`` for a Stratum B Teacher+AED arbitrated word."""
        vec = np.asarray(u_feats, dtype=np.float64)
        risk = float(np.dot(vec, self.weights_b))
        return risk, risk <= self.tau_b


class BidirAedRescorer:
    """Shared-weight L2R + R2L 1-pass discriminative ONNX Runtime word-window rescorer."""

    def __init__(
        self,
        model_path: Path,
        meta_path: Path | None = None,
        *,
        intra_threads: int = 2,
        device: str | None = None,
    ) -> None:
        import onnxruntime as ort
        from typolith.engines.optical import select_onnx_providers

        self.model_path = Path(model_path)
        if meta_path is None:
            cand = self.model_path.with_name(
                self.model_path.name.replace(".int8.onnx", ".typolith-model.json").replace(
                    ".onnx", ".typolith-model.json"
                )
            )
            if not cand.is_file():
                stem_cand = self.model_path.with_name(f"{self.model_path.stem}.typolith-model.json")
                if stem_cand.is_file():
                    cand = stem_cand
            meta_path = cand

        meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        self.meta = meta
        self.alphabet: list[str] = list(meta["alphabet"])
        self.blank_index: int = int(meta.get("blank_index", 0))
        self.bos_l2r_id: int = int(meta["bos_l2r_id"])
        self.bos_r2l_id: int = int(meta["bos_r2l_id"])
        self.eos_id: int = int(meta["eos_id"])
        self.pad_id: int = int(meta["pad_id"])
        self.max_len: int = int(meta.get("max_len", 192))

        self.char_to_idx: dict[str, int] = {}
        for idx, ch in enumerate(self.alphabet):
            if idx != self.blank_index and ch:
                self.char_to_idx.setdefault(ch, idx)
        self._norm_mode: str = detect_alphabet_norm_mode(self.alphabet)

        self.requested_device = resolve_requested_device(device)
        raw_providers = select_onnx_providers(list(ort.get_available_providers()), device=self.requested_device)
        resolved_providers = [p for p in raw_providers if p != "CoreMLExecutionProvider"] or ["CPUExecutionProvider"]
        has_gpu_ep = any(p in resolved_providers for p in ("CUDAExecutionProvider", "DmlExecutionProvider"))

        active_path = self.model_path
        self.precision: Literal["fp32", "int8"] = "fp32"
        prec_mode = os.environ.get("TYPOLITH_ONNX_PRECISION", "").strip().lower()
        int8_name = str(meta.get("int8_model") or "").strip()
        if not has_gpu_ep and prec_mode != "fp32" and not str(active_path).endswith(".int8.onnx"):
            if int8_name:
                cand_i8 = active_path.parent / int8_name
                if cand_i8.is_file():
                    active_path = cand_i8
                    self.precision = "int8"
            else:
                cand_i8 = active_path.with_suffix(".int8.onnx")
                if cand_i8.is_file():
                    active_path = cand_i8
                    self.precision = "int8"

        try:
            so = ort.SessionOptions()
            configure_ort_session_options(so, resolved_providers, max(1, int(intra_threads)), 1)
            self.session = ort.InferenceSession(
                str(active_path),
                sess_options=so,
                providers=build_ort_provider_specs(resolved_providers, device=self.requested_device, tune_cuda=True),
            )
        except Exception:
            self.precision = "fp32"
            cpu_only = ["CPUExecutionProvider"]
            so_cpu = ort.SessionOptions()
            configure_ort_session_options(so_cpu, cpu_only, max(1, int(intra_threads)), 1)
            self.session = ort.InferenceSession(
                str(self.model_path),
                sess_options=so_cpu,
                providers=cpu_only,
            )
        self.providers: list[str] = list(self.session.get_providers())
        self.output_name = self.session.get_outputs()[0].name

    def _encode_nfd(self, text: str) -> list[int]:
        return encode_text_for_alphabet(
            text,
            self.char_to_idx,
            norm_mode=self._norm_mode,
            max_len=max(1, self.max_len - 2),
        )

    def score_candidates(
        self,
        enc_feat: np.ndarray,
        cand_texts: list[str],
    ) -> tuple[list[float], list[float], list[float]]:
        """Score K candidates in one 2K batched call returning ``(mean_lps, l2r_lps, r2l_lps)``."""
        if not cand_texts:
            return [], [], []
        enc_2d = np.asarray(enc_feat, dtype=np.float32)
        if enc_2d.ndim == 3:
            enc_2d = enc_2d[0]

        k = len(cand_texts)
        encoded = [self._encode_nfd(txt) for txt in cand_texts]
        all_seqs: list[list[int]] = []
        all_bos: list[int] = []
        for seq in encoded:
            all_seqs.append(seq)
            all_bos.append(self.bos_l2r_id)
        for seq in encoded:
            all_seqs.append(list(reversed(seq)))
            all_bos.append(self.bos_r2l_id)

        l_max = max(len(s) + 1 for s in all_seqs)
        token_ids = np.full((2 * k, l_max), self.pad_id, dtype=np.int64)
        target_ids = np.full((2 * k, l_max), self.pad_id, dtype=np.int64)
        for idx, (bos_id, seq) in enumerate(zip(all_bos, all_seqs)):
            in_seq = [bos_id] + seq
            tgt_seq = seq + [self.eos_id]
            token_ids[idx, : len(in_seq)] = in_seq
            target_ids[idx, : len(tgt_seq)] = tgt_seq

        enc_batch = np.repeat(enc_2d[None, :, :], 2 * k, axis=0)
        enc_mask = np.ones((2 * k, enc_2d.shape[0]), dtype=np.float32)
        logits = np.asarray(
            self.session.run(
                [self.output_name],
                {"enc_feat": enc_batch, "enc_mask": enc_mask, "token_ids": token_ids},
            )[0],
            dtype=np.float32,
        )

        row_lps: list[float] = []
        for idx in range(2 * k):
            l_seq = len(all_seqs[idx]) + 1
            _, lp_mat = _to_probs_and_log_probs(logits[idx, :l_seq, :], temperature=1.0)
            lp_tot = 0.0
            for pos in range(l_seq):
                tok = int(target_ids[idx, pos])
                if tok != self.pad_id and 0 <= tok < lp_mat.shape[1]:
                    lp_tot += float(lp_mat[pos, tok])
            row_lps.append(lp_tot)

        l2r_lps = row_lps[:k]
        r2l_lps = row_lps[k:]
        mean_lps = [0.5 * (a + b) for a, b in zip(l2r_lps, r2l_lps)]
        return mean_lps, l2r_lps, r2l_lps


class BookVisualPrototypeBank:
    """Running L2-normalized per-character encoder visual prototype bank (~O(V*D) memory)."""

    def __init__(self, min_count: int = 3) -> None:
        self.min_count = max(1, int(min_count))
        self._sums: dict[str, np.ndarray] = {}
        self._counts: dict[str, int] = {}

    @staticmethod
    def _l2_norm(vec: np.ndarray) -> np.ndarray:
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(arr))
        return arr / max(norm, 1e-8)

    def update(self, ch: str, feat: np.ndarray) -> None:
        """Observe one confident encoder feature vector for character ``ch``."""
        if not ch:
            return
        unit = self._l2_norm(feat)
        if ch not in self._sums:
            self._sums[ch] = unit.copy()
            self._counts[ch] = 1
        else:
            self._sums[ch] = self._sums[ch] + unit
            self._counts[ch] += 1

    def count(self, ch: str) -> int:
        return self._counts.get(ch, 0)

    def similarity(self, ch: str, feat: np.ndarray) -> float | None:
        """Return cosine similarity against the learned prototype for ``ch`` when ready."""
        cnt = self._counts.get(ch, 0)
        if cnt < self.min_count or ch not in self._sums:
            return None
        proto = self._l2_norm(self._sums[ch])
        unit = self._l2_norm(feat)
        if proto.shape != unit.shape:
            return None
        return float(np.dot(proto, unit))

    def pair_similarity(self, ch_a: str, ch_b: str) -> float | None:
        """Return cosine similarity between learned character prototypes for ``ch_a`` and ``ch_b``."""
        if (
            self._counts.get(ch_a, 0) < self.min_count
            or self._counts.get(ch_b, 0) < self.min_count
            or ch_a not in self._sums
            or ch_b not in self._sums
        ):
            return None
        proto_a = self._l2_norm(self._sums[ch_a])
        proto_b = self._l2_norm(self._sums[ch_b])
        if proto_a.shape != proto_b.shape:
            return None
        return float(np.dot(proto_a, proto_b))

    def proto_delta(
        self,
        feat: np.ndarray,
        pred_char: str,
        alt_char: str,
    ) -> float | None:
        """Return ``cos(feat, mu_alt) - cos(feat, mu_pred)`` when both prototypes exist."""
        s_pred = self.similarity(pred_char, feat)
        s_alt = self.similarity(alt_char, feat)
        if s_pred is None or s_alt is None:
            return None
        return float(s_alt - s_pred)


def run_book_retro_pass(
    pages: list[Page],
    *,
    proto_bank: BookVisualPrototypeBank | None = None,
    min_canon_count: int = 3,
    max_rare_count: int = 2,
) -> list[dict[str, Any]]:
    """Collect book-wide rare-vs-frequent skeleton consistency proposals without mutating verified lines."""
    from typolith.proofread.clusters import tokenize_words, word_skeleton

    word_counts: Counter[str] = Counter()
    verified_counts: Counter[str] = Counter()
    skel_to_words: dict[str, set[str]] = defaultdict(set)
    occurrences: list[tuple[str, str, str, str]] = []  # (page_id, line_id, word, skel)

    for page in pages:
        for reg in sorted(page.regions, key=lambda r: r.reading_order):
            for ln in sorted(reg.lines, key=lambda item: item.reading_order):
                if not ln.text:
                    continue
                for tok, _s, _e in tokenize_words(ln.text):
                    skel = word_skeleton(tok)
                    if not skel or skel.isdigit():
                        continue
                    word_counts[tok] += 1
                    skel_to_words[skel].add(tok)
                    if ln.status == "verified":
                        verified_counts[tok] += 1
                    else:
                        occurrences.append((page.id, ln.id, tok, skel))

    proposals: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for pid, lid, tok, skel in occurrences:
        cnt = word_counts[tok]
        if cnt > max_rare_count or (pid, lid, tok) in seen:
            continue
        cands = [
            other
            for other in skel_to_words.get(skel, ())
            if other != tok
            and (word_counts[other] >= max(min_canon_count, cnt * 3) or verified_counts[other] >= 1)
        ]
        if not cands:
            continue
        best = max(cands, key=lambda w: (verified_counts[w] > 0, word_counts[w], w))
        seen.add((pid, lid, tok))
        item: dict[str, Any] = {
            "page_id": pid,
            "line_id": lid,
            "word": tok,
            "suggested": best,
            "word_count": cnt,
            "canon_count": word_counts[best],
            "canon_verified_count": verified_counts[best],
            "reason": "book_retro_skeleton",
            "proto_delta": None,
        }
        if proto_bank is not None and len(tok) == len(best):
            sims = [
                sim
                for a, b in zip(tok, best)
                if a != b and (sim := proto_bank.pair_similarity(a, b)) is not None
            ]
            if sims:
                item["proto_delta"] = round(float(sum(sims) / len(sims)), 4)
        proposals.append(item)
    return proposals


def _ctc_forced_align_frames(
    log_probs: np.ndarray,
    target_ids: list[int],
    blank_index: int = 0,
) -> np.ndarray | None:
    """Monotonic Viterbi CTC forced alignment returning per-frame class IDs."""
    lp = np.asarray(log_probs, dtype=np.float64)
    if lp.ndim != 2 or not target_ids:
        return None
    t_len, vocab = lp.shape
    if t_len < len(target_ids):
        return None
    for cid in target_ids:
        if cid < 0 or cid >= vocab:
            return None

    ext: list[int] = [blank_index]
    for cid in target_ids:
        ext.append(int(cid))
        ext.append(blank_index)
    s_len = len(ext)

    dp = np.full((t_len, s_len), -1e12, dtype=np.float64)
    bp = np.zeros((t_len, s_len), dtype=np.int64)
    dp[0, 0] = lp[0, blank_index]
    bp[0, 0] = 0
    if s_len > 1:
        dp[0, 1] = lp[0, ext[1]]
        bp[0, 1] = 1

    for t in range(1, t_len):
        prev_row = dp[t - 1]
        best_prev = prev_row.copy()
        best_idx = np.arange(s_len, dtype=np.int64)

        cand1 = prev_row[:-1]
        mask1 = cand1 > best_prev[1:]
        best_prev[1:] = np.where(mask1, cand1, best_prev[1:])
        best_idx[1:] = np.where(mask1, np.arange(s_len - 1, dtype=np.int64), best_idx[1:])

        for s in range(2, s_len):
            if ext[s] != blank_index and ext[s] != ext[s - 2]:
                if prev_row[s - 2] > best_prev[s]:
                    best_prev[s] = prev_row[s - 2]
                    best_idx[s] = s - 2

        emit = np.array([lp[t, ext[s]] for s in range(s_len)], dtype=np.float64)
        dp[t] = best_prev + emit
        bp[t] = best_idx

    cur = s_len - 1
    if s_len >= 2 and dp[t_len - 1, s_len - 2] > dp[t_len - 1, s_len - 1]:
        cur = s_len - 2
    if dp[t_len - 1, cur] <= -1e11:
        return None

    aligned = np.empty((t_len,), dtype=np.int64)
    for t in range(t_len - 1, -1, -1):
        aligned[t] = ext[cur]
        cur = int(bp[t, cur])
    return aligned


class BookRidgeHeadAdapter:
    """Gradient-free analytical Ridge residual readout over Teacher encoder features.

    Incrementally accumulates sufficient statistics `(X^T X, X^T R)` from confident
    agreed words and verified user lines without PyTorch or GPU, solving an exact
    closed-form Ridge adjustment with rare-class collapse protection.
    """

    def __init__(
        self,
        vocab_size: int,
        *,
        blank_index: int = 0,
        ridge_lambda: float = 25.0,
        min_total_frames: int = 64,
        min_class_frames: int = 4,
        blend_alpha: float = 0.30,
        residual_gain: float = 4.0,
        max_delta: float = 3.5,
        blank_weight_ratio: float = 0.20,
        error_weight_mult: float = 2.5,
        error_conf_threshold: float = 0.85,
    ) -> None:
        self.vocab_size = max(2, int(vocab_size))
        self.blank_index = int(blank_index)
        self.ridge_lambda = max(1e-3, float(ridge_lambda))
        self.min_total_frames = max(1, int(min_total_frames))
        self.min_class_frames = max(1, int(min_class_frames))
        self.blend_alpha = float(max(0.0, min(1.0, blend_alpha)))
        self.residual_gain = float(residual_gain)
        self.max_delta = max(0.1, float(max_delta))
        self.blank_weight_ratio = max(0.0, min(1.0, float(blank_weight_ratio)))
        self.error_weight_mult = max(1.0, float(error_weight_mult))
        self.error_conf_threshold = float(max(0.0, min(1.0, error_conf_threshold)))

        self._feat_dim: int | None = None
        self._xtx: np.ndarray | None = None
        self._xty: np.ndarray | None = None
        self._class_counts = np.zeros((self.vocab_size,), dtype=np.int64)
        self._total_frames = 0
        self._verified_frames = 0
        self._error_frames = 0
        self._recomputes = 0
        self._active_classes = 0
        self._weights: np.ndarray | None = None
        self._observed_line_ids: set[str] = set()
        self._dirty = False

    def reset(self) -> None:
        """Clear all book-specific accumulated statistics and fitted head weights."""
        self._feat_dim = None
        self._xtx = None
        self._xty = None
        self._class_counts.fill(0)
        self._total_frames = 0
        self._verified_frames = 0
        self._error_frames = 0
        self._recomputes = 0
        self._active_classes = 0
        self._weights = None
        self._observed_line_ids.clear()
        self._dirty = False

    @property
    def is_ready(self) -> bool:
        return (
            self._weights is not None
            and self._total_frames >= self.min_total_frames
            and self._active_classes > 0
        )

    @staticmethod
    def _flatten_feat(enc_feat: np.ndarray) -> np.ndarray:
        arr = np.asarray(enc_feat, dtype=np.float64)
        if arr.ndim == 3:
            arr = arr.reshape(-1, arr.shape[-1])
        elif arr.ndim != 2:
            raise ValueError(f"Expected 2D or 3D enc_feat, got shape {arr.shape}")
        return arr

    def observe_frames(
        self,
        enc_feat: np.ndarray,
        class_ids: np.ndarray,
        *,
        base_logits: np.ndarray | None = None,
        weight: float = 1.0,
        is_verified: bool = False,
        error_weight_mult: float | None = None,
        line_id: str | None = None,
    ) -> int:
        """Accumulate normal-equation statistics `(X^T W X, X^T W R)` for labeled frames."""
        if weight <= 0.0:
            return 0
        if line_id is not None and str(line_id) in self._observed_line_ids:
            return 0
        feat_2d = self._flatten_feat(enc_feat)
        cls_arr = np.asarray(class_ids, dtype=np.int64).reshape(-1)
        if feat_2d.shape[0] != cls_arr.shape[0] or feat_2d.shape[0] == 0:
            return 0

        valid = (cls_arr >= 0) & (cls_arr < self.vocab_size)
        if not bool(np.any(valid)):
            return 0
        feat_2d = feat_2d[valid]
        cls_arr = cls_arr[valid]
        n_frames, feat_dim = feat_2d.shape

        if self._feat_dim is None:
            self._feat_dim = feat_dim
        elif self._feat_dim != feat_dim:
            return 0
        if self._xtx is None or self._xty is None:
            self._xtx = np.zeros((feat_dim + 1, feat_dim + 1), dtype=np.float64)
            self._xty = np.zeros((feat_dim + 1, self.vocab_size), dtype=np.float64)

        x_aug = np.empty((n_frames, feat_dim + 1), dtype=np.float64)
        x_aug[:, :feat_dim] = feat_2d
        x_aug[:, feat_dim] = 1.0

        targets = np.zeros((n_frames, self.vocab_size), dtype=np.float64)
        targets[np.arange(n_frames), cls_arr] = 1.0
        err_mask: np.ndarray | None = None
        eff_err_mult = self.error_weight_mult if error_weight_mult is None else max(1.0, float(error_weight_mult))
        if base_logits is not None:
            lg = np.asarray(base_logits, dtype=np.float32)
            if lg.ndim == 3:
                lg = lg.reshape(-1, lg.shape[-1])
            if lg.shape == (cls_arr.shape[0] if bool(np.all(valid)) else valid.shape[0], self.vocab_size):
                lg_valid = lg[valid] if not bool(np.all(valid)) else lg
                probs = _to_probs_only(lg_valid, temperature=1.0)
                residual = self.residual_gain * (targets - probs.astype(np.float64))
                if eff_err_mult > 1.0:
                    pred_cls = np.argmax(probs, axis=-1)
                    assigned_p = probs[np.arange(n_frames), cls_arr]
                    err_mask = (cls_arr != self.blank_index) & (
                        (pred_cls != cls_arr) | (assigned_p < self.error_conf_threshold)
                    )
            else:
                residual = self.residual_gain * (targets - (1.0 / float(self.vocab_size)))
        else:
            residual = self.residual_gain * (targets - (1.0 / float(self.vocab_size)))

        w_vec = np.where(
            cls_arr == self.blank_index,
            float(weight) * self.blank_weight_ratio,
            float(weight),
        )
        if err_mask is not None and bool(np.any(err_mask)):
            w_vec = np.where(err_mask, w_vec * eff_err_mult, w_vec)
            self._error_frames += int(np.sum(err_mask))
        xw = x_aug * w_vec[:, None]
        assert self._xtx is not None and self._xty is not None
        self._xtx += xw.T @ x_aug
        self._xty += xw.T @ residual

        np.add.at(self._class_counts, cls_arr, 1)
        self._total_frames += n_frames
        if is_verified:
            self._verified_frames += n_frames
        if line_id is not None:
            self._observed_line_ids.add(str(line_id))
        self._dirty = True
        return n_frames

    @staticmethod
    def _encode_text_for_alphabet(
        text: str,
        alphabet: list[str],
        *,
        blank_index: int = 0,
        normalize_unicode: str = "NFC",
    ) -> list[int]:
        char_to_idx: dict[str, int] = {}
        for idx, tok in enumerate(alphabet):
            if idx != blank_index and tok:
                char_to_idx.setdefault(tok, idx)
        for norm_form in (normalize_unicode, "NFD", "NFC"):
            cand = unicodedata.normalize(norm_form, text or "")
            ids = [char_to_idx[ch] for ch in cand if ch in char_to_idx]
            if len(ids) == len(cand) and ids:
                return ids
        fallback = unicodedata.normalize(normalize_unicode, text or "")
        return [char_to_idx[ch] for ch in fallback if ch in char_to_idx]

    def observe_ctc_aligned(
        self,
        enc_feat: np.ndarray,
        base_logits: np.ndarray,
        *,
        text: str | None = None,
        alphabet: list[str] | None = None,
        normalize_unicode: str = "NFC",
        min_frame_prob: float = 0.88,
        weight: float = 1.0,
        is_verified: bool = False,
        error_weight_mult: float | None = None,
        line_id: str | None = None,
    ) -> int:
        """Observe frames using CTC forced alignment when ``text`` is given, else high-confidence frames."""
        if line_id is not None and str(line_id) in self._observed_line_ids:
            return 0
        feat_2d = self._flatten_feat(enc_feat)
        lg_2d = np.asarray(base_logits, dtype=np.float32)
        if lg_2d.ndim == 3:
            lg_2d = lg_2d[0]
        if (
            lg_2d.ndim != 2
            or lg_2d.shape[0] != feat_2d.shape[0]
            or lg_2d.shape[1] != self.vocab_size
        ):
            return 0

        probs, log_probs = _to_probs_and_log_probs(lg_2d, temperature=1.0)
        if text is not None and alphabet is not None:
            target_ids = self._encode_text_for_alphabet(
                text,
                alphabet,
                blank_index=self.blank_index,
                normalize_unicode=normalize_unicode,
            )
            aligned = _ctc_forced_align_frames(log_probs, target_ids, blank_index=self.blank_index)
            if aligned is None:
                return 0
            return self.observe_frames(
                feat_2d,
                aligned,
                base_logits=lg_2d,
                weight=weight,
                is_verified=is_verified,
                error_weight_mult=error_weight_mult,
                line_id=line_id,
            )

        best_idx = np.argmax(probs, axis=-1)
        best_p = np.max(probs, axis=-1)
        keep = best_p >= float(min_frame_prob)
        if not bool(np.any(keep)):
            return 0
        return self.observe_frames(
            feat_2d[keep],
            best_idx[keep],
            base_logits=lg_2d[keep],
            weight=weight,
            is_verified=is_verified,
            error_weight_mult=error_weight_mult,
            line_id=line_id,
        )

    def recompute(self) -> bool:
        """Solve the regularized closed-form Ridge system in pure float64 NumPy."""
        if self._xtx is None or self._xty is None or self._feat_dim is None:
            return False
        if self._total_frames < self.min_total_frames:
            return False

        d_aug = self._feat_dim + 1
        reg = np.eye(d_aug, dtype=np.float64) * self.ridge_lambda
        reg[-1, -1] = 1e-3  # Keep bias minimally regularized.
        w_mat = np.linalg.solve(self._xtx + reg, self._xty)

        active_mask = self._class_counts >= self.min_class_frames
        if not bool(np.any(active_mask)):
            self._weights = None
            self._active_classes = 0
            self._dirty = False
            return False

        w_mat[:, ~active_mask] = 0.0
        self._weights = w_mat.astype(np.float32)
        self._active_classes = int(np.sum(active_mask))
        self._dirty = False
        self._recomputes += 1
        return True

    def set_fitted_weights(
        self,
        weights: np.ndarray,
        *,
        active_classes: int,
        total_frames: int,
        verified_frames: int,
        error_frames: int,
        blend_alpha: float,
        max_delta: float | None = None,
        ridge_lambda: float | None = None,
        observed_line_ids: Iterable[str] = (),
    ) -> None:
        """Install pre-fitted residual head weights (e.g. from convex CE calibration)."""
        w_arr = np.asarray(weights, dtype=np.float32)
        if w_arr.ndim != 2 or w_arr.shape[0] < 2 or w_arr.shape[1] != self.vocab_size:
            raise ValueError(
                f"Expected weights shape (feat_dim+1, {self.vocab_size}), got {w_arr.shape}"
            )
        self._feat_dim = int(w_arr.shape[0] - 1)
        self._weights = w_arr.copy()
        self._xtx = None
        self._xty = None
        self._active_classes = max(0, int(active_classes))
        self._total_frames = max(0, int(total_frames))
        self._verified_frames = max(0, int(verified_frames))
        self._error_frames = max(0, int(error_frames))
        self.blend_alpha = float(max(0.0, min(1.0, blend_alpha)))
        if max_delta is not None:
            self.max_delta = max(0.1, float(max_delta))
        if ridge_lambda is not None:
            self.ridge_lambda = max(1e-5, float(ridge_lambda))
        self._observed_line_ids = {str(lid) for lid in observed_line_ids}
        self._dirty = False
        self._recomputes += 1

    def adapt_logits(
        self,
        enc_feat: np.ndarray,
        base_logits: np.ndarray,
        *,
        alpha: float | None = None,
    ) -> np.ndarray:
        """Apply bounded analytical Ridge correction to Teacher logits when ready."""
        if self._dirty and self._total_frames >= self.min_total_frames:
            self.recompute()
        if not self.is_ready or self._weights is None:
            return base_logits

        eff_alpha = self.blend_alpha if alpha is None else float(max(0.0, min(1.0, alpha)))
        if eff_alpha <= 0.0:
            return base_logits

        lg = np.asarray(base_logits, dtype=np.float32)
        feat = np.asarray(enc_feat, dtype=np.float32)
        squeeze_out = False
        if lg.ndim == 2:
            lg_3d = lg[None, :, :]
            squeeze_out = True
        else:
            lg_3d = lg
        feat_3d = feat[None, :, :] if feat.ndim == 2 else feat
        if feat_3d.shape[:2] != lg_3d.shape[:2] or feat_3d.shape[2] != self._feat_dim:
            return base_logits

        flat_f = feat_3d.reshape(-1, feat_3d.shape[2])
        x_aug = np.empty((flat_f.shape[0], flat_f.shape[1] + 1), dtype=np.float32)
        x_aug[:, : flat_f.shape[1]] = flat_f
        x_aug[:, flat_f.shape[1]] = 1.0
        delta = np.clip(x_aug @ self._weights, -self.max_delta, self.max_delta)
        adapted = (lg_3d + np.float32(eff_alpha) * delta.reshape(lg_3d.shape)).astype(np.float32)
        return adapted[0] if squeeze_out else adapted

    def stats(self) -> dict[str, Any]:
        """Return lightweight runtime telemetry for tests and cascade summaries."""
        return {
            "ready": self.is_ready,
            "total_frames": self._total_frames,
            "verified_frames": self._verified_frames,
            "error_frames": self._error_frames,
            "observed_lines": len(self._observed_line_ids),
            "active_classes": self._active_classes,
            "recomputes": self._recomputes,
            "feat_dim": self._feat_dim,
            "ridge_lambda": self.ridge_lambda,
            "blend_alpha": self.blend_alpha,
        }

    def save(
        self,
        path: str | Path,
        *,
        extra_meta: dict[str, Any] | None = None,
    ) -> Path:
        """Atomically persist accumulated statistics and fitted weights as compressed `.npz`."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "version": 1,
            "vocab_size": self.vocab_size,
            "blank_index": self.blank_index,
            "ridge_lambda": self.ridge_lambda,
            "min_total_frames": self.min_total_frames,
            "min_class_frames": self.min_class_frames,
            "blend_alpha": self.blend_alpha,
            "residual_gain": self.residual_gain,
            "max_delta": self.max_delta,
            "blank_weight_ratio": self.blank_weight_ratio,
            "error_weight_mult": self.error_weight_mult,
            "error_conf_threshold": self.error_conf_threshold,
            "feat_dim": self._feat_dim,
            "total_frames": self._total_frames,
            "verified_frames": self._verified_frames,
            "error_frames": self._error_frames,
            "recomputes": self._recomputes,
            "active_classes": self._active_classes,
            "observed_line_ids": sorted(self._observed_line_ids),
            "extra_meta": dict(extra_meta) if extra_meta else {},
        }
        arrays: dict[str, np.ndarray] = {
            "meta_json": np.array(json.dumps(meta, ensure_ascii=False)),
            "class_counts": self._class_counts.astype(np.int64, copy=False),
        }
        if self._xtx is not None:
            arrays["xtx"] = self._xtx.astype(np.float64, copy=False)
        if self._xty is not None:
            arrays["xty"] = self._xty.astype(np.float64, copy=False)
        if self._weights is not None:
            arrays["weights"] = self._weights.astype(np.float32, copy=False)

        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tf:
            tmp_path = Path(tf.name)
            np.savez_compressed(tf, **arrays)
        try:
            os.replace(tmp_path, target)
        except BaseException:
            if tmp_path.exists():
                tmp_path.unlink()
            raise
        return target

    @classmethod
    def load(cls, path: str | Path) -> tuple[BookRidgeHeadAdapter, dict[str, Any]]:
        """Load a persisted `.npz` book adapter and its companion extra metadata."""
        with np.load(Path(path), allow_pickle=False) as data:
            meta = json.loads(str(data["meta_json"].item()))
            adapter = cls(
                vocab_size=int(meta["vocab_size"]),
                blank_index=int(meta.get("blank_index", 0)),
                ridge_lambda=float(meta.get("ridge_lambda", 25.0)),
                min_total_frames=int(meta.get("min_total_frames", 64)),
                min_class_frames=int(meta.get("min_class_frames", 4)),
                blend_alpha=float(meta.get("blend_alpha", 0.30)),
                residual_gain=float(meta.get("residual_gain", 4.0)),
                max_delta=float(meta.get("max_delta", 3.5)),
                blank_weight_ratio=float(meta.get("blank_weight_ratio", 0.20)),
                error_weight_mult=float(meta.get("error_weight_mult", 2.5)),
                error_conf_threshold=float(meta.get("error_conf_threshold", 0.85)),
            )
            adapter._feat_dim = int(meta["feat_dim"]) if meta.get("feat_dim") is not None else None
            adapter._class_counts = np.asarray(data["class_counts"], dtype=np.int64).copy()
            adapter._xtx = np.asarray(data["xtx"], dtype=np.float64).copy() if "xtx" in data else None
            adapter._xty = np.asarray(data["xty"], dtype=np.float64).copy() if "xty" in data else None
            adapter._weights = np.asarray(data["weights"], dtype=np.float32).copy() if "weights" in data else None
            adapter._total_frames = int(meta.get("total_frames", 0))
            adapter._verified_frames = int(meta.get("verified_frames", 0))
            adapter._error_frames = int(meta.get("error_frames", 0))
            adapter._recomputes = int(meta.get("recomputes", 0))
            adapter._active_classes = int(meta.get("active_classes", 0))
            adapter._observed_line_ids = set(str(x) for x in meta.get("observed_line_ids", []))
            adapter._dirty = False
            extra = meta.get("extra_meta")
            return adapter, (dict(extra) if isinstance(extra, dict) else {})


@dataclass
class BookAdapterSample:
    """Single pre-extracted line sample for fitting and calibrating a book optical adapter."""

    enc_feat: np.ndarray
    base_logits: np.ndarray
    text: str
    line_id: str
    is_corrected: bool = False


def _ctc_greedy_decode_text(
    logits_2d: np.ndarray,
    alphabet: list[str],
    *,
    blank_index: int = 0,
    normalize_unicode: str = "NFC",
) -> str:
    lg = np.asarray(logits_2d, dtype=np.float32)
    if lg.ndim == 3:
        lg = lg[0]
    if lg.ndim != 2 or lg.shape[0] == 0:
        return ""
    best = np.argmax(lg, axis=-1)
    chars: list[str] = []
    prev = -1
    n_alpha = len(alphabet)
    for raw_idx in best:
        idx = int(raw_idx)
        if idx != blank_index and idx != prev and 0 <= idx < n_alpha:
            tok = alphabet[idx]
            if tok:
                chars.append(tok)
        prev = idx
    return unicodedata.normalize(normalize_unicode, "".join(chars))


def _char_edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    prev = list(range(la + 1))
    for j in range(1, lb + 1):
        ch_b = b[j - 1]
        cur = [j]
        for i in range(1, la + 1):
            cost = 0 if a[i - 1] == ch_b else 1
            cur.append(min(cur[i - 1] + 1, prev[i] + 1, prev[i - 1] + cost))
        prev = cur
    return prev[la]


def _fit_residual_ce_weights(
    x_mat: np.ndarray,
    z_mat: np.ndarray,
    y_vec: np.ndarray,
    *,
    vocab_size: int,
    blank_index: int = 0,
    l2_reg: float = 0.03,
    steps: int = 50,
    lr: float = 0.08,
    blank_weight: float = 0.35,
    error_weight_mult: float = 2.0,
    min_class_frames: int = 2,
) -> tuple[np.ndarray, int, int]:
    """Fit L2-regularized convex residual Cross-Entropy weights over frozen encoder features."""
    x_arr = np.asarray(x_mat, dtype=np.float32)
    z_arr = np.asarray(z_mat, dtype=np.float32)
    y_arr = np.asarray(y_vec, dtype=np.int64).reshape(-1)
    n_frames, feat_dim = x_arr.shape
    w_zero = np.zeros((feat_dim + 1, vocab_size), dtype=np.float32)
    if n_frames == 0:
        return w_zero, 0, 0

    feat_scale = np.maximum(np.std(x_arr, axis=0, keepdims=True), np.float32(1e-3)).astype(np.float32)
    xn = np.empty((n_frames, feat_dim + 1), dtype=np.float32)
    xn[:, :feat_dim] = x_arr / feat_scale
    xn[:, feat_dim] = np.float32(1.0)

    base_pred = np.argmax(z_arr, axis=-1)
    w_frame = np.where(y_arr == blank_index, np.float32(blank_weight), np.float32(1.0))
    err_mask = (y_arr != blank_index) & (base_pred != y_arr)
    error_frames = int(np.sum(err_mask))
    if error_weight_mult > 1.0 and error_frames > 0:
        w_frame = np.where(err_mask, w_frame * np.float32(error_weight_mult), w_frame)
    w_norm = (w_frame / np.float32(max(float(np.sum(w_frame)), 1.0))).astype(np.float32)

    cls_counts = np.bincount(y_arr, minlength=vocab_size)
    wrong_counts = (
        np.bincount(base_pred[err_mask], minlength=vocab_size)
        if error_frames > 0
        else np.zeros((vocab_size,), dtype=np.int64)
    )
    active_mask = (cls_counts >= int(min_class_frames)) | (wrong_counts >= int(min_class_frames))
    active_classes = int(np.sum(active_mask))
    if active_classes == 0:
        return w_zero, 0, error_frames

    w_opt = np.zeros((feat_dim + 1, vocab_size), dtype=np.float32)
    m_acc = np.zeros_like(w_opt)
    v_acc = np.zeros_like(w_opt)
    row_idx = np.arange(n_frames)
    reg_vec = np.full((feat_dim + 1, 1), np.float32(max(1e-5, float(l2_reg))), dtype=np.float32)
    reg_vec[feat_dim, 0] = np.float32(max(1e-6, 0.05 * float(l2_reg)))

    n_steps = max(1, int(steps))
    for step in range(1, n_steps + 1):
        logits = z_arr + xn @ w_opt
        logits -= np.max(logits, axis=-1, keepdims=True)
        exp_l = np.exp(logits)
        probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)
        probs[row_idx, y_arr] -= np.float32(1.0)
        probs *= w_norm[:, None]
        grad = xn.T @ probs + reg_vec * w_opt
        grad[:, ~active_mask] = np.float32(0.0)

        cur_lr = float(lr) * 0.5 * (1.0 + math.cos(math.pi * float(step - 1) / float(n_steps)))
        m_acc = np.float32(0.9) * m_acc + np.float32(0.1) * grad
        v_acc = np.float32(0.999) * v_acc + np.float32(0.001) * (grad * grad)
        m_hat = m_acc / np.float32(1.0 - 0.9 ** step)
        v_hat = v_acc / np.float32(1.0 - 0.999 ** step)
        w_opt -= np.float32(cur_lr) * m_hat / (np.sqrt(v_hat) + np.float32(1e-7))
        w_opt[:, ~active_mask] = np.float32(0.0)

    w_raw = w_opt.copy()
    w_raw[:feat_dim, :] /= feat_scale.T
    return w_raw, active_classes, error_frames


def fit_and_calibrate_book_adapter(
    samples: Sequence[BookAdapterSample],
    *,
    vocab_size: int,
    alphabet: list[str],
    blank_index: int = 0,
    normalize_unicode: str = "NFC",
    weight: float = 4.0,
    error_weight_mult: float = 2.0,
    min_calibration_lines: int = 12,
    min_total_frames: int = 32,
    min_class_frames: int = 2,
    lambda_grid: tuple[float, ...] = (0.01, 0.03, 0.10, 0.30),
    alpha_grid: tuple[float, ...] = (0.0, 0.35, 0.65, 0.85, 1.0),
    max_delta: float = 10.0,
    ce_steps: int = 50,
) -> tuple[BookRidgeHeadAdapter, dict[str, Any]]:
    """Fit a book optical adapter via residual Cross-Entropy with dual anti-regression safety gate."""
    del weight  # Kept for signature compatibility with earlier MSE Ridge callers.
    aligned_items: list[tuple[BookAdapterSample, np.ndarray, np.ndarray, np.ndarray, str]] = []
    for sample in samples:
        norm_txt = unicodedata.normalize(normalize_unicode, sample.text or "").strip()
        if not norm_txt:
            continue
        feat_2d = BookRidgeHeadAdapter._flatten_feat(sample.enc_feat).astype(np.float32, copy=False)
        lg_2d = np.asarray(sample.base_logits, dtype=np.float32)
        if lg_2d.ndim == 3:
            lg_2d = lg_2d[0]
        if (
            lg_2d.ndim != 2
            or lg_2d.shape[0] != feat_2d.shape[0]
            or lg_2d.shape[1] != vocab_size
        ):
            continue
        target_ids = BookRidgeHeadAdapter._encode_text_for_alphabet(
            norm_txt,
            alphabet,
            blank_index=blank_index,
            normalize_unicode=normalize_unicode,
        )
        if not target_ids:
            continue
        _, log_probs = _to_probs_and_log_probs(lg_2d, temperature=1.0)
        aligned = _ctc_forced_align_frames(log_probs, target_ids, blank_index=blank_index)
        if aligned is None:
            continue
        aligned_items.append((sample, feat_2d, lg_2d, aligned, norm_txt))

    total_lines = len(aligned_items)
    corrected_lines = sum(1 for item in aligned_items if item[0].is_corrected)
    eff_max_delta = max(0.1, float(max_delta))

    if total_lines == 0:
        empty_adapter = BookRidgeHeadAdapter(
            vocab_size=vocab_size,
            blank_index=blank_index,
            ridge_lambda=0.06,
            min_total_frames=min_total_frames,
            min_class_frames=min_class_frames,
            blend_alpha=0.0,
            max_delta=eff_max_delta,
            error_weight_mult=error_weight_mult,
        )
        return empty_adapter, {
            "calibrated": False,
            "safety_passed": True,
            "safety_gated_noop": True,
            "train_lines": 0,
            "val_lines": 0,
            "total_lines": 0,
            "corrected_lines": 0,
            "base_cer_pct": None,
            "adapted_cer_pct": None,
            "cer_delta_pct": None,
            "base_nll": None,
            "adapted_nll": None,
            "selected_lambda": 0.06,
            "selected_alpha": 0.0,
            "active_classes": 0,
            "total_frames": 0,
            "error_frames": 0,
        }

    total_frames_all = sum(int(it[1].shape[0]) for it in aligned_items)
    feat_dim = int(aligned_items[0][1].shape[1])

    if total_lines >= min_calibration_lines:
        corr_bucket = [it for it in aligned_items if it[0].is_corrected]
        clean_bucket = [it for it in aligned_items if not it[0].is_corrected]
        train_items: list[tuple[BookAdapterSample, np.ndarray, np.ndarray, np.ndarray, str]] = []
        val_items: list[tuple[BookAdapterSample, np.ndarray, np.ndarray, np.ndarray, str]] = []
        for bucket in (corr_bucket, clean_bucket):
            for idx, it in enumerate(bucket):
                if idx % 5 == 0:
                    val_items.append(it)
                else:
                    train_items.append(it)
        while len(val_items) < 3 and len(train_items) > 1:
            val_items.append(train_items.pop())

        x_tr = np.concatenate([it[1] for it in train_items], axis=0).astype(np.float32, copy=False)
        z_tr = np.concatenate([it[2] for it in train_items], axis=0).astype(np.float32, copy=False)
        y_tr = np.concatenate([it[3] for it in train_items], axis=0).astype(np.int64, copy=False)

        val_prepared: list[tuple[np.ndarray, np.ndarray, np.ndarray, str, np.ndarray]] = []
        for _sample, feat_2d, lg_2d, aligned, norm_txt in val_items:
            n_fr, f_dim = feat_2d.shape
            x_aug = np.empty((n_fr, f_dim + 1), dtype=np.float32)
            x_aug[:, :f_dim] = feat_2d
            x_aug[:, f_dim] = 1.0
            eval_idx = np.arange(len(aligned))
            val_prepared.append((x_aug, lg_2d, aligned, norm_txt, eval_idx))

        def _eval_val(deltas: list[np.ndarray] | None, alpha: float) -> tuple[float, float]:
            tot_ed = 0
            tot_chars = 0
            tot_nll = 0.0
            tot_eval_frames = 0
            for idx_v, (_x_aug, lg_2d, aligned, norm_txt, eval_idx) in enumerate(val_prepared):
                if deltas is None or alpha <= 0.0:
                    eff_lg = lg_2d
                else:
                    eff_lg = (lg_2d + np.float32(alpha) * deltas[idx_v]).astype(np.float32)
                pred_txt = _ctc_greedy_decode_text(
                    eff_lg,
                    alphabet,
                    blank_index=blank_index,
                    normalize_unicode=normalize_unicode,
                )
                tot_ed += _char_edit_distance(pred_txt, norm_txt)
                tot_chars += max(1, len(norm_txt))
                _, lp = _to_probs_and_log_probs(eff_lg, temperature=1.0)
                tot_nll += float(-np.sum(lp[eval_idx, aligned[eval_idx]]))
                tot_eval_frames += len(eval_idx)
            cer = float(tot_ed) / float(max(1, tot_chars))
            nll = tot_nll / float(max(1, tot_eval_frames))
            return cer, nll

        base_val_cer, base_val_nll = _eval_val(None, 0.0)
        best_cer = base_val_cer
        best_nll = base_val_nll
        best_lam = 0.10 if 0.10 in lambda_grid else float(lambda_grid[0])
        best_alpha = 0.0

        for lam in lambda_grid:
            eff_l2 = max(1e-5, float(lam))
            w_try, active_cls, _err_fr = _fit_residual_ce_weights(
                x_tr,
                z_tr,
                y_tr,
                vocab_size=vocab_size,
                blank_index=blank_index,
                l2_reg=eff_l2,
                steps=ce_steps,
                error_weight_mult=error_weight_mult,
                min_class_frames=min_class_frames,
            )
            if active_cls == 0:
                continue
            deltas = [
                np.clip(x_aug @ w_try, -eff_max_delta, eff_max_delta).astype(np.float32)
                for x_aug, _lg, _al, _nt, _ei in val_prepared
            ]
            for alpha in alpha_grid:
                a_val = float(max(0.0, min(1.0, alpha)))
                if a_val <= 0.0:
                    continue
                v_cer, v_nll = _eval_val(deltas, a_val)
                # Dual Anti-Regression Safety Gate:
                # Require BOTH strict held-out CER improvement AND >= 8% full-frame NLL reduction.
                if v_cer >= base_val_cer - 1e-12:
                    continue
                if v_nll > base_val_nll * 0.92:
                    continue
                key_cur = (v_cer, v_nll, a_val, -eff_l2)
                key_best = (best_cer, best_nll, best_alpha, -best_lam)
                if best_alpha == 0.0 or key_cur < key_best:
                    best_cer, best_nll, best_lam, best_alpha = v_cer, v_nll, eff_l2, a_val

        final_adapter = BookRidgeHeadAdapter(
            vocab_size=vocab_size,
            blank_index=blank_index,
            ridge_lambda=best_lam,
            min_total_frames=min_total_frames,
            min_class_frames=min_class_frames,
            blend_alpha=best_alpha,
            max_delta=eff_max_delta,
            error_weight_mult=error_weight_mult,
        )
        line_ids = [it[0].line_id for it in aligned_items]
        if best_alpha > 0.0:
            x_all = np.concatenate([it[1] for it in aligned_items], axis=0).astype(np.float32, copy=False)
            z_all = np.concatenate([it[2] for it in aligned_items], axis=0).astype(np.float32, copy=False)
            y_all = np.concatenate([it[3] for it in aligned_items], axis=0).astype(np.int64, copy=False)
            w_full, active_cls, err_frames = _fit_residual_ce_weights(
                x_all,
                z_all,
                y_all,
                vocab_size=vocab_size,
                blank_index=blank_index,
                l2_reg=best_lam,
                steps=ce_steps + 5,
                error_weight_mult=error_weight_mult,
                min_class_frames=min_class_frames,
            )
            final_adapter.set_fitted_weights(
                w_full,
                active_classes=active_cls,
                total_frames=total_frames_all,
                verified_frames=total_frames_all,
                error_frames=err_frames,
                blend_alpha=best_alpha,
                max_delta=eff_max_delta,
                ridge_lambda=best_lam,
                observed_line_ids=line_ids,
            )
        else:
            z_all = np.concatenate([it[2] for it in aligned_items], axis=0).astype(np.float32, copy=False)
            y_all = np.concatenate([it[3] for it in aligned_items], axis=0).astype(np.int64, copy=False)
            err_frames = int(np.sum((y_all != blank_index) & (np.argmax(z_all, axis=-1) != y_all)))
            final_adapter.set_fitted_weights(
                np.zeros((feat_dim + 1, vocab_size), dtype=np.float32),
                active_classes=0,
                total_frames=total_frames_all,
                verified_frames=total_frames_all,
                error_frames=err_frames,
                blend_alpha=0.0,
                max_delta=eff_max_delta,
                ridge_lambda=best_lam,
                observed_line_ids=line_ids,
            )

        st = final_adapter.stats()
        base_cer_pct = round(base_val_cer * 100.0, 2)
        adapted_cer_pct = round((base_val_cer if best_alpha <= 0.0 else best_cer) * 100.0, 2)
        adapted_nll_val = base_val_nll if best_alpha <= 0.0 else best_nll
        report = {
            "calibrated": True,
            "safety_passed": bool(best_cer <= base_val_cer + 1e-12),
            "safety_gated_noop": bool(best_alpha <= 0.0),
            "train_lines": len(train_items),
            "val_lines": len(val_items),
            "total_lines": total_lines,
            "corrected_lines": corrected_lines,
            "base_cer_pct": base_cer_pct,
            "adapted_cer_pct": adapted_cer_pct,
            "cer_delta_pct": round(adapted_cer_pct - base_cer_pct, 2),
            "base_nll": round(base_val_nll, 4),
            "adapted_nll": round(adapted_nll_val, 4),
            "selected_lambda": best_lam,
            "selected_alpha": best_alpha,
            "active_classes": st["active_classes"],
            "total_frames": st["total_frames"],
            "error_frames": st["error_frames"],
        }
        return final_adapter, report

    small_l2 = 0.10
    small_alpha = 0.35
    small_max_delta = min(6.0, eff_max_delta)
    x_all = np.concatenate([it[1] for it in aligned_items], axis=0).astype(np.float32, copy=False)
    z_all = np.concatenate([it[2] for it in aligned_items], axis=0).astype(np.float32, copy=False)
    y_all = np.concatenate([it[3] for it in aligned_items], axis=0).astype(np.int64, copy=False)
    w_small, active_cls, err_frames = _fit_residual_ce_weights(
        x_all,
        z_all,
        y_all,
        vocab_size=vocab_size,
        blank_index=blank_index,
        l2_reg=small_l2,
        steps=40,
        error_weight_mult=error_weight_mult,
        min_class_frames=min_class_frames,
    )
    final_adapter = BookRidgeHeadAdapter(
        vocab_size=vocab_size,
        blank_index=blank_index,
        ridge_lambda=small_l2,
        min_total_frames=min_total_frames,
        min_class_frames=min_class_frames,
        blend_alpha=small_alpha if active_cls > 0 else 0.0,
        max_delta=small_max_delta,
        error_weight_mult=error_weight_mult,
    )
    final_adapter.set_fitted_weights(
        w_small,
        active_classes=active_cls,
        total_frames=total_frames_all,
        verified_frames=total_frames_all,
        error_frames=err_frames,
        blend_alpha=small_alpha if active_cls > 0 else 0.0,
        max_delta=small_max_delta,
        ridge_lambda=small_l2,
        observed_line_ids=[it[0].line_id for it in aligned_items],
    )
    st = final_adapter.stats()
    report = {
        "calibrated": False,
        "safety_passed": True,
        "safety_gated_noop": bool(final_adapter.blend_alpha <= 0.0),
        "train_lines": total_lines,
        "val_lines": 0,
        "total_lines": total_lines,
        "corrected_lines": corrected_lines,
        "base_cer_pct": None,
        "adapted_cer_pct": None,
        "cer_delta_pct": None,
        "base_nll": None,
        "adapted_nll": None,
        "selected_lambda": final_adapter.ridge_lambda,
        "selected_alpha": final_adapter.blend_alpha,
        "active_classes": st["active_classes"],
        "total_frames": st["total_frames"],
        "error_frames": st["error_frames"],
    }
    return final_adapter, report


def arbitrate_book_m7_line(
    *,
    line_id: str,
    cascade_text: str,
    stu_text: str,
    skep_text: str,
    tea_logits: np.ndarray | None,
    stu_logits: np.ndarray | None,
    skep_logits: np.ndarray | None,
    alphabet: Sequence[str],
    blank_index: int = 0,
    normalize_unicode: str = "NFC",
    static_lm: Any = None,
    book_m7_context: Any = None,
) -> tuple[str, float]:
    """Arbitrate one disputed line using Zero-AED Multi-CTC book calibration (``M7_unified``)."""
    if book_m7_context is None or not bool(getattr(book_m7_context, "active", True)):
        return cascade_text, 0.0
    from typolith.engines.book_m7_arbiter import decode_m7_unified_arbiter

    row = {
        "line_id": line_id,
        "cascade_pred": cascade_text,
        "stu_pred": stu_text,
        "skep_pred": skep_text,
    }
    return decode_m7_unified_arbiter(
        row,
        tea_logits,
        stu_logits=stu_logits,
        skep_logits=skep_logits,
        alphabet=alphabet,
        blank_index=blank_index,
        normalize_unicode=normalize_unicode,
        static_lm=static_lm,
        book_lm=getattr(book_m7_context, "book_lm", None),
        clusters=book_m7_context.clusters,
        rel_info=book_m7_context.rel_info,
    )
