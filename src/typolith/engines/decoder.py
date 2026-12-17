"""Selective CTC prefix beam search, structural priors, and compact character n-gram LM."""

from __future__ import annotations

import difflib
import gzip
import hashlib
import json
import math
import os
import re
import struct
import tempfile
import threading
import unicodedata
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path
from typing import Iterable, Literal, NamedTuple, Sequence

import numpy as np

DecoderMode = Literal["auto", "greedy", "beam"]


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.maximum(np.sum(exps, axis=-1, keepdims=True), 1e-12)


def ctc_greedy_decode(
    logits: np.ndarray,
    alphabet: list[str],
    blank_index: int = 0,
    normalize_unicode: str = "NFC",
    temperature: float = 1.0,
) -> tuple[str, float, float]:
    """Decode CTC frame logits into (text, mean_conf, min_char_conf)."""
    arr = np.asarray(logits, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[0] == 0:
        return ("", 0.0, 0.0)

    temp = max(1e-3, float(temperature))
    is_probs = bool(
        arr.ndim == 2
        and arr.shape[0] > 0
        and arr.shape[1] > 0
        and float(arr.min()) >= -1e-5
        and float(arr.max()) <= 1.0 + 1e-5
        and np.allclose(arr.sum(axis=-1), 1.0, atol=1e-2)
    )
    if is_probs and temp == 1.0:
        probs = arr
    elif is_probs:
        probs = _to_probs_only(arr, temperature=temp)
    else:
        probs = _softmax(arr / np.float32(temp) if temp != 1.0 else arr)
    return _greedy_from_probs(probs, alphabet, blank_index, normalize_unicode)


def _greedy_from_probs_full(
    probs: np.ndarray,
    alphabet: list[str],
    blank_index: int,
    normalize_unicode: str,
) -> tuple[str, float, float, list[float], list[float], float]:
    if probs.ndim != 2 or probs.shape[0] == 0:
        return ("", 0.0, 0.0, [], [], 0.0)
    best_idx = np.argmax(probs, axis=-1)
    best_prob = np.max(probs, axis=-1)

    t_len = int(best_idx.shape[0])
    num_classes = int(probs.shape[1])
    chars: list[str] = []
    confs: list[float] = []
    char_confs_raw: list[float] = []
    char_margins_raw: list[float] = []

    t_idx = 0
    while t_idx < t_len:
        cls_idx = int(best_idx[t_idx])
        run_end = t_idx + 1
        while run_end < t_len and int(best_idx[run_end]) == cls_idx:
            run_end += 1
        if cls_idx != blank_index and 0 <= cls_idx < len(alphabet):
            token = alphabet[cls_idx]
            if token:
                peak_rel = int(np.argmax(best_prob[t_idx:run_end]))
                peak_t = t_idx + peak_rel
                peak_prob = float(best_prob[peak_t])
                if num_classes >= 2:
                    p2 = float(np.partition(probs[peak_t], -2)[-2])
                else:
                    p2 = 0.0
                margin_12 = float(math.log(max(peak_prob, 1e-12) / max(p2, 1e-12)))
                chars.append(token)
                confs.append(peak_prob)
                for _ch in token:
                    char_confs_raw.append(peak_prob)
                    char_margins_raw.append(margin_12)
        t_idx = run_end

    if 0 <= blank_index < num_classes:
        blank_mask = best_idx == blank_index
        if bool(np.any(blank_mask)):
            if num_classes >= 2:
                top2_idx = np.argpartition(probs, -2, axis=-1)[:, -2]
            else:
                top2_idx = best_idx
            adj_prev = np.empty(t_len, dtype=best_idx.dtype)
            adj_prev[0] = blank_index
            if t_len > 1:
                adj_prev[1:] = best_idx[:-1]
            adj_next = np.empty(t_len, dtype=best_idx.dtype)
            adj_next[-1] = blank_index
            if t_len > 1:
                adj_next[:-1] = best_idx[1:]
            transition_boundary = (top2_idx != blank_index) & (
                (top2_idx == adj_prev) | (top2_idx == adj_next)
            )
            interior_blank = blank_mask & (~transition_boundary)
            if bool(np.any(interior_blank)):
                max_blank_ambiguity = float(np.max(1.0 - probs[interior_blank, blank_index]))
                max_blank_ambiguity = max(0.0, min(1.0, max_blank_ambiguity))
            else:
                max_blank_ambiguity = 0.0
        else:
            max_blank_ambiguity = 0.0
    else:
        max_blank_ambiguity = 0.0

    raw_text = "".join(chars)
    text, mapped_confs = _map_positions_across_unicode_norm(
        raw_text, char_confs_raw, normalize_unicode, agg="min"
    )
    _, mapped_margins = _map_positions_across_unicode_norm(
        raw_text, char_margins_raw, normalize_unicode, agg="min"
    )
    if not text or not confs:
        return ("", 0.0, 0.0, [], [], max_blank_ambiguity)
    mean_conf = float(sum(confs) / len(confs))
    min_conf = float(min(confs))
    clamped = [max(0.0, min(1.0, float(c))) for c in mapped_confs]
    margins_out = [float(m) for m in mapped_margins]
    return (
        text,
        max(0.0, min(1.0, mean_conf)),
        max(0.0, min(1.0, min_conf)),
        clamped,
        margins_out,
        max_blank_ambiguity,
    )


def _greedy_from_probs_detailed(
    probs: np.ndarray,
    alphabet: list[str],
    blank_index: int,
    normalize_unicode: str,
) -> tuple[str, float, float, list[float]]:
    text, mean_conf, min_conf, clamped, _, _ = _greedy_from_probs_full(
        probs, alphabet, blank_index, normalize_unicode
    )
    return (text, mean_conf, min_conf, clamped)


def _greedy_from_probs(
    probs: np.ndarray,
    alphabet: list[str],
    blank_index: int,
    normalize_unicode: str,
) -> tuple[str, float, float]:
    text, mean_conf, min_conf, _ = _greedy_from_probs_detailed(
        probs, alphabet, blank_index, normalize_unicode
    )
    return (text, mean_conf, min_conf)

def _map_positions_across_unicode_norm(
    raw_str: str,
    raw_pos: list[float],
    normalize_unicode: str,
    *,
    agg: Literal["mean", "min"] = "mean",
) -> tuple[str, list[float]]:
    """Map raw character positions through Unicode normalization (e.g. NFD -> NFC)."""
    norm_str = unicodedata.normalize(normalize_unicode, raw_str)
    if norm_str == raw_str and len(raw_pos) == len(norm_str):
        return norm_str, list(raw_pos)
    if not norm_str:
        return "", []
    if not raw_str or not raw_pos:
        return norm_str, [0.5] * len(norm_str)

    # Group by base character + trailing combining marks so normalization happens per cluster.
    clusters: list[tuple[int, int]] = []
    cur_start = 0
    for idx, ch in enumerate(raw_str):
        if idx > 0 and unicodedata.category(ch) != "Mn":
            clusters.append((cur_start, idx))
            cur_start = idx
    clusters.append((cur_start, len(raw_str)))

    built_parts: list[str] = []
    mapped_pos: list[float] = []
    for s, e in clusters:
        seg_norm = unicodedata.normalize(normalize_unicode, raw_str[s:e])
        if not seg_norm:
            continue
        built_parts.append(seg_norm)
        seg_vals = raw_pos[s:e]
        if len(seg_norm) == len(seg_vals):
            mapped_pos.extend(seg_vals)
        elif len(seg_norm) == 1:
            if agg == "min":
                mapped_pos.append(float(min(seg_vals)))
            else:
                mapped_pos.append(float(sum(seg_vals) / len(seg_vals)))
        else:
            p_lo, p_hi = seg_vals[0], seg_vals[-1]
            for k in range(len(seg_norm)):
                alpha = float(k) / float(max(1, len(seg_norm) - 1))
                mapped_pos.append(p_lo + alpha * (p_hi - p_lo))

    if "".join(built_parts) == norm_str and len(mapped_pos) == len(norm_str):
        return norm_str, mapped_pos

    # Fallback: linear resampling if canonical reordering merged across clusters.
    n_raw = len(raw_pos)
    n_norm = len(norm_str)
    out: list[float] = []
    for i in range(n_norm):
        src_idx = min(n_raw - 1, int(round((i + 0.5) * n_raw / max(1, n_norm) - 0.5)))
        out.append(raw_pos[max(0, src_idx)])
    return norm_str, out


def ctc_align_char_positions(
    logits: np.ndarray,
    text: str,
    alphabet: list[str],
    *,
    blank_index: int = 0,
    normalize_unicode: str = "NFC",
    content_x_start: float = 0.0,
    content_x_end: float = 1.0,
) -> list[float]:
    """Align each character in normalized ``text`` to an approximate x-fraction in [0.0, 1.0] via CTC timestamps."""
    target = unicodedata.normalize(normalize_unicode, str(text))
    if not target:
        return []

    arr = np.asarray(logits, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[0] == 0:
        return [round((i + 0.5) / float(len(target)), 4) for i in range(len(target))]

    t_steps = int(arr.shape[0])
    best_idx = np.argmax(arr, axis=-1)
    denom = max(1e-6, float(content_x_end) - float(content_x_start))

    raw_chars: list[str] = []
    raw_pos: list[float] = []

    def _emit_run(cls_idx: int, t0: int, t1: int) -> None:
        if cls_idx == blank_index or not (0 <= cls_idx < len(alphabet)):
            return
        tok = alphabet[cls_idx]
        if not tok:
            return
        n_ch = len(tok)
        for k, ch in enumerate(tok):
            sub_center = float(t0) + (float(t1 - t0) * (k + 0.5) / float(n_ch))
            f_tensor = sub_center / float(t_steps)
            x_crop = max(0.0, min(1.0, (f_tensor - float(content_x_start)) / denom))
            raw_chars.append(ch)
            raw_pos.append(x_crop)

    run_cls = -1
    run_start = 0
    for t_idx in range(t_steps):
        cls_idx = int(best_idx[t_idx])
        if cls_idx == run_cls:
            continue
        if run_cls != -1 and run_cls != blank_index:
            _emit_run(run_cls, run_start, t_idx)
        run_cls = cls_idx
        run_start = t_idx
    if run_cls != -1 and run_cls != blank_index:
        _emit_run(run_cls, run_start, t_steps)

    greedy_norm, greedy_pos = _map_positions_across_unicode_norm(
        "".join(raw_chars), raw_pos, normalize_unicode
    )
    if not greedy_norm:
        return [round((i + 0.5) / float(len(target)), 4) for i in range(len(target))]

    if greedy_norm == target and len(greedy_pos) == len(target):
        return [round(max(0.0, min(1.0, float(p))), 4) for p in greedy_pos]

    n_target = len(target)
    out = [0.0] * n_target
    known = [False] * n_target
    sm = difflib.SequenceMatcher(a=greedy_norm, b=target, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                out[j1 + k] = greedy_pos[i1 + k]
                known[j1 + k] = True
        elif tag == "replace" and (i2 > i1) and (j2 > j1):
            p_lo = greedy_pos[i1]
            p_hi = greedy_pos[i2 - 1]
            span_len = j2 - j1
            if span_len == 1:
                out[j1] = 0.5 * (p_lo + p_hi)
                known[j1] = True
            else:
                for k in range(span_len):
                    out[j1 + k] = p_lo + (float(k) / float(span_len - 1)) * (p_hi - p_lo)
                    known[j1 + k] = True

    idx = 0
    while idx < n_target:
        if known[idx]:
            idx += 1
            continue
        gap_start = idx
        while idx < n_target and not known[idx]:
            idx += 1
        gap_end = idx
        left_p = out[gap_start - 1] if gap_start > 0 else 0.0
        right_p = out[gap_end] if gap_end < n_target else 1.0
        if right_p < left_p:
            right_p = left_p
        gap_len = gap_end - gap_start
        for k in range(gap_len):
            frac = float(k + 1) / float(gap_len + 1)
            out[gap_start + k] = left_p + frac * (right_p - left_p)

    return [round(max(0.0, min(1.0, float(v))), 4) for v in out]


_WORD_RE = re.compile(r"[^\W\d_]+", flags=re.UNICODE)
_NEG_INF = -1e30


def _iter_words(text: str) -> list[str]:
    words: list[str] = []
    cur: list[str] = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat in ("Mn", "Me"):
            if cur:
                cur.append(ch)
            continue
        if cat.startswith("L"):
            cur.append(ch)
        elif cur:
            words.append("".join(cur))
            cur = []
    if cur:
        words.append("".join(cur))
    return words


def _logaddexp(a: float, b: float) -> float:
    if a <= _NEG_INF * 0.5:
        return b
    if b <= _NEG_INF * 0.5:
        return a
    if a < b:
        a, b = b, a
    return a + math.log1p(math.exp(b - a))


def _is_cyrillic_char(ch: str) -> bool:
    code = ord(ch)
    return (
        (0x0400 <= code <= 0x052F)
        or (0x2DE0 <= code <= 0x2DFF)
        or (0xA640 <= code <= 0xA69F)
        or (0x1C80 <= code <= 0x1C8F)
    )


def _is_latin_char(ch: str) -> bool:
    code = ord(ch)
    return (
        (0x0041 <= code <= 0x005A)
        or (0x0061 <= code <= 0x007A)
        or (0x00C0 <= code <= 0x024F)
        or (0x1E00 <= code <= 0x1EFF)
    )


def _is_greek_char(ch: str) -> bool:
    code = ord(ch)
    return (0x0370 <= code <= 0x03FF) or (0x1F00 <= code <= 0x1FFF)


def compute_structural_penalty(
    text: str,
    *,
    mixed_script_weight: float = 2.0,
    bad_diacritic_weight: float = 1.8,
) -> float:
    """Penalize mixed Cyrillic/Latin words and invalid or dangling combining diacritics."""
    if not text:
        return 0.0

    penalty = 0.0
    for word in _iter_words(text):
        cyr = 0
        lat = 0
        grc = 0
        for ch in word:
            if unicodedata.category(ch) in ("Mn", "Me"):
                continue
            if _is_cyrillic_char(ch):
                cyr += 1
            elif _is_latin_char(ch):
                lat += 1
            elif _is_greek_char(ch):
                grc += 1
        n_scripts = int(cyr > 0) + int(lat > 0) + int(grc > 0)
        if n_scripts >= 2:
            penalty += mixed_script_weight * float((cyr + lat + grc) - max(cyr, lat, grc))

    nfd = unicodedata.normalize("NFD", text)
    seen_marks: list[str] = []
    has_base = False
    for ch in nfd:
        cat = unicodedata.category(ch)
        if cat == "Mn":
            if not has_base:
                penalty += bad_diacritic_weight
                continue
            if ch in seen_marks:
                penalty += bad_diacritic_weight
            seen_marks.append(ch)
            if len(seen_marks) > 3:
                penalty += bad_diacritic_weight
        else:
            seen_marks.clear()
            has_base = not (cat.startswith("Z") or cat.startswith("P") or cat.startswith("C"))

    # Flag multiple combining titlo marks (\u0483) per word unless they sit in spaced scriptio continua.
    word_chars: list[str] = []

    def _titlo_excess(chars: list[str]) -> int:
        nfd_w = unicodedata.normalize("NFD", "".join(chars))
        titlo_positions: list[int] = []
        base_idx = -1
        for wch in nfd_w:
            if unicodedata.combining(wch) == 0 and unicodedata.category(wch).startswith("L"):
                base_idx += 1
            elif wch == "\u0483" and base_idx >= 0:
                titlo_positions.append(base_idx)
        titlo_cnt = len(titlo_positions)
        if titlo_cnt <= 1:
            return 0
        base_len = base_idx + 1
        min_gap_ok = all((b - a) >= 2 for a, b in zip(titlo_positions, titlo_positions[1:]))
        if base_len >= 12 and min_gap_ok:
            max_titlos = max(2, base_len // 7)
            return max(0, titlo_cnt - max_titlos)
        return titlo_cnt - 1

    for ch in text:
        cat = unicodedata.category(ch)
        if cat.startswith("L") or cat == "Mn":
            word_chars.append(ch)
        elif word_chars:
            excess = _titlo_excess(word_chars)
            if excess > 0:
                penalty += bad_diacritic_weight * float(excess)
            word_chars.clear()
    if word_chars:
        excess = _titlo_excess(word_chars)
        if excess > 0:
            penalty += bad_diacritic_weight * float(excess)

    return float(penalty)


def alphabet_script_count(alphabet: Sequence[str], *, blank_index: int = 0) -> int:
    """Return how many of Cyrillic/Latin/Greek have at least 3 distinct base letters in ``alphabet``."""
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
            if _is_cyrillic_char(ch):
                cyr.add(ch)
            elif _is_latin_char(ch):
                lat.add(ch)
            elif _is_greek_char(ch):
                grc.add(ch)
    return int(len(cyr) >= 3) + int(len(lat) >= 3) + int(len(grc) >= 3)


_ROMAN_WORD_RE = re.compile(r"^[IVXLCDM]+$")


def apply_word_script_logit_mask(
    logits: np.ndarray,
    alphabet: Sequence[str],
    *,
    blank_index: int = 0,
    threshold: float = 0.68,
) -> np.ndarray:
    """Suppress minority-script letter logits inside confidently single-script word spans."""
    if threshold <= 0.0:
        return logits
    arr_in = np.asarray(logits, dtype=np.float32)
    if arr_in.size == 0:
        return logits
    if alphabet_script_count(alphabet, blank_index=blank_index) < 2:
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
            if _is_cyrillic_char(ch):
                cyr_idx.append(idx)
            elif _is_latin_char(ch):
                lat_idx.append(idx)
            elif _is_greek_char(ch):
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
        word_str = "".join(word_chars)
        if _ROMAN_WORD_RE.match(word_str):
            continue

        letter_frames = [ft for ft in range(t0, t1) if int(argmax[ft]) in letter_set]
        if not letter_frames:
            continue
        frame_arr = np.asarray(letter_frames, dtype=np.int64)
        frame_probs = probs[frame_arr]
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
        script_lists = (cyr_idx, lat_idx, grc_idx)
        other_idx: list[int] = []
        for s_i, idxs in enumerate(script_lists):
            if s_i != dom:
                other_idx.extend(idxs)
        if not other_idx:
            continue
        out[t0:t1, other_idx] = -1e9

    if out_shape is not None:
        return out.reshape(out_shape).astype(np.float32, copy=False)
    return out.astype(np.float32, copy=False)


_CHAR_LM_CACHE_MAX = 16
_CHAR_LM_CACHE: "OrderedDict[tuple[str, int, int], CharNgramLM]" = OrderedDict()
_CHAR_LM_LOCK = threading.Lock()


def _charlm_cache_file(resolved: Path) -> Path:
    digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:16]
    return Path.home() / ".cache" / "typolith" / "charlm" / f"{digest}.bin"


class CharNgramLM:
    """Compact stupid-backoff character n-gram language model stored as gzipped JSON."""

    _MAGIC = b"TLMX\x01"

    def __init__(
        self,
        *,
        order: int = 5,
        min_count: int = 2,
        backoff_alpha: float = 0.4,
        tables: list[dict[str, dict[str, float]]] | None = None,
    ) -> None:
        self.order = max(1, int(order))
        self.min_count = max(1, int(min_count))
        self.backoff_alpha = float(backoff_alpha)
        self.log_alpha = math.log(max(1e-6, self.backoff_alpha))
        self.tables: list[dict[str, dict[str, float]]] = tables or [{} for _ in range(self.order)]
        self.vocab_size = max(32, len(self.tables[0].get("", {})))
        self._refresh_fast()

    def _refresh_fast(self) -> None:
        self._uni = self.tables[0].get("", {}) if self.tables else {}
        self._unk_logp = math.log(0.5 / float(max(32, self.vocab_size)))
        self._pad_prefix = "\u0002" * max(0, self.order - 1)

    @classmethod
    def train_from_texts(
        cls,
        texts: Iterable[str],
        *,
        order: int = 5,
        min_count: int = 2,
        backoff_alpha: float = 0.4,
        normalize_unicode: str = "NFC",
    ) -> "CharNgramLM":
        """Train interpolated stupid-backoff character n-gram tables from reference lines."""
        order = max(1, int(order))
        min_count = max(1, int(min_count))
        counts: list[dict[str, Counter[str]]] = [defaultdict(Counter) for _ in range(order)]
        chars: set[str] = set()

        for raw in texts:
            line = unicodedata.normalize(normalize_unicode, str(raw)).strip()
            if not line:
                continue
            padded = ("\u0002" * (order - 1)) + line + "\u0003"
            chars.update(padded)
            for idx in range(order - 1, len(padded)):
                ch = padded[idx]
                for n in range(1, order + 1):
                    ctx = "" if n == 1 else padded[idx - n + 1 : idx]
                    counts[n - 1][ctx][ch] += 1

        vocab_size = max(32, len(chars))
        tables: list[dict[str, dict[str, float]]] = [{} for _ in range(order)]

        # Unigram with Laplace smoothing
        uni = counts[0].get("", Counter())
        uni_total = float(sum(uni.values())) + 0.5 * float(vocab_size)
        tables[0][""] = {
            ch: round(math.log((float(cnt) + 0.5) / max(1.0, uni_total)), 5)
            for ch, cnt in uni.items()
        }

        for n_idx in range(1, order):
            cur_tbl: dict[str, dict[str, float]] = {}
            for ctx, ctr in counts[n_idx].items():
                filtered = {ch: cnt for ch, cnt in ctr.items() if cnt >= min_count}
                if not filtered:
                    continue
                total = float(sum(ctr.values()))
                cur_tbl[ctx] = {
                    ch: round(math.log(float(cnt) / max(1.0, total)), 5)
                    for ch, cnt in filtered.items()
                }
            tables[n_idx] = cur_tbl

        lm = cls(order=order, min_count=min_count, backoff_alpha=backoff_alpha, tables=tables)
        lm.vocab_size = vocab_size
        lm._refresh_fast()
        return lm

    def score_char(self, context: str, ch: str) -> float:
        """Compute log probability of ``ch`` given trailing context."""
        order = self.order
        tables = self.tables
        log_alpha = self.log_alpha
        penalty = 0.0
        ctx = context[-(order - 1) :] if order > 1 else ""
        for n_idx in range(order - 1, 0, -1):
            sub_ctx = ctx[-n_idx:]
            if len(sub_ctx) == n_idx:
                row = tables[n_idx].get(sub_ctx)
                if row is not None and ch in row:
                    return float(row[ch]) + penalty
            penalty += log_alpha
        uni = self._uni
        if ch in uni:
            return float(uni[ch]) + penalty
        return self._unk_logp + penalty

    def score_text(self, text: str) -> float:
        """Score a normalized text line (total log probability in nats)."""
        if not text:
            return -50.0
        order = self.order
        padded = self._pad_prefix + text + "\u0003"
        tables = self.tables
        log_alpha = self.log_alpha
        uni = self._uni
        unk = self._unk_logp
        total = 0.0
        for idx in range(order - 1, len(padded)):
            ch = padded[idx]
            penalty = 0.0
            found = False
            for n_idx in range(order - 1, 0, -1):
                row = tables[n_idx].get(padded[idx - n_idx : idx])
                if row is not None and ch in row:
                    total += float(row[ch]) + penalty
                    found = True
                    break
                penalty += log_alpha
            if found:
                continue
            if ch in uni:
                total += float(uni[ch]) + penalty
            else:
                total += unk + penalty
        return total

    def save_bin(self, path: Path) -> Path:
        """Persist tables in the compact custom binary format (no pickle/marshal)."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        parts: list[bytes] = [
            self._MAGIC,
            struct.pack("<BIfI", self.order, self.min_count, self.backoff_alpha, self.vocab_size),
            struct.pack("<I", len(self.tables)),
        ]
        for tbl in self.tables:
            parts.append(struct.pack("<I", len(tbl)))
            for ctx, row in tbl.items():
                cb = ctx.encode("utf-8")
                parts.append(struct.pack("<I", len(cb)) + cb + struct.pack("<I", len(row)))
                for ch, lp in row.items():
                    chb = ch.encode("utf-8")
                    parts.append(struct.pack("<I", len(chb)) + chb + struct.pack("<f", float(lp)))
        data = b"".join(parts)
        fd, tmp = tempfile.mkstemp(dir=str(out.parent), prefix=out.name + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            os.replace(tmp, out)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        return out

    @classmethod
    def _from_bin_bytes(cls, data: bytes) -> "CharNgramLM":
        mlen = len(cls._MAGIC)
        if data[:mlen] != cls._MAGIC:
            raise ValueError("not a TLMX binary char LM")
        pos = mlen
        total = len(data)

        def _need(n: int) -> None:
            if n < 0 or pos + n > total:
                raise ValueError("truncated or corrupt TLMX data")

        _need(struct.calcsize("<BIfI"))
        order, min_count, alpha, vocab = struct.unpack_from("<BIfI", data, pos)
        pos += struct.calcsize("<BIfI")
        _need(4)
        (n_tables,) = struct.unpack_from("<I", data, pos)
        pos += 4
        if order < 1 or n_tables > 1024:
            raise ValueError("corrupt TLMX header")
        tables: list[dict[str, dict[str, float]]] = []
        for _ in range(n_tables):
            _need(4)
            (n_ctx,) = struct.unpack_from("<I", data, pos)
            pos += 4
            tbl: dict[str, dict[str, float]] = {}
            for _c in range(n_ctx):
                _need(4)
                (clen,) = struct.unpack_from("<I", data, pos)
                pos += 4
                _need(clen + 4)
                ctx = data[pos : pos + clen].decode("utf-8")
                pos += clen
                (n_ent,) = struct.unpack_from("<I", data, pos)
                pos += 4
                row: dict[str, float] = {}
                for _e in range(n_ent):
                    _need(4)
                    (elen,) = struct.unpack_from("<I", data, pos)
                    pos += 4
                    _need(elen + 4)
                    ch = data[pos : pos + elen].decode("utf-8")
                    pos += elen
                    (lp,) = struct.unpack_from("<f", data, pos)
                    pos += 4
                    row[ch] = float(lp)
                tbl[ctx] = row
            tables.append(tbl)
        if pos != total:
            raise ValueError("trailing bytes in TLMX data")
        lm = cls(order=order, min_count=min_count, backoff_alpha=float(alpha), tables=tables or None)
        lm.vocab_size = int(vocab)
        lm._refresh_fast()
        return lm

    @classmethod
    def load_bin(cls, path: Path) -> "CharNgramLM":
        """Load a model saved by :meth:`save_bin`."""
        return cls._from_bin_bytes(Path(path).read_bytes())

    def save(self, path: Path) -> Path:
        """Persist model tables to compact gzipped JSON."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "order": self.order,
            "min_count": self.min_count,
            "backoff_alpha": self.backoff_alpha,
            "vocab_size": self.vocab_size,
            "tables": self.tables,
        }
        with gzip.open(out, "wt", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, separators=(",", ":"))
        return out

    @classmethod
    def _load_json_gz(cls, path: Path) -> "CharNgramLM":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            payload = json.load(fh)
        lm = cls(
            order=int(payload.get("order", 5)),
            min_count=int(payload.get("min_count", 2)),
            backoff_alpha=float(payload.get("backoff_alpha", 0.4)),
            tables=payload.get("tables", []),
        )
        lm.vocab_size = int(payload.get("vocab_size", lm.vocab_size))
        lm._refresh_fast()
        return lm

    @classmethod
    def _load_uncached(cls, resolved: Path, mtime_ns: int) -> "CharNgramLM":
        with open(resolved, "rb") as fh:
            head = fh.read(len(cls._MAGIC))
        if head == cls._MAGIC:
            return cls.load_bin(resolved)
        cache_file = _charlm_cache_file(resolved)
        for cand in (resolved.with_suffix(".bin"), cache_file):
            try:
                if cand != resolved and cand.is_file() and cand.stat().st_mtime_ns >= mtime_ns:
                    return cls.load_bin(cand)
            except (OSError, ValueError, struct.error, UnicodeDecodeError):
                continue
        lm = cls._load_json_gz(resolved)
        try:
            lm.save_bin(cache_file)
        except Exception:
            pass
        return lm

    @classmethod
    def load(cls, path: Path) -> "CharNgramLM":
        """Load model tables (gzipped JSON or TLMX binary) with a thread-safe LRU cache."""
        resolved = Path(path).resolve()
        st = resolved.stat()
        key = (str(resolved), st.st_mtime_ns, st.st_size)
        with _CHAR_LM_LOCK:
            hit = _CHAR_LM_CACHE.get(key)
            if hit is not None:
                _CHAR_LM_CACHE.move_to_end(key)
                return hit
        lm = cls._load_uncached(resolved, st.st_mtime_ns)
        with _CHAR_LM_LOCK:
            _CHAR_LM_CACHE[key] = lm
            _CHAR_LM_CACHE.move_to_end(key)
            while len(_CHAR_LM_CACHE) > _CHAR_LM_CACHE_MAX:
                _CHAR_LM_CACHE.popitem(last=False)
        return lm


class BlendedCharLM:
    """Convex combination of a base model CharNgramLM and an adapted book CharNgramLM."""

    def __init__(
        self,
        base_lm: CharNgramLM,
        book_lm: CharNgramLM,
        book_weight: float = 0.45,
    ) -> None:
        self.base_lm = base_lm
        self.book_lm = book_lm
        self.book_weight = max(0.0, min(1.0, float(book_weight)))

    def score_char(self, context: str, ch: str) -> float:
        w = self.book_weight
        return (1.0 - w) * self.base_lm.score_char(context, ch) + w * self.book_lm.score_char(context, ch)

    def score_text(self, text: str) -> float:
        w = self.book_weight
        return (1.0 - w) * self.base_lm.score_text(text) + w * self.book_lm.score_text(text)


def _to_probs_only(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    temp = max(1e-3, float(temperature))
    arr = np.asarray(logits, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    is_probs = bool(
        arr.ndim == 2
        and arr.shape[0] > 0
        and arr.shape[1] > 0
        and float(arr.min()) >= -1e-5
        and float(arr.max()) <= 1.0 + 1e-5
        and np.allclose(arr.sum(axis=-1), 1.0, atol=1e-2)
    )
    if is_probs:
        probs = np.clip(arr, 1e-12, 1.0)
        if temp == 1.0:
            return probs
        arr = np.log(probs)
    if temp != 1.0:
        arr = arr / np.float32(temp)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    sum_exp = np.maximum(np.sum(exps, axis=-1, keepdims=True), 1e-12)
    return exps / sum_exp


def _to_probs_and_log_probs(
    logits: np.ndarray, temperature: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    temp = max(1e-3, float(temperature))
    arr = np.asarray(logits, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    is_probs = bool(
        arr.ndim == 2
        and arr.shape[0] > 0
        and arr.shape[1] > 0
        and float(arr.min()) >= -1e-5
        and float(arr.max()) <= 1.0 + 1e-5
        and np.allclose(arr.sum(axis=-1), 1.0, atol=1e-2)
    )
    if is_probs:
        probs = np.clip(arr, 1e-12, 1.0)
        if temp == 1.0:
            return probs, np.log(probs)
        arr = np.log(probs)
    if temp != 1.0:
        arr = arr / np.float32(temp)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    sum_exp = np.maximum(np.sum(exps, axis=-1, keepdims=True), 1e-12)
    probs = exps / sum_exp
    log_probs = shifted - np.log(sum_exp)
    return probs, log_probs


def ctc_prefix_beam_decode(
    logits: np.ndarray,
    alphabet: list[str],
    *,
    blank_index: int = 0,
    normalize_unicode: str = "NFC",
    beam_width: int = 12,
    top_k_per_step: int = 8,
    blank_skip_prob: float = 0.995,
    temperature: float = 1.0,
) -> list[tuple[str, float]]:
    """Run CTC prefix beam search returning ranked [(normalized_text, log_prob), ...]."""
    arr = np.asarray(logits, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[0] == 0:
        return []

    probs, log_probs = _to_probs_and_log_probs(arr, temperature=temperature)
    return _ctc_prefix_beam_from_probs(
        probs,
        log_probs,
        alphabet,
        blank_index=blank_index,
        normalize_unicode=normalize_unicode,
        beam_width=beam_width,
        top_k_per_step=top_k_per_step,
        blank_skip_prob=blank_skip_prob,
    )


def _ctc_prefix_beam_from_probs(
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

        # Candidate non-blank tokens: top-k by log-prob at frame t
        if s_top != blank_index and float(frame_max[t]) >= blank_skip_prob:
            # Peaked non-blank frame: only the dominant token can matter.
            cand_indices = [s_top]
        elif num_classes - 1 <= top_k:
            cand_indices = [idx for idx in range(num_classes) if idx != blank_index]
        else:
            # Partial sort indices
            top_indices = np.argpartition(lp_row, -min(num_classes, top_k + 1))[-(top_k + 1) :]
            cand_indices = [int(i) for i in top_indices if int(i) != blank_index]
            cand_indices.sort(key=lambda i: float(lp_row[i]), reverse=True)
            cand_indices = cand_indices[:top_k]

        next_beam = {}
        for prefix, (p_b, p_nb) in beam.items():
            # 1. Blank transition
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
                    # Repeat same token without intervening blank
                    cur_b, cur_nb = next_beam.get(prefix, (_NEG_INF, _NEG_INF))
                    next_beam[prefix] = (cur_b, _logaddexp(cur_nb, p_nb + lp_s))
                    # Transition from blank to same token extends prefix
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


class DecodeResult(NamedTuple):
    """Detailed CTC decode output exposing per-character confidences and N-best candidates."""

    text: str
    mean_conf: float
    min_char_conf: float
    char_confs: list[float]
    candidates: list[tuple[str, float]]
    greedy_text: str
    structural_penalty: float
    char_margins: tuple[float, ...] = ()
    max_blank_ambiguity: float = 0.0


def selective_ctc_decode_detailed(
    logits: np.ndarray,
    alphabet: list[str],
    *,
    blank_index: int = 0,
    normalize_unicode: str = "NFC",
    mode: DecoderMode = "auto",
    beam_trigger_conf: float = 0.55,
    beam_width: int = 12,
    top_k_per_step: int = 8,
    char_lm: CharNgramLM | BlendedCharLM | None = None,
    lm_weight: float = 0.25,
    mixed_script_weight: float = 2.0,
    bad_diacritic_weight: float = 1.8,
    temperature: float = 1.0,
    word_script_mask_threshold: float | None = None,
    force_beam_for_uncertain: bool = False,
    uncertain_char_conf: float = 0.82,
) -> DecodeResult:
    """Decode CTC logits returning selected text, char confidences, and beam N-best candidates."""
    arr = np.asarray(logits, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[0] == 0:
        return DecodeResult("", 0.0, 0.0, [], [], "", 0.0, (), 0.0)
    eff_mask_thresh = (
        float(word_script_mask_threshold)
        if word_script_mask_threshold is not None
        else (0.68 if alphabet_script_count(alphabet, blank_index=blank_index) >= 3 else 0.0)
    )
    if eff_mask_thresh > 0.0:
        arr = apply_word_script_logit_mask(
            arr, alphabet, blank_index=blank_index, threshold=eff_mask_thresh
        )
    probs, log_probs = _to_probs_and_log_probs(arr, temperature=temperature)
    greedy_text, mean_conf, min_char_conf, char_confs, char_margins, max_blank_amb = _greedy_from_probs_full(
        probs, alphabet, blank_index, normalize_unicode
    )
    margins_t = tuple(char_margins)
    greedy_penalty = compute_structural_penalty(
        greedy_text,
        mixed_script_weight=mixed_script_weight,
        bad_diacritic_weight=bad_diacritic_weight,
    )
    if mode == "greedy":
        return DecodeResult(
            greedy_text,
            mean_conf,
            min_char_conf,
            char_confs,
            [(greedy_text, 0.0)] if greedy_text else [],
            greedy_text,
            greedy_penalty,
            margins_t,
            max_blank_amb,
        )

    needs_beam_for_checker = bool(force_beam_for_uncertain and min_char_conf < uncertain_char_conf)
    if (
        mode == "auto"
        and greedy_text
        and min_char_conf >= beam_trigger_conf
        and greedy_penalty <= 0.0
        and not needs_beam_for_checker
    ):
        return DecodeResult(
            greedy_text,
            mean_conf,
            min_char_conf,
            char_confs,
            [(greedy_text, 0.0)],
            greedy_text,
            greedy_penalty,
            margins_t,
            max_blank_amb,
        )

    candidates = _ctc_prefix_beam_from_probs(
        probs,
        log_probs,
        alphabet,
        blank_index=blank_index,
        normalize_unicode=normalize_unicode,
        beam_width=beam_width,
        top_k_per_step=top_k_per_step,
    )
    if not candidates:
        return DecodeResult(
            greedy_text,
            mean_conf,
            min_char_conf,
            char_confs,
            [(greedy_text, 0.0)] if greedy_text else [],
            greedy_text,
            greedy_penalty,
            margins_t,
            max_blank_amb,
        )

    best_text = greedy_text
    best_score = _NEG_INF
    best_penalty = greedy_penalty
    seen_texts: set[str] = set()
    for cand_text, ctc_lp in candidates:
        seen_texts.add(cand_text)
        lm_bonus = (lm_weight * char_lm.score_text(cand_text)) if (char_lm is not None and lm_weight > 0.0) else 0.0
        penalty = compute_structural_penalty(
            cand_text,
            mixed_script_weight=mixed_script_weight,
            bad_diacritic_weight=bad_diacritic_weight,
        )
        total = float(ctc_lp) + float(lm_bonus) - float(penalty)
        if total > best_score:
            best_score = total
            best_text = cand_text
            best_penalty = penalty

    if greedy_text and greedy_text not in seen_texts:
        chosen = best_text or greedy_text
        return DecodeResult(
            chosen,
            mean_conf,
            min_char_conf,
            char_confs,
            candidates,
            greedy_text,
            best_penalty if best_text else greedy_penalty,
            margins_t,
            max_blank_amb,
        )
    return DecodeResult(
        best_text,
        mean_conf,
        min_char_conf,
        char_confs,
        candidates,
        greedy_text,
        best_penalty,
        margins_t,
        max_blank_amb,
    )


def selective_ctc_decode(
    logits: np.ndarray,
    alphabet: list[str],
    *,
    blank_index: int = 0,
    normalize_unicode: str = "NFC",
    mode: DecoderMode = "auto",
    beam_trigger_conf: float = 0.55,
    beam_width: int = 12,
    top_k_per_step: int = 8,
    char_lm: CharNgramLM | BlendedCharLM | None = None,
    lm_weight: float = 0.25,
    mixed_script_weight: float = 2.0,
    bad_diacritic_weight: float = 1.8,
    temperature: float = 1.0,
    word_script_mask_threshold: float | None = None,
) -> tuple[str, float, float]:
    """Decode CTC logits via greedy fast-path plus selective prefix beam search + structural priors."""
    res = selective_ctc_decode_detailed(
        logits,
        alphabet,
        blank_index=blank_index,
        normalize_unicode=normalize_unicode,
        mode=mode,
        beam_trigger_conf=beam_trigger_conf,
        beam_width=beam_width,
        top_k_per_step=top_k_per_step,
        char_lm=char_lm,
        lm_weight=lm_weight,
        mixed_script_weight=mixed_script_weight,
        bad_diacritic_weight=bad_diacritic_weight,
        temperature=temperature,
        word_script_mask_threshold=word_script_mask_threshold,
    )
    return (res.text, res.mean_conf, res.min_char_conf)
