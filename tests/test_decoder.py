"""Unit tests for selective CTC prefix beam search, structural priors, and compact char LM."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from typolith.engines.decoder import (
    CharNgramLM,
    compute_structural_penalty,
    ctc_align_char_positions,
    ctc_greedy_decode,
    ctc_prefix_beam_decode,
    selective_ctc_decode,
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


def test_structural_penalty_catches_mixed_script_and_bad_marks() -> None:
    assert compute_structural_penalty("podniał na") == 0.0
    assert compute_structural_penalty("слово podniał на") == 0.0
    assert compute_structural_penalty("рodniał") >= 2.0  # Cyrillic 'р' mixed with Latin 'odniał'
    assert compute_structural_penalty("\u0301слово") > 0.0  # dangling mark at start
    assert compute_structural_penalty("а\u0301\u0301") > 0.0  # duplicate combining mark


def test_beam_search_and_selective_decode_fixes_homoglyph_and_lm(tmp_path: Path) -> None:
    # Alphabet: 0='', 1='р' (Cyr), 2='p' (Lat), 3='o', 4='d', 5='n', 6='i', 7='a', 8='ł'
    alphabet = ["", "р", "p", "o", "d", "n", "i", "a", "ł"]
    probs = _make_probs(
        [
            {1: 0.52, 2: 0.45},  # ambiguous Cyrillic 'р' vs Latin 'p'
            {3: 0.96},
            {4: 0.96},
            {5: 0.96},
            {6: 0.96},
            {7: 0.96},
            {8: 0.96},
        ],
        len(alphabet),
    )

    greedy_txt, _, min_conf = ctc_greedy_decode(probs, alphabet)
    assert greedy_txt == "рodniał"
    assert min_conf < 0.92

    cands = dict(ctc_prefix_beam_decode(probs, alphabet, beam_width=6))
    assert "podniał" in cands
    assert "рodniał" in cands

    # Greedy fast-path respects mode="greedy"
    g_txt, _, _ = selective_ctc_decode(probs, alphabet, mode="greedy")
    assert g_txt == "рodniał"

    # Auto mode triggers beam search because of low min_conf & mixed-script penalty -> picks clean "podniał"
    sel_txt, _, _ = selective_ctc_decode(probs, alphabet, mode="auto")
    assert sel_txt == "podniał"

    # High-confidence clean line skips beam search cleanly
    clean_probs = _make_probs([{2: 0.97}, {3: 0.97}, {4: 0.97}], len(alphabet))
    clean_txt, _, clean_min = selective_ctc_decode(clean_probs, alphabet, mode="auto")
    assert clean_txt == "pod"
    assert clean_min >= 0.95

    # Compact CharNgramLM save / load / score
    lm = CharNgramLM.train_from_texts(["podniał na", "podniał на", "слово доброе"] * 4, order=4, min_count=2)
    lm_path = lm.save(tmp_path / "test.charlm.json.gz")
    loaded = CharNgramLM.load(lm_path)
    assert loaded.score_text("podniał") > loaded.score_text("рodniał")


def test_ctc_align_char_positions_unpads_combines_and_interpolates() -> None:
    # Alphabet: 0='', 1='а', 2='б', 3=' ', 4='\u0301' (combining acute), 5='и', 6='\u0306' (combining breve -> NFC й)
    alphabet = ["", "а", "б", " ", "\u0301", "и", "\u0306"]
    # T=20 padded frames; content spans [0.1, 0.9] -> frames [2..17].
    # First token "а" + "\u0301" sits late around t=4..6, space around t=8, "и"+"\u0306"+"б" toward t=14..16.
    seq = [0, 0, 0, 1, 1, 4, 0, 3, 0, 0, 5, 5, 6, 0, 2, 2, 0, 0, 0, 0]
    probs = _make_probs([{c: 0.96} for c in seq], len(alphabet))

    greedy_text, _, _ = ctc_greedy_decode(probs, alphabet, normalize_unicode="NFC")
    # "а́ йб" normalized NFC keeps а+acute (2 chars) + space + й (1 char) + б (1 char) = 5 chars
    assert len(greedy_text) == 5

    pos = ctc_align_char_positions(
        probs,
        greedy_text,
        alphabet,
        content_x_start=0.1,
        content_x_end=0.9,
    )
    assert len(pos) == len(greedy_text)
    assert all(0.0 <= p <= 1.0 for p in pos)
    assert pos == sorted(pos)
    # "а́" at t=3..5 (center ~4/20=0.20) -> unpadded (0.20-0.1)/0.8 = 0.125; "б" at t=14..16 (~0.75) -> ~0.81
    assert pos[0] < 0.25
    assert pos[-1] > 0.70

    # Substitution + insertion target (e.g. LM fixed 'а' -> 'о' and inserted 'в'): monotonic and matched length
    edited_target = "о\u0301 йвб"
    pos_edited = ctc_align_char_positions(
        probs,
        edited_target,
        alphabet,
        content_x_start=0.1,
        content_x_end=0.9,
    )
    assert len(pos_edited) == len(edited_target)
    assert pos_edited == sorted(pos_edited)
    assert pos_edited[0] == pos[0]
    assert pos_edited[-1] == pos[-1]
    assert pos_edited[3] < pos_edited[4] < pos_edited[5]


def test_peak_frame_confidence_margins_and_blank_ambiguity() -> None:
    from typolith.engines.decoder import selective_ctc_decode_detailed

    alphabet = ["", "а", "б", "ь"]
    # Wide char 'а' over 3 frames: blurry edge frames 0.55, 0.62, sharp center 0.96 -> peak conf >= 0.94
    # Frame 3: blank frame with near-miss hidden deletion candidate 'ь' (P(blank)=0.56, P('ь')=0.42)
    probs = _make_probs(
        [
            {1: 0.55, 2: 0.44},
            {1: 0.96, 2: 0.03},
            {1: 0.62, 2: 0.37},
            {0: 0.56, 3: 0.42},
            {2: 0.95, 1: 0.04},
        ],
        len(alphabet),
    )
    dec = selective_ctc_decode_detailed(probs, alphabet, mode="auto")
    assert dec.text == "аб"
    assert dec.min_char_conf >= 0.94
    assert len(dec.char_margins) == 2
    assert dec.char_margins[0] > 3.0
    assert dec.max_blank_ambiguity >= 0.40


def test_structural_penalty_catches_double_titlo() -> None:
    assert compute_structural_penalty("Б\u0483г\u0483омыслности") > 0.0
    assert compute_structural_penalty("Бг\u0483омыслности") == 0.0
    assert compute_structural_penalty("г\u0483дь бг\u0483ъ") == 0.0


def test_structural_penalty_allows_spaced_scriptio_continua_titlos() -> None:
    # Long spaced scriptio-continua word: titlos sit >= 2 base letters apart, so they are legal.
    assert compute_structural_penalty("г\u0483ивъсѣхьст\u0483ы\u2defі\u0486бцѫ") == 0.0
    # Two titlos on adjacent base letters must still be penalized.
    assert compute_structural_penalty("Б\u0483г\u0483омыслности") > 0.0
