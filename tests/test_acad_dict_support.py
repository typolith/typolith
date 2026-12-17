from __future__ import annotations

import inspect
from collections import Counter
from types import SimpleNamespace

import numpy as np

from typolith.engines.book_m7_arbiter import (
    BookWordClusters,
    build_book_m7_context,
    script_homoglyph_penalty,
)
from typolith.engines.cascade_12in1 import decode_ctc_word_metrics
from typolith.engines.decoder import (
    _is_greek_char,
    apply_word_script_logit_mask,
    compute_structural_penalty,
    selective_ctc_decode_detailed,
)
from typolith.engines.lex_checker import CompactLexicon, DocumentLexiconPrior
from typolith.engines.optical import OnnxCtcOpticalEngine
from typolith.proofread.domain_profile import (
    lint_text_for_profile,
    load_domain_profile,
    resolve_domain_profile_key,
)


def _three_script_alphabet() -> list[str]:
    return [
        "",
        " ",
        "а",
        "б",
        "в",
        "г",
        "д",
        "a",
        "b",
        "c",
        "d",
        "e",
        "o",
        "I",
        "V",
        "X",
        "α",
        "β",
        "γ",
        "δ",
        "\u0301",
        ".",
    ]


def _two_script_alphabet() -> list[str]:
    return ["", " ", "а", "б", "в", "г", "o", "a", "b", "c", "I", "X", "."]


def test_lex_checker_unicode_spans_combining_and_greek_sigma():
    lex = CompactLexicon.from_texts(
        ["СКО́ЛОЧЕКЪ гдⷭ҇ь ἀγαπήσωμεν λόγος а́"],
        min_word_len=2,
    )
    assert lex.contains("ско́лочекъ")
    assert lex.contains("гдⷭ҇ь")
    assert lex.contains("ἀγαπήσωμεν")
    assert lex.contains("λόγος")
    # 1 base letter + combining mark must still fail min_word_len=2
    assert not lex.contains("а́")
    assert not lex.contains("λ")
    assert lex.contains("ΛΌΓΟΣ")


def test_domain_profile_acad_dict_trilingual_and_mixed_scripts():
    assert resolve_domain_profile_key("acad-dict") == "acad_dict"
    assert resolve_domain_profile_key("academic_dict") == "acad_dict"
    prof = load_domain_profile("acad-dict")
    assert prof["id"] == "acad_dict"

    clean = "Слово λόγος verbum XIV"
    assert lint_text_for_profile(clean, prof) == []

    issues_cl = lint_text_for_profile("cлово", prof)
    assert len(issues_cl) == 1
    issues_gl = lint_text_for_profile("λogos", prof)
    assert len(issues_gl) == 1


def test_decoder_and_cascade_3script_mask_and_opt_in():
    assert _is_greek_char("α")
    assert _is_greek_char("ἀ")
    assert not _is_greek_char("а")
    assert not _is_greek_char("a")

    assert compute_structural_penalty("словα") > 0.0
    assert compute_structural_penalty("λόγοs") > 0.0
    assert compute_structural_penalty("слово λόγος verbum") == 0.0

    alpha3 = _three_script_alphabet()
    idx = {ch: i for i, ch in enumerate(alpha3)}
    t_steps = 8
    logits = np.full((t_steps, len(alpha3)), -6.0, dtype=np.float32)
    # Frames: 'а', 'б', 'а', 'o' (Latin confusion slightly above Cyrillic?), combining, 'в', '.', ' '
    # Make strong Cyrillic majority with a minority Latin 'o' confusion inside the word
    # Use 'д' before combining acute so NFC keeps base letter distinct
    logits[0, idx["а"]] = 4.0
    logits[1, idx["б"]] = 4.0
    logits[2, idx["в"]] = 4.0
    logits[3, idx["o"]] = 3.5
    logits[3, idx["д"]] = 3.0
    logits[4, idx["\u0301"]] = 4.0
    logits[5, idx["г"]] = 4.0
    logits[6, idx["."]] = 4.0
    logits[7, idx[" "]] = 4.0

    masked = apply_word_script_logit_mask(logits, alpha3, threshold=0.68)
    assert int(np.argmax(masked[3])) == idx["д"]
    # Combining mark, punctuation, and space frames must stay intact
    assert int(np.argmax(masked[4])) == idx["\u0301"]
    assert int(np.argmax(masked[6])) == idx["."]
    assert int(np.argmax(masked[7])) == idx[" "]

    # Selective decoder and cascade auto-enable mask on 3-script alphabet
    dec_res = selective_ctc_decode_detailed(logits, alpha3, mode="greedy")
    cas_res = decode_ctc_word_metrics(logits, alpha3)
    assert "o" not in dec_res.text
    assert "д" in dec_res.text
    assert cas_res["text"] == dec_res.text

    # Roman numerals stay unmasked
    roman_logits = np.full((3, len(alpha3)), -6.0, dtype=np.float32)
    roman_logits[0, idx["X"]] = 4.0
    roman_logits[1, idx["I"]] = 4.0
    roman_logits[2, idx["V"]] = 4.0
    roman_res = selective_ctc_decode_detailed(roman_logits, alpha3, mode="greedy")
    assert roman_res.text == "XIV"

    # 2-script alphabet must NOT auto-enable mask (only >= 3 scripts)
    alpha2 = _two_script_alphabet()
    idx2 = {ch: i for i, ch in enumerate(alpha2)}
    l2 = np.full((4, len(alpha2)), -6.0, dtype=np.float32)
    l2[0, idx2["а"]] = 4.0
    l2[1, idx2["б"]] = 4.0
    l2[2, idx2["в"]] = 4.0
    l2[3, idx2["o"]] = 3.5
    l2[3, idx2["г"]] = 3.0
    assert selective_ctc_decode_detailed(l2, alpha2, mode="greedy").text == "абвo"
    assert decode_ctc_word_metrics(l2, alpha2)["text"] == "абвo"


def test_book_m7_arbiter_roman_citations_clusters_and_all_caps():
    # Roman numeral citations must NOT be flagged
    assert script_homoglyph_penalty("Новг. I л. 6733 г.", True) == 0.0
    assert script_homoglyph_penalty("Слов. Восток. I, 254", True) == 0.0
    assert script_homoglyph_penalty("X. 11", True) == 0.0
    # Russian/Belarusian initials in Latin MUST remain flagged
    assert script_homoglyph_penalty("А. X. Вастокава, I. I. Сразнеўскага", True) >= 3.0
    # Mixed Cyrillic + Greek or Cyrillic + Latin word MUST be flagged
    assert script_homoglyph_penalty("словоα", True) >= 1.0
    assert script_homoglyph_penalty("словоa", True) >= 1.0

    counts = Counter({"слово": 10, "слова": 10, "СЛОВА": 6, "слава": 5, "слові": 4})
    prior = DocumentLexiconPrior()
    disabled = BookWordClusters(counts, prior, disable_neighbors=True)
    assert disabled.neighbors("слово") == []

    enabled = BookWordClusters(counts, prior, disable_neighbors=False)
    caps_nbrs = enabled.neighbors("СЛОВО")
    assert all(cand.isupper() for cand, _, _ in caps_nbrs)
    assert all(cand != "слова" for cand, _, _ in caps_nbrs)

    ctx = build_book_m7_context(
        [{"line_id": f"l{i}", "cascade_pred": "СЛОВО слово", "status": "ok", "conf": 0.99} for i in range(5)],
        script_profile="acad-dict",
    )
    assert ctx.rel_info["m7_disable_lexicon_neighbors"] is True
    assert ctx.clusters.neighbors("слово") == []


def test_optical_acad_dict_neighbor_crop_and_separator_boxes():
    eng = OnnxCtcOpticalEngine.__new__(OnnxCtcOpticalEngine)
    eng.meta = SimpleNamespace(crop_mode="auto", script_profile="acad-dict", model_id="m")
    assert eng._uses_neighbor_aware_crop() is True

    eng.meta = SimpleNamespace(crop_mode="neighbor_aware_v2", script_profile="cu_synodal", model_id="m")
    assert eng._uses_neighbor_aware_crop() is True

    eng.meta = SimpleNamespace(crop_mode="standard", script_profile="acad-dict", model_id="acad_dict_v1_teacher")
    assert eng._uses_neighbor_aware_crop() is False

    eng.meta = SimpleNamespace(crop_mode=None, script_profile="cu_synodal", model_id="acad_dict_v1")
    assert eng._uses_neighbor_aware_crop() is False

    sig = inspect.signature(OnnxCtcOpticalEngine.recognize_lines)
    assert "separator_boxes" in sig.parameters
