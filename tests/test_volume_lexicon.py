from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from typolith.proofread.volume_lexicon import (
    extract_volume_lexicon,
    is_orthography_safe_replacement,
    rescore_volume_candidates,
)


def _line(text, *, status="ok", conf=0.97, line_id="l0", hypotheses=None, styles=None):
    return NS(id=line_id, reading_order=0, text=text, conf=conf, status=status,
              hypotheses=hypotheses or [], styles=styles or [], review_spans=[])


def _page(pid, lines, index=0):
    return NS(id=pid, index=index, regions=[NS(reading_order=0, lines=lines)])


def _lexicon(abbrevs, forms):
    ab = {t: {"token": t, "count": c, "page_count": p, "verified_count": 0}
          for t, (c, p) in abbrevs.items()}
    fo = {t: {"token": t, "count": c, "page_count": p, "verified_count": 0}
          for t, (c, p) in forms.items()}
    return {"abbreviations": ab, "forms": fo,
            "stats": {"total_pages": 5, "source_lines": 5, "verified_lines": 0, "high_conf_lines": 5}}


class _FakeProject:
    def __init__(self, pages):
        self._pages = {p.id: p for p in pages}
        self.manifest = NS(pages=[p.id for p in pages])
        self.saved = []

    def get_page(self, pid):
        return self._pages[pid]

    def save_page(self, page):
        self.saved.append(page.id)


def test_extract_harvests_abbrev_and_forms_preserving_historic():
    pages = []
    for i in range(4):
        pages.append(_page(f"p{i}", [
            _line("Остр. ев. Пс. бѣлый слово", line_id=f"l{i}"),
        ], index=i))
    lex = extract_volume_lexicon(pages, min_pages=3, min_count=3)
    ab = lex["abbreviations"]
    fo = lex["forms"]
    assert "Остр." in ab and "ев." in ab and "Пс." in ab
    assert "Остр. ев." in ab
    assert "бѣлый" in fo and "слово" in fo
    assert fo["бѣлый"]["token"] == "бѣлый"
    assert "ѣ" in fo["бѣлый"]["token"]
    assert lex["stats"]["total_pages"] == 4
    assert lex["truncated_forms"] == 0


def test_extract_enforces_min_pages_and_truncation():
    pages = [_page(f"p{i}", [_line("Ипат. бѣлый", line_id=f"l{i}")], index=i) for i in range(4)]
    lex = extract_volume_lexicon(pages, min_pages=5, min_count=1)
    assert lex["abbreviations"] == {} and lex["forms"] == {}
    lex2 = extract_volume_lexicon(pages, min_pages=3, min_count=3, max_top_items=1)
    assert lex2["total_forms"] == 1 and lex2["truncated_forms"] == 0
    assert "truncated_abbreviations" in lex2


@pytest.mark.parametrize("orig,cand,reason", [
    ("бѣлый", "белый", "archaic_yat_modernized"),
    ("світъ", "свитъ", "archaic_i_modernized"),
    ("ѳедоръ", "федоръ", "archaic_fita_modernized"),
    ("ѵстина", "истина", "archaic_izhitsa_modernized"),
    ("словъ", "слов", "dropped_final_hard_sign"),
    ("а\u0301", "а", "stripped_diacritics"),
    ("б\u0483", "б", "stripped_diacritics"),
    ("слово", "совершенно", "non_confusable_edit"),
])
def test_orthography_rejects_unsafe(orig, cand, reason):
    ok, why = is_orthography_safe_replacement(orig, cand)
    assert not ok and why == reason


@pytest.mark.parametrize("orig,cand", [
    ("Инат.", "Ипат."),
    ("бѣдый", "бѣлый"),
    ("бѣлыи", "бѣлый"),
    ("cлово", "слово"),
    ("Ипат", "Ипат."),
])
def test_orthography_allows_safe(orig, cand):
    ok, _ = is_orthography_safe_replacement(orig, cand)
    assert ok


def test_hypothesis_rerank_accepts_safe_and_rejects_yat():
    lex = _lexicon({"Ипат.": (5, 5)}, {})
    line_ok = NS(id="l0", reading_order=0, text="Инат.", conf=0.5, status="low_conf",
                 hypotheses=[NS(source="m", text="Ипат.", conf=0.6, model_id="m")],
                 styles=[], review_spans=[])
    res = rescore_volume_candidates(_FakeProject([_page("p0", [line_ok])]), lexicon=lex)
    assert res["proposals"][0]["reason"] == "hypothesis_rerank"
    assert res["proposals"][0]["after"] == "Ипат."

    lex_bad = _lexicon({}, {"белый": (5, 5)})
    line_bad = NS(id="l1", reading_order=0, text="бѣлый", conf=0.5, status="low_conf",
                  hypotheses=[NS(source="m", text="белый", conf=0.6, model_id="m")],
                  styles=[], review_spans=[])
    res2 = rescore_volume_candidates(_FakeProject([_page("p0", [line_bad])]), lexicon=lex_bad)
    assert res2["total_proposals"] == 0


def test_repair_unique_and_skips_ambiguous():
    lex = _lexicon({"Ипат.": (5, 5)}, {"бѣлый": (5, 5)})
    line = _line("Ипат бѣлый", status="low_conf", conf=0.4)
    res = rescore_volume_candidates(_FakeProject([_page("p0", [line])]), lexicon=lex)
    assert res["proposals"][0]["reason"] == "volume_lexicon_repair"
    assert res["proposals"][0]["after"] == "Ипат. бѣлый"

    lex_amb = _lexicon({}, {"бѣлый": (5, 5), "бѣлып": (5, 5)})
    line_amb = _line("бѣлыи", status="low_conf", conf=0.4)
    res2 = rescore_volume_candidates(_FakeProject([_page("p0", [line_amb])]), lexicon=lex_amb)
    assert res2["total_proposals"] == 0


def test_apply_never_touches_verified():
    lex = _lexicon({"Ипат.": (5, 5)}, {})
    line = _line("Ипат", status="verified", conf=0.99)
    proj = _FakeProject([_page("p0", [line])])
    res = rescore_volume_candidates(proj, lexicon=lex, apply=True)
    assert res["skipped_verified"] == 1
    assert proj.saved == []
    assert line.text == "Ипат"


def test_apply_shifts_spans_and_persists():
    lex = _lexicon({"Ипат.": (5, 5)}, {"бѣлый": (5, 5)})
    style = NS(offset=5, length=5, color="#000", kind="bold")
    line = _line("Ипат бѣлый", status="low_conf", conf=0.4, styles=[style])
    proj = _FakeProject([_page("p0", [line])])
    res = rescore_volume_candidates(proj, lexicon=lex, apply=True)
    assert res["applied_lines"] == 1 and res["applied_pages"] == 1
    assert proj.saved == ["p0"]
    assert line.text == "Ипат. бѣлый"
    assert style.offset == 6 and style.length == 5
