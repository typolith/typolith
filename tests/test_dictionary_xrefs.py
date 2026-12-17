"""Tests for dictionary cross-reference resolution and export integration."""

from __future__ import annotations

import json
import sqlite3
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from typolith.cli import main as cli_main
from typolith.exporters import export_project
from typolith.exporters.dict_export import (
    export_dictionary_json,
    export_dictionary_sqlite,
)
from typolith.ir.models import ColorSpan, Page, TextLine, TextRegion
from typolith.proofread.dictionary_xrefs import (
    build_xref_lookup,
    format_xref_report_markdown,
    normalize_xref_key,
    resolve_dictionary_xrefs,
)
from typolith.storage.project import TypolithProject

_ALPHABET = "АБВГДЕЖЗИКЛМНОПРСТУФХЦЧШЩЭЮЯ"


def _entry(eid, headword, *, variants=(), refs=(), index=0):
    return {
        "id": eid,
        "seq": index,
        "headword": headword,
        "normalized_headword": normalize_xref_key(headword),
        "variants": list(variants),
        "grammar_labels": [],
        "is_cross_ref_only": False,
        "page_id": "page-1",
        "end_page_id": "page-1",
        "region_id": "region-1",
        "line_id": "line-1",
        "raw_text": headword,
        "senses": [
            {
                "index": "1",
                "definition": f"definition of {headword}",
                "raw_text": headword,
                "citations": [],
            }
        ],
        "cross_refs": [{"marker": m, "target": t} for m, t in refs],
    }


def _refs(graph):
    for key in ("xrefs", "refs", "resolutions", "resolved_refs", "cross_refs"):
        value = graph.get(key)
        if isinstance(value, list):
            return value
    if "entries" in graph:
        return [r for e in graph["entries"] for r in e.get("cross_refs", ())]
    raise AssertionError("No cross-reference list in resolution graph")


def _is_broken(ref):
    if "broken" in ref:
        return bool(ref["broken"])
    if "match_kind" in ref:
        return ref["match_kind"] in (None, "", "broken")
    return not ref.get("target_entry_ids")


def _broken(graph, refs):
    value = graph.get("broken_refs")
    if isinstance(value, list):
        return value
    return [r for r in refs if _is_broken(r)]


def _find(refs, target):
    for r in refs:
        if r.get("raw_target") == target or r.get("target") == target:
            return r
    wanted = normalize_xref_key(target, fold_accents=True)
    for r in refs:
        cand = r.get("raw_target", r.get("target", ""))
        if normalize_xref_key(str(cand), fold_accents=True) == wanted:
            return r
    raise AssertionError(f"no xref for target {target!r}")


def _suggestions(ref):
    raw = ref.get("suggestions")
    if raw is None:
        for key in ("suggested_targets", "suggested_headwords", "suggested"):
            if key in ref:
                raw = ref[key]
                break
    return list(raw or [])


def _sug_text(item):
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        for key in ("headword", "target", "normalized_headword", "suggestion", "text", "value"):
            value = item.get(key)
            if isinstance(value, str):
                return value
    return ""


def _mentions(value, needle):
    if isinstance(value, str):
        return needle in value
    if isinstance(value, dict):
        return any(_mentions(v, needle) for v in value.values())
    if isinstance(value, (list, tuple, set)):
        return any(_mentions(v, needle) for v in value)
    return False


def _word(index):
    chars = []
    for _ in range(4):
        chars.append(_ALPHABET[index % len(_ALPHABET)])
        index //= len(_ALPHABET)
    return "СЛ" + "".join(reversed(chars))


def _tei_export(project, out_path):
    return export_project(project, "tei-lex0", out_path)


def _add_page(project: TypolithProject, page_id: str, index: int, lines_spec: list[tuple[str, str]]) -> None:
    lines: list[TextLine] = []
    for row, (bold_prefix, text) in enumerate(lines_spec):
        styles = (
            [ColorSpan(offset=0, length=len(bold_prefix), color="#111111", kind="bold")]
            if bold_prefix and text.startswith(bold_prefix)
            else []
        )
        y0 = 100 + row * 40
        lines.append(
            TextLine(
                id=f"{page_id}_l{row + 1}",
                reading_order=row,
                polygon=[(180, y0), (980, y0), (980, y0 + 30), (180, y0 + 30)],
                text=text,
                styles=styles,
            )
        )
    page = Page(
        id=page_id,
        index=index,
        image_filename=f"{page_id}.png",
        width=1200,
        height=1600,
        regions=[
            TextRegion(
                id=f"{page_id}_r1",
                reading_order=0,
                region_type="paragraph",
                lines=lines,
            )
        ],
        status="ocr",
    )
    if page_id not in project.manifest.pages:
        project.manifest.pages.append(page_id)
        project._write_manifest(project.manifest)
    project.save_page(page)


def _resolved(result):
    if isinstance(result, dict):
        if "resolved_cross_refs" in result:
            return int(result["resolved_cross_refs"])
        summary = result.get("summary")
        if isinstance(summary, dict) and "resolved_cross_refs" in summary:
            return int(summary["resolved_cross_refs"])
    return 0


def test_normalize_xref_key_preserves_distinct_letters_and_homonyms():
    distinct = "йёўїѷ"
    assert normalize_xref_key(distinct, fold_accents=True) == distinct

    accented = "БО\u0301Г"
    assert normalize_xref_key(accented, fold_accents=True) == "бог"
    assert normalize_xref_key(accented, fold_accents=False) != "бог"

    assert normalize_xref_key("¹БРАТЬ") == normalize_xref_key("БРАТЬ")
    assert normalize_xref_key("²БРАТЬ") == normalize_xref_key("БРАТЬ")
    assert normalize_xref_key("БРАТЬ (2)") == normalize_xref_key("БРАТЬ")
    assert normalize_xref_key("«БОГ»") == normalize_xref_key("БОГ")
    assert normalize_xref_key("БРАТЬ,") == normalize_xref_key("БРАТЬ")

    assert normalize_xref_key("СЛѢДЪ", fold_orthography=True) == "след"
    assert normalize_xref_key("іїѵѷѳ", fold_orthography=True) == "ииииф"
    assert normalize_xref_key("ДОМЪ", fold_orthography=True) == "дом"


def test_resolve_all_match_levels_and_self_ref():
    bog = _entry("e-bog", "БОГ")
    son = _entry("e-son", "СО\u0301Н")
    chudo = _entry("e-chudo", "ДИВО", variants=["ЧУДО"])
    sled = _entry("e-sled", "СЛЕД")
    brat1 = _entry("e-brat-1", "БРАТ")
    brat2 = _entry("e-brat-2", "БРАТ")
    source = _entry(
        "e-source", "ИСТОЧНИК",
        refs=[("см.", "БОГ"), ("см.", "СОН"), ("см.", "ЧУДО"),
              ("см.", "СЛѢДЪ"), ("см.", "БРАТ")],
    )
    self_entry = _entry("e-self", "САМ", refs=[("см.", "САМ")])

    graph = resolve_dictionary_xrefs(
        [bog, son, chudo, sled, brat1, brat2, source, self_entry]
    )
    refs = _refs(graph)

    assert _find(refs, "БОГ")["match_kind"] == "exact"
    assert _find(refs, "БОГ")["target_entry_ids"] == ["e-bog"]
    assert _find(refs, "СОН")["match_kind"] == "accent_folded"
    assert _find(refs, "ЧУДО")["match_kind"] == "variant"
    assert _find(refs, "ЧУДО")["target_entry_ids"] == ["e-chudo"]
    assert _find(refs, "СЛѢДЪ")["match_kind"] == "ortho_fold"
    assert _find(refs, "СЛѢДЪ")["target_entry_ids"] == ["e-sled"]

    amb = _find(refs, "БРАТ")
    assert amb["ambiguous"] is True
    assert len(amb["target_entry_ids"]) == 2
    assert set(amb["target_entry_ids"]) == {"e-brat-1", "e-brat-2"}

    self_ref = _find(refs, "САМ")
    assert self_ref["match_kind"] == "self"
    assert not _is_broken(self_ref)
    assert self_ref["target_entry_ids"] == ["e-self"]

    summary = graph["summary"]
    by_kind = summary["by_match_kind"]
    for kind in ("exact", "accent_folded", "variant", "ortho_fold"):
        assert by_kind.get(kind, 0) >= 1
    assert summary["self_ref_count"] == 1
    assert summary["resolved_count"] >= 5

    incoming = graph.get("incoming_ref_counts")
    if incoming is None:
        incoming = summary.get("incoming_ref_counts")
    assert incoming is not None
    assert incoming["e-bog"] >= 1
    assert incoming["e-brat-1"] >= 1
    assert "e-brat-2" not in incoming

    json.dumps(graph)


def test_broken_refs_suggestions_and_truncation():
    entries = [
        _entry("e-bereg", "БЕРЕГ"),
        _entry("e-berezka", "БЕРЕЗКА"),
        _entry("e-bok", "БОК"),
        _entry("e-brok", "БРОК"),
        _entry("e-source", "ИСТОЧНИК",
               refs=[("см.", "БЕРЕГА"), ("см.", "БОГ"), ("см.", "НЕТУ")]),
    ]

    graph = resolve_dictionary_xrefs(entries, max_broken=10)
    broken = _broken(graph, _refs(graph))
    assert len(broken) == 3

    berega_sug = _suggestions(_find(broken, "БЕРЕГА"))
    berega_texts = [_sug_text(s) for s in berega_sug]
    assert any(normalize_xref_key(t) == normalize_xref_key("БЕРЕГ") for t in berega_texts)
    assert any(normalize_xref_key(t) == normalize_xref_key("БЕРЕЗКА") for t in berega_texts)
    distances = {s["distance"] for s in berega_sug if isinstance(s, dict) and "distance" in s}
    if distances:
        assert {1, 2} <= distances

    bog_texts = [_sug_text(s) for s in _suggestions(_find(broken, "БОГ"))]
    assert any(normalize_xref_key(t) == normalize_xref_key("БОК") for t in bog_texts)
    assert not any(normalize_xref_key(t) == normalize_xref_key("БРОК") for t in bog_texts)

    truncated = resolve_dictionary_xrefs(entries, max_broken=1)
    summary = truncated["summary"]
    assert summary["shown_broken_refs"] == 1
    assert summary["total_broken_refs"] == 3
    assert summary["truncated_broken_refs"] == 2
    assert len(_broken(truncated, _refs(truncated))) == 1


def test_suspect_ocr_headwords_detection():
    target = _entry("e-target", "БЛАГОДАТБ")
    citer1 = _entry("e-citer-1", "ПЕРВЫЙ", refs=[("см.", "БЛАГОДАТЬ")])
    citer2 = _entry("e-citer-2", "ВТОРОЙ", refs=[("см.", "БЛАГОДАТЬ")])

    graph = resolve_dictionary_xrefs([target, citer1, citer2])
    suspects = graph.get("suspect_ocr_headwords")
    if suspects is None:
        suspects = graph.get("suspect_ocr", [])
    assert suspects

    item = next(
        (s for s in suspects if _mentions(s, "БЛАГОДАТБ") or _mentions(s, "БЛАГОДАТЬ")
         or _mentions(s, target["id"])),
        None,
    )
    assert item is not None
    assert item["confidence"] == "high"
    assert item["distance"] == 1
    assert item["citing_count"] == 2


def test_scale_5000_entries_fast():
    count = 5000
    words = [_word(i) for i in range(count)]
    entries = []
    for i, word in enumerate(words):
        refs = [("см.", words[(i + 1) % count])]
        if i % 500 == 0:
            refs.append(("см.", word + "ФФ"))
        entries.append(_entry(f"scale-{i}", word, refs=refs, index=i))

    started = time.perf_counter()
    graph = resolve_dictionary_xrefs(entries)
    elapsed = time.perf_counter() - started

    assert elapsed < 3.0
    assert graph["summary"]["resolved_count"] >= count
    assert graph["summary"]["total_broken_refs"] >= 10


def test_lookup_and_markdown_report():
    bog = _entry("e-bog", "БОГ")
    az = _entry("e-az", "АЗ", refs=[("см.", "БОГ")])
    ocr_target = _entry("e-ocr", "БЛАГОДАТБ")
    citer1 = _entry("e-c1", "ПЕРВЫЙ", refs=[("см.", "БЛАГОДАТЬ")])
    citer2 = _entry("e-c2", "ВТОРОЙ", refs=[("см.", "БЛАГОДАТЬ")])

    graph = resolve_dictionary_xrefs([bog, az, ocr_target, citer1, citer2], max_broken=10)
    lookup = build_xref_lookup(graph)
    info = lookup[(az["id"], "см.", "БОГ")]
    assert info["target_entry_id"] == bog["id"]
    assert info["match_kind"] == "exact"

    markdown = format_xref_report_markdown(graph)
    assert "БЛАГОДАТБ" in markdown
    assert "ocr" in markdown.lower()

    extra = _entry("e-extra", "ИСТОЧНИК",
                   refs=[("см.", "НЕТ1"), ("см.", "НЕТ2"), ("см.", "НЕТ3")])
    truncated = resolve_dictionary_xrefs([bog, az, extra], max_broken=1)
    summary = truncated["summary"]
    assert summary["shown_broken_refs"] == 1
    assert summary["total_broken_refs"] == 3
    assert summary["truncated_broken_refs"] == 2

    md_low = format_xref_report_markdown(truncated).lower()
    assert any(token in md_low for token in ("truncat", "not shown", "omitted", "1 of 3", "more"))


def test_end_to_end_project_tei_json_sqlite_and_cli(tmp_path: Path, capsys):
    project = TypolithProject.create_project(
        tmp_path / "proj", name="DictXref", script_profile="pre-1918"
    )
    _add_page(
        project,
        "page_1",
        0,
        [
            ("БОГ", "БОГ, с. м. Творецъ."),
            ("АЗ", "АЗ, мест. См. БОГ."),
            ("ДИВО", "ДИВО, с. ср. Чудо."),
        ],
    )
    _add_page(
        project,
        "page_2",
        1,
        [
            ("САМ", "САМ, мест. См. САМ."),
            ("ИСТОЧНИК", "ИСТОЧНИК, с. м. См. НЕТУ."),
        ],
    )

    tei_path = tmp_path / "out.tei.xml"
    tei_result = _tei_export(project, tei_path)
    assert _resolved(tei_result) >= 1

    tree = ET.parse(tei_path)
    root = tree.getroot()
    ids = set()
    for elem in root.iter():
        xid = elem.get("{http://www.w3.org/XML/1998/namespace}id") or elem.get("xml:id")
        if xid:
            ids.add(xid)
    refs = [e for e in root.iter() if e.tag.endswith("ref") and "target" in e.attrib]
    assert refs
    for ref in refs:
        assert ref.attrib["target"].lstrip("#") in ids
    # self/broken refs must not carry a target attribute pointing to a real entry
    untargeted = [e for e in root.iter() if e.tag.endswith("ref") and "target" not in e.attrib]
    assert untargeted

    json_path = tmp_path / "out.json"
    json_result = export_dictionary_json(project, json_path)
    assert json_result["resolved_cross_refs"] >= 1
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert "resolved_cross_refs" in data["summary"]
    assert "broken_cross_refs" in data["summary"]
    json_refs = [xr for e in data["entries"] for xr in e["cross_refs"]]
    assert any("target_entry_id" in xr and "match_kind" in xr for xr in json_refs)

    sqlite_path = tmp_path / "out.sqlite"
    export_dictionary_sqlite(project, sqlite_path)
    conn = sqlite3.connect(sqlite_path)
    try:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(cross_refs)")}
        assert "target_entry_id" in cols
        assert "match_kind" in cols
        idx = {row[1] for row in conn.execute("PRAGMA index_list(cross_refs)")}
        assert "idx_cross_refs_target" in idx
    finally:
        conn.close()

    code = cli_main(["dict-xrefs", str(project.root), "--format", "json"])
    assert (0 if code is None else code) == 0
    json_out = capsys.readouterr().out
    json.loads(json_out)

    code_md = cli_main(["dict-xrefs", str(project.root), "--format", "md"])
    assert (0 if code_md is None else code_md) == 0
    md_out = capsys.readouterr().out
    assert md_out.strip()
