"""Regression tests for engine and exporter reliability quick wins."""

from __future__ import annotations

import importlib.util
import os
import sys
import types
import unicodedata
from collections import OrderedDict
from pathlib import Path

import pytest
from lxml import etree
from PIL import Image

from typolith.engines import layout_onnx, style_onnx
from typolith.exporters.html_reader import _normalize_line_with_styles
from typolith.exporters.pdf import _split_grapheme_clusters
from typolith.exporters.tei import TEI_NS, _xs, export_tei_lex0, export_tei_xml
from typolith.ir.models import ColorSpan, TextLine, TextRegion
from typolith.storage.project import TypolithProject


class _FakeIO:
    def __init__(self, name: str) -> None:
        self.name = name


class _FakeSession:
    created = 0

    def __init__(self, *args: object, **kwargs: object) -> None:
        type(self).created += 1

    def get_inputs(self) -> list[_FakeIO]:
        return [_FakeIO("x")]

    def get_outputs(self) -> list[_FakeIO]:
        return [_FakeIO("y")]


def _install_fake_ort(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = types.ModuleType("onnxruntime")
    fake.InferenceSession = _FakeSession  # type: ignore[attr-defined]
    fake.SessionOptions = lambda: types.SimpleNamespace()  # type: ignore[attr-defined]
    fake.get_available_providers = lambda: ["CPUExecutionProvider"]  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **k: object() if name == "onnxruntime" else real_find_spec(name, *a, **k),
    )


@pytest.mark.parametrize(
    ("module", "engine_cls", "fname"),
    [
        (layout_onnx, layout_onnx.OnnxLayoutEngine, "layout.onnx"),
        (style_onnx, style_onnx.OnnxStyleEngine, "style.onnx"),
    ],
)
def test_session_cache_reloads_on_in_place_model_replace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    module: types.ModuleType,
    engine_cls: type,
    fname: str,
) -> None:
    _install_fake_ort(monkeypatch)
    monkeypatch.setattr(module, "_SESSION_CACHE", OrderedDict())
    _FakeSession.created = 0
    model = tmp_path / fname
    model.write_bytes(b"aaaa")

    engine_cls(model_path=model)
    engine_cls(model_path=model)
    assert _FakeSession.created == 1

    model.write_bytes(b"bbbbbbbb")
    st = model.stat()
    os.utime(model, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))
    engine_cls(model_path=model)
    assert _FakeSession.created == 2


def test_split_grapheme_clusters_keeps_enclosing_marks() -> None:
    assert unicodedata.category("\u0488") == "Me"
    assert unicodedata.category("\u0489") == "Me"
    assert _split_grapheme_clusters("а\u0488б\u0489\u0483") == ["а\u0488", "б\u0489\u0483"]
    assert _split_grapheme_clusters("") == []


def _tei_project(tmp_path: Path, text: str, name: str = "Dirty\x0bBook") -> TypolithProject:
    proj = TypolithProject.create_project(tmp_path / "book", name=name, script_profile="cu-synodal")
    src = tmp_path / "src.png"
    Image.new("RGB", (400, 200), (255, 255, 255)).save(src)
    proj.import_source(src)
    pg = proj.get_page("p0001")
    pg.regions = [
        TextRegion(
            id="p0001_r1",
            reading_order=0,
            region_type="paragraph",
            polygon=[(10, 10), (390, 10), (390, 100), (10, 100)],
            lines=[
                TextLine(
                    id="p0001_l1",
                    reading_order=0,
                    baseline=[(10, 80), (390, 80)],
                    polygon=[(10, 40), (390, 40), (390, 90), (10, 90)],
                    text=text,
                    styles=[ColorSpan(offset=0, length=4, color="#B22222", kind="rubric")],
                )
            ],
        )
    ]
    proj.save_page(pg)
    return proj


def test_xs_strips_illegal_xml_chars() -> None:
    assert _xs("a\x00b\x0bc\x0cd\x1fe\x7ff\x85g") == "abcdef\x85g"
    assert _xs("Слово\n\t") == "Слово\n\t"


def test_tei_exports_survive_control_chars(tmp_path: Path) -> None:
    proj = _tei_project(tmp_path, "Сло\x00во\x0b тест")
    out = tmp_path / "out.xml"
    export_tei_xml(proj, out)
    root = etree.parse(str(out)).getroot()
    body_text = "".join(root.find(f"{{{TEI_NS}}}text").itertext())
    assert "Слово тест" in body_text
    assert "\x00" not in out.read_text(encoding="utf-8")
    assert root.find(f".//{{{TEI_NS}}}title").text == "DirtyBook"

    lex = tmp_path / "lex.xml"
    export_tei_lex0(proj, lex)
    etree.parse(str(lex))


def test_html_reader_style_offsets_follow_nfc_remap() -> None:
    raw = "e\u0301bc и\u0306ом"
    nfc = unicodedata.normalize("NFC", raw)
    assert len(nfc) < len(raw)
    spans = [
        ColorSpan(offset=2, length=2, color="#000000", kind="bold"),  # "bc"
        ColorSpan(offset=5, length=4, color="#000000", kind="italic"),  # "и\u0306ом"
        ColorSpan(offset=1, length=1, color="#000000", kind="rubric"),  # lone combining mark
        ColorSpan(offset=50, length=5, color="#000000", kind="bold"),  # out of range
    ]
    text, payload = _normalize_line_with_styles(raw, spans)
    assert text == nfc
    by_kind = {p["kind"]: p for p in payload if p["kind"] != "bold"}
    bold = [p for p in payload if p["kind"] == "bold"]
    assert len(bold) == 1
    assert text[bold[0]["offset"] : bold[0]["offset"] + bold[0]["length"]] == "bc"
    it = by_kind["italic"]
    assert text[it["offset"] : it["offset"] + it["length"]] == "йом"
    rb = by_kind["rubric"]
    assert text[rb["offset"] : rb["offset"] + rb["length"]] == "é"
    for p in payload:
        assert 0 <= p["offset"] and p["offset"] + p["length"] <= len(text)


def test_html_reader_normalize_noop_when_already_nfc() -> None:
    sp = ColorSpan(offset=1, length=2, color="#000000", kind="bold")
    text, payload = _normalize_line_with_styles("abcd", [sp])
    assert text == "abcd"
    assert payload == [sp.model_dump()]
