"""Tests for Stage 2.3A manual layout editor preserving proofread text."""

from __future__ import annotations

import copy
import importlib
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from typolith.engines.layout_editor import apply_layout_patch, match_lines_preserve_text
from typolith.ir.models import (
    ColorSpan,
    Hypothesis,
    LexicalEdit,
    Page,
    ReviewSpan,
    TextLine,
    TextRegion,
)


def _import_symbol(module_names: tuple[str, ...], symbol: str) -> Any:
    for module_name in module_names:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        if hasattr(module, symbol):
            return getattr(module, symbol)
    raise ImportError(f"could not import {symbol} from {module_names}")


TypolithProject = _import_symbol(
    ("typolith.storage.project", "typolith.project"),
    "TypolithProject",
)
create_app = _import_symbol(
    ("typolith.api", "typolith.api.app", "typolith.web", "typolith.server"),
    "create_app",
)


def _fields_snapshot(page: Page) -> dict[str, tuple[Any, ...]]:
    return {
        line.id: (
            line.text,
            line.status,
            line.conf,
            line.baseline_ocr,
            line.last_edit_origin,
            [h.model_dump() for h in line.hypotheses],
            [s.model_dump() for s in line.styles],
            [e.model_dump() for e in line.lexical_edits],
            [r.model_dump() for r in line.review_spans],
        )
        for region in page.regions
        for line in region.lines
    }


def _make_rich_line(
    line_id: str,
    *,
    text: str,
    status: str = "ok",
    y: int = 0,
    conf: float | None = None,
    last_edit_origin: str | None = None,
) -> TextLine:
    return TextLine(
        id=line_id,
        baseline=[(40, y + 40), (360, y + 40)],
        polygon=[(40, y + 10), (360, y + 10), (360, y + 55), (40, y + 55)],
        text=text,
        conf=conf,
        status=status,
        hypotheses=[Hypothesis(source="manual", text=text, conf=conf)],
        styles=[ColorSpan(offset=0, length=min(4, len(text)), kind="rubric")],
        lexical_edits=[
            LexicalEdit(
                offset=0,
                length=min(4, len(text)),
                original=text[:4],
                replacement=text[:4],
                source="lexicon",
            )
        ],
        review_spans=[
            ReviewSpan(
                offset=0,
                length=min(4, len(text)),
                severity="letter",
                risk=0.25,
                candidates=[text[:4]],
            )
        ],
        char_positions=[float(i) for i in range(len(text))],
        baseline_ocr=f"ocr:{text}",
        last_edit_origin=last_edit_origin,
    )


def test_apply_layout_patch_updates_and_preserves_proofread_text() -> None:
    line1 = _make_rich_line(
        "l1",
        text="Verified line one",
        status="verified",
        y=80,
        conf=0.93,
        last_edit_origin="user",
    )
    line2 = _make_rich_line(
        "l2", text="Editable line two", status="disagree", y=180, conf=0.61, last_edit_origin="live"
    )
    line3 = _make_rich_line("l3", text="Plain line three", status="ok", y=300, conf=0.88)
    line4 = _make_rich_line(
        "l4",
        text="Verified line four",
        status="verified",
        y=620,
        conf=0.97,
        last_edit_origin="canon",
    )

    page = Page(
        id="page-1",
        index=0,
        image_filename="page-1.png",
        width=1000,
        height=1400,
        status="verified",
        regions=[
            TextRegion(
                id="r01",
                reading_order=0,
                region_type="paragraph",
                polygon=[(0, 0), (500, 0), (500, 500), (0, 500)],
                lines=[line1, line2, line3],
            ),
            TextRegion(
                id="r02",
                reading_order=1,
                region_type="paragraph",
                polygon=[(500, 500), (1000, 500), (1000, 1000), (500, 1000)],
                lines=[line4],
            ),
        ],
    )
    before = _fields_snapshot(page)

    patched, summary = apply_layout_patch(
        page,
        region_updates=[
            {
                "region_id": "r01",
                "polygon": [(-50, -20), (1200, 10), (900, 1600), (10, 1430)],
                "region_type": "marginalia",
            }
        ],
        line_updates=[
            {
                "line_id": "l1",
                "polygon": [(-10, -5), (420, -8), (430, 90), (-5, 80)],
                "baseline": [(-10, 55), (460, 60)],
            },
            {"line_id": "l2", "region_id": "r02"},
            {
                "line_id": "l4",
                "polygon": [(520, 600), (980, 610), (970, 700), (510, 690)],
            },
        ],
        region_order=["r02", "r01"],
        line_order=["l4", "l2", "l1", "l3"],
    )

    assert _fields_snapshot(patched) == before

    region_by_id = {region.id: region for region in patched.regions}
    assert [region.id for region in patched.regions] == ["r02", "r01"]
    assert [region.reading_order for region in patched.regions] == [0, 1]
    assert region_by_id["r01"].region_type == "marginalia"
    assert region_by_id["r01"].polygon == [(0, 0), (1000, 10), (900, 1400), (10, 1400)]

    line_by_id = {
        line.id: line for region in patched.regions for line in region.lines
    }
    assert line_by_id["l1"].polygon == [(0, 0), (420, 0), (430, 90), (0, 80)]
    assert line_by_id["l1"].baseline == [(0, 55), (460, 60)]
    assert [line.id for line in region_by_id["r02"].lines] == ["l4", "l2"]
    assert [line.id for line in region_by_id["r01"].lines] == ["l1", "l3"]

    reading_orders = [
        line.reading_order for region in patched.regions for line in region.lines
    ]
    assert reading_orders == list(range(4))
    assert summary["updated_regions"] == 1
    assert summary["updated_lines"] == 3
    assert summary["regions_reordered"] is True
    assert summary["lines_reordered"] is True
    assert summary["verified_lines_intact"] == 2
    assert summary["total_lines_intact"] == 4


def test_apply_layout_patch_validation_errors() -> None:
    page = Page(
        id="page-validation",
        image_filename="page-validation.png",
        width=300,
        height=400,
        regions=[
            TextRegion(
                id="r1",
                polygon=[(0, 0), (300, 0), (300, 400), (0, 400)],
                lines=[
                    TextLine(
                        id="l1",
                        baseline=[(20, 40), (200, 40)],
                        polygon=[(20, 20), (200, 20), (200, 60), (20, 60)],
                        text="Line",
                    )
                ],
            )
        ],
    )

    with pytest.raises(KeyError):
        apply_layout_patch(
            page,
            region_updates=[{"region_id": "missing", "polygon": [(0, 0), (1, 1), (0, 1)]}],
        )
    with pytest.raises(KeyError):
        apply_layout_patch(
            page,
            line_updates=[{"line_id": "missing", "polygon": [(0, 0), (1, 1), (0, 1)]}],
        )
    with pytest.raises(KeyError):
        apply_layout_patch(page, line_updates=[{"line_id": "l1", "region_id": "missing"}])
    with pytest.raises(ValueError, match="region polygon requires at least 3 points"):
        apply_layout_patch(page, region_updates=[{"region_id": "r1", "polygon": [(0, 0), (1, 1)]}])
    with pytest.raises(ValueError, match="line polygon requires at least 3 points"):
        apply_layout_patch(page, line_updates=[{"line_id": "l1", "polygon": [(0, 0), (1, 1)]}])
    with pytest.raises(ValueError, match="line baseline requires at least 2 points"):
        apply_layout_patch(page, line_updates=[{"line_id": "l1", "baseline": [(0, 0)]}])
    with pytest.raises(ValueError, match="invalid region_type"):
        apply_layout_patch(page, region_updates=[{"region_id": "r1", "region_type": "not-a-type"}])
    with pytest.raises(ValueError, match="duplicate region_id"):
        apply_layout_patch(page, region_order=["r1", "r1"])
    with pytest.raises(ValueError, match="unknown region_id"):
        apply_layout_patch(page, region_order=["r1", "missing"])
    with pytest.raises(ValueError, match="duplicate line_id"):
        apply_layout_patch(page, line_order=["l1", "l1"])
    with pytest.raises(ValueError, match="unknown line_id"):
        apply_layout_patch(page, line_order=["l1", "missing"])


def test_match_lines_preserve_text_and_unmatched_verified() -> None:
    verified_match = _make_rich_line(
        "old-verified-match",
        text="Matched verified",
        status="verified",
        y=90,
        conf=0.94,
    )
    ok_match = _make_rich_line(
        "old-ok-match", text="Matched plain", status="ok", y=200, conf=0.82
    )
    verified_unmatched = _make_rich_line(
        "old-verified-unmatched",
        text="Unmatched verified",
        status="verified",
        y=590,
        conf=0.91,
        last_edit_origin="canon",
    )
    edited_unmatched = _make_rich_line(
        "old-edited-unmatched",
        text="Unmatched edited",
        status="low_conf",
        y=700,
        conf=0.77,
        last_edit_origin="user",
    )

    old_page = Page(
        id="old-page",
        image_filename="old-page.png",
        width=1000,
        height=900,
        regions=[
            TextRegion(
                id="old-r",
                polygon=[(0, 0), (1000, 0), (1000, 900), (0, 900)],
                lines=[verified_match, ok_match, verified_unmatched, edited_unmatched],
            )
        ],
    )

    new_regions = [
        TextRegion(
            id="new-r",
            reading_order=0,
            polygon=[(90, 80), (420, 80), (420, 260), (90, 260)],
            lines=[
                TextLine(
                    id="new-l1",
                    polygon=[(110, 102), (390, 102), (390, 138), (110, 138)],
                    baseline=[(110, 130), (390, 130)],
                ),
                TextLine(
                    id="new-l2",
                    polygon=[(105, 203), (395, 203), (395, 238), (105, 238)],
                    baseline=[(105, 230), (395, 230)],
                ),
            ],
        )
    ]

    merged, summary = match_lines_preserve_text(
        old_page, new_regions, protect_verified=True
    )

    all_lines = [line for region in merged for line in region.lines]
    assert len(all_lines) == 4
    by_id = {line.id: line for line in all_lines}

    matched_l1 = next(line for line in all_lines if line.text == "Matched verified")
    assert matched_l1.status == "verified"
    assert matched_l1.conf == 0.94
    assert matched_l1.baseline_ocr == "ocr:Matched verified"
    assert matched_l1.hypotheses[0].text == "Matched verified"
    assert matched_l1.styles[0].kind == "rubric"
    assert matched_l1.lexical_edits[0].replacement == "Matc"
    assert matched_l1.review_spans[0].candidates == ["Matc"]
    assert matched_l1.char_positions is not None

    matched_ok = next(line for line in all_lines if line.text == "Matched plain")
    assert matched_ok.status == "ok"
    assert matched_ok.conf == 0.82

    assert by_id["old-verified-unmatched"].text == "Unmatched verified"
    assert by_id["old-verified-unmatched"].status == "verified"
    assert by_id["old-verified-unmatched"].baseline_ocr == "ocr:Unmatched verified"
    assert by_id["old-edited-unmatched"].text == "Unmatched edited"
    assert by_id["old-edited-unmatched"].last_edit_origin == "user"
    assert by_id["old-edited-unmatched"].status == "low_conf"

    assert summary["matched_lines"] == 2
    assert summary["preserved_unmatched_verified"] == 2
    assert summary["preserved_verified_lines"] == 2
    assert summary["preserved_edited_lines"] == 1

    assert [region.reading_order for region in merged] == list(range(len(merged)))
    reading_orders = [line.reading_order for line in all_lines]
    assert sorted(reading_orders) == list(range(len(all_lines)))


def _create_tiny_png(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (400, 600), "white").save(path)
    return path


def _extract_page_id(value: Any) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("id", "page_id"):
            if key in value:
                return str(value[key])
        return None
    for attr in ("id", "page_id"):
        if hasattr(value, attr):
            return str(getattr(value, attr))
    return None


def _extract_page_ids(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, dict):
        for key in ("page_ids", "pages", "ids"):
            if key in value:
                return _extract_page_ids(value[key])
        page_id = _extract_page_id(value)
        return [page_id] if page_id is not None else []
    if isinstance(value, (list, tuple)):
        ids: list[str] = []
        for item in value:
            ids.extend(_extract_page_ids(item))
        return ids
    page_id = _extract_page_id(value)
    return [page_id] if page_id is not None else []


def _list_page_ids(project: Any) -> list[str]:
    for name in ("list_pages", "pages"):
        method = getattr(project, name, None)
        if callable(method):
            return _extract_page_ids(method())
    return []


def _import_one_image(project: Any, image_path: Path) -> str:
    attempts = (
        ("import_source", image_path),
        ("import_images", [str(image_path)]),
        ("import_image", str(image_path)),
        ("add_image", str(image_path)),
    )
    for name, argument in attempts:
        method = getattr(project, name, None)
        if not callable(method):
            continue
        try:
            result = method(argument)
        except TypeError:
            result = method(str(image_path))
        ids = _extract_page_ids(result)
        if ids:
            return ids[0]
        ids = _list_page_ids(project)
        if ids:
            return ids[-1]
    ids = _list_page_ids(project)
    if ids:
        return ids[-1]
    raise AssertionError("could not import image or locate page id")


def _as_page(value: Any) -> Page:
    if isinstance(value, Page):
        return value
    if isinstance(value, dict):
        if isinstance(value.get("page"), dict):
            return Page.model_validate(value["page"])
        return Page.model_validate(value)
    return Page.model_validate(value)


def _save_page(project: Any, page: Page) -> Any:
    for name in ("save_page", "put_page", "update_page", "write_page", "_save_page"):
        method = getattr(project, name, None)
        if not callable(method):
            continue
        try:
            return method(page)
        except TypeError:
            try:
                return method(page.id, page)
            except TypeError:
                continue
    raise AssertionError("no page save method available")


def _page_payload(response_json: Any) -> dict[str, Any]:
    if isinstance(response_json, dict):
        if "regions" in response_json:
            return response_json
        for key in ("page", "data", "result"):
            nested = response_json.get(key)
            if isinstance(nested, dict):
                return _page_payload(nested)
    raise AssertionError("response does not contain a page payload")


def _sorted_regions(payload: dict[str, Any]) -> list[dict[str, Any]]:
    return sorted(payload["regions"], key=lambda region: region["reading_order"])


class _FakeLayoutEngine:
    name = "fake"

    def __init__(self, regions: list[TextRegion]) -> None:
        self._regions = regions

    def _result(self) -> list[TextRegion]:
        return copy.deepcopy(self._regions)

    def segment(self, *args: Any, **kwargs: Any) -> list[TextRegion]:
        return self._result()

    def segment_page(self, *args: Any, **kwargs: Any) -> list[TextRegion]:
        return self._result()

    def detect(self, *args: Any, **kwargs: Any) -> list[TextRegion]:
        return self._result()

    def detect_regions(self, *args: Any, **kwargs: Any) -> list[TextRegion]:
        return self._result()

    def layout(self, *args: Any, **kwargs: Any) -> list[TextRegion]:
        return self._result()

    def analyze(self, *args: Any, **kwargs: Any) -> list[TextRegion]:
        return self._result()

    def runtime_info(self) -> dict[str, Any]:
        return {"backend": self.name, "model_id": self.name, "device": "cpu", "providers": []}

    def __call__(self, *args: Any, **kwargs: Any) -> list[TextRegion]:
        return self._result()

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda *args, **kwargs: self._result()


def test_project_segment_page_preserve_proofread_and_api_roundtrips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_root = tmp_path / "proj"
    project = TypolithProject.create_project(project_root, name="test")
    image_path = _create_tiny_png(tmp_path / "page.png")
    page_id = _import_one_image(project, image_path)

    page = _as_page(project.get_page(page_id)).model_copy(deep=True)
    page.width = 400
    page.height = 600
    verified_line = TextLine(
        id="old-l1",
        polygon=[(40, 60), (340, 60), (340, 100), (40, 100)],
        baseline=[(40, 90), (340, 90)],
        text="Verified line one",
        conf=0.94,
        status="verified",
        hypotheses=[Hypothesis(source="manual", text="Verified line one", conf=0.94)],
        baseline_ocr="ocr line one",
        last_edit_origin="user",
    )
    second_line = TextLine(
        id="old-l2",
        polygon=[(40, 160), (340, 160), (340, 200), (40, 200)],
        baseline=[(40, 190), (340, 190)],
        text="Second line",
        conf=0.82,
        status="ok",
    )
    page.regions = [
        TextRegion(
            id="old-r1",
            reading_order=0,
            region_type="paragraph",
            polygon=[(20, 20), (200, 20), (200, 300), (20, 300)],
            lines=[verified_line],
        ),
        TextRegion(
            id="old-r2",
            reading_order=1,
            region_type="paragraph",
            polygon=[(220, 20), (380, 20), (380, 300), (220, 300)],
            lines=[second_line],
        ),
    ]
    _save_page(project, page)

    with pytest.raises(ValueError, match="verified lines"):
        project.segment_page(
            page_id, overwrite_verified=False, preserve_proofread=False
        )

    shifted_regions = [
        TextRegion(
            id="seg-r1",
            reading_order=0,
            region_type="paragraph",
            polygon=[(25, 25), (205, 25), (205, 305), (25, 305)],
            lines=[
                TextLine(
                    id="seg-l1",
                    polygon=[(45, 64), (345, 64), (345, 104), (45, 104)],
                    baseline=[(45, 94), (345, 94)],
                    text="",
                )
            ],
        ),
        TextRegion(
            id="seg-r2",
            reading_order=1,
            region_type="paragraph",
            polygon=[(225, 25), (385, 25), (385, 305), (225, 305)],
            lines=[
                TextLine(
                    id="seg-l2",
                    polygon=[(45, 164), (345, 164), (345, 204), (45, 204)],
                    baseline=[(45, 194), (345, 194)],
                    text="",
                )
            ],
        ),
    ]
    fake_engine = _FakeLayoutEngine(shifted_regions)

    import typolith.engines.layout as layout_module

    monkeypatch.setattr(
        layout_module, "get_layout_engine", lambda *args, **kwargs: fake_engine
    )

    project.segment_page(page_id, preserve_proofread=True)
    persisted = _as_page(project.get_page(page_id))
    persisted_lines = [
        line for region in persisted.regions for line in region.lines
    ]
    verified = next(line for line in persisted_lines if line.text == "Verified line one")
    assert verified.status == "verified"
    assert verified.conf == 0.94
    assert verified.baseline_ocr == "ocr line one"
    assert verified.last_edit_origin == "user"
    assert verified.hypotheses[0].text == "Verified line one"
    assert any(line.text == "Second line" for line in persisted_lines)

    xml_files = list(Path(project.root).rglob("*.xml"))
    assert xml_files, "expected persisted PAGE XML files"
    assert any(
        "Verified line one" in xml_path.read_text(encoding="utf-8")
        for xml_path in xml_files
    )

    client = TestClient(create_app(project.root))
    response = client.get(f"/api/pages/{page_id}")
    assert response.status_code == 200
    current_payload = _page_payload(response.json())
    current_regions = _sorted_regions(current_payload)
    assert len(current_regions) >= 2
    first_region_id = current_regions[0]["id"]

    response = client.put(
        f"/api/pages/{page_id}/regions/{first_region_id}",
        json={
            "polygon": [[5, 5], [390, 5], [390, 500], [5, 500]],
            "region_type": "marginalia",
        },
    )
    assert response.status_code == 200
    after_region_update = _page_payload(
        client.get(f"/api/pages/{page_id}").json()
    )
    updated_region = next(
        region
        for region in after_region_update["regions"]
        if region["id"] == first_region_id
    )
    assert updated_region["region_type"] == "marginalia"

    current_region_ids = [
        region["id"]
        for region in _sorted_regions(
            _page_payload(client.get(f"/api/pages/{page_id}").json())
        )
    ]
    reversed_ids = list(reversed(current_region_ids))
    response = client.post(
        f"/api/pages/{page_id}/regions/reorder",
        json={"region_order": reversed_ids},
    )
    assert response.status_code == 200
    reordered_payload = _page_payload(client.get(f"/api/pages/{page_id}").json())
    assert [region["id"] for region in _sorted_regions(reordered_payload)] == reversed_ids

    layout_payload = _page_payload(client.get(f"/api/pages/{page_id}").json())
    layout_regions = _sorted_regions(layout_payload)
    line_ids = [
        line["id"] for region in layout_regions for line in region["lines"]
    ]
    assert line_ids
    target_line_id = line_ids[0]
    response = client.put(
        f"/api/pages/{page_id}/layout",
        json={
            "region_updates": [
                {
                    "region_id": layout_regions[0]["id"],
                    "region_type": "heading",
                    "polygon": [[2, 2], [398, 2], [398, 598], [2, 598]],
                }
            ],
            "line_updates": [
                {
                    "line_id": target_line_id,
                    "polygon": [[3, 3], [390, 3], [390, 24], [3, 24]],
                    "baseline": [[3, 20], [390, 20]],
                }
            ],
            "region_order": [region["id"] for region in layout_regions],
            "line_order": line_ids,
        },
    )
    assert response.status_code == 200
    final_payload = _page_payload(client.get(f"/api/pages/{page_id}").json())
    final_lines = [
        line for region in final_payload["regions"] for line in region["lines"]
    ]
    final_line = next(line for line in final_lines if line["id"] == target_line_id)
    assert final_line["baseline"] == [[3, 20], [390, 20]]
    assert final_line["polygon"] == [[3, 3], [390, 3], [390, 24], [3, 24]]

    preserved_verified = next(
        line for line in final_lines if line["text"] == "Verified line one"
    )
    assert preserved_verified["status"] == "verified"
    assert preserved_verified["conf"] == 0.94
    assert preserved_verified["baseline_ocr"] == "ocr line one"
    assert preserved_verified["last_edit_origin"] == "user"
