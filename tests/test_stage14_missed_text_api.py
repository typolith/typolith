"""API and completeness integration tests for Stage 1.4 missed-text audit."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from typolith.api.app import create_app
from typolith.engines import optical as optical_mod
from typolith.storage.project import TypolithProject


def _make_stage14_project(tmp_path: Path) -> tuple[TypolithProject, dict[str, list[str]]]:
    src_dir = tmp_path / "src_pages"
    src_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(1, 4):
        im = Image.new("RGB", (600, 800), (248, 244, 232))
        dr = ImageDraw.Draw(im)
        dr.rectangle([60, 120, 480, 146], fill=(30, 30, 30))
        dr.rectangle([60, 170, 480, 196], fill=(30, 30, 30))
        # Repeated top border ornament on all 3 pages outside recognized lines.
        dr.rectangle([40, 20, 320, 44], outline=(28, 28, 28), width=4)
        dr.line([40, 20, 320, 44], fill=(28, 28, 28), width=3)
        if idx == 1:
            # Missed body line and cinnabar margin note on page 1.
            dr.rectangle([60, 290, 440, 320], fill=(28, 28, 28))
            dr.rectangle([490, 220, 565, 250], fill=(185, 36, 28))
            # Partially clipped ink at right edge of line 2.
            dr.rectangle([488, 174, 520, 194], fill=(28, 28, 28))
        im.save(src_dir / f"p{idx}.png", format="PNG")

    proj_root = tmp_path / "proj"
    proj = TypolithProject.create_project(proj_root, name="Stage14Test", script_profile="cu-synodal")
    pages = proj.import_source(src_dir)
    line_ids: dict[str, list[str]] = {}
    for page in pages:
        l1 = proj.add_line(page.id, [(55, 115), (485, 115), (485, 150), (55, 150)], text="Во имя Отца")
        l2 = proj.add_line(page.id, [(55, 165), (485, 165), (485, 200), (55, 200)], text="и Сына и Святаго Духа")
        proj.update_line(page.id, l1.id, text="Во имя Отца", status="verified")
        proj.update_line(page.id, l2.id, text="и Сына и Святаго Духа", status="verified")
        line_ids[page.id] = [l1.id, l2.id]

    # Write a wiped enhanced copy for p0001 to verify crop reads archival original instead.
    proj.enhanced_dir.mkdir(parents=True, exist_ok=True)
    enh_blank = Image.new("RGB", (600, 800), (255, 255, 255))
    enh_blank.save(proj.enhanced_dir / f"{pages[0].id}.png", format="PNG")
    return proj, line_ids


def test_missed_text_scan_cache_and_original_crop(tmp_path: Path) -> None:
    proj, _ = _make_stage14_project(tmp_path)
    app = create_app(proj.root)
    client = TestClient(app)

    r1 = client.get("/api/project/missed-text")
    assert r1.status_code == 200, r1.text
    data = r1.json()
    assert data["cached"] is False
    assert data["scanned_pages"] == 3
    cards = data["cards"]
    assert len(cards) >= 4
    assert any(c.get("is_cinnabar") for c in cards)
    assert any(c.get("repeat_group_id") for c in cards)

    r2 = client.get("/api/project/missed-text")
    assert r2.status_code == 200
    assert r2.json()["cached"] is True

    r3 = client.post("/api/project/missed-text/scan", json={"force": True})
    assert r3.status_code == 200
    assert r3.json()["cached"] is False

    # Archival crop on page 1 must contain dark/cinnabar pixels even though .enhanced is pure white.
    p1_card = next(c for c in cards if c["page_id"] == "p0001" and c["bbox"][2] > c["bbox"][0])
    x0, y0, x1, y1 = p1_card["bbox"]
    crop_res = client.get(f"/api/pages/p0001/missed-text/crop?x0={x0}&y0={y0}&x1={x1}&y1={y1}&pad=6")
    assert crop_res.status_code == 200
    assert crop_res.headers["content-type"].startswith("image/png")
    crop_arr = np.asarray(Image.open(io.BytesIO(crop_res.content)).convert("RGB"))
    assert int(crop_arr.min()) < 160


def test_missed_text_actions_targeted_ocr_and_group_batch(tmp_path: Path, monkeypatch) -> None:
    proj, line_ids = _make_stage14_project(tmp_path)
    dummy_model = proj.root / "models" / "dummy.onnx"
    dummy_model.parent.mkdir(parents=True, exist_ok=True)
    dummy_model.write_bytes(b"onnx-placeholder")

    ocr_calls: list[set[str] | None] = []

    class _FakeEngine:
        def recognize_lines(self, *, image_path, lines, only_line_ids=None, detect_rubric=True):
            ocr_calls.append(set(only_line_ids) if only_line_ids is not None else None)
            out = []
            for ln in lines:
                if only_line_ids is None or ln.id in only_line_ids:
                    out.append(
                        SimpleNamespace(
                            id=ln.id,
                            text="Сл҃ово но́вое",
                            conf=0.97,
                            status="ok",
                            styles=[],
                            baseline_ocr="Сл҃ово но́вое",
                        )
                    )
            return out

    monkeypatch.setattr(optical_mod, "load_optical_engine", lambda *a, **k: _FakeEngine())

    app = create_app(proj.root)
    client = TestClient(app)
    cards = client.get("/api/project/missed-text").json()["cards"]

    add_card = next(c for c in cards if c["page_id"] == "p0001" and not c.get("repeat_group_id"))
    res_add = client.post(
        "/api/project/missed-text/action",
        json={
            "card_id": add_card["card_id"],
            "action": "add_line",
            "run_ocr": True,
            "model_path": str(dummy_model),
        },
    )
    assert res_add.status_code == 200, res_add.text
    add_body = res_add.json()
    new_lid = add_body["line_id"]
    assert new_lid
    assert ocr_calls == [{new_lid}]
    assert add_body["ocr_result"]["text"] == "Сл҃ово но́вое"

    # Existing verified lines must remain completely untouched.
    p1_after = proj.get_page("p0001")
    existing = {ln.id: ln for r in p1_after.regions for ln in r.lines}
    assert existing[line_ids["p0001"][0]].text == "Во имя Отца"
    assert existing[line_ids["p0001"][0]].status == "verified"
    assert existing[new_lid].text == "Сл҃ово но́вое"

    # Repeat-group batch graphics across 3 pages.
    grp_card = next(c for c in cards if c.get("repeat_group_id"))
    res_grp = client.post(
        "/api/project/missed-text/action",
        json={"card_id": grp_card["card_id"], "action": "graphics", "apply_to_group": True},
    )
    assert res_grp.status_code == 200, res_grp.text
    grp_body = res_grp.json()
    assert len(grp_body["affected_card_ids"]) >= 3
    assert grp_body["completeness"]["graphics_count"] >= 3
    assert grp_body["completeness"]["lines_total"] == 7

    # Exclude any remaining open real card(s) and confirm open KPI == open cards count == 0.
    remaining_open = [c for c in grp_body["cards"] if c["status"] == "open"]
    for rem in remaining_open:
        res_rem = client.post(
            "/api/project/missed-text/action",
            json={"card_id": rem["card_id"], "action": "exclude"},
        )
        assert res_rem.status_code == 200, res_rem.text
    after_body = client.get("/api/project/missed-text").json()
    assert after_body["completeness"]["open_missed_count"] == 0
    assert sum(1 for c in after_body["cards"] if c["status"] == "open") == 0
    assert after_body["completeness"]["lines_total"] == 7

    # Inline card unclear & exclude + expand geometry.
    synthetic_card = {
        "card_id": "synthetic_expand_1",
        "page_id": "p0002",
        "kind": "clipped_edge",
        "status": "open",
        "target_line_id": line_ids["p0002"][1],
        "suggested_polygon": [[55, 165], [520, 165], [520, 200], [55, 200]],
        "expand_polygon": [[55, 165], [520, 165], [520, 200], [55, 200]],
    }
    res_exp = client.post(
        "/api/project/missed-text/action",
        json={"card": synthetic_card, "action": "expand"},
    )
    assert res_exp.status_code == 200, res_exp.text
    p2_ln = [
        ln
        for r in proj.get_page("p0002").regions
        for ln in r.lines
        if ln.id == line_ids["p0002"][1]
    ][0]
    assert max(pt[0] for pt in p2_ln.polygon) >= 520

    res_unc = client.post(
        "/api/project/missed-text/action",
        json={"card": {**synthetic_card, "card_id": "syn_unc"}, "action": "unclear"},
    )
    assert res_unc.status_code == 200

    res_exc = client.post(
        "/api/project/missed-text/action",
        json={"card": {**synthetic_card, "card_id": "syn_exc"}, "action": "exclude"},
    )
    assert res_exc.status_code == 200


def test_completeness_quality_audit_and_export(tmp_path: Path) -> None:
    proj, _ = _make_stage14_project(tmp_path)
    app = create_app(proj.root)
    client = TestClient(app)

    comp = client.get("/api/project/completeness")
    assert comp.status_code == 200, comp.text
    comp_data = comp.json()
    assert comp_data["pages_total"] == 3
    assert "completeness_pct" in comp_data

    qa_json = client.get("/api/project/quality-audit?format=json")
    assert qa_json.status_code == 200
    assert qa_json.json()["completeness"]["pages_total"] == 3

    qa_html = client.get("/api/project/quality-audit?format=html")
    assert qa_html.status_code == 200
    assert "Volume Completeness" in qa_html.text

    out_md = proj.root / "export_out.md"
    exp = client.post("/api/export", json={"format": "markdown", "out_path": str(out_md)})
    assert exp.status_code == 200, exp.text
    assert exp.json()["completeness"]["pages_total"] == 3
