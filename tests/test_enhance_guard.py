"""Tests for enhanced page cleanup, metadata preservation, thumbnails, and layout calibration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageCms, ImageDraw

from typolith.api.app import create_app
from typolith.engines.dewarp import analyze_page_geometry
from typolith.engines.enhance_guard import (
    BLEED_THRESHOLD_CINNABAR_SHARP,
    BLEED_THRESHOLD_DEFAULT,
    _ink_fields,
    assess_enhanced_discrepancy,
    build_cleanup_protection_mask,
    compute_bleed_threshold,
    extract_image_save_metadata,
)
from typolith.engines.medieval_layout import detect_and_bind_drop_capitals
from typolith.engines.preprocess import (
    analyze_page_scan_quality,
    assess_page_degradation,
    clean_page_bleedthrough_and_shadows,
    enhance_page_image,
)
from typolith.ir.models import Page, TextLine, TextRegion
from typolith.storage.project import TypolithProject


def _luma(rgb: np.ndarray | Image.Image) -> np.ndarray:
    arr = np.asarray(rgb, dtype=np.float32)
    return (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]).astype(np.float32)


def _crop(arr: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    return arr[y0:y1, x0:x1]


def _make_text_line(line_id: str, order: int, box: tuple[int, int, int, int]) -> TextLine:
    x0, y0, x1, y1 = box
    return TextLine(
        id=line_id,
        reading_order=order,
        baseline=[(x0, y1 - 3), (x1, y1 - 3)],
        polygon=[(x0, y0), (x1, y0), (x1, y1), (x0, y1)],
        text="образец текста",
    )


def _poly(box: tuple[int, int, int, int]) -> list[tuple[int, int]]:
    x0, y0, x1, y1 = box
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _make_simple_page(
    page_id: str,
    filename: str,
    width: int,
    height: int,
    line_boxes: list[tuple[int, int, int, int]] | None = None,
) -> Page:
    if line_boxes is None:
        line_boxes = [(100, 100, 600, 130)]
    lines = [_make_text_line(f"l{i}", i, box) for i, box in enumerate(line_boxes)]
    return Page(
        id=page_id,
        index=0,
        image_filename=filename,
        width=width,
        height=height,
        regions=[TextRegion(id="r1", reading_order=0, region_type="paragraph", lines=lines)],
        status="ocr",
    )


def _cleanup_scene() -> tuple[np.ndarray, dict[str, tuple[int, int, int, int]]]:
    w, h = 700, 900
    arr = np.full((h, w, 3), (240.0, 234.0, 220.0), dtype=np.float32)

    for y in range(120, 270, 24):
        arr[y : y + 9, 110:590] = (25, 25, 25)

    for y0 in (300, 360, 440, 500):
        arr[y0 : y0 + 16, 220:520] -= 30.0

    for y in (285, 330, 410):
        arr[y : y + 1, 120:200] = (30, 30, 30)
        arr[y - 10 : y, 160:161] = (30, 30, 30)

    arr[610:630, 420:500] = (35, 55, 190)
    arr[650:670, 420:500] = (185, 38, 28)

    for y in range(200, 700, 18):
        arr[y : y + 3, 25:95] = (75, 75, 75)
        arr[y : y + 3, 605:675] = (75, 75, 75)

    for y in range(550, 620, 3):
        arr[y : y + 2, 550:620] = (30, 30, 30)
    for x in range(550, 620, 4):
        arr[550:620, x : x + 1] = (30, 30, 30)

    boxes = {
        "bleed": (220, 300, 520, 316),
        "thin": (120, 285, 200, 286),
        "blue": (420, 610, 500, 630),
        "red": (420, 650, 500, 670),
        "marginalia": (25, 200, 95, 700),
        "ornament": (550, 550, 620, 620),
    }
    return np.clip(arr, 0.0, 255.0).astype(np.uint8), boxes


def _shadow_page(
    *,
    skew: bool = False,
    bg: tuple[int, int, int] = (240, 234, 220),
    dark: tuple[int, int, int] = (28, 28, 28),
    size: tuple[int, int] = (700, 900),
) -> Image.Image:
    w, h = size
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    shadow = np.exp(-((xs / 0.14) ** 2)) * 95.0
    arr = np.empty((h, w, 3), dtype=np.float32)
    arr[:] = bg
    arr -= shadow[..., None]
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)
    if skew:
        for y in range(140, 720, 45):
            draw.line((90, y, 610, y + 18), fill=dark, width=8)
    else:
        for y in range(140, 720, 45):
            draw.rectangle([90, y, 610, y + 8], fill=dark)
    return img


def _dark_bars_page() -> Image.Image:
    w, h = 700, 900
    arr = np.empty((h, w, 3), dtype=np.float32)
    arr[:] = (140, 130, 115)
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    arr -= (np.exp(-((xs / 0.30) ** 2)) * 35.0)[..., None]
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)
    for y in range(80, 820, 47):
        draw.rectangle([70, y, 630, y + 10], fill=(8, 8, 8))
    return img


def _icc_bytes() -> bytes:
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
    return profile.tobytes()


def _save_sample_tiff(path: Path) -> bytes:
    im = Image.new("RGB", (200, 300), (238, 231, 216))
    draw = ImageDraw.Draw(im)
    for y in range(30, 280, 25):
        draw.line((25, y, 175, y + 10), fill=(25, 25, 25), width=6)
    icc = _icc_bytes()
    im.save(path, format="TIFF", compression="tiff_lzw", dpi=(400, 400), icc_profile=icc)
    return icc


def test_bleed_threshold_defaults_and_engine_consistency() -> None:
    assert BLEED_THRESHOLD_DEFAULT == pytest.approx(0.080)
    assert BLEED_THRESHOLD_CINNABAR_SHARP == pytest.approx(0.140)

    assert compute_bleed_threshold(
        has_cinnabar=True, edge_sharpness=0.6, ink_contrast=90.0
    ) == pytest.approx(0.140)
    assert compute_bleed_threshold(
        has_cinnabar=False, edge_sharpness=0.6, ink_contrast=90.0
    ) == pytest.approx(0.080)
    assert compute_bleed_threshold(
        has_cinnabar=True, edge_sharpness=0.3, ink_contrast=90.0
    ) == pytest.approx(0.080)
    assert compute_bleed_threshold(
        has_cinnabar=True, edge_sharpness=0.6, ink_contrast=50.0
    ) == pytest.approx(0.080)

    # Cinnabar + ~10% ghost strokes: falls between 0.080 and 0.140 so all analyzers agree
    # bleedthrough does not falsely trip the cinnabar threshold.
    arr = np.full((600, 500, 3), (242.0, 236.0, 222.0), dtype=np.float32)
    arr[60:110, 80:420] = (185.0, 38.0, 28.0)
    arr[140:170, 80:420] = (22.0, 22.0, 22.0)
    arr[240:315, 80:460] -= 32.0
    cinn_img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

    scan_q = analyze_page_scan_quality(cinn_img)
    deg = assess_page_degradation(cinn_img)
    geom = analyze_page_geometry(cinn_img)

    assert scan_q["has_cinnabar"] is True
    assert deg["has_cinnabar"] is True
    expected_thr = compute_bleed_threshold(
        has_cinnabar=True,
        edge_sharpness=float(deg["edge_sharpness"]),
        ink_contrast=float(deg["ink_contrast"]),
    )
    assert ("bleedthrough" in scan_q["issues"]) is (scan_q["bleed_fraction"] >= expected_thr)
    assert geom["needs_cleanup"] is (
        geom["spine_shadow_drop"] >= 24.0 or geom["bleed_fraction"] >= expected_thr
    )


def test_cleanup_protection_masks_and_clean_page() -> None:
    arr, boxes = _cleanup_scene()
    depth, _ = _ink_fields(arr.astype(np.float32))
    ink_p98 = float(np.percentile(depth, 98))
    prot = build_cleanup_protection_mask(arr, depth, ink_p98, preserve_cinnabar=True)

    for key in ("cinnabar_mask", "thin_stroke_mask", "marginalia_mask", "ornament_mask", "keep_mask"):
        assert key in prot
        assert prot[key].shape == arr.shape[:2]

    assert _crop(prot["cinnabar_mask"], boxes["red"]).max() > 0.0
    assert _crop(prot["cinnabar_mask"], boxes["blue"]).max() > 0.0
    assert _crop(prot["thin_stroke_mask"], boxes["thin"]).max() > 0.0
    assert _crop(prot["marginalia_mask"], boxes["marginalia"]).max() > 0.0
    assert _crop(prot["ornament_mask"], boxes["ornament"]).max() > 0.0
    assert _crop(prot["keep_mask"], boxes["red"]).max() > 0.0

    cleaned, meta = clean_page_bleedthrough_and_shadows(
        Image.fromarray(arr),
        remove_spine_shadow=True,
        suppress_bleedthrough=True,
        preserve_cinnabar=True,
    )
    assert cleaned.size == (700, 900)
    assert "protected_fractions" in meta
    assert meta["protected_fractions"]["ornament"] > 0.0
    assert "discrepancy" in meta

    cleaned_arr = np.asarray(cleaned.convert("RGB"), dtype=np.float32)
    before = _luma(arr)
    after = _luma(cleaned_arr)

    for box in (boxes["bleed"], (220, 360, 520, 376), (220, 500, 520, 516)):
        gain = float(_crop(after, box).mean() - _crop(before, box).mean())
        assert gain >= 10.0

    red = cleaned_arr[660, 460]
    blue = cleaned_arr[620, 460]
    assert float(red[0] - red[1]) > 60.0
    assert float(blue[2] - blue[0]) > 60.0

    x0, y0, x1, y1 = boxes["thin"]
    assert float(after[y0:y1, x0:x1].min()) < 100.0

    marg_before = _crop(before, boxes["marginalia"])
    marg_after = _crop(after, boxes["marginalia"])
    assert float(marg_after.mean()) <= float(marg_before.mean()) + 15.0
    assert float(np.percentile(marg_after, 10)) < 160.0

    orn_after = _crop(after, boxes["ornament"])
    assert float((orn_after < 140.0).mean()) > 0.20


def test_discrepancy_clean_restoration_and_stroke_color_loss() -> None:
    w = h = 400
    arr = np.full((h, w, 3), (240.0, 234.0, 220.0), dtype=np.float32)
    # Dense 1px strokes covering a sizable region so both p98 and grid cell counts stay strong
    for y in range(60, 140, 3):
        arr[y : y + 1, 60:220] = (20.0, 20.0, 20.0)
    thin_img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    clean = assess_enhanced_discrepancy(thin_img, thin_img.copy())
    assert clean["has_warning"] is False
    assert clean["flagged_regions"] == []

    thin_arr = np.asarray(thin_img).copy()
    thin_arr[56:144, 56:224] = (240, 234, 220)
    lost_thin = assess_enhanced_discrepancy(thin_img, Image.fromarray(thin_arr))
    assert lost_thin["has_warning"] is True
    assert lost_thin["thin_stroke_loss_ratio"] > 0.0
    assert any(item["kind"] == "thin_stroke_loss" for item in lost_thin["flagged_regions"])
    for item in lost_thin["flagged_regions"]:
        assert len(item["bbox"]) == 4
        assert "severity" in item

    c_arr = np.full((h, w, 3), (240.0, 234.0, 220.0), dtype=np.float32)
    c_arr[100:180, 100:220] = (185.0, 38.0, 28.0)
    c_arr[200:280, 100:220] = (35.0, 55.0, 190.0)
    color_img = Image.fromarray(c_arr.astype(np.uint8))
    c_arr_erased = np.asarray(color_img).copy()
    c_arr_erased[96:284, 96:224] = (240, 234, 220)
    lost_color = assess_enhanced_discrepancy(color_img, Image.fromarray(c_arr_erased))
    assert lost_color["has_warning"] is True
    assert lost_color["color_loss_ratio"] > 0.0
    assert any(item["kind"] == "color_loss" for item in lost_color["flagged_regions"])


def test_enhance_page_image_and_project_expose_discrepancy(tmp_path: Path) -> None:
    arr, _ = _cleanup_scene()
    img = Image.fromarray(arr)
    _out_img, meta = enhance_page_image(img, mode="light")
    assert "discrepancy" in meta
    assert "has_warning" in meta["discrepancy"]

    proj = TypolithProject.create_project(
        tmp_path / "proj_meta", name="Meta", script_profile="cu-synodal"
    )
    img.save(proj.pages_dir / "p0001.png", format="PNG")
    proj.save_page(_make_simple_page("p0001", "p0001.png", img.width, img.height))

    enhanced = proj.enhance_page("p0001", mode="light")
    assert enhanced["enhanced"] is True
    info = proj.page_enhance_info("p0001")
    assert isinstance(info["discrepancy"], dict)


def test_cleanup_only_enhanced_layer_is_reversible(tmp_path: Path) -> None:
    proj = TypolithProject.create_project(
        tmp_path / "proj_clean", name="Clean", script_profile="cu-synodal"
    )
    img = _shadow_page(skew=False)
    page_path = proj.pages_dir / "p0001.png"
    img.save(page_path, format="PNG")
    orig_bytes = page_path.read_bytes()
    proj.save_page(_make_simple_page("p0001", "p0001.png", img.width, img.height))

    result = proj.rectify_page_geometry(
        "p0001", mode="auto", cleanup_shadows=True, suppress_bleedthrough=False
    )
    assert result["applied"] is True
    assert page_path.read_bytes() == orig_bytes
    assert proj.page_geometry_info("p0001")["rectified"] is False

    info = proj.page_enhance_info("p0001")
    assert info["enhanced"] is True
    assert info["mode"] == "cleanup"

    cleared = proj.clear_page_enhancement("p0001")
    assert cleared["cleared"] is True
    assert proj.effective_page_image_path("p0001") == proj.page_image_path("p0001")


def test_geometry_plus_cleanup_keeps_original_shadow(tmp_path: Path) -> None:
    proj = TypolithProject.create_project(
        tmp_path / "proj_geom", name="Geom", script_profile="cu-synodal"
    )
    img = _shadow_page(skew=True)
    img.save(proj.pages_dir / "p0001.png", format="PNG")
    proj.save_page(
        _make_simple_page(
            "p0001",
            "p0001.png",
            img.width,
            img.height,
            line_boxes=[(90, 150, 610, 180), (90, 250, 610, 280), (90, 350, 610, 380)],
        )
    )

    result = proj.rectify_page_geometry(
        "p0001", mode="force", deskew=True, cleanup_shadows=True, suppress_bleedthrough=False
    )
    assert result["applied"] is True

    orig = Image.open(proj.page_image_path("p0001")).convert("L")
    enh_path = proj.enhanced_image_path("p0001")
    assert enh_path is not None and enh_path.exists()
    enh = Image.open(enh_path).convert("L")

    orig_left = float(np.asarray(orig)[50:850, 5:60].mean())
    enh_left = float(np.asarray(enh)[50:850, 5:60].mean())
    assert enh_left - orig_left >= 20.0


def test_prior_enhanced_layer_survives_geometry_rectification(tmp_path: Path) -> None:
    proj = TypolithProject.create_project(
        tmp_path / "proj_keep", name="Keep", script_profile="cu-synodal"
    )
    img = _shadow_page(skew=True, bg=(175, 165, 145), dark=(22, 22, 22))
    img.save(proj.pages_dir / "p0001.png", format="PNG")
    proj.save_page(
        _make_simple_page(
            "p0001",
            "p0001.png",
            img.width,
            img.height,
            line_boxes=[(90, 150, 610, 180), (90, 250, 610, 280), (90, 350, 610, 380)],
        )
    )

    enhanced = proj.enhance_page("p0001", mode="light")
    assert enhanced["enhanced"] is True

    res = proj.rectify_page_geometry(
        "p0001", mode="auto", deskew=True, cleanup_shadows=False
    )
    assert res["applied"] is True
    assert proj.page_enhance_info("p0001")["enhanced"] is True
    enh_path = proj.enhanced_image_path("p0001")
    assert enh_path is not None
    with Image.open(enh_path) as enh:
        with Image.open(proj.page_image_path("p0001")) as page:
            assert enh.size == page.size


def test_tiff_metadata_round_trip_and_rectification(tmp_path: Path) -> None:
    tif_path = tmp_path / "sample.tiff"
    icc = _save_sample_tiff(tif_path)

    with Image.open(tif_path) as src:
        src.load()
        meta = extract_image_save_metadata(tif_path, src)

    assert meta["compression"] == "tiff_lzw"
    assert meta["icc_profile"] == icc
    dpi = meta["dpi"]
    assert abs(float(dpi[0]) - 400.0) < 1.0
    assert abs(float(dpi[1]) - 400.0) < 1.0

    out = Image.new("RGB", (200, 300), (238, 231, 216))
    TypolithProject._save_image_atomic_same_format(out, tif_path, source_save_meta=meta)

    with Image.open(tif_path) as saved:
        saved.load()
        assert saved.info.get("compression") == "tiff_lzw"
        saved_dpi = saved.info.get("dpi")
        assert abs(float(saved_dpi[0]) - 400.0) < 1.0
        assert saved.info.get("icc_profile") == icc

    proj = TypolithProject.create_project(
        tmp_path / "proj_tiff", name="Tiff", script_profile="cu-synodal"
    )
    p_tif = proj.pages_dir / "p0001.tiff"
    icc_proj = _save_sample_tiff(p_tif)
    proj.save_page(_make_simple_page("p0001", "p0001.tiff", 200, 300))

    result = proj.rectify_page_geometry(
        "p0001", mode="force", deskew=True, cleanup_shadows=True, suppress_bleedthrough=False
    )
    assert result["applied"] is True

    with Image.open(proj.page_image_path("p0001")) as saved_proj:
        saved_proj.load()
        assert saved_proj.info.get("compression") == "tiff_lzw"
        dpi_proj = saved_proj.info.get("dpi")
        assert abs(float(dpi_proj[0]) - 400.0) < 1.0
        assert saved_proj.info.get("icc_profile") == icc_proj


def test_thumbnail_cache_invalidates_on_enhance_and_clear(tmp_path: Path) -> None:
    proj = TypolithProject.create_project(
        tmp_path / "proj_thumb", name="Thumb", script_profile="cu-synodal"
    )
    img = _dark_bars_page()
    img.save(proj.pages_dir / "p0001.png", format="PNG")
    proj.save_page(_make_simple_page("p0001", "p0001.png", img.width, img.height))

    client = TestClient(create_app(project_dir=proj.root))
    r1 = client.get("/api/pages/p0001/thumb")
    assert r1.status_code == 200
    assert r1.headers.get("cache-control") == "no-cache"
    etag1 = r1.headers.get("etag")
    assert etag1

    r2 = client.get("/api/pages/p0001/thumb", headers={"If-None-Match": etag1})
    assert r2.status_code == 304

    enhanced = proj.enhance_page("p0001", mode="light")
    assert enhanced["enhanced"] is True

    r3 = client.get("/api/pages/p0001/thumb", headers={"If-None-Match": etag1})
    assert r3.status_code == 200
    etag2 = r3.headers.get("etag")
    assert etag2 and etag2 != etag1
    assert r3.content != r1.content

    cleared = proj.clear_page_enhancement("p0001")
    assert cleared["cleared"] is True

    r4 = client.get("/api/pages/p0001/thumb", headers={"If-None-Match": etag2})
    assert r4.status_code == 200
    etag3 = r4.headers.get("etag")
    assert etag3 and etag3 != etag2


def test_ornament_notch_rejects_column_divider_and_badge() -> None:
    lines = [
        (80, 100, 520, 130),
        (80, 150, 520, 180),
        (80, 200, 520, 230),
        (80, 250, 520, 280),
    ]
    text_lines = [_make_text_line(f"l{i}", i, box) for i, box in enumerate(lines)]
    para = TextRegion(id="r1", reading_order=0, region_type="paragraph", lines=text_lines, polygon=_poly((80, 100, 520, 280)))

    for orn_bbox in ((96, 40, 110, 440), (104, 112, 128, 136)):
        ornament = TextRegion(id="orn", reading_order=1, region_type="ornament", lines=[], polygon=_poly(orn_bbox))
        page = Page(
            id="p0001",
            index=0,
            image_filename="p0001.png",
            width=600,
            height=500,
            regions=[para, ornament],
            status="ocr",
        )
        img = Image.new("RGB", (600, 500), (240, 234, 220))
        draw = ImageDraw.Draw(img)
        draw.rectangle(orn_bbox, outline=(120, 20, 20), width=2)
        for box in lines:
            draw.rectangle([box[0], box[1], box[2], box[1] + 6], fill=(30, 30, 30))

        bindings = detect_and_bind_drop_capitals(page, img)
        assert sum(1 for item in bindings if item.get("source") == "ornament_notch") == 0


def test_ornament_notch_detects_genuine_drop_capital() -> None:
    lines = [
        (180, 105, 520, 130),
        (180, 150, 520, 175),
        (180, 195, 520, 220),
        (96, 240, 520, 265),
    ]
    text_lines = [_make_text_line(f"l{i}", i, box) for i, box in enumerate(lines)]
    para = TextRegion(id="r1", reading_order=0, region_type="paragraph", lines=text_lines, polygon=_poly((96, 105, 520, 265)))
    ornament = TextRegion(id="orn", reading_order=1, region_type="ornament", lines=[], polygon=_poly((110, 100, 174, 184)))
    page = Page(
        id="p0001",
        index=0,
        image_filename="p0001.png",
        width=600,
        height=500,
        regions=[para, ornament],
        status="ocr",
    )

    img = Image.new("RGB", (600, 500), (240, 234, 220))
    draw = ImageDraw.Draw(img)
    draw.rectangle([110, 100, 174, 184], fill=(182, 38, 30))
    for box in lines:
        draw.rectangle([box[0], box[1], box[2], box[1] + 7], fill=(30, 30, 30))

    bindings = detect_and_bind_drop_capitals(page, img)
    assert any(item.get("source") == "ornament_notch" for item in bindings)
