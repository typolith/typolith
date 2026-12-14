"""Tests for Stage 2.3B non-destructive field-photo quality gate."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFilter

from typolith.api.app import create_app
from typolith.engines.field_gate import (
    check_image_integrity,
    compute_dhash,
    compute_sharpness_score,
    detect_numbering_breaks,
    extract_page_folio,
    find_duplicate_frames,
    hamming_distance,
    parse_folio_token,
)
from typolith.ir.models import Page, TextLine, TextRegion
from typolith.storage.project import TypolithProject


def _sharp_text_page(width: int = 768, height: int = 1024) -> Image.Image:
    img = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(img)
    for y in range(96, height - 96, 24):
        x = 72
        while x < width - 72:
            block = 26 if ((x // 13 + y // 24) % 7 == 0) else 10
            draw.rectangle([x, y, x + block, y + 10], fill=0)
            x += block + 9
    for x in range(80, width - 80, 48):
        draw.line([(x, 72), (x, height - 72)], fill=0, width=4)
    return img


def _noise_image(seed: int, size: tuple[int, int] = (96, 96)) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 2, size=(size[1], size[0]), dtype=np.uint8) * 255
    return Image.fromarray(arr, mode="L")


def _brightness_variant(img: Image.Image) -> Image.Image:
    return img.point(lambda p: min(255, int(p * 0.92 + 12)))


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _make_line(text: str, y: float = 40.0, *, line_id: str = "l1") -> TextLine:
    return TextLine.model_construct(
        id=line_id,
        text=text,
        polygon=[
            (0, int(y)),
            (120, int(y)),
            (120, int(y) + 20),
            (0, int(y) + 20),
        ],
        baseline=[(0, int(y) + 20), (120, int(y) + 20)],
    )


def _make_region(
    region_type: str, texts: list[tuple[str, float]], *, region_id: str = "r1"
) -> TextRegion:
    return TextRegion.model_construct(
        id=region_id,
        region_type=region_type,
        lines=[
            _make_line(text, y, line_id=f"{region_id}-l{i}")
            for i, (text, y) in enumerate(texts)
        ],
    )


def _make_page(regions: list[TextRegion], height: float = 1000.0) -> Page:
    return Page.model_construct(
        regions=regions,
        height=height,
        width=800.0,
    )


def _extract_scan_payload(obj: Any) -> dict[str, Any] | None:
    candidates: list[dict[str, Any]] = []

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            if "non_destructive" in value:
                candidates.append(value)
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(obj)
    for candidate in candidates:
        if "summary" in candidate and "findings" in candidate:
            return candidate
    return candidates[0] if candidates else None


def _snapshot_project_images(project: TypolithProject) -> dict[str, Any]:
    pages = [str(p) for p in project.manifest.pages]
    images: dict[str, Any] = {}
    for pid in pages:
        raw_path = project.page_image_path(pid)
        if raw_path is None:
            images[pid] = None
            continue
        path = Path(raw_path)
        if path.exists():
            raw = path.read_bytes()
            images[pid] = (
                str(path),
                len(raw),
                _sha256_bytes(raw),
            )
        else:
            images[pid] = (str(path), None, None)
    return {"pages": pages, "images": images}


def test_check_image_integrity_missing_and_empty_file(tmp_path: Path) -> None:
    missing = tmp_path / "missing.png"
    result = check_image_integrity(missing)
    assert result["ok"] is False
    assert result["error"] == "file_not_found"

    empty = tmp_path / "empty.tif"
    empty.write_bytes(b"")
    result = check_image_integrity(empty)
    assert result["ok"] is False
    assert result["file_size_bytes"] == 0
    assert result["error"] == "empty_file"


def test_check_image_integrity_corrupt_and_truncated_tiff(tmp_path: Path) -> None:
    header_only = tmp_path / "header-only.tif"
    header_only.write_bytes(b"II*\x00")
    result = check_image_integrity(header_only)
    assert result["ok"] is False
    assert result["error"]

    valid = tmp_path / "valid.tif"
    Image.new("L", (64, 64), 128).save(valid, format="TIFF")
    full_bytes = valid.read_bytes()
    truncated = tmp_path / "truncated.tif"
    truncated.write_bytes(full_bytes[: len(full_bytes) // 2])
    result = check_image_integrity(truncated)
    assert result["ok"] is False
    assert result["error"]


@pytest.mark.parametrize(
    ("fmt", "suffix"),
    [
        ("TIFF", ".tif"),
        ("PNG", ".png"),
    ],
)
def test_check_image_integrity_valid_formats(
    tmp_path: Path, fmt: str, suffix: str
) -> None:
    path = tmp_path / f"valid{suffix}"
    Image.new("RGB", (123, 77), (10, 20, 30)).save(path, format=fmt)
    result = check_image_integrity(path)
    assert result["ok"] is True
    assert result["format"] == fmt
    assert result["width"] == 123
    assert result["height"] == 77
    assert result["mode"] == "RGB"
    assert result["file_size_bytes"] > 0


def test_compute_sharpness_score_sharp_vs_blurred() -> None:
    sharp = _sharp_text_page()
    blurred = sharp.filter(ImageFilter.GaussianBlur(radius=6))

    sharp_score = compute_sharpness_score(sharp)
    blurred_score = compute_sharpness_score(blurred)

    assert sharp_score > 45.0
    assert blurred_score < 45.0
    assert sharp_score > blurred_score * 5


def test_compute_sharpness_score_tiny_image_returns_zero() -> None:
    tiny = Image.new("L", (2, 2), 0)
    assert compute_sharpness_score(tiny) == 0.0


def test_compute_dhash_and_hamming_distance_basic() -> None:
    assert hamming_distance(0b1010, 0b0011) == 2
    img = _noise_image(7)
    value = compute_dhash(img)
    assert isinstance(value, int)
    assert 0 <= value < (1 << 64)


def test_find_duplicate_frames_distinct_pages_have_no_duplicates(
    tmp_path: Path,
) -> None:
    frames: list[dict[str, Any]] = []
    for index in range(3):
        img = _noise_image(100 + index)
        path = tmp_path / f"distinct-{index}.png"
        img.save(path, format="PNG")
        raw = path.read_bytes()
        frames.append(
            {
                "page_id": f"p{index}",
                "sha256": _sha256_bytes(raw),
                "dhash": compute_dhash(img),
                "ok": True,
            }
        )

    assert find_duplicate_frames(frames, max_hamming=4) == []


def test_find_duplicate_frames_exact_duplicate_file(tmp_path: Path) -> None:
    first = tmp_path / "first.png"
    img = _noise_image(1)
    img.save(first, format="PNG")

    second = tmp_path / "second.png"
    second.write_bytes(first.read_bytes())

    sha = _sha256_bytes(first.read_bytes())
    dhash = compute_dhash(img)
    frames = [
        {"page_id": "p1", "sha256": sha, "dhash": dhash, "ok": True},
        {"page_id": "p2", "sha256": sha, "dhash": dhash, "ok": True},
    ]

    findings = find_duplicate_frames(frames, max_hamming=4)
    assert len(findings) == 1
    finding = findings[0]
    assert finding["kind"] == "exact_duplicate"
    assert finding["page_id"] == "p2"
    assert finding["reference_page_id"] == "p1"
    assert finding["hamming_distance"] == 0


def test_find_duplicate_frames_near_duplicate_reshoot() -> None:
    base = _noise_image(42, size=(160, 120))
    near = _brightness_variant(base)

    base_hash = compute_dhash(base)
    near_hash = compute_dhash(near)
    assert hamming_distance(base_hash, near_hash) <= 4

    frames = [
        {
            "page_id": "p1",
            "sha256": "a" * 64,
            "dhash": base_hash,
            "ok": True,
        },
        {
            "page_id": "p2",
            "sha256": "b" * 64,
            "dhash": near_hash,
            "ok": True,
        },
    ]

    findings = find_duplicate_frames(frames, max_hamming=4)
    assert len(findings) == 1
    finding = findings[0]
    assert finding["kind"] == "near_duplicate"
    assert finding["page_id"] == "p2"
    assert finding["reference_page_id"] == "p1"
    assert finding["hamming_distance"] <= 4


@pytest.mark.parametrize(
    ("token", "value", "side"),
    [
        ("12", 12, None),
        ("p. 12", 12, None),
        ("л. 12", 12, None),
        ("fol. 12r", 12, "r"),
        ("12v", 12, "v"),
        ("12 об.", 12, "v"),
        ("12об", 12, "v"),
    ],
)
def test_parse_folio_token_arabic(
    token: str, value: int, side: str | None
) -> None:
    parsed = parse_folio_token(token)
    assert parsed is not None
    assert parsed["value"] == value
    assert parsed["side"] == side
    assert parsed["system"] == "arabic"


@pytest.mark.parametrize(
    ("token", "value", "side"),
    [
        ("iv", 4, None),
        ("XII", 12, None),
        ("xiv r", 14, "r"),
        ("XIVv", 14, "v"),
    ],
)
def test_parse_folio_token_roman(
    token: str, value: int, side: str | None
) -> None:
    parsed = parse_folio_token(token)
    assert parsed is not None
    assert parsed["value"] == value
    assert parsed["side"] == side
    assert parsed["system"] == "roman"


@pytest.mark.parametrize(
    ("token", "value"),
    [
        ("\u0430\u0483", 1),
        ("\u0432", 2),
        ("\u0430\u0456\u0483", 11),
        ("\u0432\u0456\u0483", 12),
        ("\u0440\u043a\u0432", 122),
        ("\u0482\u0430", 1000),
    ],
)
def test_parse_folio_token_slavonic(token: str, value: int) -> None:
    parsed = parse_folio_token(token)
    assert parsed is not None
    assert parsed["value"] == value
    assert parsed["side"] is None
    assert parsed["system"] == "slavonic"


def test_parse_folio_token_quire_signature() -> None:
    parsed = parse_folio_token("B2")
    assert parsed is not None
    assert parsed["value"] is None
    assert parsed["side"] is None
    assert parsed["system"] == "signature"
    assert parsed["quire"] == "B"
    assert parsed["leaf"] == 2


def test_extract_page_folio_priority_order() -> None:
    header = _make_region("header", [("22", 30.0)])
    page_number = _make_region("page-number", [("11", 40.0)])
    page = _make_page([header, page_number])
    parsed = extract_page_folio(page)
    assert parsed is not None
    assert parsed["value"] == 11
    assert parsed["system"] == "arabic"


def test_extract_page_folio_header_before_footer() -> None:
    footer = _make_region("footer", [("33", 900.0)])
    header = _make_region("header", [("22", 30.0)])
    page = _make_page([footer, header])
    parsed = extract_page_folio(page)
    assert parsed is not None
    assert parsed["value"] == 22


def test_extract_page_folio_top_bottom_fallback() -> None:
    text = _make_region("text", [("99", 500.0), ("7", 50.0)])
    page = _make_page([text])
    parsed = extract_page_folio(page)
    assert parsed is not None
    assert parsed["value"] == 7

    bottom = _make_region("text", [("8", 900.0)])
    page = _make_page([bottom])
    parsed = extract_page_folio(page)
    assert parsed is not None
    assert parsed["value"] == 8


def test_detect_numbering_breaks_normal_and_gaps() -> None:
    normal = [
        ("p1", parse_folio_token("12r")),
        ("p2", parse_folio_token("12v")),
        ("p3", parse_folio_token("13r")),
    ]
    assert detect_numbering_breaks(normal) == []

    gap = [
        ("p1", parse_folio_token("10")),
        ("p2", parse_folio_token("13")),
    ]
    findings = detect_numbering_breaks(gap)
    assert len(findings) == 1
    assert findings[0]["kind"] == "folio_gap"
    assert findings[0]["missing_count"] == 2
    assert findings[0]["expected_next"] == 11
    assert findings[0]["actual"] == 13

    no_gap_with_unparsed = [
        ("p1", parse_folio_token("10")),
        ("p2", None),
        ("p3", parse_folio_token("12")),
    ]
    assert detect_numbering_breaks(no_gap_with_unparsed) == []


def test_detect_numbering_breaks_duplicate_backwards_and_side_skip() -> None:
    duplicate_side = detect_numbering_breaks(
        [
            ("p1", parse_folio_token("12r")),
            ("p2", parse_folio_token("12r")),
        ]
    )
    assert len(duplicate_side) == 1
    assert duplicate_side[0]["kind"] == "folio_duplicate"
    assert duplicate_side[0]["severity"] == "high"

    duplicate_plain = detect_numbering_breaks(
        [
            ("p1", parse_folio_token("12")),
            ("p2", parse_folio_token("12")),
        ]
    )
    assert len(duplicate_plain) == 1
    assert duplicate_plain[0]["kind"] == "folio_duplicate"

    backwards = detect_numbering_breaks(
        [
            ("p1", parse_folio_token("15")),
            ("p2", parse_folio_token("12")),
        ]
    )
    assert len(backwards) == 1
    assert backwards[0]["kind"] == "folio_backwards"
    assert backwards[0]["severity"] == "high"

    side_skip = detect_numbering_breaks(
        [
            ("p1", parse_folio_token("12r")),
            ("p2", parse_folio_token("13r")),
        ]
    )
    assert len(side_skip) == 1
    assert side_skip[0]["kind"] == "folio_side_skip"
    assert side_skip[0]["severity"] == "medium"


def test_field_gate_end_to_end_non_destructive(tmp_path: Path) -> None:
    p1_img = _sharp_text_page()
    p1_path = tmp_path / "p1.png"
    p1_img.save(p1_path, format="PNG")

    p2_path = tmp_path / "p2.png"
    p2_path.write_bytes(p1_path.read_bytes())

    p3_path = tmp_path / "p3.png"
    p1_img.filter(ImageFilter.GaussianBlur(radius=6)).save(p3_path, format="PNG")

    p4_path = tmp_path / "p4.tif"
    _noise_image(55, size=(320, 420)).save(p4_path, format="TIFF")

    project = TypolithProject.create_project(tmp_path / "project", name="test")
    for image_path in [p1_path, p2_path, p3_path, p4_path]:
        project.import_source(image_path)

    page_ids = [str(p) for p in project.manifest.pages]
    assert len(page_ids) == 4

    folio_map = {
        page_ids[0]: "10r",
        page_ids[1]: "10v",
        page_ids[2]: "11r",
        page_ids[3]: "15r",
    }
    for pid, folio_text in folio_map.items():
        page = project.get_page(pid).model_copy(deep=True)
        region = _make_region("page-number", [(folio_text, 60.0)])
        page = page.model_copy(update={"regions": [region]}, deep=True)
        project.save_page(page)

    corrupt_path = Path(project.page_image_path(page_ids[3]))
    corrupt_path.write_bytes(b"II*\x00" + b"\x00" * 8)

    before_snapshot = _snapshot_project_images(project)

    with TestClient(create_app(project.root)) as client:
        get_resp = client.get("/api/project/field-gate")
        assert get_resp.status_code == 200
        get_payload = _extract_scan_payload(get_resp.json())
        assert get_payload is not None
        assert get_payload["non_destructive"] is True

        scan_resp = client.post("/api/project/field-gate/scan", json={})
        assert scan_resp.status_code == 200
        data = _extract_scan_payload(scan_resp.json())
        assert data is not None
        assert data["non_destructive"] is True

    findings = data["findings"]
    summary = data["summary"]
    kinds = [finding.get("kind") for finding in findings]

    assert "exact_duplicate" in kinds
    assert "blurry_frame" in kinds
    assert "corrupt_image" in kinds
    assert "folio_gap" in kinds

    assert summary["total_findings"] == len(findings)
    assert summary["exact_duplicates"] == sum(
        1 for finding in findings if finding.get("kind") == "exact_duplicate"
    )
    assert summary["near_duplicates"] == sum(
        1 for finding in findings if finding.get("kind") == "near_duplicate"
    )
    assert summary["numbering_breaks"] == sum(
        1
        for finding in findings
        if str(finding.get("kind", "")).startswith("folio_")
    )
    assert summary["corrupt_pages"] >= 1
    assert summary["blurry_pages"] >= 1

    after_snapshot = _snapshot_project_images(project)
    assert after_snapshot == before_snapshot


def test_field_gate_missing_page_id_returns_404(tmp_path: Path) -> None:
    image_path = tmp_path / "one.png"
    _sharp_text_page(320, 420).save(image_path, format="PNG")

    project = TypolithProject.create_project(tmp_path / "project", name="test")
    project.import_source(image_path)

    with TestClient(create_app(project.root)) as client:
        attempts = [
            client.post(
                "/api/project/field-gate/scan",
                json={"page_id": "missing-page-id"},
            ),
            client.post(
                "/api/project/field-gate/scan",
                params={"page_id": "missing-page-id"},
                json={},
            ),
            client.get(
                "/api/project/field-gate",
                params={"page_id": "missing-page-id"},
            ),
        ]

    assert any(resp.status_code == 404 for resp in attempts)
