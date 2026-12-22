"""Tests for the hard-example active-learning exporter."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import pytest
from PIL import Image

from typolith.train.hard_examples import export_hard_examples, load_readings_from_files


def _write_manifest(path: Path, candidates: list[dict]) -> Path:
    path.write_text(json.dumps({"candidates": candidates}, ensure_ascii=False), encoding="utf-8")
    return path


def _make_page(path: Path, size: tuple[int, int]) -> Path:
    img = Image.new("RGB", size, (255, 255, 255))
    img.save(path, format="PNG")
    return path


def test_load_readings_from_files_merges_and_overrides(tmp_path: Path) -> None:
    f1 = tmp_path / "worker_1.json"
    f2 = tmp_path / "worker_2.json"
    f1.write_text(
        json.dumps({" S0001 ": "  ДИМИТРІЯ, ", "S0002": "__SKIP__"}, ensure_ascii=False),
        encoding="utf-8",
    )
    f2.write_text(
        json.dumps({"S0001": "И\u0306", "S0003": "текст"}, ensure_ascii=False),
        encoding="utf-8",
    )
    merged = load_readings_from_files([f1, f2])
    assert merged["S0001"] == unicodedata.normalize("NFC", "И\u0306")
    assert merged["S0002"] == "__SKIP__"
    assert merged["S0003"] == "текст"


def _build_four_page_fixture(tmp_path: Path) -> tuple[Path, dict[str, str], dict]:
    pages_dir = tmp_path / "pages"
    pages_dir.mkdir()
    # Actual images are half the declared page size to exercise bbox scaling.
    page_specs = [
        ("slug-a", 1),
        ("slug-a", 2),
        ("slug-b", 1),
        ("slug-b", 2),
    ]
    for slug, page_num in page_specs:
        _make_page(pages_dir / f"{slug}_{page_num}.png", (500, 800))

    candidates = []
    readings: dict[str, str] = {}
    idx = 0
    for slug, page_num in page_specs:
        for line_no in range(2):
            idx += 1
            cid = f"S{idx:04d}"
            candidates.append(
                {
                    "id": cid,
                    "slug": slug,
                    "page_num": page_num,
                    "page_width": 1000,
                    "page_height": 1600,
                    "line_id": f"p{page_num:04d}_l{line_no:03d}",
                    "bbox": [100, 200, 900, 300],
                    "conf": 0.5,
                    "stage1_text": "x",
                    "stage3_text": "y",
                }
            )
            readings[cid] = f"строка {idx}"

    # Noise, skip, missing reading, empty reading.
    candidates.append(
        {
            "id": "S9001",
            "slug": "slug-a",
            "page_num": 1,
            "page_width": 1000,
            "page_height": 1600,
            "line_id": "p0001_l900",
            "bbox": [100, 200, 900, 300],
        }
    )
    readings["S9001"] = "__NOISE__"
    candidates.append(
        {
            "id": "S9002",
            "slug": "slug-a",
            "page_num": 1,
            "page_width": 1000,
            "page_height": 1600,
            "line_id": "p0001_l901",
            "bbox": [100, 200, 900, 300],
        }
    )
    readings["S9002"] = "__SKIP__"
    candidates.append(
        {
            "id": "S9003",
            "slug": "slug-a",
            "page_num": 1,
            "page_width": 1000,
            "page_height": 1600,
            "line_id": "p0001_l902",
            "bbox": [100, 200, 900, 300],
        }
    )
    candidates.append(
        {
            "id": "S9004",
            "slug": "slug-a",
            "page_num": 1,
            "page_width": 1000,
            "page_height": 1600,
            "line_id": "p0001_l903",
            "bbox": [100, 200, 900, 300],
        }
    )
    readings["S9004"] = "   "

    # Duplicate of the first candidate's (slug, page_num, line_id).
    candidates.append(
        {
            "id": "S9005",
            "slug": "slug-a",
            "page_num": 1,
            "page_width": 1000,
            "page_height": 1600,
            "line_id": "p0001_l000",
            "bbox": [100, 200, 900, 300],
        }
    )
    readings["S9005"] = "дубликат"

    manifest_path = _write_manifest(tmp_path / "manifest.json", candidates)

    def resolver(slug: str, page_num: int) -> Path:
        return pages_dir / f"{slug}_{page_num}.png"

    return manifest_path, readings, {"resolver": resolver}


def test_export_hard_examples_filters_dedups_scales_and_splits(tmp_path: Path) -> None:
    manifest_path, readings, extra = _build_four_page_fixture(tmp_path)
    out_dir = tmp_path / "out"

    manifest = export_hard_examples(
        manifest_path, readings, extra["resolver"], out_dir, val_ratio=0.25, seed=7
    )

    assert manifest["skipped_noise"] == 1
    assert manifest["skipped_skip"] == 1
    assert manifest["skipped_missing_reading"] == 2
    assert manifest["skipped_duplicate"] == 1
    assert manifest["total_lines"] == 8
    assert manifest["train_lines"] + manifest["val_lines"] == 8
    assert manifest["page_overlap_count"] == 0
    assert set(manifest["train_pages"]).isdisjoint(set(manifest["val_pages"]))
    assert manifest["val_pages"]

    # bbox [100,200,900,300] on 1000x1600 scaled to 500x800 -> [50,100,450,150]
    # with pad (10, 6) -> crop 420 x 62
    png = out_dir / "lines" / "S0001.png"
    assert png.exists()
    with Image.open(png) as img:
        assert img.size == (420, 62)
        assert img.mode == "RGB"

    gt = (out_dir / "lines" / "S0001.gt.txt").read_text(encoding="utf-8")
    assert gt == "строка 1\n"
    assert unicodedata.is_normalized("NFC", gt)

    train_list = (out_dir / "train_list.txt").read_text(encoding="utf-8").splitlines()
    val_list = (out_dir / "val_list.txt").read_text(encoding="utf-8").splitlines()
    assert len(train_list) + len(val_list) == 8
    assert all(p.startswith("lines/") and p.endswith(".png") for p in train_list + val_list)

    saved = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert saved["split_policy"] == "page-disjoint"
    assert saved["page_overlap_count"] == 0
    assert saved["unique_chars"] > 0
    assert sum(saved["by_slug"].values()) == 8

    # Determinism for the same seed.
    out_dir2 = tmp_path / "out2"
    manifest2 = export_hard_examples(
        manifest_path, readings, extra["resolver"], out_dir2, val_ratio=0.25, seed=7
    )
    assert manifest2["train_pages"] == manifest["train_pages"]
    assert manifest2["val_pages"] == manifest["val_pages"]
    assert (out_dir2 / "train_list.txt").read_text(encoding="utf-8") == (
        out_dir / "train_list.txt"
    ).read_text(encoding="utf-8")


def test_export_hard_examples_skips_missing_image_and_small_crop(tmp_path: Path) -> None:
    pages_dir = tmp_path / "pages"
    pages_dir.mkdir()
    _make_page(pages_dir / "slug-a_1.png", (500, 800))

    candidates = [
        {
            "id": "S0001",
            "slug": "slug-a",
            "page_num": 1,
            "page_width": 500,
            "page_height": 800,
            "line_id": "p0001_l000",
            "bbox": [10, 10, 200, 60],
        },
        {
            "id": "S0002",
            "slug": "slug-a",
            "page_num": 1,
            "page_width": 500,
            "page_height": 800,
            "line_id": "p0001_l001",
            "bbox": [10, 10, 12, 12],
        },
        {
            "id": "S0003",
            "slug": "slug-missing",
            "page_num": 1,
            "page_width": 500,
            "page_height": 800,
            "line_id": "p0001_l000",
            "bbox": [10, 10, 200, 60],
        },
    ]
    manifest_path = _write_manifest(tmp_path / "manifest.json", candidates)
    readings = {"S0001": "текст", "S0002": "мелко", "S0003": "нет картинки"}

    def resolver(slug: str, page_num: int) -> Path:
        return pages_dir / f"{slug}_{page_num}.png"

    manifest = export_hard_examples(
        manifest_path, readings, resolver, tmp_path / "out", pad_x=0, pad_y=0, min_width=20, min_height=20
    )
    assert manifest["skipped_small"] == 1
    assert manifest["skipped_missing_image"] == 1
    assert manifest["total_lines"] == 1
    assert manifest["warning"] == "single_page_no_val"


def test_export_hard_examples_single_page_warning(tmp_path: Path) -> None:
    pages_dir = tmp_path / "pages"
    pages_dir.mkdir()
    _make_page(pages_dir / "slug-a_1.png", (500, 800))
    candidates = [
        {
            "id": "S0001",
            "slug": "slug-a",
            "page_num": 1,
            "page_width": 500,
            "page_height": 800,
            "line_id": "p0001_l000",
            "bbox": [10, 10, 200, 60],
        }
    ]
    manifest_path = _write_manifest(tmp_path / "manifest.json", candidates)

    def resolver(slug: str, page_num: int) -> Path:
        return pages_dir / f"{slug}_{page_num}.png"

    manifest = export_hard_examples(
        manifest_path, {"S0001": "текст"}, resolver, tmp_path / "out"
    )
    assert manifest["warning"] == "single_page_no_val"
    assert manifest["val_pages"] == []
    assert manifest["train_lines"] == 1
    assert manifest["val_lines"] == 0


def test_export_hard_examples_invalid_val_ratio(tmp_path: Path) -> None:
    manifest_path = _write_manifest(tmp_path / "manifest.json", [])
    with pytest.raises(ValueError):
        export_hard_examples(manifest_path, {}, lambda s, p: None, tmp_path / "out", val_ratio=0.0)
    with pytest.raises(ValueError):
        export_hard_examples(manifest_path, {}, lambda s, p: None, tmp_path / "out", val_ratio=0.9)
