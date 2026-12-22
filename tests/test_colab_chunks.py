import copy
import gzip
import io
import json
import tarfile

from PIL import Image, ImageDraw

from typolith.proofread.colab_chunks import (
    load_colab_chunks,
    merge_chunk_sheet_edits,
    render_chunk_contact_sheets,
    select_uncertain_chunk_lines,
)


def _add_bytes(tar, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def _fill_text_region(draw, box, text, fill=(15, 15, 15)):
    x0, y0, x1, y1 = box
    for dy in range(int(y0) + 2, int(y1) - 4, 12):
        draw.text((int(x0) + 2, dy), text, fill=fill)


def _make_page_image(width=1000, height=1600):
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    _fill_text_region(draw, (200, 200, 450, 240), "Привет мир")
    _fill_text_region(draw, (200, 300, 450, 340), "Слово A слово")
    # Blue library stamp occupying the scaled bbox of line p0007_l006.
    draw.rectangle([100, 100, 250, 150], fill=(20, 40, 200))
    draw.text((106, 118), "БИБЛИОТЕКА", fill=(245, 245, 252))
    return img


def test_load_colab_chunks_sorts_and_dedups(tmp_path):
    path = tmp_path / "chunks.tar.gz"

    page2 = {
        "page_id": "p0002",
        "page_num": 2,
        "width": 2000,
        "height": 3200,
        "lines": [{"id": "p0002_l001", "text": "second"}],
    }
    page1_old = {
        "page_id": "p0001",
        "page_num": 1,
        "width": 2000,
        "height": 3200,
        "lines": [{"id": "old"}],
    }
    page1_new = {
        "page_id": "p0001",
        "page_num": 1,
        "width": 2000,
        "height": 3200,
        "lines": [{"id": "new"}],
    }

    chunk_high = "\n".join(
        json.dumps(p) for p in (page2, page1_old)
    ) + "\n"
    chunk_low = json.dumps(page1_new) + "\n"

    with tarfile.open(path, "w:gz") as tar:
        _add_bytes(
            tar,
            "chunks/chunk_0001.jsonl.gz",
            gzip.compress(chunk_high.encode("utf-8")),
        )
        _add_bytes(
            tar,
            "chunks/chunk_0000.jsonl.gz",
            gzip.compress(chunk_low.encode("utf-8")),
        )

    pages = load_colab_chunks(path)
    assert [p["page_num"] for p in pages] == [1, 2]
    assert pages[0]["lines"][0]["id"] == "new"
    assert pages[1]["lines"][0]["id"] == "p0002_l001"


def test_select_uncertain_chunk_lines_filters_and_drops_stamp():
    page = {
        "page_id": "p0007",
        "page_num": 7,
        "width": 2000,
        "height": 3200,
        "lines": [
            {
                "id": "p0007_l001",
                "col": "R",
                "region_type": "paragraph",
                "bbox": [400, 400, 900, 480],
                "text": "Привет мир",
                "conf": 0.40,
            },
            {
                "id": "p0007_l002",
                "col": "R",
                "region_type": "paragraph",
                "bbox": [400, 500, 900, 580],
                "text": "Уверенная строка",
                "conf": 0.95,
            },
            {
                "id": "p0007_l003",
                "col": "R",
                "region_type": "page-number",
                "bbox": [900, 3000, 1000, 3100],
                "text": "12",
                "conf": 0.20,
            },
            {
                "id": "p0007_l004",
                "col": "R",
                "region_type": "paragraph",
                "bbox": [400, 600, 900, 680],
                "text": "Слово A слово",
                "conf": 0.92,
            },
            {
                "id": "p0007_l005",
                "col": "R",
                "region_type": "paragraph",
                "bbox": [400, 700, 900, 780],
                "text": "Уже правлено",
                "conf": 0.30,
            },
            {
                "id": "p0007_l006",
                "col": "L",
                "region_type": "header",
                "bbox": [200, 200, 500, 300],
                "text": "БИБЛИОТЕКА",
                "conf": 0.12,
            },
        ],
    }
    edits = {"book": {"7": {"p0007_l005": "Уже правлено!"}}}

    candidates, noise_records = select_uncertain_chunk_lines(
        [page],
        slug="book",
        max_conf=0.80,
        edits=edits,
        page_image_resolver=lambda slug, page_num: _make_page_image(),
    )

    candidate_ids = [c["line_id"] for c in candidates]
    assert candidate_ids == ["p0007_l001", "p0007_l004"]
    assert [c["id"] for c in candidates] == ["S0001", "S0002"]
    assert "low_conf" in candidates[0]["reasons"]
    assert "latin_in_cyrillic" in candidates[1]["reasons"]

    assert [r["line_id"] for r in noise_records] == ["p0007_l006"]
    assert "p0007_l006" not in candidate_ids


def test_render_chunk_contact_sheets(tmp_path):
    img = Image.new("RGB", (1000, 1600), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([100, 150, 700, 250], fill=(20, 20, 20))
    draw.rectangle([100, 300, 700, 350], fill=(30, 30, 30))

    candidates = [
        {
            "id": "S0001",
            "slug": "book",
            "page_num": 7,
            "page_width": 2000,
            "page_height": 3200,
            "line_id": "p0007_l001",
            "region_type": "paragraph",
            "bbox": [200, 300, 1400, 500],
            "conf": 0.52,
            "text": "Пример",
            "reasons": ["low_conf"],
        },
        {
            "id": "S0002",
            "slug": "book",
            "page_num": 7,
            "page_width": 2000,
            "page_height": 3200,
            "line_id": "p0007_l002",
            "region_type": "paragraph",
            "bbox": [200, 600, 1400, 700],
            "conf": 0.40,
            "text": "Второй",
            "reasons": ["low_conf"],
        },
    ]
    snapshot = copy.deepcopy(candidates)

    sheet_paths, manifest_path = render_chunk_contact_sheets(
        candidates,
        lambda slug, page_num: img,
        tmp_path / "sheets",
        max_per_sheet=18,
        max_width=1400,
    )

    assert len(sheet_paths) == 1
    assert sheet_paths[0].exists()
    assert sheet_paths[0].name == "sheet_001.png"
    assert manifest_path.exists()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["summary"]["total"] == 2
    assert manifest["summary"]["sheets"] == 1
    assert manifest["summary"]["crop_ok"] == 2
    assert manifest["summary"]["crop_missing"] == 0
    for entry in manifest["candidates"]:
        assert entry["crop_ok"] is True
        assert entry["sheet"] == str(sheet_paths[0])

    assert candidates == snapshot


def test_merge_chunk_sheet_edits():
    def cand(cid, line_id, text):
        return {
            "id": cid,
            "slug": "book",
            "page_num": 7,
            "line_id": line_id,
            "text": text,
        }

    candidates = [
        cand("S0001", "p0007_l001", "Привет мир"),
        cand("S0002", "p0007_l002", "шум"),
        cand("S0003", "p0007_l003", "строка"),
        cand("S0004", "p0007_l004", "то же"),
        cand("S0005", "p0007_l005", "коротко"),
        cand("S0006", "p0007_l006", "вѣрѣ"),
        cand("S0007", "p0007_l007", "домъ городъ столъ"),
        cand("S0008", "p0007_l008", "без чтения"),
    ]
    readings = {
        "S0001": "Привет, мир!",
        "S0002": "__NOISE__",
        "S0003": "__SKIP__",
        "S0004": "то же",
        "S0005": "очень длинное добавление текста тут",
        "S0006": "вере",
        "S0007": "дом город стол",
    }
    base_edits = {"book": {"1": {"p0001_l000": "существующая"}}}

    merged, stats = merge_chunk_sheet_edits(
        candidates, readings, base_edits=base_edits
    )

    assert merged["book"]["1"]["p0001_l000"] == "существующая"
    assert merged["book"]["7"]["p0007_l001"] == "Привет, мир!"
    assert merged["book"]["7"]["p0007_l002"] is None
    assert "p0007_l003" not in merged["book"]["7"]
    assert "p0007_l004" not in merged["book"]["7"]
    assert "p0007_l005" not in merged["book"]["7"]
    assert "p0007_l006" not in merged["book"]["7"]
    assert "p0007_l007" not in merged["book"]["7"]
    assert "p0007_l008" not in merged["book"]["7"]

    assert stats == {
        "applied": 1,
        "noise": 1,
        "skipped": 1,
        "unchanged": 1,
        "missing": 1,
        "rejected_len_ratio": 1,
        "rejected_prereform": 2,
    }
