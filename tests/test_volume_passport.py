"""Tests for unified volume quality passport and CLI integration."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

from typolith.cli import main as cli_main
from typolith.ir.models import ColorSpan, TextLine, TextRegion
from typolith.proofread.volume_passport import (
    build_volume_passport,
    format_volume_passport_markdown,
)
from typolith.storage.project import TypolithProject


def _build_project(tmp_path: Path) -> TypolithProject:
    proj = TypolithProject.create_project(
        tmp_path / "passport_demo",
        name="Passport Demo",
        script_profile="cu-synodal",
    )
    pages_spec = [
        (
            "green",
            [
                ("Ипат. Слово первое бѣлое", 0.99, "verified"),
                ("Пс. Псаломъ второй бѣлый", 0.99, "verified"),
                ("Ипат. Слово второе вмѣстѣ", 0.99, "verified"),
            ],
        ),
        (
            "yellow",
            [
                ("Ипат. Слово третье бѣлое", 0.99, "verified"),
                ("Пс. Псаломъ третій", 0.99, "verified"),
                ("Ипат. Слово четвёртое", 0.99, "verified"),
                ("Пс. Чтеніе четвёртое", 0.99, "verified"),
                ("Ипат. Слово четвертое б", 0.99, "verified"),
                ("Пс. Чтеніе четвертое б", 0.99, "verified"),
                ("Ипат. Слово четвертое в", 0.99, "verified"),
                ("Пс. Поврежденное мѣсто", 0.82, "low_conf"),
            ],
        ),
        (
            "red",
            [
                ("Ипат. Темное мѣсто первое", 0.45, "disagree"),
                ("Пс. Темное мѣсто второе", 0.48, "low_conf"),
                ("Ипат. Спорная строка", 0.42, "disagree"),
                ("Пс. Ипорченый текстъ", 0.50, "low_conf"),
            ],
        ),
        (
            "yellow2",
            [
                ("Ипат. Слово пятое бѣлое", 0.99, "verified"),
                ("Пс. Псаломъ пятый", 0.99, "verified"),
                ("Ипат. Слово шестое", 0.99, "verified"),
                ("Пс. Чтеніе шестое", 0.99, "verified"),
                ("Ипат. Слово шестое б", 0.99, "verified"),
                ("Пс. Чтеніе шестое б", 0.99, "verified"),
                ("Ипат. Слово шестое в", 0.99, "verified"),
                ("Пс. Сомнительное чтеніе", 0.84, "low_conf"),
            ],
        ),
    ]
    for idx, (_tag, specs) in enumerate(pages_spec, start=1):
        img_p = tmp_path / f"p{idx}.png"
        Image.new("RGB", (600, 300), (255, 255, 255)).save(img_p)
        proj.import_source(img_p)
        pid = f"p{idx:04d}"
        pg = proj.get_page(pid)
        lines: list[TextLine] = []
        for row, (txt, conf, status) in enumerate(specs):
            head_len = txt.index(".") + 1 if "." in txt else 4
            lines.append(
                TextLine(
                    id=f"{pid}_l{row + 1}",
                    reading_order=row,
                    baseline=[(20, 40 + row * 40), (520, 40 + row * 40)],
                    polygon=[
                        (20, 20 + row * 40),
                        (520, 20 + row * 40),
                        (520, 50 + row * 40),
                        (20, 50 + row * 40),
                    ],
                    text=txt,
                    conf=conf,
                    status=status,  # type: ignore[arg-type]
                    styles=[ColorSpan(offset=0, length=head_len, color="#000000", kind="bold")],
                )
            )
        pg.regions = [
            TextRegion(
                id=f"{pid}_r1",
                reading_order=0,
                region_type="paragraph",
                polygon=[(10, 10), (590, 10), (590, 290), (10, 290)],
                lines=lines,
            )
        ]
        proj.save_page(pg)
    return proj


def test_volume_passport_imports_without_api_side_effects() -> None:
    code = (
        "import sys; import typolith.proofread.volume_passport; "
        "bad = [m for m in sys.modules "
        "if m == 'typolith.api' or m.startswith('typolith.api.')]; "
        "raise SystemExit(1 if bad else 0)"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True)
    assert result.returncode == 0, result.stderr.decode()


def test_build_volume_passport_and_markdown(tmp_path: Path) -> None:
    proj = _build_project(tmp_path)
    passport = build_volume_passport(
        proj,
        include_dict_autopilot=True,
        include_volume_lexicon=True,
        max_problem_pages=2,
    )
    assert passport["passport_version"] == "1.0"
    summary = passport["summary"]
    assert summary["total_pages"] == 4
    assert summary["green_pages"] == 1
    assert summary["yellow_pages"] == 2
    assert summary["red_pages"] == 1
    assert passport["dictionary_autopilot"] is not None
    assert passport["volume_lexicon"] is not None
    assert passport["volume_lexicon"]["total_abbreviations"] >= 2

    shown = passport["priority_review_pages"]
    assert len(shown) == 2
    assert passport["shown_problem_pages"] == 2
    assert passport["total_problem_pages"] == 3
    assert passport["truncated_problem_pages"] == 1
    assert shown[0]["page_id"] == "p0003"
    assert shown[0]["zone"] == "red"

    markdown = format_volume_passport_markdown(passport)
    assert "# Volume Quality Passport: Passport Demo" in markdown
    assert "## Dictionary Autopilot" in markdown
    assert "## Adaptive Volume Lexicon" in markdown
    assert "Ипат." in markdown
    assert "## Priority Review Pages" in markdown
    assert "## Worst Lines Sample" in markdown
    assert "Truncated" in markdown


def test_cli_volume_lexicon_passport_and_batch(tmp_path: Path, capsys) -> None:
    proj = _build_project(tmp_path)
    lex_out = tmp_path / "lexicon.json"
    rc_lex = cli_main(
        [
            "volume-lexicon",
            str(proj.root),
            "--min-pages",
            "3",
            "--min-count",
            "3",
            "--rescore",
            "--out-json",
            str(lex_out),
        ]
    )
    assert rc_lex == 0
    lex_payload = json.loads(lex_out.read_text(encoding="utf-8"))
    assert "lexicon" in lex_payload and "rescore" in lex_payload
    capsys.readouterr()

    pass_json = tmp_path / "passport_cli.json"
    pass_md = tmp_path / "passport_cli.md"
    rc_pass = cli_main(
        [
            "passport",
            str(proj.root),
            "--dict-autopilot",
            "--volume-lexicon",
            "--md",
            "--out-json",
            str(pass_json),
            "--out-md",
            str(pass_md),
        ]
    )
    assert rc_pass == 0
    md_stdout = capsys.readouterr().out
    assert "# Volume Quality Passport: Passport Demo" in md_stdout
    assert pass_json.is_file() and pass_md.is_file()
    assert json.loads(pass_json.read_text(encoding="utf-8"))["summary"]["red_pages"] == 1

    batch_pass_json = tmp_path / "batch_passport.json"
    batch_pass_md = tmp_path / "batch_passport.md"
    batch_sum_json = tmp_path / "batch_summary.json"
    rc_batch = cli_main(
        [
            "batch",
            str(proj.root),
            "--steps",
            "segment_only",
            "--scope",
            "range",
            "--range",
            "1",
            "--volume-lexicon",
            "--dict-autopilot",
            "--passport-json",
            str(batch_pass_json),
            "--passport-md",
            str(batch_pass_md),
            "--summary-json",
            str(batch_sum_json),
            "--quiet",
        ]
    )
    assert rc_batch == 0
    assert batch_pass_json.is_file() and batch_pass_md.is_file()
    sum_payload = json.loads(batch_sum_json.read_text(encoding="utf-8"))
    assert sum_payload["passport_summary"]["total_pages"] == 4
    assert sum_payload["passport_json"] == str(batch_pass_json)
    assert sum_payload["passport_md"] == str(batch_pass_md)
