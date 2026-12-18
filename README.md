# Typolith

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)
[![Models: CC BY-NC-SA 4.0](https://img.shields.io/badge/Models-CC%20BY--NC--SA%204.0-teal.svg)](MODELS_LICENSE.md)
[![Python 3.11–3.13](https://img.shields.io/badge/Python-3.11%E2%80%933.13-3776AB.svg)](pyproject.toml)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Typolith-FFD21E.svg)](https://huggingface.co/Typolith)
[![GitHub Release](https://img.shields.io/github/v/release/typolith/typolith?label=Download)](https://github.com/typolith/typolith/releases/latest)

Compact open-source (`AGPL-3.0`) local OCR/HTR studio and batch pipeline for historical, Early Cyrillic (XV–XVIII c.), Church Slavonic, Old Belarusian, pre-1918 Cyrillic, English liturgical, and polytonic Greek books and dictionaries. Built for 100% local and portable archival workflows — no Docker, PostgreSQL, or cloud lock-in required.

## Studio Preview

![Typolith Studio Editor — HSBM dictionary line segmentation, crop preview, and transcription](docs/assets/studio-editor.png)
*3-pane Studio Editor with baseline/polygon overlays, inline formatting (`Typolith-Style v2`), and line-crop verification on a 1982 HSBM archival dictionary scan.*

![Typolith Side-by-Side Comparison — Original scan vs. Reprint PDF 1:1](docs/assets/studio-reading.png)
*Side-by-side proofing comparing the archival page image against the synchronized `Reprint PDF 1:1` facsimile with preserved bold headwords and italics.*

![Typolith Recognition Model Showcase — Local catalog and Kraken to ONNX import](docs/assets/studio-models.png)
*Built-in Recognition Model Showcase with one-click catalog downloads and direct Kraken checkpoint (`.mlmodel` / `.safetensors`) to fast ONNX conversion.*

## Bundled Local Models & Pre-Trained Weights

Core layout, style, and scan-restoration models ship directly inside the Python package and run locally via `ONNX Runtime`, while pre-trained OCR weights install in one click from the built-in Model Catalog:

| Model | Size | Delivery | Role & Measured Characteristics |
|---|---|---|---|
| **Typolith-Layout v3** | `11.7 MB` ONNX | Bundled (`MobileNetV3-Large FPN`) | Baseline, body/start/end channels, adaptive `roof_up`/`desc_down` geometry, and 12 semantic region classes (`paragraph`, `heading`, `header`, `page-number`, `marginalia`, `footnote`, `drop-capital`, `ornament`, `table`, `separator`, `rubric`, `page_frame`). Fallback: `Typolith-Layout v2` (`5.2 MB`). |
| **Typolith-Style v2** | `2.3 MB` ONNX | Bundled | Line-level formatting (`bold`, `italic`, `spaced`, `rubric`, `superscript`) and inline script routing (`cu`, `ru`, `el`, `la`) with `99.5%` script accuracy on real lines (`99.2%` macro span F1 on validation). |
| **Typolith-Restore v2** | `3.0 MB` ONNX | Bundled (opt-in, `NAFNet-Lite`) | Scan restoration for bleed-through, shadows, and creases while preserving cinnabar rubrication (`39.1 dB` clean-identity PSNR). |
| **[`HSBM v3`](https://huggingface.co/Typolith/hsbm)** | `36.25 MB` `.typolith-pack` | 1-click download (`Typolith/hsbm`) | Historical Belarusian & archival dictionaries (`belarusian-hist`): **`0.47% CER`** overall (`0.42%` letters), **`83.9%`** exact lines, word-level uncertainty highlighting & inline styles; `~2.38 s/page` on CPU. |
| **[`Church Slavonic Synodal`](https://huggingface.co/Typolith/cu-synodal)** | `38.55 MB` `.typolith-pack` | 1-click download (`Typolith/cu-synodal`) | Synodal & modern Church Slavonic prints (`cu-synodal`): **`0.52% CER`** overall (`0.47%` letters), **`88.9%`** exact lines, word-level uncertainty highlighting & inline styles; `~1.47 s/page` on CPU. |
| **[`Early-Print Cyrillic v2`](https://huggingface.co/Typolith/early-cyrillic)** | `40.55 MB` `.typolith-pack` | 1-click download (`Typolith/early-cyrillic`) | Early Cyrillic prints (XV–XVIII c., Moscow, West Ruthenian, Old Believer, South Slavic & cinnabar, `80 px` NFD): **`2.48%` letters CER** (`1.85%` folded, `7.96%` full NFD) across 16 unseen editions (`0.71%` Old Believer, `1.19%` Moscow); `~23–87 ms/line` on CPU. |
| **[`English Liturgical`](https://huggingface.co/Typolith/en-liturgical)** | `38.57 MB` `.typolith-pack` | 1-click download (`Typolith/en-liturgical`) | English Orthodox liturgical editions & Typikon (`en-liturgical`): **`1.52% CER`** overall (`0.90%` letters; `0.00–0.61%` on prose books), **`100%`** Typikon symbols `U+1F540–U+1F545`; `~117–177 ms/line` on CPU. |

See [Benchmarks & Evaluation](docs/BENCHMARKS.md) for per-book blind breakdowns, stock Tesseract 5.5.3 comparisons on identical line crops, `Layout v3`/`Style v2`/`Restore v2` evaluations, and Apple Silicon CoreML speedups.

## Core Capabilities

- **100% local & portable storage:** Projects live in plain self-contained folders (`project.typolith.json` + `pages/*.png` + canonical `page/*.xml` in `PAGE XML 2019-07-15`) backed by a rebuildable `SQLite WAL + FTS5` cache (`project.typolith.db`). Supports portable `.typolith-pack` bundles (`typolith pack`) and `quire-split` / `quire-merge` packages for collaborative editing across quires.
- **Historical typography & adaptive layout:** Pitch-adaptive `auto_raise_top` polygon ceilings prevent neighboring lines from overlapping on dense 300 dpi columns while preserving stacked titlos and superscripts. Includes automatic spread splitting, safe 2D B-spline dewarping, non-destructive `.enhanced/` scan cleanup with independent missed-text completeness auditing, 3-way scan inspection (original / restored / clean view), inline cinnabar rubrication (`ColorSpan`), script profiles (`cu-synodal`, `pre-1918`, `belarusian-hist`, `polytonic`, `en-liturgical`), and calibrated domain profiles (including Pre-Nikon Church Slavonic and HSBM dictionaries).
- **Proofreading, QA & scholarly apparatus:** Combines local optical CTC recognition (`ONNX Runtime` / Kraken, plus in-app Kraken `.mlmodel` / `.safetensors` → fast ONNX conversion) and unified `.typolith-pack` 12-in-1 ONNX cascades (`typolith pack contract`) with selective OpenAI-compatible VLM verification or imported second-model TSV hypotheses (`typolith import-hypotheses`), Active Review line prioritization, analytical per-book adaptation, word-cluster batch typo fixing, book-wide quality audits and QA diagnostics (Latin-in-Cyrillic homoglyphs, dangling combining marks, empty/stub lines), dictionary headword alphabetical checking, marginalia/footnote linking, multi-witness textual collation (`HTML` and `TEI` critical apparatus), and book style grammar rules.
- **Hardware device control & auditable Processing Log:** Select `--device auto|cuda|mps|cpu` (or `TYPOLITH_DEVICE`) across CLI, Studio settings, ONNX Runtime providers, and external Kraken `.safetensors` runs (`-d <device>` with automatic CPU fallback). Every segmentation, recognition, and scan-enhancement step is recorded in `<project>/processing_log.jsonl` (`typolith history` and the Studio Processing Log modal) with model, active hardware device, runtime, and line count.
- **Pluggable layout backends & standalone inference:** Drop additional ONNX layout models (`--layout-model`), switch to an external `Eynollah` PAGE-XML layout pipeline (`--backend eynollah`), or import Transkribus/Eynollah `PAGE XML` directly. Export single components (`typolith extract-model`) or run models independently outside Typolith with `examples/standalone_ocr.py` (`onnxruntime` + `numpy` + `pillow` only).
- **Training readiness at a glance:** Built-in `page-disjoint` train/validation bundle export (`typolith-train-bundle.zip`) with per-character alphabet coverage diagnostics flagging rare (`< 10`) and missing profile glyphs prior to fine-tuning.
- **14 Archival, Publishing & Lexicographic Exports:** Two-layer `Searchable PDF` (`/ActualText` + subsetted Unicode fonts), `Reprint PDF 1:1`, `EPUB 3.3`, `Offline HTML Reader`, `DOCX`, `Markdown`, `ALTO 4.4`, `TEI P5 XML`, `TEI Lex-0 XML`, `Dictionary JSON`, `Dictionary SQLite`, `Dual-Layer Text`, `PAGE XML 2019-07-15`, and `Train Bundle ZIP`. Accepts `PNG`/`JPG`/`TIFF`, `PDF`, `DjVu`, and Transkribus/Kraken `PAGE XML 2013/2019` ZIP imports.

## Download & Quick Start (`v0.4.12`)

### Desktop App (macOS & Windows — Recommended)

Download ready-to-run offline installers from [GitHub Releases](https://github.com/typolith/typolith/releases/latest):

- **macOS (Apple Silicon):** `Typolith-*-macos-arm64.dmg` — open the disk image, drag **Typolith** into **Applications**, and double-click to launch.
- **Windows (64-bit):** `Typolith-*-win64-setup.exe` (standard installer with Start Menu & optional desktop shortcut) or `Typolith-*-win64-portable.zip` (portable folder, no installation needed).

No Python, Git, or terminal setup is required. Launching **Typolith** starts the local studio in your browser, recognition model packs (`HSBM`, `Church Slavonic Synodal`, `Early-Print Cyrillic`, `English Liturgical`) install in one click inside the app, and future app updates can be downloaded from the built-in update dialog (`v0.4.12` in the top bar or Settings) with automatic SHA-256 verification.

> **First-launch note (unsigned open-source build):**
> - **macOS:** Right-click **Typolith.app** -> **Open** on first run (or allow it in **System Settings -> Privacy & Security**).
> - **Windows:** If SmartScreen displays a warning, click **More info -> Run anyway**.

### From Source (Python 3.11–3.13)

Requires Python `3.11–3.13` (for prebuilt `onnxruntime` and `pymupdf` wheels). No Node.js required — the web studio is bundled directly inside the Python package, and `typolith serve` automatically initializes a new project folder if it does not exist yet.

#### macOS / Linux
```bash
git clone https://github.com/typolith/typolith.git
cd typolith
python3 -m venv .venv        # on Debian/Ubuntu, install python3-venv if missing
source .venv/bin/activate
pip install -e ".[all]"

# Creates ./my-book automatically and opens the studio in your browser
# Drop scans (PNG/JPG/TIFF), PDF, DjVu, or Transkribus ZIP right into the window
typolith serve ./my-book --open
```

#### Windows (PowerShell)
```powershell
git clone https://github.com/typolith/typolith.git
cd typolith
py -3 -m venv .venv
.venv\Scripts\python -m pip install -e ".[all]"

# Uses the venv directly so PowerShell ExecutionPolicy never blocks script activation
.venv\Scripts\typolith serve .\my-book --open
```

## CLI Workflow

```bash
# 1. Initialize project, import scans, and segment with pitch-adaptive polygon ceilings
typolith init ./my-book --name "HSBM Vol. 1" --profile belarusian-hist
typolith import ./my-book ./scans/
typolith segment ./my-book --raise-top 36 --device auto
# Optional: pluggable layout backend or custom ONNX layout model
typolith segment ./my-book --backend eynollah --device cpu

# 2. Run optical CTC recognition via ONNX Runtime (.onnx + .typolith-model.json) or Kraken weights
typolith ocr ./my-book --model ./models/hsbm.onnx --device auto

# Inspect per-page provenance (models, active hardware, timings)
typolith history ./my-book

# Extract a standalone component from a 12-in-1 pack or run outside Typolith
typolith extract-model ./models/hsbm.onnx --component teacher --out ./export/hsbm_teacher.onnx
python examples/standalone_ocr.py --model ./models/hsbm.onnx --device cpu --pagexml page/p0001.xml --image pages/p0001.png --out page/p0001_ocr.xml

# Optional: quantize FP32 ONNX weights to INT8/UINT8 for faster pure-CPU execution
typolith quantize-onnx ./models/hsbm.onnx

# 3. Manage portable .typolith-pack bundles
typolith pack install ./hsbm.typolith-pack
typolith pack list

# 4. Multi-model verification, QA & book-wide quality audit
typolith import-hypotheses ./my-book ./second_model_preds.tsv --source vlm --model-id alt-model
typolith verify ./my-book --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-VL-8B-Instruct
typolith qa ./my-book
typolith audit ./my-book

# 5. Export archival, reading, dictionary, and training artifacts
typolith export ./my-book --format pdf --out ./exports/book.pdf
typolith export ./my-book --format reprint-pdf --out ./exports/reprint.pdf
typolith export ./my-book --format epub3 --out ./exports/book.epub
typolith export ./my-book --format tei-lex0 --out ./exports/book.lex0.tei.xml
typolith export ./my-book --format dict-sqlite --out ./exports/book.sqlite
typolith export ./my-book --format alto --out ./exports/alto.zip
typolith export ./my-book --format train-bundle --out ./exports/typolith-train-bundle.zip

# 6. Headless batch pipeline, honest CER evaluation & collaborative quire workflow
typolith batch ./my-book --source ./scans/ --model ./models/hsbm.onnx --export-pdf ./book.pdf
typolith eval ./refs.tsv ./preds.tsv
typolith quire-split ./my-book ./quires/
typolith quire-merge ./my-book ./quires/quire_01/
```

For frontend development:
```bash
cd frontend
npm install
npm run build   # or npm run dev
```

## Feedback & Roadmap Survey

Which historical scripts, dictionary workflows, or export formats should we prioritize next? Share your needs in our anonymous 1-minute survey (English or Russian, no sign-in required):

- **[Typolith — What models & features do you need next?](https://docs.google.com/forms/d/e/1FAIpQLScQcbkhze5g8xUQNgXdwWcpM87LTwf3IOR1eKLTjVrGS1gmsg/viewform)**

## Documentation

- [Benchmarks & Evaluation](docs/BENCHMARKS.md) — zero-leakage blind OCR benchmarks, stock Tesseract baselines, bundled Layout/Style/Restore evaluations, and hardware speed matrix
- [Architecture & Data Formats](docs/ARCHITECTURE.md) — on-disk project structure, `PAGE XML 2019-07-15` mapping, engine contracts, and exporters
- [Standalone Models, 12-in-1 & Eynollah](docs/STANDALONE_MODELS.md) — running `.onnx` / `.safetensors` models outside Typolith, `--device`, `processing_log.jsonl`, and Eynollah integration
- [Desktop Packaging Guide](packaging/README.md) — standalone macOS/Windows build scripts and release workflow
- [Model Weights License](MODELS_LICENSE.md) — `CC BY-NC-SA 4.0` open-weights terms and institutional waivers
- [Citation Metadata](CITATION.cff) — BibTeX/CFF citation details for scholarly publications
- [Third-Party Notices](NOTICE) — font and open-standard attributions

## Author & License

Copyright 2026 Aleksandr Masenkov.

Typolith is dual-licensed:
- **Application open-source license:** [GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later)](LICENSE) — covers the Typolith source code and all default bundled models shipped in `src/typolith/assets/models/` (`Typolith-Layout v3`/`v2`, `Typolith-Style v2`, `Typolith-Restore v2`); free for scholarly, archival, personal, and open-source use (all exported texts, XML, and PDFs belong unconditionally to the user).
- **Downloadable OCR model weights:** offered under [`CC BY-NC-SA 4.0`](MODELS_LICENSE.md) (for non-commercial scholarly, library, archival, educational, and personal use, with zero restrictions on recognized outputs) or under a separate commercial license — see [MODELS_LICENSE.md](MODELS_LICENSE.md).
- **Commercial license & institutional waivers:** available for proprietary integration, for-profit digitization bureaus, hosted commercial services, or written library/grant waivers (`DFG`, `Horizon Europe`). Please open a GitHub issue or contact the maintainer via [MODELS_LICENSE.md](MODELS_LICENSE.md).
