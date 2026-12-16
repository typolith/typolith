# Typolith Benchmarks & Evaluation

This document compiles strictly measured, reproducible evaluations for Typolith's downloadable OCR model packs, bundled layout/style/restoration engines, stock Tesseract baselines evaluated on the exact same blind line crops, and hardware acceleration on CPU and Apple Silicon CoreML.

---

## 1. Evaluation Protocol & Metrics

All OCR evaluations use **zero-leakage blind benchmarks**: test splits are strictly disjoint at the **book, volume, or printing-house level**, with zero pages, volumes, or lines shared with training or validation.

### Metric Definitions

- **CER (Character Error Rate):** Levenshtein edit distance divided by ground-truth string length after Unicode normalization (`NFC` for modern/Synodal/Belarusian/English prints; canonical `NFD` or explicit decompositions for Early Cyrillic).
- **Letters CER:** Character Error Rate after stripping combining diacritics and non-letter punctuation (keeping base letters and word spaces) — isolates core glyph recognition accuracy from accentuation or punctuation conventions.
- **N1 Folded CER (Early Cyrillic):** Graphic-folded character error rate that equates historically equivalent positional variants (such as `о`/`ѻ`, `оу`/`ꙋ`, `и`/`і`, `е`/`є`) while keeping distinct base letters separate.
- **Exact Lines:** Percentage of blind lines matching ground truth character-for-character.
- **CRC Flagged / Error Recall (Conformal Risk Control):** Word- and line-level selective proofreading flags produced from calibrated Mondrian conformal thresholds; measures what fraction of lines require editor attention (`flagged`) vs. what fraction of error lines are captured (`error recall`).

### Reference Hardware

Unless noted otherwise, local CPU and CoreML measurements were recorded on an **Apple M2** (`8 GB` unified memory, macOS arm64, `ONNX Runtime`):

- **CPU pack evaluations (`INT8`):** `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`.
- **Page speeds (`s/page`):** Where reported on pre-cropped line benchmarks, page speed uses a **28–30 lines/page** reference density; full-page end-to-end timings (`Apple M2` CPU vs. `CoreML`) are measured directly on complete archival scans.

---

## 2. Pre-Trained OCR Model Packs (Zero-Leakage Blind Benchmarks)

All four open-weights `.typolith-pack` releases are published on [Hugging Face](https://huggingface.co/Typolith) under [`CC BY-NC-SA 4.0`](../MODELS_LICENSE.md) (with zero restrictions on recognized outputs).

| Pack | Repo | Size | Profile | Blind Scope | CER | Letters CER | Exact Lines | CPU Speed |
|---|---|---:|---|---|---:|---:|---:|---:|
| **`HSBM v3`** | [`Typolith/hsbm`](https://huggingface.co/Typolith/hsbm) | `36.25 MB` | `belarusian-hist` | 261 lines (unseen dictionary vol.) | **`0.469%`** | `0.424%` | `83.91%` | `2.38 s/p` (`~85 ms/l`) |
| **`Church Slavonic Synodal`** | [`Typolith/cu-synodal`](https://huggingface.co/Typolith/cu-synodal) | `38.55 MB` | `cu-synodal` | 1,485 lines (5 unseen editions) | **`0.523%`** macro (`0.618%` micro) | `0.471%` | `88.92%` macro | `1.47 s/p` |
| **`Early-Print Cyrillic v2`** | [`Typolith/early-cyrillic`](https://huggingface.co/Typolith/early-cyrillic) | `40.55 MB` | `cu-synodal` (`cu_early_print`) | 536 lines (16 unseen XV–XVIII c. editions) | **`2.48%`** base (`1.85%` N1 / `7.96%` NFD) | `2.48%` | `16.98%` (full NFD) | `86.8 ms/l` (`23.1 ms/l` fast) |
| **`English Liturgical`** | [`Typolith/en-liturgical`](https://huggingface.co/Typolith/en-liturgical) | `38.57 MB` | `en-liturgical` | 224 lines (4 unseen books) + 120 Typikon | **`1.52%`** micro (`0.30%` Typikon) | `0.90%` (`0.03%` Typikon) | `75.00%` (`93.33%` Typikon) | `176.8 ms/l` (`117.2 ms/l` fast) |

---

### 2.1. Church Slavonic Synodal (`Typolith/cu-synodal`, `v1.0.0`)

`127`-symbol Church Slavonic Unicode alphabet; handles clean 19th-century Synodal prints alongside faint or low-contrast 20th-century scans.

#### Zero-Leakage Release-Card Benchmark (`1,485` held-out lines, `28 lines/page`)

| Blind Test Split | Lines | CER | Letters CER | Exact Lines | CPU Speed |
|---|---:|---:|---:|---:|---:|
| Synodal Menaion (1893, Apr) | 298 | `0.086%` | `0.058%` | `96.31%` | `1.13 s/p` |
| Synodal Menaion (1893, Sep) | 246 | `0.105%` | `0.057%` | `96.34%` | `1.07 s/p` |
| Synodal Mixed Print (held-out) | 300 | `0.155%` | `0.118%` | `95.67%` | `1.00 s/p` |
| Unseen 19th-Century Synodal Edition | 269 | `0.854%` | `0.821%` | `82.90%` | `1.66 s/p` |
| Triodion (1915, low-contrast scan) | 372 | `1.417%` | `1.299%` | `73.39%` | `2.50 s/p` |
| **Macro Average** | **1,485** | **`0.523%`** | **`0.471%`** | **`88.92%`** | **`1.47 s/p`** |

- **Micro-averaged (`1,485` lines):** **`0.618%` CER**, **`88.01%`** exact lines, and **`81.46%`** error recall across highlighted uncertain spans.
- **Selective proofreading workload:** Flags **`8.55%`** of lines on the unseen 19th-century Synodal edition and **`27.15%`** of lines on the low-contrast 1915 Triodion.

#### Cascade Runtime Comparison (`Quality` vs. `Fast`, single-pass CPU `INT8`)

With streamlined cascade defaults (disabling redundant secondary arbitration and dual-view contrast passes unless requested), the `Fast` cascade matches `Quality` accuracy across clean and low-contrast prints while cutting CPU latency by **`1.39×–3.27×`**:

| Blind Split | Lines | `Quality` CER (`ms/line`) | `Fast` CER (`ms/line`) | CRC Accepted CER (`Fast`) | `Fast` Speedup vs. Solo Teacher |
|---|---:|---:|---:|---:|---:|
| Synodal Menaion (1893, Apr) | 298 | `0.079%` (`114.27`) | `0.086%` (`43.28`) | `0.019%` | **`2.68×`** |
| Synodal Menaion (1893, Sep) | 246 | `0.138%` (`115.09`) | `0.105%` (`38.55`) | `0.041%` | **`2.88×`** |
| Synodal Mixed Print | 300 | `0.155%` (`113.23`) | `0.171%` (`33.90`) | `0.076%` | **`3.27×`** |
| Triodion (1915, low-contrast) | 372 | `1.108%` (`81.05`) | **`1.108%`** (`57.63`) | `0.419%` | **`1.39×`** |

---

### 2.2. Historical Belarusian & Archival Dictionaries (`Typolith/hsbm`, `v3.0.0`)

`210`-symbol mixed Cyrillic, Church Slavonic, Latin, and Polish alphabet calibrated for archival dictionary typography (*Гістарычны слоўнік беларускай мовы* and related scholarly lexicons). Evaluated on **`261` held-out lines** from an unseen dictionary volume:

| Configuration (`261` blind lines) | CER | Letters CER | Exact Lines | CPU Speed |
|---|---:|---:|---:|---:|
| Previous `hsbm-v2` (baseline) | `0.550%` | — | `79.70%` | — |
| **Release `hsbm` (`v3.0.0`, normal)** | **`0.469%`** | **`0.424%`** | **`83.91%`** (`219/261`) | `2.38 s/p` |
| Engine `Quality` (`INT8`, single-pass) | `0.439%` | — | `83.52%` | `210.88 ms/l` |
| Engine `Fast` (`INT8`, single-pass) | `0.454%` | — | `83.14%` | `82.18 ms/l` (`2.65×` vs. teacher) |
| **Engine `Fast` + 2-pass book lexicon (`M7`)** | **`0.386%`** | — | **`85.82%`** | `138.18 ms/l` |

- **Selective proofreading workload (`hsbm v3.0.0`):** Flags **`27.97%`** of lines for review while capturing **`76.19%`** of all error lines (`32/42`), reaching **`0.147%` CER** across the `188` automatically accepted lines.

---

### 2.3. Early-Print Cyrillic XV–XVIII c. (`Typolith/early-cyrillic`, `v2.0.0`)

`190`-symbol canonical Unicode `NFD` alphabet using `80 px` RGB line strips (`edge_bg` padding) to preserve tall stacked titlos, superscript letters, and two-color cinnabar rubrication.

#### Benchmark 1: `Blind-536` (`16` completely unseen editions, `536` lines)

| Tradition / Stratum (`quality` mode) | Lines | Base Letters CER | N1 Folded CER | Full Canonical NFD CER | Exact Lines (NFD) |
|---|---:|---:|---:|---:|---:|
| Old Believer prints (XVIII c.) | 102 | `0.71%` | `0.64%` | `3.15%` | `38.24%` |
| Moscow Printing Yard (XVII c.) | 136 | `1.19%` | `0.64%` | `5.73%` | `20.59%` |
| Difficult cinnabar & damaged scans | 61 | `1.73%` | `1.15%` | `10.12%` | `13.11%` |
| West Ruthenian prints | 136 | `3.59%` | `2.69%` | `9.79%` | `10.29%` |
| Early South Slavic incunabula (1493–1538) | 101 | `5.16%` | `4.09%` | `13.23%` | `1.98%` |
| **All 16 unseen editions (`quality`)** | **536** | **`2.48%`** | **`1.85%`** | **`7.96%`** | **`16.98%`** (`91/536`) |
| `cascade` mode | 536 | `2.49%` | `1.86%` | `7.98%` | `16.42%` (`88/536`) |
| `fast` mode (`23.1 ms/line`, `3.76×` faster) | 536 | `3.03%` | `2.38%` | `9.15%` | `12.50%` (`67/536`) |

#### Benchmark 2: `Blind-UnseenPress` (`5` printing houses never seen in training, `218` lines)

- **`quality` (`86.8 ms/line`):** **`5.54%`** base letters CER, **`4.40%`** N1 folded CER, **`7.98%`** full NFD CER, **`20.64%`** exact lines (`45/218`).
- **`fast` (`22.9 ms/line`):** **`5.57%`** base letters CER, **`4.58%`** N1 folded CER, **`8.43%`** full NFD CER.
- **Per-press spread (`quality` base letters CER):** St. Petersburg 1721 (`2.48%`), Verkhnyaya 1680 (`2.49%`), Striatyn 1606 (`4.18%`), Chernigov 1682 (`6.63%`), and dense grammatical commentary Kremenets 1638 (`16.28%`).

---

### 2.4. English Liturgical Print (`Typolith/en-liturgical`, `v1.0.0`)

`153`-symbol liturgical English alphabet supporting curly quotation marks, liturgical dashes, and all six Unicode Typikon rank symbols (`U+1F540`–`U+1F545`: 🕀 🕁 🕂 🕃 🕄 🕅). Evaluated on **`224` readable held-out lines** across 4 unseen Orthodox books (`16` empty/unreadable lines excluded from raw `240`) and **`120` held-out Typikon lines** (`20` lines per symbol):

| Unseen Book / Split (`quality` mode) | Lines | CER | Letters CER | Exact Lines |
|---|---:|---:|---:|---:|
| *Jordanville Prayer Book* | 46 | `0.00%` | `0.00%` | `100.00%` (`46/46`) |
| *Festal Menaion* | 59 | `0.24%` | `0.03%` | `93.22%` (`55/59`) |
| *Shann Book of Needs* | 60 | `0.61%` | `0.12%` | `78.33%` (`47/60`) |
| *Order of Divine Services* (dense tables) | 59 | `5.13%` | `3.55%` | `33.90%` (`20/59`) |
| **Micro Average (`224` real blind lines)** | **224** | **`1.52%`** | **`0.90%`** | **`75.00%`** (`168/224`) |
| **Macro Average (`4` books)** | **224** | **`1.50%`** | **`0.93%`** | **`76.36%`** |
| `fast` mode (`224` real blind, `117.2 ms/l`) | 224 | `1.59%` | `0.92%` | `73.66%` (`165/224`) |
| **Blind Typikon (`quality`, `94.2 ms/l`)** | **120** | **`0.30%`** | **`0.03%`** | **`93.33%`** (`112/120`, **`100.00%`** symbol F1) |
| **Blind Typikon (`fast`, `42.0 ms/l`)** | **120** | **`0.32%`** | **`0.03%`** | **`91.67%`** (`110/120`, **`100.00%`** symbol F1) |

---

## 3. Baseline Comparison Against Stock Tesseract 5.5.3

To provide a direct, apples-to-apples reference on the exact same pre-cropped blind line images, stock **Tesseract 5.5.3** (`--psm 7`, single-line mode) was run locally on the identical ground-truth sets and scored with the identical normalization and Levenshtein evaluation logic:

- **English Liturgical (`eng`):** directly comparable domain (`tesseract --psm 7 -l eng`).
- **Church Slavonic Synodal (`rus`):** stock Tesseract ships no Church Slavonic (`cu`) traineddata; modern Russian (`-l rus`) is included transparently as the closest stock Cyrillic baseline to illustrate why dedicated historical typography models are necessary.

### Summary Comparison on Identical Blind Line Crops

| Blind Benchmark (Lines) | Engine / Model | CER | Letters CER | Exact Lines | Special Domain Metric |
|---|---|---:|---:|---:|---|
| **English Liturgical Real** (`224`) | **`Typolith/en-liturgical` (`quality`)** | **`1.52%`** (`1.50%` macro) | **`0.90%`** | **`75.00%`** (`168/224`) | *Jordanville Prayer Book*: **`0.00%` CER** |
| **English Liturgical Real** (`224`) | `Typolith/en-liturgical` (`fast`) | `1.59%` | `0.92%` | `73.66%` (`165/224`) | — |
| **English Liturgical Real** (`224`) | **Tesseract 5.5.3** (`--psm 7 -l eng`) | `5.36%` (`7.11%` macro) | `1.84%` (`2.43%` macro) | `34.82%` (`78/224`) | *Jordanville Prayer Book*: `15.42%` CER (`0/46` exact) |
| **English Typikon Symbols** (`120`) | **`Typolith/en-liturgical` (`quality`)** | **`0.30%`** | **`0.03%`** | **`93.33%`** (`112/120`) | **`100.00%`** (`120/120`) `U+1F540–U+1F545` recall & precision |
| **English Typikon Symbols** (`120`) | **Tesseract 5.5.3** (`--psm 7 -l eng`) | `4.10%` | `2.15%` | `0.00%` (`0/120`) | **`0.00%`** (`0/120`) Typikon symbols recognized |
| **Synodal Menaion 1893 Apr** (`298`) | **`Typolith/cu-synodal` (`v1.0.0`)** | **`0.086%`** | **`0.058%`** | **`96.31%`** | Full acute, grave, kamora, titlos & superscripts |
| **Synodal Menaion 1893 Apr** (`298`) | **Tesseract 5.5.3** (`--psm 7 -l rus`, closest stock Cyrillic) | `53.18%` | `45.91%` (base letters) | `0.00%` (`0/298`) | Cannot decode pre-reform glyphs or Unicode `cu` marks |

#### Per-Book Breakdown (`en_liturgical`, `224` blind lines)

| Unseen Book | Lines | Typolith (`quality`) CER / Letters / Exact | Tesseract 5.5.3 (`-l eng`) CER / Letters / Exact |
|---|---:|---|---|
| *Jordanville Prayer Book* | 46 | **`0.00%` / `0.00%` / `100.00%`** | `15.42%` / `4.98%` / `0.00%` (`0/46`) |
| *Festal Menaion* | 59 | **`0.24%` / `0.03%` / `93.22%`** | `1.27%` / `0.44%` / `61.02%` (`36/59`) |
| *Shann Book of Needs* | 60 | **`0.61%` / `0.12%` / `78.33%`** | `1.57%` / `0.24%` / `68.33%` (`41/60`) |
| *Order of Divine Services* (dense tables) | 59 | **`5.13%` / `3.55%` / `33.90%`** | `10.18%` / `4.06%` / `1.69%` (`1/59`) |

*Comparison with external historical OCR/layout systems (such as Kraken `blla`, Transkribus models, or Eynollah) depends on project-specific PAGE-XML ground truth; Typolith makes third-party benchmarking straightforward via `typolith segment --backend eynollah`, `typolith eval`, and [`examples/standalone_ocr.py`](../examples/standalone_ocr.py).*

---

## 4. Bundled Core Engine Evaluations

Typolith bundles three domain-specialized ONNX models directly inside `src/typolith/assets/models/` (`AGPL-3.0-or-later`):

| Engine | Weight Size | Params | Architecture | Primary Purpose |
|---|---:|---:|---|---|
| **`Typolith-Layout v3`** (fallback `v2`) | `11.69 MB` (`4.96 MB` `v2`) | `3.06M` (`1.29M` `v2`) | `MobileNetV3-Large FPN` | Baselines, `roof_up`/`desc_down` ceilings, reading order, 12 region channels |
| **`Typolith-Style v2`** | `2.25 MB` | `586k` | `style_strip_net_v1` | Inline styles (`bold`, `italic`, `spaced`, `rubric`, `superscript`) + inline script ID |
| **`Typolith-Restore v2`** (opt-in) | `3.00 MB` | `748k` | `NAFNet-Lite` | Bleed-through, shadow & crease restoration with cinnabar rubric preservation |

### 4.1. `Typolith-Layout v3` vs. `Typolith-Layout v2` (`112` Held-Out Archival Pages)

Evaluated across `112` held-out real historical pages spanning five distinct book families (18th–20th c. Church Slavonic editions, early prints, and archival lexicography):

| Metric (`112` real held-out pages) | `Typolith-Layout v2` | **`Typolith-Layout v3`** | Change |
|---|---:|---:|---|
| Baseline Precision | `0.9542` | `0.9531` | `-0.0011` |
| Baseline Recall | `0.9657` | **`0.9764`** | `+0.0107` |
| Baseline F1 | `0.9514` | **`0.9568`** | `+0.0054` |
| **Titlo / Superscript Clip Rate** | `30.66%` (`0.3066`) | **`1.76%` (`0.0176`)** | **`17.4×` reduction** |
| Region mIoU | `0.7361` | **`0.7756`** | `+0.0395` |
| Paragraph Region IoU | `0.9195` | **`0.9301`** | `+0.0106` |
| Line Zone Accuracy | `98.65%` | **`98.87%`** | `+0.22 pp` |
| Merge Errors / Page | `1.045` (`117` total) | **`0.884` (`99` total)** | `-15.4%` |
| Split Errors / Page | `0.196` (`22` total) | `0.250` (`28` total) | `+0.054` |
| Reading Order (Kendall `tau`) | `0.9697` | `0.9664` | `-0.0033` |
| **Composite Score** | `0.8552` | **`0.9216`** | **`+0.0664`** |

#### Per-Corpus Breakdown (`Typolith-Layout v3`, `112` Pages)

| Held-Out Corpus | Pages | Baseline F1 | Titlo Clip Rate | Line Zone Acc | Region mIoU | Composite |
|---|---:|---:|---:|---:|---:|---:|
| Academic Dictionary (1847, 2-col dense) | 30 | `0.9921` | `0.24%` | `99.84%` | `0.8963` | `0.9418` |
| Synodal Independent Holdout | 30 | `0.9783` | `0.46%` | `99.43%` | `0.8583` | `0.9635` |
| Synodal Menaion (Sep, rubricated) | 30 | `0.9748` | `1.47%` | `99.13%` | `0.7779` | `0.9399` |
| Early Print Prologue (17th c.) | 15 | `0.9660` | `0.00%` | `95.81%` | `0.5032` | `0.8538` |
| Triodion (1915, heavily degraded/bleed-through) | 7 | `0.6168` (`R 0.9841 / P 0.4917`) | `18.85%` | `97.77%` | `0.4776` | `0.7224` |

*(Note: On heavily bleed-through pages like `Triodion 1915`, high recall (`0.9841`) captures nearly all foreground lines while noisy verso ink lowers precision; enabling optional pre-segmentation filtering or `Typolith-Restore v2` targets such scans.)*

---

### 4.2. `Typolith-Style v2` (Inline Formatting & Script Detection)

- **Validation (`600` lines / `103,708` frames):**
  - Style span F1: `italic` **`1.000`**, `spaced` **`1.000`**, `rubric` **`1.000`**, `superscript` **`0.9969`**, `bold` **`0.9650`** (**`0.9924` macro span F1**).
  - Frame-level macro style F1: **`0.9857`**.
  - Inline script detection (`cu`, `ru`, `el`, `la`): **`0.9974`** frame accuracy, **`0.9986` macro span F1** (`el`/`la` `1.000`, `ru` `0.9994`, `cu` `0.9950`).
- **Real archival lines (`120` held-out lines):** **`99.48%`** overall script accuracy (`99.77%` Russian/Cyrillic, `99.19%` Church Slavonic) with only **`0.13%`** false-positive style rate on negative lines.
- **CPU latency (`4` real archival pages, `35–47` lines/page):** **`383.5 ms/page`** average (`303.0–457.4 ms`).

---

### 4.3. `Typolith-Restore v2` (Opt-In Scan Restoration)

`NAFNet-Lite` tiled image-to-image restoration (`512×512` tiles, `48 px` overlap), preserving red cinnabar rubrication while lifting shadows, creases, and ink bleed-through.

- **Held-out clean-identity preservation (`36` clean reference scans):** **`39.13 dB` PSNR** (`39.1348 dB`), ensuring non-degraded pages are left virtually untouched when enabled.
- **Degraded & cinnabar preservation (`240` validation samples):** `26.24 dB` overall PSNR, `20.45 dB` faded archival PSNR (`61` samples), `0.0240` edge L1, and `14.94` RGB cinnabar delta (`163` cinnabar samples; `10.97` on `33` mild JPEG cinnabar samples).

---

## 5. Hardware Acceleration Matrix (`Apple M2`, CPU vs. CoreML)

End-to-end and isolated ONNX benchmarks measured locally on an **Apple M2 (`8 GB`)** comparing `CPUExecutionProvider` (`INT8` where quantized, `FP32` for layout/restore) against `CoreMLExecutionProvider` on a full **`1261×1984`, 37-line** Church Slavonic Synodal scan:

| Pipeline Stage | Metric Scope | CPU (`Apple M2`) | CoreML (`Apple M2`) | Speedup | Output Parity |
|---|---|---:|---:|---:|---|
| **`Typolith-Restore v2`** | Full page (`1261×1984`, tiled) | `12,255.5 ms/page` | **`2,708.5 ms/page`** | **`4.52×`** | Visual + metric parity |
| `Typolith-Restore v2` | Single `512×512` tile | `536.1 ms` | **`138.3 ms`** | **`3.88×`** | — |
| **`Typolith-Layout v3`** | Full page end-to-end | `343.9 ms/page` | **`175.9 ms/page`** | **`1.95×`** | **`37/37` identical lines** |
| `Typolith-Layout v3` | Pure `1024×1024` inference | `208.3 ms` | **`32.7 ms`** | **`6.38×`** | — |
| **`cu_synodal` OCR (`v3`)** | Full 37-line page | `1,338.3 ms/page` (`INT8`) | **`505.6 ms/page`** (`FP32`) | **`2.65×`** | `INT8` CPU / `FP32` CoreML |
| `cu_synodal` OCR (`v3`) | Single line (`w=512`) | `48.9 ms` (`INT8`) | **`6.1 ms`** (`FP32`) | **`8.02×`** | — |
| `cu_synodal` OCR (`v3`) | Batched (`B=4`, `w=512`) | `195.9 ms` (`INT8`) | **`20.0 ms`** (`FP32`) | **`9.78×`** | — |

On NVIDIA GPUs, ONNX Runtime selects `CUDAExecutionProvider` (`--device cuda` or `--device auto`); on Windows GPUs, `DmlExecutionProvider` is supported automatically for compatible models.

---

## 6. Reproducing Evaluations Locally

```bash
# 1. Score any PAGE-XML / TSV predictions honestly against ground truth
typolith eval ./refs.tsv ./preds.tsv

# 2. Benchmark local ONNX throughput and device selection on a project
typolith bench ./my-book --model ./models/cu_synodal.onnx --device auto

# 3. Inspect recorded per-page model, active provider, and runtime in processing_log.jsonl
typolith history ./my-book

# 4. Run a downloaded pack standalone outside Typolith
python examples/standalone_ocr.py \
  --model ./models/early_cyrillic_v2.onnx \
  --device cpu \
  --pagexml page/p0001.xml \
  --image pages/p0001.png \
  --out page/p0001_ocr.xml
```

For architectural contracts and standalone Eynollah integration, see [Architecture & Data Formats](ARCHITECTURE.md) and [Standalone Models, 12-in-1 & Eynollah](STANDALONE_MODELS.md).
