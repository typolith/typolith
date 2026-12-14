# Typolith Desktop Packaging & Offline Transfer

This directory holds reproducible build definitions and scripts for creating standalone, offline-ready distributions for macOS (`.dmg`) and Windows (`.exe`, tested against an 8 GB RAM FP32 ONNX CPU budget).

## Bundled Assets

- `src/typolith/static/` — prebuilt web UI bundle and web fonts
- `src/typolith/fonts/` — SIL OFL 1.1 license (`OFL-1.1.txt`), SHA-256 `MANIFEST.json`, and bundled Unicode fonts (`PonomarUnicode.ttf`, `NotoSerif-Regular.ttf`, `NotoSerif-Italic.ttf`)
- `src/typolith/assets/` — local model registry and shipped layout/script models

## macOS (`.dmg` + Code Signing + Apple Notarization)

```bash
export APPLE_CODESIGN_IDENTITY="Developer ID Application: <Your Org>"
export APPLE_NOTARY_PROFILE="typolith-notary"
./packaging/build_macos_dmg.sh
```

Without signing environment variables, the script builds an unsigned `.dmg` for local verification.

## Windows (`.exe` + Code Signing)

```powershell
$env:WIN_SIGNTOOL_CERT_SHA1 = "<CERT_THUMBPRINT>"
$env:WIN_TIMESTAMP_URL = "http://timestamp.digicert.com"
powershell -ExecutionPolicy Bypass -File packaging\build_windows_exe.ps1
```

## Offline Project Transfer & Headless Batch CLI

Verify bundled fonts offline:

```bash
typolith fonts --verify
```

Create an integrity-verified portable archive (using SQLite Online Backup + SHA-256 manifest) and restore it on a clean offline machine:

```bash
typolith backup ./my-book ./my-book-portable.zip
typolith restore ./my-book-portable.zip ./restored-book
```

Run a non-destructive field-photo quality gate and headless batch pipeline:

```bash
typolith field-gate ./restored-book --strict
typolith batch ./restored-book --source ./scans --model ./pack.typolith-pack --field-gate --quiet --summary-json ./batch-report.json --export-pdf ./book.pdf
```
