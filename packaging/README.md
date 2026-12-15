# Typolith Desktop Packaging & Offline Transfer

This directory holds reproducible build definitions and scripts for creating standalone, offline-ready distributions for macOS (`.dmg`) and Windows (`.exe` installer via Inno Setup and portable `.zip`, tested against an 8 GB RAM FP32 ONNX CPU budget).

## Desktop Entry Point & Bundled Assets

- `src/typolith/desktop.py` — GUI double-click launcher (starts or reuses a local server on `127.0.0.1`, opens the Studio in the default browser, writes logs and downloaded model packs to standard per-user directories, and delegates CLI arguments cleanly)
- `packaging/typolith.spec` — unified PyInstaller build definition (excludes heavy training dependencies such as `torch`, `scipy`, `matplotlib`)
- `packaging/windows_installer.iss` — Inno Setup 6 installer script producing `Typolith-<version>-win64-setup.exe`
- `packaging/icons/` — `typolith.icns` (macOS) and `typolith.ico` (Windows)
- `src/typolith/static/` — prebuilt web UI bundle and web fonts
- `src/typolith/fonts/` — SIL OFL 1.1 license (`OFL-1.1.txt`), SHA-256 `MANIFEST.json`, and bundled Unicode fonts (`PonomarUnicode.ttf`, `NotoSerif-Regular.ttf`, `NotoSerif-Italic.ttf`)
- `src/typolith/assets/` — local model registry and shipped layout/script/restoration ONNX models

## macOS (`.dmg` + Optional Code Signing & Apple Notarization)

```bash
export APPLE_CODESIGN_IDENTITY="Developer ID Application: <Your Org>"
export APPLE_NOTARY_PROFILE="typolith-notary"
./packaging/build_macos_dmg.sh
```

Without signing environment variables, the script builds an unsigned `.dmg` and `.sha256` for local verification or open-source GitHub Releases. On an unsigned macOS build, users open `Typolith.app` the first time via **Right-click → Open** (or **System Settings → Privacy & Security → Open Anyway**).

## Windows (`.exe` Setup + Portable `.zip` + Optional Code Signing)

```powershell
$env:WIN_SIGNTOOL_CERT_SHA1 = "<CERT_THUMBPRINT>"
$env:WIN_TIMESTAMP_URL = "http://timestamp.digicert.com"
powershell -ExecutionPolicy Bypass -File packaging\build_windows_exe.ps1
```

On an unsigned Windows build, SmartScreen shows a standard publisher warning on first run (**More info → Run anyway**).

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
