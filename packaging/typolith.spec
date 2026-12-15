# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller specification for standalone Typolith desktop and CLI distributions."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

ROOT_DIR = Path(SPECPATH).resolve().parent
SPEC_DATA = json.loads((ROOT_DIR / "packaging" / "build_spec.json").read_text(encoding="utf-8"))
APP_NAME = str(SPEC_DATA["app_name"])
APP_VERSION = str(SPEC_DATA["version"])
BUNDLE_ID = str(SPEC_DATA["macos"]["bundle_id"])
MIN_MACOS = str(SPEC_DATA["macos"]["min_macos"])

SRC_DIR = ROOT_DIR / "src"
ENTRY_SCRIPT = str(SRC_DIR / "typolith" / "desktop.py")
ICNS_PATH = str(ROOT_DIR / "packaging" / "icons" / "typolith.icns")
ICO_PATH = str(ROOT_DIR / "packaging" / "icons" / "typolith.ico")

datas = [
    (str(SRC_DIR / "typolith" / "static"), "typolith/static"),
    (str(SRC_DIR / "typolith" / "fonts"), "typolith/fonts"),
    (str(SRC_DIR / "typolith" / "assets"), "typolith/assets"),
]
datas += collect_data_files("onnxruntime")
datas += collect_data_files("fontTools")
datas += collect_data_files("certifi")

binaries = []
binaries += collect_dynamic_libs("onnxruntime")

hiddenimports = [
    *collect_submodules("typolith"),
    "uvicorn.logging",
    "uvicorn.loops.auto",
    "uvicorn.loops.asyncio",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan.on",
    "uvicorn.lifespan.off",
    "multipart",
    "python_multipart",
    "lxml.etree",
    "lxml._elementpath",
    "fitz",
    "pymupdf",
    "pikepdf",
    "docx",
    "httpx",
    "certifi",
    "PIL",
]

excludes = [
    "torch",
    "torchvision",
    "torchaudio",
    "scipy",
    "matplotlib",
    "pytest",
    "tkinter",
    "IPython",
    "jupyter",
    "notebook",
    "kraken",
]

block_cipher = None

a = Analysis(
    [ENTRY_SCRIPT],
    pathex=[str(SRC_DIR)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

if sys.platform == "darwin":
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name=APP_NAME,
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
        icon=ICNS_PATH,
    )
    coll = COLLECT(
        exe,
        a.binaries,
        a.datas,
        strip=False,
        upx=False,
        upx_exclude=[],
        name=APP_NAME,
    )
    app = BUNDLE(
        coll,
        name=f"{APP_NAME}.app",
        icon=ICNS_PATH,
        bundle_identifier=BUNDLE_ID,
        info_plist={
            "CFBundleName": APP_NAME,
            "CFBundleDisplayName": APP_NAME,
            "CFBundleShortVersionString": APP_VERSION,
            "CFBundleVersion": APP_VERSION,
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": MIN_MACOS,
        },
    )
elif sys.platform == "win32":
    exe_gui = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name=APP_NAME,
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
        icon=ICO_PATH,
    )
    exe_cli = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name="typolith-cli",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=True,
        icon=ICO_PATH,
    )
    coll = COLLECT(
        exe_gui,
        exe_cli,
        a.binaries,
        a.datas,
        strip=False,
        upx=False,
        upx_exclude=[],
        name=APP_NAME,
    )
else:
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name=APP_NAME,
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=True,
    )
    coll = COLLECT(
        exe,
        a.binaries,
        a.datas,
        strip=False,
        upx=False,
        upx_exclude=[],
        name=APP_NAME,
    )
