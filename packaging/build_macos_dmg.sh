#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST_DIR="${ROOT_DIR}/dist"
BUILD_DIR="${ROOT_DIR}/build"
APP_NAME="Typolith"
SPEC_FILE="${ROOT_DIR}/packaging/typolith.spec"
ARCH="$(uname -m)"

PYTHON_BIN="python3"
if [[ -x "${ROOT_DIR}/.venv/bin/python" ]]; then
  PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"
fi

PYINSTALLER_BIN="pyinstaller"
if [[ -x "${ROOT_DIR}/.venv/bin/pyinstaller" ]]; then
  PYINSTALLER_BIN="${ROOT_DIR}/.venv/bin/pyinstaller"
fi

VERSION="$("${PYTHON_BIN}" -c "import json; print(json.load(open('${ROOT_DIR}/packaging/build_spec.json'))['version'])")"
DMG_PATH="${DIST_DIR}/${APP_NAME}-${VERSION}-macos-${ARCH}.dmg"

mkdir -p "${DIST_DIR}" "${BUILD_DIR}"
export PYINSTALLER_CONFIG_DIR="${PYINSTALLER_CONFIG_DIR:-${BUILD_DIR}/pyinstaller_cache}"
mkdir -p "${PYINSTALLER_CONFIG_DIR}"

echo "[typolith] Verifying bundled SIL OFL fonts before packaging..."
PYTHONPATH="${ROOT_DIR}/src" "${PYTHON_BIN}" -m typolith.cli fonts --verify

echo "[typolith] Building macOS bundle via PyInstaller (${SPEC_FILE})..."
"${PYINSTALLER_BIN}" \
  --noconfirm \
  --clean \
  --distpath "${DIST_DIR}" \
  --workpath "${BUILD_DIR}" \
  "${SPEC_FILE}"

APP_BUNDLE="${DIST_DIR}/${APP_NAME}.app"
APP_BIN="${APP_BUNDLE}/Contents/MacOS/${APP_NAME}"
if [[ ! -x "${APP_BIN}" ]]; then
  echo "[typolith] ERROR: Expected app executable not found at ${APP_BIN}" >&2
  exit 1
fi

echo "[typolith] Verifying frozen app CLI entrypoint..."
"${APP_BIN}" fonts --verify

if [[ -n "${APPLE_CODESIGN_IDENTITY:-}" && -d "${APP_BUNDLE}" ]]; then
  echo "[typolith] Signing ${APP_BUNDLE}..."
  codesign --deep --force --verify --verbose --options runtime \
    --sign "${APPLE_CODESIGN_IDENTITY}" "${APP_BUNDLE}"
fi

echo "[typolith] Creating DMG image ${DMG_PATH}..."
STAGE_DMG="${BUILD_DIR}/dmg_stage"
rm -rf "${STAGE_DMG}"
mkdir -p "${STAGE_DMG}"
cp -R "${APP_BUNDLE}" "${STAGE_DMG}/"
ln -s /Applications "${STAGE_DMG}/Applications"

hdiutil create \
  -volname "${APP_NAME} ${VERSION}" \
  -srcfolder "${STAGE_DMG}" \
  -ov \
  -format UDZO \
  "${DMG_PATH}"

if [[ -n "${APPLE_CODESIGN_IDENTITY:-}" ]]; then
  codesign --force --verify --verbose --sign "${APPLE_CODESIGN_IDENTITY}" "${DMG_PATH}"
fi

if [[ -n "${APPLE_NOTARY_PROFILE:-}" ]]; then
  echo "[typolith] Submitting DMG for Apple Notarization..."
  xcrun notarytool submit "${DMG_PATH}" --keychain-profile "${APPLE_NOTARY_PROFILE}" --wait
  xcrun stapler staple "${DMG_PATH}"
fi

(cd "${DIST_DIR}" && shasum -a 256 "$(basename "${DMG_PATH}")") > "${DMG_PATH}.sha256"
echo "[typolith] Done: ${DMG_PATH}"
