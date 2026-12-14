#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST_DIR="${ROOT_DIR}/dist"
BUILD_DIR="${ROOT_DIR}/build"
APP_NAME="Typolith"
VERSION="$(python3 -c "import json; print(json.load(open('${ROOT_DIR}/packaging/build_spec.json'))['version'])")"
DMG_PATH="${DIST_DIR}/${APP_NAME}-${VERSION}-macos.dmg"

mkdir -p "${DIST_DIR}" "${BUILD_DIR}"

echo "[typolith] Verifying bundled SIL OFL fonts before packaging..."
PYTHONPATH="${ROOT_DIR}/src" python3 -m typolith.cli fonts --verify

echo "[typolith] Building macOS bundle via PyInstaller..."
pyinstaller \
  --noconfirm \
  --clean \
  --name "${APP_NAME}" \
  --onedir \
  --windowed \
  --paths "${ROOT_DIR}/src" \
  --add-data "${ROOT_DIR}/src/typolith/static:typolith/static" \
  --add-data "${ROOT_DIR}/src/typolith/fonts:typolith/fonts" \
  --add-data "${ROOT_DIR}/src/typolith/assets:typolith/assets" \
  --distpath "${DIST_DIR}" \
  --workpath "${BUILD_DIR}" \
  "${ROOT_DIR}/src/typolith/cli.py"

APP_BUNDLE="${DIST_DIR}/${APP_NAME}.app"
if [[ -n "${APPLE_CODESIGN_IDENTITY:-}" && -d "${APP_BUNDLE}" ]]; then
  echo "[typolith] Signing ${APP_BUNDLE}..."
  codesign --deep --force --verify --verbose --options runtime \
    --sign "${APPLE_CODESIGN_IDENTITY}" "${APP_BUNDLE}"
fi

echo "[typolith] Creating DMG image ${DMG_PATH}..."
STAGE_DMG="${BUILD_DIR}/dmg_stage"
rm -rf "${STAGE_DMG}"
mkdir -p "${STAGE_DMG}"
cp -R "${APP_BUNDLE}" "${STAGE_DMG}/" 2>/dev/null || cp -R "${DIST_DIR}/${APP_NAME}" "${STAGE_DMG}/"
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

echo "[typolith] Done: ${DMG_PATH}"
