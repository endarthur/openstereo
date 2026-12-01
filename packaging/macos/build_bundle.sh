#!/usr/bin/env bash
# Build OpenStereo.app for macOS, cross-built on Linux, for one architecture:
#   bash packaging/macos/build_bundle.sh arm64     # Apple Silicon (M1 and later)
#   bash packaging/macos/build_bundle.sh x86_64    # Intel Macs
# Result: dist/OpenStereo-<version>-macos-<arch>.zip (OpenStereo.app, sample
# data, README), for macOS 12 or later.
#
# Uses python-build-standalone for macOS and macOS wheels from PyPI (same
# pinned versions as the Linux bundle); universal2 wheels are thinned to the
# architecture. The app is not signed with a Developer ID nor notarized: the
# README explains how to open it the first time. Needs: curl, rsvg-convert,
# python3 with Pillow, zip.
#
# Layout: Contents/ is the Python prefix, so the interpreter
# (Contents/MacOS/python3.12) finds libpython and the standard library by
# itself, also when OpenStereo starts it again (bootstrap worker, restart),
# and macOS sees the running process as the app (name and icon in the Dock).
#   Contents/Info.plist
#   Contents/MacOS/OpenStereo        launcher (sh): python3.12 -I -m openstereo
#   Contents/MacOS/python3.12
#   Contents/lib/                    libpython3.12.dylib, python3.12/ (site-packages)
#   Contents/Resources/              openstereo.icns, plugins/
set -euo pipefail

ARCH="${1:-}"
case "$ARCH" in
  arm64) PBS_ARCH=aarch64; PBS_SHA256=84cb7acbf75264982c8bdd818bfa1ff0f1eb76007b48a5f3e01d28633b46afdf ;;
  x86_64) PBS_ARCH=x86_64; PBS_SHA256=f76a921e71e9c8954cccd00f176b7083041527b3b4223670d05bbb2f51209d3f ;;
  *) echo "usage: bash packaging/macos/build_bundle.sh arm64|x86_64" >&2; exit 2 ;;
esac

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
VERSION="$(sed -n 's/^__version__ = "\(.*\)"/\1/p' "$REPO/src/openstereo/__init__.py")"
NAME="OpenStereo-${VERSION}-macos-${ARCH}"
WORK="${WORK:-$REPO/build/macos-$ARCH}"
DIST="$REPO/dist"
CACHE="${CACHE:-$REPO/build/cache}"
MACOS_MIN=12.0  # PySide6 6.9 wheels: macosx_12_0

PBS_TAG=20251014
PBS_URL="https://github.com/astral-sh/python-build-standalone/releases/download/${PBS_TAG}"
PBS_MAC="cpython-3.12.12+${PBS_TAG}-${PBS_ARCH}-apple-darwin-install_only_stripped.tar.gz"
# Linux Python of the same version, only to precompile the .pyc files
PBS_LIN="cpython-3.12.12+${PBS_TAG}-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz"
PBS_LIN_SHA256=c74addcd1b033a6e4d60ead3ab47fcc995569027e01d3061c4a934f363c4a0cf

fetch() {  # url sha256 dest
  if [ ! -f "$3" ]; then curl -fsSL -o "$3.part" "$1" && mv "$3.part" "$3"; fi
  echo "$2  $3" | sha256sum -c --quiet -
}

mkdir -p "$CACHE" "$DIST"
rm -rf "$WORK" && mkdir -p "$WORK/$NAME"
APP="$WORK/$NAME/OpenStereo.app"
C="$APP/Contents"
SP="$C/lib/python3.12/site-packages"
mkdir -p "$C/MacOS" "$C/Resources"

echo "==> Python ${PBS_MAC}"
fetch "$PBS_URL/$PBS_MAC" "$PBS_SHA256" "$CACHE/$PBS_MAC"
rm -rf "$WORK/pbs" && mkdir -p "$WORK/pbs" && tar -xzf "$CACHE/$PBS_MAC" -C "$WORK/pbs"
cp -a "$WORK/pbs/python/lib" "$C/lib"
cp -a "$WORK/pbs/python/bin/python3.12" "$C/MacOS/python3.12"
ln -s python3.12 "$C/MacOS/python3"
rm -rf "$WORK/pbs"

echo "==> dependencies (macosx_${MACOS_MIN/./_}_${ARCH} wheels pinned in packaging/requirements-bundle.txt)"
MACPIP=(--quiet --no-compile --no-warn-script-location --disable-pip-version-check
        --target "$SP" --platform "macosx_${MACOS_MIN/./_}_${ARCH}" --python-version 3.12 --implementation cp
        --abi cp312 --only-binary=:all:)
python3 -m pip install "${MACPIP[@]}" -r "$REPO/packaging/requirements-bundle.txt"
# setuptools reuses build/lib without removing what no longer exists in src/
# (deleted modules, removed plugins): start from a clean build every time
rm -rf "$REPO/build/lib" "$REPO"/build/bdist.* "$REPO"/src/*.egg-info
rm -rf "$WORK/wheel" && python3 -m pip wheel --quiet --no-deps -w "$WORK/wheel" "$REPO"
python3 -m pip install "${MACPIP[@]}" --no-deps --upgrade "$WORK/wheel"/openstereo-*.whl
python3 - "$REPO/src/openstereo" "$SP/openstereo" <<'PYCHK'
import sys
from pathlib import Path
src, inst = Path(sys.argv[1]), Path(sys.argv[2])
extra = sorted(str(p.relative_to(inst)) for p in inst.rglob("*")
               if p.is_file() and "__pycache__" not in p.parts and not (src / p.relative_to(inst)).exists())
if extra:
    sys.exit("files in the package that are not in src/openstereo: " + ", ".join(extra))
PYCHK

echo "==> plugins (Contents/Resources/plugins)"
mv "$SP/openstereo/plugins" "$C/Resources/plugins"

echo "==> pruning, one architecture, checking every binary"
python3 "$HERE/prune_bundle.py" "$C" "$ARCH"

echo "==> precompiling (.pyc for CPython 3.12)"
fetch "$PBS_URL/$PBS_LIN" "$PBS_LIN_SHA256" "$CACHE/$PBS_LIN"
rm -rf "$WORK/py312" && mkdir -p "$WORK/py312" && tar -xzf "$CACHE/$PBS_LIN" -C "$WORK/py312"
"$WORK/py312/python/bin/python3" -I -m compileall -q -j 0 "$C/lib/python3.12" "$C/Resources/plugins" >/dev/null
rm -rf "$WORK/py312"

echo "==> launcher, Info.plist, icon"
install -m 755 "$HERE/openstereo.sh" "$C/MacOS/OpenStereo"
VERNUM="$(echo "$VERSION" | sed -E 's/^([0-9]+)\.([0-9]+)\.([0-9]+)a([0-9]+)$/\1.\2.\3.\4/')"
sed -e "s/@VERSION@/$VERSION/g" -e "s/@VERNUM@/$VERNUM/g" -e "s/@MACOS_MIN@/$MACOS_MIN/g" \
    "$HERE/Info.plist.in" > "$C/Info.plist"
printf 'APPL????' > "$C/PkgInfo"
L="$WORK/icon"; mkdir -p "$L"
rsvg-convert -w 1024 -h 1024 "$REPO/src/openstereo/resources/openstereo.svg" -o "$L/icon1024.png"
python3 - "$L/icon1024.png" "$C/Resources/openstereo.icns" <<'PY'
import sys
from PIL import Image
Image.open(sys.argv[1]).convert("RGBA").save(sys.argv[2])  # all icns sizes from 16 to 1024
PY
rm -rf "$L"

echo "==> samples, readme"
cp -r "$REPO/sample_data" "$WORK/$NAME/sample_data"
cp "$HERE/README-bundle.txt" "$WORK/$NAME/README.txt"
cp "$REPO/LICENSE" "$WORK/$NAME/LICENSE.txt" 2>/dev/null || true

echo "==> archive"
# -y keeps the symbolic links (python3, Qt frameworks); permissions are kept
rm -f "$DIST/$NAME.zip"
(cd "$WORK" && zip -q -r -y -9 "$DIST/$NAME.zip" "$NAME")
du -sh "$APP" "$DIST/$NAME.zip"
