#!/usr/bin/env bash
# Build a portable OpenStereo for Windows x86_64 (a folder with OpenStereo.exe,
# no installer), cross-built on Linux. Result:
#   dist/OpenStereo-<version>-windows-x86_64.zip
#
# Uses python-build-standalone for Windows, win_amd64 wheels from PyPI (same
# pinned versions as the Linux bundle) and a small C launcher compiled with
# zig (pip install ziglang). Needs: curl, objdump (binutils), rsvg-convert,
# python3 with Pillow and ziglang, zip.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
VERSION="$(sed -n 's/^__version__ = "\(.*\)"/\1/p' "$REPO/src/openstereo/__init__.py")"
NAME="OpenStereo-${VERSION}-windows-x86_64"
WORK="${WORK:-$REPO/build/windows}"
DIST="$REPO/dist"
CACHE="${CACHE:-$REPO/build/cache}"

PBS_TAG=20251014
PBS_URL="https://github.com/astral-sh/python-build-standalone/releases/download/${PBS_TAG}"
PBS_WIN="cpython-3.12.12+${PBS_TAG}-x86_64-pc-windows-msvc-install_only_stripped.tar.gz"
PBS_WIN_SHA256=3c8b9b10a933909c98b9916297e2093b24a9c2abaa23df1c2622c2bfe052cb94
# Linux Python of the same version, only to precompile the .pyc files
PBS_LIN="cpython-3.12.12+${PBS_TAG}-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz"
PBS_LIN_SHA256=c74addcd1b033a6e4d60ead3ab47fcc995569027e01d3061c4a934f363c4a0cf

fetch() {  # url sha256 dest
  if [ ! -f "$3" ]; then curl -fsSL -o "$3.part" "$1" && mv "$3.part" "$3"; fi
  echo "$2  $3" | sha256sum -c --quiet -
}

mkdir -p "$CACHE" "$DIST"
rm -rf "$WORK" && mkdir -p "$WORK/$NAME"
B="$WORK/$NAME"
SP="$B/python/Lib/site-packages"

echo "==> Python ${PBS_WIN}"
fetch "$PBS_URL/$PBS_WIN" "$PBS_WIN_SHA256" "$CACHE/$PBS_WIN"
tar -xzf "$CACHE/$PBS_WIN" -C "$B"

echo "==> dependencies (win_amd64 wheels pinned in packaging/requirements-bundle.txt)"
WINPIP=(--quiet --no-compile --no-warn-script-location --disable-pip-version-check
        --target "$SP" --platform win_amd64 --python-version 3.12 --implementation cp --abi cp312
        --only-binary=:all:)
python3 -m pip install "${WINPIP[@]}" -r "$REPO/packaging/requirements-bundle.txt"
# setuptools reuses build/lib without removing what no longer exists in src/
# (deleted modules, removed plugins): start from a clean build every time
rm -rf "$REPO/build/lib" "$REPO"/build/bdist.* "$REPO"/src/*.egg-info
rm -rf "$WORK/wheel" && python3 -m pip wheel --quiet --no-deps -w "$WORK/wheel" "$REPO"
python3 -m pip install "${WINPIP[@]}" --no-deps --upgrade "$WORK/wheel"/openstereo-*.whl
python3 - "$REPO/src/openstereo" "$SP/openstereo" <<'PYCHK'
import sys
from pathlib import Path
src, inst = Path(sys.argv[1]), Path(sys.argv[2])
extra = sorted(str(p.relative_to(inst)) for p in inst.rglob("*")
               if p.is_file() and "__pycache__" not in p.parts and not (src / p.relative_to(inst)).exists())
if extra:
    sys.exit("files in the package that are not in src/openstereo: " + ", ".join(extra))
PYCHK

echo "==> plugins (visible folder next to OpenStereo.exe)"
mv "$SP/openstereo/plugins" "$B/plugins"

echo "==> pruning"
python3 "$HERE/prune_bundle.py" "$B/python"

echo "==> precompiling (.pyc for CPython 3.12)"
fetch "$PBS_URL/$PBS_LIN" "$PBS_LIN_SHA256" "$CACHE/$PBS_LIN"
rm -rf "$WORK/py312" && mkdir -p "$WORK/py312" && tar -xzf "$CACHE/$PBS_LIN" -C "$WORK/py312"
"$WORK/py312/python/bin/python3" -I -m compileall -q -j 0 "$B/python/Lib" "$B/plugins" >/dev/null

echo "==> launcher OpenStereo.exe"
L="$WORK/launcher"; mkdir -p "$L"
for s in 16 24 32 48 64 128 256; do
  rsvg-convert -w $s -h $s "$REPO/src/openstereo/resources/openstereo.svg" -o "$L/icon$s.png"
done
python3 - "$L" <<'PY'
import sys
from pathlib import Path
from PIL import Image
d = Path(sys.argv[1])
sizes = [16, 24, 32, 48, 64, 128, 256]
Image.open(d / "icon256.png").save(d / "openstereo.ico", sizes=[(s, s) for s in sizes],
                                   append_images=[Image.open(d / f"icon{s}.png") for s in sizes[:-1]])
PY
VERNUM="$(echo "$VERSION" | sed -E 's/^([0-9]+)\.([0-9]+)\.([0-9]+)a([0-9]+)$/\1,\2,\3,\4/')"
sed -e "s/@VERSION@/$VERSION/g" -e "s/@VERNUM@/$VERNUM/g" "$HERE/openstereo.rc.in" > "$L/openstereo.rc"
cp "$HERE/launcher.c" "$L/"
(cd "$L" && python3 -m ziglang cc -target x86_64-windows-gnu -municode -Os -s -Wl,--subsystem,windows \
     -o OpenStereo.exe launcher.c openstereo.rc)
cp "$L/OpenStereo.exe" "$B/"

echo "==> console launcher, samples, readme"
cp "$HERE/openstereo-console.bat" "$B/"
cp "$L/openstereo.ico" "$B/"
cp -r "$REPO/sample_data" "$B/sample_data"
cp "$HERE/README-bundle.txt" "$B/README.txt"
cp "$REPO/LICENSE" "$B/LICENSE.txt" 2>/dev/null || true

echo "==> archive"
rm -f "$DIST/$NAME.zip"
(cd "$WORK" && zip -q -r -9 "$DIST/$NAME.zip" "$NAME")
du -sh "$B" "$DIST/$NAME.zip"
