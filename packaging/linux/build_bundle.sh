#!/usr/bin/env bash
# Build a self-contained OpenStereo for Linux x86_64 (no system Python or
# pip packages needed). Result: dist/OpenStereo-<version>-linux-x86_64.tar.xz
#
# The bundle uses python-build-standalone (needs glibc >= 2.17) and
# manylinux_2_28 wheels, so it runs on distributions with glibc >= 2.28
# (Ubuntu 20.04+, Debian 10+, RHEL/Rocky 8+, Fedora 29+, ...).
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
VERSION="$(sed -n 's/^__version__ = "\(.*\)"/\1/p' "$REPO/src/openstereo/__init__.py")"
NAME="OpenStereo-${VERSION}-linux-x86_64"
WORK="${WORK:-$REPO/build/linux}"
DIST="$REPO/dist"
CACHE="${CACHE:-$REPO/build/cache}"

PBS_TAG=20251014
PBS_FILE="cpython-3.12.12+${PBS_TAG}-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz"
PBS_URL="https://github.com/astral-sh/python-build-standalone/releases/download/${PBS_TAG}/${PBS_FILE}"
PBS_SHA256=c74addcd1b033a6e4d60ead3ab47fcc995569027e01d3061c4a934f363c4a0cf

# X11 helper libraries that Qt >= 6.5 needs and that many desktops lack
# (libxcb-cursor0 in particular). Built against old glibc (<= 2.14 symbols,
# libxcb-cursor from Ubuntu 20.04), so they do not raise the glibc requirement.
UBU=http://archive.ubuntu.com/ubuntu/pool
DEBS=(
  "$UBU/universe/x/xcb-util-cursor/libxcb-cursor0_0.1.1-4ubuntu1_amd64.deb c9b5d1ad4af57397b1bd77e0a92750e34419def134c0282a0836ae9efc07cf64"
  "$UBU/main/x/xcb-util-wm/libxcb-icccm4_0.4.1-1.1build3_amd64.deb 9e0e349f3904cd5bc07fea45498c4d03527a5d1178edd78555e84fdbd3793708"
  "$UBU/main/x/xcb-util-image/libxcb-image0_0.4.0-2build1_amd64.deb 6af300eeef5523aa0d8dbfab3a23c1fe7006ecc19f8abdc5c636d734d7bb5287"
  "$UBU/main/x/xcb-util-keysyms/libxcb-keysyms1_0.4.0-1build4_amd64.deb 6c261aae923175b88a032018c530873ffb40f2bf96b045fdda42bd8bc74cb1c3"
  "$UBU/main/x/xcb-util-renderutil/libxcb-render-util0_0.3.9-1build4_amd64.deb 95d895ceb921e38e4edd85555b407b1a0564d8ad097ec7566e261764ce27787b"
  "$UBU/main/x/xcb-util/libxcb-util1_0.4.0-1build3_amd64.deb b6ff05729519514bddcbcd460f8be7e55c986daa5a97ecdc612b2815614194ab"
  "$UBU/main/libx/libxkbcommon/libxkbcommon-x11-0_1.6.0-1build1_amd64.deb 3befe840ce612ddfc0998d8610c6eed295726722a78e75cd08520bbd75065a23"
)

fetch() {  # url sha256 dest
  if [ ! -f "$3" ]; then curl -fsSL -o "$3.part" "$1" && mv "$3.part" "$3"; fi
  echo "$2  $3" | sha256sum -c --quiet -
}

mkdir -p "$CACHE" "$DIST"
rm -rf "$WORK" && mkdir -p "$WORK/$NAME"
B="$WORK/$NAME"

echo "==> Python ${PBS_FILE}"
fetch "$PBS_URL" "$PBS_SHA256" "$CACHE/$PBS_FILE"
tar -xzf "$CACHE/$PBS_FILE" -C "$B"
PY="$B/python/bin/python3"

echo "==> dependencies (pinned in packaging/requirements-bundle.txt)"
"$PY" -m pip install --quiet --no-compile --no-warn-script-location --only-binary=:all: \
      -r "$REPO/packaging/requirements-bundle.txt"
# setuptools reuses build/lib without removing what no longer exists in src/
# (deleted modules, removed plugins): start from a clean build every time
rm -rf "$REPO/build/lib" "$REPO"/build/bdist.* "$REPO"/src/*.egg-info
"$PY" -m pip install --quiet --no-compile --no-warn-script-location --no-deps "$REPO"
# nothing in the package that is not in the source tree (stale files would be loaded, e.g. old plugins)
"$PY" - "$REPO/src/openstereo" "$B/python/lib/python3.12/site-packages/openstereo" <<'PYCHK'
import sys
from pathlib import Path
src, inst = Path(sys.argv[1]), Path(sys.argv[2])
extra = sorted(str(p.relative_to(inst)) for p in inst.rglob("*")
               if p.is_file() and "__pycache__" not in p.parts and not (src / p.relative_to(inst)).exists())
if extra:
    sys.exit("files in the package that are not in src/openstereo: " + ", ".join(extra))
PYCHK

echo "==> X11 helper libraries"
QTLIB="$B/python/lib/python3.12/site-packages/PySide6/Qt/lib"
TMPD="$WORK/debs"; mkdir -p "$TMPD/x"
for entry in "${DEBS[@]}"; do
  url="${entry% *}"; sha="${entry#* }"
  fetch "$url" "$sha" "$CACHE/$(basename "$url")"
  dpkg-deb -x "$CACHE/$(basename "$url")" "$TMPD/x"
done
# copy each library under its soname (dereferenced), as Qt's RUNPATH expects
for f in "$TMPD"/x/usr/lib/x86_64-linux-gnu/*.so.*; do
  soname="$(objdump -p "$f" | awk '/SONAME/{print $2}')"
  [ "$(basename "$f")" = "$soname" ] && cp -L "$f" "$QTLIB/$soname"
done
rm -rf "$TMPD"

echo "==> plugins (visible folder next to the launcher)"
mv "$B/python/lib/python3.12/site-packages/openstereo/plugins" "$B/plugins"

echo "==> pruning"
python3 "$HERE/prune_bundle.py" "$B/python"
"$PY" -m compileall -q -j 0 "$B/python/lib" "$B/plugins" >/dev/null

echo "==> launcher, desktop entry, samples"
install -m 755 "$HERE/openstereo.sh" "$B/openstereo"
install -m 755 "$HERE/install-desktop-entry.sh" "$B/install-desktop-entry.sh"
cp "$REPO/src/openstereo/resources/openstereo.svg" "$B/"
cp -r "$REPO/sample_data" "$B/sample_data"
cp "$HERE/README-bundle.txt" "$B/README.txt"
cp "$REPO/LICENSE" "$B/" 2>/dev/null || true

echo "==> smoke test (offscreen)"
# isolated from the user's settings (disabled plugins) and plugin folder: only the
# bundled plugins, with a throw-away configuration
SMOKE="$(mktemp -d)"
QT_QPA_PLATFORM=offscreen XDG_CONFIG_HOME="$SMOKE" XDG_DATA_HOME="$SMOKE" OPENSTEREO_PLUGIN_PATH="$B/plugins" \
  "$B/python/bin/python3" -I -c "
import openstereo.gui.main_window as m
from PySide6.QtWidgets import QApplication
a = QApplication([])
w = m.MainWindow()
bad = [(i.name, i.status, i.error) for i in w.plugins if i.status != 'loaded']
assert not bad, 'plugins not loaded: ' + repr(bad)
assert {'focal', 'paleomag'} <= set(w.panels), list(w.panels)
print('GUI ok, plugins:', ', '.join(i.name for i in w.plugins))"
rm -rf "$SMOKE"

echo "==> archive"
tar -C "$WORK" -cJf "$DIST/$NAME.tar.xz" "$NAME"
du -sh "$B" "$DIST/$NAME.tar.xz"
