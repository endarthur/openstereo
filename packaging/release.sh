#!/usr/bin/env bash
# Deliver a version: tests, commit, Linux package (and optionally Windows and
# macOS), tag, source zip, then move on to the next version.
#
#   bash packaging/release.sh 3.0.0a32 "Commit message of the changes"
#   bash packaging/release.sh 3.0.0a32 "Commit message" --windows   # also the Windows .zip
#   bash packaging/release.sh 3.0.0a32 "Commit message" --macos     # also the macOS .zip (arm64 and x86_64)
#   bash packaging/release.sh 3.0.0a32 "Commit message" --all       # Linux, Windows and macOS
#
# Steps (stops at the first error; nothing is overwritten):
#   1. the version given is written to src/openstereo/__init__.py and
#      pyproject.toml if they have another one (normally they already have it:
#      the previous delivery moved the code to it);
#      CITATION.cff gets this version and today's date;
#   2. the whole test suite (python -m pytest -q) must pass;
#   3. commit of all changes with the message given (skipped if nothing changed;
#      if a later step fails, run the script again: the commit is not repeated);
#   4. packaging/linux/build_bundle.sh (and packaging/windows/build_bundle.sh,
#      packaging/macos/build_bundle.sh arm64 and x86_64);
#   5. tag v<version> (stops if it already exists);
#   6. ../historico-zips/openstereo-<version>-src.zip from the tag and the
#      package(s) moved to ../releases/;
#   7. version raised to the next alpha (aNN+1) in both files and committed.
# No push and no GitHub release: those are done separately, only when asked.
set -euo pipefail

USAGE="usage: bash packaging/release.sh <version, e.g. 3.0.0a32> \"<commit message>\" [--windows] [--macos] [--all]"
if [ $# -lt 2 ]; then
  echo "$USAGE" >&2
  exit 2
fi
V="$1"
MSG="$2"
WINDOWS=0
MACOS=0
for opt in "${@:3}"; do
  case "$opt" in
    --windows) WINDOWS=1 ;;
    --macos) MACOS=1 ;;
    --all) WINDOWS=1; MACOS=1 ;;
    *) echo "unknown option '$opt'"; echo "$USAGE" >&2; exit 2 ;;
  esac
done
MAC_ARCHS=(arm64 x86_64)

STEP="start"
trap 'echo; echo "*** release.sh STOPPED at step: $STEP (see the messages above). Nothing after this step was done." >&2' ERR

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
ZIPS="$REPO/../historico-zips"
RELEASES="$REPO/../releases"
INIT=src/openstereo/__init__.py

[[ "$V" =~ ^([0-9]+\.[0-9]+\.[0-9]+a)([0-9]+)$ ]] || { echo "version must look like 3.0.0a32, got '$V'" >&2; exit 2; }
NEXT="${BASH_REMATCH[1]}$((BASH_REMATCH[2] + 1))"
[ -d "$ZIPS" ] && [ -d "$RELEASES" ] || { echo "missing ../historico-zips or ../releases" >&2; exit 1; }
if git rev-parse -q --verify "refs/tags/v$V" >/dev/null; then
  echo "tag v$V already exists: choose another version" >&2; exit 1
fi
[ -e "$ZIPS/openstereo-$V-src.zip" ] && { echo "$ZIPS/openstereo-$V-src.zip already exists" >&2; exit 1; }
[ -e "$RELEASES/OpenStereo-$V-linux-x86_64.tar.xz" ] && { echo "the Linux package of $V is already in releases/" >&2; exit 1; }
if [ "$WINDOWS" = 1 ] && [ -e "$RELEASES/OpenStereo-$V-windows-x86_64.zip" ]; then
  echo "the Windows package of $V is already in releases/" >&2; exit 1
fi
if [ "$MACOS" = 1 ]; then
  for a in "${MAC_ARCHS[@]}"; do
    [ -e "$RELEASES/OpenStereo-$V-macos-$a.zip" ] && { echo "the macOS $a package of $V is already in releases/" >&2; exit 1; }
  done
fi

current() { sed -n 's/^__version__ = "\(.*\)"/\1/p' "$INIT"; }
setversion() {
  sed -i "s/^__version__ = \".*\"/__version__ = \"$1\"/" "$INIT"
  sed -i "0,/^version = \".*\"/s//version = \"$1\"/" pyproject.toml
  [ "$(current)" = "$1" ] && grep -q "^version = \"$1\"" pyproject.toml \
    || { echo "could not set the version to $1" >&2; exit 1; }
}

echo "==> version $V (next: $NEXT)"
if [ "$(current)" != "$V" ] || ! grep -q "^version = \"$V\"" pyproject.toml; then
  echo "    code had $(current): setting $V in $INIT and pyproject.toml"
  setversion "$V"
fi

# CITATION.cff cites the version being delivered (GitHub "Cite this repository")
if [ -f CITATION.cff ]; then
  sed -i -e "s/^version: .*/version: $V/" -e "s/^date-released: .*/date-released: $(date +%F)/" CITATION.cff
  grep -q "^version: $V$" CITATION.cff || { echo "could not set the version in CITATION.cff" >&2; exit 1; }
fi

STEP="tests"; echo "==> tests"
python -m pytest -q

STEP="commit"; echo "==> commit"
git add -A
if git diff --cached --quiet; then
  echo "    nothing to commit"
else
  git commit -q -m "$MSG"
  git log -1 --oneline
fi

STEP="Linux package"; echo "==> Linux package"
bash packaging/linux/build_bundle.sh
if [ "$WINDOWS" = 1 ]; then
  STEP="Windows package"; echo "==> Windows package"
  bash packaging/windows/build_bundle.sh
fi
if [ "$MACOS" = 1 ]; then
  for a in "${MAC_ARCHS[@]}"; do
    STEP="macOS $a package"; echo "==> macOS $a package"
    bash packaging/macos/build_bundle.sh "$a"
  done
fi

STEP="tag, source zip, releases"; echo "==> tag v$V, source zip, packages to releases/"
git tag "v$V"
git archive --format=zip --prefix=openstereo/ -o "$ZIPS/openstereo-$V-src.zip" "v$V"
mv -n "dist/OpenStereo-$V-linux-x86_64.tar.xz" "$RELEASES/"
if [ "$WINDOWS" = 1 ]; then
  mv -n "dist/OpenStereo-$V-windows-x86_64.zip" "$RELEASES/"
fi
if [ "$MACOS" = 1 ]; then
  for a in "${MAC_ARCHS[@]}"; do
    mv -n "dist/OpenStereo-$V-macos-$a.zip" "$RELEASES/"
  done
fi

STEP="next version"; echo "==> next version $NEXT"
setversion "$NEXT"
git commit -q -am "Bump version to $NEXT"

echo
echo "Done: v$V tagged; $(ls "$RELEASES" | grep -F -- "-$V-" | tr '\n' ' ')in releases/;"
echo "      source in historico-zips/openstereo-$V-src.zip; code now at $NEXT."
