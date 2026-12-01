#!/bin/sh
# OpenStereo launcher (OpenStereo.app/Contents/MacOS/OpenStereo): runs the
# bundled Python, isolated from any Python installed on the Mac. The
# interpreter sits next to this script, so macOS shows it as OpenStereo.
HERE="$(cd "$(dirname "$0")" && pwd -P)"
# plugins: Contents/Resources/plugins (seismology, paleomagnetism, ...)
OPENSTEREO_PLUGIN_PATH="$HERE/../Resources/plugins${OPENSTEREO_PLUGIN_PATH:+:$OPENSTEREO_PLUGIN_PATH}"
export OPENSTEREO_PLUGIN_PATH
# very old macOS versions pass a process serial number (-psn_...) to apps
for a in "$@"; do
  shift
  case "$a" in -psn_*) ;; *) set -- "$@" "$a" ;; esac
done
exec "$HERE/python3.12" -I -m openstereo "$@"
