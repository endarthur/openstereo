#!/bin/sh
# OpenStereo launcher - runs the bundled Python, isolated from the system.
HERE="$(dirname "$(readlink -f "$0")")"
# plugins: the folder next to this launcher (seismology, paleomagnetism, ...)
OPENSTEREO_PLUGIN_PATH="$HERE/plugins${OPENSTEREO_PLUGIN_PATH:+:$OPENSTEREO_PLUGIN_PATH}"
export OPENSTEREO_PLUGIN_PATH
exec "$HERE/python/bin/python3" -I -m openstereo "$@"
