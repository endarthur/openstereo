#!/bin/sh
# OpenStereo launcher - runs the bundled Python, isolated from the system.
HERE="$(dirname "$(readlink -f "$0")")"
exec "$HERE/python/bin/python3" -I -m openstereo "$@"
