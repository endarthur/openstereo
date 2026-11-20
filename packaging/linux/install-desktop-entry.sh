#!/bin/sh
# Adds OpenStereo to the applications menu of the current user.
HERE="$(dirname "$(readlink -f "$0")")"
DEST="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
mkdir -p "$DEST"
cat > "$DEST/openstereo.desktop" <<EOD
[Desktop Entry]
Type=Application
Name=OpenStereo
Comment=Stereonet analysis for structural geology
Exec="$HERE/openstereo" %F
Icon=$HERE/openstereo.svg
Terminal=false
Categories=Science;Geology;Education;
MimeType=text/plain;text/csv;
EOD
echo "Installed $DEST/openstereo.desktop"
