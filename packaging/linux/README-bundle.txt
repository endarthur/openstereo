OpenStereo - portable Linux build (x86_64)
==========================================

Nothing needs to be installed: Python, Qt, NumPy and Matplotlib are inside
this folder.

  ./openstereo                      start the program
  ./openstereo sample_data/tocher.txt   start and open a file
  ./install-desktop-entry.sh        add OpenStereo to your applications menu

Requirements: x86_64 Linux with glibc >= 2.28 (Ubuntu 20.04+, Debian 10+,
Fedora 29+, RHEL/Rocky 8+) and an X11 or Wayland desktop.

If the window does not open, run from a terminal to see the message.
On Wayland you can force X11 with:  QT_QPA_PLATFORM=xcb ./openstereo
For Qt plugin problems:             QT_DEBUG_PLUGINS=1 ./openstereo

Plugins: the plugins folder holds the optional parts (seismology,
paleomagnetism). Add a plugin by copying its .py file (or folder) there or
to ~/.local/share/OpenStereo/plugins; see Help -> Plugins.

To remove: delete this folder (and ~/.local/share/applications/openstereo.desktop).

Mouse cursor too small? On X11 OpenStereo uses the size of the cursor your
desktop is showing when it starts; otherwise it reads the Cinnamon, GNOME,
MATE, KDE or Xfce settings. If it is still wrong, choose a size in
View -> Mouse cursor size (applies at next start), or for one run:
                                    XCURSOR_SIZE=64 ./openstereo
Diagnostics:                        ./python/bin/python3 -I -m openstereo.gui.desktop
