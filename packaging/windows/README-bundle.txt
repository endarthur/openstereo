OpenStereo - portable Windows build (64-bit)
=============================================

Nothing needs to be installed: Python, Qt, NumPy and Matplotlib are inside
this folder. Unzip it anywhere (Desktop, Documents, a USB stick) and run

  OpenStereo.exe               start the program
  openstereo-console.bat       start with a console window (shows error messages)

You can also drag a data file onto OpenStereo.exe to open it. Example data
is in the sample_data folder.

Requirements: Windows 10 or 11, 64-bit (x86_64).

Do not move OpenStereo.exe out of this folder: it starts the Python that is
in the "python" subfolder. To have it in the Start menu or on the desktop,
right-click OpenStereo.exe -> "Create shortcut" (or "Pin to Start") and move
the shortcut instead.

The first start can take a few seconds longer, and Windows SmartScreen may
warn that the program is from an unknown publisher (the executable is not
signed): choose "More info" -> "Run anyway".

If the window does not open, run openstereo-console.bat to see the message.
For Qt plugin problems, in a console:
  set QT_DEBUG_PLUGINS=1
  openstereo-console.bat

Plugins: the plugins folder holds the optional parts (seismology,
paleomagnetism). Add a plugin by copying its .py file (or folder) there or
to %APPDATA%\OpenStereo\plugins; see Help -> Plugins.

To remove: delete this folder. Settings are kept in the registry under
HKEY_CURRENT_USER\Software\OpenStereo.
