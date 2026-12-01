OpenStereo for macOS
====================

Nothing needs to be installed: Python, Qt, NumPy and Matplotlib are inside
OpenStereo.app. Requires macOS 12 (Monterey) or later. There are two
downloads: "macos-arm64" for Apple Silicon Macs (M1 and later) and
"macos-x86_64" for Intel Macs (Apple menu > About This Mac shows which).

Installing
----------

1. Drag OpenStereo.app to the Applications folder.
2. The first time only: OpenStereo is free software and is not signed with a
   paid Apple developer certificate, so macOS blocks it ("Apple could not
   verify..." or "cannot be opened"). Open the Terminal app and run

       xattr -dr com.apple.quarantine /Applications/OpenStereo.app

   This removes the "downloaded from the internet" mark from the app and
   everything inside it (Python and Qt included). Then open OpenStereo as
   usual.

   Without the Terminal: try to open OpenStereo, click Done, then go to
   System Settings > Privacy & Security and click "Open Anyway" next to the
   message about OpenStereo. If macOS then complains about another file
   inside the app (python3.12, a .so or .dylib file), use the Terminal
   command above: it clears all of them at once.

Sample data: the sample_data folder next to the app (the same files are in
Help > Sample data).

Plugins: OpenStereo.app/Contents/Resources/plugins holds the optional parts
(seismology, paleomagnetism, kinematic analysis, OpenStereo 2 projects).
Add your own plugins to ~/Library/Application Support/OpenStereo/plugins
(see Help > Plugins for the folders searched).

If the window does not open, run it from the Terminal to see the message:

    /Applications/OpenStereo.app/Contents/MacOS/OpenStereo

To remove: delete OpenStereo.app.
