"""Remove what OpenStereo does not need from a bundled Python tree.

Usage: python3 prune_bundle.py <bundle>/python

This automates the clean-up that had to be done by hand in 2010: tests,
examples, documentation, headers, unused GUI toolkits, unused Qt modules
and plugins. Qt libraries are kept by dependency closure (ELF NEEDED
entries) starting from the PySide6 modules OpenStereo imports and the
platform plugins, so nothing that is actually used can be removed.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

PY = "python3.12"
KEEP_PYSIDE_MODULES = {"QtCore", "QtGui", "QtWidgets", "QtDBus", "QtSvg"}  # QtSvg: imported by matplotlib
KEEP_PLUGIN_DIRS = {
    "platforms", "platformthemes", "platforminputcontexts", "xcbglintegrations", "imageformats",
    "iconengines", "styles", "wayland-shell-integration", "wayland-decoration-client",
    "wayland-graphics-integration-client", "egldeviceintegrations",
}
DROP_PLATFORM_PLUGINS = {"libqvnc.so", "libqlinuxfb.so", "libqvkkhrdisplay.so", "libqeglfs.so",
                         "libqminimalegl.so"}


def keep_qtbase_translations(folder, rm):
    """Keep only Qt's own texts (qtbase_*.qm: OK, Cancel, ...) used by the
    translated interface; the rest (Designer, Assistant, ...) is not needed."""
    if folder.exists():
        for p in folder.iterdir():
            if not (p.name.startswith("qtbase_") and p.suffix == ".qm"):
                rm(p)


def rm(p: Path):
    if p.is_symlink() or p.is_file():
        p.unlink()
    elif p.is_dir():
        shutil.rmtree(p)


def needed(lib: Path) -> list[str]:
    out = subprocess.run(["objdump", "-p", str(lib)], capture_output=True, text=True, check=True).stdout
    return [ln.split()[1] for ln in out.splitlines() if ln.strip().startswith("NEEDED")]


def main(root: Path):
    lib = root / "lib"
    std = lib / PY
    sp = std / "site-packages"
    assert sp.is_dir(), f"{sp} not found"

    # ---------------------------------------------------------- python itself
    for name in ("test", "idlelib", "tkinter", "turtledemo", "ensurepip", "lib2to3", "pydoc_data",
                 "config-3.12-x86_64-linux-gnu"):
        rm(std / name)
    for p in (std / "lib-dynload").glob("_tkinter*"):
        rm(p)
    for pat in ("tcl*", "tk*", "itcl*", "thread*", "libtcl*", "libtk*", "pkgconfig", "Tix*"):
        for p in lib.glob(pat):
            rm(p)
    rm(root / "include")
    rm(root / "share")
    for p in (root / "bin").iterdir():
        if p.name not in ("python3", "python3.12", "python"):
            rm(p)
    for p in list(sp.glob("pip*")):
        rm(p)

    # ---------------------------------------------------------- PySide6
    ps = sp / "PySide6"
    for p in ps.iterdir():
        stem = p.name.split(".")[0]
        if p.suffix == ".so" and p.name.startswith("Qt") and stem not in KEEP_PYSIDE_MODULES:
            rm(p)
        elif p.suffix == ".pyi":
            rm(p)
        elif p.is_file() and p.suffix == "" and p.stat().st_mode & 0o111:
            rm(p)  # designer, assistant, linguist, lupdate, ... executables
    for name in ("include", "typesystems", "glue", "scripts", "examples", "doc"):
        if (ps / name).exists():
            rm(ps / name)
    qt = ps / "Qt"
    for name in ("qml", "metatypes", "libexec", "resources/qtwebengine", "mkspecs", "modules"):
        if (qt / name).exists():
            rm(qt / name)
    keep_qtbase_translations(qt / "translations", rm)
    plugins = qt / "plugins"
    for d in plugins.iterdir():
        if d.name not in KEEP_PLUGIN_DIRS:
            rm(d)
    for name in DROP_PLATFORM_PLUGINS:
        rm(plugins / "platforms" / name)
    for d in ("egldeviceintegrations", "platforminputcontexts/libqtvirtualkeyboardplugin.so"):
        rm(plugins / d)

    # plugins shipped in PySide6-Essentials that need Qt modules from the
    # Addons wheel (Pdf, VirtualKeyboard, ...) cannot load anyway
    qtlib = qt / "lib"
    for f in list(plugins.rglob("*.so")):
        if any(n.startswith("libQt6") and not (qtlib / n).exists() for n in needed(f)):
            print("  dropping unusable plugin", f.relative_to(plugins))
            rm(f)

    # dependency closure of the Qt libraries
    available = {p.name: p for p in qtlib.iterdir()}
    roots = [p for p in ps.glob("Qt*.so")] + list(plugins.rglob("*.so"))
    roots += list((sp / "shiboken6").glob("*.so*"))
    keep: set[str] = set()
    todo = list(roots)
    while todo:
        f = todo.pop()
        for n in needed(f):
            if n in available and n not in keep:
                keep.add(n)
                todo.append(available[n])
    keep |= {available[n].resolve().name for n in list(keep) if available[n].is_symlink()}
    for name, p in available.items():
        if name not in keep:
            rm(p)
    dangling = [p.name for p in qtlib.iterdir() if p.is_symlink() and not p.exists()]
    assert not dangling, f"dangling library links: {dangling}"
    # plugins whose dependencies were removed would fail to load -> verify
    for f in plugins.rglob("*.so"):
        missing = [n for n in needed(f) if n.startswith("libQt6") and not (qtlib / n).exists()]
        assert not missing, f"{f} needs removed {missing}"

    # ---------------------------------------------------------- matplotlib / numpy / others
    mpl = sp / "matplotlib"
    for pat in ("backends/web_backend", "backends/_backend_tk.py", "backends/backend_tk*.py",
                "backends/backend_gtk*.py", "backends/_backend_gtk.py", "backends/backend_wx*.py",
                "backends/backend_macosx.py", "backends/backend_nbagg.py", "backends/backend_webagg*.py",
                "backends/_tkagg*.so", "mpl-data/sample_data", "mpl-data/images/*.pdf"):
        for p in mpl.glob(pat):
            rm(p)
    for p in list(sp.rglob("tests")):
        if p.is_dir():
            rm(p)
    for pat in ("*.pyi", "*.pxd", "*.c", "*.h", "*.cpp"):
        for p in sp.rglob(pat):
            rm(p)
    for p in sp.rglob("_core/include"):
        rm(p)
    for p in list(root.rglob("__pycache__")):
        rm(p)

    # The python executable of python-build-standalone is statically linked;
    # libpython is only needed to embed Python in other programs.
    exe_needs = needed(root / "bin" / "python3.12")
    assert not any(n.startswith("libpython") for n in exe_needs), exe_needs
    for p in lib.glob("libpython3*"):
        rm(p)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
