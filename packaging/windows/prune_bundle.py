"""Remove what OpenStereo does not need from a bundled Windows Python tree
and check that every DLL the remaining binaries import can be found.

Usage: python3 prune_bundle.py <bundle>/python

Runs on Linux (cross-build); reads PE import tables with `objdump -p`.
Qt DLLs are kept by dependency closure starting from the PySide6 modules
OpenStereo imports and the plugins it may load, as in packaging/linux.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

KEEP_PYSIDE_MODULES = {"QtCore", "QtGui", "QtWidgets", "QtSvg"}  # QtSvg: imported by matplotlib
KEEP_PLUGIN_DIRS = {"platforms", "styles", "imageformats", "iconengines"}
DROP_PLUGINS = {"platforms/qdirect2d.dll", "imageformats/qpdf.dll"}
# Microsoft C/C++ runtime shipped with PySide6/shiboken6 (redistributable)
MSVC_RUNTIME = {"msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll", "msvcp140_codecvt_ids.dll",
                "vcruntime140.dll", "vcruntime140_1.dll", "concrt140.dll"}
# DLLs that come with every Windows 10/11 installation
SYSTEM_DLLS = {
    "kernel32.dll", "user32.dll", "gdi32.dll", "advapi32.dll", "shell32.dll", "ole32.dll",
    "oleaut32.dll", "comdlg32.dll", "comctl32.dll", "ws2_32.dll", "winmm.dll", "version.dll",
    "imm32.dll", "dwmapi.dll", "uxtheme.dll", "shlwapi.dll", "crypt32.dll", "bcrypt.dll",
    "netapi32.dll", "userenv.dll", "secur32.dll", "mpr.dll", "dxgi.dll", "d3d9.dll", "d3d11.dll",
    "d3d12.dll", "dcomp.dll", "d2d1.dll", "dwrite.dll", "opengl32.dll", "setupapi.dll",
    "authz.dll", "wtsapi32.dll", "iphlpapi.dll", "dnsapi.dll", "rpcrt4.dll", "ntdll.dll",
    "msimg32.dll", "winspool.drv", "shcore.dll", "cfgmgr32.dll", "dbghelp.dll", "psapi.dll",
    "propsys.dll", "wininet.dll", "winhttp.dll", "normaliz.dll", "msvcrt.dll", "cabinet.dll",
    "msi.dll", "rpcrt4.dll", "wldap32.dll", "glu32.dll", "hid.dll", "powrprof.dll",
    "runtimeobject.dll", "d3dcompiler_47.dll", "wevtapi.dll", "netutils.dll", "ncrypt.dll",
    "dwrite.dll", "userenv.dll", "oleacc.dll", "shlwapi.dll", "winhttp.dll", "mf.dll",
    "mfplat.dll", "dxva2.dll", "comsupp.dll", "wintrust.dll", "credui.dll", "uiautomationcore.dll",
}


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


def imports(f: Path) -> list[str]:
    out = subprocess.run(["objdump", "-p", str(f)], capture_output=True, text=True, check=True).stdout
    return [ln.split("DLL Name:")[1].strip().lower() for ln in out.splitlines() if "DLL Name:" in ln]


def is_system(name: str) -> bool:
    return name in SYSTEM_DLLS or name.startswith(("api-ms-win-", "ext-ms-win-"))


def main(root: Path):
    lib = root / "Lib"
    sp = lib / "site-packages"
    assert (root / "pythonw.exe").is_file() and sp.is_dir(), f"{root} is not a Windows Python tree"

    # ---------------------------------------------------------- python itself
    for name in ("test", "idlelib", "tkinter", "turtledemo", "ensurepip", "lib2to3", "pydoc_data"):
        rm(lib / name)
    for name in ("tcl", "include", "libs", "Scripts"):
        rm(root / name)
    for pat in ("_tkinter.pyd", "tcl*.dll", "tk*.dll", "_test*.pyd", "_ctypes_test.pyd", "xxlimited*.pyd"):
        for p in (root / "DLLs").glob(pat):
            rm(p)
    for p in list(sp.glob("pip*")) + [sp / "bin", sp / "share"]:
        rm(p)  # bin/: Linux entry-point scripts written by pip --target

    # ---------------------------------------------------------- PySide6
    ps = sp / "PySide6"
    for p in ps.iterdir():
        stem = p.name.split(".")[0]
        if p.suffix == ".pyd" and p.name.startswith("Qt") and stem not in KEEP_PYSIDE_MODULES:
            rm(p)
        elif p.suffix in (".pyi", ".exe", ".lib"):
            rm(p)  # stubs, designer/assistant/linguist/uic/rcc ..., import libraries
    for name in ("include", "typesystems", "glue", "scripts", "examples", "doc", "qml",
                 "metatypes", "resources", "opengl32sw.dll"):
        rm(ps / name)
    keep_qtbase_translations(ps / "translations", rm)
    plugins = ps / "plugins"
    for d in plugins.iterdir():
        if d.name not in KEEP_PLUGIN_DIRS:
            rm(d)
    for name in DROP_PLUGINS:
        rm(plugins / name)
    for p in (sp / "shiboken6").glob("*.pyi"):
        rm(p)
    for p in (sp / "shiboken6").glob("*.lib"):
        rm(p)

    # dependency closure of the DLLs in the PySide6 folder
    available = {p.name.lower(): p for p in ps.glob("*.dll")}
    roots = list(ps.glob("Qt*.pyd")) + list(plugins.rglob("*.dll")) + list((sp / "shiboken6").glob("*.pyd"))
    keep: set[str] = set(MSVC_RUNTIME)
    todo = list(roots)
    while todo:
        f = todo.pop()
        for n in imports(f):
            if n in available and n not in keep:
                keep.add(n)
                todo.append(available[n])
    for name, p in available.items():
        if name not in keep:
            rm(p)

    # The C++ runtime must be found by every extension module (matplotlib,
    # kiwisolver, contourpy, pillow) even on PCs without the VC++
    # redistributable: put it next to python.exe (the application directory).
    for name in MSVC_RUNTIME:
        if not (root / name).exists():
            shutil.copy2(ps / name, root / name)

    # ---------------------------------------------------------- matplotlib / numpy / others
    mpl = sp / "matplotlib"
    for pat in ("backends/web_backend", "backends/_backend_tk.py", "backends/backend_tk*.py",
                "backends/backend_gtk*.py", "backends/_backend_gtk.py", "backends/backend_wx*.py",
                "backends/backend_macosx.py", "backends/backend_nbagg.py", "backends/backend_webagg*.py",
                "backends/_tkagg*.pyd", "mpl-data/sample_data", "mpl-data/images/*.pdf"):
        for p in mpl.glob(pat):
            rm(p)
    for p in list(sp.rglob("tests")):
        if p.is_dir():
            rm(p)
    for pat in ("*.pyi", "*.pxd", "*.c", "*.h", "*.cpp", "*.lib"):
        for p in sp.rglob(pat):
            rm(p)
    for p in sp.rglob("_core/include"):
        rm(p)
    for p in list(root.rglob("__pycache__")):
        rm(p)

    # ---------------------------------------------------------- import check
    # A DLL is found if it is next to the importing file, in the application
    # directory (python/), in the PySide6/shiboken6/numpy.libs folders (added
    # with os.add_dll_directory by those packages), or part of Windows.
    search = [root, ps, sp / "shiboken6", sp / "numpy.libs", root / "DLLs"]
    missing = {}
    for f in [*root.rglob("*.pyd"), *root.rglob("*.dll"), *root.glob("*.exe")]:
        names = {p.name.lower() for d in [f.parent, *search] for p in d.glob("*.dll")}
        bad = [n for n in imports(f) if n not in names and not is_system(n)]
        if bad:
            missing[str(f.relative_to(root))] = bad
    assert not missing, f"unresolved DLL imports: {missing}"


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
