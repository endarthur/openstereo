"""Remove what OpenStereo does not need from the Python tree of a macOS
OpenStereo.app, keep one architecture and check every library reference.

Usage: python3 prune_bundle.py <OpenStereo.app>/Contents <arm64|x86_64>

Runs on Linux (cross-build): Mach-O load commands are read here, in Python,
since binutils does not read Mach-O. Steps, as for packaging/linux and
packaging/windows:

* unused parts of Python, PySide6, matplotlib and others are removed;
* universal2 files (PySide6, shiboken6, fonttools) are thinned to the
  architecture of the bundle (each slice keeps its own code signature);
* Qt frameworks are kept by dependency closure (LC_LOAD_DYLIB entries)
  starting from the PySide6 modules OpenStereo imports and the plugins it
  may load;
* the check fails if a library referenced by any remaining binary is
  neither in the bundle nor a macOS system library, if a binary lacks the
  architecture, needs a newer macOS than ``MIN_MACOS``, or (arm64) has no
  code signature, which Apple Silicon requires even ad hoc.

Layout (python-build-standalone with Contents/ as the prefix): the
interpreter is Contents/MacOS/python3.12 and loads
@executable_path/../lib/libpython3.12.dylib; the standard library is
Contents/lib/python3.12.
"""
from __future__ import annotations

import shutil
import struct
import sys
from pathlib import Path

PY = "python3.12"
MIN_MACOS = (12, 0)  # PySide6 6.9 wheels are macosx_12_0
KEEP_PYSIDE_MODULES = {"QtCore", "QtGui", "QtWidgets", "QtDBus", "QtSvg"}  # QtSvg: imported by matplotlib
KEEP_PLUGIN_DIRS = {"platforms", "styles", "imageformats", "iconengines", "platforminputcontexts"}
# (the offscreen platform stays: scripts and checks with QT_QPA_PLATFORM=offscreen)
DROP_PLUGINS = {"platforms/libqminimal.dylib", "imageformats/libqpdf.dylib",
                "platforminputcontexts/libqtvirtualkeyboardplugin.dylib"}
SYSTEM_PREFIXES = ("/usr/lib/", "/System/Library/")

CPU = {"arm64": 0x0100000C, "x86_64": 0x01000007}
MH_MAGIC_64 = 0xFEEDFACF
FAT_MAGIC = 0xCAFEBABE
LC_LOAD_DYLIB, LC_LOAD_WEAK_DYLIB, LC_REEXPORT_DYLIB, LC_RPATH = 0xC, 0x80000018, 0x8000001F, 0x8000001C
LC_CODE_SIGNATURE, LC_BUILD_VERSION, LC_VERSION_MIN_MACOSX = 0x1D, 0x32, 0x24


# ---------------------------------------------------------------- Mach-O
def kind(path: Path) -> str | None:
    """'thin', 'fat' or None (not Mach-O)."""
    if path.is_symlink() or not path.is_file() or path.stat().st_size < 64:
        return None
    with open(path, "rb") as fh:
        head = fh.read(8)
    if struct.unpack("<I", head[:4])[0] == MH_MAGIC_64:
        return "thin"
    magic, n = struct.unpack(">II", head)
    if magic == FAT_MAGIC and 0 < n < 10:  # (java .class files share the magic, with a large second word)
        return "fat"
    return None


def thin(path: Path, arch: str) -> None:
    """Replace a universal file by its slice for ``arch`` (fails if absent)."""
    b = path.read_bytes()
    _, n = struct.unpack(">II", b[:8])
    for i in range(n):
        cpu, _sub, off, size, _align = struct.unpack(">iiIII", b[8 + 20 * i:28 + 20 * i])
        if cpu == CPU[arch]:
            mode = path.stat().st_mode
            path.write_bytes(b[off:off + size])
            path.chmod(mode)
            return
    raise SystemExit(f"{path}: no {arch} slice in this universal file")


def load_commands(path: Path) -> dict:
    """cpu, dylibs (LC_LOAD/WEAK/REEXPORT_DYLIB), rpaths, signed, minos of a thin 64-bit Mach-O."""
    b = path.read_bytes()
    cpu, _sub, _ftype, ncmds, _size, _flags, _res = struct.unpack("<iiIIIII", b[4:32])
    out = {"cpu": cpu, "dylibs": [], "rpaths": [], "signed": False, "minos": None}
    off = 32
    for _ in range(ncmds):
        cmd, cs = struct.unpack("<II", b[off:off + 8])
        if cmd in (LC_LOAD_DYLIB, LC_LOAD_WEAK_DYLIB, LC_REEXPORT_DYLIB, LC_RPATH):
            so = struct.unpack("<I", b[off + 8:off + 12])[0]
            s = b[off + so:off + cs].split(b"\0")[0].decode()
            out["rpaths" if cmd == LC_RPATH else "dylibs"].append((s, cmd == LC_LOAD_WEAK_DYLIB))
        elif cmd == LC_CODE_SIGNATURE:
            out["signed"] = True
        elif cmd in (LC_BUILD_VERSION, LC_VERSION_MIN_MACOSX):
            v = struct.unpack("<I", b[off + 12:off + 16] if cmd == LC_BUILD_VERSION else b[off + 8:off + 12])[0]
            out["minos"] = (v >> 16, (v >> 8) & 0xFF)
        off += cs
    out["rpaths"] = [r for r, _w in out["rpaths"]]
    return out


def machos(root: Path) -> list[Path]:
    return [p for p in root.rglob("*") if kind(p) == "thin"]


def resolve(ref: str, f: Path, info: dict, exe_dir: Path, exe_rpaths: list[str]) -> Path | None:
    """File that dyld would load for ``ref`` from binary ``f`` (None if not found)."""
    def sub(s: str) -> str:
        return s.replace("@loader_path", str(f.parent)).replace("@executable_path", str(exe_dir))
    if ref.startswith("@rpath/"):
        for rp in info["rpaths"] + exe_rpaths:
            p = Path(sub(rp)) / ref[len("@rpath/"):]
            if p.exists():
                return p.resolve()
        return None
    p = Path(sub(ref))
    return p.resolve() if p.exists() else None


# ---------------------------------------------------------------- pruning
def rm(p: Path):
    if p.is_symlink() or p.is_file():
        p.unlink()
    elif p.is_dir():
        shutil.rmtree(p)


def keep_qtbase_translations(folder: Path):
    """Keep only Qt's own texts (qtbase_*.qm: OK, Cancel, ...) used by the translated interface."""
    if folder.exists():
        for p in folder.iterdir():
            if not (p.name.startswith("qtbase_") and p.suffix == ".qm"):
                rm(p)


def framework_of(path: Path, qtlib: Path) -> str | None:
    """'QtCore.framework' for a file inside Qt/lib/QtCore.framework."""
    try:
        rel = path.resolve().relative_to(qtlib.resolve())
    except ValueError:
        return None
    return rel.parts[0] if rel.parts and rel.parts[0].endswith(".framework") else None


def main(contents: Path, arch: str):
    lib = contents / "lib"
    std = lib / PY
    sp = std / "site-packages"
    exe = contents / "MacOS" / PY
    assert sp.is_dir() and exe.is_file(), f"{contents} is not the Contents folder of an OpenStereo.app"

    # ---------------------------------------------------------- python itself
    for name in ("test", "idlelib", "tkinter", "turtledemo", "ensurepip", "lib2to3", "pydoc_data"):
        rm(std / name)
    for p in std.glob("config-3.12-*"):
        rm(p)
    for p in (std / "lib-dynload").glob("_tkinter*"):
        rm(p)
    for pat in ("tcl*", "tk*", "itcl*", "thread*", "libtcl*", "libtk*", "pkgconfig", "Tix*"):
        for p in lib.glob(pat):
            rm(p)
    for p in list(sp.glob("pip*")):
        rm(p)

    # ---------------------------------------------------------- PySide6
    ps = sp / "PySide6"
    for p in list(ps.iterdir()):
        stem = p.name.split(".")[0]
        if p.suffix == ".so" and p.name.startswith("Qt") and stem not in KEEP_PYSIDE_MODULES:
            rm(p)
        elif p.suffix == ".pyi":
            rm(p)
        elif p.is_dir() and p.suffix == ".app":
            rm(p)  # Designer.app, Assistant.app, Linguist.app
        elif p.is_file() and p.suffix == "" and p.stat().st_mode & 0o111:
            rm(p)  # lupdate, lrelease, uic, rcc, ... executables
    for p in ps.glob("libpyside6qml*"):
        rm(p)  # QML support of PySide6 (QtQml is not used)
    for name in ("include", "typesystems", "glue", "scripts", "examples", "doc"):
        rm(ps / name)
    qt = ps / "Qt"
    for name in ("qml", "metatypes", "libexec", "mkspecs", "modules"):
        rm(qt / name)
    keep_qtbase_translations(qt / "translations")
    plugins = qt / "plugins"
    for d in list(plugins.iterdir()):
        if d.name not in KEEP_PLUGIN_DIRS:
            rm(d)
    for name in DROP_PLUGINS:
        rm(plugins / name)

    # ---------------------------------------------------------- matplotlib / numpy / others
    mpl = sp / "matplotlib"
    for pat in ("backends/web_backend", "backends/_backend_tk.py", "backends/backend_tk*.py",
                "backends/backend_gtk*.py", "backends/_backend_gtk.py", "backends/backend_wx*.py",
                "backends/backend_macosx.py", "backends/_macosx*.so", "backends/backend_nbagg.py",
                "backends/backend_webagg*.py", "backends/_tkagg*.so", "mpl-data/sample_data",
                "mpl-data/images/*.pdf"):
        for p in mpl.glob(pat):
            rm(p)
    for p in list(sp.rglob("tests")):
        if p.is_dir():
            rm(p)
    for pat in ("*.pyi", "*.pxd", "*.c", "*.h", "*.cpp"):
        for p in list(sp.rglob(pat)):
            rm(p)
    for p in list(sp.rglob("_core/include")):
        rm(p)
    for p in list(contents.rglob("__pycache__")):
        rm(p)

    # ---------------------------------------------------------- one architecture
    n_fat = 0
    for p in contents.rglob("*"):
        if kind(p) == "fat":
            thin(p, arch)
            n_fat += 1
    print(f"  {n_fat} universal file(s) thinned to {arch}")

    # ---------------------------------------------------------- Qt frameworks by dependency closure
    qtlib = qt / "lib"
    exe_info = load_commands(exe)
    exe_dir = exe.parent
    infos: dict[Path, dict] = {}

    def info(f: Path) -> dict:
        if f not in infos:
            infos[f] = load_commands(f)
        return infos[f]

    roots = list(ps.glob("Qt*.so")) + [p for p in plugins.rglob("*.dylib") if kind(p) == "thin"]
    roots += [p for p in (sp / "shiboken6").rglob("*") if kind(p) == "thin"]
    keep: set[str] = set()
    todo = list(roots)
    unusable = []
    while todo:
        f = todo.pop()
        for ref, weak in info(f)["dylibs"]:
            if ref.startswith(SYSTEM_PREFIXES):
                continue
            target = resolve(ref, f, info(f), exe_dir, exe_info["rpaths"])
            if target is None:
                if f.is_relative_to(plugins) and "Qt" in ref and not weak:
                    unusable.append(f)  # needs a Qt module of the Addons wheel: cannot load anyway
                continue
            fw = framework_of(target, qtlib)
            if fw and fw not in keep:
                keep.add(fw)
                todo.append(target)
    for f in unusable:
        if f.exists():
            print("  dropping unusable plugin", f.relative_to(plugins))
            rm(f)
    for fw in list(qtlib.iterdir()):
        if fw.name.endswith(".framework") and fw.name not in keep:
            rm(fw)

    # ---------------------------------------------------------- check every binary
    problems = []
    for f in machos(contents):
        i = load_commands(f)
        rel = f.relative_to(contents)
        if i["cpu"] != CPU[arch]:
            problems.append(f"{rel}: not {arch}")
        if i["minos"] is not None and i["minos"] > MIN_MACOS:
            problems.append(f"{rel}: needs macOS {i['minos'][0]}.{i['minos'][1]} (> {MIN_MACOS[0]}.{MIN_MACOS[1]})")
        if arch == "arm64" and not i["signed"]:
            problems.append(f"{rel}: no code signature (Apple Silicon refuses unsigned code)")
        for ref, weak in i["dylibs"]:
            if ref.startswith(SYSTEM_PREFIXES) or weak:
                continue
            if resolve(ref, f, i, exe_dir, exe_info["rpaths"]) is None:
                problems.append(f"{rel}: {ref} not found")
    dangling = [str(p.relative_to(contents)) for p in contents.rglob("*") if p.is_symlink() and not p.exists()]
    problems += [f"dangling link {d}" for d in dangling]
    if problems:
        raise SystemExit("macOS bundle check failed:\n  " + "\n  ".join(sorted(set(problems))))
    print(f"  {len(machos(contents))} Mach-O files checked ({arch}, macOS >= {MIN_MACOS[0]}.{MIN_MACOS[1]}); "
          f"Qt frameworks kept: {', '.join(sorted(k.split('.')[0] for k in keep))}")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[2] not in CPU:
        raise SystemExit(__doc__.split("\n\n")[1])
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
