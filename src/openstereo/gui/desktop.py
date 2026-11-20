"""Desktop integration done before the QApplication is created.

Mouse-cursor size: Qt reads the cursor theme and size from XCURSOR_THEME /
XCURSOR_SIZE (and X resources). GNOME, KDE and Xfce keep these values in
their own settings, so a Qt application started outside a Qt desktop - in
particular a self-contained one like this bundle - can fall back to the tiny
16-pixel X11 core cursor. If the variables are not already set, they are
read from the desktop settings here. Nothing is changed when the user (or
the desktop) already set them.
"""
from __future__ import annotations

import configparser
import os
import shutil
import subprocess
import sys
from pathlib import Path

# Values the session gave us, before configure_cursor() changes anything
ORIGINAL_ENV = {k: os.environ.get(k) for k in ("XCURSOR_SIZE", "XCURSOR_THEME", "GDK_SCALE")}


def _run(cmd: list[str]) -> str | None:
    if shutil.which(cmd[0]) is None:
        return None
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=2)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip().strip("'\"") if out.returncode == 0 and out.stdout.strip() else None


CURSOR_SIZES = (0, 24, 32, 48, 64, 96)  # 0 = automatic


def _schemas_for_desktop(desktop: str) -> list[str]:
    """gsettings schemas holding cursor settings, most specific first."""
    order = []
    if "cinnamon" in desktop:
        order.append("org.cinnamon.desktop.interface")
    if "mate" in desktop:
        order.append("org.mate.peripherals-mouse")
    if "budgie" in desktop or "gnome" in desktop or "unity" in desktop or "pantheon" in desktop:
        order.append("org.gnome.desktop.interface")
    for sch in ("org.gnome.desktop.interface", "org.cinnamon.desktop.interface", "org.mate.peripherals-mouse"):
        if sch not in order:
            order.append(sch)
    return order


def _int(s: str | None) -> int | None:
    try:
        return int(s.split()[-1]) if s else None  # handles "uint32 2"
    except ValueError:
        return None


def _xft_dpi() -> float | None:
    out = _run(["xrdb", "-query"]) if os.environ.get("DISPLAY") else None
    for line in (out or "").splitlines():
        if line.lower().startswith("xft.dpi:"):
            try:
                return float(line.split(":", 1)[1])
            except ValueError:
                return None
    return None


def desktop_scale(desktop: str, schema: str | None) -> int:
    """Integer UI scale of GTK-based desktops on X11.

    ``scaling-factor`` = 0 means "automatic"; the desktop then announces the
    resulting DPI to X clients through Xft.dpi (96 per unit of scale)."""
    if "kde" in desktop:
        return 1  # KDE stores the cursor size already in device pixels
    if schema:
        f = _int(_run(["gsettings", "get", schema, "scaling-factor"]))
        if f and f > 0:
            return f
    if os.environ.get("GDK_SCALE", "").isdigit() and int(os.environ["GDK_SCALE"]) > 0:
        return int(os.environ["GDK_SCALE"])
    dpi = _xft_dpi()
    return max(1, round(dpi / 96.0)) if dpi else 1


def desktop_cursor() -> tuple[str | None, int | None, str | None]:
    """(theme, logical size, gsettings schema used) from the desktop settings."""
    desktop = os.environ.get("XDG_CURRENT_DESKTOP", "").lower()
    if "kde" in desktop:
        rc = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "kcminputrc"
        if rc.is_file():
            cp = configparser.ConfigParser(interpolation=None)
            try:
                cp.read(rc)
                s = cp.get("Mouse", "cursorSize", fallback=None)
                return cp.get("Mouse", "cursorTheme", fallback=None), (int(s) if s else None), None
            except (configparser.Error, ValueError):
                pass
        return None, None, None
    if "xfce" in desktop:
        theme = _run(["xfconf-query", "-c", "xsettings", "-p", "/Gtk/CursorThemeName"])
        return theme, _int(_run(["xfconf-query", "-c", "xsettings", "-p", "/Gtk/CursorThemeSize"])), None
    for schema in _schemas_for_desktop(desktop):
        theme = _run(["gsettings", "get", schema, "cursor-theme"])
        size = _int(_run(["gsettings", "get", schema, "cursor-size"]))
        if theme or size:
            return theme, size, schema
    return None, None, None


def x11_current_cursor_size() -> int | None:
    """Pixel size of the cursor the X server is showing right now (XFixes).

    This is what the desktop actually uses, whatever the combination of
    cursor size, UI scale and text scaling that produced it. Returns None
    without an X display or if libX11/libXfixes are unavailable.
    """
    if not os.environ.get("DISPLAY"):
        return None
    import ctypes
    import ctypes.util

    class XFixesCursorImage(ctypes.Structure):
        _fields_ = [("x", ctypes.c_short), ("y", ctypes.c_short),
                    ("width", ctypes.c_ushort), ("height", ctypes.c_ushort),
                    ("xhot", ctypes.c_ushort), ("yhot", ctypes.c_ushort),
                    ("cursor_serial", ctypes.c_ulong), ("pixels", ctypes.c_void_p),
                    ("atom", ctypes.c_ulong), ("name", ctypes.c_char_p)]

    names = {lib: ctypes.util.find_library(lib) for lib in ("X11", "Xfixes")}
    if not all(names.values()):
        return None
    try:
        x11 = ctypes.CDLL(names["X11"])
        xf = ctypes.CDLL(names["Xfixes"])
    except OSError:
        return None
    x11.XOpenDisplay.restype = ctypes.c_void_p
    x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
    x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
    x11.XFree.argtypes = [ctypes.c_void_p]
    xf.XFixesQueryExtension.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    xf.XFixesGetCursorImage.restype = ctypes.POINTER(XFixesCursorImage)
    xf.XFixesGetCursorImage.argtypes = [ctypes.c_void_p]
    dpy = x11.XOpenDisplay(None)
    if not dpy:
        return None
    try:
        ev, err = ctypes.c_int(), ctypes.c_int()
        if not xf.XFixesQueryExtension(dpy, ctypes.byref(ev), ctypes.byref(err)):
            return None
        img = xf.XFixesGetCursorImage(dpy)
        if not img:
            return None
        size = max(img.contents.width, img.contents.height)
        x11.XFree(img)
        return int(size)
    finally:
        x11.XCloseDisplay(dpy)


# Smaller measured cursors are X11 core cursors (no themed cursor in use):
# then the desktop settings are a better guide.
MIN_MEASURED_CURSOR = 20


def _xresources_have_cursor_size() -> bool:
    out = _run(["xrdb", "-query"]) if os.environ.get("DISPLAY") else None
    return bool(out) and "Xcursor.size" in out


def configure_cursor(user_size: int = 0, remembered: int = 0) -> int | None:
    """Set XCURSOR_THEME/XCURSOR_SIZE for Qt before the QApplication exists.

    Desktop sessions (Cinnamon, GNOME, ...) often export XCURSOR_SIZE with
    the *logical* size (e.g. 24) and GTK multiplies it by the UI scale; Qt
    uses the value as pixels, so on HiDPI screens its cursor is too small.
    Order of precedence:

    1. ``user_size`` > 0 (View -> Mouse cursor size);
    2. XCURSOR_SIZE set explicitly by the user (a value different from the
       desktop's logical cursor size);
    3. the size of the cursor the X server is showing now (exact);
    4. ``remembered``: the last successful measurement (the pointer is hidden
       when OpenStereo is started from a terminal while typing);
    5. the logical size (session value or desktop setting) x UI scale, unless
       the X resources already define Xcursor.size.

    Returns the measured size when a measurement succeeded, so the caller
    can remember it.
    """
    if not sys.platform.startswith("linux"):
        return None
    desktop = os.environ.get("XDG_CURRENT_DESKTOP", "").lower()
    theme, logical, schema = desktop_cursor()
    if theme and not os.environ.get("XCURSOR_THEME"):
        os.environ["XCURSOR_THEME"] = theme
    if user_size > 0:
        os.environ["XCURSOR_SIZE"] = str(user_size)
        return None
    env = os.environ.get("XCURSOR_SIZE", "")
    env_val = int(env) if env.isdigit() else None
    if env_val is not None and logical is not None and env_val != logical:
        return None  # explicit choice of the user
    measured = x11_current_cursor_size()
    if measured is not None and measured >= MIN_MEASURED_CURSOR:
        os.environ["XCURSOR_SIZE"] = str(measured)
        return measured
    if remembered >= MIN_MEASURED_CURSOR:
        os.environ["XCURSOR_SIZE"] = str(remembered)
        return None
    if env_val is None and _xresources_have_cursor_size():
        return None
    base = env_val or logical or 24
    os.environ["XCURSOR_SIZE"] = str(base * desktop_scale(desktop, schema))
    return None


def theme_cursor_sizes(theme: str) -> tuple[str | None, list[int]]:
    """Nominal sizes stored in the theme's ``left_ptr`` Xcursor file."""
    import struct

    roots = [Path.home() / ".icons", Path.home() / ".local/share/icons", Path("/usr/share/icons"),
             Path("/usr/local/share/icons")]
    for r in roots:
        f = r / theme / "cursors" / "left_ptr"
        if f.exists():
            data = f.resolve().read_bytes()
            if data[:4] != b"Xcur":
                return str(f), []
            ntoc = struct.unpack_from("<I", data, 12)[0]
            sizes = sorted({struct.unpack_from("<III", data, 16 + 12 * i)[1] for i in range(ntoc)})
            return str(f), sizes
    return None, []


if __name__ == "__main__":  # diagnostics: python -m openstereo.gui.desktop
    print("environment at start:", ORIGINAL_ENV)
    print("XDG_CURRENT_DESKTOP:", os.environ.get("XDG_CURRENT_DESKTOP"))
    print("desktop settings (theme, size, schema):", desktop_cursor())
    print("Xft.dpi:", _xft_dpi())
    print("cursor currently shown by X (px):", x11_current_cursor_size())
    th = desktop_cursor()[0] or os.environ.get("XCURSOR_THEME")
    if th:
        print("sizes available in theme", th, ":", theme_cursor_sizes(th))
    m = configure_cursor()
    print("measurement used:", m)
    print("-> XCURSOR_THEME =", os.environ.get("XCURSOR_THEME"), " XCURSOR_SIZE =", os.environ.get("XCURSOR_SIZE"))
