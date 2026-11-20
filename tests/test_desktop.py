"""Cursor-size detection (Linux desktops), with the desktop tools faked."""
import os
import sys

import pytest

from openstereo.gui import desktop

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux only")

CINNAMON = {
    ("gsettings", "get", "org.cinnamon.desktop.interface", "cursor-size"): "32",
    ("gsettings", "get", "org.cinnamon.desktop.interface", "cursor-theme"): "Bibata",
    ("gsettings", "get", "org.cinnamon.desktop.interface", "scaling-factor"): "uint32 0",
    ("gsettings", "get", "org.gnome.desktop.interface", "cursor-size"): "24",
    ("gsettings", "get", "org.gnome.desktop.interface", "cursor-theme"): "Adwaita",
    ("xrdb", "-query"): "Xft.antialias:\t1\nXft.dpi:\t192",
}


@pytest.fixture
def env(monkeypatch):
    for k in ("XCURSOR_SIZE", "XCURSOR_THEME", "GDK_SCALE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("DISPLAY", ":9")
    monkeypatch.setattr(desktop, "_run", lambda cmd: CINNAMON.get(tuple(cmd)))
    monkeypatch.setattr(desktop, "x11_current_cursor_size", lambda: None)
    return monkeypatch


def test_cinnamon_hidpi_uses_cinnamon_schema_and_xft_scale(env):
    env.setenv("XDG_CURRENT_DESKTOP", "X-Cinnamon")
    desktop.configure_cursor()
    assert os.environ["XCURSOR_THEME"] == "Bibata"
    assert os.environ["XCURSOR_SIZE"] == "64"  # 32 logical x scale 2 (Xft.dpi 192)


def test_user_setting_and_environment_win(env):
    env.setenv("XDG_CURRENT_DESKTOP", "X-Cinnamon")
    desktop.configure_cursor(48)
    assert os.environ["XCURSOR_SIZE"] == "48"
    env.setenv("XCURSOR_SIZE", "40")
    desktop.configure_cursor()
    assert os.environ["XCURSOR_SIZE"] == "40"


def test_measured_x_cursor_wins_over_settings(env):
    """Cinnamon with text scaling: settings give 24 x 2 = 48, but the cursor
    the desktop really shows is 64 px -> use what is shown."""
    env.setenv("XDG_CURRENT_DESKTOP", "X-Cinnamon")
    env.setattr(desktop, "x11_current_cursor_size", lambda: 64)
    desktop.configure_cursor()
    assert os.environ["XCURSOR_SIZE"] == "64"


def test_core_x_cursor_is_ignored(env):
    env.setenv("XDG_CURRENT_DESKTOP", "X-Cinnamon")
    env.setattr(desktop, "x11_current_cursor_size", lambda: 16)  # unthemed X cursor
    desktop.configure_cursor()
    assert os.environ["XCURSOR_SIZE"] == "64"  # falls back to settings (32 x 2)


def test_session_logical_size_is_replaced_by_measurement(env):
    """Cinnamon exports XCURSOR_SIZE=<logical size>; the real cursor is larger."""
    env.setenv("XDG_CURRENT_DESKTOP", "X-Cinnamon")
    env.setenv("XCURSOR_SIZE", "32")  # == cinnamon cursor-size -> session value
    env.setattr(desktop, "x11_current_cursor_size", lambda: 72)
    assert desktop.configure_cursor() == 72
    assert os.environ["XCURSOR_SIZE"] == "72"


def test_remembered_measurement_when_pointer_hidden(env):
    env.setenv("XDG_CURRENT_DESKTOP", "X-Cinnamon")
    env.setenv("XCURSOR_SIZE", "32")
    env.setattr(desktop, "x11_current_cursor_size", lambda: 1)  # hidden while typing
    assert desktop.configure_cursor(remembered=72) is None
    assert os.environ["XCURSOR_SIZE"] == "72"


def test_session_logical_size_scaled_without_measurement(env):
    env.setenv("XDG_CURRENT_DESKTOP", "X-Cinnamon")
    env.setenv("XCURSOR_SIZE", "32")
    desktop.configure_cursor()
    assert os.environ["XCURSOR_SIZE"] == "64"  # 32 x scale 2
