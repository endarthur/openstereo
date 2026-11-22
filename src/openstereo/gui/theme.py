"""Light / dark interface theme, independent of the operating-system setting.

"system" keeps the platform style and palette. "light" and "dark" use Qt's
Fusion style with an explicit palette, which looks the same on Linux,
Windows and macOS. Plots keep a white background in every theme, as they
are meant for publication.
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QStyleFactory

from ..i18n import N_

THEMES = {"system": N_("System"), "light": N_("Light"), "dark": N_("Dark")}  # translated where shown

_original: dict = {}


def _dark_stylesheet() -> str:
    # Fusion derives check-box outlines from the window colour, which makes
    # unchecked boxes invisible on dark backgrounds; draw them explicitly.
    from importlib import resources

    tick = str(resources.files("openstereo") / "resources" / "check_light.svg").replace("\\", "/")
    return f"""
QTreeView::indicator, QListView::indicator, QCheckBox::indicator {{
    width: 13px; height: 13px; border: 1px solid #a0a0a0; border-radius: 2px; background: #1e1e1e; }}
QTreeView::indicator:checked, QListView::indicator:checked, QCheckBox::indicator:checked {{
    background: #3d7ab8; border-color: #6c9fd4; image: url({tick}); }}
QTreeView::indicator:indeterminate {{ background: #555555; }}
QToolBox::tab {{ background: #353535; border: 1px solid #4a4a4a; border-radius: 3px; padding: 3px; }}
QToolBox::tab:selected {{ background: #3d7ab8; color: #ffffff; }}
"""


def _palette(dark: bool) -> QPalette:
    p = QPalette()
    if dark:
        c = {
            "window": "#2b2b2b", "base": "#1e1e1e", "alt": "#323232", "text": "#e6e6e6",
            "button": "#353535", "highlight": "#3d7ab8", "htext": "#ffffff", "disabled": "#7f7f7f",
            "tip": "#3a3a3a", "link": "#6cb4ff", "mid": "#4a4a4a", "dark": "#1a1a1a", "light": "#505050",
        }
    else:
        c = {
            "window": "#efefef", "base": "#ffffff", "alt": "#f5f5f5", "text": "#1a1a1a",
            "button": "#e6e6e6", "highlight": "#3874b5", "htext": "#ffffff", "disabled": "#9a9a9a",
            "tip": "#ffffdc", "link": "#0b5cad", "mid": "#b8b8b8", "dark": "#9f9f9f", "light": "#ffffff",
        }
    R = QPalette.ColorRole
    for role, key in (
        (R.Window, "window"), (R.WindowText, "text"), (R.Base, "base"), (R.AlternateBase, "alt"),
        (R.ToolTipBase, "tip"), (R.ToolTipText, "text"), (R.Text, "text"), (R.Button, "button"),
        (R.ButtonText, "text"), (R.BrightText, "htext"), (R.Highlight, "highlight"),
        (R.HighlightedText, "htext"), (R.Link, "link"), (R.PlaceholderText, "disabled"),
        (R.Mid, "mid"), (R.Dark, "dark"), (R.Light, "light"),
    ):
        p.setColor(role, QColor(c[key]))
    G = QPalette.ColorGroup.Disabled
    for role in (R.WindowText, R.Text, R.ButtonText):
        p.setColor(G, role, QColor(c["disabled"]))
    return p


def apply_theme(app: QApplication, mode: str) -> None:
    if mode not in THEMES:
        raise ValueError(f"unknown theme {mode!r}")
    if not _original:
        _original["style"] = app.style().name()
        _original["palette"] = QPalette(app.palette())
    hints = app.styleHints()
    if mode == "system":
        app.setStyle(QStyleFactory.create(_original["style"]))
        app.setPalette(_original["palette"])
        if hasattr(hints, "unsetColorScheme"):
            hints.unsetColorScheme()
        app.setStyleSheet("")
        return
    dark = mode == "dark"
    if hasattr(hints, "setColorScheme"):  # Qt >= 6.8: also affects native widgets/dialogs
        hints.setColorScheme(Qt.ColorScheme.Dark if dark else Qt.ColorScheme.Light)
    app.setStyle(QStyleFactory.create("Fusion"))
    app.setPalette(_palette(dark))
    app.setStyleSheet(_dark_stylesheet() if dark else "")
