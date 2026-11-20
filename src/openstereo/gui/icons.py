"""Toolbar icons, drawn as small SVGs (24 x 24, stroke-only line art).

The SVGs use the placeholder colour ``CURRENT`` and :func:`icon` renders
them in the text colour of the current palette, so they suit light and dark
themes; pixmaps are made at several sizes so they stay sharp on HiDPI screens.
"""
from __future__ import annotations

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap

CURRENT = "#010203"
_S = f'fill="none" stroke="{CURRENT}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"'
_F = f'fill="{CURRENT}" stroke="none"'

SVG = {
    # information: circle with an "i"
    "info": f'<circle cx="12" cy="12" r="9" {_S}/><line x1="12" y1="11" x2="12" y2="17" {_S}/>'
            f'<circle cx="12" cy="7.6" r="1.1" {_F}/>',
    # rotate the sphere: net circle with a curved arrow
    "rotate": f'<circle cx="12" cy="12" r="5" {_S}/><path d="M4.5 9 A8 8 0 0 1 18.5 6.5" {_S}/>'
              f'<path d="M19 3 L18.7 6.8 L15 6.2" {_S}/><path d="M19.5 15 A8 8 0 0 1 5.5 17.5" {_S}/>'
              f'<path d="M5 21 L5.3 17.2 L9 17.8" {_S}/>',
    # centre on a line: target
    "center": f'<circle cx="12" cy="12" r="7" {_S}/><line x1="12" y1="2" x2="12" y2="7" {_S}/>'
              f'<line x1="12" y1="17" x2="12" y2="22" {_S}/><line x1="2" y1="12" x2="7" y2="12" {_S}/>'
              f'<line x1="17" y1="12" x2="22" y2="12" {_S}/><circle cx="12" cy="12" r="1.6" {_F}/>',
    # reset rotation: net with north at the top
    "reset": f'<circle cx="12" cy="13" r="8" {_S}/><path d="M12 5 L12 1.8 M10 4 L12 1.8 L14 4" {_S}/>'
             f'<line x1="9" y1="13" x2="15" y2="13" {_S}/><line x1="12" y1="10" x2="12" y2="16" {_S}/>',
    # measure an angle: two arms and an arc
    "measure": f'<path d="M4 19 L20 19 M4 19 L15 5" {_S}/><path d="M11 19 A7 7 0 0 0 8.4 13.5" {_S}/>'
               f'<circle cx="4" cy="19" r="1.3" {_F}/>',
    # digitize: pencil adding a point
    "digitize": f'<path d="M14.5 4.5 L19.5 9.5 L9 20 L4 20 L4 15 Z" {_S}/><line x1="12.5" y1="6.5" '
                f'x2="17.5" y2="11.5" {_S}/><circle cx="19" cy="19" r="1.7" {_F}/>',
    # lasso: free loop with a tail
    "lasso": f'<path d="M7 15.5 C2 13 3 5 12 4.5 C20 4 22 11 16 14 C13 15.5 9 15.8 7 15.5 Z" {_S}/>'
             f'<path d="M7 15.5 C6 18 8 19.5 6.5 21.5" {_S}/>',
    # polygon: vertices joined by straight sides
    "polygon": f'<path d="M5 8 L13 3.5 L20 9 L17 19 L6 18 Z" {_S}/><circle cx="5" cy="8" r="1.4" {_F}/>'
               f'<circle cx="13" cy="3.5" r="1.4" {_F}/><circle cx="20" cy="9" r="1.4" {_F}/>'
               f'<circle cx="17" cy="19" r="1.4" {_F}/><circle cx="6" cy="18" r="1.4" {_F}/>',
    # cone: small circle around a centre
    "cone": f'<circle cx="12" cy="12" r="8" {_S} stroke-dasharray="2.6 2"/><circle cx="12" cy="12" r="1.6" {_F}/>'
            f'<line x1="12" y1="12" x2="17.7" y2="6.3" {_S}/>',
    # set window: a window with curved sides (as drawn on the net)
    "setwindow": f'<path d="M4 8 Q12 4 20 8 L18 18 Q12 15.5 6 18 Z" {_S}/>'
                 f'<circle cx="10" cy="10.5" r="1.2" {_F}/><circle cx="14" cy="12.5" r="1.2" {_F}/>'
                 f'<circle cx="11" cy="14" r="1.2" {_F}/>',
    # subset: selected points go to a new dataset
    "subset": f'<circle cx="5" cy="7" r="1.5" {_F}/><circle cx="9" cy="4.5" r="1.5" {_F}/>'
              f'<circle cx="8" cy="10" r="1.5" {_F}/><path d="M11 9.5 L15.5 14" {_S}/>'
              f'<path d="M15.8 10.5 L15.8 14.3 L12 14.3" {_S}/><rect x="13" y="15" width="8" height="6" rx="1" {_S}/>',
    # invert selection: half-filled circle
    "invert": f'<circle cx="12" cy="12" r="8" {_S}/><path d="M12 4 A8 8 0 0 1 12 20 Z" {_F}/>',
    # clear selection: dotted circle crossed out
    "clear": f'<circle cx="12" cy="12" r="8" {_S} stroke-dasharray="2.6 2"/><line x1="8.5" y1="8.5" x2="15.5" '
             f'y2="15.5" {_S}/><line x1="15.5" y1="8.5" x2="8.5" y2="15.5" {_S}/>',
    # export the figure: arrow out of a tray
    "export": f'<path d="M4 14 L4 20 L20 20 L20 14" {_S}/><line x1="12" y1="15" x2="12" y2="3.5" {_S}/>'
              f'<path d="M7.5 8 L12 3.5 L16.5 8" {_S}/>',
}


def svg(name: str, color: str) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24">'
            f'{SVG[name]}</svg>').replace(CURRENT, color)


def icon(name: str, color: QColor | str) -> QIcon:
    """Icon ``name`` (a key of SVG) drawn in ``color``."""
    from PySide6.QtSvg import QSvgRenderer
    c = QColor(color).name()
    renderer = QSvgRenderer(QByteArray(svg(name, c).encode()))
    if not renderer.isValid():
        raise ValueError(f"invalid SVG for icon {name!r}")
    ic = QIcon()
    for size in (16, 24, 32, 48, 64):
        pm = QPixmap(size, size)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        renderer.render(p, QRectF(0, 0, size, size))
        p.end()
        ic.addPixmap(pm)
    return ic
