"""Toolbar icons, drawn as small SVGs (24 x 24, stroke-only line art).

The SVGs use the placeholder colour ``CURRENT`` and :func:`icon` renders
them in the text colour of the current palette, so they suit light and dark
themes; pixmaps are made at several sizes so they stay sharp on HiDPI screens.
"""
from __future__ import annotations

from PySide6.QtCore import QByteArray, QEvent, QRectF, Qt
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QToolBar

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
    # digitize a great circle: primitive, a great circle and its two points
    "digitize_gc": f'<circle cx="12" cy="12" r="9" {_S}/><path d="M12 3 Q4.5 12 12 21" {_S}/>'
                   f'<circle cx="8.6" cy="8" r="1.9" {_F}/><circle cx="8.6" cy="16" r="1.9" {_F}/>',
    # intersect great circles: two crossing great circles and their intersection
    "intersect": f'<circle cx="12" cy="12" r="9" {_S}/><path d="M7 4.5 Q15 12 7 19.5" {_S}/>'
                 f'<path d="M3.5 9 Q12 15 20.5 9" {_S}/><circle cx="10.6" cy="11.7" r="2" {_F}/>',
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
    # 3-D camera: from above (net seen from the top)
    "view_top": f'<circle cx="12" cy="12" r="8.5" {_S}/><line x1="12" y1="5" x2="12" y2="19" {_S}/>'
                f'<line x1="5" y1="12" x2="19" y2="12" {_S}/><circle cx="12" cy="12" r="1.5" {_F}/>',
    # 3-D camera: oblique (sphere with a tilted equator)
    "view_oblique": f'<circle cx="12" cy="12" r="8.5" {_S}/><ellipse cx="12" cy="12" rx="8.5" ry="3.2" '
                    f'transform="rotate(-20 12 12)" {_S}/><circle cx="12" cy="12" r="1.3" {_F}/>',
    # 3-D camera: horizontal view from the south / from the east (letter = side of the viewer)
    "view_south": f'<path d="M3.5 12 A8.5 8.5 0 0 1 20.5 12" {_S}/><line x1="2" y1="12" x2="22" y2="12" {_S}/>'
                  f'<text x="12" y="21.5" font-family="sans-serif" font-size="8" font-weight="bold" '
                  f'text-anchor="middle" {_F}>S</text>',
    "view_east": f'<path d="M3.5 12 A8.5 8.5 0 0 1 20.5 12" {_S}/><line x1="2" y1="12" x2="22" y2="12" {_S}/>'
                 f'<text x="12" y="21.5" font-family="sans-serif" font-size="8" font-weight="bold" '
                 f'text-anchor="middle" {_F}>E</text>',
    # copy text: two sheets
    # nodal planes of a beach ball: circle crossed by two great-circle arcs
    "nodal_planes": f'<circle cx="12" cy="12" r="9" {_S}/><path d="M7 4.5 Q14 12 7 19.5" {_S}/>'
                    f'<path d="M4.5 9 Q12 15 19.5 9" {_S}/>',
    "copy": f'<rect x="8" y="8" width="11" height="13" rx="1.5" {_S}/><path d="M5 16 L5 4.5 Q5 3 6.5 3 L15 3" {_S}/>',
    # save: floppy disk
    "save": f'<path d="M4 4 L17 4 L20 7 L20 20 L4 20 Z" {_S}/><rect x="8" y="4" width="7" height="5" {_S}/>'
            f'<rect x="7" y="13" width="10" height="7" {_S}/>',
    # open data: open folder
    "open": f'<path d="M3 19 L3 5.5 Q3 4.5 4 4.5 L9 4.5 L11 7 L18 7 Q19 7 19 8 L19 10.5" {_S}/>'
            f'<path d="M3 19 L6.5 11 Q6.9 10.3 7.7 10.3 L21 10.3 L17.5 18.4 Q17.2 19 16.4 19 Z" {_S}/>',
    # layers: expand / collapse all, show / hide all, invert visibility
    "expand": f'<path d="M7 5 L12 10 L17 5 M7 13 L12 18 L17 13" {_S}/>',
    "collapse": f'<path d="M7 11 L12 6 L17 11 M7 19 L12 14 L17 19" {_S}/>',
    "show": f'<path d="M2 12 Q12 3 22 12 Q12 21 2 12 Z" {_S}/><circle cx="12" cy="12" r="3.2" {_F}/>',
    "hide": f'<path d="M2 12 Q12 3 22 12 Q12 21 2 12 Z" {_S}/><circle cx="12" cy="12" r="3.2" {_S}/>'
            f'<line x1="4" y1="20" x2="20" y2="4" {_S}/>',
    # figures: a page with a plus
    "fig_new": f'<path d="M6 3 L14 3 L18 7 L18 21 L6 21 Z" {_S}/><line x1="12" y1="10" x2="12" y2="17" {_S}/>'
               f'<line x1="8.5" y1="13.5" x2="15.5" y2="13.5" {_S}/>',
    # delete a figure: a page with a cross
    "fig_delete": f'<path d="M6 3 L14 3 L18 7 L18 21 L6 21 Z" {_S}/><line x1="9" y1="11" x2="15" y2="17" {_S}/>'
                  f'<line x1="15" y1="11" x2="9" y2="17" {_S}/>',
    # add the stereonet: a net with poles
    "add_net": f'<circle cx="12" cy="12" r="8.5" {_S}/><circle cx="9" cy="8.5" r="1.2" {_F}/>'
               f'<circle cx="14.5" cy="10" r="1.2" {_F}/><circle cx="10.5" cy="15" r="1.2" {_F}/>'
               f'<circle cx="15.5" cy="15.5" r="1.2" {_F}/>',
    # add the rose diagram: petals
    "add_rose": f'<path d="M12 12 L9 3.5 Q12 2.5 15 3.5 Z" {_S}/><path d="M12 12 L19.5 8 Q21 11 20 14 Z" {_S}/>'
                f'<path d="M12 12 L9 20.5 Q12 21.5 15 20.5 Z" {_S}/><path d="M12 12 L4.5 16 Q3 13 4 10 Z" {_S}/>',
    # add the fabric diagrams: the Vollmer triangle with a point
    "add_fabric": f'<path d="M12 3.5 L21 19.5 L3 19.5 Z" {_S}/><circle cx="10" cy="14" r="1.6" {_F}/>',
    # add the 3D view: a sphere with its equator
    "add_3d": f'<circle cx="12" cy="12" r="8.5" {_S}/><ellipse cx="12" cy="12" rx="8.5" ry="3" {_S}/>',
    # add a key: swatches and lines of a legend
    "add_key": f'<rect x="4" y="5" width="4" height="4" {_F}/><line x1="11" y1="7" x2="20" y2="7" {_S}/>'
               f'<circle cx="6" cy="13" r="1.8" {_F}/><line x1="11" y1="13" x2="20" y2="13" {_S}/>'
               f'<line x1="4" y1="19" x2="8" y2="19" {_S}/><line x1="11" y1="19" x2="17" y2="19" {_S}/>',
    # add a text frame: a T
    "add_text": f'<path d="M5 6 L5 4 L19 4 L19 6 M12 4 L12 20 M9 20 L15 20" {_S}/>',
    # add a caption: lines of text under a frame
    "add_caption": f'<rect x="4" y="3" width="16" height="10" {_S}/><line x1="4" y1="16.5" x2="20" y2="16.5" {_S}/>'
                   f'<line x1="4" y1="20" x2="14" y2="20" {_S}/>',
    # panel letters: (a)
    "letters": f'<path d="M7 4 Q3 12 7 20 M17 4 Q21 12 17 20" {_S}/><circle cx="11.6" cy="13.5" r="2.6" {_S}/>'
               f'<line x1="14.2" y1="10.5" x2="14.2" y2="16.5" {_S}/>',
    # more plots: a small chart with a plus
    "add_plot": f'<path d="M4 20 L4 4 M4 20 L20 20" {_S}/><path d="M7 16 L11 11 L14 13 L18 7" {_S}/>'
                f'<line x1="17" y1="2.5" x2="17" y2="7.5" {_S}/><line x1="14.5" y1="5" x2="19.5" y2="5" {_S}/>',
    # a table: rules and columns
    "add_table": f'<line x1="3" y1="5" x2="21" y2="5" {_S}/><line x1="3" y1="9" x2="21" y2="9" {_S}/>'
                 f'<line x1="3" y1="19" x2="21" y2="19" {_S}/><line x1="5" y1="13" x2="9" y2="13" {_S}/>'
                 f'<line x1="12" y1="13" x2="19" y2="13" {_S}/><line x1="5" y1="16" x2="9" y2="16" {_S}/>'
                 f'<line x1="12" y1="16" x2="19" y2="16" {_S}/>',
    # an image: a frame with a mountain and the sun
    "add_image": f'<rect x="3" y="4.5" width="18" height="15" rx="1.5" {_S}/><path d="M3.5 17 L9 11 L13 15 '
                 f'L15.5 12.5 L20.5 17" {_S}/><circle cx="16" cy="8.5" r="1.6" {_F}/>',
    # arrange: frames aligned on a line
    "arrange": f'<line x1="4" y1="3" x2="4" y2="21" {_S}/><rect x="6.5" y="5" width="12" height="5" {_S}/>'
               f'<rect x="6.5" y="13" width="7" height="6" {_S}/>',
    # small multiples: a grid of nets
    "multiples": f'<circle cx="7" cy="7" r="4" {_S}/><circle cx="17" cy="7" r="4" {_S}/>'
                 f'<circle cx="7" cy="17" r="4" {_S}/><circle cx="17" cy="17" r="4" {_S}/>',
    # a map: a folded map with two small nets
    "add_map": f'<path d="M3 6 L9 4 L15 6 L21 4 L21 18 L15 20 L9 18 L3 20 Z" {_S}/>'
               f'<circle cx="8" cy="10" r="2.4" {_S}/><circle cx="15.5" cy="13" r="2.4" {_S}/>',
    # check: a tick in a circle
    "check": f'<circle cx="12" cy="12" r="9" {_S}/><path d="M7.5 12.5 L10.5 15.5 L16.5 8.5" {_S}/>',
    # fit the page in the window: four corners
    "zoom_fit": f'<path d="M4 9 L4 4 L9 4 M15 4 L20 4 L20 9 M20 15 L20 20 L15 20 M9 20 L4 20 L4 15" {_S}/>',
    "toggle_visibility": f'<path d="M2 12 Q12 3 22 12 Q12 21 2 12 Z" {_S}/><path d="M12 8.8 A3.2 3.2 0 0 1 12 15.2 Z" '
                         f'{_F}/><circle cx="12" cy="12" r="3.2" {_S}/>',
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



class IconToolbar(QToolBar):
    """Toolbar of icon-only buttons whose icons follow the palette
    (recoloured when the light/dark theme changes). Plot panels, including
    those of plugins, add buttons with :meth:`add_tool`."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self._icons: list = []

    def add_tool(self, icon_name: str, text: str, tooltip: str, slot=None, checkable: bool = False) -> QAction:
        """Button with icon ``icon_name`` (a key of SVG); ``text`` is its name (menus,
        accessibility), ``tooltip`` the longer description shown on hover."""
        if icon_name not in SVG:
            raise KeyError(f"unknown icon {icon_name!r}; available: {sorted(SVG)}")
        a = QAction(text, self)
        a.setToolTip(tooltip)
        a.setStatusTip(tooltip)
        a.setCheckable(checkable)
        if slot is not None:
            a.triggered.connect(lambda _checked=False: slot())
        a.setIcon(icon(icon_name, self._color()))
        self.addAction(a)
        self._icons.append((a, icon_name))
        return a

    def _color(self) -> QColor:
        return self.palette().color(self.foregroundRole())

    def recolor(self) -> None:
        c = self._color()
        for a, name in self._icons:
            a.setIcon(icon(name, c))

    def changeEvent(self, e):
        super().changeEvent(e)
        if e.type() == QEvent.Type.PaletteChange and self._icons:
            self.recolor()
