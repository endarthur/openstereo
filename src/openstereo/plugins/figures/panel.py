"""The Figures tab: pages of plots, keys, tables, images and text composed in
millimetres.

The editor of :mod:`.model` (a port of ``@gcu/compo``'s
editor): the page in the middle, the frames listed on the right above an
inspector for the selected frame (or the page, when none is selected).

* Click selects a frame (its whole group; Ctrl+click: the member alone),
  Shift+click adds to the selection, a drag on the empty page selects the
  frames wholly inside the box. A drag moves the selection; the eight
  handles of a single selected frame resize it (Shift on a corner keeps the
  aspect ratio). Both snap to the page edges, margins and centre, the other
  frames' edges and centres, and the grid; Alt turns snapping off.
* Arrows nudge 0.5 mm (Shift: 5 mm); Delete removes; Ctrl+D duplicates;
  Ctrl+G groups, Ctrl+Shift+G ungroups; Ctrl+wheel zooms. The Arrange menu
  aligns, distributes and matches sizes (a locked frame is the reference).
* Frames show a picture of their content rendered at the screen's
  resolution and kept until the frame, what it shows or the zoom changes:
  moving a frame never redraws the plots. Exports draw the page again in
  vectors (:func:`.draw.export_figure`).
"""
# Written for OpenStereo by Arthur Endlein and contributors, 2026.
# The OpenStereo authors may use, change and redistribute this code under any
# licence they choose (for example GPL-3.0-or-later, like OpenStereo itself).
from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import numpy as np

from PySide6.QtCore import QPointF, QRectF, QStandardPaths, Qt, QTimer
from PySide6.QtGui import QAction, QBrush, QColor, QImage, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGraphicsItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from openstereo.gui.icons import IconToolbar
from openstereo.gui.undo import ProjectState
from openstereo.i18n import N_, _

from .model import (
    BUILTIN_TEMPLATES,
    JOURNALS,
    PAGE_SIZES,
    Figure,
    Frame,
    builtin_template,
    from_template,
    letter_frames,
    multiples_grid,
    new_figure,
    snap_box,
)
from .draw import (
    FIGURE_SOURCES,
    TABLES,
    check_figure,
    export_atlas,
    export_figure,
    fit_radius,
    frame_figure,
    host_fields,
    image_src,
    parse_marks,
    parse_stations,
    read_figure_file,
    read_figures_file,
    shared_levels,
    simulate_vision,
    world_extent,
)
from .icons import install as _install_icons

_install_icons()

__all__ = ["FigurePanel"]

HANDLE_PX = 7  # handle size on screen
SELECT_COLOR = QColor("#2b7bd8")
GUIDE_COLOR = QColor("#e0338a")
MAX_DPI = 400.0

FIELD_HELP = [
    ("{fig}", N_("figure number (captions counted in reading order)")),
    ("{n}", N_("measurements in the visible datasets ({n:name} for one dataset)")),
    ("{datasets}", N_("names of the visible datasets")),
    ("{projection}", N_("the net's projection")),
    ("{hemisphere}", N_("the net's hemisphere")),
    ("{mean}", N_("Fisher mean of the first dataset ({mean:name} for another)")),
    ("{kappa::.1f}", N_("Fisher κ")),
    ("{a95::.1f}", N_("Fisher cone of confidence α95 (degrees)")),
    ("{v1}", N_("first eigenvector ({v2}, {v3} the others)")),
    ("{s1::.3f}", N_("first eigenvalue, normalised ({s2}, {s3} the others)")),
    ("{K::.2f}", N_("Woodcock K")),
    ("{C::.2f}", N_("Woodcock C")),
    ("{title}", N_("the figure's title")),
    ("{date}", N_("today (e.g. {date:DD/MM/YYYY})")),
]
TEXT_HELP = N_("**bold**, *italic*, $math$ (e.g. $\\sigma_1$, $\\kappa$), new lines, and fields such as "
               "{fig} or {n}. A field ending in @id is about that frame ({n@plot-2}); a text frame that "
               "refers to a plot (Refers to) gets its fields from that plot.")

CAPTION = N_("**Figure {fig}.** Poles of {n} measurements ({datasets}), {projection} net, {hemisphere}.")
ALIGN = [("left", N_("Align left edges")), ("hcenter", N_("Align centres (horizontal)")),
         ("right", N_("Align right edges")), ("top", N_("Align top edges")),
         ("vcenter", N_("Align middles (vertical)")), ("bottom", N_("Align bottom edges"))]


# ====================================================================== page items
class _PageItem(QGraphicsItem):
    """The paper: white, with its margins and grid (neither is printed)."""

    def __init__(self, panel):
        super().__init__()
        self.panel = panel
        self.setZValue(-1000)

    def boundingRect(self):
        w, h = self.panel.fig.page.mm
        return QRectF(-1, -1, w + 3, h + 3)

    def paint(self, p: QPainter, _opt, _w=None):
        page = self.panel.fig.page
        w, h = page.mm
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 60))
        p.drawRect(QRectF(0.8, 0.8, w, h))  # shadow
        p.setBrush(QColor("white"))
        p.drawRect(QRectF(0, 0, w, h))
        if page.grid.get("show") and page.grid.get("size", 0) > 0:
            g = float(page.grid["size"])
            p.setPen(QPen(QColor(0, 0, 0, 22), 0))
            x = g
            while x < w:
                p.drawLine(QPointF(x, 0), QPointF(x, h))
                x += g
            y = g
            while y < h:
                p.drawLine(QPointF(0, y), QPointF(w, y))
                y += g
        cx, cy, cw, ch = page.content_box()
        p.setPen(QPen(QColor("#9ab"), 0, Qt.PenStyle.DashLine))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(QRectF(cx, cy, cw, ch))


class _FrameItem(QGraphicsItem):
    """One frame: its rendered picture, its border, and when selected, the
    outline and the handles."""

    def __init__(self, panel, fid: str):
        super().__init__()
        self.panel = panel
        self.fid = fid
        self.image: QImage | None = None
        self.size = (1.0, 1.0)

    def frame(self):
        return self.panel.fig.frame(self.fid)

    def set_box(self, box):
        self.prepareGeometryChange()
        self.setPos(box[0], box[1])
        self.size = (box[2], box[3])

    def boundingRect(self):
        m = self.panel.handle_mm() * 1.5
        w, h = self.size
        return QRectF(-m, -m, w + 2 * m, h + 2 * m)

    def paint(self, p: QPainter, _opt, _w=None):
        w, h = self.size
        r = QRectF(0, 0, w, h)
        f = self.frame()
        if self.image is not None:
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            p.drawImage(r, self.image)
        else:
            p.fillRect(r, QColor(0, 0, 0, 12))
            p.setPen(QPen(QColor("#888"), 0))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, _("drawing…"))
        if f.style.get("border"):
            p.setPen(QPen(QColor("black"), 0.21))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(r)
        sel = self.fid in self.panel.selected
        if not sel and self.panel.show_outlines:
            p.setPen(QPen(QColor(0, 0, 0, 40), 0, Qt.PenStyle.DotLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(r)
        if sel:
            grouped = f.extra.get("group") is not None
            p.setPen(QPen(SELECT_COLOR, 0, Qt.PenStyle.DashLine if grouped else Qt.PenStyle.SolidLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(r)
            if len(self.panel.selected) == 1 and not f.locked:
                s = self.panel.handle_mm()
                p.setPen(QPen(SELECT_COLOR, 0))
                p.setBrush(QColor("white"))
                for hx, hy in _handle_points(w, h).values():
                    p.drawRect(QRectF(hx - s / 2, hy - s / 2, s, s))
        if f.locked:
            p.setPen(QPen(QColor("#a00"), 0))
            s = self.panel.handle_mm() * 1.6
            p.drawText(QRectF(w - s * 1.6, 0, s * 1.6, s * 1.2), Qt.AlignmentFlag.AlignCenter, "🔒")


def _handle_points(w, h) -> dict:
    return {"nw": (0, 0), "n": (w / 2, 0), "ne": (w, 0), "e": (w, h / 2), "se": (w, h), "s": (w / 2, h),
            "sw": (0, h), "w": (0, h / 2)}


# ====================================================================== the view
class _PageView(QGraphicsView):
    def __init__(self, panel):
        super().__init__()
        self.panel = panel
        self.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.drag = None  # ("move", start, boxes) | ("resize", handle, start, box) | ("band", start, item, add)
        self.auto_fit = True

    RULER = 18  # px

    def px_per_mm(self) -> float:
        return self.transform().m11()

    # ------------------------------------------------------------ rulers and guides
    def drawForeground(self, p: QPainter, rect):
        page = self.panel.fig.page
        w, h = page.mm
        pen = QPen(QColor("#00a7c4"), 0, Qt.PenStyle.DashLine)
        p.setPen(pen)
        for gx in page.guides.get("x", []):
            p.drawLine(QPointF(gx, -30), QPointF(gx, h + 30))
        for gy in page.guides.get("y", []):
            p.drawLine(QPointF(-30, gy), QPointF(w + 30, gy))
        if self.drag is not None and self.drag[0] == "guide" and self.drag[3] is not None:
            p.setPen(QPen(GUIDE_COLOR, 0))
            v = self.drag[3]
            if self.drag[1] == "x":
                p.drawLine(QPointF(v, -30), QPointF(v, h + 30))
            else:
                p.drawLine(QPointF(-30, v), QPointF(w + 30, v))
        # the rulers, in the viewport's pixels
        p.save()
        p.resetTransform()
        vp = self.viewport().rect()
        R = self.RULER
        p.fillRect(0, 0, vp.width(), R, QColor("#e9e9e9"))
        p.fillRect(0, 0, R, vp.height(), QColor("#e9e9e9"))
        sel = self.panel.selected
        if sel:
            x0, y0, bw, bh = self.panel.fig.bounds(sel)
            a, b = self.mapFromScene(QPointF(x0, y0)), self.mapFromScene(QPointF(x0 + bw, y0 + bh))
            p.fillRect(a.x(), 0, b.x() - a.x(), R, QColor(43, 123, 216, 60))
            p.fillRect(0, a.y(), R, b.y() - a.y(), QColor(43, 123, 216, 60))
        s = self.px_per_mm()
        step = next((st for st in (1, 2, 5, 10, 20, 50, 100) if st * s >= 6), 100)
        major = step * 5 if step in (1, 2) else step * 2 if step == 5 else step * 5
        p.setPen(QPen(QColor("#555555"), 1))
        font = p.font()
        font.setPointSizeF(7)
        p.setFont(font)
        origin = self.mapFromScene(QPointF(0, 0))
        mm = -step * int(max(origin.x(), 0) / (step * s) + 1)
        while True:
            x = self.mapFromScene(QPointF(mm, 0)).x()
            if x > vp.width():
                break
            if x >= R:
                big = mm % major == 0
                p.drawLine(x, R, x, R - (8 if big else 4))
                if big:
                    p.drawText(x + 2, 9, f"{mm:g}")
            mm += step
        mm = -step * int(max(origin.y(), 0) / (step * s) + 1)
        while True:
            y = self.mapFromScene(QPointF(0, mm)).y()
            if y > vp.height():
                break
            if y >= R:
                big = mm % major == 0
                p.drawLine(R, y, R - (8 if big else 4), y)
                if big:
                    p.save()
                    p.translate(9, y + 2)
                    p.rotate(-90)
                    p.drawText(-20, 0, f"{mm:g}")
                    p.restore()
            mm += step
        p.fillRect(0, 0, R, R, QColor("#d8d8d8"))
        p.restore()

    def _guide_at(self, e):
        """(axis, index) of the guide under the pointer (4 px), or None."""
        pos = e.position()
        page = self.panel.fig.page
        for axis in ("x", "y"):
            for k, v in enumerate(page.guides.get(axis, [])):
                q = self.mapFromScene(QPointF(v, v))
                if (axis == "x" and abs(q.x() - pos.x()) <= 4) or (axis == "y" and abs(q.y() - pos.y()) <= 4):
                    return axis, k
        return None

    def _in_ruler(self, e) -> str | None:
        """The axis of the guide a drag from here makes: the top ruler makes
        horizontal guides (a y), the left one vertical guides (an x)."""
        pos = e.position()
        if pos.y() < self.RULER and pos.x() > self.RULER:
            return "y"
        if pos.x() < self.RULER and pos.y() > self.RULER:
            return "x"
        return None

    def zoom_fit(self):
        w, h = self.panel.fig.page.mm
        self.resetTransform()
        r = self.viewport().rect()
        s = min((r.width() - 30) / max(w, 1), (r.height() - 30) / max(h, 1))
        if s > 0:
            self.scale(s, s)
        self.centerOn(w / 2, h / 2)
        self.auto_fit = True
        self.panel.schedule_render()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.auto_fit:
            self.zoom_fit()

    def wheelEvent(self, e):
        if e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            f = 1.15 if e.angleDelta().y() > 0 else 1 / 1.15
            self.scale(f, f)
            self.auto_fit = False
            self.panel.schedule_render()
            self.viewport().update()
        else:
            super().wheelEvent(e)

    # ------------------------------------------------------------ mouse
    def _mm(self, e) -> QPointF:
        return self.mapToScene(e.position().toPoint())

    def _handle_at(self, pt: QPointF) -> str | None:
        sel = self.panel.selected
        if len(sel) != 1:
            return None
        f = self.panel.fig.frame(sel[0])
        if f.locked:
            return None
        tol = self.panel.handle_mm()
        for name, (hx, hy) in _handle_points(f.box[2], f.box[3]).items():
            if abs(pt.x() - (f.box[0] + hx)) <= tol and abs(pt.y() - (f.box[1] + hy)) <= tol:
                return name
        return None

    def _frame_at(self, pt: QPointF) -> str | None:
        for f in reversed(self.panel.fig.frames):
            x, y, w, h = f.box
            if not f.hidden and x <= pt.x() <= x + w and y <= pt.y() <= y + h:
                return f.id
        return None

    def mousePressEvent(self, e):
        if e.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(e)
            return
        pt = self._mm(e)
        axis = self._in_ruler(e)
        if axis is not None:  # a new guide, dragged out of a ruler
            self.drag = ("guide", axis, None, None)
            return
        handle = self._handle_at(pt)
        if handle is not None:
            f = self.panel.fig.frame(self.panel.selected[0])
            self.drag = ("resize", handle, pt, list(f.box))
            return
        guide = self._guide_at(e)
        if guide is not None:
            axis, k = guide
            self.drag = ("guide", axis, k, self.panel.fig.page.guides[axis][k])
            return
        fid = self._frame_at(pt)
        mods = e.modifiers()
        shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)
        member = bool(mods & Qt.KeyboardModifier.ControlModifier)
        if fid is None:
            if not shift:
                self.panel.select([])
            band = self.scene().addRect(QRectF(pt, pt), QPen(SELECT_COLOR, 0, Qt.PenStyle.DashLine),
                                        QBrush(QColor(43, 123, 216, 30)))
            band.setZValue(2000)
            self.drag = ("band", pt, band, shift)
            return
        unit = [fid] if member else self.panel.fig.group_of(fid)
        if shift:
            sel = list(self.panel.selected)
            if fid in sel:
                sel = [i for i in sel if i not in unit]
            else:
                sel += [i for i in unit if i not in sel]
            self.panel.select(sel)
        elif fid not in self.panel.selected:
            self.panel.select(unit)
        movable = [i for i in self.panel.selected if not self.panel.fig.frame(i).locked]
        self.drag = ("move", pt, {i: list(self.panel.fig.frame(i).box) for i in movable}) if movable else None

    def mouseMoveEvent(self, e):
        pt = self._mm(e)
        if self.drag is None:
            h = self._handle_at(pt)
            cursors = {"nw": Qt.CursorShape.SizeFDiagCursor, "se": Qt.CursorShape.SizeFDiagCursor,
                       "ne": Qt.CursorShape.SizeBDiagCursor, "sw": Qt.CursorShape.SizeBDiagCursor,
                       "n": Qt.CursorShape.SizeVerCursor, "s": Qt.CursorShape.SizeVerCursor,
                       "e": Qt.CursorShape.SizeHorCursor, "w": Qt.CursorShape.SizeHorCursor}
            self.viewport().setCursor(cursors.get(h, Qt.CursorShape.ArrowCursor))
            return
        snap = not (e.modifiers() & Qt.KeyboardModifier.AltModifier)
        fig = self.panel.fig
        if self.drag[0] == "guide":
            _k, axis, idx, _v = self.drag
            v = pt.x() if axis == "x" else pt.y()
            if snap:  # the grid when it snaps, else half millimetres
                g = float(fig.page.grid.get("size", 1.0)) if fig.page.grid.get("snap") else 0.5
                v = round(v / g) * g
            self.drag = ("guide", axis, idx, v)
            self.viewport().update()
            return
        if self.drag[0] == "band":
            _k, start, band, _add = self.drag
            band.setRect(QRectF(start, pt).normalized())
            return
        if self.drag[0] == "move":
            _k, start, boxes = self.drag
            dx, dy = pt.x() - start.x(), pt.y() - start.y()
            x0 = min(b[0] for b in boxes.values()) + dx
            y0 = min(b[1] for b in boxes.values()) + dy
            x1 = max(b[0] + b[2] for b in boxes.values()) + dx
            y1 = max(b[1] + b[3] for b in boxes.values()) + dy
            union = [x0, y0, x1 - x0, y1 - y0]
            guides = []
            if snap:
                snapped, guides = snap_box(union, fig, moving_ids=set(boxes), tol=self.panel.snap_mm())
                dx += snapped[0] - x0
                dy += snapped[1] - y0
            for fid, b in boxes.items():
                fig.frame(fid).box = [b[0] + dx, b[1] + dy, b[2], b[3]]
            self.panel.show_guides(guides)
        else:
            _k, handle, start, b = self.drag
            dx, dy = pt.x() - start.x(), pt.y() - start.y()
            x, y, w, h = b
            edges = []
            if "w" in handle:
                x, w = x + dx, w - dx
                edges.append("x0")
            if "e" in handle:
                w = w + dx
                edges.append("x1")
            if "n" in handle:
                y, h = y + dy, h - dy
                edges.append("y0")
            if "s" in handle:
                h = h + dy
                edges.append("y1")
            keep = len(handle) == 2 and bool(e.modifiers() & Qt.KeyboardModifier.ShiftModifier) and b[3] > 0
            if keep:
                ratio = b[2] / b[3]
                if abs(w / ratio - b[3]) > abs(h * ratio - b[2]):
                    nh = w / ratio
                    if "n" in handle:
                        y -= nh - h
                    h = nh
                else:
                    nw = h * ratio
                    if "w" in handle:
                        x -= nw - w
                    w = nw
            box = [x, y, max(w, 2.0), max(h, 2.0)]
            guides = []
            if snap and not keep:
                box, guides = snap_box(box, fig, moving_ids={self.panel.selected[0]}, tol=self.panel.snap_mm(),
                                       edges=tuple(edges))
            fig.frame(self.panel.selected[0]).box = box
            self.panel.show_guides(guides)
        self.panel.sync_items(render=False)

    def mouseReleaseEvent(self, e):
        if self.drag is not None and self.drag[0] == "guide":
            _k, axis, idx, v = self.drag
            self.drag = None
            guides = self.panel.fig.page.guides.setdefault(axis, [])
            back = self._in_ruler(e) == axis or (e.position().x() < self.RULER if axis == "x"
                                                 else e.position().y() < self.RULER)
            if back:  # dragged back to its ruler: gone
                if idx is not None:
                    del guides[idx]
            elif v is not None:
                if idx is None:
                    guides.append(round(v, 2))
                else:
                    guides[idx] = round(v, 2)
            else:
                self.viewport().update()
                return
            self.panel.edited()
            self.viewport().update()
            return
        if self.drag is not None and self.drag[0] == "band":
            _k, _start, band, add = self.drag
            r = band.rect()
            self.scene().removeItem(band)
            self.drag = None
            if r.width() > 0.5 or r.height() > 0.5:
                inside = [f.id for f in self.panel.fig.frames if not f.hidden
                          and r.contains(QRectF(f.box[0], f.box[1], f.box[2], f.box[3]))]
                units = [i for fid in inside for i in self.panel.fig.group_of(fid)]
                sel = (list(self.panel.selected) if add else []) + units
                self.panel.select(list(dict.fromkeys(sel)))
            return
        if self.drag is not None:
            moved = self.drag[0] == "resize" or any(
                self.panel.fig.frame(i).box != b for i, b in self.drag[2].items())
            self.drag = None
            self.panel.show_guides([])
            if moved:
                self.panel.edited()
        super().mouseReleaseEvent(e)

    def mouseDoubleClickEvent(self, e):
        fid = self._frame_at(self._mm(e))
        if fid is not None:
            self.panel.select([fid])
            if self.panel.fig.frame(fid).kind == "text":
                self.panel.focus_text_editor()

    def keyPressEvent(self, e):
        step = 5.0 if e.modifiers() & Qt.KeyboardModifier.ShiftModifier else 0.5
        moves = {Qt.Key.Key_Left: (-step, 0), Qt.Key.Key_Right: (step, 0), Qt.Key.Key_Up: (0, -step),
                 Qt.Key.Key_Down: (0, step)}
        if e.key() in moves and self.panel.selected:
            dx, dy = moves[e.key()]
            for fid in self.panel.selected:
                f = self.panel.fig.frame(fid)
                if not f.locked:
                    f.box = [f.box[0] + dx, f.box[1] + dy, f.box[2], f.box[3]]
            self.panel.edited()
        elif e.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.panel.delete_selected()
        elif e.key() == Qt.Key.Key_Escape:
            self.panel.select([])
        else:
            super().keyPressEvent(e)

    def contextMenuEvent(self, e):
        if e.pos().x() < self.RULER or e.pos().y() < self.RULER:  # on a ruler
            m = QMenu(self)
            page = self.panel.fig.page

            def clear():
                page.guides = {"x": [], "y": []}
                self.panel.edited()
                self.viewport().update()
            m.addAction(_("Clear the guides"), clear).setEnabled(bool(page.guides.get("x") or page.guides.get("y")))
            m.exec(e.globalPos())
            return
        fid = self._frame_at(self.mapToScene(e.pos()))
        if fid is None:
            return
        if fid not in self.panel.selected:
            self.panel.select(self.panel.fig.group_of(fid))
        m = QMenu(self)
        m.addAction(_("Duplicate"), self.panel.duplicate_selected)
        if self.panel.fig.frame(fid).kind == "plot":
            m.addAction(_("Small multiples…"), self.panel.small_multiples_dialog)
        m.addSeparator()
        m.addAction(_("Group"), self.panel.group_selected)
        m.addAction(_("Ungroup"), self.panel.ungroup_selected)
        m.addSeparator()
        m.addAction(_("Bring to front"), lambda: self.panel.restack(True))
        m.addAction(_("Send to back"), lambda: self.panel.restack(False))
        m.addSeparator()
        locked = self.panel.fig.frame(fid).locked
        m.addAction(_("Unlock") if locked else _("Lock"), lambda: self.panel.set_locked(not locked))
        m.addAction(_("Delete"), self.panel.delete_selected)
        m.exec(e.globalPos())


# ====================================================================== dialogs
class _MultiplesDialog(QDialog):
    """Small multiples of a plot frame: one copy per dataset, in a grid over
    the frame's box."""

    def __init__(self, names, chosen, parent=None):
        super().__init__(parent)
        self.setWindowTitle(_("Small multiples"))
        lay = QFormLayout(self)
        self.list = QListWidget()
        for n in names:
            it = QListWidgetItem(n)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Checked if n in chosen else Qt.CheckState.Unchecked)
            self.list.addItem(it)
        lay.addRow(_("One plot per dataset"), self.list)
        self.cols = QSpinBox()
        self.cols.setRange(1, 12)
        self.cols.setValue(min(max(len(chosen), 1), 3))
        lay.addRow(_("Columns"), self.cols)
        self.captions = QCheckBox(_("A caption above each, with its dataset's name"))
        self.captions.setChecked(True)
        lay.addRow(self.captions)
        self.same = QCheckBox(_("The same net radius in every copy"))
        self.same.setChecked(True)
        lay.addRow(self.same)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addRow(bb)

    def names(self):
        return [self.list.item(i).text() for i in range(self.list.count())
                if self.list.item(i).checkState() == Qt.CheckState.Checked]


# ====================================================================== the panel
class FigurePanel(QWidget):
    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self.ctl = controller
        self.index = 0  # the figure shown
        self.selected: list[str] = []
        self.show_outlines = True
        self.cache: dict[str, tuple] = {}  # frame id -> (key, QImage)
        self.items: dict[str, _FrameItem] = {}
        self._guides = []
        self._building_inspector = False
        self._scratch: Figure | None = None
        self._stale = False
        self._text_edit = None
        self.templates_dir = Path(QStandardPaths.writableLocation(
            QStandardPaths.StandardLocation.AppDataLocation)) / "figure-templates"

        self.scene = QGraphicsScene(self)
        self.view = _PageView(self)
        self.view.setScene(self.scene)
        self.view.setBackgroundBrush(QBrush(QColor("#6b6f75")))
        self.page_item = _PageItem(self)
        self.scene.addItem(self.page_item)

        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(120)
        self._render_timer.timeout.connect(lambda: self.render_frames())
        self._rendered_this_round: set = set()

        self._build_toolbar()

        # side: frame list and inspector
        self.frame_list = QListWidget()
        self.frame_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.frame_list.itemSelectionChanged.connect(self._list_selection)
        self.frame_list.itemChanged.connect(self._list_item_changed)
        self.inspector = QWidget()
        self.form = QFormLayout(self.inspector)
        self.form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.inspector)
        side = QSplitter(Qt.Orientation.Vertical)
        frames_box = QWidget()
        fl = QVBoxLayout(frames_box)
        fl.setContentsMargins(0, 0, 0, 0)
        fl.addWidget(QLabel(_("Frames (front first)")))
        fl.addWidget(self.frame_list)
        side.addWidget(frames_box)
        side.addWidget(scroll)
        side.setSizes([150, 450])

        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(self.view)
        split.addWidget(side)
        split.setStretchFactor(0, 1)
        split.setSizes([800, 300])
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.toolbar)
        lay.addWidget(split)

        for keys, slot in (("Ctrl+D", self.duplicate_selected), ("Ctrl+G", self.group_selected),
                           ("Ctrl+Shift+G", self.ungroup_selected),
                           ("Ctrl+A", lambda: self.select([f.id for f in self.fig.frames if not f.hidden])),
                           ("Ctrl+C", self.copy_selected), ("Ctrl+V", self.paste),
                           ("Ctrl+Alt+Left", lambda: self.align("left")), ("Ctrl+Alt+Right", lambda: self.align("right")),
                           ("Ctrl+Alt+Up", lambda: self.align("top")), ("Ctrl+Alt+Down", lambda: self.align("bottom")),
                           ("Ctrl+Alt+H", lambda: self.align("hcenter")), ("Ctrl+Alt+V", lambda: self.align("vcenter")),
                           ("Ctrl+Alt+Shift+H", lambda: self.distribute("h")),
                           ("Ctrl+Alt+Shift+V", lambda: self.distribute("v"))):
            sc = QShortcut(QKeySequence(keys), self.view)
            sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            sc.activated.connect(slot)

        self.ctl.changed.connect(self._project_changed)
        self.ctl.structure_changed.connect(self._project_changed)
        self._project_changed()

    # ------------------------------------------------------------ toolbar
    def _menu_tool(self, tb, icon, text, tip, menu):
        a = tb.add_tool(icon, text, tip)
        a.setMenu(menu)
        btn = tb.widgetForAction(a)
        if isinstance(btn, QToolButton):
            btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        return a

    def _build_toolbar(self):
        tb = self.toolbar = IconToolbar(self)
        self.fig_combo = QComboBox()
        self.fig_combo.setMinimumWidth(140)
        self.fig_combo.setToolTip(_("The figure shown"))
        self.fig_combo.activated.connect(self._figure_chosen)
        tb.addWidget(self.fig_combo)
        self.new_menu = QMenu(self)
        self.new_menu.aboutToShow.connect(self._fill_new_menu)
        self._menu_tool(tb, "fig_new", _("New figure"), _("New figure: blank, or from a template"), self.new_menu)
        tb.add_tool("open", _("Open a figure"), _("Open a figure: a .compo.json file, or a PDF exported by "
                                                  "OpenStereo (it carries its figure)"), self.open_figure_dialog)
        tb.add_tool("fig_delete", _("Delete figure"), _("Delete this figure"), self.delete_figure)
        tb.addSeparator()
        tb.add_tool("add_net", _("Stereonet"), _("Add the stereonet"), lambda: self.add_plot("stereonet"))
        tb.add_tool("add_rose", _("Rose diagram"), _("Add the rose diagram"), lambda: self.add_plot("rose"))
        tb.add_tool("add_fabric", _("Fabric diagrams"), _("Add the fabric diagrams (Vollmer, Woodcock)"),
                    lambda: self.add_plot("fabric"))
        self.plot_menu = QMenu(self)
        self.plot_menu.aboutToShow.connect(self._fill_plot_menu)
        self._menu_tool(tb, "add_plot", _("More plots"), _("Add another plot: 3D, paleostress, and the plugins' "
                                                           "plots"), self.plot_menu)
        tb.add_tool("add_key", _("Key"), _("Add a key: the legend and colour bars of the nearest stereonet"),
                    self.add_key)
        tb.add_tool("add_table", _("Table"), _("Add a table: eigenvectors, Fisher statistics, or your own"),
                    self.add_table)
        tb.add_tool("add_image", _("Image"), _("Add an image (a photograph, a map)"), self.add_image_dialog)
        tb.add_tool("add_map", _("Map"), _("Add a map: small nets at the stations' coordinates, over a map "
                                           "image or plain axes"), self.add_map)
        tb.add_tool("add_text", _("Text"), _("Add a text frame"), self.add_text)
        tb.add_tool("add_caption", _("Caption"), _("Add a caption across the page, below the frames"),
                    self.add_caption)
        tb.add_tool("letters", _("Panel letters"), _("Letter the plots (a), (b), … in reading order"),
                    self.add_letters)
        tb.addSeparator()
        arrange = QMenu(self)
        for how, label in ALIGN:
            arrange.addAction(_(label), lambda h=how: self.align(h))
        arrange.addSeparator()
        arrange.addAction(_("Distribute horizontally"), lambda: self.distribute("h"))
        arrange.addAction(_("Distribute vertically"), lambda: self.distribute("v"))
        arrange.addSeparator()
        arrange.addAction(_("Same width (as the first selected)"), lambda: self.match_size("width"))
        arrange.addAction(_("Same height (as the first selected)"), lambda: self.match_size("height"))
        arrange.addAction(_("Same size (as the first selected)"), lambda: self.match_size("both"))
        arrange.addAction(_("Same net size (the largest all hold)"), self.same_net_size)
        arrange.addSeparator()
        arrange.addAction(_("Group") + "\tCtrl+G", self.group_selected)
        arrange.addAction(_("Ungroup") + "\tCtrl+Shift+G", self.ungroup_selected)
        self._menu_tool(tb, "arrange", _("Arrange"), _("Align, distribute, match sizes, group (a locked frame "
                                                       "is the reference)"), arrange)
        tb.add_tool("multiples", _("Small multiples"), _("Repeat the selected plot once per dataset, in a grid"),
                    self.small_multiples_dialog)
        tb.addSeparator()
        tb.add_tool("check", _("Check"), _("Check the figure for a journal: type and line sizes, image "
                                           "resolution, frames off the page or overlapping, empty fields"),
                    self.check_dialog)
        self.preview = QComboBox()
        for key, label in (("", _("Colours")), ("greyscale", _("Greyscale (print)")),
                           ("deuteranopia", _("Deuteranopia")), ("protanopia", _("Protanopia")),
                           ("tritanopia", _("Tritanopia"))):
            self.preview.addItem(label, key)
        self.preview.setToolTip(_("Preview the page as printed in greyscale or as seen with a colour-vision "
                                  "deficiency (the screen only; exports keep the colours)"))
        self.preview.currentIndexChanged.connect(lambda _i: self.schedule_render())
        tb.addWidget(self.preview)
        tb.addSeparator()
        tb.add_tool("zoom_fit", _("Fit"), _("Fit the page in the window"), self.view.zoom_fit)
        tb.add_tool("export", _("Export"), _("Export the figure: PDF (it carries the figure), SVG, EPS, PNG, "
                                             "TIFF, or the figure alone (.compo.json)"), self.export_dialog)

    def _fill_plot_menu(self):
        self.plot_menu.clear()
        for key, src in FIGURE_SOURCES.items():
            self.plot_menu.addAction(_(src.title), lambda k=key: self.add_plot(k))

    def _fill_new_menu(self):
        m = self.new_menu
        m.clear()
        m.addAction(_("Blank page, 2 columns wide"), self.new_figure)
        m.addSeparator()
        for key, (title, _fn) in BUILTIN_TEMPLATES.items():
            m.addAction(_(title), lambda k=key: self.new_from_builtin(k))
        user = self.user_templates()
        if user:
            m.addSeparator()
            for _path, tpl in user:
                m.addAction(tpl.title, lambda t=tpl: self.new_from_template(t))
        m.addSeparator()
        m.addAction(_("Save this figure as a template…"), self.save_template_dialog)

    # ------------------------------------------------------------ the figure
    @property
    def figures(self) -> list:
        return self.ctl.project.extra("figures")

    @property
    def fig(self) -> Figure:
        """The figure shown. A project without figures shows a scratch one,
        added to the project by its first edit (opening the tab changes
        nothing)."""
        if not self.figures:
            if self._scratch is None:
                self._scratch = new_figure(_("Figure {n}").format(n=1))
            return self._scratch
        self.index = min(self.index, len(self.figures) - 1)
        return self.figures[self.index]

    def handle_mm(self) -> float:
        return HANDLE_PX / max(self.view.px_per_mm(), 1e-6)

    def snap_mm(self) -> float:
        return 6.0 / max(self.view.px_per_mm(), 1e-6)

    def env(self) -> dict:
        return {"project": self.ctl.project, "fields": host_fields(self.ctl.project, self.fig),
                "font_size": self.fig.font_size}

    def _adopt_scratch(self):
        if not self.figures and self._scratch is not None:
            self.figures.append(self._scratch)
            self.index = 0
        self._scratch = None

    def edited(self):
        """A change of the figure: one undo step, then the pictures."""
        self._adopt_scratch()
        self.sync_items(render=True)
        self._refresh_list()
        self._build_inspector()
        self.ctl.notify()

    def _project_changed(self):
        if not self.isVisible() and self.items:
            self._stale = True
            return
        self._stale = False
        self.selected = [i for i in self.selected if any(f.id == i for f in self.fig.frames)]
        self._refresh_figures()
        self.sync_items(render=True)
        self._refresh_list()
        self._build_inspector()

    def showEvent(self, e):
        super().showEvent(e)
        if self._stale:
            self._project_changed()
        if self.view.auto_fit:
            QTimer.singleShot(0, self.view.zoom_fit)

    def _refresh_figures(self):
        self.fig_combo.blockSignals(True)
        self.fig_combo.clear()
        for f in (self.figures or [self.fig]):
            self.fig_combo.addItem(f.title)
        self.fig_combo.setCurrentIndex(min(self.index, self.fig_combo.count() - 1))
        self.fig_combo.blockSignals(False)
        w, h = self.fig.page.mm
        self.scene.setSceneRect(QRectF(-30, -30, w + 60, h + 60))
        self.page_item.prepareGeometryChange()
        self.page_item.update()

    def _show_figure(self, index):
        self.index = index
        self.selected = []
        self.cache.clear()
        for it in list(self.items.values()):
            self.scene.removeItem(it)
        self.items.clear()
        self._project_changed()
        self.view.zoom_fit()

    def _figure_chosen(self, i):
        self._show_figure(i)

    def _add_figure(self, fig: Figure):
        if self._scratch is not None and not self._scratch.frames:
            self._scratch = None  # an untouched scratch page is not kept
        self._adopt_scratch()
        self.figures.append(fig)
        self.ctl.notify_structure()
        self._show_figure(len(self.figures) - 1)

    def new_figure(self):
        self._add_figure(new_figure(_("Figure {n}").format(n=len(self.figures) + 1)))

    def new_from_builtin(self, key: str):
        self._add_figure(builtin_template(key, _("Figure {n}").format(n=len(self.figures) + 1), _))

    def new_from_template(self, tpl: Figure):
        self._add_figure(from_template(tpl, _("Figure {n}").format(n=len(self.figures) + 1)))

    def delete_figure(self):
        if not self.figures:
            return
        if self.fig.frames and QMessageBox.question(
                self, _("Delete figure"), _("Delete the figure {title!r} and its frames?").format(
                    title=self.fig.title)) != QMessageBox.StandardButton.Yes:
            return
        del self.figures[self.index]
        self.ctl.notify_structure()
        self._show_figure(max(self.index - 1, 0))

    # ------------------------------------------------------------ templates and files
    def user_templates(self) -> list:
        out = []
        if self.templates_dir.is_dir():
            for path in sorted(self.templates_dir.glob("*.compo.json")):
                try:
                    out.append((path, read_figure_file(path)))
                except (ValueError, OSError, KeyError):
                    continue
        return out

    def save_template(self, name: str) -> Path:
        tpl = Figure.from_dict(copy.deepcopy(self.fig.to_dict()))
        tpl.title = name
        tpl.template = True
        self.templates_dir.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^\w\- ]+", "_", name).strip() or "template"
        path = self.templates_dir / f"{safe}.compo.json"
        export_figure(tpl, self.env(), path)
        return path

    def save_template_dialog(self):
        name, ok = QInputDialog.getText(self, _("Save as a template"), _("Template name"), text=self.fig.title)
        if ok and name.strip():
            path = self.save_template(name.strip())
            self.ctl.status.emit(_("Template saved: {path}").format(path=path))

    def open_figure(self, path) -> Figure:
        """The figures of a file (a PDF of several pages carries them all) as new figures; returns the first."""
        figs = read_figures_file(path)
        for fig in figs:
            fig.template = False
            self._add_figure(fig)
        return figs[0]

    def open_figure_dialog(self):
        path, _flt = QFileDialog.getOpenFileName(self, _("Open a figure"), "",
                                                 _("Figures (*.compo.json *.pdf);;All files (*)"))
        if not path:
            return
        try:
            self.open_figure(path)
        except (ValueError, OSError, KeyError) as exc:
            QMessageBox.warning(self, _("Open a figure"), str(exc))

    # ------------------------------------------------------------ frames
    def _free_box(self, w, h) -> list[float]:
        """Where a new frame goes: right of the last frame in the top row if
        it fits, else below everything, inside the margins."""
        cx, cy, cw, ch = self.fig.page.content_box()
        frames = [f for f in self.fig.frames if not f.hidden and not f.content.get("letter")]
        if not frames:
            return [cx, cy, min(w, cw), min(h, ch)]
        right = max(f.box[0] + f.box[2] for f in frames)
        top = min(f.box[1] for f in frames)
        if right + 2 + w <= cx + cw + 0.01:
            return [right + 2, top, w, h]
        bottom = max(f.box[1] + f.box[3] for f in frames)
        return [cx, bottom + 2, min(w, cw), h]

    def _add(self, kind, w, h, content):
        self._adopt_scratch()
        f = self.fig.add(kind, self._free_box(w, h), content)
        self.selected = [f.id]
        self.edited()
        return f

    def add_plot(self, source: str):
        cw = self.fig.page.content_box()[2]
        size = {"stereonet": (80, 80), "rose": (56, 56), "fabric": (cw, 55), "3d": (70, 70),
                "paleostress": (cw, 90)}.get(source, (90, 70))
        content = {"source": source}
        if FIGURE_SOURCES[source].keys_option:
            content["keys"] = "none"
        return self._add("plot", min(size[0], cw), size[1], content)

    def add_key(self):
        plots = [f for f in self.fig.frames if f.kind == "plot" and f.content.get("source") == "stereonet"]
        content = {"of": plots[-1].id} if plots else {}
        return self._add("key", 40, 62, content)

    def add_table(self):
        return self._add("table", self.fig.page.content_box()[2], 25, {"table": "eigen"})

    def add_image(self, path):
        from PIL import Image
        with Image.open(path) as im:
            iw, ih = im.size
        w = min(60.0, self.fig.page.content_box()[2])
        return self._add("image", w, w * ih / max(iw, 1), {"src": image_src(path), "fit": "contain",
                                                           "name": Path(path).name})

    def add_image_dialog(self):
        path, _flt = QFileDialog.getOpenFileName(self, _("Add an image"), "",
                                                 _("Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.gif *.webp)"))
        if path:
            self.add_image(path)

    def add_map(self):
        """A map frame, its stations listed from the datasets (coordinates to fill)."""
        rows = [_("station\tx\ty\tdataset")] + [f"{it.name}\t\t\t{it.name}" for it in self.ctl.project.items]
        cw = self.fig.page.content_box()[2]
        return self._add("map", cw, min(cw * 0.7, 120.0), {"stations": "\n".join(rows[:1]), "radius": 8.0,
                                                           "north": True, "labels": True,
                                                           "draft": "\n".join(rows)})

    LINE_COLOURS = ["#1b1b1b", "#c0392b", "#1f78b4", "#33a02c", "#6a3d9a", "#b15928"]

    def set_map_image(self, frame, path):
        """A map frame's image; placed by its world file when it has one."""
        from PIL import Image
        with Image.open(path) as im:
            w, h = im.size
        ext = world_extent(path, w, h)
        frame.content["src"] = image_src(path)
        if ext is not None:
            frame.content["extent"] = ext
            self.ctl.status.emit(_("Map image placed by its world file"))
        self.edited()

    def add_map_lines(self, frame, path, layer=None):
        """A line layer of a GeoPackage or shapefile, kept in the map frame."""
        from .draw import read_map_lines
        lines = read_map_lines(path, layer)
        if not lines:
            raise ValueError(_("no lines in {name}").format(name=Path(path).name))
        vec = frame.content.setdefault("vectors", [])
        vec.append({"name": layer or Path(path).stem, "lines": lines, "width": 0.8,
                    "color": self.LINE_COLOURS[len(vec) % len(self.LINE_COLOURS)]})
        self.edited()

    def check(self) -> list[dict]:
        return check_figure(self.fig, self.env())

    def check_dialog(self):
        issues = self.check()
        dlg = QDialog(self)
        dlg.setWindowTitle(_("Check the figure"))
        lay = QVBoxLayout(dlg)
        if not issues:
            lay.addWidget(QLabel(_("Nothing to report for {journal}.").format(
                journal=_(JOURNALS.get(self.fig.props.get("journal", "generic"), JOURNALS["generic"])[0]))))
        lst = QListWidget()
        for iss in issues:
            mark = "✖" if iss["level"] == "error" else "⚠"
            it = QListWidgetItem(f"{mark}  {iss['frame'] or _('page')}: {iss['message']}")
            it.setData(Qt.ItemDataRole.UserRole, iss["frame"])
            lst.addItem(it)
        lst.itemDoubleClicked.connect(lambda it: it.data(Qt.ItemDataRole.UserRole) and
                                      self.select([it.data(Qt.ItemDataRole.UserRole)]))
        if issues:
            lay.addWidget(QLabel(_("Double-click a line to select its frame.")))
            lay.addWidget(lst)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        bb.rejected.connect(dlg.reject)
        lay.addWidget(bb)
        dlg.resize(560, 320)
        dlg.exec()

    def add_text(self):
        return self._add("text", 60, 12, {"md": _("Text"), "align": "left"})

    def add_caption(self):
        self._adopt_scratch()
        cx, cy, cw, ch = self.fig.page.content_box()
        frames = [f for f in self.fig.frames if not f.hidden]
        y = max((f.box[1] + f.box[3] for f in frames), default=cy) + 2
        f = self.fig.add("text", [cx, y, cw, 12], {"md": _(CAPTION), "align": "left"})
        self.selected = [f.id]
        self.edited()
        return f

    def add_letters(self):
        self._adopt_scratch()
        letter_frames(self.fig)
        self.selected = []
        self.edited()

    def delete_selected(self):
        for fid in list(self.selected):
            if not self.fig.frame(fid).locked:
                self.fig.remove(fid)
        self.selected = []
        self.edited()

    def duplicate_selected(self):
        new = []
        groups = {}
        for fid in list(self.selected):
            f = self.fig.frame(fid)
            extra = {k: v for k, v in f.extra.items() if k != "group"}
            g = self.fig.add(f.kind, [f.box[0] + 5, f.box[1] + 5, f.box[2], f.box[3]], copy.deepcopy(f.content),
                             style=dict(f.style), extra=extra)
            if f.extra.get("group"):
                groups.setdefault(f.extra["group"], []).append(g.id)
            new.append(g.id)
        for ids in groups.values():  # a duplicated group is a new group
            self.fig.group(ids)
        if new:
            self.selected = new
            self.edited()

    # ------------------------------------------------------------ the clipboard
    MIME = "application/x-compo-frames"

    def selection_figure(self) -> Figure | None:
        """The selected frames on a page of their own, as large as they are."""
        if not self.selected:
            return None
        x0, y0, w, h = self.fig.bounds(self.selected)
        out = Figure(title=self.fig.title, font_size=self.fig.font_size)
        out.page.size, out.page.width, out.page.height, out.page.margins = "custom", w, h, [0, 0, 0, 0]
        for f in self.fig.frames:
            if f.id in self.selected:
                g = Frame.from_dict(copy.deepcopy(f.to_dict()))
                g.box = [f.box[0] - x0, f.box[1] - y0, f.box[2], f.box[3]]
                out.frames.append(g)
        return out

    def copy_selected(self):
        """The selection to the clipboard: as frames (to paste in a figure),
        and as a picture (PNG, 300 dpi, and SVG) for other programs."""
        import io as _io

        from PySide6.QtCore import QMimeData
        from PySide6.QtWidgets import QApplication

        from .draw import page_figure
        part = self.selection_figure()
        if part is None:
            return
        data = QMimeData()
        data.setData(self.MIME, json.dumps([f.to_dict() for f in part.frames]).encode("utf-8"))
        page = page_figure(part, {**self.env(), "font_size": self.fig.font_size}, dpi=300.0)
        png, svg = _io.BytesIO(), _io.BytesIO()
        page.savefig(png, format="png", dpi=300)
        page.savefig(svg, format="svg")
        data.setData("image/svg+xml", svg.getvalue())
        data.setImageData(QImage.fromData(png.getvalue(), "PNG"))
        QApplication.clipboard().setMimeData(data)
        self.ctl.status.emit(_("{n} frames copied (as frames and as a picture)").format(n=len(part.frames)))

    def paste(self):
        """Frames copied in a figure, else a picture (as an image frame), else
        text (as a text frame)."""
        import base64

        from PySide6.QtCore import QBuffer, QIODevice
        from PySide6.QtWidgets import QApplication
        data = QApplication.clipboard().mimeData()
        if data is None:
            return
        self._adopt_scratch()
        if data.hasFormat(self.MIME):
            frames = json.loads(bytes(data.data(self.MIME)).decode("utf-8"))
            new, groups = [], {}
            for d in frames:
                f = Frame.from_dict(d)
                g = self.fig.add(f.kind, [f.box[0] + 5, f.box[1] + 5, f.box[2], f.box[3]], f.content,
                                 style=f.style, extra={k: v for k, v in f.extra.items() if k != "group"})
                if f.extra.get("group"):
                    groups.setdefault(f.extra["group"], []).append(g.id)
                new.append(g.id)
            for ids in groups.values():
                self.fig.group(ids)
            self.selected = new
            self.edited()
        elif data.hasImage():
            img = QImage(data.imageData())
            buf = QBuffer()
            buf.open(QIODevice.OpenModeFlag.WriteOnly)
            img.save(buf, "PNG")
            src = "data:image/png;base64," + base64.b64encode(bytes(buf.data())).decode("ascii")
            w = min(60.0, self.fig.page.content_box()[2])
            self._add("image", w, w * img.height() / max(img.width(), 1), {"src": src, "fit": "contain",
                                                                           "name": _("pasted")})
        elif data.hasText() and data.text().strip():
            self._add("text", 80, 12, {"md": data.text().strip(), "align": "left"})

    def restack(self, front: bool):
        for fid in (self.selected if front else reversed(self.selected)):
            self.fig.raise_frame(fid, front)
        self.edited()

    def set_locked(self, on: bool):
        for fid in self.selected:
            self.fig.frame(fid).locked = on
        self.edited()

    def select(self, ids):
        self.selected = list(ids)
        self.sync_items(render=False)
        self._sync_list_selection()
        self._build_inspector()

    # ------------------------------------------------------------ arranging
    def align(self, how: str):
        if len(self.fig.units(self.selected)) < 2:
            self.ctl.status.emit(_("Select two frames or more to align them."))
            return
        self.fig.align(self.selected, how)
        self.edited()

    def distribute(self, axis: str):
        if len(self.fig.units(self.selected)) < 3:
            self.ctl.status.emit(_("Select three frames or more to distribute them."))
            return
        self.fig.distribute(self.selected, axis)
        self.edited()

    def match_size(self, what: str):
        if len(self.selected) < 2:
            self.ctl.status.emit(_("Select two frames or more: the first one gives the size."))
            return
        self.fig.match_size(self.selected, what)
        self.edited()

    def same_net_size(self):
        ids = self.selected or [f.id for f in self.fig.frames]
        nets = [self.fig.frame(i) for i in ids
                if self.fig.frame(i).kind == "plot" and self.fig.frame(i).content.get("source") == "stereonet"]
        if not nets:
            self.ctl.status.emit(_("No stereonet among the frames."))
            return
        r = round(min(fit_radius(f.box) for f in nets), 1)
        for f in nets:
            f.content["radius"] = r
            f.content["keys"] = "none"
        self.ctl.status.emit(_("Net radius {r:g} mm in {n} frames").format(r=r, n=len(nets)))
        self.edited()

    def group_selected(self):
        if self.fig.group(self.selected) is None:
            self.ctl.status.emit(_("Select two frames or more to group them."))
            return
        self.edited()

    def ungroup_selected(self):
        self.fig.ungroup(self.selected)
        self.edited()

    def small_multiples(self, fid: str, names: list, cols: int, captions: bool = True, same: bool = True):
        """Repeat a plot frame once per dataset in a grid over its box: the
        copies (and their captions) are grouped, the original goes."""
        f = self.fig.frame(fid)
        cap = 5.0 if captions else 0.0
        boxes = multiples_grid(f.box, len(names), cols, gap=2.0, caption=cap)
        made = []
        r = min(fit_radius(b) for b in boxes)
        taken = {str(g.content.get("share")) for g in self.fig.frames}
        share = next(f"scale-{k}" for k in range(1, 1000) if f"scale-{k}" not in taken)
        for name, box in zip(names, boxes):
            content = copy.deepcopy(f.content)
            content["datasets"] = [name]
            if content.get("source") == "stereonet":
                content["keys"] = "none"
                if same:
                    content["radius"] = round(r, 1)
                    content["share"] = share  # one colour scale for all: equal colours, equal densities
            g = self.fig.add("plot", box, content)
            made.append(g.id)
            if captions:
                t = self.fig.add("text", [box[0], box[1] - cap, box[2], cap],
                                 {"md": "**{datasets}**", "align": "center", "of": g.id})
                made.append(t.id)
        self.fig.remove(fid)
        self.fig.group(made)
        self.selected = made
        self.edited()
        return made

    def small_multiples_dialog(self):
        plots = [i for i in self.selected if self.fig.frame(i).kind == "plot"]
        if len(plots) != 1:
            self.ctl.status.emit(_("Select one plot frame to repeat it."))
            return
        f = self.fig.frame(plots[0])
        names = [it.name for it in self.ctl.project.items]
        chosen = f.content.get("datasets") or [it.name for it in self.ctl.project.items if it.visible]
        dlg = _MultiplesDialog(names, chosen, self)
        if dlg.exec() != QDialog.DialogCode.Accepted or not dlg.names():
            return
        try:
            self.small_multiples(f.id, dlg.names(), dlg.cols.value(), dlg.captions.isChecked(),
                                 dlg.same.isChecked())
        except ValueError as exc:
            QMessageBox.warning(self, _("Small multiples"), str(exc))

    # ------------------------------------------------------------ the page on screen
    def show_guides(self, guides):
        for g in self._guides:
            self.scene.removeItem(g)
        self._guides = []
        w, h = self.fig.page.mm
        pen = QPen(GUIDE_COLOR, 0)
        for axis, v in guides:
            line = (self.scene.addLine(v, -10, v, h + 10, pen) if axis == "x"
                    else self.scene.addLine(-10, v, w + 10, v, pen))
            line.setZValue(1000)
            self._guides.append(line)

    def sync_items(self, render: bool = True):
        """Scene items follow the frames (order, position, size)."""
        ids = [f.id for f in self.fig.frames if not f.hidden]
        for fid in list(self.items):
            if fid not in ids:
                self.scene.removeItem(self.items.pop(fid))
                self.cache.pop(fid, None)
        for z, fid in enumerate(ids):
            it = self.items.get(fid)
            if it is None:
                it = self.items[fid] = _FrameItem(self, fid)
                self.scene.addItem(it)
            it.setZValue(z)
            it.set_box(self.fig.frame(fid).box)
            it.update()
        if render:
            self.schedule_render()

    def schedule_render(self):
        self._render_timer.start()

    def _plot_state(self):
        return json.dumps(ProjectState.key_of(self.ctl.project)[:4], default=str, sort_keys=True)

    def render_all(self):
        """Render every out-of-date frame now (tests, screenshots)."""
        self.render_frames(budget=None)

    def render_frames(self, budget: int | None = 1, _more: bool = False):
        """Render the frames whose picture is out of date, ``budget`` of them
        per call (None: all); the rest follow on the next turns of the event
        loop, so the editor answers while a page of nets redraws.

        Large densities are not computed here: they go to the controller's
        background workers, as in the stereonet panel, and the frame shows the
        points with "counting the density…" meanwhile. Such a frame's picture
        is not kept as final: when the density is stored the controller
        signals a change and the frame is drawn again, complete. A shared
        scale waits in the same way for all its densities."""
        if not _more:
            self._rendered_this_round = set()
        dpr = self.view.devicePixelRatioF() if hasattr(self.view, "devicePixelRatioF") else 1.0
        dpi = min(self.view.px_per_mm() * 25.4 * dpr, MAX_DPI)
        if dpi <= 1:
            return
        state = self._plot_state()
        env = self.env()
        env["defer"] = True
        shared_pending: list = []
        try:
            env["shared"] = shared_levels(self.fig, self.ctl.project, pending=shared_pending)
        except (ValueError, KeyError) as exc:
            env["shared"] = {}
            self.ctl.status.emit(_("Shared scales: {err}").format(err=exc))
        for job in shared_pending:
            self.ctl.request_density(*job)
        rendered = 0
        mode = self.preview.currentData() if hasattr(self, "preview") else ""
        # what text, keys and tables may read from the other frames (fields, "of"), and the shared scales
        others = json.dumps([[f.id, f.kind, f.content] for f in self.fig.frames], sort_keys=True, default=str)
        shared = json.dumps(env["shared"], sort_keys=True)
        for f in self.fig.frames:
            it = self.items.get(f.id)
            if it is None:
                continue
            d = f.to_dict()
            d["box"] = [round(f.box[2], 1), round(f.box[3], 1)]  # moving keeps the picture
            uses_project = f.kind in ("plot", "key", "table", "map") or "{" in str(f.content.get("md", ""))
            key = (json.dumps(d, sort_keys=True, default=str), round(dpi), state if uses_project else "",
                   others if f.kind in ("text", "key", "table") else "", self.fig.title, self.fig.font_size,
                   shared if f.kind in ("plot", "key") else "", mode)
            cached = self.cache.get(f.id)
            if cached is not None and (cached[0] == key or f.id in self._rendered_this_round):
                it.image = cached[1]  # (a frame waiting for a density is drawn once per round)
                continue
            if budget is not None and rendered >= budget:  # the rest on the next turn of the event loop
                QTimer.singleShot(0, lambda: self.render_frames(budget, _more=True))
                return
            pending: list = []
            try:
                mfig = frame_figure(f, self.fig, {**env, "pending": pending}, dpi=dpi)
                mfig.canvas.draw()
                buf = simulate_vision(np.asarray(mfig.canvas.buffer_rgba()).copy(), mode)
                img = QImage(buf.tobytes(), buf.shape[1], buf.shape[0], QImage.Format.Format_RGBA8888).copy()
            except Exception as exc:  # a frame that cannot draw shows why, the others still draw
                img = QImage(8, 8, QImage.Format.Format_RGBA8888)
                img.fill(QColor("#fdd"))
                self.ctl.status.emit(_("Frame {id} could not be drawn: {err}").format(id=f.id, err=exc))
            for job in pending:
                self.ctl.request_density(*job)
            share = f.content.get("share")
            waiting = bool(pending) or bool(share and shared_pending and share not in env["shared"])
            img.setDevicePixelRatio(dpr)
            self.cache[f.id] = (None if waiting else key, img)
            self._rendered_this_round.add(f.id)
            it.image = img
            it.update()
            rendered += 1

    # ------------------------------------------------------------ the frame list
    def _describe(self, f) -> str:
        if f.kind == "plot":
            src = FIGURE_SOURCES.get(f.content.get("source", ""))
            s = _(src.title) if src else f.content.get("source", "?")
            if f.content.get("datasets"):
                s += f" · {', '.join(f.content['datasets'])}"
            return s
        if f.kind == "text":
            s = str(f.content.get("md", "")).replace("**", "").replace("\n", " ")
            return f"“{s[:30]}{'…' if len(s) > 30 else ''}”"
        if f.kind == "key":
            return _("key of {of}").format(of=f.content.get("of", _("the nearest stereonet")))
        if f.kind == "table":
            return _("table: {what}").format(what=_(TABLES.get(f.content.get("table", ""), ("?",))[0]))
        if f.kind == "image":
            return _("image {name}").format(name=f.content.get("name", ""))
        if f.kind == "map":
            try:
                n = len(parse_stations(f.content.get("stations", "")))
            except ValueError:
                n = 0
            return _("map, {n} stations").format(n=n)
        return f.kind

    def _refresh_list(self):
        self.frame_list.blockSignals(True)
        self.frame_list.clear()
        for f in reversed(self.fig.frames):
            g = f.extra.get("group")
            it = QListWidgetItem(("   ▸ " if g else "") + f"{f.id}   {self._describe(f)}"
                                 + ("   🔒" if f.locked else ""))
            it.setData(Qt.ItemDataRole.UserRole, f.id)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Unchecked if f.hidden else Qt.CheckState.Checked)
            tip = _("Untick to hide the frame (hidden frames are not printed)")
            if g:
                tip += "\n" + _("in {group}").format(group=g)
            it.setToolTip(tip)
            self.frame_list.addItem(it)
        self.frame_list.blockSignals(False)
        self._sync_list_selection()

    def _sync_list_selection(self):
        self.frame_list.blockSignals(True)
        for i in range(self.frame_list.count()):
            it = self.frame_list.item(i)
            it.setSelected(it.data(Qt.ItemDataRole.UserRole) in self.selected)
        self.frame_list.blockSignals(False)

    def _list_selection(self):
        self.select([it.data(Qt.ItemDataRole.UserRole) for it in self.frame_list.selectedItems()])

    def _list_item_changed(self, it):
        f = self.fig.frame(it.data(Qt.ItemDataRole.UserRole))
        hidden = it.checkState() != Qt.CheckState.Checked
        if f.hidden != hidden:
            f.hidden = hidden
            self.edited()

    # ------------------------------------------------------------ the inspector
    def focus_text_editor(self):
        if self._text_edit is not None:
            self._text_edit.setFocus()

    def _clear_form(self):
        while self.form.rowCount():
            self.form.removeRow(0)
        self._text_edit = None

    def _spin(self, value, lo, hi, step, suffix, on_change, decimals=1):
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setDecimals(decimals)
        s.setSingleStep(step)
        s.setSuffix(suffix)
        s.setValue(value)
        s.setKeyboardTracking(False)
        s.valueChanged.connect(on_change)
        return s

    def _combo(self, choices, current, on_change):
        c = QComboBox()
        for value, label in choices:
            c.addItem(label, value)
        c.setCurrentIndex(max(c.findData(current), 0))
        c.currentIndexChanged.connect(lambda i: on_change(c.itemData(i)))
        return c

    def _heading(self, text):
        self.form.addRow(QLabel(f"<b>{text}</b>"))

    def _build_inspector(self):
        self._building_inspector = True
        try:
            self._clear_form()
            if len(self.selected) == 1:
                self._frame_form(self.fig.frame(self.selected[0]))
            elif self.selected:
                self._heading(_("{n} frames selected").format(n=len(self.selected)))
                hint = QLabel(_("Arrange (toolbar) aligns, distributes and matches their sizes; Ctrl+G groups "
                                "them."))
                hint.setWordWrap(True)
                self.form.addRow(hint)
                lock = QCheckBox(_("Locked"))
                lock.setChecked(all(self.fig.frame(i).locked for i in self.selected))
                lock.toggled.connect(self._set(lambda on: [setattr(self.fig.frame(i), "locked", on)
                                                           for i in self.selected]))
                self.form.addRow(lock)
            else:
                self._page_form()
        finally:
            self._building_inspector = False

    def _set(self, fn):
        """A slot that edits the figure (ignored while the form is built)."""
        def slot(*a):
            if self._building_inspector:
                return
            fn(*a)
            self.edited()
        return slot

    def _frame_form(self, f):
        self._heading(self._describe(f))
        ident = QLineEdit(f.id)

        def rename():
            new = ident.text().strip()
            why = self.fig.rename(f.id, new)
            if why:
                self.ctl.status.emit(_("Not renamed: {why}").format(why=why))
                ident.setText(f.id)
                return
            self.selected = [new]
            self.cache.clear()
            for it in list(self.items.values()):
                self.scene.removeItem(it)
            self.items.clear()
            self.edited()
        ident.editingFinished.connect(rename)
        self.form.addRow(_("Id"), ident)
        names = ("X", "Y", _("Box width"), _("Box height"))
        for k, name in enumerate(names):
            def setter(v, k=k):
                b = list(f.box)
                b[k] = v
                f.box = b
            self.form.addRow(name, self._spin(f.box[k], -500, 2000, 0.5, " mm", self._set(setter)))
        border = QCheckBox(_("Border"))
        border.setChecked(bool(f.style.get("border")))
        border.toggled.connect(self._set(lambda on: f.style.__setitem__("border", on)))
        lock = QCheckBox(_("Locked"))
        lock.setChecked(f.locked)
        lock.toggled.connect(self._set(lambda on: setattr(f, "locked", on)))
        row = QWidget()
        rl = QHBoxLayout(row)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(border)
        rl.addWidget(lock)
        self.form.addRow(row)
        forms = {"plot": self._plot_form, "text": self._text_form, "key": self._key_form,
                 "table": self._table_form, "image": self._image_form, "map": self._map_form}
        if f.kind in forms:
            forms[f.kind](f)

    def _font_spin(self, c, key, default):
        fs = self._spin(float(c.get(key) or 0.0), 0.0, 72.0, 0.5, " pt",
                        self._set(lambda v: c.__setitem__(key, v) if v else c.pop(key, None)))
        fs.setSpecialValueText(_("as the figure ({pt:g} pt)").format(pt=default))
        return fs

    def _datasets_list(self, c, kinds=None):
        """A checklist of the project's datasets (none ticked: the visible
        ones, as the project shows them)."""
        lst = QListWidget()
        chosen = c.get("datasets") or []
        for it in self.ctl.project.items:
            if kinds is not None and it.data.kind not in kinds:
                continue
            row = QListWidgetItem(it.name)
            row.setFlags(row.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            row.setCheckState(Qt.CheckState.Checked if it.name in chosen else Qt.CheckState.Unchecked)
            lst.addItem(row)
        lst.setMaximumHeight(min(22 * max(lst.count(), 1) + 6, 140))
        lst.setToolTip(_("None ticked: the visible datasets, as the project shows them"))

        def changed(_row):
            names = [lst.item(i).text() for i in range(lst.count())
                     if lst.item(i).checkState() == Qt.CheckState.Checked]
            if names:
                c["datasets"] = names
            else:
                c.pop("datasets", None)
        lst.itemChanged.connect(self._set(changed))
        return lst

    def _layer_choices(self):
        out = []
        for it in self.ctl.project.items:
            for lyr in it.layers:
                if lyr.kind not in [k for k, _lab in out]:
                    try:
                        label = _(lyr.type.label)
                    except (KeyError, AttributeError):
                        label = lyr.kind
                    out.append((lyr.kind, label))
        return out

    def _plot_form(self, f):
        c = f.content
        project = self.ctl.project
        default_fs = self.fig.font_size or project.view.font_size
        self.form.addRow(_("Plot"), self._combo([(k, _(s.title)) for k, s in FIGURE_SOURCES.items()],
                                                c.get("source"), self._set(lambda v: c.__setitem__("source", v))))
        src = FIGURE_SOURCES.get(c.get("source", ""))
        if src is None:
            return
        if src.targets is not None:
            choices = src.targets(project)
            self.form.addRow(_("Shows"), self._combo(
                [("", _("the first one"))] + [(v, lab) for lab, v in choices], c.get("target", ""),
                self._set(lambda v: c.__setitem__("target", v) if v else c.pop("target", None))))
        if src.keys_option:
            self.form.addRow(_("Keys"), self._combo(
                [("none", _("the plot alone (add a key frame)")), ("beside", _("legend and colour bars beside it"))],
                c.get("keys", "none"), self._set(lambda v: c.__setitem__("keys", v))))
        if c.get("source") == "stereonet":
            r = self._spin(float(c.get("radius") or 0.0), 0.0, 500.0, 0.5, " mm",
                           self._set(lambda v: c.__setitem__("radius", v) if v else c.pop("radius", None)))
            r.setSpecialValueText(_("fills the frame ({r:.1f} mm)").format(r=fit_radius(f.box)))
            r.setToolTip(_("A fixed primitive radius, so nets in different frames are the same size "
                           "(Arrange → Same net size sets it for several)"))
            self.form.addRow(_("Net radius"), r)
            names = sorted({str(g.content["share"]) for g in self.fig.frames if g.content.get("share")})
            new = next(f"scale-{k}" for k in range(1, 1000) if f"scale-{k}" not in names)
            share = self._combo([("", _("its own"))] + [(n, n) for n in names] + [(new, _("a new one ({n})").format(
                n=new))], c.get("share", ""), self._set(lambda v: c.__setitem__("share", v) if v
                                                        else c.pop("share", None)))
            share.setToolTip(_("Nets on one shared scale get the same contour levels and colours, so equal "
                               "colours mean equal densities (small multiples share one)"))
            self.form.addRow(_("Contour scale"), share)
            marks = QPlainTextEdit(str(c.get("marks", "")))
            marks.setPlaceholderText("plane 120/40 Bedding\nline 30/090 #c0392b Fold axis")
            marks.setMinimumHeight(70)
            marks.setToolTip(_("Marks pinned to the sphere, one a line: plane DD/D, pole DD/D, line P/T "
                               "(or T->P), cone P/T angle; then a colour (#rrggbb) and a label, both optional. "
                               "They follow the projection, hemisphere and rotation."))
            problem = QLabel("")
            problem.setStyleSheet("color: #b2182b;")
            problem.setWordWrap(True)
            timer = QTimer(marks)
            timer.setSingleShot(True)
            timer.setInterval(500)

            def apply_marks():
                text = marks.toPlainText()
                try:
                    parse_marks(text)
                except ValueError as exc:
                    problem.setText(str(exc))
                    return
                problem.setText("")
                if text.strip():
                    c["marks"] = text
                else:
                    c.pop("marks", None)
            timer.timeout.connect(self._set(apply_marks))
            marks.textChanged.connect(timer.start)
            self.form.addRow(_("Marks"), marks)
            self.form.addRow("", problem)
        self.form.addRow(_("Font size"), self._font_spin(c, "font_size", default_fs))
        if not src.data_options:
            return
        self._heading(_("What it shows"))
        self.form.addRow(_("Datasets"), self._datasets_list(c))
        layers = QListWidget()
        shown = c.get("layers")
        for kind, label in self._layer_choices():
            row = QListWidgetItem(label)
            row.setData(Qt.ItemDataRole.UserRole, kind)
            row.setFlags(row.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            on = kind in shown if shown is not None else any(
                lyr.visible for it in project.items for lyr in it.layers if lyr.kind == kind)
            row.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
            layers.addItem(row)
        layers.setMaximumHeight(min(22 * max(layers.count(), 1) + 6, 160))
        layers.setToolTip(_("The layers this frame draws (the project's own choice until you tick here)"))

        def layers_changed(_row):
            c["layers"] = [layers.item(i).data(Qt.ItemDataRole.UserRole) for i in range(layers.count())
                           if layers.item(i).checkState() == Qt.CheckState.Checked]
        layers.itemChanged.connect(self._set(layers_changed))
        self.form.addRow(_("Layers"), layers)
        if "layers" in c:
            again = QPushButton(_("Layers as in the project"))
            again.clicked.connect(self._set(lambda: c.pop("layers", None)))
            self.form.addRow("", again)
        if c.get("source") in ("stereonet", "3d"):
            same = _("as the project")
            self.form.addRow(_("Projection"), self._combo(
                [("", same), ("equal-area", _("Equal-area (Schmidt)")), ("equal-angle", _("Equal-angle (Wulff)"))],
                c.get("projection", ""), self._set(lambda v: c.__setitem__("projection", v) if v
                                                   else c.pop("projection", None))))
            self.form.addRow(_("Hemisphere"), self._combo(
                [("", same), ("lower", _("Lower")), ("upper", _("Upper"))], c.get("hemisphere", ""),
                self._set(lambda v: c.__setitem__("hemisphere", v) if v else c.pop("hemisphere", None))))
            self.form.addRow(_("Rotation"), self._combo(
                [("", same), ("none", _("none (north up, unrotated)"))], c.get("rotation", ""),
                self._set(lambda v: c.__setitem__("rotation", v) if v else c.pop("rotation", None))))
            grid = c.get("grid")
            self.form.addRow(_("Net grid"), self._combo(
                [("", same), ("on", _("shown")), ("off", _("hidden"))],
                "" if grid is None else ("on" if grid else "off"),
                self._set(lambda v: c.__setitem__("grid", v == "on") if v else c.pop("grid", None))))

    def _text_form(self, f):
        c = f.content
        edit = QPlainTextEdit(str(c.get("md", "")))
        edit.setMinimumHeight(110)
        edit.setToolTip(_(TEXT_HELP))
        timer = QTimer(edit)
        timer.setSingleShot(True)
        timer.setInterval(400)
        timer.timeout.connect(self._set(lambda: c.__setitem__("md", edit.toPlainText())))
        edit.textChanged.connect(timer.start)
        self._text_edit = edit
        self.form.addRow(_("Text"), edit)
        fields = QToolButton()
        fields.setText(_("Insert field…"))
        fields.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(fields)
        for token, help_ in FIELD_HELP:
            a = QAction(f"{token}   {_(help_)}", menu)
            a.triggered.connect(lambda _c=False, t=token: edit.insertPlainText(t))
            menu.addAction(a)
        fields.setMenu(menu)
        self.form.addRow("", fields)
        hint = QLabel(_("**bold**, *italic*, $math$ ($\\sigma_1$)"))
        hint.setStyleSheet("color: palette(mid);")
        self.form.addRow("", hint)
        self.form.addRow(_("Size"), self._font_spin(c, "size", self.fig.font_size or 9.0))
        self.form.addRow(_("Align"), self._combo(
            [("left", _("Left")), ("center", _("Centre")), ("right", _("Right"))], c.get("align", "left"),
            self._set(lambda v: c.__setitem__("align", v))))
        plots = [(g.id, f"{g.id}   {self._describe(g)}") for g in self.fig.frames if g.kind == "plot"]
        self.form.addRow(_("Refers to"), self._combo(
            [("", _("the whole project"))] + plots, c.get("of", ""),
            self._set(lambda v: c.__setitem__("of", v) if v else c.pop("of", None))))

    def _key_form(self, f):
        c = f.content
        nets = [(g.id, g.id) for g in self.fig.frames if g.kind == "plot" and g.content.get("source") == "stereonet"]
        self.form.addRow(_("Key of"), self._combo(
            [("", _("the nearest stereonet"))] + nets, c.get("of", ""),
            self._set(lambda v: c.__setitem__("of", v) if v else c.pop("of", None))))
        self.form.addRow(_("Size"), self._font_spin(c, "size", self.fig.font_size or
                                                    self.ctl.project.view.font_size - 1))
        for name, label in (("legend", _("Legend")), ("bars", _("Colour bars"))):
            cb = QCheckBox(label)
            cb.setChecked(bool(c.get(name, True)))
            cb.toggled.connect(self._set(lambda on, n=name: c.__setitem__(n, on)))
            self.form.addRow(cb)

    def _table_form(self, f):
        c = f.content
        self.form.addRow(_("Table"), self._combo([(k, _(t[0])) for k, t in TABLES.items()], c.get("table", "eigen"),
                                                 self._set(lambda v: c.__setitem__("table", v))))
        if c.get("table") == "tsv":
            edit = QPlainTextEdit(str(c.get("tsv", "")))
            edit.setMinimumHeight(100)
            edit.setToolTip(_("The first line is the header; columns separated by tabs (paste from a "
                              "spreadsheet) or by ';'"))
            timer = QTimer(edit)
            timer.setSingleShot(True)
            timer.setInterval(400)
            timer.timeout.connect(self._set(lambda: c.__setitem__("tsv", edit.toPlainText())))
            edit.textChanged.connect(timer.start)
            self.form.addRow(_("Rows"), edit)
        else:
            self.form.addRow(_("Datasets"), self._datasets_list(c, kinds=("planes", "lines", "faults")))
        for key, label in (("title", _("Title")), ("note", _("Note"))):
            line = QLineEdit(str(c.get(key, "")))
            line.editingFinished.connect(self._set(lambda k=key, w=line: c.__setitem__(k, w.text())))
            self.form.addRow(label, line)
        self.form.addRow(_("Size"), self._font_spin(c, "size", self.fig.font_size or 8.0))
        zebra = QCheckBox(_("Striped rows"))
        zebra.setChecked(bool(c.get("zebra", True)))
        zebra.toggled.connect(self._set(lambda on: c.__setitem__("zebra", on)))
        self.form.addRow(zebra)

    def _image_form(self, f):
        c = f.content
        self.form.addRow(_("Fit"), self._combo(
            [("contain", _("whole image, centred")), ("cover", _("fill the frame (cropped)")),
             ("fill", _("stretched to the frame"))], c.get("fit", "contain"),
            self._set(lambda v: c.__setitem__("fit", v))))
        replace = QPushButton(_("Replace the image…"))

        def pick():
            path, _flt = QFileDialog.getOpenFileName(self, _("Replace the image"), "",
                                                     _("Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.gif "
                                                       "*.webp)"))
            if path:
                c["src"] = image_src(path)
                c["name"] = Path(path).name
                self.edited()
        replace.clicked.connect(pick)
        self.form.addRow("", replace)

    def _map_form(self, f):
        c = f.content
        edit = QPlainTextEdit(str(c.get("stations", "")))
        edit.setMinimumHeight(110)
        edit.setToolTip(_("One station a line: name, x, y and the dataset drawn there (default: the dataset of "
                          "the station's name), separated by tabs (paste from a spreadsheet), ';' or spaces. "
                          "x and y in the map's units (metres, degrees)."))
        problem = QLabel("")
        problem.setStyleSheet("color: #b2182b;")
        problem.setWordWrap(True)
        timer = QTimer(edit)
        timer.setSingleShot(True)
        timer.setInterval(500)

        def apply_stations():
            try:
                parse_stations(edit.toPlainText())
            except ValueError as exc:
                problem.setText(str(exc))
                return
            problem.setText("")
            c["stations"] = edit.toPlainText()
        timer.timeout.connect(self._set(apply_stations))
        edit.textChanged.connect(timer.start)
        self.form.addRow(_("Stations"), edit)
        self.form.addRow("", problem)
        if c.get("draft"):
            fill = QPushButton(_("List the datasets (then type their x and y)"))

            def do_fill():
                edit.setPlainText(c.pop("draft"))
            fill.clicked.connect(do_fill)
            self.form.addRow("", fill)
        ext = QLineEdit(", ".join(f"{v:g}" for v in c.get("extent") or []))
        ext.setPlaceholderText(_("x min, x max, y min, y max (empty: around the stations)"))

        def set_extent():
            try:
                vals = [float(v) for v in ext.text().replace(";", ",").split(",") if v.strip()]
            except ValueError:
                vals = None
            if vals and len(vals) == 4 and vals[0] < vals[1] and vals[2] < vals[3]:
                c["extent"] = vals
            elif not ext.text().strip():
                c.pop("extent", None)
        ext.editingFinished.connect(self._set(set_extent))
        self.form.addRow(_("Extent"), ext)
        bg = QPushButton(_("Map image…") if not c.get("src") else _("Replace the map image…"))

        def pick():
            path, _flt = QFileDialog.getOpenFileName(self, _("Map image"), "",
                                                     _("Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.gif "
                                                       "*.webp)"))
            if path:
                try:
                    self.set_map_image(f, path)
                except ValueError as exc:
                    QMessageBox.warning(self, _("Map image"), str(exc))
        bg.clicked.connect(pick)
        row = QWidget()
        rl = QHBoxLayout(row)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(bg)
        if c.get("src"):
            drop = QPushButton(_("No image"))
            drop.clicked.connect(self._set(lambda: c.pop("src", None)))
            rl.addWidget(drop)
        self.form.addRow("", row)
        # line layers: contacts, faults, rivers... from a GeoPackage or a shapefile
        vlist = QListWidget()
        for k, v in enumerate(c.get("vectors") or []):
            it = QListWidgetItem(f"{v.get('name', '?')}  ({len(v.get('lines', []))})")
            it.setData(Qt.ItemDataRole.UserRole, k)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Checked if v.get("visible", True) else Qt.CheckState.Unchecked)
            it.setForeground(QColor(v.get("color", "#333333")))
            it.setToolTip(_("Untick to hide; double-click for its colour"))
            vlist.addItem(it)
        vlist.setMaximumHeight(min(22 * max(vlist.count(), 1) + 6, 120))

        def toggled(it):
            v = c["vectors"][it.data(Qt.ItemDataRole.UserRole)]
            on = it.checkState() == Qt.CheckState.Checked
            if v.get("visible", True) != on:
                v["visible"] = on
        vlist.itemChanged.connect(self._set(toggled))

        def recolour(it):
            from PySide6.QtWidgets import QColorDialog
            v = c["vectors"][it.data(Qt.ItemDataRole.UserRole)]
            col = QColorDialog.getColor(QColor(v.get("color", "#333333")), self, _("Line colour"))
            if col.isValid():
                v["color"] = col.name()
                self.edited()
        vlist.itemDoubleClicked.connect(recolour)
        self.form.addRow(_("Lines"), vlist)
        lrow = QWidget()
        ll = QHBoxLayout(lrow)
        ll.setContentsMargins(0, 0, 0, 0)
        add_lines = QPushButton(_("Add lines…"))
        add_lines.setToolTip(_("Line features of a GeoPackage or shapefile (contacts, faults, rivers, roads), "
                               "in the map's coordinates; they are kept in the project"))

        def pick_lines():
            path, _flt = QFileDialog.getOpenFileName(self, _("Add lines"), "",
                                                     _("Line layers (*.gpkg *.shp)"))
            if not path:
                return
            layer = None
            if path.lower().endswith(".gpkg"):
                from openstereo.core.vector_io import geopackage_layers
                names = [t for t, *_rest in geopackage_layers(path)]
                if len(names) > 1:
                    layer, ok = QInputDialog.getItem(self, _("Add lines"), _("Layer"), names, 0, False)
                    if not ok:
                        return
            try:
                self.add_map_lines(f, path, layer)
            except (ValueError, OSError) as exc:
                QMessageBox.warning(self, _("Add lines"), str(exc))
        add_lines.clicked.connect(pick_lines)
        ll.addWidget(add_lines)
        remove = QPushButton(_("Remove"))

        def remove_lines():
            rows = sorted((i.data(Qt.ItemDataRole.UserRole) for i in vlist.selectedItems()), reverse=True)
            for k in rows:
                del c["vectors"][k]
            if not c.get("vectors"):
                c.pop("vectors", None)
        remove.clicked.connect(self._set(remove_lines))
        ll.addWidget(remove)
        self.form.addRow("", lrow)
        self.form.addRow(_("Net radius"), self._spin(float(c.get("radius") or 8.0), 2.0, 60.0, 0.5, " mm",
                                                     self._set(lambda v: c.__setitem__("radius", v))))
        layers = QListWidget()
        shown = c.get("layers") or ["poles", "contours"]
        for kind, label in self._layer_choices():
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, kind)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if kind in shown else Qt.CheckState.Unchecked)
            layers.addItem(item)
        layers.setMaximumHeight(min(22 * max(layers.count(), 1) + 6, 140))
        layers.itemChanged.connect(self._set(lambda _i: c.__setitem__("layers", [
            layers.item(i).data(Qt.ItemDataRole.UserRole) for i in range(layers.count())
            if layers.item(i).checkState() == Qt.CheckState.Checked])))
        self.form.addRow(_("Nets draw"), layers)
        self.form.addRow(_("Scale bar"), self._spin(float(c.get("scale") or 0.0), 0.0, 1e9, 100.0, "",
                                                    self._set(lambda v: c.__setitem__("scale", v) if v
                                                              else c.pop("scale", None)), decimals=2))
        units = QLineEdit(str(c.get("units", "m")))
        units.editingFinished.connect(self._set(lambda: c.__setitem__("units", units.text().strip())))
        self.form.addRow(_("Units"), units)
        for name, label in (("north", _("North arrow")), ("labels", _("Station names")),
                            ("grid", _("Coordinate grid")),
                            ("spread", _("Move overlapping nets apart (with a leader to the station)"))):
            cb = QCheckBox(label)
            cb.setChecked(bool(c.get(name, True)))
            cb.toggled.connect(self._set(lambda on, n=name: c.__setitem__(n, on)))
            self.form.addRow(cb)

    def _page_form(self):
        fig, page = self.fig, self.fig.page
        self._heading(_("Page"))
        hint = QLabel(_("No frame selected: these are the page's settings. Click a frame (or pick it in the "
                        "list above) to see its own."))
        hint.setWordWrap(True)
        hint.setStyleSheet("color: palette(mid);")
        self.form.addRow(hint)
        title = QLineEdit(fig.title)

        def retitle():
            if title.text().strip() and title.text().strip() != fig.title:
                fig.title = title.text().strip()
                self._refresh_figures()
                self.edited()
        title.editingFinished.connect(retitle)
        self.form.addRow(_("Title"), title)
        jkey = fig.props.get("journal", "generic")

        def set_journal(v):
            if v == "generic":
                fig.props.pop("journal", None)
            else:
                fig.props["journal"] = v
        journal = self._combo([(k, _(t)) for k, (t, _lim) in JOURNALS.items()], jkey, self._set(set_journal))
        journal.setToolTip(_("Its column widths in Size, and what Check asks for (widths and heights from the "
                             "publishers' artwork guides; check your journal's)"))
        self.form.addRow(_("Journal"), journal)
        size = QComboBox()
        for name, w in JOURNALS.get(jkey, JOURNALS["generic"])[1]["widths"].items():
            size.addItem(_("Journal, {name} ({w:g} mm)").format(name=_(name), w=w), ("journal", w))
        for name in PAGE_SIZES:
            size.addItem(name, ("paper", name))
        size.addItem(_("Custom (any width and height)"), ("custom", None))
        if page.size in PAGE_SIZES:
            cur = size.findData(("paper", page.size))
        else:
            cur = next((i for i in range(size.count()) if size.itemData(i) == ("journal", page.width)),
                       size.count() - 1)
        size.setCurrentIndex(cur)

        def set_size(i):
            kind, v = size.itemData(i)
            if kind == "paper":
                page.size = v
            else:
                if page.size in PAGE_SIZES:
                    page.width, page.height = page.mm
                page.size = "custom"
                if kind == "journal":
                    page.width = v
            self._refresh_figures()
            self.view.zoom_fit()
        size.currentIndexChanged.connect(self._set(set_size))
        self.form.addRow(_("Size"), size)
        if page.size in PAGE_SIZES:
            def set_orient(v):
                page.orientation = v
                self._refresh_figures()
                self.view.zoom_fit()
            self.form.addRow(_("Orientation"), self._combo(
                [("portrait", _("Portrait")), ("landscape", _("Landscape"))], page.orientation,
                self._set(set_orient)))
        else:
            def set_w(v):
                page.width = v
                self._refresh_figures()

            def set_h(v):
                page.height = v
                self._refresh_figures()
            self.form.addRow(_("Page width"), self._spin(page.width, 20, 2000, 1, " mm", self._set(set_w)))
            self.form.addRow(_("Page height"), self._spin(page.height, 20, 2000, 1, " mm", self._set(set_h)))
            fit = QPushButton(_("Fit the height to the frames"))

            def fit_height():
                fig.fit_height()
                self._refresh_figures()
                self.view.zoom_fit()
            fit.clicked.connect(self._set(fit_height))
            self.form.addRow("", fit)

        def set_margins(v):
            page.margins = [v] * 4
        self.form.addRow(_("Margins"), self._spin(page.margins[0], 0, 100, 0.5, " mm", self._set(set_margins)))
        fs = self._spin(float(fig.font_size or 0.0), 0.0, 30.0, 0.5, " pt",
                        self._set(lambda v: setattr(fig, "font_size", v or None)))
        fs.setSpecialValueText(_("as the project ({pt:g} pt)").format(pt=self.ctl.project.view.font_size))
        fs.setToolTip(_("One type size for the whole figure (journals ask for 7 to 9 pt); frames with "
                        "their own size keep it"))
        self.form.addRow(_("Type size"), fs)
        self.form.addRow(_("Grid"), self._combo([(g, f"{g:g} mm") for g in (1.0, 2.0, 5.0, 10.0)],
                                                float(page.grid.get("size", 1.0)),
                                                self._set(lambda v: page.grid.__setitem__("size", v))))
        for name, label in (("show", _("Show the grid")), ("snap", _("Snap to the grid"))):
            cb = QCheckBox(label)
            cb.setChecked(bool(page.grid.get(name)))
            cb.toggled.connect(self._set(lambda on, n=name: (page.grid.__setitem__(n, on), self.page_item.update())))
            self.form.addRow(cb)
        hint = QLabel(_("Drag frames to move them, the handles to resize (Shift keeps the shape, Alt does not "
                        "snap). Arrows nudge 0.5 mm, Shift+arrows 5 mm. Plots follow the project: change the "
                        "data or the layers and the figure follows."))
        hint.setWordWrap(True)
        hint.setStyleSheet("color: palette(mid);")
        self.form.addRow(hint)

    # ------------------------------------------------------------ export
    def export_dialog(self):
        # (what, filter): the choice is found by its place in the list, whatever the language
        choices = [("file", _("PDF (*.pdf)")), ("file", _("SVG (*.svg)")), ("file", _("EPS (*.eps)")),
                   ("file", _("PNG, 300 dpi (*.png)")), ("file", _("TIFF, 300 dpi (*.tif)")),
                   ("file", _("Figure (*.compo.json)")),
                   ("latex", _("PDF without the caption, for LaTeX (*.pdf)")),
                   ("latex", _("PGF without the caption, for LaTeX (*.pgf)")),
                   ("macros", _("LaTeX macros: statistics and captions (*.tex)")),
                   ("atlas", _("All the figures, one a page (*.pdf)"))]
        path, flt = QFileDialog.getSaveFileName(self, _("Export the figure"), f"{self.fig.title}.pdf",
                                                ";;".join(f for _w, f in choices))
        if not path:
            return
        what = next((w for w, f in choices if f == flt), "file")
        try:
            if what == "atlas":
                export_atlas(self.figures or [self.fig], self.ctl.project, path)
            elif what == "macros" or path.lower().endswith(".tex"):
                from .latex import latex_macros
                Path(path).write_text(latex_macros(self.ctl.project), encoding="utf-8")
            else:
                export_figure(self.fig, self.env(), path, dpi=300.0, without_caption=what == "latex")
        except Exception as exc:
            QMessageBox.critical(self, _("Export the figure"), str(exc))
            return
        self.ctl.status.emit(_("Figure written to {path}").format(path=path))
