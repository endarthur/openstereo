"""The Figures tab: pages of plots, text and keys composed in millimetres.

The editor of :mod:`openstereo.composition` (a port of ``@gcu/compo``'s
editor): the page in the middle, the frames listed on the right above an
inspector for the selected frame (or the page, when none is selected).

* Click selects a frame, Shift+click adds to the selection; a drag moves the
  selection, the eight handles of a single selected frame resize it (Shift on
  a corner keeps the aspect ratio). Both snap to the page edges, margins and
  centre, the other frames' edges and centres, and the grid; Alt turns
  snapping off.
* Arrows nudge 0.5 mm (Shift: 5 mm); Delete removes; Ctrl+D duplicates;
  Ctrl+wheel zooms; the context menu stacks, locks and duplicates.
* Frames show a picture of their content rendered at the screen's
  resolution and kept until the frame, the plot it shows or the zoom
  changes: moving a frame never redraws the plots. Exports draw the page
  again in vectors (:func:`openstereo.plotting.composition.export_figure`).
"""
# Written for OpenStereo by Arthur Endlein and contributors, 2026.
# The OpenStereo authors may use, change and redistribute this code under any
# licence they choose (for example GPL-3.0-or-later, like OpenStereo itself).
from __future__ import annotations

import copy
import json

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QAction, QBrush, QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGraphicsItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QScrollArea,
    QSplitter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..composition import JOURNAL_WIDTHS, PAGE_SIZES, Figure, letter_frames, new_figure, snap_box
from ..i18n import N_, _
from ..plotting.composition import FIGURE_SOURCES, export_figure, frame_figure, host_fields
from .icons import IconToolbar
from .undo import ProjectState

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
    ("{title}", N_("the figure's title")),
    ("{date}", N_("today (e.g. {date:DD/MM/YYYY})")),
]

CAPTION = N_("**Figure {fig}.** Poles of {n} measurements ({datasets}), {projection} net, {hemisphere}.")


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
        pen = QPen(QColor("#9ab"), 0, Qt.PenStyle.DashLine)
        p.setPen(pen)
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
            p.setPen(QPen(SELECT_COLOR, 0))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(r)
            if len(self.panel.selected) == 1 and not f.locked:
                s = self.panel.handle_mm()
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
        self.drag = None  # ("move", start, boxes) | ("resize", handle, start, box)
        self.auto_fit = True

    def px_per_mm(self) -> float:
        return self.transform().m11()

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
        handle = self._handle_at(pt)
        if handle is not None:
            f = self.panel.fig.frame(self.panel.selected[0])
            self.drag = ("resize", handle, pt, list(f.box))
            return
        fid = self._frame_at(pt)
        shift = bool(e.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if fid is None:
            if not shift:
                self.panel.select([])
            self.drag = None
            return
        if shift:
            sel = list(self.panel.selected)
            sel.remove(fid) if fid in sel else sel.append(fid)
            self.panel.select(sel)
        elif fid not in self.panel.selected:
            self.panel.select([fid])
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
            if len(handle) == 2 and e.modifiers() & Qt.KeyboardModifier.ShiftModifier and b[3] > 0:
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
            if snap and len(handle) == 1 or (snap and not e.modifiers() & Qt.KeyboardModifier.ShiftModifier):
                box, guides = snap_box(box, fig, moving_ids={self.panel.selected[0]}, tol=self.panel.snap_mm(),
                                       edges=tuple(edges))
            fig.frame(self.panel.selected[0]).box = box
            self.panel.show_guides(guides)
        self.panel.sync_items(render=False)

    def mouseReleaseEvent(self, e):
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
        if fid is not None and self.panel.fig.frame(fid).kind == "text":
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
        elif e.key() == Qt.Key.Key_D and e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.panel.duplicate_selected()
        elif e.key() == Qt.Key.Key_A and e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.panel.select([f.id for f in self.panel.fig.frames if not f.hidden])
        elif e.key() == Qt.Key.Key_Escape:
            self.panel.select([])
        else:
            super().keyPressEvent(e)

    def contextMenuEvent(self, e):
        fid = self._frame_at(self.mapToScene(e.pos()))
        if fid is None:
            return
        if fid not in self.panel.selected:
            self.panel.select([fid])
        m = QMenu(self)
        m.addAction(_("Duplicate"), self.panel.duplicate_selected)
        m.addSeparator()
        m.addAction(_("Bring to front"), lambda: self.panel.restack(True))
        m.addAction(_("Send to back"), lambda: self.panel.restack(False))
        m.addSeparator()
        locked = self.panel.fig.frame(fid).locked
        m.addAction(_("Unlock") if locked else _("Lock"), lambda: self.panel.set_locked(not locked))
        m.addAction(_("Delete"), self.panel.delete_selected)
        m.exec(e.globalPos())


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

        self.scene = QGraphicsScene(self)
        self.view = _PageView(self)
        self.view.setScene(self.scene)
        self.view.setBackgroundBrush(QBrush(QColor("#6b6f75")))
        self.page_item = _PageItem(self)
        self.scene.addItem(self.page_item)

        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(120)
        self._render_timer.timeout.connect(self.render_frames)

        # toolbar
        tb = IconToolbar(self)
        self.fig_combo = QComboBox()
        self.fig_combo.setMinimumWidth(140)
        self.fig_combo.setToolTip(_("The figure shown"))
        self.fig_combo.activated.connect(self._figure_chosen)
        tb.addWidget(self.fig_combo)
        tb.add_tool("fig_new", _("New figure"), _("New figure: a page two journal columns wide"), self.new_figure)
        tb.add_tool("fig_delete", _("Delete figure"), _("Delete this figure"), self.delete_figure)
        tb.addSeparator()
        tb.add_tool("add_net", _("Stereonet"), _("Add the stereonet"), lambda: self.add_plot("stereonet"))
        tb.add_tool("add_rose", _("Rose diagram"), _("Add the rose diagram"), lambda: self.add_plot("rose"))
        tb.add_tool("add_fabric", _("Fabric diagrams"), _("Add the fabric diagrams (Vollmer, Woodcock)"),
                    lambda: self.add_plot("fabric"))
        tb.add_tool("add_3d", _("3D"), _("Add the 3D view"), lambda: self.add_plot("3d"))
        tb.add_tool("add_key", _("Key"), _("Add a key: the legend and colour bars of the nearest stereonet"),
                    self.add_key)
        tb.add_tool("add_text", _("Text"), _("Add a text frame"), self.add_text)
        tb.add_tool("add_caption", _("Caption"), _("Add a caption across the page, below the frames"),
                    self.add_caption)
        tb.add_tool("letters", _("Panel letters"), _("Letter the plots (a), (b), … in reading order"),
                    self.add_letters)
        tb.addSeparator()
        tb.add_tool("zoom_fit", _("Fit"), _("Fit the page in the window"), self.view.zoom_fit)
        tb.add_tool("export", _("Export"), _("Export the figure: PDF, SVG, EPS (vectors) or PNG, TIFF"),
                    self.export_dialog)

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
        side.setSizes([160, 420])

        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(self.view)
        split.addWidget(side)
        split.setStretchFactor(0, 1)
        split.setSizes([800, 290])
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(tb)
        lay.addWidget(split)

        self.ctl.changed.connect(self._project_changed)
        self.ctl.structure_changed.connect(self._project_changed)
        self._project_changed()

    # ------------------------------------------------------------ the figure
    @property
    def figures(self) -> list:
        return self.ctl.project.figures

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
        return {"project": self.ctl.project, "fields": host_fields(self.ctl.project)}

    def edited(self):
        """A change of the figure: one undo step, then the pictures."""
        if not self.figures and self._scratch is not None:
            self.figures.append(self._scratch)
            self.index = 0
        self._scratch = None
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

    def _figure_chosen(self, i):
        self.index = i
        self.selected = []
        self.cache.clear()
        self._project_changed()
        self.view.zoom_fit()

    def new_figure(self):
        if not self.figures and self._scratch is not None:
            self.figures.append(self._scratch)
            self._scratch = None
        self.figures.append(new_figure(_("Figure {n}").format(n=len(self.figures) + 1)))
        self.index = len(self.figures) - 1
        self.selected = []
        self.ctl.notify_structure()
        self.view.zoom_fit()

    def delete_figure(self):
        if not self.figures:
            return
        if self.fig.frames and QMessageBox.question(
                self, _("Delete figure"), _("Delete the figure {title!r} and its frames?").format(
                    title=self.fig.title)) != QMessageBox.StandardButton.Yes:
            return
        del self.figures[self.index]
        self.index = max(self.index - 1, 0)
        self.selected = []
        self.ctl.notify_structure()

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
        f = self.fig.add(kind, self._free_box(w, h), content)
        self.selected = [f.id]
        self.edited()
        return f

    def add_plot(self, source: str):
        cw = self.fig.page.content_box()[2]
        size = {"stereonet": (80, 80), "rose": (56, 56), "fabric": (cw, 55), "3d": (70, 70)}.get(source, (62, 62))
        content = {"source": source}
        if FIGURE_SOURCES[source].keys_option:
            content["keys"] = "none"
        return self._add("plot", min(size[0], cw), size[1], content)

    def add_key(self):
        plots = [f for f in self.fig.frames if f.kind == "plot" and f.content.get("source") == "stereonet"]
        content = {"of": plots[-1].id} if plots else {}
        return self._add("key", 40, 62, content)

    def add_text(self):
        return self._add("text", 60, 12, {"md": _("Text"), "size": 9.0, "align": "left"})

    def add_caption(self):
        cx, cy, cw, ch = self.fig.page.content_box()
        frames = [f for f in self.fig.frames if not f.hidden]
        y = max((f.box[1] + f.box[3] for f in frames), default=cy) + 2
        f = self.fig.add("text", [cx, y, cw, 14], {"md": _(CAPTION), "size": 9.0, "align": "left"})
        self.selected = [f.id]
        self.edited()
        return f

    def add_letters(self):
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
        for fid in list(self.selected):
            f = self.fig.frame(fid)
            g = self.fig.add(f.kind, [f.box[0] + 5, f.box[1] + 5, f.box[2], f.box[3]], copy.deepcopy(f.content),
                             style=dict(f.style))
            new.append(g.id)
        if new:
            self.selected = new
            self.edited()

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

    def render_frames(self):
        """Render the frames whose picture is out of date."""
        dpr = self.view.devicePixelRatioF() if hasattr(self.view, "devicePixelRatioF") else 1.0
        dpi = min(self.view.px_per_mm() * 25.4 * dpr, MAX_DPI)
        if dpi <= 1:
            return
        state = self._plot_state()
        env = self.env()
        for f in self.fig.frames:
            it = self.items.get(f.id)
            if it is None:
                continue
            d = f.to_dict()
            d["box"] = [round(f.box[2], 1), round(f.box[3], 1)]  # moving keeps the picture
            uses_project = f.kind in ("plot", "key") or "{" in str(f.content.get("md", ""))
            key = (json.dumps(d, sort_keys=True), round(dpi), state if uses_project else "",
                   self.fig.title if f.kind == "text" else "")
            cached = self.cache.get(f.id)
            if cached is not None and cached[0] == key:
                it.image = cached[1]
                continue
            try:
                mfig = frame_figure(f, self.fig, env, dpi=dpi)
                mfig.canvas.draw()
                buf = mfig.canvas.buffer_rgba()
                img = QImage(bytes(buf), buf.shape[1], buf.shape[0], QImage.Format.Format_RGBA8888).copy()
            except Exception as exc:  # a frame that cannot draw shows why, the others still draw
                img = QImage(8, 8, QImage.Format.Format_RGBA8888)
                img.fill(QColor("#fdd"))
                self.ctl.status.emit(_("Frame {id} could not be drawn: {err}").format(id=f.id, err=exc))
            img.setDevicePixelRatio(dpr)
            self.cache[f.id] = (key, img)
            it.image = img
            it.update()

    # ------------------------------------------------------------ the frame list
    def _describe(self, f) -> str:
        if f.kind == "plot":
            src = FIGURE_SOURCES.get(f.content.get("source", ""))
            return _(src.title) if src else f.content.get("source", "?")
        if f.kind == "text":
            s = str(f.content.get("md", "")).replace("**", "").replace("\n", " ")
            return f"“{s[:30]}{'…' if len(s) > 30 else ''}”"
        if f.kind == "key":
            return _("key of {of}").format(of=f.content.get("of", _("the nearest stereonet")))
        return f.kind

    def _refresh_list(self):
        self.frame_list.blockSignals(True)
        self.frame_list.clear()
        for f in reversed(self.fig.frames):
            it = QListWidgetItem(f"{f.id}   {self._describe(f)}" + ("   🔒" if f.locked else ""))
            it.setData(Qt.ItemDataRole.UserRole, f.id)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Unchecked if f.hidden else Qt.CheckState.Checked)
            it.setToolTip(_("Untick to hide the frame (hidden frames are not printed)"))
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
        w = getattr(self, "_text_edit", None)
        if w is not None:
            w.setFocus()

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

    def _build_inspector(self):
        self._building_inspector = True
        try:
            self._clear_form()
            if len(self.selected) == 1:
                self._frame_form(self.fig.frame(self.selected[0]))
            elif self.selected:
                self.form.addRow(QLabel(_("{n} frames selected").format(n=len(self.selected))))
                lock = QCheckBox(_("Locked"))
                lock.setChecked(all(self.fig.frame(i).locked for i in self.selected))
                lock.toggled.connect(self.set_locked)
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
        head = QLabel(f"<b>{self._describe(f)}</b>")
        self.form.addRow(head)
        ident = QLineEdit(f.id)

        def rename():
            why = self.fig.rename(f.id, ident.text().strip())
            if why:
                self.ctl.status.emit(_("Not renamed: {why}").format(why=why))
                ident.setText(f.id)
                return
            self.selected = [ident.text().strip()]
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
        c = f.content
        if f.kind == "plot":
            combo = QComboBox()
            for key, src in FIGURE_SOURCES.items():
                combo.addItem(_(src.title), key)
            combo.setCurrentIndex(max(combo.findData(c.get("source")), 0))
            combo.currentIndexChanged.connect(self._set(lambda i: c.__setitem__("source", combo.itemData(i))))
            self.form.addRow(_("Plot"), combo)
            src = FIGURE_SOURCES.get(c.get("source", ""))
            if src is not None and src.keys_option:
                keys = QComboBox()
                keys.addItem(_("the plot alone (add a key frame)"), "none")
                keys.addItem(_("legend and colour bars beside it"), "beside")
                keys.setCurrentIndex(max(keys.findData(c.get("keys", "none")), 0))
                keys.currentIndexChanged.connect(self._set(lambda i: c.__setitem__("keys", keys.itemData(i))))
                self.form.addRow(_("Keys"), keys)
            fs = self._spin(float(c.get("font_size") or 0.0), 0.0, 30.0, 0.5, " pt",
                            self._set(lambda v: c.__setitem__("font_size", v or None)))
            fs.setSpecialValueText(_("as the project ({pt:g} pt)").format(pt=self.ctl.project.view.font_size))
            self.form.addRow(_("Font size"), fs)
        elif f.kind == "text":
            edit = QPlainTextEdit(str(c.get("md", "")))
            edit.setMinimumHeight(110)
            edit.setToolTip(_("**bold**, new lines, and fields such as {fig} or {n}"))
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
            self.form.addRow(_("Size"), self._spin(float(c.get("size", 9.0)), 4.0, 72.0, 0.5, " pt",
                                                   self._set(lambda v: c.__setitem__("size", v))))
            align = QComboBox()
            for key, label in (("left", _("Left")), ("center", _("Centre")), ("right", _("Right"))):
                align.addItem(label, key)
            align.setCurrentIndex(max(align.findData(c.get("align", "left")), 0))
            align.currentIndexChanged.connect(self._set(lambda i: c.__setitem__("align", align.itemData(i))))
            self.form.addRow(_("Align"), align)
        elif f.kind == "key":
            of = QComboBox()
            of.addItem(_("the nearest stereonet"), "")
            for g in self.fig.frames:
                if g.kind == "plot" and g.content.get("source") == "stereonet":
                    of.addItem(g.id, g.id)
            of.setCurrentIndex(max(of.findData(c.get("of", "")), 0))
            of.currentIndexChanged.connect(self._set(
                lambda i: c.__setitem__("of", of.itemData(i)) if of.itemData(i) else c.pop("of", None)))
            self.form.addRow(_("Key of"), of)
            self.form.addRow(_("Size"), self._spin(float(c.get("size") or self.ctl.project.view.font_size - 1), 4.0,
                                                   30.0, 0.5, " pt", self._set(lambda v: c.__setitem__("size", v))))
            for name, label in (("legend", _("Legend")), ("bars", _("Colour bars"))):
                cb = QCheckBox(label)
                cb.setChecked(bool(c.get(name, True)))
                cb.toggled.connect(self._set(lambda on, n=name: c.__setitem__(n, on)))
                self.form.addRow(cb)

    def _page_form(self):
        fig, page = self.fig, self.fig.page
        self.form.addRow(QLabel("<b>" + _("Page") + "</b>"))
        title = QLineEdit(fig.title)

        def retitle():
            if title.text().strip() and title.text().strip() != fig.title:
                fig.title = title.text().strip()
                self._refresh_figures()
                self.edited()
        title.editingFinished.connect(retitle)
        self.form.addRow(_("Title"), title)
        size = QComboBox()
        for name, w in JOURNAL_WIDTHS.items():
            size.addItem(_("Journal, {name} ({w:g} mm)").format(name=_(name), w=w), ("journal", w))
        for name in PAGE_SIZES:
            size.addItem(name, ("paper", name))
        size.addItem(_("Custom"), ("custom", None))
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
            orient = QComboBox()
            orient.addItem(_("Portrait"), "portrait")
            orient.addItem(_("Landscape"), "landscape")
            orient.setCurrentIndex(max(orient.findData(page.orientation), 0))

            def set_orient(i):
                page.orientation = orient.itemData(i)
                self._refresh_figures()
                self.view.zoom_fit()
            orient.currentIndexChanged.connect(self._set(set_orient))
            self.form.addRow(_("Orientation"), orient)
        else:
            def set_w(v):
                page.width = v
                self._refresh_figures()

            def set_h(v):
                page.height = v
                self._refresh_figures()
            self.form.addRow(_("Page width"), self._spin(page.width, 20, 2000, 1, " mm", self._set(set_w)))
            self.form.addRow(_("Page height"), self._spin(page.height, 20, 2000, 1, " mm", self._set(set_h)))

        def set_margins(v):
            page.margins = [v] * 4
        self.form.addRow(_("Margins"), self._spin(page.margins[0], 0, 100, 0.5, " mm", self._set(set_margins)))
        grid = QComboBox()
        for g in (1.0, 2.0, 5.0, 10.0):
            grid.addItem(f"{g:g} mm", g)
        grid.setCurrentIndex(max(grid.findData(float(page.grid.get("size", 1.0))), 0))
        grid.currentIndexChanged.connect(self._set(lambda i: page.grid.__setitem__("size", grid.itemData(i))))
        self.form.addRow(_("Grid"), grid)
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
        path, flt = QFileDialog.getSaveFileName(
            self, _("Export the figure"), f"{self.fig.title}.pdf",
            _("PDF (*.pdf);;SVG (*.svg);;EPS (*.eps);;PNG, 300 dpi (*.png);;TIFF, 300 dpi (*.tif)"))
        if not path:
            return
        try:
            export_figure(self.fig, self.env(), path, dpi=300.0)
        except Exception as exc:
            QMessageBox.critical(self, _("Export the figure"), str(exc))
            return
        self.ctl.status.emit(_("Figure written to {path}").format(path=path))
