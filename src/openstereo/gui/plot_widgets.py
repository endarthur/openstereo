"""Plot panels: interactive stereonet, rose diagram, fabric diagrams, report."""
from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.path import Path as MplPath
from matplotlib.widgets import LassoSelector, PolygonSelector
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QGuiApplication
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QScrollArea,
    QSplitter,
    QPushButton,
    QTextBrowser,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from ..core.geometry import great_circle_points, project_polylines, small_circle_points
from ..core.orientation import angle_between_axes, normalize, vector_to_line
from ..core.projection import View, rotation_between, rotation_matrix
from ..plotting.fabric import FabricRenderer
from ..plotting.rose import RoseRenderer
from ..plotting.stereonet import StereonetRenderer
from ..plotting.paleostress_plot import PaleostressRenderer, paleostress_targets
from ..plotting.view3d import Sphere3DRenderer
from ..report import project_report

EXPORT_FILTER = "PNG image (*.png);;SVG vector (*.svg);;PDF (*.pdf);;EPS (*.eps);;TIFF (*.tif)"


def export_figure(parent, fig):
    path, flt = QFileDialog.getSaveFileName(parent, "Export figure", "", EXPORT_FILTER)
    if not path:
        return
    ext = flt.split("*")[1].split(")")[0]
    if not path.lower().endswith(ext):
        path += ext
    dpi = 300
    if ext in (".png", ".tif"):
        dpi, ok = QInputDialog.getInt(parent, "Resolution", "DPI:", 300, 50, 1200, 50)
        if not ok:
            return
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")


class _Canvas(FigureCanvasQTAgg):
    def __init__(self):
        self.figure = Figure(figsize=(8, 6), dpi=100, facecolor="white")
        super().__init__(self.figure)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)


class _PlotPanel(QWidget):
    """Base: toolbar + canvas, redraws when the controller changes (only
    when the panel is visible; otherwise on the next show)."""

    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self.ctl = controller
        self.canvas = _Canvas()
        self.toolbar = QToolBar()
        self.toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.toolbar)
        lay.addWidget(self.canvas, 1)
        self._dirty = True
        self.ctl.changed.connect(self._on_changed)

    def _on_changed(self):
        self._dirty = True
        if self.isVisible():
            self.redraw()

    def showEvent(self, e):
        super().showEvent(e)
        if self._dirty:
            QTimer.singleShot(0, self.redraw)

    def redraw(self):  # pragma: no cover - overridden
        raise NotImplementedError


# ====================================================================== stereonet
class StereonetPanel(_PlotPanel):
    MODES = (
        ("info", "Info", "Hover: read attitude under the cursor; click: pick nearest measurement"),
        ("rotate", "Rotate", "Drag to rotate the sphere (Shift+drag: spin about the view axis)"),
        ("lasso", "Lasso", "Freehand selection of the current dataset (Shift: add, Ctrl: remove)"),
        ("polygon", "Polygon", "Polygon selection: click vertices, close on the first one"),
        ("cone", "Cone", "Drag from a centre to select measurements inside a cone (small circle)"),
        ("measure", "Measure", "Drag between two points: angle and the plane containing both"),
        ("set", "Set window", "Drag between opposite corners to add a set window to the current dataset "
                              "(drag outside the circle to wrap it; Shift: add the window to the selected set)"),
        ("digitize", "Digitize", "Click to add measurements to a digitized dataset (planes: click the pole); "
                                 "right-click removes the last one"),
    )

    def __init__(self, controller, parent=None):
        super().__init__(controller, parent)
        self.renderer = StereonetRenderer(self.canvas.figure)
        self.mode = "info"
        self._press = None
        self._selector = None
        self._overlay = []
        self._measure = None
        self._drag_pending = False
        group = QActionGroup(self)
        for key, label, tip in self.MODES:
            a = QAction(label, self, checkable=True)
            a.setToolTip(tip)
            a.setStatusTip(tip)
            a.setData(key)
            a.setChecked(key == "info")
            group.addAction(a)
            self.toolbar.addAction(a)
        group.triggered.connect(lambda a: self.set_mode(a.data()))
        self.toolbar.addSeparator()
        self.toolbar.addAction("Reset view", self.reset_rotation).setToolTip("Remove the display rotation")
        self.toolbar.addAction("Centre on…", self.center_on).setToolTip("Rotate so that a given line plots at the centre")
        self.toolbar.addSeparator()
        self.toolbar.addAction("Subset", lambda: self.ctl.subset_from_selection(True)).setToolTip(
            "New dataset from the selected measurements")
        self.toolbar.addAction("Invert", self.ctl.invert_selection).setToolTip("Invert selection")
        self.toolbar.addAction("Clear", self.ctl.clear_selection).setToolTip("Clear selection")
        self.toolbar.addSeparator()
        self.toolbar.addAction("Export…", lambda: export_figure(self, self.canvas.figure))
        c = self.canvas
        c.mpl_connect("motion_notify_event", self._on_motion)
        c.mpl_connect("button_press_event", self._on_press)
        c.mpl_connect("button_release_event", self._on_release)
        self.ctl.current_changed.connect(self._reset_selector)

    # ------------------------------------------------------------ drawing
    def redraw(self):
        self._dirty = False
        self.renderer.draw(self.ctl.project, self.ctl.selection)
        for it, lyr in getattr(self.renderer, "pending_bootstrap", []):
            self.ctl.request_bootstrap(it, lyr)
        self._overlay = []
        if self._measure is not None:
            self._draw_measure(*self._measure)
        self._reset_selector()
        self.canvas.draw_idle()

    @property
    def view(self) -> View:
        return self.renderer.view

    def _display_vec(self, x, y) -> np.ndarray:
        """Display-frame lower-hemisphere vector under plot point (x, y)."""
        if self.view.hemisphere == "upper":
            x, y = -x, -y
        r2 = x * x + y * y
        if r2 > 1.0:  # clamp to the primitive
            s = 1.0 / np.sqrt(r2)
            x, y = x * s, y * s
        return normalize(self.view.proj.inverse(x, y))

    def _inside(self, event) -> bool:
        return (event.inaxes is self.renderer.ax and event.xdata is not None
                and event.xdata ** 2 + event.ydata ** 2 <= 1.0)

    # ------------------------------------------------------------ modes
    def set_mode(self, mode: str):
        self.mode = mode
        self._press = None
        if mode != "measure" and self._measure is not None:
            self._measure = None
            self.redraw()
        self._reset_selector()
        tips = dict((k, t) for k, _, t in self.MODES)
        self.ctl.status.emit(tips[mode])

    def _reset_selector(self):
        if self._selector is not None:
            try:
                self._selector.disconnect_events()
            except (AttributeError, ValueError):
                pass
            self._selector = None
        ax = self.renderer.ax
        if ax is None:
            return
        props = {"color": "#e6550d", "linewidth": 1.5}
        if self.mode == "lasso":
            self._selector = LassoSelector(ax, self._on_lasso, props=props, useblit=True)
        elif self.mode == "polygon":
            self._selector = PolygonSelector(ax, self._on_polygon, props=props, useblit=True)

    def _target(self):
        item = self.ctl.current_item
        if item is None or item.selection_vectors() is None:
            QMessageBox.information(self, "Selection",
                                    "Choose a dataset (planes, lines, faults or small circles) in the Layers panel first.")
            return None
        return item

    def _apply_mask(self, item, mask):
        mods = QGuiApplication.keyboardModifiers()
        mode = "add" if mods & Qt.KeyboardModifier.ShiftModifier else (
            "remove" if mods & Qt.KeyboardModifier.ControlModifier else "replace")
        self.ctl.set_selection(item, np.flatnonzero(mask), mode)

    def _select_in_path(self, verts):
        item = self._target()
        if item is None or len(verts) < 3:
            return
        X, Y = item.plot_xy(self.view)
        mask = MplPath(verts).contains_points(np.column_stack((X, Y)))
        self._apply_mask(item, mask)

    def _on_lasso(self, verts):
        self._select_in_path(verts)

    def _on_polygon(self, verts):
        self._select_in_path(verts)
        QTimer.singleShot(0, self._reset_selector)

    # ------------------------------------------------------------ mouse
    def _on_motion(self, event):
        if event.inaxes is not self.renderer.ax or event.xdata is None:
            return
        x, y = event.xdata, event.ydata
        if self.mode == "rotate" and self._press is not None:
            self._rotate_drag(event)
            return
        if self.mode in ("cone", "measure") and self._press is not None:
            self._preview(event)
            return
        if self.mode == "set" and self._press is not None:
            self._preview_set(event)
            return
        if x * x + y * y > 1.0:
            return
        v = self.view.unproject(x, y)
        t, p = vector_to_line(v)
        t, p = float(t), float(p)
        msg = (f"Line {t:05.1f}/{p:04.1f}   |   plane with this pole {(t + 180) % 360:05.1f}/{90 - p:04.1f}"
               f"   (strike RHR {(t + 90) % 360:05.1f})")
        hit = self._nearest(x, y)
        if hit is not None:
            item, i = hit
            msg += f"   |   {item.name} row {i + 1}: {self._describe(item, i)}"
        self.ctl.status.emit(msg)

    def _describe(self, item, i) -> str:
        d = item.data
        if d.kind == "planes":
            return f"{d.dipdir[i]:05.1f}/{d.dip[i]:04.1f}"
        if d.kind == "lines":
            return f"{d.trend[i]:05.1f}/{d.plunge[i]:04.1f}"
        if d.kind == "faults":
            return f"{d.dipdir[i]:05.1f}/{d.dip[i]:04.1f}  {d.trend[i]:05.1f}/{d.plunge[i]:04.1f}  {d.sense[i]}"
        if d.kind == "small_circles":
            return f"{d.trend[i]:05.1f}/{d.plunge[i]:04.1f} α={d.alpha[i]:g}"
        if d.kind == "directions":
            if d.coords == "vgp":
                return f"{d.names[i]}: pole {d.inc[i]:+.1f}°N {d.dec[i]:.1f}°E"
            return f"{d.names[i]}: D/I {d.dec[i]:05.1f}/{d.inc[i]:+05.1f}"
        if d.kind == "ams":
            from ..core.orientation import vector_to_line
            t, p = vector_to_line(d.principal[1][i])
            k1, k2, k3 = (f"{float(a):05.1f}/{float(b):04.1f}" for a, b in zip(t, p))
            return f"{d.names[i]}: k1 {k1}, k2 {k2}, k3 {k3}, Pj {d.shape.Pj[i]:.3f}, T {d.shape.T[i]:+.2f}"
        return ""

    def _nearest(self, x, y, tol=0.03):
        item = self.ctl.current_item
        if item is None or not item.visible or item.selection_vectors() is None:
            return None
        X, Y = item.plot_xy(self.view)
        d2 = (X - x) ** 2 + (Y - y) ** 2
        i = int(np.argmin(d2))
        return (item, i) if d2[i] <= tol * tol else None

    def _on_press(self, event):
        if (self.mode == "digitize" and event.inaxes is self.renderer.ax and event.xdata is not None
                and event.button in (1, 3)):
            self._digitize(event)
            return
        if event.inaxes is not self.renderer.ax or event.xdata is None or event.button != 1:
            return
        if self.mode == "info":
            hit = self._nearest(event.xdata, event.ydata)
            if hit is not None:
                self._apply_mask(hit[0], np.arange(len(hit[0].data)) == hit[1])
            return
        if self.mode == "rotate":
            spin = bool(QGuiApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier)
            self._press = (self._display_vec(event.xdata, event.ydata), np.asarray(self.ctl.project.view.rotation),
                           spin, np.arctan2(event.ydata, event.xdata))
        elif self.mode in ("cone", "measure") and self._inside(event):
            self._press = self._display_vec(event.xdata, event.ydata)
        elif self.mode == "set":
            self._press = self._corner(event.xdata, event.ydata)

    def _on_release(self, event):
        if self._press is None:
            return
        press, self._press = self._press, None
        if self.mode == "rotate":
            self.ctl.notify()
            return
        if event.xdata is None:
            self._clear_overlay()
            return
        if self.mode == "set":
            self._clear_overlay()
            self._finish_set(press, self._corner(event.xdata, event.ydata))
            return
        p1 = self._display_vec(event.xdata, event.ydata)
        a = self.view.from_display(press)
        b = self.view.from_display(p1)
        if self.mode == "cone":
            item = self._target()
            if item is not None:
                alpha = float(angle_between_axes(a, b))
                mask = angle_between_axes(item.selection_vectors(), a[None, :]) <= alpha
                self._apply_mask(item, mask)
        elif self.mode == "measure":
            self._measure = (a, b)
            self.redraw()

    def _rotate_drag(self, event):
        p0, R0, spin, ang0 = self._press
        if spin:
            dang = np.arctan2(event.ydata, event.xdata) - ang0
            if self.view.hemisphere == "upper":
                dang = -dang
            Rinc = rotation_matrix(np.array([0.0, 0.0, 1.0]), dang)
        else:
            p1 = self._display_vec(event.xdata, event.ydata)
            Rinc = rotation_between(p0, p1)
        self.ctl.project.view.rotation = (Rinc @ R0).tolist()
        if not self._drag_pending:  # throttle: one redraw per event-loop pass
            self._drag_pending = True
            QTimer.singleShot(0, self._drag_redraw)

    def _drag_redraw(self):
        self._drag_pending = False
        self.redraw()

    def _digitize(self, event):
        item = self.ctl.current_item
        target = item if (item is not None and item.source.get("digitized")) else None
        if event.button == 3:
            if not self.ctl.undo_digitize(target):
                self.ctl.status.emit("Right-click removes the last point of the selected digitized dataset")
            return
        if not self._inside(event):
            return
        v = self.view.unproject(event.xdata, event.ydata)
        kind = None
        if target is None:
            opts = ["Planes (click their poles)", "Lines"]
            choice, ok = QInputDialog.getItem(self, "Digitize", "New dataset of:", opts, 0, False)
            if not ok:
                return
            kind = "planes" if choice == opts[0] else "lines"
        it = self.ctl.digitize(target, v, kind)
        self.ctl.set_current(it, None)
        d = it.data
        last = f"{d.dipdir[-1]:05.1f}/{d.dip[-1]:04.1f}" if d.kind == "planes" else f"{d.trend[-1]:05.1f}/{d.plunge[-1]:04.1f}"
        self.ctl.status.emit(f"{it.name}: {len(d)} measurements, last {last} (right-click: remove the last)")

    def _corner(self, x, y):
        """Plot coordinates -> (trend, plunge) without folding to the lower
        hemisphere: outside the primitive the plunge is negative (wrapped window)."""
        from ..core.sets import vector_to_trend_plunge
        X, Y = (-x, -y) if self.view.hemisphere == "upper" else (x, y)
        d = self.view.proj.inverse(X, Y)
        t, p = vector_to_trend_plunge(self.view.from_display(d))
        return float(t), float(max(-89.0, p))

    def _set_target(self):
        item = self.ctl.current_item
        if item is None or item.selection_vectors() is None:
            QMessageBox.information(self, "Set window",
                                    "Choose a dataset of planes, lines, faults or small circles in Layers first.")
            return None
        return item

    def _preview_set(self, event):
        from ..core.sets import SetWindow, window_outline
        if event.xdata is None:
            return
        self._clear_overlay()
        t1, p1 = self._press
        t2, p2 = self._corner(event.xdata, event.ydata)
        w = SetWindow("preview", t1, p1, t2, p2)
        X, Y = project_polylines(window_outline(w)[None], self.view, axial=True)
        self._overlay += self.renderer.ax.plot(X, Y, color="#e6550d", lw=1.5, zorder=900)
        self.ctl.status.emit(f"Set window {t1:05.1f}/{p1:04.1f} to {t2:05.1f}/{p2:04.1f}"
                             + ("  (wrapped)" if min(p1, p2) < 0 else ""))
        self.canvas.draw_idle()

    def _finish_set(self, c1, c2):
        item = self._set_target()
        if item is None:
            return
        if abs(c1[0] - c2[0]) < 0.5 and abs(c1[1] - c2[1]) < 0.5:
            return  # a click, not a drag
        cur = self.ctl.current_layer
        join = cur if (cur is not None and cur.kind == "set_window" and cur in item.layers and
                       QGuiApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier) else None
        self.ctl.add_set_window(item, (*c1, *c2), same_set_as=join)

    def _clear_overlay(self):
        for a in self._overlay:
            a.remove()
        self._overlay = []

    def _preview(self, event):
        if event.xdata is None:
            return
        self._clear_overlay()
        a = self.view.from_display(self._press)
        b = self.view.from_display(self._display_vec(event.xdata, event.ydata))
        ax = self.renderer.ax
        if self.mode == "cone":
            alpha = float(angle_between_axes(a, b))
            X, Y = project_polylines(small_circle_points(a, alpha), self.view, axial=True)
            self._overlay += ax.plot(X, Y, color="#e6550d", lw=1.5, zorder=900)
            self.ctl.status.emit(f"Cone half-angle {alpha:.1f}°")
        else:
            self._draw_measure(a, b, preview=True)
        self.canvas.draw_idle()

    def _draw_measure(self, a, b, preview=False):
        ax = self.renderer.ax
        n = np.cross(a, b)
        if np.linalg.norm(n) < 1e-9:
            return
        n = normalize(n)
        X, Y = project_polylines(great_circle_points(n[None]), self.view, axial=False)
        art = ax.plot(X, Y, color="#e6550d", lw=1.4, ls="--", zorder=900)
        Xa, Ya = self.view.project_axes(np.array([a, b]))
        art += ax.plot(Xa, Ya, ls="none", marker="o", ms=6, mfc="#e6550d", mec="black", zorder=901)
        ang = float(angle_between_axes(a, b))
        t, p = vector_to_line(n)
        msg = (f"Angle {ang:.1f}°  |  plane containing both: {(float(t) + 180) % 360:05.1f}/{90 - float(p):04.1f}"
               f"  (pole {float(t):05.1f}/{float(p):04.1f})")
        txt = ax.text(-1.05, 1.05, msg, fontsize=8, color="#a63603", zorder=902, va="bottom")
        self._overlay += art + [txt]
        self.ctl.status.emit(msg)

    # ------------------------------------------------------------ view
    def reset_rotation(self):
        self.ctl.project.view.rotation = np.eye(3).tolist()
        self.ctl.notify()

    def center_on(self):
        text, ok = QInputDialog.getText(self, "Centre view", "Line to place at the centre (trend/plunge):", text="0/90")
        if not ok:
            return
        try:
            t, p = (float(x) for x in text.replace(",", "/").replace(" ", "/").split("/") if x)
            v = View(self.ctl.project.view.projection, self.ctl.project.view.hemisphere).centered_on(t, p)
        except ValueError as exc:
            QMessageBox.warning(self, "Centre view", f"Invalid attitude: {exc}")
            return
        self.ctl.project.view.rotation = v.rotation.tolist()
        self.ctl.notify()


# ====================================================================== rose / fabric
class RosePanel(_PlotPanel):
    def __init__(self, controller, parent=None):
        super().__init__(controller, parent)
        self.renderer = RoseRenderer(self.canvas.figure)
        self.toolbar.addAction("Export…", lambda: export_figure(self, self.canvas.figure))

    def redraw(self):
        self._dirty = False
        self.renderer.draw(self.ctl.project)
        self.canvas.draw_idle()


class FabricPanel(_PlotPanel):
    def __init__(self, controller, parent=None):
        super().__init__(controller, parent)
        self.renderer = FabricRenderer(self.canvas.figure)
        self.toolbar.addAction("Export…", lambda: export_figure(self, self.canvas.figure))

    def redraw(self):
        self._dirty = False
        self.renderer.draw(self.ctl.project)
        self.canvas.draw_idle()


class View3DPanel(_PlotPanel):
    """Rotatable 3-D view (drag with the left mouse button; right button or
    wheel to zoom). Settings are in the panel on the right."""

    VIEWS = {"Top": (90.0, -90.0), "Oblique": (28.0, -60.0), "From S": (0.0, -90.0), "From E": (0.0, 0.0)}

    def __init__(self, controller, parent=None):
        super().__init__(controller, parent)
        from .properties import build_form

        self._build_form = build_form
        self.renderer = Sphere3DRenderer(self.canvas.figure)
        for name, (elev, azim) in self.VIEWS.items():
            self.toolbar.addAction(name, lambda e=elev, a=azim: self.set_camera(e, a)).setToolTip(
                f"Camera: {name.lower()}")
        self.toolbar.addSeparator()
        self.toolbar.addAction("Export…", lambda: export_figure(self, self.canvas.figure))
        # settings panel on the right
        lay = self.layout()
        lay.removeWidget(self.canvas)
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.addWidget(self.canvas)
        self.side = QScrollArea()
        self.side.setWidgetResizable(True)
        self.side.setMinimumWidth(180)
        self.splitter.addWidget(self.side)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 0)
        self.splitter.setCollapsible(0, False)
        self.splitter.setSizes([900, 330])
        lay.addWidget(self.splitter, 1)
        self.ctl.structure_changed.connect(self._rebuild_form)
        self.ctl.selection_changed.connect(self._on_changed)
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.canvas.mpl_connect("button_release_event", self._on_release)
        self._rebuild_form()

    def _on_scroll(self, event):
        """Mouse wheel: zoom in/out (10 % per step)."""
        step = 1.1 ** (event.step if event.step else (1 if event.button == "up" else -1))
        self.renderer.set_wheel_zoom(self.renderer.zoom * step)
        self.canvas.draw_idle()

    def _on_release(self, _event):
        # After a mouse rotation the camera may have crossed the equatorial
        # plane: redraw so that the plane is stacked correctly.
        r = self.renderer
        if r.ax is not None and (r.ax.elev >= 0) != (r.camera[0] >= 0):
            self.redraw()

    def _rebuild_form(self):
        box = QWidget()
        v = QVBoxLayout(box)
        info = QLabel("<b>3-D view</b><br><small>Shows the datasets and layers checked in Layers. "
                      "Drag to rotate; mouse wheel to zoom; the camera buttons reset the zoom.</small>")
        info.setWordWrap(True)
        v.addWidget(info)
        v.addWidget(self._build_form(self.ctl.project.view3d, lambda _n: self.ctl.notify()))
        v.addStretch(1)
        self.side.setWidget(box)

    def set_camera(self, elev, azim):
        """Preset camera; also resets the wheel zoom."""
        r = self.renderer
        r.zoom = 1.0
        if r.ax is not None:
            r.ax.view_init(elev, azim)  # draw() reads the camera from the axes
        r.camera = (elev, azim, 0.0)
        self.redraw()

    def redraw(self):
        self._dirty = False
        self.renderer.draw(self.ctl.project, self.ctl.selection)
        for it, lyr in getattr(self.renderer, "pending_bootstrap", []):
            self.ctl.request_bootstrap(it, lyr)
        self.canvas.draw_idle()


class PaleostressPanel(_PlotPanel):
    """Mohr diagram and ANG/RUP histograms of one paleostress inversion, or
    the right-dihedra diagnostics (counting deviation, axes, R) of a dihedra layer."""

    def __init__(self, controller, parent=None):
        super().__init__(controller, parent)
        self.renderer = PaleostressRenderer(self.canvas.figure)
        self.combo = QComboBox()
        self.combo.setMinimumWidth(320)
        self.combo.currentIndexChanged.connect(lambda _i: self._draw())
        from ..core.paleostress import METHODS
        self.method_combo = QComboBox()
        for key, label in METHODS.items():
            self.method_combo.addItem(label, key)
        self.method_combo.setToolTip("Inversion method of the selected layer (same as in Properties)")
        self.method_combo.currentIndexChanged.connect(self._method_chosen)
        self.toolbar.addWidget(QLabel(" Dataset / layer: "))
        self.toolbar.addWidget(self.combo)
        self.toolbar.addWidget(QLabel("  Method: "))
        self.toolbar.addWidget(self.method_combo)
        self.toolbar.addSeparator()
        self.toolbar.addAction("Export…", lambda: export_figure(self, self.canvas.figure))
        self.ctl.current_changed.connect(self._on_changed)
        self._targets: list = []

    def _current_target(self):
        i = self.combo.currentIndex()
        return self._targets[i] if 0 <= i < len(self._targets) else None

    @staticmethod
    def _methods_for(layer):
        if layer is not None and layer.kind == "dihedra":
            from ..core.dihedra import METHODS as DM
            return DM
        from ..core.paleostress import METHODS as PM
        return PM

    def _sync_method_combo(self):
        target = self._current_target()
        mc = self.method_combo
        mc.blockSignals(True)
        mc.setEnabled(target is not None)
        if target is not None:
            methods = self._methods_for(target[1])
            if [mc.itemData(i) for i in range(mc.count())] != list(methods):
                mc.clear()
                for key, label in methods.items():
                    mc.addItem(label, key)
            mc.setCurrentIndex(mc.findData(target[1].style.method))
        mc.blockSignals(False)

    def _method_chosen(self, _i):
        target = self._current_target()
        method = self.method_combo.currentData()
        if target is None or target[1].style.method == method:
            return
        target[1].style.method = method
        # same path as the Properties panel: relabel the tree, rebuild properties, redraw
        self.ctl.notify_structure()

    def _refresh_combo(self):
        targets = paleostress_targets(self.ctl.project)
        keep = self.combo.currentData()
        self.combo.blockSignals(True)
        self.combo.clear()
        for i, (item, lyr) in enumerate(targets):
            kind = "right dihedra" if lyr.kind == "dihedra" else "inversion"
            self.combo.addItem(f"{item.name} — {kind}: {self._methods_for(lyr)[lyr.style.method]}", i)
        self._targets = targets
        # selected layer > first inversion of the selected dataset > previous choice
        # identity, not ==: layers are dataclasses and equal-looking layers of
        # different datasets compare equal
        by_layer = [i for i, (_, lyr) in enumerate(targets) if lyr is self.ctl.current_layer]
        by_item = [i for i, (it, _) in enumerate(targets) if it is self.ctl.current_item]
        if by_layer:
            idx = by_layer[0]
        elif by_item:
            idx = by_item[0]
        elif keep is not None and keep < len(targets):
            idx = keep
        else:
            idx = 0
        if targets:
            self.combo.setCurrentIndex(idx)
        self.combo.blockSignals(False)

    def redraw(self):
        self._dirty = False
        self._refresh_combo()
        self._draw()

    def _draw(self):
        """Draw the inversion chosen in the dataset/layer list (no list refresh)."""
        target = self._current_target()
        self._sync_method_combo()
        self.renderer.draw(self.ctl.project, target)
        for it, lyr in self.renderer.pending_bootstrap:
            self.ctl.request_bootstrap(it, lyr)
        self.canvas.draw_idle()


class ReportPanel(QWidget):
    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self.ctl = controller
        self.browser = QTextBrowser()
        bar = QHBoxLayout()
        b1 = QPushButton("Copy")
        b1.clicked.connect(lambda: QApplication.clipboard().setText(self.browser.toPlainText()))
        b2 = QPushButton("Save HTML…")
        b2.clicked.connect(self._save)
        self.only_current = QCheckBox("Only the dataset selected in Layers")
        self.only_current.toggled.connect(lambda _v: self.refresh())
        self.ctl.current_changed.connect(self._on_changed)
        bar.addWidget(b1)
        bar.addWidget(b2)
        bar.addSpacing(12)
        bar.addWidget(self.only_current)
        bar.addStretch(1)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addLayout(bar)
        lay.addWidget(self.browser, 1)
        self._dirty = True
        self.ctl.changed.connect(self._on_changed)

    def _on_changed(self):
        self._dirty = True
        if self.isVisible():
            self.refresh()

    def showEvent(self, e):
        super().showEvent(e)
        if self._dirty:
            self.refresh()

    def items(self):
        """Datasets checked in the Layers panel, or just the current one."""
        if self.only_current.isChecked():
            cur = self.ctl.current_item
            return [cur] if cur is not None and cur in self.ctl.project.items else []
        return [it for it in self.ctl.project.items if it.visible]

    def refresh(self):
        self._dirty = False
        items = self.items()
        if not items:
            self.browser.setHtml("<p>No dataset is checked in the Layers panel"
                                 + (" / selected" if self.only_current.isChecked() else "") + ".</p>")
            return
        self.browser.setHtml(project_report(self.ctl.project, items))

    def _save(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save report", "", "HTML (*.html)")
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write("<html><meta charset='utf-8'><body>" + project_report(self.ctl.project, self.items())
                        + "</body></html>")


# ====================================================================== focal mechanisms
class FocalPanel(_PlotPanel):
    """Beach balls of a focal-mechanism dataset, or its Kaverina classification diagram."""

    def __init__(self, controller, parent=None):
        super().__init__(controller, parent)
        from PySide6.QtWidgets import QSpinBox
        from ..plotting.focal_plot import FocalRenderer
        self.renderer = FocalRenderer(self.canvas.figure)
        self.item_combo = QComboBox()
        self.item_combo.setMinimumWidth(220)
        self.view_combo = QComboBox()
        self.view_combo.addItem("Beach balls", "balls")
        self.view_combo.addItem("Classification (Kaverina diagram)", "kaverina")
        self.view_combo.addItem("Source type (Hudson diagram)", "hudson")
        self.view_combo.addItem("Compare solutions (Kagan angle)", "kagan")
        self.tensor_combo = QComboBox()
        self.tensor_combo.addItem("Moment tensor", "full")
        self.tensor_combo.addItem("Double couple", "dc")
        self.color_combo = QComboBox()
        self.color_combo.addItem("Colour by class", "class")
        self.color_combo.addItem("Colour by stress regime (WSM)", "wsm")
        self.color_combo.addItem("Colour by Kagan cluster", "cluster")
        self.color_combo.addItem("Single colour", "single")
        from PySide6.QtWidgets import QDoubleSpinBox
        self.cluster_deg = QDoubleSpinBox()
        self.cluster_deg.setRange(5.0, 90.0)
        self.cluster_deg.setSingleStep(5.0)
        self.cluster_deg.setValue(30.0)
        self.cluster_deg.setPrefix("cluster ≤ ")
        self.cluster_deg.setSuffix("°")
        self.cluster_deg.setToolTip("Average-linkage clustering: clusters merge while their mean Kagan angle is "
                                    "below this value")
        self.sort_combo = QComboBox()
        for k, lab in (("time", "by time"), ("mw", "by magnitude"), ("depth", "by depth")):
            self.sort_combo.addItem(lab, k)
        self.cols = QSpinBox()
        self.cols.setRange(2, 20)
        self.cols.setValue(8)
        self.cols.setPrefix("columns ")
        self.page = QSpinBox()
        self.page.setRange(1, 1)
        self.page.setPrefix("page ")
        for w in (self.item_combo, self.view_combo, self.tensor_combo, self.color_combo, self.sort_combo):
            w.currentIndexChanged.connect(lambda _i: self._draw())
        for w in (self.cols, self.page, self.cluster_deg):
            w.valueChanged.connect(lambda _v: self._draw())
        for w in (QLabel(" Dataset: "), self.item_combo, self.view_combo, self.tensor_combo, self.color_combo,
                  self.cluster_deg, self.sort_combo, self.cols, self.page):
            self.toolbar.addWidget(w)
        self.toolbar.addSeparator()
        self.toolbar.addAction("Export…", lambda: export_figure(self, self.canvas.figure))
        self.toolbar.addAction("Lasso", self._lasso).setToolTip(
            "Freehand selection in the Kaverina / Hudson diagrams (Shift: add, Ctrl: remove)")
        self.toolbar.addAction("Subset", lambda: self.ctl.subset_from_selection(True)).setToolTip(
            "New dataset from the selected events")
        self.ctl.current_changed.connect(self._on_changed)
        self.ctl.selection_changed.connect(self._on_changed)
        self.canvas.mpl_connect("button_press_event", self._on_click)
        self._items: list = []
        self._lasso_sel = None

    def _current(self):
        i = self.item_combo.currentIndex()
        return self._items[i] if 0 <= i < len(self._items) else None

    def _mode(self):
        mods = QGuiApplication.keyboardModifiers()
        return "add" if mods & Qt.KeyboardModifier.ShiftModifier else (
            "remove" if mods & Qt.KeyboardModifier.ControlModifier else "replace")

    def _on_click(self, event):
        r = self.renderer
        item = self._current()
        if item is None or r.hit_ax is None or event.inaxes is not r.hit_ax or event.button != 1 or self._lasso_sel:
            return
        if len(r.hit_xy) == 0:
            return
        d2 = np.sum((r.hit_xy - [event.xdata, event.ydata]) ** 2, axis=1)
        k = int(np.argmin(d2))
        if d2[k] <= r.hit_radius ** 2:
            self.ctl.set_selection(item, [int(r.hit_idx[k])], self._mode())
        elif self._mode() == "replace":
            self.ctl.clear_selection()

    def _lasso(self):
        from matplotlib.widgets import LassoSelector
        r = self.renderer
        if r.hit_ax is None or self._current() is None:
            return
        self.ctl.status.emit("Draw around the events to select (Shift: add, Ctrl: remove)")

        def done(verts):
            item = self._current()
            inside = MplPath(verts).contains_points(r.hit_xy) if len(r.hit_xy) else np.zeros(0, bool)
            self._lasso_sel.disconnect_events()
            self._lasso_sel = None
            if item is not None:
                self.ctl.set_selection(item, r.hit_idx[inside], self._mode())

        self._lasso_sel = LassoSelector(r.hit_ax, done, props={"color": "#e6550d", "linewidth": 1.5})

    def _refresh(self):
        from ..plotting.focal_plot import focal_targets
        items = focal_targets(self.ctl.project)
        cur = self._items[self.item_combo.currentIndex()] if 0 <= self.item_combo.currentIndex() < len(self._items) else None
        if self.ctl.current_item in items:
            cur = self.ctl.current_item
        self.item_combo.blockSignals(True)
        self.item_combo.clear()
        for it in items:
            self.item_combo.addItem(it.name)
        self._items = items
        if items:
            self.item_combo.setCurrentIndex(next((i for i, it in enumerate(items) if it is cur), 0))
        self.item_combo.blockSignals(False)

    def redraw(self):
        self._dirty = False
        self._refresh()
        self._draw()

    def _draw(self):
        i = self.item_combo.currentIndex()
        item = self._items[i] if 0 <= i < len(self._items) else None
        per_page = self.cols.value() * max(1, int(round(self.cols.value() * 0.6)))
        pages = self.renderer.draw(self.ctl.project, item, view=self.view_combo.currentData(),
                                   color_by=self.color_combo.currentData(), color="#444444",
                                   tensor=self.tensor_combo.currentData(), columns=self.cols.value(),
                                   page=self.page.value() - 1, per_page=per_page,
                                   sort=self.sort_combo.currentData(), cluster_deg=self.cluster_deg.value(),
                                   selected=self.ctl.selection.get(item.uid, []) if item is not None else [])
        self.page.blockSignals(True)
        self.page.setRange(1, max(1, pages))
        self.page.blockSignals(False)
        self.canvas.draw_idle()


# ====================================================================== paleomagnetism
class PaleomagPanel(_PlotPanel):
    """Fold test, reversal test and AMS shape diagrams of one dataset."""

    def __init__(self, controller, parent=None):
        super().__init__(controller, parent)
        from ..plotting.paleomag_plot import PaleomagRenderer
        self.renderer = PaleomagRenderer(self.canvas.figure)
        self.combo = QComboBox()
        self.combo.setMinimumWidth(320)
        self.combo.currentIndexChanged.connect(lambda _i: self._draw())
        self.toolbar.addWidget(QLabel(" Dataset / analysis: "))
        self.toolbar.addWidget(self.combo)
        self.toolbar.addSeparator()
        self.toolbar.addAction("Export…", lambda: export_figure(self, self.canvas.figure))
        self.ctl.current_changed.connect(self._on_changed)
        self._targets: list = []

    def _current_target(self):
        i = self.combo.currentIndex()
        return self._targets[i] if 0 <= i < len(self._targets) else None

    def _refresh_combo(self):
        from ..plotting.paleomag_plot import paleomag_targets
        targets = paleomag_targets(self.ctl.project)
        prev = self._current_target()
        self.combo.blockSignals(True)
        self.combo.clear()
        for item, lyr in targets:
            self.combo.addItem(f"{item.name} — {lyr.label}")
        self._targets = targets
        # selected layer > previous choice > first analysis of the selected dataset
        idx = next((i for i, (_, lyr) in enumerate(targets) if lyr is self.ctl.current_layer), None)
        if idx is None and prev is not None:
            idx = next((i for i, (it, lyr) in enumerate(targets) if lyr is prev[1]
                        and it is self.ctl.current_item), None)
        if idx is None:
            idx = next((i for i, (it, _) in enumerate(targets) if it is self.ctl.current_item), None)
        if idx is None and prev is not None:
            idx = next((i for i, (_, lyr) in enumerate(targets) if lyr is prev[1]), 0)
        if targets:
            self.combo.setCurrentIndex(idx or 0)
        self.combo.blockSignals(False)

    def redraw(self):
        self._dirty = False
        self._refresh_combo()
        self._draw()

    def _draw(self):
        from PySide6.QtCore import Qt as _Qt
        from PySide6.QtGui import QGuiApplication as _G
        _G.setOverrideCursor(_Qt.CursorShape.WaitCursor)
        try:
            self.renderer.draw(self.ctl.project, self._current_target())
        finally:
            _G.restoreOverrideCursor()
        self.canvas.draw_idle()
