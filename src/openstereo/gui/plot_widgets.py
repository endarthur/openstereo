"""Plot panels: interactive stereonet, rose diagram, fabric diagrams, report."""
from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.path import Path as MplPath
from matplotlib.widgets import LassoSelector, PolygonSelector
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QActionGroup, QGuiApplication
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QInputDialog,
    QLabel,
    QMessageBox,
    QScrollArea,
    QSplitter,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from ..core.geometry import great_circle_points, plane_intersection, project_polylines, small_circle_points
from ..i18n import N_, _
from ..core.orientation import angle_between_axes, normalize, vector_to_line
from ..core.projection import View, rotation_between, rotation_matrix
from ..plotting.fabric import FabricRenderer
from ..project import INTERSECT_PICK_TOLERANCE, INTERSECTION_MIN_ANGLE as INTERSECT_MIN_ANGLE
from ..plotting.rose import RoseRenderer
from ..plotting.stereonet import StereonetRenderer
from ..plotting.paleostress_plot import PaleostressRenderer, paleostress_targets
from ..plotting.view3d import Sphere3DRenderer
from ..report import project_report
from .icons import IconToolbar

EXPORT_TIP = N_("Export the figure as an image (PNG, SVG, PDF, EPS, TIFF)")  # translated where used
EXPORT_FILTER = (N_("PNG image (*.png)"), N_("SVG vector (*.svg)"), "PDF (*.pdf)", "EPS (*.eps)", "TIFF (*.tif)")


def export_figure(parent, fig):
    path, flt = QFileDialog.getSaveFileName(parent, _("Export figure"), "",
                                            ";;".join(_(f) for f in EXPORT_FILTER))
    if not path:
        return
    ext = flt.split("*")[1].split(")")[0]
    if not path.lower().endswith(ext):
        path += ext
    dpi = 300
    if ext in (".png", ".tif"):
        dpi, ok = QInputDialog.getInt(parent, _("Resolution"), "DPI:", 300, 50, 1200, 50)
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
        self.toolbar = IconToolbar()  # add_tool(icon, text, tooltip, slot): icon buttons that follow the theme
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


PlotPanel = _PlotPanel  # public name: base class for the plot panels of plugins


# ====================================================================== stereonet
# how the stereonet is redrawn while rotating with the mouse (View menu)
ROTATION_MODES = {
    "blit": N_("Fast: contours on the sphere, only moving elements redrawn"),
    "sphere": N_("Contours on the sphere, whole figure redrawn"),
    "full": N_("Classic: whole figure redrawn, contours re-triangulated"),
}
DEFAULT_ROTATION_MODE = "blit"


class StereonetPanel(_PlotPanel):
    # toolbar, in this order: (key, icon, text, tooltip); a key in MODES is a
    # mouse mode (checkable), the others are actions; None separates groups
    MODES = ("info", "rotate", "measure", "digitize", "digitize_gc", "intersect", "lasso", "polygon", "cone", "set")
    TOOLS = (  # texts marked with N_() and translated when the toolbar is built
        ("info", "info", N_("Info"), N_("Info: hover to read the attitude under the cursor; click to pick the "
                                        "nearest measurement")),
        ("rotate", "rotate", N_("Rotate"), N_("Rotate the sphere: drag (Shift+drag spins about the view axis)")),
        ("center", "center", N_("Centre on…"), N_("Centre on…: rotate so that a given line plots at the centre")),
        ("reset", "reset", N_("Reset rotation"), N_("Reset rotation: remove the display rotation")),
        None,
        ("measure", "measure", N_("Measure"), N_("Measure: drag between two points for the angle and the plane "
                                                 "containing both")),
        ("digitize", "digitize", N_("Digitize"), N_("Digitize: click to add measurements to a digitized dataset "
                                                    "(planes: click the pole); right-click removes the last one")),
        ("digitize_gc", "digitize_gc", N_("Digitize great circle"),
         N_("Digitize great circle: drag between two points of a great circle to add its plane to a digitized "
            "planes dataset; right-click removes the last one")),
        ("intersect", "intersect", N_("Intersect great circles"),
         N_("Intersect great circles: click two great circles drawn on the net (planes or fault planes) to add "
            "their intersection line to a digitized lines dataset; right-click removes the last one")),
        None,
        ("lasso", "lasso", N_("Lasso"), N_("Lasso selection: freehand selection of the current dataset "
                                           "(Shift: add, Ctrl: remove)")),
        ("polygon", "polygon", N_("Polygon"), N_("Polygon selection: click the vertices, close on the first one "
                                                 "(Shift: add, Ctrl: remove)")),
        ("cone", "cone", N_("Cone"), N_("Cone selection: drag from a centre to select the measurements inside a "
                                        "small circle (Shift: add, Ctrl: remove)")),
        ("set", "setwindow", N_("Set window"), N_("Set window: drag between opposite corners to add a set window "
                                                  "to the current dataset (drag outside the circle to wrap it; "
                                                  "more than half-way round the net for a window wider than "
                                                  "180°; Shift: add the window to the selected set)")),
        None,
        ("subset", "subset", N_("Subset"), N_("Subset: new dataset from the selected measurements")),
        ("invert", "invert", N_("Invert"), N_("Invert selection")),
        ("clear", "clear", N_("Clear"), N_("Clear selection")),
        None,
        ("export", "export", N_("Export…"), N_("Export the stereonet as an image (PNG, SVG, PDF, EPS, TIFF)")),
    )

    def __init__(self, controller, parent=None):
        super().__init__(controller, parent)
        self.renderer = StereonetRenderer(self.canvas.figure)
        self.renderer.defer_density = True  # large densities in the background
        self.mode = "info"
        self._press = None
        self._sweep = None  # set-window drag: [first trend, last trend, trend swept]
        self._isect = []  # intersect mode: picked great circles [(label, pole)], up to two
        self._selector = None
        self._overlay = []
        self._measure = None
        self._drag_pending = False
        self._blit = None  # BlitDrag of the rotation in progress
        self.rotation_mode = DEFAULT_ROTATION_MODE
        self._icon_actions = []
        group = QActionGroup(self)
        slots = {"center": self.center_on, "reset": self.reset_rotation,
                 "subset": lambda: self.ctl.subset_from_selection(True), "invert": self.ctl.invert_selection,
                 "clear": self.ctl.clear_selection, "export": lambda: export_figure(self, self.canvas.figure)}
        for tool in self.TOOLS:
            if tool is None:
                self.toolbar.addSeparator()
                continue
            key, icon_name, text, tip = tool
            a = self.toolbar.add_tool(icon_name, _(text), _(tip), slots.get(key), checkable=key in self.MODES)
            a.setData(key)
            if key in self.MODES:
                a.setChecked(key == "info")
                group.addAction(a)
            self._icon_actions.append((a, icon_name))
        group.triggered.connect(lambda a: self.set_mode(a.data()))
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
        for job in self.renderer.pending_density:
            self.ctl.request_density(*job)
        self._overlay = []
        if self._measure is not None:
            self._draw_measure(*self._measure)
        if self._isect:
            self._draw_intersection()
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
        if self._isect:
            self._isect = []
            self.redraw()
        self._reset_selector()
        for a, _icon in self._icon_actions:  # keep the toolbar in step when the mode is set from code
            if a.data() == mode and not a.isChecked():
                a.setChecked(True)
        tips = {t[0]: t[3] for t in self.TOOLS if t is not None}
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
            QMessageBox.information(self, _("Selection"),
                                    _("Choose a dataset (planes, lines, faults or small circles) in the Layers "
                                      "panel first."))
            return None
        if not item.visible:
            # S9: selecting what cannot be seen would silently make a subset of it
            self.ctl.status.emit(_("{name} is hidden: show it to select from it.").format(name=item.name))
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
        if self.mode == "set" and self._press is not None:  # may go past the net, even out of the axes
            self._preview_set(event)
            return
        if event.inaxes is not self.renderer.ax or event.xdata is None:
            return
        x, y = event.xdata, event.ydata
        if self.mode == "rotate" and self._press is not None:
            self._rotate_drag(event)
            return
        if self.mode in ("cone", "measure", "digitize_gc") and self._press is not None:
            self._preview(event)
            return
        if x * x + y * y > 1.0:
            return
        v = self.view.unproject(x, y)
        t, p = vector_to_line(v)
        t, p = float(t), float(p)
        msg = _("Line {t:05.1f}/{p:04.1f}   |   plane with this pole {dd:05.1f}/{dip:04.1f}"
                "   (strike RHR {strike:05.1f})").format(t=t, p=p, dd=(t + 180) % 360, dip=90 - p,
                                                         strike=(t + 90) % 360)
        hit = self._nearest(x, y)
        if hit is not None:
            item, i = hit
            msg += "   |   " + _("{name} row {row}: {value}").format(name=item.name, row=i + 1,
                                                                  value=self._describe(item, i))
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
        t = item.data_type
        if t.describe is not None:  # dataset type of a plugin
            return t.describe(d, i)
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
        if self.mode in ("digitize_gc", "intersect") and event.button == 3:
            self._undo_digitize()
            return
        if self.mode == "intersect" and event.button == 1 and self._inside(event):
            self._intersect_click(event.xdata, event.ydata)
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
        elif self.mode in ("cone", "measure", "digitize_gc") and self._inside(event):
            self._press = self._display_vec(event.xdata, event.ydata)
        elif self.mode == "set":
            self._press = self._corner(event.xdata, event.ydata)
            self._sweep = [self._press[0], self._press[0], 0.0]  # first and last trend, trend swept clockwise

    def _on_release(self, event):
        if self._press is None:
            return
        press, self._press = self._press, None
        if self.mode == "rotate":
            self._blit = None
            self.ctl.notify()  # full redraw of the final view
            return
        if self.mode == "set":
            self._clear_overlay()
            xy = self._event_xy(event)
            if xy is not None:
                self._finish_set(press, *self._swept_corner(*xy))
            return
        if event.xdata is None:
            self._clear_overlay()
            return
        p1 = self._display_vec(event.xdata, event.ydata)
        a = self.view.from_display(press)
        b = self.view.from_display(p1)
        if self.mode == "cone":
            alpha = float(angle_between_axes(a, b))
            if alpha < 0.5:
                return  # S23: a click, not a drag - keep the current selection
            item = self._target()
            if item is not None:
                mask = angle_between_axes(item.selection_vectors(), a[None, :]) <= alpha
                self._apply_mask(item, mask)
        elif self.mode == "measure":
            self._measure = (a, b)
            self.redraw()
        elif self.mode == "digitize_gc":
            self._clear_overlay()
            self._digitize_great_circle(a, b)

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

    def set_rotation_mode(self, mode: str):
        """How rotation drags are drawn (ROTATION_MODES); "full" also draws
        density maps with the classic triangulation contouring."""
        if mode not in ROTATION_MODES:
            raise ValueError(f"unknown rotation mode {mode!r}")
        self.rotation_mode = mode
        self.renderer.contour_engine = "triangulation" if mode == "full" else "sphere"
        self._blit = None
        self.redraw()

    def _drag_redraw(self):
        self._drag_pending = False
        if self._press is None:  # the drag ended before this frame: release redraws
            return
        if self.rotation_mode != "blit":
            self.redraw()
            return
        if self._blit is None or not self._blit.alive():
            from ..plotting.blit import BlitDrag
            self.redraw()
            self._blit = BlitDrag(self.renderer, self.canvas)
        self._blit.frame(self.ctl.project.view)

    def _digitize(self, event):
        item = self.ctl.current_item
        target = item if (item is not None and item.source.get("digitized")) else None
        if event.button == 3:
            self._undo_digitize()
            return
        if not self._inside(event):
            return
        v = self.view.unproject(event.xdata, event.ydata)
        kind = None
        if target is None:
            opts = [_("Planes (click their poles)"), _("Lines")]
            choice, ok = QInputDialog.getItem(self, _("Digitize"), _("New dataset of:"), opts, 0, False)
            if not ok:
                return
            kind = "planes" if choice == opts[0] else "lines"
        self._report_digitized(self.ctl.digitize(target, v, kind))

    def _digitize_great_circle(self, a, b):
        """Add the plane through data-frame axes ``a`` and ``b`` (its pole is
        a x b) to the current digitized planes dataset, or to a new one."""
        n = np.cross(a, b)
        if np.linalg.norm(n) < 1e-6:  # a click, or two points on one axis: no plane
            self.ctl.status.emit(_("Drag between two different points of the great circle"))
            return
        item = self.ctl.current_item
        target = item if (item is not None and item.source.get("digitized") and item.kind == "planes") else None
        self._report_digitized(self.ctl.digitize(target, normalize(n), "planes"))

    def _great_circles(self):
        """[(item, poles)] of the great circles drawn on the net: visible plane
        and fault datasets whose great-circle layer is on."""
        out = []
        for it in self.ctl.project.items:
            if not it.visible:
                continue
            layer_kind = {"planes": "great_circles", "faults": "fault_planes"}.get(it.kind)
            if layer_kind is None or not any(lyr.kind == layer_kind and lyr.visible for lyr in it.layers):
                continue
            out.append((it, it.data.vectors if it.kind == "planes" else it.data.planes.vectors))
        return out

    def _pick_great_circle(self, x, y, tol_deg=INTERSECT_PICK_TOLERANCE):
        """(label, pole) of the drawn great circle closest to plot point (x, y)
        (angular distance from the clicked axis to the plane), or None."""
        v = self.view.unproject(x, y)
        best = None
        for it, poles in self._great_circles():
            dist = np.degrees(np.arcsin(np.clip(np.abs(poles @ v), 0.0, 1.0)))
            i = int(np.argmin(dist))
            if dist[i] <= tol_deg and (best is None or dist[i] < best[0]):
                best = (float(dist[i]), it, i, poles[i])
        if best is None:
            return None
        _d, it, i, pole = best
        return _("{name} row {row} ({value})").format(name=it.name, row=i + 1, value=self._describe(it, i)), pole

    def _intersect_click(self, x, y):
        """Pick a great circle; the second pick adds the intersection line of
        the two planes to the current digitized lines dataset (or a new one)."""
        pick = self._pick_great_circle(x, y)
        if pick is None:
            self.ctl.status.emit(_("No great circle here: show the great circles (or fault planes) of a dataset "
                                   "and click on one"))
            return
        if len(self._isect) != 1:  # start a new pair
            self._isect = [pick]
            self.redraw()
            self.ctl.status.emit(_("First plane: {plane}. Click a second great circle.").format(plane=pick[0]))
            return
        first = self._isect[0]
        angle = float(angle_between_axes(first[1], pick[1]))
        if angle < INTERSECT_MIN_ANGLE:
            self.ctl.status.emit(_("The two planes are {angle:.1f}° apart (less than {min:g}°): their intersection "
                                   "is undefined. Click another great circle.").format(angle=angle,
                                                                                    min=INTERSECT_MIN_ANGLE))
            return
        line = plane_intersection(first[1], pick[1])
        self._isect = [first, pick]
        item = self.ctl.current_item
        target = item if (item is not None and item.source.get("digitized") and item.kind == "lines") else None
        it = self.ctl.digitize(target, line, "lines")
        self.ctl.set_current(it, None)
        t, p = (float(c) for c in vector_to_line(line))
        self.ctl.status.emit(_("Intersection of {a} and {b}: line {t:05.1f}/{p:04.1f} (planes {angle:.1f}° apart); "
                               "added to {name} (right-click: remove the last)").format(
            a=first[0], b=pick[0], t=t, p=p, angle=angle, name=it.name))

    def _draw_intersection(self):
        """Highlight the picked great circles and their intersection."""
        ax = self.renderer.ax
        poles = np.array([pole for _label, pole in self._isect])
        X, Y = project_polylines(great_circle_points(poles), self.view, axial=False)
        self._overlay += ax.plot(X, Y, color="#e6550d", lw=2.2, zorder=900)
        if len(poles) == 2:
            Xa, Ya = self.view.project_axes(plane_intersection(poles[0], poles[1])[None])
            self._overlay += ax.plot(Xa, Ya, ls="none", marker="o", ms=7, mfc="#e6550d", mec="black", zorder=901)

    def _undo_digitize(self):
        if not self.ctl.undo_digitize(self.ctl.current_item):
            self.ctl.status.emit(_("Right-click removes the last measurement of the selected digitized dataset"))

    def _report_digitized(self, it):
        self.ctl.set_current(it, None)
        d = it.data
        last = f"{d.dipdir[-1]:05.1f}/{d.dip[-1]:04.1f}" if d.kind == "planes" else f"{d.trend[-1]:05.1f}/{d.plunge[-1]:04.1f}"
        self.ctl.status.emit(_("{name}: {n} measurements, last {last} (right-click: remove the last)").format(
            name=it.name, n=len(d), last=last))

    def _event_xy(self, event):
        """Plot coordinates of a mouse event, also outside the axes (from the
        pixel position), or None."""
        if event.inaxes is self.renderer.ax and event.xdata is not None:
            return float(event.xdata), float(event.ydata)
        if getattr(event, "x", None) is None or self.renderer.ax is None:
            return None
        x, y = self.renderer.ax.transData.inverted().transform((event.x, event.y))
        return float(x), float(y)

    def _corner(self, x, y):
        """Plot coordinates -> (trend, plunge) without folding to the lower
        hemisphere: outside the primitive the plunge is negative (wrapped
        window). Points past the image of plunge -89 (the equal-area net ends
        at radius sqrt 2) are pulled back onto it, keeping their trend."""
        from ..core.sets import vector_to_trend_plunge
        a = np.radians(179.0)  # 89 deg past the primitive
        r_max = float(self.view.proj.forward(np.array([np.sin(a), 0.0, -np.cos(a)]))[0])
        r = float(np.hypot(x, y))
        if r > r_max:
            x, y = x * r_max / r, y * r_max / r
        X, Y = (-x, -y) if self.view.hemisphere == "upper" else (x, y)
        d = self.view.proj.inverse(X, Y)
        t, p = vector_to_trend_plunge(self.view.from_display(d))
        return float(t), float(max(-89.0, p))

    def _swept_corner(self, x, y):
        """Second corner of the set window being dragged and whether its trend
        range is the longer arc: the trend swept during the drag decides, so
        dragging more than half-way round the net makes a window wider than
        180° (all the way round: the whole ring)."""
        t2, p2 = self._corner(x, y)
        t1, last, swept = self._sweep
        swept += (t2 - last + 180.0) % 360.0 - 180.0
        self._sweep = [t1, t2, swept]
        if abs(swept) >= 360.0:
            return (t1, p2), True
        return (t2, p2), abs(swept) > 180.0

    def _set_target(self):
        item = self.ctl.current_item
        if item is None or item.selection_vectors() is None:
            QMessageBox.information(self, _("Set window"),
                                    _("Choose a dataset of planes, lines, faults or small circles in Layers first."))
            return None
        return item

    def _preview_set(self, event):
        from ..core.sets import SetWindow, window_outline
        xy = self._event_xy(event)
        if xy is None:
            return
        self._clear_overlay()
        t1, p1 = self._press
        (t2, p2), long_arc = self._swept_corner(*xy)
        w = SetWindow("preview", t1, p1, t2, p2, long_arc)
        X, Y = project_polylines(window_outline(w)[None], self.view, axial=True)
        self._overlay += self.renderer.ax.plot(X, Y, color="#e6550d", lw=1.5, zorder=900)
        self.ctl.status.emit(_("Set window {t1:05.1f}/{p1:04.1f} to {t2:05.1f}/{p2:04.1f}").format(
            t1=t1, p1=p1, t2=t2, p2=p2) + (_("  (wrapped)") if min(p1, p2) < 0 else "")
            + (_("  (trend range {width:.0f}°)").format(width=w.trend_range[1]) if long_arc else ""))
        self.canvas.draw_idle()

    def _finish_set(self, c1, c2, long_arc=False):
        item = self._set_target()
        if item is None:
            return
        if abs(c1[0] - c2[0]) < 0.5 and abs(c1[1] - c2[1]) < 0.5 and not long_arc:
            return  # a click, not a drag
        cur = self.ctl.current_layer
        join = cur if (cur is not None and cur.kind == "set_window" and cur in item.layers and
                       QGuiApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier) else None
        self.ctl.add_set_window(item, (*c1, *c2, long_arc), same_set_as=join)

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
            self.ctl.status.emit(_("Cone half-angle {alpha:.1f}°").format(alpha=alpha))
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
        msg = _("Angle {angle:.1f}°  |  plane containing both: {dd:05.1f}/{dip:04.1f}  (pole {t:05.1f}/{p:04.1f})"
                ).format(angle=ang, dd=(float(t) + 180) % 360, dip=90 - float(p), t=float(t), p=float(p))
        # short text in the corner outside the net; the full line goes to the
        # status bar (S32: a long line at the top was written over the "N")
        short = _("Angle {angle:.1f}°\nplane {dd:05.1f}/{dip:04.1f}\npole {t:05.1f}/{p:04.1f}").format(
            angle=ang, dd=(float(t) + 180) % 360, dip=90 - float(p), t=float(t), p=float(p))
        txt = ax.text(-1.07, 1.07, short, fontsize=8, color="#a63603", zorder=902, va="top", ha="left",
                      bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))
        self._overlay += art + [txt]
        self.ctl.status.emit(msg)

    # ------------------------------------------------------------ view
    def reset_rotation(self):
        self.ctl.project.view.rotation = np.eye(3).tolist()
        self.ctl.notify()

    def center_on(self):
        text, ok = QInputDialog.getText(self, _("Centre view"), _("Line to place at the centre (trend/plunge):"),
                                         text="0/90")
        if not ok:
            return
        try:
            t, p = (float(x) for x in text.replace(",", "/").replace(" ", "/").split("/") if x)
            v = View(self.ctl.project.view.projection, self.ctl.project.view.hemisphere).centered_on(t, p)
        except ValueError as exc:
            QMessageBox.warning(self, _("Centre view"), _("Invalid attitude: {error}").format(error=exc))
            return
        self.ctl.project.view.rotation = v.rotation.tolist()
        self.ctl.notify()


# ====================================================================== rose / fabric
class RosePanel(_PlotPanel):
    def __init__(self, controller, parent=None):
        super().__init__(controller, parent)
        self.renderer = RoseRenderer(self.canvas.figure)
        self.toolbar.add_tool("export", _("Export…"), _(EXPORT_TIP), lambda: export_figure(self, self.canvas.figure))

    def redraw(self):
        self._dirty = False
        self.renderer.draw(self.ctl.project)
        self.canvas.draw_idle()


class FabricPanel(_PlotPanel):
    def __init__(self, controller, parent=None):
        super().__init__(controller, parent)
        self.renderer = FabricRenderer(self.canvas.figure)
        self.toolbar.add_tool("export", _("Export…"), _(EXPORT_TIP), lambda: export_figure(self, self.canvas.figure))

    def redraw(self):
        self._dirty = False
        self.renderer.draw(self.ctl.project)
        self.canvas.draw_idle()


class View3DPanel(_PlotPanel):
    """Rotatable 3-D view (drag with the left mouse button; right button or
    wheel to zoom). Settings are in the panel on the right."""

    VIEWS = {N_("Top"): (90.0, -90.0, "view_top", N_("Camera: from above")),
             N_("Oblique"): (28.0, -60.0, "view_oblique", N_("Camera: oblique view")),
             N_("From S"): (0.0, -90.0, "view_south", N_("Camera: horizontal view from the south")),
             N_("From E"): (0.0, 0.0, "view_east", N_("Camera: horizontal view from the east"))}

    def __init__(self, controller, parent=None):
        super().__init__(controller, parent)
        from .properties import build_form

        self._build_form = build_form
        self.renderer = Sphere3DRenderer(self.canvas.figure)
        for name, (elev, azim, icon_name, tip) in self.VIEWS.items():
            self.toolbar.add_tool(icon_name, _(name), _(tip), lambda e=elev, a=azim: self.set_camera(e, a))
        self.toolbar.addSeparator()
        self.toolbar.add_tool("export", _("Export…"), _(EXPORT_TIP), lambda: export_figure(self, self.canvas.figure))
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
        info = QLabel(_("<b>3-D view</b><br><small>Shows the datasets and layers checked in Layers. "
                        "Drag to rotate; mouse wheel to zoom; the camera buttons reset the zoom.</small>"))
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
            self.method_combo.addItem(_(label), key)
        self.method_combo.setToolTip(_("Inversion method of the selected layer (same as in Properties)"))
        self.method_combo.currentIndexChanged.connect(self._method_chosen)
        self.toolbar.addWidget(QLabel(" " + _("Dataset / layer:") + " "))
        self.toolbar.addWidget(self.combo)
        self.toolbar.addWidget(QLabel("  " + _("Method:") + " "))
        self.toolbar.addWidget(self.method_combo)
        self.toolbar.addSeparator()
        self.toolbar.add_tool("export", _("Export…"), _(EXPORT_TIP), lambda: export_figure(self, self.canvas.figure))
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
                    mc.addItem(_(label), key)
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
            kind = _("right dihedra") if lyr.kind == "dihedra" else _("inversion")
            self.combo.addItem(f"{item.name} — {kind}: {_(self._methods_for(lyr)[lyr.style.method])}", i)
        self._targets = targets
        # selected layer > first inversion of the selected dataset > previous choice
        # identity, not ==: layers are dataclasses and equal-looking layers of
        # different datasets compare equal
        by_layer = [i for i, (_it, lyr) in enumerate(targets) if lyr is self.ctl.current_layer]
        by_item = [i for i, (it, _lyr) in enumerate(targets) if it is self.ctl.current_item]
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
        bar = IconToolbar()
        bar.add_tool("copy", _("Copy"), _("Copy the report as text"),
                     lambda: QApplication.clipboard().setText(self.browser.toPlainText()))
        bar.add_tool("save", _("Save HTML…"), _("Save the report as an HTML file"), self.save_html)
        bar.addSeparator()
        self.only_current = QCheckBox(_("Only the dataset selected in Layers"))
        self.only_current.toggled.connect(lambda _v: self.refresh())
        self.ctl.current_changed.connect(self._on_changed)
        bar.addWidget(self.only_current)
        self.toolbar = bar
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 4, 4)
        lay.addWidget(bar)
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
            self.browser.setHtml("<p>" + (_("No dataset is selected in the Layers panel.")
                                          if self.only_current.isChecked()
                                          else _("No dataset is checked in the Layers panel.")) + "</p>")
            return
        self.browser.setHtml(project_report(self.ctl.project, items))

    def save_html(self):
        path, _filter = QFileDialog.getSaveFileName(self, _("Save report"), "", "HTML (*.html)")
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write("<html><meta charset='utf-8'><body>" + project_report(self.ctl.project, self.items())
                        + "</body></html>")
