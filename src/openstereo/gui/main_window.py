"""Main window: layer tree and property docks on the left, plots in tabs."""
from __future__ import annotations

import csv
import sqlite3
import sys
from dataclasses import replace
from importlib import resources
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QAction, QActionGroup, QKeySequence
from PySide6.QtWidgets import (
    QDockWidget,
    QFileDialog,
    QInputDialog,
    QLabel,
    QApplication,
    QMainWindow,
    QMessageBox,
    QTabWidget,
)

from .. import __version__
from ..core.io import read_table
from ..core.transforms import intersections, merge_datasets, rotate_dataset
from ..project import (GRID_DETAIL, INTERSECTION_MAX_PAIRS, INTERSECTION_MIN_ANGLE, Layer, PaleostressStyle,
                       RoseStyle)
from .controller import ProjectController
from .dialogs import ImportDialog, IntersectionDialog, MergeDialog, PasteDialog, RotateDialog, default_name
from .layer_tree import LayerTree
from .. import registry as R
from .plot_widgets import FabricPanel, PaleostressPanel, ReportPanel, RosePanel, StereonetPanel, View3DPanel
from .properties import PropertyPanel, ViewPanel
from .theme import THEMES, apply_theme

from .desktop import ORIGINAL_ENV as _ORIGINAL_CURSOR_ENV

BASE_FILTERS = ["Text data (*.txt *.csv *.tsv *.dat *.prn)", "Lineaments (*.shp *.gpkg)"]


def data_filter() -> str:
    """File-dialog filter of File > Open data (base formats and plugin readers)."""
    return ";;".join(BASE_FILTERS + [r.filter for r in R.FILE_READERS if r.filter] + ["All files (*)"])
PROJECT_FILTER = "OpenStereo project (*.osproj)"


def QProcessEnvironment_without_cursor():
    from PySide6.QtCore import QProcessEnvironment

    env = QProcessEnvironment.systemEnvironment()
    for k in ("XCURSOR_SIZE", "XCURSOR_THEME"):
        if k in _ORIGINAL_CURSOR_ENV and _ORIGINAL_CURSOR_ENV[k] is not None:
            env.insert(k, _ORIGINAL_CURSOR_ENV[k])
        else:
            env.remove(k)
    return env


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"OpenStereo {__version__}")
        self.resize(1280, 820)
        self.settings = QSettings("OpenStereo", "OpenStereo")
        self.raise_plugin_errors = False  # True in tests: plugin errors propagate instead of a message box
        self.ctl = ProjectController(self)
        self.ctl.status.connect(lambda m: self.statusBar().showMessage(m, 15000))
        self.ctl.error.connect(lambda m: QMessageBox.warning(self, "OpenStereo", m))
        self.ctl.structure_changed.connect(self._update_title)

        # central tabs: the base plots and those of the plugins, sorted by order
        from ..plugin_loader import load_plugins
        self.plugins = load_plugins(disabled=self.disabled_plugins())
        self.tabs = QTabWidget()
        self.stereo = StereonetPanel(self.ctl)
        self.rose = RosePanel(self.ctl)
        self.fabric = FabricPanel(self.ctl)
        self.view3d = View3DPanel(self.ctl)
        self.paleo = PaleostressPanel(self.ctl)
        self.report = ReportPanel(self.ctl)
        tabs = [(10, "stereonet", "Stereonet", self.stereo), (20, "rose", "Rose diagram", self.rose),
                (30, "fabric", "Fabric diagrams", self.fabric), (40, "3d", "3D", self.view3d),
                (50, "paleostress", "Paleostress", self.paleo), (1000, "statistics", "Statistics", self.report)]
        for pt in R.PANELS.values():
            tabs.append((pt.order, pt.key, pt.title, pt.factory(self.ctl)))
        self.panels = {}
        for _o, key, title, w in sorted(tabs, key=lambda t: t[0]):
            self.tabs.addTab(w, title)
            self.panels[key] = w
        self.setCentralWidget(self.tabs)

        # docks
        self.tree = LayerTree(self.ctl)
        self.tree.request_action.connect(self._tree_action)
        d1 = QDockWidget("Layers", self)
        d1.setObjectName("layers")
        d1.setWidget(self.tree.with_toolbar(open_data=self.open_data_dialog))
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, d1)
        d2 = QDockWidget("Properties", self)
        d2.setObjectName("properties")
        d2.setWidget(PropertyPanel(self.ctl))
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, d2)
        d3 = QDockWidget("Projection", self)
        d3.setObjectName("view")
        d3.setWidget(ViewPanel(self.ctl))
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, d3)
        self.tabifyDockWidget(d2, d3)
        d2.raise_()
        self.resizeDocks([d1, d2], [330, 330], Qt.Orientation.Horizontal)
        self.resizeDocks([d1, d2], [300, 420], Qt.Orientation.Vertical)
        self._docks = (d1, d2, d3)

        self._build_menus()
        failed = [i.name for i in self.plugins if i.status == "error"]
        if failed:
            self.ctl.status.emit(f"Plugins that could not be loaded: {', '.join(failed)} (see Help → Plugins)")
        self.statusBar().addPermanentWidget(QLabel("x = E, y = N, z = up · attitudes as dip direction/dip, trend/plunge"))
        self.statusBar().showMessage("Open data with File → Open data… (Ctrl+O), or try Help → Sample data.")
        theme = self.settings.value("theme", "system")
        if theme in THEMES and theme != "system":
            apply_theme(QApplication.instance(), theme)
        geo = self.settings.value("geometry")
        if geo is not None:
            self.restoreGeometry(geo)

    # ------------------------------------------------------------------ menus
    def _build_menus(self):
        mb = self.menuBar()
        m = mb.addMenu("&File")
        self._act(m, "&Open data…", self.open_data_dialog, QKeySequence.StandardKey.Open)
        self._act(m, "&Paste data…", self.paste_data, "Ctrl+Shift+V")
        self._act(m, "Import &lineaments (Shapefile, GeoPackage)…", self.import_lineaments)
        self._plugin_actions(m, "File")
        m.addSeparator()
        self._act(m, "&New dataset (type attitudes)…", self.new_dataset_dialog, "Ctrl+Shift+N")
        m.addSeparator()
        self._act(m, "&New project", self.new_project, QKeySequence.StandardKey.New)
        self._act(m, "Open p&roject…", self.open_project_dialog, "Ctrl+Shift+O")
        self._act(m, "&Save project", self.save_project, QKeySequence.StandardKey.Save)
        self._act(m, "Save project &as…", lambda: self.save_project(ask=True), QKeySequence.StandardKey.SaveAs)
        m.addSeparator()
        self._act(m, "&Export current plot…", self.export_current, "Ctrl+E")
        m.addSeparator()
        self._act(m, "&Quit", self.close, QKeySequence.StandardKey.Quit)

        m = mb.addMenu("&Data")
        self._act(m, "Subset from selection", lambda: self.ctl.subset_from_selection(True), "Ctrl+D")
        self._act(m, "Subset from unselected", lambda: self.ctl.subset_from_selection(False))
        self._act(m, "Invert selection", self.ctl.invert_selection, "Ctrl+I")
        self._act(m, "Clear selection", self.ctl.clear_selection, "Esc")
        m.addSeparator()
        self._act(m, "Rotate dataset…", lambda: self._tree_action("rotate"))
        self._act(m, "Merge datasets…", self.merge)
        self._act(m, "Intersections…", self.intersections)
        self._act(m, "Export data…", lambda: self._tree_action("export_data"))
        self._act(m, "Remove dataset", lambda: self._tree_action("remove"), QKeySequence.StandardKey.Delete)
        self._plugin_actions(m, "Data", separator=True)

        m = mb.addMenu("&Analysis")
        self._act(m, "Paleostress (show fault layers)…", self.paleostress)
        self._plugin_actions(m, "Analysis", separator=True)

        m = mb.addMenu("&View")
        for d in self._docks:
            m.addAction(d.toggleViewAction())
        m.addSeparator()
        self._act(m, "Reset rotation", self.stereo.reset_rotation, "Ctrl+0")
        self._plugin_actions(m, "View", separator=True)
        m.addSeparator()
        tm = m.addMenu("Interface theme")
        group = QActionGroup(self)
        current = self.settings.value("theme", "system")
        for key, label in THEMES.items():
            a = QAction(label, self, checkable=True)
            a.setChecked(key == current)
            a.triggered.connect(lambda _c=False, k=key: self.set_theme(k))
            group.addAction(a)
            tm.addAction(a)
        if sys.platform.startswith("linux"):
            from .desktop import CURSOR_SIZES
            cm = m.addMenu("Mouse cursor size")
            cgroup = QActionGroup(self)
            cur_size = int(self.settings.value("cursor_size", 0))
            for size in CURSOR_SIZES:
                a = QAction("Automatic (from desktop settings)" if size == 0 else f"{size} px", self, checkable=True)
                a.setChecked(size == cur_size)
                a.triggered.connect(lambda _c=False, v=size: self.set_cursor_size(v))
                cgroup.addAction(a)
                cm.addAction(a)

        m = mb.addMenu("&Help")
        sm = m.addMenu("Sample data")
        for f in self._sample_files(self._sample_dir()):
            sm.addAction(f.name, lambda p=f: self.open_data(p))
        for sf in R.SAMPLE_FOLDERS:
            sub = sm.addMenu(sf.title)
            for f in self._sample_files(sf.path):
                sub.addAction(f.name, lambda p=f: self.open_data(p))
        self._act(m, "Plugins…", self.plugins_dialog)
        self._act(m, "About OpenStereo", self.about)

    def _plugin_actions(self, menu, name: str, separator: bool = False):
        acts = sorted((a for a in R.MENU_ACTIONS if a.menu == name), key=lambda a: a.order)
        if acts and separator:
            menu.addSeparator()
        for a in acts:
            self._act(menu, a.text, lambda _c=False, cb=a.callback: self._run_plugin(cb, self), a.shortcut)

    def _run_plugin(self, callback, *args):
        """Call a plugin; an unexpected error is shown with its traceback (and
        re-raised under tests) instead of passing unnoticed."""
        try:
            return callback(*args)
        except Exception:  # noqa: BLE001 - errors of plugin code are reported to the user
            if self.raise_plugin_errors:
                raise
            import traceback
            QMessageBox.critical(self, "Plugin error", f"A plugin failed:\n\n{traceback.format_exc()}")
            return None

    @staticmethod
    def _sample_files(folder: Path) -> list:
        return sorted(p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in
                      (".txt", ".ndk", ".csv", ".s")) if Path(folder).is_dir() else []

    def show_panel(self, key: str) -> None:
        """Bring a plot tab to the front ("stereonet", "rose", ... or a plugin panel key)."""
        self.tabs.setCurrentWidget(self.panels[key])

    def disabled_plugins(self) -> list:
        v = self.settings.value("plugins/disabled", [])
        return [v] if isinstance(v, str) else list(v or [])

    def plugins_dialog(self):
        from .plugins_dialog import PluginsDialog
        PluginsDialog(self).exec()

    def _act(self, menu, text, slot, shortcut=None):
        a = QAction(text, self)
        if shortcut is not None:
            a.setShortcut(shortcut)
        a.triggered.connect(slot)
        menu.addAction(a)
        return a

    @staticmethod
    def _sample_dir() -> Path:
        return Path(str(resources.files("openstereo") / "resources" / "sample_data"))

    # ------------------------------------------------------------------ data
    def open_data_dialog(self):
        start = self.settings.value("last_dir", str(Path.home()))
        paths, _ = QFileDialog.getOpenFileNames(self, "Open data", start, data_filter())
        for p in paths:
            self.settings.setValue("last_dir", str(Path(p).parent))
            self.open_data(p)

    def open_data(self, path, kind: str | None = None):
        path = Path(path)
        if path.suffix.lower() == ".osproj":
            self.open_project(path)
            return
        if path.suffix.lower() in (".shp", ".gpkg"):
            self.import_lineaments(str(path))
            return
        head = ""
        try:
            with open(path, encoding="utf-8", errors="replace") as fh:
                head = fh.read(4000)
        except OSError:
            pass  # read_table below reports the problem
        for reader in R.FILE_READERS:  # formats of plugins
            if reader.sniff(path, head):
                self._run_plugin(reader.open, self, path)
                return
        try:
            table = read_table(path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Open data", str(exc))
            return
        for h in R.TABLE_HANDLERS:
            if h.sniff(table):
                self._run_plugin(h.open, self, table, default_name(path), str(path))
                return
        dlg = ImportDialog(table, default_name(path), self)
        if dlg.exec():
            self.ctl.add_item(dlg.name.text(), dlg.result_data,
                              {"path": str(path), "import": dlg.spec.to_dict()})
            panel = R.dataset_type(dlg.result_data).show_panel
            if panel is not None:
                self.show_panel(panel)

    def paste_data(self):
        dlg = PasteDialog(self)
        if not dlg.exec():
            return
        imp = ImportDialog(dlg.table, "pasted", self)
        if imp.exec():
            self.ctl.add_item(imp.name.text(), imp.result_data, {"import": imp.spec.to_dict()})

    def _tree_action(self, action: str):
        item = self.ctl.current_item
        if item is None:
            QMessageBox.information(self, "OpenStereo", "Select a dataset in the Layers panel first.")
            return
        if action in ("properties", "show_properties"):
            d2 = self._docks[1]
            d2.show()
            d2.raise_()
            if self.ctl.current_layer is not None:
                d2.widget().reveal(self.ctl.current_layer)
            return
        if action == "remove":
            if QMessageBox.question(self, "Remove", f"Remove '{item.name}' from the project?") == QMessageBox.StandardButton.Yes:
                self.ctl.remove_item(item)
        elif action == "rename":
            name, ok = QInputDialog.getText(self, "Rename", "Name:", text=item.name)
            if ok and name:
                self.ctl.rename(item, name)
        elif action == "rotate":
            dlg = RotateDialog(item.name, self)
            if dlg.exec():
                t, p, a = dlg.values()
                try:
                    data = rotate_dataset(item.data, t, p, a)
                except ValueError as exc:
                    QMessageBox.warning(self, "Rotate", str(exc))
                    return
                src = dict(item.source)
                src["operation"] = f"rotation of '{item.name}' about {t:g}/{p:g} by {a:g}°"
                self.ctl.add_item(f"{item.name} [rotated]", data, src)
        elif action == "add_paleostress":
            if item.kind != "faults":
                QMessageBox.information(self, "Paleostress", "Paleostress inversion needs a fault dataset.")
                return
            used = {lyr.style.method for lyr in item.layers if lyr.kind == "paleostress"}
            from ..core.paleostress import METHODS
            method = next((m for m in METHODS if m not in used), "angelier")
            self.ctl.add_layer(item, Layer("paleostress", PaleostressStyle(method=method), True))
            self.show_panel("stereonet")
        elif action == "intersections":
            self.intersections()
        elif action == "split_cd":
            self.split_by_cd(item)
        elif action.startswith("plugin:"):
            a = R.CONTEXT_ACTIONS[action[len("plugin:"):]]
            self._run_plugin(a.callback, self, item, self.ctl.current_layer)
        elif action == "declination":
            self.correct_declination(item)
        elif action == "add_set":
            self.ctl.add_set_window(item)
            self.show_panel("stereonet")
        elif action == "sets_to_datasets":
            try:
                made = self.ctl.sets_to_datasets(item)
            except ValueError as exc:
                QMessageBox.information(self, "Sets", str(exc))
            else:
                self.statusBar().showMessage(f"{len(made)} datasets created from the sets of {item.name}", 8000)
        elif action == "add_rose":
            self.add_half_rose(item)
        elif action == "export_data":
            self.export_data(item)

    def add_half_rose(self, item):
        """Second rose layer for the same data, drawn as the lower half.
        With azimuth/length data the new half is weighted by length, so the
        same data can be shown by count (upper) and by length (lower)."""
        roses = [lyr for lyr in item.layers if lyr.kind == "rose"]
        style = replace(roses[0].style) if roses else RoseStyle()
        if roses and roses[0].style.half == "full":
            roses[0].style.half = "upper"
        style.half = "lower" if not roses or roses[0].style.half != "lower" else "upper"
        if item.kind == "azimuths" and item.data.has_length:
            other = roses[0].style.weight if roses else "count"
            style.weight = "length" if other == "count" else "count"
            style.facecolor = "#fdae6b" if style.weight == "length" else style.facecolor
            style.edgecolor = "#a63603" if style.weight == "length" else style.edgecolor
        layer = Layer("rose", style, True)
        self.ctl.add_layer(item, layer)
        self.show_panel("rose")

    def export_data(self, item):
        path, _ = QFileDialog.getSaveFileName(self, "Export data", f"{item.name}.csv", "CSV (*.csv)")
        if not path:
            return
        d = item.data
        if d.kind == "planes":
            header, data = ["dipdir", "dip"], [d.dipdir, d.dip]
        elif d.kind == "lines":
            header, data = ["trend", "plunge"], [d.trend, d.plunge]
        elif d.kind == "azimuths":
            header, data = (["azimuth", "length"], [d.azimuth, d.length]) if d.has_length else (["azimuth"], [d.azimuth])
        elif d.kind == "small_circles":
            header, data = ["trend", "plunge", "alpha"], [d.trend, d.plunge, d.alpha]
        elif d.kind == "faults":
            header, data = ["dipdir", "dip", "trend", "plunge", "sense"], [d.dipdir, d.dip, d.trend, d.plunge,
                                                                          np.array(d.sense)]
        else:
            t = R.dataset_type(d)
            if t.export_columns is None:
                QMessageBox.information(self, "Export data", f"{t.label} cannot be exported as a table.")
                return
            header, data = t.export_columns(d)
            fmt = t.export_float_format
        if d.kind in ("planes", "lines", "azimuths", "small_circles", "faults"):
            fmt = ".2f"
        tw = item.terzaghi_weights() if d.kind in ("planes", "faults") else None
        if tw is not None:  # as Dips' "Save processed file" with the Terzaghi option on
            header, data = header + ["terzaghi_weight"], data + [tw]
        sets = item.set_membership()
        if sets:  # set column(s), as the Set column of Dips
            if item.set_overlap == "all":
                for name, mask in sets.items():
                    header = header + [f"set:{name}"]
                    data = data + [np.where(mask, 1, 0)]
            else:
                col = np.full(len(d), "", dtype=object)
                for name, mask in sets.items():
                    col[mask] = name
                header, data = header + ["set"], data + [col]
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            for row in zip(*data):
                # tensor elements and shape parameters need more digits than attitudes
                w.writerow([format(x, fmt) if isinstance(x, (float, np.floating)) else x for x in row])
        self.statusBar().showMessage(f"Exported {len(d)} rows to {path}", 8000)

    def merge(self):
        dlg = MergeDialog(self.ctl.project.items, self)
        if not dlg.exec():
            return
        items = dlg.selected()
        if len(items) < 2:
            return
        try:
            data = merge_datasets([it.data for it in items])
        except ValueError as exc:
            QMessageBox.warning(self, "Merge", str(exc))
            return
        self.ctl.add_item(dlg.name.text(), data, {"operation": "merge of " + ", ".join(it.name for it in items)})

    def intersections(self):
        dlg = IntersectionDialog(self.ctl.project.items, self.ctl.current_item, INTERSECTION_MIN_ANGLE, self)
        if not dlg.items:
            QMessageBox.information(self, "Intersections", "Open a dataset of planes, faults or lines first.")
            return
        if not dlg.exec():
            return
        a, b, min_angle, name = dlg.values()
        try:
            res = intersections(a.data, None if b is None else b.data,
                                min_angle=min_angle, max_pairs=INTERSECTION_MAX_PAIRS)
        except ValueError as exc:
            QMessageBox.warning(self, "Intersections", str(exc))
            return
        what = f"all pairs within '{a.name}'" if b is None else f"'{a.name}' × '{b.name}'"
        op = (f"intersections of {what}: {len(res.data)} of {res.n_pairs} pairs "
              f"({res.n_skipped} within {min_angle:g}° of parallel skipped)")
        self.ctl.add_item(name or "intersections", res.data, {"operation": op})
        self.statusBar().showMessage(op, 10000)

    def correct_declination(self, item):
        """New dataset with azimuths converted from magnetic to true north
        (the original stays as it is, like Rotate)."""
        import copy
        from PySide6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout
        from ..core.transforms import DECLINATION_CONVENTIONS, correct_declination, declination_to_east
        dlg = QDialog(self)
        dlg.setWindowTitle("Correct magnetic declination")
        form = QFormLayout(dlg)
        val = QDoubleSpinBox()
        val.setRange(-90.0, 90.0)
        val.setDecimals(2)
        val.setSuffix(" °")
        conv = QComboBox()
        for k, lab in DECLINATION_CONVENTIONS.items():
            conv.addItem(lab, k)
        form.addRow("Declination", val)
        form.addRow("Sign convention", conv)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        if not dlg.exec():
            return
        east = declination_to_east(val.value(), conv.currentData())
        try:
            data = correct_declination(item.data, east)
        except ValueError as exc:
            QMessageBox.warning(self, "Declination", str(exc))
            return
        src = dict(item.source)
        src["operation"] = (f"declination correction of '{item.name}': {val.value():g}° "
                            f"({conv.currentData()} positive) = {east:+g}° east, true = magnetic {east:+g}°")
        new = self.ctl.add_item(f"{item.name} [true north]", data, src)
        new.layers = copy.deepcopy(item.layers)
        new.set_overlap = item.set_overlap
        new.traverse = copy.deepcopy(item.traverse)
        new.traverse.trend = (new.traverse.trend + east) % 360.0  # traverses were measured with the same compass
        new.traverse.dipdir = (new.traverse.dipdir + east) % 360.0
        for lyr in new.layers:  # set windows follow the data, so the sets stay the same
            if lyr.kind == "set_window":
                lyr.style.trend1 = (lyr.style.trend1 + east) % 360.0
                lyr.style.trend2 = (lyr.style.trend2 + east) % 360.0
        self.ctl.notify_structure()

    # ------------------------------------------------------------------ paleomagnetism
    def ask_numbers(self, title: str, fields: list, settings: list | None = None) -> list | None:
        """Small form of numbers [(label, min, max, value, decimals)]; ``settings``
        (a list of values) answers it without showing the dialog (scripts, tests)."""
        if settings is not None:
            return [float(x) for x in settings]
        from PySide6.QtWidgets import QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout
        dlg = QDialog(self)
        dlg.setWindowTitle(title)
        form = QFormLayout(dlg)
        boxes = []
        for label, lo, hi, val, dec in fields:
            b = QDoubleSpinBox()
            b.setRange(lo, hi)
            b.setDecimals(dec)
            b.setValue(val)
            form.addRow(label, b)
            boxes.append(b)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        return [b.value() for b in boxes] if dlg.exec() else None

    def import_lineaments(self, path: str | None = None, settings: dict | None = None):
        """Line features of a shapefile or GeoPackage -> azimuths with lengths."""
        from PySide6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel
        from ..core.datasets import AzimuthSet
        from ..core.vector_io import geopackage_layers, line_azimuths, read_geopackage_lines, read_shapefile_lines
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, "Import lineaments", "",
                                                  "Lines (*.shp *.gpkg);;All files (*)")
            if not path:
                return None
        path = Path(path)
        gpkg = path.suffix.lower() == ".gpkg"
        try:
            layers = [t for t, _, _ in geopackage_layers(path)] if gpkg else [path.stem]
        except sqlite3.Error as exc:
            QMessageBox.warning(self, "Import lineaments", f"{path.name}: {exc}")
            return None
        if settings is None:
            dlg = QDialog(self)
            dlg.setWindowTitle("Import lineaments")
            form = QFormLayout(dlg)
            layer = QComboBox()
            layer.addItems(layers)
            form.addRow("Layer", layer)
            mode = QComboBox()
            mode.addItem("one azimuth per line (first to last vertex), length along the line", "feature")
            mode.addItem("one azimuth per segment (vertex pair), segment length", "segment")
            form.addRow("Azimuths", mode)
            north = QComboBox()
            north.addItem("true north (geodesic, or grid + meridian convergence for UTM / TM)", True)
            north.addItem("grid north of the projection", False)
            form.addRow("Reference", north)
            form.addRow(QLabel("Geographic coordinates always give true (geodesic) azimuths."))
            bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
            bb.accepted.connect(dlg.accept)
            bb.rejected.connect(dlg.reject)
            form.addRow(bb)
            if not dlg.exec():
                return None
            settings = {"layer": layer.currentText(), "mode": mode.currentData(), "true_north": north.currentData()}

        def read(assume):
            if gpkg:
                return read_geopackage_lines(path, settings["layer"], assume_projected=assume)
            return read_shapefile_lines(path, assume_projected=assume)

        try:
            try:
                feats, crs = read(False)
            except ValueError as exc:
                if "no coordinate system" not in str(exc):
                    raise
                ans = QMessageBox.question(self, "Import lineaments",
                                           f"{exc}.\n\nTreat the coordinates as a projected plane and use grid "
                                           "azimuths (lengths in the file's units)?")
                if ans != QMessageBox.StandardButton.Yes:
                    return None
                feats, crs = read(True)
                settings = dict(settings, true_north=False)
            true_north = settings["true_north"] and not crs.geographic and crs.tm is not None
            if settings["true_north"] and not crs.geographic and crs.tm is None:
                QMessageBox.information(self, "Import lineaments",
                                        f"{crs.name} is not a Transverse Mercator projection: azimuths are "
                                        "given from grid north.")
            az, ln, unit, note = line_azimuths(feats, crs, settings["mode"], true_north)
        except (OSError, ValueError, sqlite3.Error) as exc:
            QMessageBox.warning(self, "Import lineaments", f"{path.name}: {exc}")
            return None
        name = path.stem if not gpkg else f"{path.stem} {settings['layer']}"
        src = {"path": str(path), "format": "GeoPackage" if gpkg else "ESRI Shapefile", "layer": settings["layer"],
               "crs": crs.name, "azimuths": note, "mode": settings["mode"], "length_unit": unit,
               "features": len(feats)}
        item = self.ctl.add_item(name, AzimuthSet(az, ln), src)
        self.show_panel("rose")
        self.statusBar().showMessage(f"{len(az)} azimuths from {len(feats)} lines: {note}", 15000)
        return item

    def new_dataset_dialog(self):
        """Type attitudes into a table and create a dataset from them."""
        from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout, QLineEdit,
                                       QPushButton, QTableWidget, QVBoxLayout)
        from ..core.io import parse_table
        from ..importers import IMPORT_TYPES, ImportSpec, build_dataset
        dlg = QDialog(self)
        dlg.setWindowTitle("New dataset")
        dlg.resize(560, 480)
        lay = QVBoxLayout(dlg)
        form = QFormLayout()
        name = QLineEdit("new dataset")
        kind = QComboBox()
        for k, t in IMPORT_TYPES.items():
            kind.addItem(t.label, k)
        form.addRow("Name", name)
        form.addRow("Type", kind)
        lay.addLayout(form)
        table = QTableWidget(8, 2)
        lay.addWidget(table)

        def set_columns():
            fields = IMPORT_TYPES[kind.currentData()].fields
            table.setColumnCount(len(fields))
            table.setHorizontalHeaderLabels(fields)

        kind.currentIndexChanged.connect(lambda _i: set_columns())
        set_columns()
        row_bar = QHBoxLayout()
        add = QPushButton("Add rows")
        add.clicked.connect(lambda: table.setRowCount(table.rowCount() + 8))
        row_bar.addWidget(add)
        row_bar.addStretch(1)
        lay.addLayout(row_bar)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        lay.addWidget(bb)
        result = {}

        def accept():
            rows = []
            for r in range(table.rowCount()):
                cells = [table.item(r, c).text().strip() if table.item(r, c) else "" for c in range(table.columnCount())]
                if not any(cells):
                    continue
                if not all(cells):
                    QMessageBox.warning(dlg, "New dataset", f"row {r + 1} is incomplete")
                    return
                rows.append("\t".join(cells))
            if not rows:
                QMessageBox.warning(dlg, "New dataset", "type at least one measurement")
                return
            try:
                t = parse_table("\n".join(rows), source="typed")
                spec = ImportSpec(kind.currentData(), list(range(table.columnCount())))
                result["data"] = build_dataset(t, spec)
                result["spec"] = spec
            except ValueError as exc:
                QMessageBox.warning(dlg, "New dataset", str(exc))
                return
            dlg.accept()

        bb.accepted.connect(accept)
        bb.rejected.connect(dlg.reject)
        if not dlg.exec():
            return None
        item = self.ctl.add_item(name.text().strip() or "new dataset", result["data"],
                                 {"typed": True, "import": result["spec"].to_dict()})
        return item

    def split_by_cd(self, item):
        """Win-Tensor 'data separation': two new datasets with the faults kept and
        rejected by the counting-deviation test of Delvaux & Sperner (2003)."""
        from PySide6.QtWidgets import QInputDialog
        if item is None or item.kind != "faults":
            QMessageBox.information(self, "Split", "Select a fault dataset.")
            return
        dl = item.layer("dihedra")
        current = dl.style.reject if dl is not None and dl.style.method == "delvaux" else "none"
        options = ["CD > mean + 1 s.d.", "CD > mean + 2 s.d."]
        k_txt, ok = QInputDialog.getItem(self, "Split by counting deviation",
                                         "Reject faults with counting deviation (iterated):", options,
                                         0 if current in ("none", "1") else 1, False)
        if not ok:
            return
        k = 1.0 if k_txt == options[0] else 2.0
        grid = GRID_DETAIL[dl.style.grid] if dl is not None else GRID_DETAIL["medium"]
        try:
            self.ctl.split_by_cd(item, k, grid)
        except ValueError as exc:
            QMessageBox.warning(self, "Split", str(exc))

    def paleostress(self):
        item = self.ctl.current_item
        if item is None or item.kind != "faults":
            QMessageBox.information(self, "Paleostress",
                                    "Select a fault dataset (File → Open data…, type 'Faults').\n\n"
                                    "Available layers: Angelier and slip-linear plots, P/T axes, right dihedra "
                                    "(Angelier & Mechler 1977) and paleostress inversion (Angelier 1990, "
                                    "Mostafa 2005, Michael 1984, Fry 1999, Shan et al. 2004, Spang 1972, "
                                    "Turner 1953 - choose in Properties). Results: Paleostress and Statistics tabs.")
            return
        for k in ("pt_axes", "dihedra", "paleostress"):
            lyr = item.layer(k)
            if lyr is not None:
                lyr.visible = True
        self.ctl.notify_structure()
        self.show_panel("paleostress")

    # ------------------------------------------------------------------ project
    def _confirm_discard(self, action: str = "continuing") -> bool:
        """Offer to save unsaved changes. Returns False if the user cancels."""
        if not self.ctl.modified or not self.ctl.project.items:
            return True
        name = Path(self.ctl.project.path).name if self.ctl.project.path else "this project"
        box = QMessageBox(QMessageBox.Icon.Question, "OpenStereo",
                          f"Do you want to save the changes to {name} before {action}?",
                          QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard
                          | QMessageBox.StandardButton.Cancel, self)
        box.setInformativeText("Your changes will be lost if you don't save them.")
        box.setDefaultButton(QMessageBox.StandardButton.Save)
        r = box.exec()
        if r == QMessageBox.StandardButton.Save:
            self.save_project()
            return not self.ctl.modified  # False if the save dialog was cancelled
        return r == QMessageBox.StandardButton.Discard

    def new_project(self):
        if self._confirm_discard("starting a new project"):
            self.ctl.new_project()

    def open_project_dialog(self):
        if not self._confirm_discard("opening another project"):
            return
        path, _ = QFileDialog.getOpenFileName(self, "Open project", self.settings.value("last_dir", ""), PROJECT_FILTER)
        if path:
            self.open_project(path)

    def open_project(self, path):
        try:
            self.ctl.load_project(path)
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.warning(self, "Open project", f"Could not open {path}:\n{exc}")
        self._update_title()

    def save_project(self, ask=False):
        path = self.ctl.project.path
        if ask or path is None:
            p, _ = QFileDialog.getSaveFileName(self, "Save project", "project.osproj", PROJECT_FILTER)
            if not p:
                return
            path = p if p.endswith(".osproj") else p + ".osproj"
        self.ctl.save_project(path)
        self._update_title()
        self.statusBar().showMessage(f"Project saved: {path}", 8000)

    def export_current(self):
        w = self.tabs.currentWidget()
        if hasattr(w, "canvas"):
            from .plot_widgets import export_figure
            export_figure(self, w.canvas.figure)

    def _update_title(self):
        p = self.ctl.project.path
        self.setWindowTitle(f"OpenStereo {__version__}" + (f" — {Path(p).name}" if p else ""))

    def set_theme(self, mode: str):
        apply_theme(QApplication.instance(), mode)
        self.settings.setValue("theme", mode)

    def set_cursor_size(self, size: int):
        """Qt reads the cursor size only at start-up, so offer a restart."""
        self.settings.setValue("cursor_size", size)
        self.settings.sync()
        label = "automatic" if size == 0 else f"{size} px"
        r = QMessageBox.question(self, "Mouse cursor size",
                                 f"Cursor size set to {label}.\n\nThe new size is used when OpenStereo starts. "
                                 "Restart now?")
        if r == QMessageBox.StandardButton.Yes:
            self.restart()

    def restart(self):
        if not self._confirm_discard("restarting"):
            return
        from PySide6.QtCore import QProcess
        args = (["-I"] if sys.flags.isolated else []) + ["-m", "openstereo"]
        if self.ctl.project.path:
            args.append(str(self.ctl.project.path))
        self.ctl.modified = False
        self.settings.setValue("geometry", self.saveGeometry())
        # the new process must not inherit the size chosen for this one
        env = QProcessEnvironment_without_cursor()
        proc = QProcess()
        proc.setProcessEnvironment(env)
        proc.setProgram(sys.executable)
        proc.setArguments(args)
        proc.startDetached()
        QApplication.instance().quit()

    def about(self):
        QMessageBox.about(self, "About OpenStereo", f"""<h3>OpenStereo {__version__}</h3>
<p>Open-source, multiplatform stereonet analysis for structural geology.</p>
<p>Carlos H. Grohmann, Ginaldo A. C. Campanha (2009–), Arthur D. Endlein (Qt version)<br>
University of São Paulo, Brazil</p>
<p>Released under the GNU General Public License v3 or later.</p>
<p>Coordinates: x = East, y = North, z = Up. Lower hemisphere unless stated.</p>""")

    def closeEvent(self, e):
        if not self._confirm_discard("closing"):
            e.ignore()
            return
        self.settings.setValue("geometry", self.saveGeometry())
        self.ctl.shutdown()
        super().closeEvent(e)
