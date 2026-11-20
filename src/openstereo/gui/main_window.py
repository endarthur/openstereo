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
from ..core.transforms import merge_datasets, rotate_dataset
from ..project import GRID_DETAIL, Layer, PaleostressStyle, RoseStyle, SlopeStyle
from .controller import ProjectController
from .dialogs import ImportDialog, MergeDialog, PasteDialog, RotateDialog, SlopeDialog, default_name
from .layer_tree import LayerTree
from .plot_widgets import (FabricPanel, FocalPanel, PaleomagPanel, PaleostressPanel, ReportPanel, RosePanel,
                           StereonetPanel, View3DPanel)
from .properties import PropertyPanel, ViewPanel
from .theme import THEMES, apply_theme

from .desktop import ORIGINAL_ENV as _ORIGINAL_CURSOR_ENV

DATA_FILTER = ("Text data (*.txt *.csv *.tsv *.dat *.prn);;Focal mechanisms, GCMT NDK (*.ndk);;"
               "Lineaments (*.shp *.gpkg);;Paleomagnetism: MagIC tables, anisotropy .s (*.txt *.s *.magic);;"
               "All files (*)")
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
        self.ctl = ProjectController(self)
        self.ctl.status.connect(lambda m: self.statusBar().showMessage(m, 15000))
        self.ctl.error.connect(lambda m: QMessageBox.warning(self, "OpenStereo", m))
        self.ctl.structure_changed.connect(self._update_title)

        # central tabs
        self.tabs = QTabWidget()
        self.stereo = StereonetPanel(self.ctl)
        self.rose = RosePanel(self.ctl)
        self.fabric = FabricPanel(self.ctl)
        self.view3d = View3DPanel(self.ctl)
        self.paleo = PaleostressPanel(self.ctl)
        self.focal = FocalPanel(self.ctl)
        self.pmag = PaleomagPanel(self.ctl)
        self.report = ReportPanel(self.ctl)
        self.tabs.addTab(self.stereo, "Stereonet")
        self.tabs.addTab(self.rose, "Rose diagram")
        self.tabs.addTab(self.fabric, "Fabric diagrams")
        self.tabs.addTab(self.view3d, "3D")
        self.tabs.addTab(self.paleo, "Paleostress")
        self.tabs.addTab(self.focal, "Focal mechanisms")
        self.tabs.addTab(self.pmag, "Paleomagnetism")
        self.tabs.addTab(self.report, "Statistics")
        self.setCentralWidget(self.tabs)

        # docks
        self.tree = LayerTree(self.ctl)
        self.tree.request_action.connect(self._tree_action)
        d1 = QDockWidget("Layers", self)
        d1.setObjectName("layers")
        d1.setWidget(self.tree.with_toolbar())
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
        self._act(m, "Import &focal mechanisms (GCMT NDK, ISC CSV)…", self.import_ndk)
        self._act(m, "Fit focal mechanism to first-motion &polarities…", self.fit_polarities_dialog)
        self._act(m, "Import &lineaments (Shapefile, GeoPackage)…", self.import_lineaments)
        self._act(m, "Import paleomagnetic &MagIC table (sites, specimens…)…", self.import_magic)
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
        self._act(m, "Export data…", lambda: self._tree_action("export_data"))
        self._act(m, "Remove dataset", lambda: self._tree_action("remove"), QKeySequence.StandardKey.Delete)

        m = mb.addMenu("&Analysis")
        self._act(m, "Kinematic analysis (slope stability)…", lambda: self._tree_action("slope"))
        self._act(m, "Paleostress (show fault layers)…", self.paleostress)

        m = mb.addMenu("&View")
        for d in self._docks:
            m.addAction(d.toggleViewAction())
        m.addSeparator()
        self._act(m, "Reset rotation", self.stereo.reset_rotation, "Ctrl+0")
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
        for f in sorted(p for ext in ("*.txt", "*.ndk", "*.csv", "*.s") for p in self._sample_dir().glob(ext)):
            sm.addAction(f.name, lambda p=f: self.open_data(p))
        self._act(m, "About OpenStereo", self.about)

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
        paths, _ = QFileDialog.getOpenFileNames(self, "Open data", start, DATA_FILTER)
        for p in paths:
            self.settings.setValue("last_dir", str(Path(p).parent))
            self.open_data(p)

    def open_data(self, path, kind: str | None = None):
        path = Path(path)
        if path.suffix.lower() == ".osproj":
            self.open_project(path)
            return
        if path.suffix.lower() == ".ndk":
            self.import_ndk(str(path))
            return
        if path.suffix.lower() in (".shp", ".gpkg"):
            self.import_lineaments(str(path))
            return
        from ..core.pmag_io import looks_like_magic
        if looks_like_magic(path):
            self.import_magic(str(path))
            return
        try:
            from ..core.focal import is_isc_focal
            with open(path, encoding="utf-8", errors="replace") as fh:
                if is_isc_focal(fh.read(4000)):
                    self.import_ndk(str(path))
                    return
        except OSError:
            pass  # read_table below reports the problem
        try:
            table = read_table(path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Open data", str(exc))
            return
        if self._looks_like_polarities(table):
            self.fit_polarities(table, default_name(path), str(path))
            return
        dlg = ImportDialog(table, default_name(path), self)
        if dlg.exec():
            self.ctl.add_item(dlg.name.text(), dlg.result_data,
                              {"path": str(path), "import": dlg.spec.to_dict()})
            if getattr(dlg.result_data, "is_focal", False):
                self.tabs.setCurrentWidget(self.focal)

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
        elif action == "slope":
            if item.kind != "planes":
                QMessageBox.information(self, "Kinematic analysis", "Kinematic analysis needs a dataset of planes.")
                return
            dlg = SlopeDialog(item.name, self)
            if dlg.exec():
                st = SlopeStyle(face_dipdir=dlg.dipdir.value(), face_dip=dlg.dip.value(),
                                friction=dlg.friction.value(), lateral_limit=dlg.lateral.value())
                self.ctl.add_layer(item, Layer("slope", st, True))
                self.tabs.setCurrentWidget(self.stereo)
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
            self.tabs.setCurrentWidget(self.stereo)
        elif action == "split_cd":
            self.split_by_cd(item)
        elif action == "swap_plane":
            self.swap_fault_plane(item)
        elif action == "gmt_meca":
            self.export_gmt_meca(item)
        elif action == "kagan_clusters":
            self.datasets_from_kagan_clusters(item)
        elif action == "apply_vavrycuk":
            self.apply_vavrycuk_planes(item, self.ctl.current_layer)
        elif action == "declination":
            self.correct_declination(item)
        elif action == "add_set":
            self.ctl.add_set_window(item)
            self.tabs.setCurrentWidget(self.stereo)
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
        elif action.startswith("pm_") or action.startswith("ams_"):
            self.paleomag_action(item, action)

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
        self.tabs.setCurrentWidget(self.rose)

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
        elif d.kind == "directions":
            if d.coords == "vgp":
                header, data = ["name", "vgp_lon", "vgp_lat"], [np.array(d.names), d.dec, d.inc]
            else:
                header, data = ["name", "dec", "inc"], [np.array(d.names), d.dec, d.inc]
                for col in ("bed_dipdir", "bed_dip", "site_lat", "site_lon", "alpha95"):
                    if getattr(d, col) is not None:
                        header, data = header + [col], data + [getattr(d, col)]
                if d.has_sites:
                    r = d.vgp()
                    header, data = header + ["vgp_lat", "vgp_lon"], data + [r.lat, r.lon]
                    if r.dp is not None:
                        header, data = header + ["dp", "dm"], data + [r.dp, r.dm]
            if len(d) >= 3:
                header, data = header + ["polarity_mode"], data + [np.where(d.polarity_mask(), 1, 2)]
        elif d.kind == "ams":
            from ..core.orientation import vector_to_line
            V = d.principal[1]
            att = [vector_to_line(V[:, i, :]) for i in range(3)]
            header = ["name", "x11", "x22", "x33", "x12", "x23", "x13", "k1_trend", "k1_plunge", "k2_trend",
                      "k2_plunge", "k3_trend", "k3_plunge", "tau1", "tau2", "tau3", "L", "F", "P", "Pj", "T"]
            sp = d.shape
            data = ([np.array(d.names)] + [d.s[:, i] for i in range(6)] + [a for tp in att for a in tp]
                    + [d.principal[0][:, i] for i in range(3)] + [sp.L, sp.F, sp.P, sp.Pj, sp.T])
        else:
            header, data = ["dipdir", "dip", "trend", "plunge", "sense"], [d.dipdir, d.dip, d.trend, d.plunge,
                                                                          np.array(d.sense)]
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
                w.writerow([(f"{x:.8g}" if d.kind == "ams" else f"{x:.2f}") if isinstance(x, (float, np.floating))
                            else x for x in row])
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

    def import_ndk(self, path: str | None = None, fault_plane: int | None = None, selection: str | None = None):
        """Focal-mechanism catalogue (GCMT NDK or ISC Bulletin CSV) -> dataset."""
        from PySide6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel
        from ..core.datasets import focal_from_isc, focal_from_ndk
        from ..core.focal import DEFAULT_AUTHOR_PRIORITY, is_isc_focal, parse_isc_focal, parse_ndk, select_isc
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, "Import focal mechanisms", "",
                                                  "Focal mechanisms (*.ndk *.csv *.txt);;All files (*)")
            if not path:
                return None
        try:
            text = Path(path).read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            QMessageBox.warning(self, "Import focal mechanisms", str(exc))
            return None
        isc = is_isc_focal(text)
        if fault_plane is None or (isc and selection is None):
            dlg = QDialog(self)
            dlg.setWindowTitle("Import focal mechanisms")
            form = QFormLayout(dlg)
            form.addRow(QLabel(f"Format: {'ISC Bulletin (CSV)' if isc else 'GCMT NDK'}"))
            plane = QComboBox()
            plane.addItem("nodal plane 1", 1)
            plane.addItem("nodal plane 2", 2)
            plane.setToolTip("Used by the fault tools (P/T, dihedra, paleostress); can be changed later")
            form.addRow("Fault plane", plane)
            sel = QComboBox()
            if isc:
                sel.addItem("one per event, preferred author: " + " > ".join(DEFAULT_AUTHOR_PRIORITY), "preferred")
                sel.addItem("all solutions (several per event)", "all")
                form.addRow("Solutions", sel)
            bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
            bb.accepted.connect(dlg.accept)
            bb.rejected.connect(dlg.reject)
            form.addRow(bb)
            if not dlg.exec():
                return None
            fault_plane = plane.currentData()
            selection = sel.currentData() if isc else None
        try:
            if isc:
                sols = select_isc(parse_isc_focal(text), selection)
                data = focal_from_isc(sols, fault_plane)
                src = {"path": str(path), "format": "ISC Bulletin CSV", "solutions": selection,
                       "author_priority": list(DEFAULT_AUTHOR_PRIORITY), "fault_plane": fault_plane}
            else:
                data = focal_from_ndk(parse_ndk(text), fault_plane)
                src = {"path": str(path), "format": "GCMT NDK", "fault_plane": fault_plane}
        except ValueError as exc:
            QMessageBox.warning(self, "Import focal mechanisms", str(exc))
            return None
        item = self.ctl.add_item(Path(path).stem, data, src)
        self.tabs.setCurrentWidget(self.focal)
        return item

    def swap_fault_plane(self, item):
        d = item.data
        item.data = d.with_fault_plane(3 - d.plane_choice)  # 1 <-> 2 for every event
        if np.all(item.data.plane_choice == item.data.plane_choice[0]):
            item.data = item.data.with_fault_plane(int(item.data.plane_choice[0]))
        item.source = dict(item.source, fault_plane=item.data.fault_plane if isinstance(item.data.fault_plane, int)
                           else "per event")
        self.ctl.notify_structure()
        self.statusBar().showMessage(f"{item.name}: nodal planes swapped", 8000)

    # ------------------------------------------------------------------ paleomagnetism
    def _ask_numbers(self, title: str, fields: list, settings: list | None = None) -> list | None:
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

    def import_magic(self, path: str | None = None, settings: dict | None = None):
        """Import directions or anisotropy tensors from a MagIC table.
        ``settings``: {'content': 'directions'|'anisotropy', 'tilt_correction': 0|100|..,
        'exclude_bad': bool, 'aniso_type': str|None} (skips the dialog)."""
        from ..core.pmag_io import (MAGIC_TILT_LABELS, ams_from_magic, directions_from_magic,
                                    magic_tilt_corrections, read_magic, _aniso_s)
        if path is None:
            start = self.settings.value("last_dir", str(Path.home()))
            path, _ = QFileDialog.getOpenFileName(self, "Import MagIC table", start,
                                                  "MagIC tables (*.txt *.tsv *.magic);;All files (*)")
            if not path:
                return None
        try:
            table = read_magic(path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "MagIC", str(exc))
            return None
        has_dir = any(r.get("dir_dec") and r.get("dir_inc") for r in table.rows)
        has_aniso = any(_aniso_s(r) is not None for r in table.rows)
        if not (has_dir or has_aniso):
            QMessageBox.warning(self, "MagIC", f"{Path(path).name}: no directions (dir_dec/dir_inc) or anisotropy "
                                               "tensors (aniso_s) in this table.")
            return None
        if settings is None:
            from PySide6.QtWidgets import QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout
            dlg = QDialog(self)
            dlg.setWindowTitle(f"Import MagIC {table.name}")
            form = QFormLayout(dlg)
            content = QComboBox()
            if has_dir:
                content.addItem("Paleomagnetic directions", "directions")
            if has_aniso:
                content.addItem("Anisotropy tensors (AMS, AARM, ATRM)", "anisotropy")
            tilt = QComboBox()
            types = QComboBox()

            def fill():
                tilt.clear()
                prefix = "dir" if content.currentData() == "directions" else "aniso"
                for tc in magic_tilt_corrections(table, prefix):
                    lab = MAGIC_TILT_LABELS.get(tc, "not declared" if tc != tc else f"{tc:g} % unfolding")
                    tilt.addItem(lab, tc)
                g = tilt.findData(0.0)
                tilt.setCurrentIndex(g if g >= 0 else 0)
                types.clear()
                types.setEnabled(prefix == "aniso")
                if prefix == "aniso":
                    for t in sorted({(r.get("aniso_type") or "AMS") for r in table.rows if _aniso_s(r) is not None}):
                        types.addItem(t, t)

            content.currentIndexChanged.connect(lambda _i: fill())
            fill()
            bad = QCheckBox("Skip records flagged bad (result_quality = b)")
            bad.setChecked(True)
            form.addRow(f"{len(table.rows)} records, level: {table.level}", QLabel(""))
            form.addRow("Import", content)
            form.addRow("Coordinate system", tilt)
            form.addRow("Anisotropy type", types)
            form.addRow(bad)
            bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
            bb.accepted.connect(dlg.accept)
            bb.rejected.connect(dlg.reject)
            form.addRow(bb)
            if not dlg.exec():
                return None
            settings = {"content": content.currentData(), "tilt_correction": tilt.currentData(),
                        "exclude_bad": bad.isChecked(), "aniso_type": types.currentData()}
        tc = float(settings["tilt_correction"])
        try:
            if settings["content"] == "directions":
                data, notes = directions_from_magic(table, tc, exclude_bad=settings.get("exclude_bad", True))
            else:
                data, notes = ams_from_magic(table, tc, aniso_type=settings.get("aniso_type"),
                                             exclude_bad=settings.get("exclude_bad", True))
        except ValueError as exc:
            QMessageBox.warning(self, "MagIC", str(exc))
            return None
        name = default_name(Path(path))
        if settings["content"] == "directions" and data.coords != "geographic":
            name += f" [{data.coords}]"
        item = self.ctl.add_item(name, data, {"path": str(path), "magic_table": table.name, "tilt_correction": tc,
                                              "notes": notes})
        msg = f"{len(data)} {'directions' if data.kind == 'directions' else 'tensors'} from {Path(path).name}"
        self.statusBar().showMessage(msg + ("; " + "; ".join(notes) if notes else ""), 12000)
        self.tabs.setCurrentWidget(self.stereo)
        return item

    def paleomag_action(self, item, action: str, settings: list | None = None):
        """Context-menu operations on direction and anisotropy datasets."""
        from ..core.datasets import replace_data
        from ..project import FoldTestStyle, Layer, ReversalStyle
        d = item.data
        src = dict(item.source)
        src["parent"] = item.name
        try:
            if action == "pm_bedding":
                v = self._ask_numbers(f"Bedding of all of {item.name}",
                                      [("Bedding dip direction", 0, 360, 0, 1), ("Bedding dip", 0, 180, 0, 1)], settings)
                if v is None:
                    return None
                n = len(d)
                item.data = replace_data(d, bed_dipdir=np.full(n, v[0]), bed_dip=np.full(n, v[1]))
                item.source.setdefault("edits", []).append(f"bedding {v[0]:g}/{v[1]:g} set for all rows")
                if (item.data.coords == "geographic" and item.layer("pm_fold") is None):
                    self.ctl.add_layer(item, Layer("pm_fold", FoldTestStyle(), False))
                self.ctl.notify_structure()
                return item
            if action == "pm_site":
                v = self._ask_numbers(f"Site of all of {item.name}",
                                      [("Site latitude (N +)", -90, 90, 0, 4), ("Site longitude (E +)", -360, 360, 0, 4)],
                                      settings)
                if v is None:
                    return None
                n = len(d)
                item.data = replace_data(d, site_lat=np.full(n, v[0]), site_lon=np.full(n, v[1]))
                item.source.setdefault("edits", []).append(f"site {v[0]:g}°N {v[1]:g}°E set for all rows")
                self.ctl.notify_structure()
                return item
            if action in ("pm_tilt", "ams_tilt"):
                new = d.tilt_corrected()
                src["operation"] = f"tilt correction of '{item.name}'"
                return self.ctl.add_item(f"{item.name} [tilt-corrected]", new, src)
            if action == "pm_vgp":
                if not d.has_sites:
                    v = self._ask_numbers(f"Site of {item.name} (VGPs)",
                                          [("Site latitude (N +)", -90, 90, 0, 4),
                                           ("Site longitude (E +)", -360, 360, 0, 4)], settings)
                    if v is None:
                        return None
                    d = replace_data(d, site_lat=np.full(len(d), v[0]), site_lon=np.full(len(d), v[1]))
                new = d.vgp_set()
                src["operation"] = f"VGPs of '{item.name}' ({d.coords} directions)"
                it = self.ctl.add_item(f"{item.name} [VGPs]", new, src)
                return it
            if action == "pm_vandamme":
                from ..core.paleomag import vandamme_cutoff
                keep, A, asd = vandamme_cutoff(d.inc, d.dec)
                made = self.ctl.split_item(item, [("Vandamme", np.flatnonzero(keep))],
                                           f"Vandamme (1994) cut-off: A = {A:.1f}°, ASD = {asd:.1f}°, "
                                           f"{int((~keep).sum())} VGP(s) rejected")
                self.statusBar().showMessage(f"Vandamme cut-off {A:.1f}° (ASD {asd:.1f}°): {int((~keep).sum())} of "
                                             f"{len(d)} VGPs rejected", 12000)
                return made[0] if made else None
            if action == "pm_split":
                m = d.polarity_mask()
                return self.ctl.split_item(item, [("mode 1", np.flatnonzero(m)), ("mode 2", np.flatnonzero(~m))],
                                           "split by polarity (angle to the principal direction)")
            if action == "pm_add_fold":
                lyr = item.layer("pm_fold") or Layer("pm_fold", FoldTestStyle(), True)
                if lyr not in item.layers:
                    self.ctl.add_layer(item, lyr)
                elif not lyr.visible:
                    lyr.visible = True  # checked = included in the Statistics report
                    self.ctl.notify_structure()
                self.ctl.set_current(item, lyr)
                self.tabs.setCurrentWidget(self.pmag)
                return lyr
            if action == "pm_add_reversal":
                lyr = item.layer("pm_reversal") or Layer("pm_reversal", ReversalStyle(), True)
                if lyr not in item.layers:
                    self.ctl.add_layer(item, lyr)
                elif not lyr.visible:
                    lyr.visible = True  # checked = included in the Statistics report
                    self.ctl.notify_structure()
                self.ctl.set_current(item, lyr)
                self.tabs.setCurrentWidget(self.pmag)
                return lyr
            if action == "ams_groups":
                if not d.groups:
                    raise ValueError("these specimens have no sample/site names")
                names = list(dict.fromkeys(d.groups))
                return self.ctl.split_item(item, [(g, [i for i, x in enumerate(d.groups) if x == g]) for g in names],
                                           "split by sample/site")
        except ValueError as exc:
            QMessageBox.warning(self, "Paleomagnetism", str(exc))
            return None
        raise ValueError(f"unknown paleomagnetic action {action!r}")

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
        self.tabs.setCurrentWidget(self.rose)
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
        for k, (lab, _) in IMPORT_TYPES.items():
            kind.addItem(lab, k)
        form.addRow("Name", name)
        form.addRow("Type", kind)
        lay.addLayout(form)
        table = QTableWidget(8, 2)
        lay.addWidget(table)

        def set_columns():
            fields = IMPORT_TYPES[kind.currentData()][1]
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

    @staticmethod
    def _looks_like_polarities(table) -> bool:
        if table.n_columns < 3:
            return False
        last = {str(x).strip().upper() for x in table.str_column(table.n_columns - 1)}
        return bool(last) and last <= {"C", "D", "U"}

    def fit_polarities_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "First-motion polarities", "", "Text (*.txt *.csv *.dat);;All files (*)")
        if not path:
            return None
        try:
            table = read_table(Path(path))
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "First-motion polarities", str(exc))
            return None
        return self.fit_polarities(table, default_name(Path(path)), path)

    def fit_polarities(self, table, name: str, path: str, settings: dict | None = None):
        """Grid search of the double couple that fits first-motion polarities;
        adds the best solution, the acceptable solutions and the polarities."""
        from PySide6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QLabel, QSpinBox
        from ..core.datasets import FocalMechanismSet, LineSet
        from ..core.focal import fit_polarities, parse_polarities, ray_vectors
        from ..core.orientation import vector_to_line
        nc = table.n_columns
        if settings is None:
            dlg = QDialog(self)
            dlg.setWindowTitle("Fit focal mechanism to first-motion polarities")
            form = QFormLayout(dlg)
            names = table.column_names()
            combos = []
            for lab, default in (("Azimuth", nc - 3), ("Takeoff angle (from downward vertical)", nc - 2),
                                 ("Polarity (C/U/+ or D/-)", nc - 1)):
                cb = QComboBox()
                for i in range(nc):
                    cb.addItem(str(names[i]), i)
                cb.setCurrentIndex(default)
                form.addRow(lab, cb)
                combos.append(cb)
            steps = []
            for lab, v in (("Strike step (°)", 5.0), ("Dip step (°)", 5.0), ("Rake step (°)", 10.0)):
                sp = QDoubleSpinBox()
                sp.setRange(1.0, 30.0)
                sp.setValue(v)
                form.addRow(lab, sp)
                steps.append(sp)
            tol = QSpinBox()
            tol.setRange(0, 20)
            tol.setValue(1)
            form.addRow("Acceptable: misfits up to best +", tol)
            form.addRow(QLabel("Grid search over double couples (as FPFIT); the best of the solutions with the\n"
                               "fewest wrong polarities keeps the stations farthest from the nodal planes."))
            bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
            bb.accepted.connect(dlg.accept)
            bb.rejected.connect(dlg.reject)
            form.addRow(bb)
            if not dlg.exec():
                return None
            settings = {"columns": [c.currentData() for c in combos], "steps": [sp.value() for sp in steps],
                        "tolerance": tol.value()}
        ca, ct, cp = settings["columns"]
        try:
            rays = ray_vectors(table.float_column(ca), table.float_column(ct))
            pol = parse_polarities(table.str_column(cp))
            st, dp, rk = settings["steps"]
            fit = fit_polarities(rays, pol, strike_step=st, dip_step=dp, rake_step=rk, tolerance=settings["tolerance"])
        except ValueError as exc:
            QMessageBox.warning(self, "First-motion polarities", str(exc))
            return None
        src = {"path": path, "operation": "first-motion polarity fit (grid search)", "fit": {
            "best": list(fit.best), "misfits": fit.misfits, "n": fit.n, "steps": list(fit.grid_steps),
            "tolerance": settings["tolerance"], "acceptable": len(fit.acceptable), "max_kagan": fit.max_kagan,
            "wrong_rows": [int(i) + 1 for i in fit.wrong]}}
        # added best first so that it is drawn above the acceptable solutions (first item on top)
        best = self.ctl.add_item(f"{name} best fit", FocalMechanismSet.from_planes([fit.best]), src)
        for lyr in best.layers:
            lyr.visible = lyr.kind in ("fault_planes", "pt_axes")
        best.layer("fault_planes").style.color = "#d62728"
        best.layer("fault_planes").style.width = 2.5
        acc = self.ctl.add_item(f"{name} acceptable solutions ({len(fit.acceptable)})",
                                FocalMechanismSet.from_planes(fit.acceptable), dict(src))
        for lyr in acc.layers:
            lyr.visible = lyr.kind == "fault_planes"
        acc.layer("fault_planes").style.color = "#b0b0b0"
        acc.layer("fault_planes").style.width = 0.6
        made = []
        for sign, label, mk, fill in ((1, "compressions", "o", "#000000"), (-1, "dilatations", "o", "#ffffff")):
            sel = pol == sign
            if sel.any():
                t_, p_ = vector_to_line(rays[sel])
                it = self.ctl.add_item(f"{name} {label}", LineSet(t_, p_), {"path": path, "polarity": label})
                lyr = it.layer("points")
                if lyr is not None:
                    from dataclasses import replace as dc_replace
                    lyr.style = dc_replace(lyr.style, marker=mk, color=fill, size=7.0, edgecolor="#000000",
                                           edgewidth=1.0)
                made.append(it)
        self.ctl.notify_structure()
        st_, dp_, rk_ = fit.best
        self.statusBar().showMessage(
            f"Best double couple {st_:.0f}/{dp_:.0f}/{rk_:.0f}: {fit.misfits} of {fit.n} polarities wrong; "
            f"{len(fit.acceptable)} acceptable solutions within {fit.max_kagan:.0f}° (Kagan)", 15000)
        self.tabs.setCurrentWidget(self.stereo)
        return best, acc, made, fit

    def export_gmt_meca(self, item, fmt: str | None = None, path: str | None = None):
        from PySide6.QtWidgets import QInputDialog
        from ..core.focal import gmt_meca_lines
        if fmt is None:
            opts = ["Aki & Richards (meca -Sa)", "Moment tensor (meca -Sm)"]
            choice, ok = QInputDialog.getItem(self, "Export for GMT", "Format:", opts, 0, False)
            if not ok:
                return None
            fmt = "a" if choice == opts[0] else "m"
        try:
            lines = gmt_meca_lines(item.data, fmt)
        except ValueError as exc:
            QMessageBox.warning(self, "Export for GMT", str(exc))
            return None
        if path is None:
            path, _ = QFileDialog.getSaveFileName(self, "Export for GMT", f"{item.name}_meca_{fmt}.txt",
                                                  "Text (*.txt *.dat)")
            if not path:
                return None
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.statusBar().showMessage(f"{len(lines)} mechanisms written for gmt meca -S{fmt}: {path}", 10000)
        return path

    def datasets_from_kagan_clusters(self, item, angle: float | None = None, min_size: int | None = None):
        from PySide6.QtWidgets import QInputDialog
        from ..plotting.focal_plot import FocalRenderer
        if angle is None:
            angle, ok = QInputDialog.getDouble(self, "Kagan clusters", "Maximum mean Kagan angle in a cluster (°):",
                                               self.focal.cluster_deg.value(), 5.0, 90.0, 1)
            if not ok:
                return []
        if min_size is None:
            min_size, ok = QInputDialog.getInt(self, "Kagan clusters", "Smallest cluster to keep as a dataset:",
                                               5, 2, 100000)
            if not ok:
                return []
        lab = FocalRenderer.cluster_labels(item.data, float(angle))
        sizes = np.bincount(lab)
        groups = [(f"Kagan cluster {c + 1} ({sizes[c]})", np.flatnonzero(lab == c))
                  for c in range(len(sizes)) if sizes[c] >= min_size]
        rest = np.flatnonzero(sizes[lab] < min_size)
        if len(rest):
            groups.append((f"other clusters ({len(rest)})", rest))
        made = self.ctl.split_item(item, groups, f"Kagan (1991) average-linkage clusters, mean angle <= {angle:g}°")
        self.statusBar().showMessage(f"{len(made)} datasets from the Kagan clusters of {item.name}", 8000)
        return made

    def apply_vavrycuk_planes(self, item, layer):
        """Make the nodal planes chosen by the Vavryčuk (2014) inversion the fault planes."""
        res = item.data.paleostress(layer.style.method, **layer.style.inversion_kwargs())
        choice = item.data.plane_choice.copy()
        choice[res.info["second_plane"]] = 3 - choice[res.info["second_plane"]]
        item.data = item.data.with_fault_plane(choice)
        item.source = dict(item.source, fault_plane=f"per event, chosen by {layer.display_label}")
        self.ctl.notify_structure()
        self.statusBar().showMessage(f"{item.name}: {len(res.info['second_plane'])} fault planes changed "
                                     "to the more unstable nodal plane", 10000)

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
        self.tabs.setCurrentWidget(self.paleo)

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
