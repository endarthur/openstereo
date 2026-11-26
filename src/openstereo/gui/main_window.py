"""Main window: layer tree and property docks on the left, plots in tabs."""
from __future__ import annotations

import csv
import sqlite3
import sys
import traceback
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
from ..i18n import N_, _, available_languages
from ..core.io import read_table
from ..core.transforms import intersections, merge_datasets, rotate_dataset
from ..project import (GRID_DETAIL, INTERSECTION_MAX_PAIRS, INTERSECTION_MIN_ANGLE, Layer, PaleostressStyle,
                       RoseStyle)
from .controller import ProjectController
from .dialogs import ImportDialog, IntersectionDialog, MergeDialog, PasteDialog, RotateDialog, default_name
from .layer_tree import LayerTree
from .. import registry as R
from .plot_widgets import (DEFAULT_ROTATION_MODE, ROTATION_MODES, FabricPanel, PaleostressPanel, ReportPanel,
                           RosePanel, StereonetPanel, View3DPanel)
from .properties import PropertyPanel, ViewPanel
from .theme import THEMES, apply_theme

from .desktop import ORIGINAL_ENV as _ORIGINAL_CURSOR_ENV

BASE_FILTERS = [N_("Data tables (*.txt *.csv *.tsv *.dat *.prn *.xlsx *.xlsm)"), N_("Text data (*.txt *.csv *.tsv *.dat *.prn)"),
                N_("Excel workbook (*.xlsx *.xlsm)"), N_("Lineaments (*.shp *.gpkg)")]


def data_filter() -> str:
    """File-dialog filter of File > Open data (base formats and plugin readers)."""
    return ";;".join([_(f) for f in BASE_FILTERS] + [_(r.filter) for r in R.FILE_READERS if r.filter]
                     + [_("All files (*)")])
PROJECT_FILTER = N_("OpenStereo project (*.osproj)")  # translated where used


def QProcessEnvironment_without_cursor():
    from PySide6.QtCore import QProcessEnvironment

    env = QProcessEnvironment.systemEnvironment()
    for k in ("XCURSOR_SIZE", "XCURSOR_THEME"):
        if k in _ORIGINAL_CURSOR_ENV and _ORIGINAL_CURSOR_ENV[k] is not None:
            env.insert(k, _ORIGINAL_CURSOR_ENV[k])
        else:
            env.remove(k)
    return env


PROPERTIES_WIDTH = 400  # px, initial width of the Layers / Properties docks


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
        tabs = [(10, "stereonet", _("Stereonet"), self.stereo), (20, "rose", _("Rose diagram"), self.rose),
                (30, "fabric", _("Fabric diagrams"), self.fabric), (40, "3d", _("3D"), self.view3d),
                (50, "paleostress", _("Paleostress"), self.paleo),
                (1000, "statistics", _("Statistics"), self.report)]
        for pt in R.PANELS.values():
            tabs.append((pt.order, pt.key, _(pt.title), pt.factory(self.ctl)))
        self.panels = {}
        for _o, key, title, w in sorted(tabs, key=lambda t: t[0]):
            self.tabs.addTab(w, title)
            self.panels[key] = w
        self.setCentralWidget(self.tabs)

        # docks
        self.tree = LayerTree(self.ctl)
        self.tree.request_action.connect(self._tree_action)
        d1 = QDockWidget(_("Layers"), self)
        d1.setObjectName("layers")
        d1.setWidget(self.tree.with_toolbar(open_data=self.open_data_dialog))
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, d1)
        d2 = QDockWidget(_("Properties"), self)
        d2.setObjectName("properties")
        d2.setWidget(PropertyPanel(self.ctl))
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, d2)
        d3 = QDockWidget(_("Projection"), self)
        d3.setObjectName("view")
        d3.setWidget(ViewPanel(self.ctl))
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, d3)
        self.tabifyDockWidget(d2, d3)
        d2.raise_()
        # wide enough for the long method names in Properties (a36 report)
        self.resizeDocks([d1, d2], [PROPERTIES_WIDTH, PROPERTIES_WIDTH], Qt.Orientation.Horizontal)
        self.resizeDocks([d1, d2], [300, 420], Qt.Orientation.Vertical)
        self._docks = (d1, d2, d3)

        self._build_menus()
        failed = [i.name for i in self.plugins if i.status == "error"]
        if failed:
            self.ctl.status.emit(_("Plugins that could not be loaded: {names} (see Help → Plugins)").format(
                names=", ".join(failed)))
        self.statusBar().addPermanentWidget(QLabel(_("x = E, y = N, z = up · attitudes as dip direction/dip, "
                                                     "trend/plunge")))
        self.statusBar().showMessage(_("Open data with File → Open data… (Ctrl+O), or try Help → Sample data."))
        theme = self.settings.value("theme", "system")
        if theme in THEMES and theme != "system":
            apply_theme(QApplication.instance(), theme)
        geo = self.settings.value("geometry")
        if geo is not None:
            self.restoreGeometry(geo)

    # ------------------------------------------------------------------ menus
    def _build_menus(self):
        mb = self.menuBar()
        m = mb.addMenu(_("&File"))
        self._act(m, _("&Open data…"), self.open_data_dialog, QKeySequence.StandardKey.Open)
        self._act(m, _("&Paste data…"), self.paste_data, "Ctrl+Shift+V")
        self._act(m, _("Import &lineaments (Shapefile, GeoPackage)…"), self.import_lineaments)
        self._plugin_actions(m, "File")
        m.addSeparator()
        self._act(m, _("&New dataset (type attitudes)…"), self.new_dataset_dialog, "Ctrl+Shift+N")
        m.addSeparator()
        self._act(m, _("&New project"), self.new_project, QKeySequence.StandardKey.New)
        self._act(m, _("Open p&roject…"), self.open_project_dialog, "Ctrl+Shift+O")
        self._act(m, _("&Save project"), self.save_project, QKeySequence.StandardKey.Save)
        self._act(m, _("Save project &as…"), lambda: self.save_project(ask=True), QKeySequence.StandardKey.SaveAs)
        m.addSeparator()
        self._act(m, _("&Export current plot…"), self.export_current, "Ctrl+E")
        m.addSeparator()
        self._act(m, _("&Quit"), self.close, QKeySequence.StandardKey.Quit)

        m = mb.addMenu(_("&Edit"))
        undo = self.ctl.history.stack.createUndoAction(self, _("&Undo"))
        undo.setShortcut(QKeySequence.StandardKey.Undo)
        redo = self.ctl.history.stack.createRedoAction(self, _("&Redo"))
        redo.setShortcut(QKeySequence.StandardKey.Redo)
        m.addAction(undo)
        m.addAction(redo)
        self.undo_action, self.redo_action = undo, redo

        m = mb.addMenu(_("&Data"))
        self._act(m, _("Subset from selection"), lambda: self.ctl.subset_from_selection(True), "Ctrl+D")
        self._act(m, _("Subset from unselected"), lambda: self.ctl.subset_from_selection(False))
        self._act(m, _("Invert selection"), self.ctl.invert_selection, "Ctrl+I")
        self._act(m, _("Clear selection"), self.ctl.clear_selection, "Esc")
        m.addSeparator()
        self._act(m, _("Rotate dataset…"), lambda: self._tree_action("rotate"))
        self._act(m, _("Merge datasets…"), self.merge)
        self._act(m, _("Intersections…"), self.intersections)
        self._act(m, _("Export data…"), lambda: self._tree_action("export_data"))
        self._act(m, _("Remove dataset"), lambda: self._tree_action("remove"), QKeySequence.StandardKey.Delete)
        self._plugin_actions(m, "Data", separator=True)

        m = mb.addMenu(_("&Analysis"))
        self._act(m, _("Paleostress (show fault layers)…"), self.paleostress)
        self._plugin_actions(m, "Analysis", separator=True)

        m = mb.addMenu(_("&View"))
        for d in self._docks:
            m.addAction(d.toggleViewAction())
        m.addSeparator()
        self._act(m, _("Reset rotation"), self.stereo.reset_rotation, "Ctrl+0")
        rm = m.addMenu(_("Rotation drawing"))
        rgroup = QActionGroup(self)
        mode = self.settings.value("rotation_mode", DEFAULT_ROTATION_MODE)
        if mode not in ROTATION_MODES:
            mode = DEFAULT_ROTATION_MODE
        self.stereo.set_rotation_mode(mode)
        for key, label in ROTATION_MODES.items():
            a = QAction(_(label), self, checkable=True)
            a.setChecked(key == mode)
            a.triggered.connect(lambda _c=False, k=key: self.set_rotation_mode(k))
            rgroup.addAction(a)
            rm.addAction(a)
        self._plugin_actions(m, "View", separator=True)
        m.addSeparator()
        tm = m.addMenu(_("Interface theme"))
        group = QActionGroup(self)
        current = self.settings.value("theme", "system")
        for key, label in THEMES.items():
            a = QAction(_(label), self, checkable=True)
            a.setChecked(key == current)
            a.triggered.connect(lambda _c=False, k=key: self.set_theme(k))
            group.addAction(a)
            tm.addAction(a)
        lm = m.addMenu(_("Language"))
        lgroup = QActionGroup(self)
        chosen = self.settings.value("language", "system")
        for code, label in [("system", _("System default"))] + list(available_languages().items()):
            a = QAction(label, self, checkable=True)
            a.setChecked(code == chosen)
            a.triggered.connect(lambda _c=False, c=code: self.set_language(c))
            lgroup.addAction(a)
            lm.addAction(a)
        if sys.platform.startswith("linux"):
            from .desktop import CURSOR_SIZES
            cm = m.addMenu(_("Mouse cursor size"))
            cgroup = QActionGroup(self)
            cur_size = int(self.settings.value("cursor_size", 0))
            for size in CURSOR_SIZES:
                a = QAction(_("Automatic (from desktop settings)") if size == 0 else _("{size} px").format(size=size), self,
                            checkable=True)
                a.setChecked(size == cur_size)
                a.triggered.connect(lambda _c=False, v=size: self.set_cursor_size(v))
                cgroup.addAction(a)
                cm.addAction(a)

        m = mb.addMenu(_("&Help"))
        sm = m.addMenu(_("Sample data"))
        for f in self._sample_files(self._sample_dir()):
            sm.addAction(f.name, lambda p=f: self.open_data(p))
        for sf in R.SAMPLE_FOLDERS:
            sub = sm.addMenu(_(sf.title))
            for f in self._sample_files(sf.path):
                sub.addAction(f.name, lambda p=f: self.open_data(p))
        self._act(m, _("Plugins…"), self.plugins_dialog)
        self._act(m, _("About OpenStereo"), self.about)

    def _plugin_actions(self, menu, name: str, separator: bool = False):
        acts = sorted((a for a in R.MENU_ACTIONS if a.menu == name), key=lambda a: a.order)
        if acts and separator:
            menu.addSeparator()
        for a in acts:
            self._act(menu, _(a.text), lambda _c=False, cb=a.callback: self._run_plugin(cb, self), a.shortcut)

    def _run_plugin(self, callback, *args):
        """Call a plugin; an unexpected error is shown with its traceback (and
        re-raised under tests) instead of passing unnoticed."""
        try:
            return callback(*args)
        except Exception:  # noqa: BLE001 - errors of plugin code are reported to the user
            if self.raise_plugin_errors:
                raise
            import traceback
            QMessageBox.critical(self, _("Plugin error"),
                                 _("A plugin failed:") + f"\n\n{traceback.format_exc()}")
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

    def set_rotation_mode(self, mode: str):
        self.settings.setValue("rotation_mode", mode)
        self.stereo.set_rotation_mode(mode)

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
        paths, _filter = QFileDialog.getOpenFileNames(self, _("Open data"), start, data_filter())
        for p in paths:
            self.settings.setValue("last_dir", str(Path(p).parent))
            self.open_data(p)

    def open_data(self, path, kind: str | None = None):
        try:
            self._open_data(Path(path))
        except Exception as exc:  # noqa: BLE001 - shown to the user, never swallowed
            traceback.print_exc()
            QMessageBox.critical(self, _("Open data"), _("Could not open {path}:\n{error}").format(
                path=Path(path).name, error=f"{type(exc).__name__}: {exc}"))

    def _sniff(self, what, sniff, *args) -> bool:
        """A plugin's sniff: an exception means "not mine" (reported on the
        console and the status bar), so a faulty plugin cannot stop files from
        opening."""
        try:
            return bool(sniff(*args))
        except Exception as exc:  # noqa: BLE001 - logged, then the next reader is tried
            traceback.print_exc()
            self.statusBar().showMessage(_("{reader}: format check failed ({error})").format(
                reader=what, error=f"{type(exc).__name__}: {exc}"), 10000)
            return False

    def _open_data(self, path: Path):
        if path.suffix.lower() == ".osproj":
            self.open_project(path)
            return
        if path.suffix.lower() in (".shp", ".gpkg"):
            self.import_lineaments(str(path))
            return
        head = ""
        try:
            raw = path.read_bytes()[:4000]
            if b"\x00" not in raw and not raw.startswith(b"PK"):
                head = raw.decode("utf-8", errors="replace")
        except OSError:
            pass  # read_table below reports the problem
        for reader in R.FILE_READERS:  # formats of plugins
            if self._sniff(reader.name, reader.sniff, path, head):
                self._run_plugin(reader.open, self, path)
                return
        try:
            table = read_table(path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, _("Open data"), str(exc))
            return
        for h in R.TABLE_HANDLERS:
            if self._sniff(h.name, h.sniff, table):
                self._run_plugin(h.open, self, table, default_name(path), str(path))
                return
        dlg = ImportDialog(table, default_name(path), self,
                          reload=lambda **kw: read_table(path, **kw))
        if dlg.exec():
            src = {"path": str(path), "import": dlg.spec.to_dict()}
            if dlg.table.sheet is not None:
                src["sheet"] = dlg.table.sheet
            self.ctl.add_item(dlg.name.text(), dlg.result_data, src)
            panel = R.dataset_type(dlg.result_data).show_panel
            if panel is not None:
                self.show_panel(panel)

    def paste_data(self):
        dlg = PasteDialog(self)
        if not dlg.exec():
            return
        imp = ImportDialog(dlg.table, _("pasted"), self, reload=dlg.reload)
        if imp.exec():
            self.ctl.add_item(imp.name.text(), imp.result_data, {"import": imp.spec.to_dict()})

    def _tree_action(self, action: str):
        item = self.ctl.current_item
        if item is None:
            QMessageBox.information(self, "OpenStereo", _("Select a dataset in the Layers panel first."))
            return
        if action in ("properties", "show_properties"):
            d2 = self._docks[1]
            d2.show()
            d2.raise_()
            if self.ctl.current_layer is not None:
                d2.widget().reveal(self.ctl.current_layer)
            return
        if action == "remove":
            if QMessageBox.question(self, _("Remove"), _("Remove '{name}' from the project?").format(name=item.name)) == QMessageBox.StandardButton.Yes:
                self.ctl.remove_item(item)
        elif action == "rename":
            name, ok = QInputDialog.getText(self, _("Rename"), _("Name:"), text=item.name)
            if ok and name:
                self.ctl.rename(item, name)
        elif action == "rotate":
            dlg = RotateDialog(item.name, self)
            if dlg.exec():
                t, p, a = dlg.values()
                try:
                    data = rotate_dataset(item.data, t, p, a)
                except ValueError as exc:
                    QMessageBox.warning(self, _("Rotate"), str(exc))
                    return
                src = dict(item.source)
                src["operation"] = _("rotation of '{name}' about {trend:g}/{plunge:g} by {angle:g}°").format(
                    name=item.name, trend=t, plunge=p, angle=a)
                self.ctl.add_item(_("{name} [rotated]").format(name=item.name), data, src)
        elif action == "add_paleostress":
            if item.kind != "faults":
                QMessageBox.information(self, _("Paleostress"), _("Paleostress inversion needs a fault dataset."))
                return
            used = {lyr.style.method for lyr in item.layers if lyr.kind == "paleostress"}
            from ..core.paleostress import METHODS
            method = next((m for m in METHODS if m not in used), PaleostressStyle().method)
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
        elif action == "auto_sets":
            self.auto_sets(item)
        elif action == "sets_to_datasets":
            try:
                made = self.ctl.sets_to_datasets(item)
            except ValueError as exc:
                QMessageBox.information(self, _("Sets"), str(exc))
            else:
                self.statusBar().showMessage(_("{n} datasets created from the sets of {name}").format(
                    n=len(made), name=item.name), 8000)
        elif action == "add_rose":
            self.add_half_rose(item)
        elif action == "export_data":
            self.export_data(item)

    def auto_sets(self, item):
        """Automatic sets: ask the number of sets (suggested by the BIC of Watson
        mixtures, with warnings for data without preferred orientation and for
        girdles) and create one dataset per set."""
        from PySide6.QtGui import QGuiApplication
        from PySide6.QtWidgets import QInputDialog

        from ..core.clustering import suggest_k
        v = item.selection_vectors()
        if v is None or len(v) < 3:
            QMessageBox.information(self, _("Automatic sets"), _("At least 3 measurements are needed."))
            return
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)  # about 2 s from 2000 measurements up
        try:
            sug = suggest_k(v, min(8, len(v) - 1), 0)
        finally:
            QGuiApplication.restoreOverrideCursor()
        k, ok = QInputDialog.getInt(self, _("Automatic sets"), self.auto_sets_message(sug, len(v)),
                                    max(sug.k, 1), 1, len(v), 1)
        if not ok:
            return
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            made = self.ctl.cluster_to_datasets(item, k, 0)
        except ValueError as exc:
            QGuiApplication.restoreOverrideCursor()
            QMessageBox.warning(self, _("Automatic sets"), str(exc))
            return
        QGuiApplication.restoreOverrideCursor()
        self.statusBar().showMessage(_("{n} datasets created from {name}").format(n=len(made), name=item.name), 8000)

    @staticmethod
    def auto_sets_message(sug, n_total: int) -> str:
        """Text of the automatic-sets dialog for a clustering.KSuggestion."""
        from ..core.orientation import vector_to_line
        lines = [_("Number of sets (mixture of Watson distributions with a uniform background; seed 0).")]
        if sug.k == 0:
            lines.append(_("BIC suggests no sets: the measurements are not distinguishable from a uniform "
                           "distribution (no preferred orientation)."))
        else:
            lines.append(_("BIC suggests {k}.").format(k=sug.k))
            if sug.background >= 0.05:
                lines.append(_("About {pct:.0f}% of the measurements belong to a uniform background in that "
                               "model.").format(pct=100.0 * sug.background))
        lines.append(_("Measurements closer to the background than to any set go to a separate dataset."))
        if sug.girdle:
            t, p = vector_to_line(sug.girdle_axis)
            lines.append(_("Warning: the measurements spread along a great circle (girdle; β axis "
                           "{trend:03.0f}/{plunge:02.0f}); they may record folding rather than separate "
                           "sets, and any number of sets cuts the girdle arbitrarily.").format(
                trend=float(t), plunge=float(p)))
        if sug.n_used < n_total:
            lines.append(_("(Suggestion from a random sample of {n} of the {total} measurements.)").format(
                n=sug.n_used, total=n_total))
        return "\n".join(lines)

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
        path, _filter = QFileDialog.getSaveFileName(self, _("Export data"), f"{item.name}.csv", "CSV (*.csv)")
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
                QMessageBox.information(self, _("Export data"),
                                        _("{type} cannot be exported as a table.").format(type=_(t.label)))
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
        self.statusBar().showMessage(_("Exported {n} rows to {path}").format(n=len(d), path=path), 8000)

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
            QMessageBox.warning(self, _("Merge"), str(exc))
            return
        self.ctl.add_item(dlg.name.text(), data,
                          {"operation": _("merge of {names}").format(names=", ".join(it.name for it in items))})

    def intersections(self):
        dlg = IntersectionDialog(self.ctl.project.items, self.ctl.current_item, INTERSECTION_MIN_ANGLE, self)
        if not dlg.items:
            QMessageBox.information(self, _("Intersections"), _("Open a dataset of planes, faults or lines first."))
            return
        if not dlg.exec():
            return
        a, b, min_angle, name = dlg.values()
        try:
            res = intersections(a.data, None if b is None else b.data,
                                min_angle=min_angle, max_pairs=INTERSECTION_MAX_PAIRS)
        except ValueError as exc:
            QMessageBox.warning(self, _("Intersections"), str(exc))
            return
        what = (_("all pairs within '{name}'").format(name=a.name) if b is None
                else f"'{a.name}' × '{b.name}'")
        op = _("intersections of {what}: {n} of {pairs} pairs ({skipped} within {angle:g}° of parallel "
               "skipped)").format(what=what, n=len(res.data), pairs=res.n_pairs, skipped=res.n_skipped,
                                  angle=min_angle)
        self.ctl.add_item(name or _("intersections"), res.data, {"operation": op})
        self.statusBar().showMessage(op, 10000)

    def correct_declination(self, item):
        """New dataset with azimuths converted from magnetic to true north
        (the original stays as it is, like Rotate)."""
        import copy
        from PySide6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout
        from ..core.transforms import DECLINATION_CONVENTIONS, correct_declination, declination_to_east
        dlg = QDialog(self)
        dlg.setWindowTitle(_("Correct magnetic declination"))
        form = QFormLayout(dlg)
        val = QDoubleSpinBox()
        val.setRange(-90.0, 90.0)
        val.setDecimals(2)
        val.setSuffix(" °")
        conv = QComboBox()
        for k, lab in DECLINATION_CONVENTIONS.items():
            conv.addItem(_(lab), k)
        form.addRow(_("Declination"), val)
        form.addRow(_("Sign convention"), conv)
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
            QMessageBox.warning(self, _("Declination"), str(exc))
            return
        src = dict(item.source)
        src["operation"] = _("declination correction of '{name}': {value:g}° ({convention} positive) = "
                             "{east:+g}° east, true = magnetic {east:+g}°").format(
            name=item.name, value=val.value(), convention=conv.currentData(), east=east)
        new = self.ctl.add_item(_("{name} [true north]").format(name=item.name), data, src)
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
            path, _filter = QFileDialog.getOpenFileName(self, _("Import lineaments"), "",
                                                        _("Lines (*.shp *.gpkg)") + ";;" + _("All files (*)"))
            if not path:
                return None
        path = Path(path)
        gpkg = path.suffix.lower() == ".gpkg"
        try:
            layers = [t for t, *_rest in geopackage_layers(path)] if gpkg else [path.stem]
        except sqlite3.Error as exc:
            QMessageBox.warning(self, _("Import lineaments"), f"{path.name}: {exc}")
            return None
        if settings is None:
            dlg = QDialog(self)
            dlg.setWindowTitle(_("Import lineaments"))
            form = QFormLayout(dlg)
            layer = QComboBox()
            layer.addItems(layers)
            form.addRow(_("Layer"), layer)
            mode = QComboBox()
            mode.addItem(_("one azimuth per line (first to last vertex), length along the line"), "feature")
            mode.addItem(_("one azimuth per segment (vertex pair), segment length"), "segment")
            form.addRow(_("Azimuths"), mode)
            north = QComboBox()
            north.addItem(_("true north (geodesic, or grid + meridian convergence for UTM / TM)"), True)
            north.addItem(_("grid north of the projection"), False)
            form.addRow(_("Reference"), north)
            form.addRow(QLabel(_("Geographic coordinates always give true (geodesic) azimuths.")))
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
                ans = QMessageBox.question(self, _("Import lineaments"),
                                           f"{exc}.\n\n" + _("Treat the coordinates as a projected plane and use "
                                                               "grid azimuths (lengths in the file's units)?"))
                if ans != QMessageBox.StandardButton.Yes:
                    return None
                feats, crs = read(True)
                settings = dict(settings, true_north=False)
            true_north = settings["true_north"] and not crs.geographic and crs.tm is not None
            if settings["true_north"] and not crs.geographic and crs.tm is None:
                QMessageBox.information(self, _("Import lineaments"),
                                        _("{crs} is not a Transverse Mercator projection: azimuths are "
                                          "given from grid north.").format(crs=crs.name))
            az, ln, unit, note = line_azimuths(feats, crs, settings["mode"], true_north)
        except (OSError, ValueError, sqlite3.Error) as exc:
            QMessageBox.warning(self, _("Import lineaments"), f"{path.name}: {exc}")
            return None
        name = path.stem if not gpkg else f"{path.stem} {settings['layer']}"
        src = {"path": str(path), "format": "GeoPackage" if gpkg else "ESRI Shapefile", "layer": settings["layer"],
               "crs": crs.name, "azimuths": note, "mode": settings["mode"], "length_unit": unit,
               "features": len(feats)}
        item = self.ctl.add_item(name, AzimuthSet(az, ln), src)
        self.show_panel("rose")
        self.statusBar().showMessage(_("{n} azimuths from {lines} lines: {note}").format(
            n=len(az), lines=len(feats), note=note), 15000)
        return item

    def new_dataset_dialog(self):
        """Type attitudes into a table and create a dataset from them."""
        from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout, QLineEdit,
                                       QPushButton, QTableWidget, QVBoxLayout)
        from ..core.io import parse_table
        from ..importers import IMPORT_TYPES, ImportSpec, build_dataset
        dlg = QDialog(self)
        dlg.setWindowTitle(_("New dataset"))
        dlg.resize(560, 480)
        lay = QVBoxLayout(dlg)
        form = QFormLayout()
        name = QLineEdit(_("new dataset"))
        kind = QComboBox()
        for k, t in IMPORT_TYPES.items():
            kind.addItem(_(t.label), k)
        form.addRow(_("Name"), name)
        form.addRow(_("Type"), kind)
        lay.addLayout(form)
        table = QTableWidget(8, 2)
        lay.addWidget(table)

        def set_columns():
            fields = IMPORT_TYPES[kind.currentData()].fields
            table.setColumnCount(len(fields))
            table.setHorizontalHeaderLabels([_(f) for f in fields])

        kind.currentIndexChanged.connect(lambda _i: set_columns())
        set_columns()
        row_bar = QHBoxLayout()
        add = QPushButton(_("Add rows"))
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
                    QMessageBox.warning(dlg, _("New dataset"), _("row {row} is incomplete").format(row=r + 1))
                    return
                rows.append("\t".join(cells))
            if not rows:
                QMessageBox.warning(dlg, _("New dataset"), _("type at least one measurement"))
                return
            try:
                t = parse_table("\n".join(rows), source="typed")
                spec = ImportSpec(kind.currentData(), list(range(table.columnCount())))
                result["data"] = build_dataset(t, spec)
                result["spec"] = spec
            except ValueError as exc:
                QMessageBox.warning(dlg, _("New dataset"), str(exc))
                return
            dlg.accept()

        bb.accepted.connect(accept)
        bb.rejected.connect(dlg.reject)
        if not dlg.exec():
            return None
        item = self.ctl.add_item(name.text().strip() or _("new dataset"), result["data"],
                                 {"typed": True, "import": result["spec"].to_dict()})
        return item

    def split_by_cd(self, item):
        """Win-Tensor 'data separation': two new datasets with the faults kept and
        rejected by the counting-deviation test of Delvaux & Sperner (2003)."""
        from PySide6.QtWidgets import QInputDialog
        if item is None or item.kind != "faults":
            QMessageBox.information(self, _("Split"), _("Select a fault dataset."))
            return
        dl = item.layer("dihedra")
        current = dl.style.reject if dl is not None and dl.style.method == "delvaux" else "none"
        options = [_("CD > mean + 1 s.d."), _("CD > mean + 2 s.d.")]
        k_txt, ok = QInputDialog.getItem(self, _("Split by counting deviation"),
                                         _("Reject faults with counting deviation (iterated):"), options,
                                         0 if current in ("none", "1") else 1, False)
        if not ok:
            return
        k = 1.0 if k_txt == options[0] else 2.0
        grid = GRID_DETAIL[dl.style.grid] if dl is not None else GRID_DETAIL["medium"]
        try:
            self.ctl.split_by_cd(item, k, grid)
        except ValueError as exc:
            QMessageBox.warning(self, _("Split"), str(exc))

    def paleostress(self):
        item = self.ctl.current_item
        if item is None or item.kind != "faults":
            QMessageBox.information(self, _("Paleostress"),
                                    _("Select a fault dataset (File → Open data…, type 'Faults').\n\n"
                                      "Available layers: Angelier and slip-linear plots, P/T axes, right dihedra "
                                      "(Angelier & Mechler 1977) and paleostress inversion (Angelier 1990, "
                                      "Mostafa 2005, Michael 1984, Fry 1999, Shan et al. 2004, Spang 1972, "
                                      "Turner 1953 - choose in Properties). Results: Paleostress and Statistics "
                                      "tabs."))
            return
        for k in ("pt_axes", "dihedra", "paleostress"):
            lyr = item.layer(k)
            if lyr is not None:
                lyr.visible = True
        self.ctl.notify_structure()
        self.show_panel("paleostress")

    # ------------------------------------------------------------------ project
    def _confirm_discard(self, action: str | None = None) -> bool:
        """Offer to save unsaved changes. Returns False if the user cancels.
        ``action``: translated phrase completing "... before {action}?"."""
        if not self.ctl.modified or not self.ctl.project.items:
            return True
        name = Path(self.ctl.project.path).name if self.ctl.project.path else _("this project")
        box = QMessageBox(QMessageBox.Icon.Question, "OpenStereo",
                          _("Do you want to save the changes to {name} before {action}?").format(
                              name=name, action=action or _("continuing")),
                          QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard
                          | QMessageBox.StandardButton.Cancel, self)
        box.setInformativeText(_("Your changes will be lost if you don't save them."))
        box.setDefaultButton(QMessageBox.StandardButton.Save)
        r = box.exec()
        if r == QMessageBox.StandardButton.Save:
            self.save_project()
            return not self.ctl.modified  # False if the save dialog was cancelled
        return r == QMessageBox.StandardButton.Discard

    def new_project(self):
        if self._confirm_discard(_("starting a new project")):
            self.ctl.new_project()

    def open_project_dialog(self):
        if not self._confirm_discard(_("opening another project")):
            return
        path, _filter = QFileDialog.getOpenFileName(self, _("Open project"), self.settings.value("last_dir", ""),
                                                     _(PROJECT_FILTER))
        if path:
            self.open_project(path)

    def open_project(self, path):
        try:
            self.ctl.load_project(path)
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.warning(self, _("Open project"), _("Could not open {path}:").format(path=path) + f"\n{exc}")
        self._update_title()

    def save_project(self, ask=False):
        path = self.ctl.project.path
        if ask or path is None:
            p, _filter = QFileDialog.getSaveFileName(self, _("Save project"), "project.osproj", _(PROJECT_FILTER))
            if not p:
                return
            path = p if p.endswith(".osproj") else p + ".osproj"
        self.ctl.save_project(path)
        self._update_title()
        self.statusBar().showMessage(_("Project saved: {path}").format(path=path), 8000)

    def export_current(self):
        w = self.tabs.currentWidget()
        if hasattr(w, "canvas"):
            from .plot_widgets import export_figure
            export_figure(self, w.canvas.figure)
        elif hasattr(w, "save_html"):  # the Statistics tab: export its report (S25)
            w.save_html()
        else:
            self.statusBar().showMessage(_("This tab has nothing to export."), 8000)

    def _update_title(self):
        p = self.ctl.project.path
        self.setWindowTitle(f"OpenStereo {__version__}" + (f" — {Path(p).name}" if p else ""))

    def set_theme(self, mode: str):
        apply_theme(QApplication.instance(), mode)
        self.settings.setValue("theme", mode)

    def set_language(self, code: str):
        """The texts are translated when the windows are built, so offer a restart."""
        self.settings.setValue("language", code)
        self.settings.sync()
        r = QMessageBox.question(self, _("Language"),
                                 _("The new language is used when OpenStereo starts. Restart now?"))
        if r == QMessageBox.StandardButton.Yes:
            self.restart()

    def set_cursor_size(self, size: int):
        """Qt reads the cursor size only at start-up, so offer a restart."""
        self.settings.setValue("cursor_size", size)
        self.settings.sync()
        label = _("automatic") if size == 0 else _("{size} px").format(size=size)
        r = QMessageBox.question(self, _("Mouse cursor size"),
                                 _("Cursor size set to {size}.\n\nThe new size is used when OpenStereo starts. "
                                   "Restart now?").format(size=label))
        if r == QMessageBox.StandardButton.Yes:
            self.restart()

    def restart(self):
        if not self._confirm_discard(_("restarting")):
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
        QMessageBox.about(self, _("About OpenStereo"), f"""<h3>OpenStereo {__version__}</h3>
<p>{_("Open-source, multiplatform stereonet analysis for structural geology.")}</p>
<p>Carlos H. Grohmann, Ginaldo A. C. Campanha (2009–), Arthur D. Endlein ({_("Qt version")})<br>
{_("University of São Paulo, Brazil")}</p>
<p>{_("Released under the GNU General Public License v3 or later.")}</p>
<p>{_("Coordinates: x = East, y = North, z = Up. Lower hemisphere unless stated.")}</p>""")

    def closeEvent(self, e):
        if not self._confirm_discard(_("closing")):
            e.ignore()
            return
        self.settings.setValue("geometry", self.saveGeometry())
        self.ctl.shutdown()
        super().closeEvent(e)
