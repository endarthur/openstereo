"""Interface of the seismology plugin: import, polarity fit and the
context-menu operations on focal-mechanism datasets. Every function takes the
main window first (``window.ctl`` is the project controller); the optional
arguments answer the dialogs (scripts and tests)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtWidgets import QFileDialog, QMessageBox

from openstereo.core.io import read_table
from openstereo.gui.dialogs import default_name
from openstereo.i18n import _


def import_ndk(window, path: str | None = None, fault_plane: int | None = None, selection: str | None = None):
    """Focal-mechanism catalogue (GCMT NDK or ISC Bulletin CSV) -> dataset."""
    from PySide6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel
    from .datasets import focal_from_isc, focal_from_ndk
    from .focal import DEFAULT_AUTHOR_PRIORITY, is_isc_focal, parse_isc_focal, parse_ndk, select_isc
    if path is None:
        path, _filter = QFileDialog.getOpenFileName(window, _("Import focal mechanisms"), "",
                                                    _("Focal mechanisms (*.ndk *.csv *.txt);;All files (*)"))
        if not path:
            return None
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        QMessageBox.warning(window, _("Import focal mechanisms"), str(exc))
        return None
    isc = is_isc_focal(text)
    if fault_plane is None or (isc and selection is None):
        dlg = QDialog(window)
        dlg.setWindowTitle(_("Import focal mechanisms"))
        form = QFormLayout(dlg)
        form.addRow(QLabel(_("Format: {format}").format(format=_("ISC Bulletin (CSV)") if isc else "GCMT NDK")))
        plane = QComboBox()
        plane.addItem(_("nodal plane 1"), 1)
        plane.addItem(_("nodal plane 2"), 2)
        plane.setToolTip(_("Used by the fault tools (P/T, dihedra, paleostress); can be changed later"))
        form.addRow(_("Fault plane"), plane)
        sel = QComboBox()
        if isc:
            sel.addItem(_("one per event, preferred author: {authors}").format(
                authors=" > ".join(DEFAULT_AUTHOR_PRIORITY)), "preferred")
            sel.addItem(_("all solutions (several per event)"), "all")
            form.addRow(_("Solutions"), sel)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        if not dlg.exec():
            return None
        fault_plane = plane.currentData()
        selection = sel.currentData() if isc else None
    skipped: list = []
    try:
        if isc:
            sols = select_isc(parse_isc_focal(text, skipped), selection)
            data = focal_from_isc(sols, fault_plane)
            src = {"path": str(path), "format": "ISC Bulletin CSV", "solutions": selection,
                   "author_priority": list(DEFAULT_AUTHOR_PRIORITY), "fault_plane": fault_plane}
        else:
            data = focal_from_ndk(parse_ndk(text), fault_plane)
            src = {"path": str(path), "format": "GCMT NDK", "fault_plane": fault_plane}
    except ValueError as exc:
        QMessageBox.warning(window, _("Import focal mechanisms"), str(exc))
        return None
    if skipped:
        src["skipped_lines"] = [i for i, _why in skipped]
    item = window.ctl.add_item(Path(path).stem, data, src)
    window.show_panel("focal")
    if skipped:  # S27: unreadable rows are left out, and said so
        QMessageBox.information(
            window, _("Import focal mechanisms"),
            _("{n} row(s) could not be read and were left out:").format(n=len(skipped)) + "\n"
            + "\n".join(_("line {i}: {why}").format(i=i, why=why) for i, why in skipped[:15])
            + ("\n…" if len(skipped) > 15 else ""))
    return item

def swap_fault_plane(window, item):
    d = item.data
    item.data = d.with_fault_plane(3 - d.plane_choice)  # 1 <-> 2 for every event
    if np.all(item.data.plane_choice == item.data.plane_choice[0]):
        item.data = item.data.with_fault_plane(int(item.data.plane_choice[0]))
    item.source = dict(item.source, fault_plane=item.data.fault_plane if isinstance(item.data.fault_plane, int)
                       else "per event")
    window.ctl.notify_structure()
    window.statusBar().showMessage(_("{name}: nodal planes swapped").format(name=item.name), 8000)

def looks_like_polarities(table) -> bool:
    if table.n_columns < 3:
        return False
    from .focal import POLARITY_CODES
    last = {str(x).strip().upper() for x in table.str_column(table.n_columns - 1, missing="")}
    if not last or not last <= set(POLARITY_CODES):  # the codes parse_polarities reads (S29)
        return False
    # a column of numbers 1 / -1 only is taken as polarities when both signs
    # occur (a column of 1s is more likely a weight or a count)
    return bool(last - {"1", "-1"}) or last == {"1", "-1"}

def fit_polarities_dialog(window):
    path, _filter = QFileDialog.getOpenFileName(window, _("First-motion polarities"), "",
                                                _("Text (*.txt *.csv *.dat);;All files (*)"))
    if not path:
        return None
    try:
        table = read_table(Path(path))
    except (OSError, ValueError) as exc:
        QMessageBox.warning(window, _("First-motion polarities"), str(exc))
        return None
    return fit_polarities(window, table, default_name(Path(path)), path)

def fit_polarities(window, table, name: str, path: str, settings: dict | None = None):
    """Grid search of the double couple that fits first-motion polarities;
    adds the best solution, the acceptable solutions and the polarities."""
    from PySide6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QLabel, QSpinBox
    from openstereo.core.datasets import LineSet
    from .datasets import FocalMechanismSet
    from .focal import fit_polarities, parse_polarities, ray_vectors
    from openstereo.core.orientation import vector_to_line
    nc = table.n_columns
    if settings is None:
        dlg = QDialog(window)
        dlg.setWindowTitle(_("Fit focal mechanism to first-motion polarities"))
        form = QFormLayout(dlg)
        names = table.column_names()
        combos = []
        for lab, default in ((_("Azimuth"), nc - 3), (_("Takeoff angle (from downward vertical)"), nc - 2),
                             (_("Polarity (C/U/+ or D/-)"), nc - 1)):
            cb = QComboBox()
            for i in range(nc):
                cb.addItem(str(names[i]), i)
            cb.setCurrentIndex(default)
            form.addRow(lab, cb)
            combos.append(cb)
        steps = []
        for lab, v in ((_("Strike step (°)"), 5.0), (_("Dip step (°)"), 5.0), (_("Rake step (°)"), 10.0)):
            sp = QDoubleSpinBox()
            sp.setRange(1.0, 30.0)
            sp.setValue(v)
            form.addRow(lab, sp)
            steps.append(sp)
        tol = QSpinBox()
        tol.setRange(0, 20)
        tol.setValue(1)
        form.addRow(_("Acceptable: misfits up to best +"), tol)
        form.addRow(QLabel(_("Grid search over double couples (as FPFIT); the best of the solutions with the\n"
                             "fewest wrong polarities keeps the stations farthest from the nodal planes.")))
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
        QMessageBox.warning(window, _("First-motion polarities"), str(exc))
        return None
    src = {"path": path, "operation": "first-motion polarity fit (grid search)", "fit": {
        "best": list(fit.best), "misfits": fit.misfits, "n": fit.n, "steps": list(fit.grid_steps),
        "tolerance": settings["tolerance"], "acceptable": len(fit.acceptable), "max_kagan": fit.max_kagan,
        "wrong_rows": [int(i) + 1 for i in fit.wrong]}}
    # added best first so that it is drawn above the acceptable solutions (first item on top)
    best = window.ctl.add_item(_("{name} best fit").format(name=name), FocalMechanismSet.from_planes([fit.best]), src)
    for lyr in best.layers:
        lyr.visible = lyr.kind in ("fault_planes", "pt_axes")
    best.layer("fault_planes").style.color = "#d62728"
    best.layer("fault_planes").style.width = 2.5
    acc = window.ctl.add_item(_("{name} acceptable solutions ({n})").format(name=name, n=len(fit.acceptable)),
                            FocalMechanismSet.from_planes(fit.acceptable), dict(src))
    for lyr in acc.layers:
        lyr.visible = lyr.kind == "fault_planes"
    acc.layer("fault_planes").style.color = "#b0b0b0"
    acc.layer("fault_planes").style.width = 0.6
    made = []
    for sign, label, shown, mk, fill in ((1, "compressions", _("{name} compressions"), "o", "#000000"),
                                         (-1, "dilatations", _("{name} dilatations"), "o", "#ffffff")):
        sel = pol == sign
        if sel.any():
            t_, p_ = vector_to_line(rays[sel])
            it = window.ctl.add_item(shown.format(name=name), LineSet(t_, p_), {"path": path, "polarity": label})
            lyr = it.layer("points")
            if lyr is not None:
                from dataclasses import replace as dc_replace
                lyr.style = dc_replace(lyr.style, marker=mk, color=fill, size=7.0, edgecolor="#000000",
                                       edgewidth=1.0)
            made.append(it)
    window.ctl.notify_structure()
    st_, dp_, rk_ = fit.best
    window.statusBar().showMessage(
        _("Best double couple {sdr}: {wrong} of {n} polarities wrong; {acc} acceptable solutions within "
          "{kagan}° (Kagan)").format(sdr=f"{st_:.0f}/{dp_:.0f}/{rk_:.0f}", wrong=fit.misfits, n=fit.n,
                                    acc=len(fit.acceptable), kagan=f"{fit.max_kagan:.0f}"), 15000)
    window.show_panel("stereonet")
    return best, acc, made, fit

def export_gmt_meca(window, item, fmt: str | None = None, path: str | None = None):
    from PySide6.QtWidgets import QInputDialog
    from .focal import gmt_meca_lines
    if fmt is None:
        opts = [_("Aki & Richards (meca -Sa)"), _("Moment tensor (meca -Sm)")]
        choice, ok = QInputDialog.getItem(window, _("Export for GMT"), _("Format:"), opts, 0, False)
        if not ok:
            return None
        fmt = "a" if choice == opts[0] else "m"
    try:
        lines = gmt_meca_lines(item.data, fmt)
    except ValueError as exc:
        QMessageBox.warning(window, _("Export for GMT"), str(exc))
        return None
    if path is None:
        path, _filter = QFileDialog.getSaveFileName(window, _("Export for GMT"), f"{item.name}_meca_{fmt}.txt",
                                                    _("Text (*.txt *.dat)"))
        if not path:
            return None
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    window.statusBar().showMessage(_("{n} mechanisms written for gmt meca -S{fmt}: {path}").format(
        n=len(lines), fmt=fmt, path=path), 10000)
    return path

def datasets_from_kagan_clusters(window, item, angle: float | None = None, min_size: int | None = None):
    from PySide6.QtWidgets import QInputDialog
    from .plot import FocalRenderer
    if angle is None:
        angle, ok = QInputDialog.getDouble(window, _("Kagan clusters"), _("Maximum mean Kagan angle in a cluster (°):"),
                                           window.panels["focal"].cluster_deg.value(), 5.0, 90.0, 1)
        if not ok:
            return []
    if min_size is None:
        min_size, ok = QInputDialog.getInt(window, _("Kagan clusters"), _("Smallest cluster to keep as a dataset:"),
                                           5, 2, 100000)
        if not ok:
            return []
    lab = FocalRenderer.cluster_labels(item.data, float(angle))
    sizes = np.bincount(lab)
    groups = [(_("Kagan cluster {i} ({n})").format(i=c + 1, n=sizes[c]), np.flatnonzero(lab == c))
              for c in range(len(sizes)) if sizes[c] >= min_size]
    rest = np.flatnonzero(sizes[lab] < min_size)
    if len(rest):
        groups.append((_("other clusters ({n})").format(n=len(rest)), rest))
    made = window.ctl.split_item(item, groups, f"Kagan (1991) average-linkage clusters, mean angle <= {angle:g}°")
    window.statusBar().showMessage(_("{n} datasets from the Kagan clusters of {name}").format(
        n=len(made), name=item.name), 8000)
    return made

def apply_vavrycuk_planes(window, item, layer):
    """Make the nodal planes chosen by the Vavryčuk (2014) inversion the fault planes."""
    res = item.data.paleostress(layer.style.method, **layer.style.inversion_kwargs())
    choice = item.data.plane_choice.copy()
    choice[res.info["second_plane"]] = 3 - choice[res.info["second_plane"]]
    item.data = item.data.with_fault_plane(choice)
    item.source = dict(item.source, fault_plane=f"per event, chosen by {layer.display_label}")
    window.ctl.notify_structure()
    window.statusBar().showMessage(_("{name}: {n} fault planes changed to the more unstable nodal plane").format(
        name=item.name, n=len(res.info["second_plane"])), 10000)

