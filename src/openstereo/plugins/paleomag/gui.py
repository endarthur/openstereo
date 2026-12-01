"""Interface of the paleomagnetism plugin: MagIC import and the
context-menu operations on direction and anisotropy datasets. Every function
takes the main window first; the optional ``settings`` answer the dialogs
(scripts and tests)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtWidgets import QFileDialog, QLabel, QMessageBox

from openstereo.gui.dialogs import default_name
from openstereo.i18n import _


def import_magic(window, path: str | None = None, settings: dict | None = None):
    """Import directions or anisotropy tensors from a MagIC table.
    ``settings``: {'content': 'directions'|'anisotropy', 'tilt_correction': 0|100|..,
    'exclude_bad': bool, 'aniso_type': str|None, 'table': str (optional: table of
    a combined file)} (skips the dialog)."""
    from .pmag_io import (MAGIC_TILT_LABELS, ams_from_magic, directions_from_magic, magic_table_has_data,
                          magic_tilt_corrections, read_magic_tables, _aniso_s)
    if path is None:
        start = window.settings.value("last_dir", str(Path.home()))
        path, _filter = QFileDialog.getOpenFileName(window, _("Import MagIC table"), start,
                                                    _("MagIC tables (*.txt *.tsv *.magic);;All files (*)"))
        if not path:
            return None
    try:
        tables = read_magic_tables(path)
    except (OSError, ValueError) as exc:
        QMessageBox.warning(window, "MagIC", str(exc))
        return None
    # S28: a combined file (a whole MagIC contribution) has several tables
    candidates = [t for t in tables if magic_table_has_data(t)] or tables
    wanted = (settings or {}).get("table")
    if wanted is not None:
        match = [t for t in tables if t.name == wanted]
        if not match:
            QMessageBox.warning(window, "MagIC", _("{file}: no table {table!r}").format(file=Path(path).name, table=wanted))
            return None
        table = match[0]
    elif len(candidates) == 1:
        table = candidates[0]
    else:
        from PySide6.QtWidgets import QInputDialog
        labels = [_("{table} ({n} records)").format(table=t.name, n=len(t.rows)) for t in candidates]
        choice, ok = QInputDialog.getItem(window, "MagIC", _("This file has several tables. Import:"), labels, 0, False)
        if not ok:
            return None
        table = candidates[labels.index(choice)]
    has_dir = any(r.get("dir_dec") and r.get("dir_inc") for r in table.rows)
    has_aniso = any(_aniso_s(r) is not None for r in table.rows)
    if not (has_dir or has_aniso):
        QMessageBox.warning(window, "MagIC", _("{file}: no directions (dir_dec/dir_inc) or anisotropy "
                                             "tensors (aniso_s) in this table.").format(file=Path(path).name))
        return None
    if settings is None:
        from PySide6.QtWidgets import QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout
        dlg = QDialog(window)
        dlg.setWindowTitle(_("Import MagIC {table}").format(table=table.name))
        form = QFormLayout(dlg)
        content = QComboBox()
        if has_dir:
            content.addItem(_("Paleomagnetic directions"), "directions")
        if has_aniso:
            content.addItem(_("Anisotropy tensors (AMS, AARM, ATRM)"), "anisotropy")
        tilt = QComboBox()
        types = QComboBox()

        def fill():
            tilt.clear()
            prefix = "dir" if content.currentData() == "directions" else "aniso"
            for tc in magic_tilt_corrections(table, prefix):
                lab = (_(MAGIC_TILT_LABELS[tc]) if tc in MAGIC_TILT_LABELS else
                       _("not declared") if tc != tc else _("{pct} % unfolding").format(pct=f"{tc:g}"))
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
        bad = QCheckBox(_("Skip records flagged bad (result_quality = b)"))
        bad.setChecked(True)
        form.addRow(_("{n} records, level: {level}").format(n=len(table.rows), level=table.level), QLabel(""))
        form.addRow(_("Import"), content)
        form.addRow(_("Coordinate system"), tilt)
        form.addRow(_("Anisotropy type"), types)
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
        QMessageBox.warning(window, "MagIC", str(exc))
        return None
    name = default_name(Path(path))
    if settings["content"] == "directions" and data.coords != "geographic":
        name += f" [{data.coords}]"
    item = window.ctl.add_item(name, data, {"path": str(path), "magic_table": table.name, "tilt_correction": tc,
                                          "notes": notes})
    msg = (_("{n} directions from {file}") if data.kind == "directions" else _("{n} tensors from {file}")).format(
        n=len(data), file=Path(path).name)
    window.statusBar().showMessage(msg + ("; " + "; ".join(notes) if notes else ""), 12000)
    window.show_panel("stereonet")
    return item

def paleomag_action(window, item, action: str, settings: list | None = None):
    """Context-menu operations on direction and anisotropy datasets."""
    from openstereo.core.datasets import replace_data
    from openstereo.project import Layer
    from .styles import FoldTestStyle, ReversalStyle
    d = item.data
    src = dict(item.source)
    src["parent"] = item.name
    try:
        if action == "pm_bedding":
            v = window.ask_numbers(_("Bedding of all of {name}").format(name=item.name),
                                   [(_("Bedding dip direction"), 0, 360, 0, 1), (_("Bedding dip"), 0, 180, 0, 1)],
                                   settings)
            if v is None:
                return None
            n = len(d)
            item.data = replace_data(d, bed_dipdir=np.full(n, v[0]), bed_dip=np.full(n, v[1]))
            item.source.setdefault("edits", []).append(f"bedding {v[0]:g}/{v[1]:g} set for all rows")
            if (item.data.coords == "geographic" and item.layer("pm_fold") is None):
                window.ctl.add_layer(item, Layer("pm_fold", FoldTestStyle(), False))
            window.ctl.notify_structure()
            return item
        if action == "pm_site":
            v = window.ask_numbers(_("Site of all of {name}").format(name=item.name),
                                   [(_("Site latitude (N +)"), -90, 90, 0, 4), (_("Site longitude (E +)"), -360, 360, 0, 4)],
                                   settings)
            if v is None:
                return None
            n = len(d)
            item.data = replace_data(d, site_lat=np.full(n, v[0]), site_lon=np.full(n, v[1]))
            item.source.setdefault("edits", []).append(f"site {v[0]:g}°N {v[1]:g}°E set for all rows")
            window.ctl.notify_structure()
            return item
        if action in ("pm_tilt", "ams_tilt"):
            new = d.tilt_corrected()
            src["operation"] = f"tilt correction of '{item.name}'"
            return window.ctl.add_item(_("{name} [tilt-corrected]").format(name=item.name), new, src)
        if action == "pm_vgp":
            if not d.has_sites:
                v = window.ask_numbers(_("Site of {name} (VGPs)").format(name=item.name),
                                       [(_("Site latitude (N +)"), -90, 90, 0, 4),
                                        (_("Site longitude (E +)"), -360, 360, 0, 4)], settings)
                if v is None:
                    return None
                d = replace_data(d, site_lat=np.full(len(d), v[0]), site_lon=np.full(len(d), v[1]))
            new = d.vgp_set()
            src["operation"] = f"VGPs of '{item.name}' ({d.coords} directions)"
            it = window.ctl.add_item(_("{name} [VGPs]").format(name=item.name), new, src)
            return it
        if action == "pm_vandamme":
            from .paleomag import vandamme_cutoff
            keep, A, asd = vandamme_cutoff(d.inc, d.dec)
            made = window.ctl.split_item(item, [("Vandamme", np.flatnonzero(keep))],
                                       f"Vandamme (1994) cut-off: A = {A:.1f}°, ASD = {asd:.1f}°, "
                                       f"{int((~keep).sum())} VGP(s) rejected")
            window.statusBar().showMessage(_("Vandamme cut-off {A}° (ASD {asd}°): {n} of {total} VGPs rejected").format(
                A=f"{A:.1f}", asd=f"{asd:.1f}", n=int((~keep).sum()), total=len(d)), 12000)
            return made[0] if made else None
        if action == "pm_split":
            m = d.polarity_mask()
            return window.ctl.split_item(item, [(_("mode 1"), np.flatnonzero(m)), (_("mode 2"), np.flatnonzero(~m))],
                                       "split by polarity (angle to the principal direction)")
        if action == "pm_add_fold":
            lyr = item.layer("pm_fold") or Layer("pm_fold", FoldTestStyle(), True)
            if lyr not in item.layers:
                window.ctl.add_layer(item, lyr)
            elif not lyr.visible:
                lyr.visible = True  # checked = included in the Statistics report
                window.ctl.notify_structure()
            window.ctl.set_current(item, lyr)
            window.show_panel("paleomag")
            return lyr
        if action == "pm_add_reversal":
            lyr = item.layer("pm_reversal") or Layer("pm_reversal", ReversalStyle(), True)
            if lyr not in item.layers:
                window.ctl.add_layer(item, lyr)
            elif not lyr.visible:
                lyr.visible = True  # checked = included in the Statistics report
                window.ctl.notify_structure()
            window.ctl.set_current(item, lyr)
            window.show_panel("paleomag")
            return lyr
        if action == "ams_groups":
            if not d.groups:
                raise ValueError(_("these specimens have no sample/site names"))
            names = list(dict.fromkeys(d.groups))
            return window.ctl.split_item(item, [(g, [i for i, x in enumerate(d.groups) if x == g]) for g in names],
                                       "split by sample/site")
    except ValueError as exc:
        QMessageBox.warning(window, _("Paleomagnetism"), str(exc))
        return None
    raise ValueError(f"unknown paleomagnetic action {action!r}")

