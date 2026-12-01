"""Opens OpenStereo 2 projects (.openstereo, the PyQt5 version, 2017-2021).

File > Open data… (or drag the file onto the window), or File > Import
OpenStereo 2 project…. Linked data files are looked for where the project
says, next to the project, in the sample data and wherever you point; packed
projects need nothing. Data are read the way OpenStereo 2 read them; plot
settings are mapped where 3.0 has an equivalent, and one report lists what
was skipped or changed.

Written by Arthur Endlein and contributors (2026), tested against OpenStereo
2's own code; contributed to OpenStereo and shipped with it since 3.0.0a39.

Files: legacy.py (the zip and its JSON, OS2 defaults), tables.py (data files,
including .xlsx), attitude.py (OS2's attitude notation), resolve.py (finding
linked files), convert.py (the mapping, no Qt), dialogs.py (Qt), this file
(wiring).
"""
from __future__ import annotations

import sys
import zipfile
import zlib
from pathlib import Path

from openstereo.i18n import N_, _

NAME = N_("OpenStereo 2 projects")
VERSION = "1.0"
API_VERSION = 1
DESCRIPTION = N_("Opens OpenStereo 2 (.openstereo) projects: datasets, faults, single elements and plot settings.")


def _extra_dirs() -> list[Path]:
    """Folders searched for linked data files that are not where the project says."""
    from importlib import resources

    from openstereo import registry as R
    exe = Path(sys.executable).resolve()
    dirs = [Path(str(resources.files("openstereo") / "resources" / "sample_data")),
            exe.parent.parent / "sample_data", exe.parent / "sample_data"]  # portable bundles
    dirs += [Path(sf.path) for sf in R.SAMPLE_FOLDERS]
    return [d for d in dirs if d.is_dir()]


def sniff(path, head) -> bool:
    """Any .openstereo file (a damaged one gets a clear message from open_project
    instead of the generic table import), or a zip holding project_data.json."""
    if Path(path).suffix.lower() == ".openstereo":
        return True
    from .legacy import is_legacy_project
    return is_legacy_project(path)


def locate_files(lp, project_path: Path, extra_dirs=()):
    """(files, missing): files = item index -> (bytes, file name);
    missing = stored path -> [item indices] of linked files not found."""
    from .legacy import packed_members
    from .resolve import resolve, stored_name
    files, missing = {}, {}
    members = packed_members(lp.items) if lp.packed else {}
    for i, it in enumerate(lp.items):
        if not it.path:
            continue
        if lp.packed:
            for m in (members.get(i), it.path, stored_name(it.path)):
                if m and m in lp.members:
                    try:
                        files[i] = (lp.read_member(m), stored_name(it.path))
                    except (zipfile.BadZipFile, OSError, EOFError, zlib.error):  # damaged member: look on disk
                        continue
                    break
            if i in files:
                continue
        p = resolve(it.path, project_path.parent, extra_dirs)
        if p is not None:
            try:
                files[i] = (p.read_bytes(), p.name)
                continue
            except OSError:
                pass
        missing.setdefault(it.path, []).append(i)
    return files, missing


def import_project(path, extra_dirs=None, found=None):
    """Qt-free import: (Project, Report, missing). ``found``: stored path ->
    file chosen by the user for missing data. Raises legacy.LegacyProjectError."""
    from .convert import convert
    from .legacy import read_project
    path = Path(path)
    lp = read_project(path)
    files, missing = locate_files(lp, path, _extra_dirs() if extra_dirs is None else extra_dirs)
    for k, p in (found or {}).items():
        raw = Path(p).read_bytes()
        for i in missing.pop(k, []):
            files[i] = (raw, Path(p).name)
    project, report = convert(lp, files)
    return project, report, missing


def open_project(window, path):
    """File > Open data / Import OpenStereo 2 project. Problems of the file get
    a message; unexpected errors reach the window's plugin-error report."""
    from PySide6.QtWidgets import QMessageBox
    from .convert import convert
    from .dialogs import MissingFilesDialog, ReportDialog, ask_replace_or_add
    from .legacy import LegacyProjectError, read_project

    path = Path(path)
    try:
        lp = read_project(path)
    except LegacyProjectError as exc:
        QMessageBox.warning(window, _("Import OpenStereo 2 project"), str(exc))
        return
    files, missing = locate_files(lp, path, _extra_dirs())
    if missing:
        names = {k: [lp.items[i].display_name for i in v] for k, v in missing.items()}
        dlg = MissingFilesDialog(names, window, start_dir=path.parent)
        if not dlg.exec():
            return
        for k, p in dlg.found.items():
            try:
                raw = Path(p).read_bytes()
            except OSError:
                continue
            for i in missing[k]:
                files[i] = (raw, Path(p).name)

    project, report = convert(lp, files)
    if not project.items:
        ReportDialog(_("Nothing imported"), report.text(), window).exec()
        return
    ctl = window.ctl
    mode = "replace"
    if ctl.project.items:
        mode = ask_replace_or_add(window)
        if mode is None:
            return
        if mode == "replace" and hasattr(window, "_confirm_discard") and \
                not window._confirm_discard(_("importing another project")):
            return
    if mode == "replace":  # as Controller.load_project; unsaved, so Save asks for an .osproj name
        ctl.project = project
        ctl.selection = {}
        ctl.current_item = ctl.current_layer = None
        ctl.structure_changed.emit()
        ctl.current_changed.emit()
        ctl.notify(modified=True)
    else:
        ctl.project.items.extend(project.items)
        report.note(_("Project"), _("added to the current project: its view settings (projection, hemisphere, "
                                    "grid, rotation) were not applied"))
        ctl.notify_structure()
    if hasattr(window, "_update_title"):
        window._update_title()
    if report.notes or report.skipped:
        ReportDialog(_("Imported {file}").format(file=path.name), report.text(), window).exec()
    elif hasattr(window, "statusBar"):
        window.statusBar().showMessage(_("Imported {file}: {n} item(s)").format(file=path.name, n=len(report.imported)),
                                       8000)


def import_dialog(window):
    from PySide6.QtWidgets import QFileDialog
    p, _f = QFileDialog.getOpenFileName(window, _("Import OpenStereo 2 project"), "",
                                        _("OpenStereo 2 projects (*.openstereo);;All files (*)"))
    if p:
        open_project(window, p)


def register(api):
    # priority above the shipped readers: this sniff is cheap and only claims .openstereo files
    api.file_reader("OpenStereo 2 project", sniff, open_project,
                    filter=N_("OpenStereo 2 projects (*.openstereo)"), priority=30)
    api.menu_action(N_("File"), N_("Import OpenStereo &2 project…"), import_dialog, order=20)
