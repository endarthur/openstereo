"""Qt side: locating missing data files, replace-or-add, and the import report."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout, QHeaderView, QLabel,
                               QMessageBox, QPlainTextEdit, QPushButton, QTableWidget, QTableWidgetItem,
                               QVBoxLayout)

from openstereo.i18n import _

from .resolve import search_folder, stored_name


class MissingFilesDialog(QDialog):
    """One row per missing data source (several items may share a file):
    Browse… to point at it, or leave it unresolved to skip those items."""

    def __init__(self, missing: dict, parent=None, start_dir=None):
        """``missing``: stored path -> list of item names using it."""
        super().__init__(parent)
        self.start_dir = str(start_dir or "")
        self.setWindowTitle(_("OpenStereo 2 project — missing data files"))
        self.resize(820, 360)
        self.missing = missing
        self.found: dict[str, Path] = {}
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(_("Some data files of this project were not found. Point to them (Browse…, or "
                               "double-click a row), search a folder, or import without them: their datasets "
                               "(and faults built on them) are skipped and listed in the report.")))
        self.table = QTableWidget(len(missing), 3, self)
        self.table.setHorizontalHeaderLabels([_("Items"), _("Stored path"), _("Found at")])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.keys = list(missing)
        for r, k in enumerate(self.keys):
            self.table.setItem(r, 0, QTableWidgetItem(", ".join(missing[k])))
            self.table.setItem(r, 1, QTableWidgetItem(k))
            self.table.setItem(r, 2, QTableWidgetItem(_("— skip —")))
        self.table.cellDoubleClicked.connect(lambda r, _c: self.browse(r))
        lay.addWidget(self.table)
        row = QHBoxLayout()
        b = QPushButton(_("Browse…"))
        b.clicked.connect(lambda: self.browse(self.table.currentRow()))
        row.addWidget(b)
        b = QPushButton(_("Search folder…"))
        b.clicked.connect(self.search)
        row.addWidget(b)
        b = QPushButton(_("Skip selected"))
        b.clicked.connect(self.skip_selected)
        row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText(_("Import"))
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def _set(self, r: int, p: Path | None):
        k = self.keys[r]
        if p is None:
            self.found.pop(k, None)
        else:
            self.found[k] = p
        self.table.item(r, 2).setText(str(p) if p else _("— skip —"))

    def browse(self, r: int):
        if not self.keys:
            return
        if r < 0:
            r = 0
        k = self.keys[r]
        p, _f = QFileDialog.getOpenFileName(self, _("Data file for {items} ({file})").format(
            items=", ".join(self.missing[k]), file=stored_name(k)),
                                            self.start_dir)
        if p:
            self._set(r, Path(p))
            self.search(Path(p).parent, quiet=True)  # files that moved together

    def search(self, folder=None, quiet=False):
        if folder is None:
            folder = QFileDialog.getExistingDirectory(self, _("Search for the missing files in"), self.start_dir)
            if not folder:
                return
        names = {stored_name(k) for k in self.keys if k not in self.found}
        hits = search_folder(Path(folder), names)
        for r, k in enumerate(self.keys):
            if k not in self.found and stored_name(k) in hits:
                self._set(r, hits[stored_name(k)])
        if not quiet and not hits:
            QMessageBox.information(self, _("Search"), _("None of the missing files are in that folder."))

    def skip_selected(self):
        for idx in self.table.selectionModel().selectedRows():
            self._set(idx.row(), None)


def ask_replace_or_add(parent) -> str | None:
    box = QMessageBox(QMessageBox.Icon.Question, _("Import OpenStereo 2 project"),
                      _("Replace the current project with the imported one, or add its datasets to it?"),
                      parent=parent)
    rep = box.addButton(_("Replace"), QMessageBox.ButtonRole.AcceptRole)
    add = box.addButton(_("Add to current"), QMessageBox.ButtonRole.ActionRole)
    box.addButton(QMessageBox.StandardButton.Cancel)
    box.exec()
    return {rep: "replace", add: "add"}.get(box.clickedButton())


class ReportDialog(QDialog):
    def __init__(self, title: str, text: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(720, 420)
        lay = QVBoxLayout(self)
        ed = QPlainTextEdit(text, self)
        ed.setReadOnly(True)
        lay.addWidget(ed)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok)
        copy = bb.addButton(_("Copy"), QDialogButtonBox.ButtonRole.ActionRole)
        copy.clicked.connect(lambda: QGuiApplication.clipboard().setText(text))
        bb.accepted.connect(self.accept)
        lay.addWidget(bb)
