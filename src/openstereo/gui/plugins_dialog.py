"""Help > Plugins: what is installed, what each plugin adds, errors, and
which plugins to load (applies at the next start)."""
from __future__ import annotations

import html

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTextBrowser,
    QVBoxLayout,
)

from ..plugin_loader import plugin_dirs, user_plugin_dir

STATUS = {"loaded": "loaded", "disabled": "disabled", "error": "ERROR", "shadowed": "not loaded (duplicate name)"}


class PluginsDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.setWindowTitle("Plugins")
        self.resize(820, 520)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Plugins are Python files (or folders) in the plugin folders. Untick a plugin to "
                             "stop loading it; changes apply when OpenStereo starts again.\n"
                             "Plugins run with your permissions: install only plugins you trust."))
        split = QSplitter(Qt.Orientation.Horizontal)
        self.list = QListWidget()
        self.info = QTextBrowser()
        self.info.setOpenExternalLinks(False)
        split.addWidget(self.list)
        split.addWidget(self.info)
        split.setSizes([280, 540])
        lay.addWidget(split, 1)
        self._initial = set(window.disabled_plugins())
        for p in window.plugins:
            it = QListWidgetItem(f"{p.title or p.name}  —  {STATUS.get(p.status, p.status)}")
            it.setData(Qt.ItemDataRole.UserRole, p)
            if p.status in ("loaded", "disabled", "error"):
                it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                it.setCheckState(Qt.CheckState.Unchecked if p.name in self._initial else Qt.CheckState.Checked)
            self.list.addItem(it)
        self.list.currentItemChanged.connect(lambda cur, _prev: self._show(cur))
        if self.list.count():
            self.list.setCurrentRow(0)
        else:
            self._show(None)
        row = QHBoxLayout()
        folder = QPushButton("Open my plugin folder")
        folder.setToolTip(str(user_plugin_dir()))
        folder.clicked.connect(self._open_folder)
        row.addWidget(folder)
        row.addStretch(1)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        row.addWidget(bb)
        lay.addLayout(row)

    def _show(self, it):
        dirs = "".join(f"<li>{html.escape(str(d))} <small>({o}{'' if d.is_dir() else ', does not exist'})</small></li>"
                       for d, o in plugin_dirs())
        folders = f"<p><b>Plugin folders</b> (searched in this order):</p><ul>{dirs}</ul>"
        if it is None:
            self.info.setHtml("<p>No plugins found.</p>" + folders)
            return
        p = it.data(Qt.ItemDataRole.UserRole)
        out = [f"<h3>{html.escape(p.title or p.name)} <small>{html.escape(p.version)}</small></h3>"]
        if p.description:
            out.append(f"<p>{html.escape(p.description)}</p>")
        out.append(f"<p><small>{html.escape(str(p.path))} ({p.origin}); module "
                   f"openstereo_plugins.{html.escape(p.name)}</small></p>")
        if p.status == "loaded":
            rows = "".join(f"<li><b>{html.escape(k)}</b>: {html.escape(', '.join(v))}</li>"
                           for k, v in p.contributes.items())
            out.append(f"<p>Adds:</p><ul>{rows}</ul>" if rows else "<p>Adds nothing.</p>")
        elif p.status == "disabled":
            out.append("<p>Not loaded (disabled).</p>")
        if p.error:
            out.append(f"<pre style='color:#b2182b'>{html.escape(p.error)}</pre>")
        self.info.setHtml("".join(out) + folders)

    def disabled(self) -> set:
        out = set()
        for i in range(self.list.count()):
            it = self.list.item(i)
            p = it.data(Qt.ItemDataRole.UserRole)
            if it.flags() & Qt.ItemFlag.ItemIsUserCheckable and it.checkState() == Qt.CheckState.Unchecked:
                out.add(p.name)
        return out

    def _accept(self):
        new = self.disabled()
        if new != self._initial:
            self.window.settings.setValue("plugins/disabled", sorted(new))
            self.window.settings.sync()
            r = QMessageBox.question(self, "Plugins", "The plugin choice applies when OpenStereo starts. Restart now?")
            self.accept()
            if r == QMessageBox.StandardButton.Yes:
                self.window.restart()
            return
        self.accept()

    def _open_folder(self):
        d = user_plugin_dir()
        d.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(d)))
