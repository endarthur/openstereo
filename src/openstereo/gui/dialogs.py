"""Dialogs: data import (file or pasted text), rotation, merge, intersections."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QAbstractItemView,
)
from PySide6.QtCore import Qt

from ..core.io import Table, parse_table
from ..i18n import _
from ..importers import IMPORT_TYPES, ImportSpec, build_dataset, fault_line_misfit, guess_spec

PREVIEW_ROWS = 200


class ImportDialog(QDialog):
    """Choose how the columns of a table become a dataset."""

    def __init__(self, table: Table, name: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(_("Import data — {source}").format(source=table.source))
        self.resize(720, 560)
        self.table = table
        self.result_data = None
        self.spec = guess_spec(table)
        lay = QVBoxLayout(self)
        form = QFormLayout()
        self.name = QLineEdit(name)
        form.addRow(_("Dataset name"), self.name)
        self.kind = QComboBox()
        for k, t in IMPORT_TYPES.items():
            self.kind.addItem(_(t.label), k)
        self.kind.setCurrentIndex(list(IMPORT_TYPES).index(self.spec.kind))
        form.addRow(_("Data type"), self.kind)
        lay.addLayout(form)
        self.col_form = QFormLayout()
        lay.addLayout(self.col_form)
        delim = _("whitespace") if table.delimiter == "whitespace" else repr(table.delimiter)
        info = QLabel(_("{rows} rows, {columns} columns, delimiter: {delimiter}").format(
            rows=len(table.rows), columns=table.n_columns, delimiter=delim)
            + (_(", header detected") if table.header else ""))
        lay.addWidget(info)
        self.preview = QTableWidget()
        self.preview.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        names = table.column_names()
        self.preview.setColumnCount(len(names))
        self.preview.setHorizontalHeaderLabels(names)
        rows = table.rows[:PREVIEW_ROWS]
        self.preview.setRowCount(len(rows))
        self.preview.setVerticalHeaderLabels([str(n) for n in table.line_numbers[:PREVIEW_ROWS]])
        for i, r in enumerate(rows):
            for j, v in enumerate(r):
                self.preview.setItem(i, j, QTableWidgetItem(v))
        lay.addWidget(self.preview, 1)
        self.check = QLabel()
        self.check.setWordWrap(True)
        lay.addWidget(self.check)
        self.error = QLabel()
        self.error.setStyleSheet("color: #b2182b")
        self.error.setWordWrap(True)
        lay.addWidget(self.error)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.kind.currentIndexChanged.connect(self._kind_changed)
        self._combos: list[QComboBox] = []
        self._build_columns(self.spec.columns)

    def _kind_changed(self):
        self._build_columns(None)

    def _build_columns(self, cols):
        while self.col_form.rowCount():
            self.col_form.removeRow(0)
        kind = self.kind.currentData()
        fields = IMPORT_TYPES[kind].fields
        names = self.table.column_names()
        self._combos = []
        for i, f in enumerate(fields):
            cb = QComboBox()
            for j, n in enumerate(names):
                cb.addItem(n, j)
            default = cols[i] if cols and i < len(cols) else min(i, len(names) - 1)
            cb.setCurrentIndex(default)
            cb.currentIndexChanged.connect(self._update_check)
            self.col_form.addRow(_("{field} column").format(field=_(f)), cb)
            self._combos.append(cb)
        self._update_check()

    def _update_check(self):
        """For faults, show how far the slickenlines are from their planes
        with the chosen convention (they should lie on the planes)."""
        kind = self.kind.currentData()
        if kind not in ("faults", "faults_rhr"):
            self.check.setText("")
            return
        spec = ImportSpec(kind, [cb.currentData() for cb in self._combos])
        try:
            mean, mx = fault_line_misfit(self.table, spec)
        except ValueError as exc:
            self.check.setText(f"<span style='color:#b2182b'>{exc}</span>")
            return
        other = "faults_rhr" if kind == "faults" else "faults"
        try:
            mean_o = fault_line_misfit(self.table, ImportSpec(other, spec.columns))[0]
        except ValueError:
            mean_o = float("inf")
        msg = _("Slickenline–plane misfit with this convention: mean {mean:.1f}°, max {max:.1f}°.").format(
            mean=mean, max=mx)
        if mean > 10.0:
            hint = (" " + _("With '{type}' the mean would be {mean:.1f}°.").format(
                type=_(IMPORT_TYPES[other].label), mean=mean_o) if mean_o < mean else "")
            msg = f"<span style='color:#b2182b'><b>{_('Check the columns:')}</b> {msg}{hint}</span>"
        self.check.setText(msg)

    def _accept(self):
        spec = ImportSpec(self.kind.currentData(), [cb.currentData() for cb in self._combos])
        try:
            self.result_data = build_dataset(self.table, spec)
        except ValueError as exc:
            self.error.setText(str(exc))
            return
        self.spec = spec
        self.accept()


class PasteDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(_("Paste data"))
        self.resize(420, 420)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(_("Paste or type measurements (one per line; columns separated by spaces, "
                               "tabs, commas or semicolons). Lines starting with # are ignored.")))
        self.text = QPlainTextEdit()
        self.text.setPlaceholderText("120 35\n135 40\n128 31")
        lay.addWidget(self.text, 1)
        self.error = QLabel()
        self.error.setStyleSheet("color: #b2182b")
        lay.addWidget(self.error)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.table = None

    def _accept(self):
        try:
            self.table = parse_table(self.text.toPlainText(), source="pasted data")
        except ValueError as exc:
            self.error.setText(str(exc))
            return
        self.accept()


def _spin(lo, hi, val, step=1.0, dec=1):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSingleStep(step)
    s.setValue(val)
    return s


class RotateDialog(QDialog):
    def __init__(self, item_name: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(_("Rotate — {name}").format(name=item_name))
        form = QFormLayout(self)
        form.addRow(QLabel(_("Rigid rotation about an axis (right-hand rule: looking down the axis, "
                             "positive angles are clockwise).\nTilt correction: axis = bedding strike, "
                             "angle = bedding dip (try the opposite sign if needed).")))
        self.trend = _spin(0, 360, 0)
        self.plunge = _spin(0, 90, 0)
        self.angle = _spin(-360, 360, 0)
        form.addRow(_("Axis trend"), self.trend)
        form.addRow(_("Axis plunge"), self.plunge)
        form.addRow(_("Angle"), self.angle)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        form.addRow(bb)

    def values(self):
        return self.trend.value(), self.plunge.value(), self.angle.value()


class MergeDialog(QDialog):
    def __init__(self, items, parent=None):
        super().__init__(parent)
        self.setWindowTitle(_("Merge datasets"))
        self.resize(380, 360)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(_("Select two or more datasets of the same type:")))
        self.list = QListWidget()
        for it in items:
            li = QListWidgetItem(f"{it.name}  ({_(it.data_type.label)}, n={len(it.data)})")
            li.setData(Qt.ItemDataRole.UserRole, it)
            li.setFlags(li.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            li.setCheckState(Qt.CheckState.Unchecked)
            self.list.addItem(li)
        lay.addWidget(self.list, 1)
        self.name = QLineEdit(_("merged"))
        lay.addWidget(QLabel(_("Name of the new dataset:")))
        lay.addWidget(self.name)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def selected(self):
        return [self.list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.list.count())
                if self.list.item(i).checkState() == Qt.CheckState.Checked]


class IntersectionDialog(QDialog):
    """Choose one dataset (all pairs within it) or two (every row of the first
    with every row of the second) for :func:`core.transforms.intersections`."""

    SAME = None  # second-combo entry for "within the first dataset"

    def __init__(self, items, current, min_angle: float, parent=None):
        from ..core.transforms import INTERSECTION_GEOMETRY
        super().__init__(parent)
        self.setWindowTitle(_("Intersections"))
        self.items = [it for it in items if it.data.kind in INTERSECTION_GEOMETRY]
        form = QFormLayout(self)
        form.addRow(QLabel(_("Planes × planes give their intersection lines (β axes);\n"
                             "lines × lines give the plane containing both.\n"
                             "Fault datasets count as their fault planes.")))
        self.first = QComboBox()
        self.second = QComboBox()
        self.second.addItem(_("(same dataset: all pairs within it)"), self.SAME)
        for it in self.items:
            label = f"{it.name}  ({_(it.data_type.label)}, n={len(it.data)})"
            self.first.addItem(label, it)
            self.second.addItem(label, it)
        if current in self.items:
            self.first.setCurrentIndex(self.items.index(current))
        self.min_angle = _spin(0.1, 89.9, min_angle, step=1.0)
        self.min_angle.setToolTip(_("Pairs closer than this to parallel are skipped: "
                                    "their intersection is undefined or unstable"))
        self.name = QLineEdit()
        form.addRow(_("Dataset"), self.first)
        form.addRow(_("Intersect with"), self.second)
        form.addRow(_("Minimum angle between pair"), self.min_angle)
        form.addRow(_("Name of the new dataset"), self.name)
        self.first.currentIndexChanged.connect(self._update_name)
        self.second.currentIndexChanged.connect(self._update_name)
        self._update_name()
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        form.addRow(bb)

    def _update_name(self):
        a, b = self.first.currentData(), self.second.currentData()
        if a is None:
            return
        self.name.setText(_("{name} [intersections]").format(name=a.name) if b is None or b is a
                          else _("{a} × {b} [intersections]").format(a=a.name, b=b.name))

    def values(self):
        """(first item, second item or None for pairs within the first, minimum angle, name)."""
        a, b = self.first.currentData(), self.second.currentData()
        return a, (None if b is a else b), self.min_angle.value(), self.name.text().strip()


def default_name(path: str | Path) -> str:
    return Path(path).stem
