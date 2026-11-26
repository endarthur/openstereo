"""Dialogs: data import (file or pasted text), rotation, merge, intersections, automatic sets."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox,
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
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QAbstractItemView,
)
from PySide6.QtCore import Qt

from ..core.io import Table, parse_table
from ..i18n import N_, _
from ..importers import (DEFAULT_MAX_MISFIT, FAULT_KINDS, IMPORT_TYPES, ImportSpec, build_dataset,
                         fault_line_misfit, guess_spec, rejected_faults)

PREVIEW_ROWS = 200
DELIMITER_LABELS = {"whitespace": N_("spaces or tabs"), "\t": N_("tab"), ",": N_("comma"), ";": N_("semicolon")}


class ImportDialog(QDialog):
    """Choose how the columns of a table become a dataset.

    ``reload(delimiter=, header=, sheet=) -> Table`` re-reads the source with
    other reading options (delimiter, header row, worksheet); without it those
    options are not offered."""

    def __init__(self, table: Table, name: str, parent=None, reload=None):
        super().__init__(parent)
        self.setWindowTitle(_("Import data — {source}").format(source=table.source))
        self.resize(720, 600)
        self.table = table
        self._reload = reload
        self.result_data = None
        self.spec = guess_spec(table)
        lay = QVBoxLayout(self)
        form = QFormLayout()
        self.name = QLineEdit(name)
        form.addRow(_("Dataset name"), self.name)
        # reading options
        self.sheet = self.delimiter = self.header = None
        if reload is not None:
            if table.sheets:
                self.sheet = QComboBox()
                for sh in table.sheets:
                    self.sheet.addItem(sh, sh)
                self.sheet.setCurrentIndex(max(0, self.sheet.findData(table.sheet)))
                self.sheet.currentIndexChanged.connect(self._reread)
                form.addRow(_("Worksheet"), self.sheet)
            else:
                self.delimiter = QComboBox()
                self.delimiter.addItem(_("automatic"), None)
                for key, label in DELIMITER_LABELS.items():
                    self.delimiter.addItem(_(label), key)
                self.delimiter.currentIndexChanged.connect(self._reread)
                form.addRow(_("Column delimiter"), self.delimiter)
            self.header = QComboBox()
            self.header.addItem(_("automatic"), None)
            self.header.addItem(_("yes"), True)
            self.header.addItem(_("no"), False)
            self.header.currentIndexChanged.connect(self._reread)
            form.addRow(_("First row is a header"), self.header)
        self.kind = QComboBox()
        for k, t in IMPORT_TYPES.items():
            self.kind.addItem(_(t.label), k)
        self.kind.setCurrentIndex(list(IMPORT_TYPES).index(self.spec.kind))
        form.addRow(_("Data type"), self.kind)
        lay.addLayout(form)
        self.col_form = QFormLayout()
        lay.addLayout(self.col_form)
        self.misfit = _spin(0.5, 89.0, DEFAULT_MAX_MISFIT, 1.0, 1)
        self.misfit.setSuffix("°")
        self.misfit.setToolTip(_("Faults whose slickenline is farther than this from the plane are left out "
                                 "(the slickenline of the others is projected onto the plane)"))
        self.misfit.valueChanged.connect(self._update_check)
        self.misfit_row = QFormLayout()
        self.misfit_row.addRow(_("Max. slickenline–plane angle"), self.misfit)
        lay.addLayout(self.misfit_row)
        self.info = QLabel()
        lay.addWidget(self.info)
        self.preview = QTableWidget()
        self.preview.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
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
        self._show_table()
        self._build_columns(self.spec.columns)

    # ------------------------------------------------------------ table
    def _show_table(self):
        table = self.table
        if table.sheet is not None:
            how = _("worksheet {sheet}").format(sheet=table.sheet)
        else:
            how = _("delimiter: {delimiter}").format(
                delimiter=_(DELIMITER_LABELS[table.delimiter]) if table.delimiter in DELIMITER_LABELS else table.delimiter)
        self.info.setText(_("{rows} rows, {columns} columns, {how}").format(
            rows=len(table.rows), columns=table.n_columns, how=how)
            + (_(", header detected") if table.header else ""))
        names = table.column_names()
        self.preview.clear()
        self.preview.setColumnCount(len(names))
        self.preview.setHorizontalHeaderLabels(names)
        rows = table.rows[:PREVIEW_ROWS]
        self.preview.setRowCount(len(rows))
        self.preview.setVerticalHeaderLabels([str(n) for n in table.line_numbers[:PREVIEW_ROWS]])
        for i, r in enumerate(rows):
            for j, v in enumerate(r):
                self.preview.setItem(i, j, QTableWidgetItem(v))

    def _reread(self):
        kw = {"header": self.header.currentData()}
        if self.sheet is not None:
            kw["sheet"] = self.sheet.currentData()
        if self.delimiter is not None:
            kw["delimiter"] = self.delimiter.currentData()
        try:
            table = self._reload(**kw)
        except (OSError, ValueError) as exc:
            self.error.setText(str(exc))
            return
        self.error.setText("")
        self.table = table
        self._show_table()
        self.spec = guess_spec(table)
        self.kind.blockSignals(True)
        self.kind.setCurrentIndex(list(IMPORT_TYPES).index(self.spec.kind))
        self.kind.blockSignals(False)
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
        self.misfit_row.setRowVisible(0, kind in FAULT_KINDS)
        self._update_check()

    def _current_spec(self) -> ImportSpec:
        kind = self.kind.currentData()
        return ImportSpec(kind, [cb.currentData() for cb in self._combos],
                          self.misfit.value() if kind in FAULT_KINDS else None)

    def _update_check(self):
        """For faults, show how far the slickenlines are from their planes
        with the chosen convention (they should lie on the planes), and which
        faults are left out."""
        spec = self._current_spec()
        if spec.kind not in FAULT_KINDS:
            self.check.setText("")
            return
        try:
            mean, mx = fault_line_misfit(self.table, spec)
            rejected = rejected_faults(self.table, spec)
        except ValueError as exc:
            self.check.setText(f"<span style='color:#b2182b'>{exc}</span>")
            return
        other = "faults_rhr" if spec.kind == "faults" else "faults"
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
        if rejected:
            unit = _("rows") if self.table.sheet is not None else _("lines")
            where = ", ".join(str(n) for n in rejected[:30]) + (" …" if len(rejected) > 30 else "")
            msg += "<br>" + _("{n} of {total} faults left out (slickenline more than {angle:g}° from the plane), "
                              "{unit} {where}").format(n=len(rejected), total=len(self.table.rows),
                                                      angle=spec.max_misfit, unit=unit, where=where)
        try:
            codes = {c.strip().lower() for c in self.table.str_column(spec.columns[4], missing="")}
        except ValueError:
            codes = set()
        if "l" in codes and "r" in codes:
            msg += "<br>" + _("Note: both L and R appear as sense codes. L is read as sinistral but R as "
                              "reverse (not dextral; use D for dextral).")
        self.check.setText(msg)

    def _accept(self):
        spec = self._current_spec()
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
            text = self.text.toPlainText()
            self.reload = lambda delimiter=None, header=None, sheet=None: parse_table(
                text, source="pasted data", delimiter=delimiter, header=header)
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


def auto_sets_message(sug, n_total: int, sampling_line=None, max_weight: float | None = None) -> str:
    """Text of the automatic-sets dialog for a clustering.KSuggestion."""
    from ..core.orientation import vector_to_line
    lines = [_("Suggested number of sets: BIC of mixtures of Watson distributions with a uniform "
               "background (seed 0).")]
    if sug.k == 0:
        lines.append(_("BIC suggests no sets: the measurements are not distinguishable from a uniform "
                       "distribution (no preferred orientation)."))
    else:
        lines.append(_("BIC suggests {k}.").format(k=sug.k))
        if sug.background >= 0.05:
            lines.append(_("About {pct:.0f}% of the measurements belong to a uniform background in that "
                           "model.").format(pct=100.0 * sug.background))
    if sampling_line is not None:
        lines.append(_("Terzaghi weights: sampling line {trend:03.0f}/{plunge:02.0f}, maximum weight {w:g}.").format(
            trend=sampling_line[0], plunge=sampling_line[1], w=max_weight))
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


class AutoSetsDialog(QDialog):
    """Automatic sets: method, number of sets (with the suggestion), Terzaghi
    weights. ``suggest(sampling_line, max_weight)`` returns a
    clustering.KSuggestion; it runs once on opening and again on request."""

    METHODS = [("fuzzy", N_("Fuzzy k-means (Hammah & Curran 1998)")),  # chronological order
               ("watson", N_("Watson mixture with a uniform background (Peel et al. 2001)"))]

    def __init__(self, item_name: str, n: int, allow_terzaghi: bool, suggest, defaults: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle(_("Automatic sets — {name}").format(name=item_name))
        self.n, self.suggest = n, suggest
        form = QFormLayout(self)
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.message.setMinimumWidth(460)
        form.addRow(self.message)
        self.method = QComboBox()
        for key, label in self.METHODS:
            self.method.addItem(_(label), key)
        self.method.setCurrentIndex([k for k, _l in self.METHODS].index("watson"))
        self.method.setToolTip(_("Watson mixture: sets of Watson distribution plus a uniform background for "
                                 "scattered measurements, which go to a separate dataset.\n"
                                 "Fuzzy k-means: every measurement belongs to every set in some degree; those "
                                 "without a clear set go to a separate dataset."))
        form.addRow(_("Method"), self.method)
        self.k = QSpinBox()
        self.k.setRange(1, n)
        form.addRow(_("Number of sets"), self.k)
        self.m = _spin(1.1, 5.0, defaults["m"], step=0.1, dec=2)
        self.m.setToolTip(_("Fuzziness exponent: 2 is the usual choice; close to 1 the memberships become "
                            "all-or-nothing, as in k-means"))
        self.min_membership = _spin(0.0, 1.0, defaults["min_membership"], step=0.05, dec=2)
        self.min_membership.setToolTip(_("Measurements whose largest membership is below this are left as "
                                         "ambiguous"))
        form.addRow(_("Fuzziness (m)"), self.m)
        form.addRow(_("Minimum membership"), self.min_membership)
        self.terzaghi = QCheckBox(_("Terzaghi weights (planes sampled along a line)"))
        self.terzaghi.setEnabled(allow_terzaghi)
        self.terzaghi.setToolTip(_("Weight 1/|cos δ|, δ = angle between the pole and the scanline or borehole: "
                                   "corrects the under-sampling of planes oblique to the line (Terzaghi 1965)")
                                 if allow_terzaghi else _("Only for planes and fault planes"))
        form.addRow(self.terzaghi)
        self.trend = _spin(0, 360, 0)
        self.plunge = _spin(0, 90, 0)
        self.max_weight = _spin(1.0, 100.0, defaults["max_weight"], step=1.0)
        self.max_weight.setToolTip(_("Cap on the weights: planes nearly parallel to the line would otherwise "
                                     "get unbounded weights"))
        form.addRow(_("Sampling line trend"), self.trend)
        form.addRow(_("Sampling line plunge"), self.plunge)
        form.addRow(_("Maximum weight"), self.max_weight)
        self.again = QPushButton(_("Suggest again with these weights"))
        self.again.clicked.connect(self.update_suggestion)
        form.addRow(self.again)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        form.addRow(bb)
        self.method.currentIndexChanged.connect(self._enable)
        self.terzaghi.toggled.connect(self._enable)
        self._enable()
        self.update_suggestion()

    def _enable(self):
        fuzzy = self.method.currentData() == "fuzzy"
        self.m.setEnabled(fuzzy)
        self.min_membership.setEnabled(fuzzy)
        on = self.terzaghi.isChecked()
        for w in (self.trend, self.plunge, self.max_weight, self.again):
            w.setEnabled(on)

    def sampling_line(self):
        return (self.trend.value(), self.plunge.value()) if self.terzaghi.isChecked() else None

    def update_suggestion(self):
        line = self.sampling_line()
        sug = self.suggest(line, self.max_weight.value())
        self.k.setValue(max(sug.k, 1))
        self.message.setText(auto_sets_message(sug, self.n, line, self.max_weight.value()))

    def values(self) -> dict:
        return {"method": self.method.currentData(), "k": self.k.value(), "sampling_line": self.sampling_line(),
                "max_weight": self.max_weight.value(), "m": self.m.value(),
                "min_membership": self.min_membership.value()}
