"""Property editor generated from dataclass field metadata.

Each style dataclass in :mod:`openstereo.project` declares, per field, a
label and a widget kind ("color", "float", "int", "bool", "choice",
"choice_float", "text"). This module turns that into a form, so new options
need no GUI code.
"""
from __future__ import annotations

from dataclasses import fields

from ..i18n import _
from ..project import apply_color, dataset_color

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor
from shiboken6 import isValid
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)


class ColorButton(QPushButton):
    colorChanged = Signal(str)

    def __init__(self, color: str, parent=None):
        super().__init__(parent)
        self.setFixedWidth(70)
        self._color = color
        self._update()
        self.clicked.connect(self._pick)

    def _update(self):
        self.setText(self._color)
        c = QColor(self._color)
        fg = "#000000" if c.lightness() > 128 else "#ffffff"
        self.setStyleSheet(f"background-color: {self._color}; color: {fg}; border: 1px solid #888; padding: 2px;")

    def _pick(self):
        c = QColorDialog.getColor(QColor(self._color), self, _("Choose colour"))
        if c.isValid():
            self._color = c.name()
            self._update()
            self.colorChanged.emit(self._color)


def build_form(obj, on_change, parent=None) -> QWidget:
    """Form widget editing dataclass ``obj`` in place; ``on_change(name)`` is
    called after each edit."""
    w = QWidget(parent)
    form = QFormLayout(w)
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
    for f in fields(obj):
        meta = f.metadata
        kind = meta.get("widget")
        if not kind:
            continue
        label = _(meta["label"]) if "label" in meta else f.name  # labels are marked by opt()
        value = getattr(obj, f.name)
        name = f.name

        def setter(v, name=name):
            setattr(obj, name, v)
            on_change(name)

        if kind == "color":
            ed = ColorButton(value)
            ed.colorChanged.connect(setter)
        elif kind == "float":
            ed = QDoubleSpinBox()
            ed.setDecimals(3 if meta.get("step", 1) < 0.1 else 2 if meta.get("step", 1) < 1 else 1)
            ed.setRange(meta.get("min", -1e9), meta.get("max", 1e9))
            ed.setSingleStep(meta.get("step", 1.0))
            ed.setValue(float(value))
            ed.setKeyboardTracking(False)
            ed.valueChanged.connect(lambda v, s=setter: s(float(v)))
        elif kind == "int":
            ed = QSpinBox()
            ed.setRange(int(meta.get("min", -2**31)), int(min(meta.get("max", 2**31 - 1), 2**31 - 1)))
            ed.setValue(int(value))
            ed.setKeyboardTracking(False)
            ed.valueChanged.connect(lambda v, s=setter: s(int(v)))
        elif kind == "bool":
            ed = QCheckBox()
            ed.setChecked(bool(value))
            ed.toggled.connect(lambda v, s=setter: s(bool(v)))
        elif kind in ("choice", "choice_float"):
            ed = QComboBox()
            ed.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            ed.setMinimumContentsLength(6)
            choices = meta["choices"]
            keys = list(choices)
            for k in keys:
                ed.addItem(_(str(choices[k])), k)
            if value in keys:
                ed.setCurrentIndex(keys.index(value))
            # a narrow panel cuts long choices: the list opens at full width
            # and the tooltip shows the whole current choice (a36 report)
            ed.view().setMinimumWidth(ed.view().sizeHintForColumn(0) + 24)
            ed.setToolTip(ed.currentText())
            ed.currentIndexChanged.connect(lambda _i, e=ed: e.setToolTip(e.currentText()))
            conv = float if kind == "choice_float" else (lambda x: x)
            ed.currentIndexChanged.connect(lambda i, e=ed, s=setter, c=conv: s(c(e.itemData(i))))
        elif kind == "text":
            ed = QLineEdit(str(value))
            ed.editingFinished.connect(lambda e=None, ed=ed, s=setter: s(ed.text()))
        else:
            raise ValueError(f"unknown widget kind {kind!r} for field {name}")
        ed.setObjectName(name)
        form.addRow(label, ed)
    return w


class CollapsibleSection(QWidget):
    """Header button with an arrow; clicking it shows or hides the content.
    Any number of sections can be open at the same time."""

    toggled = Signal(bool)

    def __init__(self, title: str, content: QWidget, expanded: bool, parent=None):
        super().__init__(parent)
        self.header = QToolButton()
        self.header.setText(title)
        self.header.setCheckable(True)
        self.header.setChecked(expanded)
        self.header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.header.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.header.setStyleSheet("QToolButton { text-align: left; font-weight: bold; padding: 3px; }")
        self.content = content
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.header)
        lay.addWidget(content)
        self.header.toggled.connect(self.set_expanded)
        self.set_expanded(expanded)

    def set_expanded(self, on: bool):
        self.header.setArrowType(Qt.ArrowType.DownArrow if on else Qt.ArrowType.RightArrow)
        self.content.setVisible(on)
        if self.header.isChecked() != on:
            self.header.setChecked(on)
        self.toggled.emit(on)

    def is_expanded(self) -> bool:
        return self.header.isChecked()


class PropertyPanel(QScrollArea):
    """Graphical properties of the current dataset.

    Shows the dataset information, its name and a colour applied to all of
    its layers, followed by one collapsible page per layer (poles, great
    circles, contours, ...) with every style option of that layer. The page
    of the layer selected in the Layers panel is opened.
    """

    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self.ctl = controller
        self.setWidgetResizable(True)
        self._internal = False
        self.sections: list[CollapsibleSection] = []
        self.ctl.current_changed.connect(self.rebuild)
        self.ctl.structure_changed.connect(self.rebuild)
        self.rebuild()

    def rebuild(self):
        if self._internal:
            return
        ctl = self.ctl
        # Rebuilt for the same dataset and layer (e.g. after a method change):
        # keep the scroll position and the open sections. A different layer
        # (clicked in Layers): open that layer's section and scroll to it.
        same = (getattr(self, "_shown", None) == (id(ctl.current_item), id(ctl.current_layer))
                and ctl.current_item is not None)
        scroll = self.verticalScrollBar().value() if same else 0
        opened = ({id(sec.layer) for sec in self.sections if isValid(sec) and sec.is_expanded()}
                  if same else set())
        self._shown = (id(ctl.current_item), id(ctl.current_layer))
        box = QWidget()
        lay = QVBoxLayout(box)
        item, layer = ctl.current_item, ctl.current_layer
        self.sections = []
        if item is None or item not in ctl.project.items:
            lay.addWidget(QLabel(_("Select a dataset or a layer in the Layers panel\n"
                                   "(double-click or right-click → Properties).")))
            lay.addStretch(1)
            self.setWidget(box)
            return
        d = item.data
        lines = [f"<b>{item.name}</b>",
                 _("Type: {type} &nbsp; n = {n}").format(type=_(item.data_type.label), n=len(d))]
        if item.source.get("path"):
            lines.append(_("File: {path}").format(path=item.source["path"]))
        if item.source.get("parent"):
            lines.append(_("Subset of: {name}").format(name=item.source["parent"]))
        if item.source.get("operation"):
            lines.append(_("Created by: {operation}").format(operation=item.source["operation"]))
        lab = QLabel("<br>".join(lines))
        lab.setWordWrap(True)
        lab.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(lab)
        form = QFormLayout()
        name = QLineEdit(item.name)
        name.setObjectName("dataset_name")
        name.editingFinished.connect(lambda: ctl.rename(item, name.text()) if name.text() != item.name else None)
        form.addRow(_("Name"), name)
        cbtn = ColorButton(dataset_color(item))
        cbtn.setObjectName("dataset_color")
        cbtn.setToolTip(_("Apply one colour to all layers of this dataset"))

        def set_all(c):
            apply_color(item, c)
            ctl.notify_structure()

        cbtn.colorChanged.connect(set_all)
        form.addRow(_("Dataset colour"), cbtn)
        if item.kind in ("planes", "lines", "faults", "small_circles"):  # kinds with set windows
            from ..core.sets import OVERLAP
            ov = QComboBox()
            ov.setObjectName("set_overlap")
            for k, lab in OVERLAP.items():
                ov.addItem(_(lab), k)
            ov.setCurrentIndex(ov.findData(item.set_overlap))
            ov.setToolTip(_("How measurements inside overlapping set windows of different sets are assigned"))

            def set_overlap(_i, ov=ov):
                item.set_overlap = ov.currentData()
                ctl.notify()

            ov.currentIndexChanged.connect(set_overlap)
            form.addRow(_("Overlapping sets"), ov)
        lay.addLayout(form)
        if item.kind in ("planes", "faults"):
            tpage = build_form(item.traverse, lambda _n: ctl.notify())
            tsec = CollapsibleSection(_("Sampling traverse (Terzaghi weighting)"), tpage,
                                      expanded=item.traverse.kind != "none" and layer is None)
            tsec.layer = None
            lay.addWidget(tsec)

        for lyr in item.layers:
            page = build_form(lyr.style, lambda name, ly=lyr: self._changed(name, ly))
            title = lyr.display_label + lyr.target_suffix
            sec = CollapsibleSection(title, page, expanded=(id(lyr) in opened) if same else lyr is layer)
            sec.layer = lyr
            sec.toggled.connect(lambda on, it=item, ly=lyr: on and self._section_opened(it, ly))
            lay.addWidget(sec)
            self.sections.append(sec)
        lay.addStretch(1)
        if same:
            self.setUpdatesEnabled(False)  # repaint only once the old position is restored
        self.setWidget(box)
        if same:
            def restore():
                self.verticalScrollBar().setValue(scroll)
                self.setUpdatesEnabled(True)
            QTimer.singleShot(0, restore)
        elif layer is not None:
            target = next((sec for sec in self.sections if sec.layer is layer), None)
            if target is not None:
                # the panel may be rebuilt again before the timer fires
                def show_section():
                    if isValid(target):
                        self.ensureWidgetVisible(target, 0, 0)
                        self.horizontalScrollBar().setValue(0)  # wide sections must not scroll sideways
                QTimer.singleShot(0, show_section)

    def _changed(self, name: str, layer):
        if not layer.visible:
            # editing a hidden layer: show it, otherwise the change has no visible effect
            layer.visible = True
            self.ctl.status.emit(_("Layer '{name}' switched on").format(name=layer.display_label))
            QTimer.singleShot(0, self._relabel)
        elif name in ("method", "set_name", "trend1", "plunge1", "trend2", "plunge2", "long_arc"):
            # the method is part of the layer's name: update the tree and the
            # section titles after the combo box has finished emitting its signal,
            # without rebuilding this panel (no flicker, scroll position kept)
            QTimer.singleShot(0, self._relabel)
        else:
            self.ctl.notify()

    def _relabel(self):
        self._internal = True
        try:
            self.ctl.notify_structure()  # layer tree rebuild + redraw; this panel is skipped
        finally:
            self._internal = False
        for sec in self.sections:
            if not isValid(sec):
                continue
            lyr = sec.layer
            sec.header.setText(lyr.display_label + lyr.target_suffix)

    def reveal(self, layer):
        """Open the section of ``layer`` (if shown) and scroll to it."""
        sec = next((x for x in self.sections if isValid(x) and x.layer is layer), None)
        if sec is None:
            return
        if not sec.is_expanded():
            sec.set_expanded(True)
        QTimer.singleShot(0, lambda: self.ensureWidgetVisible(sec, 0, 0))

    def _section_opened(self, item, layer):
        self._internal = True
        try:
            self.ctl.set_current(item, layer)
            self._shown = (id(item), id(layer))
        finally:
            self._internal = False


class ViewPanel(QScrollArea):
    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self.ctl = controller
        self.setWidgetResizable(True)
        self.ctl.structure_changed.connect(self.rebuild)
        self.rebuild()

    def rebuild(self):
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.addWidget(build_form(self.ctl.project.view, lambda _n: self.ctl.notify()))
        lay.addStretch(1)
        self.setWidget(box)
