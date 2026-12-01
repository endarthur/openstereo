"""Focal mechanisms tab: beach balls, Kaverina and Hudson diagrams, Kagan comparison."""
from __future__ import annotations

import numpy as np
from matplotlib.path import Path as MplPath
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QComboBox, QLabel

from openstereo.gui.plot_widgets import EXPORT_TIP, PlotPanel, export_figure
from openstereo.i18n import _


class FocalPanel(PlotPanel):
    """Beach balls of a focal-mechanism dataset, or its Kaverina classification diagram."""

    def __init__(self, controller, parent=None):
        super().__init__(controller, parent)
        from PySide6.QtWidgets import QSpinBox
        from .plot import FocalRenderer
        self.renderer = FocalRenderer(self.canvas.figure)
        self.item_combo = QComboBox()
        self.item_combo.setMinimumWidth(220)
        self.view_combo = QComboBox()
        self.view_combo.addItem(_("Beach balls"), "balls")
        self.view_combo.addItem(_("Classification (Kaverina diagram)"), "kaverina")
        self.view_combo.addItem(_("Source type (Hudson diagram)"), "hudson")
        self.view_combo.addItem(_("Compare solutions (Kagan angle)"), "kagan")
        self.tensor_combo = QComboBox()
        self.tensor_combo.addItem(_("Moment tensor"), "full")
        self.tensor_combo.addItem(_("Double couple"), "dc")
        self.color_combo = QComboBox()
        self.color_combo.addItem(_("Colour by class"), "class")
        self.color_combo.addItem(_("Colour by stress regime (WSM)"), "wsm")
        self.color_combo.addItem(_("Colour by Kagan cluster"), "cluster")
        self.color_combo.addItem(_("Single colour"), "single")
        from PySide6.QtWidgets import QDoubleSpinBox
        self.cluster_deg = QDoubleSpinBox()
        self.cluster_deg.setRange(5.0, 90.0)
        self.cluster_deg.setSingleStep(5.0)
        self.cluster_deg.setValue(30.0)
        self.cluster_deg.setPrefix(_("cluster ≤ "))
        self.cluster_deg.setSuffix("°")
        self.cluster_deg.setToolTip(_("Average-linkage clustering: clusters merge while their mean Kagan angle is "
                                      "below this value"))
        self.sort_combo = QComboBox()
        for k, lab in (("time", _("by time")), ("mw", _("by magnitude")), ("depth", _("by depth"))):
            self.sort_combo.addItem(lab, k)
        self.cols = QSpinBox()
        self.cols.setRange(2, 20)
        self.cols.setValue(8)
        self.cols.setPrefix(_("columns "))
        self.page = QSpinBox()
        self.page.setRange(1, 1)
        self.page.setPrefix(_("page "))
        for w in (self.item_combo, self.view_combo, self.tensor_combo, self.color_combo, self.sort_combo):
            w.currentIndexChanged.connect(lambda _i: self._draw())
        for w in (self.cols, self.page, self.cluster_deg):
            w.valueChanged.connect(lambda _v: self._draw())
        for w in (QLabel(_(" Dataset: ")), self.item_combo, self.view_combo, self.tensor_combo, self.color_combo,
                  self.cluster_deg, self.sort_combo, self.cols, self.page):
            self.toolbar.addWidget(w)
        self.toolbar.addSeparator()
        self.nodal_action = self.toolbar.add_tool(
            "nodal_planes", _("Nodal planes"), _("Draw the nodal planes on the beach balls"), self._draw, checkable=True)
        self.nodal_action.setChecked(True)
        self.toolbar.add_tool("lasso", _("Lasso"), _("Lasso selection in the Kaverina / Hudson diagrams "
                                                    "(Shift: add, Ctrl: remove)"), self._lasso)
        self.toolbar.add_tool("subset", _("Subset"), _("Subset: new dataset from the selected events"),
                              lambda: self.ctl.subset_from_selection(True))
        self.toolbar.addSeparator()
        self.toolbar.add_tool("export", _("Export…"), _(EXPORT_TIP), lambda: export_figure(self, self.canvas.figure))
        self.ctl.current_changed.connect(self._on_changed)
        self.ctl.selection_changed.connect(self._on_changed)
        self.canvas.mpl_connect("button_press_event", self._on_click)
        self._items: list = []
        self._lasso_sel = None

    def _current(self):
        i = self.item_combo.currentIndex()
        return self._items[i] if 0 <= i < len(self._items) else None

    def _mode(self):
        mods = QGuiApplication.keyboardModifiers()
        return "add" if mods & Qt.KeyboardModifier.ShiftModifier else (
            "remove" if mods & Qt.KeyboardModifier.ControlModifier else "replace")

    def _on_click(self, event):
        r = self.renderer
        item = self._current()
        if item is None or r.hit_ax is None or event.inaxes is not r.hit_ax or event.button != 1 or self._lasso_sel:
            return
        if len(r.hit_xy) == 0:
            return
        d2 = np.sum((r.hit_xy - [event.xdata, event.ydata]) ** 2, axis=1)
        k = int(np.argmin(d2))
        if d2[k] <= r.hit_radius ** 2:
            self.ctl.set_selection(item, [int(r.hit_idx[k])], self._mode())
        elif self._mode() == "replace":
            self.ctl.clear_selection()

    def _lasso(self):
        from matplotlib.widgets import LassoSelector
        r = self.renderer
        if r.hit_ax is None or self._current() is None:
            return
        self.ctl.status.emit(_("Draw around the events to select (Shift: add, Ctrl: remove)"))

        def done(verts):
            item = self._current()
            inside = MplPath(verts).contains_points(r.hit_xy) if len(r.hit_xy) else np.zeros(0, bool)
            self._lasso_sel.disconnect_events()
            self._lasso_sel = None
            if item is not None:
                self.ctl.set_selection(item, r.hit_idx[inside], self._mode())

        self._lasso_sel = LassoSelector(r.hit_ax, done, props={"color": "#e6550d", "linewidth": 1.5})

    def _refresh(self):
        from .plot import focal_targets
        items = focal_targets(self.ctl.project)
        cur = self._items[self.item_combo.currentIndex()] if 0 <= self.item_combo.currentIndex() < len(self._items) else None
        if self.ctl.current_item in items:
            cur = self.ctl.current_item
        self.item_combo.blockSignals(True)
        self.item_combo.clear()
        for it in items:
            self.item_combo.addItem(it.name)
        self._items = items
        if items:
            self.item_combo.setCurrentIndex(next((i for i, it in enumerate(items) if it is cur), 0))
        self.item_combo.blockSignals(False)

    def redraw(self):
        self._dirty = False
        self._refresh()
        self._draw()

    def _draw(self):
        i = self.item_combo.currentIndex()
        item = self._items[i] if 0 <= i < len(self._items) else None
        per_page = self.cols.value() * max(1, int(round(self.cols.value() * 0.6)))
        pages = self.renderer.draw(self.ctl.project, item, view=self.view_combo.currentData(),
                                   color_by=self.color_combo.currentData(), color="#444444",
                                   tensor=self.tensor_combo.currentData(), columns=self.cols.value(),
                                   page=self.page.value() - 1, per_page=per_page,
                                   sort=self.sort_combo.currentData(), cluster_deg=self.cluster_deg.value(),
                                   selected=self.ctl.selection.get(item.uid, []) if item is not None else [],
                                   nodal_planes=self.nodal_action.isChecked())
        self.page.blockSignals(True)
        self.page.setRange(1, max(1, pages))
        self.page.blockSignals(False)
        self.canvas.draw_idle()
