"""Paleomagnetism tab: fold test, reversal test and anisotropy shape diagrams."""
from __future__ import annotations

from PySide6.QtWidgets import QComboBox, QLabel

from openstereo.gui.plot_widgets import EXPORT_TIP, PlotPanel, export_figure
from openstereo.i18n import _


class PaleomagPanel(PlotPanel):
    """Fold test, reversal test and AMS shape diagrams of one dataset."""

    def __init__(self, controller, parent=None):
        super().__init__(controller, parent)
        from .plot import PaleomagRenderer
        self.renderer = PaleomagRenderer(self.canvas.figure)
        self.combo = QComboBox()
        self.combo.setMinimumWidth(320)
        self.combo.currentIndexChanged.connect(lambda _i: self._draw())
        self.toolbar.addWidget(QLabel(_(" Dataset / analysis: ")))
        self.toolbar.addWidget(self.combo)
        self.toolbar.addSeparator()
        self.toolbar.add_tool("export", _("Export…"), _(EXPORT_TIP), lambda: export_figure(self, self.canvas.figure))
        self.ctl.current_changed.connect(self._on_changed)
        self._targets: list = []

    def _current_target(self):
        i = self.combo.currentIndex()
        return self._targets[i] if 0 <= i < len(self._targets) else None

    def _refresh_combo(self):
        from .plot import paleomag_targets
        targets = paleomag_targets(self.ctl.project)
        prev = self._current_target()
        self.combo.blockSignals(True)
        self.combo.clear()
        for item, lyr in targets:
            self.combo.addItem(f"{item.name} — {_(lyr.label)}")
        self._targets = targets
        # selected layer > previous choice > first analysis of the selected dataset
        idx = next((i for i, (_, lyr) in enumerate(targets) if lyr is self.ctl.current_layer), None)
        if idx is None and prev is not None:
            idx = next((i for i, (it, lyr) in enumerate(targets) if lyr is prev[1]
                        and it is self.ctl.current_item), None)
        if idx is None:
            idx = next((i for i, (it, _) in enumerate(targets) if it is self.ctl.current_item), None)
        if idx is None and prev is not None:
            idx = next((i for i, (_, lyr) in enumerate(targets) if lyr is prev[1]), 0)
        if targets:
            self.combo.setCurrentIndex(idx or 0)
        self.combo.blockSignals(False)

    def redraw(self):
        self._dirty = False
        self._refresh_combo()
        self._draw()

    def _draw(self):
        from PySide6.QtCore import Qt as _Qt
        from PySide6.QtGui import QGuiApplication as _G
        _G.setOverrideCursor(_Qt.CursorShape.WaitCursor)
        try:
            self.renderer.draw(self.ctl.project, self._current_target())
        finally:
            _G.restoreOverrideCursor()
        self.canvas.draw_idle()
