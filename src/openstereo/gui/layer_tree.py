"""GIS-like layer tree: datasets with their plot layers as checkable children."""
from __future__ import annotations

from ..i18n import N_, _

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QMenu,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

KIND_PREFIX = {"planes": "▱", "lines": "↘", "azimuths": "✶", "faults": "⫽", "small_circles": "◯"}

ROLE_ITEM = Qt.ItemDataRole.UserRole
ROLE_LAYER = Qt.ItemDataRole.UserRole + 1


class LayerTree(QTreeWidget):
    request_action = Signal(str)  # action names handled by the main window

    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self.ctl = controller
        self.setHeaderHidden(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._menu)
        self.itemChanged.connect(self._on_changed)
        self.currentItemChanged.connect(self._on_current)
        self.itemDoubleClicked.connect(lambda *_args: self.request_action.emit("properties"))
        # a click on the layer that is already current must still open its properties
        self.itemClicked.connect(self._on_clicked)
        self.ctl.structure_changed.connect(self.rebuild)
        self.ctl.current_changed.connect(self._sync_current)
        self._building = False
        self.rebuild()

    # ------------------------------------------------------------------
    def with_toolbar(self, open_data=None) -> QWidget:
        """The tree with a QGIS-like toolbar (open data, expand/collapse, show/hide all).

        ``open_data`` is the main window's File > Open data slot; without it
        the toolbar has no open button.
        """
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        from .icons import IconToolbar
        bar = IconToolbar()
        if open_data is not None:
            bar.add_tool("open", _("Open data"), _("Open data files (Ctrl+O)"), open_data)
        for icon_name, text, tip, slot in (
            ("expand", N_("Expand"), N_("Expand all"), self.expandAll),
            ("collapse", N_("Collapse"), N_("Collapse all"), self.collapseAll),
            ("show", N_("Show all"), N_("Show all datasets"), lambda: self.set_all_visible(True)),
            ("hide", N_("Hide all"), N_("Hide all datasets"), lambda: self.set_all_visible(False)),
            ("toggle_visibility", N_("Invert"), N_("Invert the visibility of every dataset"), self.toggle_all_visible),
        ):
            bar.add_tool(icon_name, _(text), _(tip), slot)
        lay.addWidget(bar)
        lay.addWidget(self, 1)
        return w

    def set_all_visible(self, visible: bool):
        for it in self.ctl.project.items:
            it.visible = visible
        self.rebuild()
        self.ctl.notify()

    def toggle_all_visible(self):
        for it in self.ctl.project.items:
            it.visible = not it.visible
        self.rebuild()
        self.ctl.notify()

    def rebuild(self):
        self._building = True
        expanded = {self.topLevelItem(i).data(0, ROLE_ITEM).uid
                    for i in range(self.topLevelItemCount()) if self.topLevelItem(i).isExpanded()}
        self.clear()
        cur = None
        root_flags = (Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable |
                      Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsDragEnabled)
        child_flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsUserCheckable
        for item in self.ctl.project.items:
            top = QTreeWidgetItem([f"{KIND_PREFIX.get(item.kind, '')} {item.name}  ({len(item.data)})"])
            top.setFlags(root_flags)
            top.setCheckState(0, Qt.CheckState.Checked if item.visible else Qt.CheckState.Unchecked)
            top.setData(0, ROLE_ITEM, item)
            top.setData(0, ROLE_LAYER, None)
            top.setToolTip(0, str(item.source.get("path", "")))
            counts: dict[str, int] = {}
            for layer in item.layers:
                counts[layer.kind] = counts.get(layer.kind, 0) + 1
                num = f" {counts[layer.kind]}" if counts[layer.kind] > 1 and layer.kind != "paleostress" else ""
                ch = QTreeWidgetItem([layer.display_label + num + layer.target_suffix])
                ch.setFlags(child_flags)
                ch.setCheckState(0, Qt.CheckState.Checked if layer.visible else Qt.CheckState.Unchecked)
                ch.setData(0, ROLE_ITEM, item)
                ch.setData(0, ROLE_LAYER, layer)
                top.addChild(ch)
                if layer is self.ctl.current_layer:
                    cur = ch
            self.addTopLevelItem(top)
            top.setExpanded(item.uid in expanded or item is self.ctl.current_item)
            if item is self.ctl.current_item and self.ctl.current_layer is None:
                cur = top
        if cur is not None:
            self.setCurrentItem(cur)
        self._building = False

    def _sync_current(self):
        """Highlight the controller's current item/layer (when set from code)."""
        for i in range(self.topLevelItemCount()):
            top = self.topLevelItem(i)
            if top.data(0, ROLE_ITEM) is not self.ctl.current_item:
                continue
            target = top
            for j in range(top.childCount()):
                if top.child(j).data(0, ROLE_LAYER) is self.ctl.current_layer and self.ctl.current_layer is not None:
                    target = top.child(j)
            if self.currentItem() is not target:
                self._building = True
                self.setCurrentItem(target)
                self._building = False
            return

    def _on_changed(self, twi, _col):
        if self._building:
            return
        item = twi.data(0, ROLE_ITEM)
        layer = twi.data(0, ROLE_LAYER)
        vis = twi.checkState(0) == Qt.CheckState.Checked
        if layer is None:
            item.visible = vis
        else:
            layer.visible = vis
        self.ctl.notify()

    def _on_clicked(self, item, _column):
        # A click on the check box does not make the row current (S34): make
        # it so - _on_current then shows its properties - instead of asking
        # for properties with nothing selected.
        if item is not self.currentItem():
            self.setCurrentItem(item)
            return
        self.request_action.emit("show_properties")

    def _on_current(self, cur, _prev):
        if self._building:
            return
        if cur is None:
            self.ctl.set_current(None, None)
        else:
            self.ctl.set_current(cur.data(0, ROLE_ITEM), cur.data(0, ROLE_LAYER))
            self.request_action.emit("show_properties")

    def dropEvent(self, event):
        # only datasets (top level) can be reordered
        super().dropEvent(event)
        uids = []
        bad = False
        for i in range(self.topLevelItemCount()):
            twi = self.topLevelItem(i)
            if twi.data(0, ROLE_LAYER) is not None:
                bad = True
            else:
                uids.append(twi.data(0, ROLE_ITEM).uid)
        if bad or len(uids) != len(self.ctl.project.items):
            self.rebuild()
            return
        self.ctl.reorder(uids)
        self.rebuild()

    def _plugin_actions(self, m, item, layer):
        """Context-menu entries of plugins (registry.ContextAction) for this row."""
        from .. import registry as R
        for a in R.context_actions(item, layer):
            m.addAction(_(a.text), lambda key=a.key: self.request_action.emit(f"plugin:{key}"))

    def _menu(self, pos):
        twi = self.itemAt(pos)
        m = QMenu(self)
        if twi is not None:
            item = twi.data(0, ROLE_ITEM)
            layer = twi.data(0, ROLE_LAYER)
            self.ctl.set_current(item, layer)
            m.addAction(_("Properties…"), lambda: self.request_action.emit("properties"))
            m.addSeparator()
            if layer is None:
                m.addAction(_("Rename…"), lambda: self.request_action.emit("rename"))
                m.addAction(_("Move up"), lambda: self.ctl.move_item(item, self.ctl.project.items.index(item) - 1))
                m.addAction(_("Move down"), lambda: self.ctl.move_item(item, self.ctl.project.items.index(item) + 1))
                m.addSeparator()
                if item.kind in ("planes", "lines", "faults", "small_circles"):
                    m.addAction(_("Rotate dataset…"), lambda: self.request_action.emit("rotate"))
                    m.addAction(_("Add set window"), lambda: self.request_action.emit("add_set"))
                    m.addAction(_("Automatic sets (k-means)…"), lambda: self.request_action.emit("auto_sets"))
                    if any(lyr.kind == "set_window" for lyr in item.layers):
                        m.addAction(_("Datasets from sets"), lambda: self.request_action.emit("sets_to_datasets"))
                if item.kind in ("planes", "lines", "faults"):
                    m.addAction(_("Intersections…"), lambda: self.request_action.emit("intersections"))
                if item.kind == "faults":
                    m.addAction(_("Add paleostress inversion (another method)"),
                                lambda: self.request_action.emit("add_paleostress"))
                    m.addAction(_("Split by counting deviation (compatible / incompatible)…"),
                                lambda: self.request_action.emit("split_cd"))
                if item.kind in ("planes", "lines", "faults", "azimuths"):
                    m.addAction(_("Add rose diagram (half rose)"), lambda: self.request_action.emit("add_rose"))
                t = item.data_type
                if t.can_correct_declination is None or t.can_correct_declination(item.data):
                    m.addAction(_("Correct magnetic declination…"), lambda: self.request_action.emit("declination"))
                self._plugin_actions(m, item, None)
                m.addAction(_("Export data…"), lambda: self.request_action.emit("export_data"))
                m.addSeparator()
                m.addAction(_("Remove dataset"), lambda: self.request_action.emit("remove"))
            elif layer.kind == "set_window":
                m.addAction(_("Remove this set window"), lambda: self.ctl.remove_layer(item, layer))
                m.addAction(_("Datasets from sets"), lambda: self.request_action.emit("sets_to_datasets"))
            elif layer.kind == "paleostress" and sum(lyr.kind == "paleostress" for lyr in item.layers) > 1:
                m.addAction(_("Remove this inversion"), lambda: self.ctl.remove_layer(item, layer))
            elif layer.kind == "rose" and sum(lyr.kind == "rose" for lyr in item.layers) > 1:
                m.addAction(_("Remove this rose diagram"), lambda: self.ctl.remove_layer(item, layer))
            if layer is not None:
                self._plugin_actions(m, item, layer)
        m.addSeparator()
        m.addAction(_("Subset from selection"), lambda: self.ctl.subset_from_selection(True))
        m.addAction(_("Subset from unselected"), lambda: self.ctl.subset_from_selection(False))
        m.addAction(_("Clear selection"), self.ctl.clear_selection)
        m.exec(self.viewport().mapToGlobal(pos))
