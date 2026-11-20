"""GIS-like layer tree: datasets with their plot layers as checkable children."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QMenu,
    QToolBar,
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
        self.itemDoubleClicked.connect(lambda *_: self.request_action.emit("properties"))
        # a click on the layer that is already current must still open its properties
        self.itemClicked.connect(lambda *_: self.request_action.emit("show_properties"))
        self.ctl.structure_changed.connect(self.rebuild)
        self.ctl.current_changed.connect(self._sync_current)
        self._building = False
        self.rebuild()

    # ------------------------------------------------------------------
    def with_toolbar(self) -> QWidget:
        """The tree with a QGIS-like toolbar (expand/collapse, show/hide all)."""
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        bar = QToolBar()
        for text, tip, slot in (
            ("Expand", "Expand all", self.expandAll),
            ("Collapse", "Collapse all", self.collapseAll),
            ("Show all", "Show all datasets", lambda: self.set_all_visible(True)),
            ("Hide all", "Hide all datasets", lambda: self.set_all_visible(False)),
            ("Invert", "Invert the visibility of every dataset", self.toggle_all_visible),
        ):
            a = bar.addAction(text, slot)
            a.setToolTip(tip)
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
                ch = QTreeWidgetItem([layer.display_label + num
                                      + ("" if layer.target == "stereonet" else f"  [{layer.target}]")])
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

    def _menu(self, pos):
        twi = self.itemAt(pos)
        m = QMenu(self)
        if twi is not None:
            item = twi.data(0, ROLE_ITEM)
            layer = twi.data(0, ROLE_LAYER)
            self.ctl.set_current(item, layer)
            m.addAction("Properties…", lambda: self.request_action.emit("properties"))
            m.addSeparator()
            if layer is None:
                m.addAction("Rename…", lambda: self.request_action.emit("rename"))
                m.addAction("Move up", lambda: self.ctl.move_item(item, self.ctl.project.items.index(item) - 1))
                m.addAction("Move down", lambda: self.ctl.move_item(item, self.ctl.project.items.index(item) + 1))
                m.addSeparator()
                if item.kind == "planes":
                    m.addAction("Add kinematic analysis (slope)…", lambda: self.request_action.emit("slope"))
                if item.kind in ("planes", "lines", "faults", "small_circles"):
                    m.addAction("Rotate dataset…", lambda: self.request_action.emit("rotate"))
                    m.addAction("Add set window", lambda: self.request_action.emit("add_set"))
                    if any(lyr.kind == "set_window" for lyr in item.layers):
                        m.addAction("Datasets from sets", lambda: self.request_action.emit("sets_to_datasets"))
                if getattr(item.data, "is_focal", False):
                    m.addAction("Swap nodal planes (fault <-> auxiliary)",
                                lambda: self.request_action.emit("swap_plane"))
                    m.addAction("Datasets from Kagan clusters…", lambda: self.request_action.emit("kagan_clusters"))
                    m.addAction("Export for GMT (meca)…", lambda: self.request_action.emit("gmt_meca"))
                if item.kind == "directions":
                    d = item.data
                    emit = self.request_action.emit
                    if d.coords == "geographic":
                        m.addAction("Set bedding for all directions…", lambda: emit("pm_bedding"))
                        if d.has_bedding:
                            m.addAction("Tilt correction (new dataset)", lambda: emit("pm_tilt"))
                            m.addAction("Fold test", lambda: emit("pm_add_fold"))
                    if d.coords != "vgp":
                        m.addAction("Set site location for all directions…", lambda: emit("pm_site"))
                        m.addAction("Virtual geomagnetic poles (new dataset)…", lambda: emit("pm_vgp"))
                        m.addAction("Reversal test", lambda: emit("pm_add_reversal"))
                        m.addAction("Split by polarity (two datasets)", lambda: emit("pm_split"))
                    else:
                        m.addAction("Vandamme (1994) cut-off (new dataset)", lambda: emit("pm_vandamme"))
                if item.kind == "ams":
                    if item.data.coords == "geographic" and item.data.has_bedding:
                        m.addAction("Tilt correction (new dataset)", lambda: self.request_action.emit("ams_tilt"))
                    if item.data.groups:
                        m.addAction("Datasets by sample / site", lambda: self.request_action.emit("ams_groups"))
                if item.kind == "faults":
                    m.addAction("Add paleostress inversion (another method)",
                                lambda: self.request_action.emit("add_paleostress"))
                    m.addAction("Split by counting deviation (compatible / incompatible)…",
                                lambda: self.request_action.emit("split_cd"))
                if item.kind in ("planes", "lines", "faults", "azimuths"):
                    m.addAction("Add rose diagram (half rose)", lambda: self.request_action.emit("add_rose"))
                if not (item.kind == "directions" and item.data.coords != "geographic") and not (
                        item.kind == "ams" and item.data.coords != "geographic"):
                    m.addAction("Correct magnetic declination…", lambda: self.request_action.emit("declination"))
                m.addAction("Export data…", lambda: self.request_action.emit("export_data"))
                m.addSeparator()
                m.addAction("Remove dataset", lambda: self.request_action.emit("remove"))
            elif layer.kind == "slope":
                m.addAction("Remove this analysis", lambda: self.ctl.remove_layer(item, layer))
            elif layer.kind == "set_window":
                m.addAction("Remove this set window", lambda: self.ctl.remove_layer(item, layer))
                m.addAction("Datasets from sets", lambda: self.request_action.emit("sets_to_datasets"))
            elif (layer.kind == "paleostress" and layer.style.method == "vavrycuk"
                  and getattr(item.data, "is_focal", False)):
                m.addAction("Use the nodal planes chosen by this inversion as fault planes",
                            lambda: self.request_action.emit("apply_vavrycuk"))
                if sum(lyr.kind == "paleostress" for lyr in item.layers) > 1:
                    m.addAction("Remove this inversion", lambda: self.ctl.remove_layer(item, layer))
            elif layer.kind == "paleostress" and sum(lyr.kind == "paleostress" for lyr in item.layers) > 1:
                m.addAction("Remove this inversion", lambda: self.ctl.remove_layer(item, layer))
            elif layer.kind == "rose" and sum(lyr.kind == "rose" for lyr in item.layers) > 1:
                m.addAction("Remove this rose diagram", lambda: self.ctl.remove_layer(item, layer))
        m.addSeparator()
        m.addAction("Subset from selection", lambda: self.ctl.subset_from_selection(True))
        m.addAction("Subset from unselected", lambda: self.ctl.subset_from_selection(False))
        m.addAction("Clear selection", self.ctl.clear_selection)
        m.exec(self.viewport().mapToGlobal(pos))
