"""Central controller: owns the Project and broadcasts changes with Qt signals.

This replaces the pubsub messages of OpenStereo 0.1: every panel holds a
reference to the controller and connects to the signals it needs. Redraw
requests are coalesced with a zero-delay timer, so many edits in one event
loop iteration cause a single redraw.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal

from ..project import DatasetItem, Layer, Project


class ProjectController(QObject):
    changed = Signal()  # data, style or view changed -> plots must redraw
    structure_changed = Signal()  # items added/removed/renamed/reordered -> tree rebuild
    selection_changed = Signal()
    current_changed = Signal()
    status = Signal(str)
    error = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.project = Project()
        self.selection: dict[int, np.ndarray] = {}
        self.current_item: DatasetItem | None = None
        self.current_layer: Layer | None = None
        self.modified = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(0)
        self._timer.timeout.connect(self.changed.emit)

    # ------------------------------------------------------------ notifications
    def notify(self, modified: bool = True):
        if modified:
            self.modified = True
        self._timer.start()

    def notify_structure(self):
        self.modified = True
        self.structure_changed.emit()
        self.notify()

    # ------------------------------------------------------------ items
    def add_item(self, name: str, data, source: dict | None = None) -> DatasetItem:
        item = self.project.add(name, data, source)
        self.current_item, self.current_layer = item, None
        self.notify_structure()
        self.current_changed.emit()
        return item

    def remove_item(self, item: DatasetItem):
        self.project.remove(item)
        self.selection.pop(item.uid, None)
        if self.current_item is item:
            self.current_item, self.current_layer = None, None
            self.current_changed.emit()
        self.notify_structure()

    def move_item(self, item: DatasetItem, new_index: int):
        items = self.project.items
        items.remove(item)
        items.insert(max(0, min(new_index, len(items))), item)
        self.notify_structure()

    def reorder(self, uids: list[int]):
        by_uid = {it.uid: it for it in self.project.items}
        self.project.items[:] = [by_uid[u] for u in uids]
        self.modified = True
        self.notify()

    def rename(self, item: DatasetItem, name: str):
        item.name = name
        self.notify_structure()

    def add_layer(self, item: DatasetItem, layer: Layer):
        item.layers.append(layer)
        self.current_item, self.current_layer = item, layer
        self.notify_structure()
        self.current_changed.emit()

    def remove_layer(self, item: DatasetItem, layer: Layer):
        item.layers.remove(layer)
        if self.current_layer is layer:
            self.current_layer = None
            self.current_changed.emit()
        self.notify_structure()

    def set_current(self, item: DatasetItem | None, layer: Layer | None):
        if item is self.current_item and layer is self.current_layer:
            return
        self.current_item, self.current_layer = item, layer
        self.current_changed.emit()

    # ------------------------------------------------------------ selection
    def set_selection(self, item: DatasetItem, index: np.ndarray, mode: str = "replace"):
        index = np.asarray(index, dtype=int)
        old = self.selection.get(item.uid, np.array([], int))
        if mode == "add":
            index = np.union1d(old, index)
        elif mode == "remove":
            index = np.setdiff1d(old, index)
        self.selection = {item.uid: np.unique(index)}  # one dataset at a time
        self.selection_changed.emit()
        self.notify(modified=False)
        self.status.emit(f"{len(index)} of {len(item.data)} measurements selected in '{item.name}'")

    def clear_selection(self):
        if self.selection:
            self.selection = {}
            self.selection_changed.emit()
            self.notify(modified=False)

    def invert_selection(self):
        for uid, idx in list(self.selection.items()):
            item = self.project.find(uid)
            self.set_selection(item, np.setdiff1d(np.arange(len(item.data)), idx))

    def selected(self) -> tuple[DatasetItem, np.ndarray] | None:
        for uid, idx in self.selection.items():
            if len(idx):
                return self.project.find(uid), idx
        return None

    def subset_from_selection(self, keep_selected: bool = True) -> DatasetItem | None:
        sel = self.selected()
        if sel is None:
            self.error.emit("Nothing is selected. Choose a dataset and use a selection tool on the stereonet.")
            return None
        item, idx = sel
        if not keep_selected:
            idx = np.setdiff1d(np.arange(len(item.data)), idx)
        sub = item.data.subset(idx)
        n_sub = sum(1 for it in self.project.items if it.source.get("parent") == item.name) + 1
        src = dict(item.source)
        src["parent"] = item.name
        src["parent_rows"] = (np.asarray(sub.parent_index) + 1).tolist()
        new = self.add_item(f"{item.name} [subset {n_sub}]", sub, src)
        self.clear_selection()
        return new

    # ------------------------------------------------------------ project files
    def new_project(self):
        self.project = Project()
        self.selection = {}
        self.current_item = self.current_layer = None
        self.modified = False
        self.structure_changed.emit()
        self.current_changed.emit()
        self.notify(modified=False)

    def load_project(self, path: str | Path):
        proj = Project.load(path)
        self.project = proj
        self.selection = {}
        self.current_item = self.current_layer = None
        self.modified = False
        self.structure_changed.emit()
        self.current_changed.emit()
        self.notify(modified=False)

    def save_project(self, path: str | Path):
        self.project.save(path)
        self.modified = False
