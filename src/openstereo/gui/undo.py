"""Undo/redo of project edits, by snapshots.

Every edit of the project ends with :meth:`ProjectController.notify`, so the
history does not need one command class per action: when the changes of an
event-loop pass have been made, :meth:`UndoHistory.record` compares the
project with the last snapshot and, if anything differs, pushes a step that
holds both states. Undo and redo put a state back.

A snapshot copies what can be edited - the list of items with their names,
visibility, layers and styles, the view settings and the data plugins keep
in the project (``Project.extras``) - but not the datasets:
datasets are immutable (an operation makes a new one), so the snapshot keeps
a reference to the same object, caches included.

Consecutive changes of the same layer (or of the view) less than
``MERGE_SECONDS`` apart become one step, so scrolling a spin box or dragging
a slider is undone at once.
"""
from __future__ import annotations

import copy
import time
from dataclasses import asdict

from PySide6.QtGui import QUndoCommand, QUndoStack

from .. import registry as R
from ..i18n import _

__all__ = ["ProjectState", "UndoHistory"]

MERGE_SECONDS = 1.0
UNDO_LIMIT = 200
_MERGE_ID = 1


def _layer_key(layer):
    return layer.kind, layer.visible, type(layer.style).__name__, asdict(layer.style)


def _item_key(it):
    return (it.uid, it.name, it.visible, id(it.data), it.set_overlap, asdict(it.traverse), it.source,
            [_layer_key(lyr) for lyr in it.layers], it.unavailable_layers)


def _saved_extras(project) -> dict:
    """The plugin data as saved, for every registered key: a key a plugin has
    not used yet counts as its default, so first use is not an edit."""
    return {k: t.save(project.extras[k] if k in project.extras else t.default())
            for k, t in R.PROJECT_DATA.items()}


def _put(extras: dict, key, value):
    """Set ``extras[key]``, keeping the list or dictionary object a panel may
    hold (as the view settings are updated in place)."""
    old = extras.get(key)
    if isinstance(old, list) and isinstance(value, list):
        old[:] = value
    elif isinstance(old, dict) and isinstance(value, dict):
        old.clear()
        old.update(value)
    elif value is None:
        extras.pop(key, None)
    else:
        extras[key] = value


class ProjectState:
    """What of a project can be edited, with the datasets shared."""

    def __init__(self, project):
        self.items = self._copy_items(project.items)
        self.view = copy.deepcopy(project.view)
        self.view3d = copy.deepcopy(project.view3d)
        self.unavailable = copy.deepcopy(project.unavailable)
        self.extras = copy.deepcopy(project.extras)
        self.key = self.key_of(project)

    @staticmethod
    def key_of(project):
        return ([_item_key(it) for it in project.items], asdict(project.view), asdict(project.view3d),
                len(project.unavailable), _saved_extras(project))

    @staticmethod
    def _copy_items(items):
        memo = {id(it.data): it.data for it in items}  # datasets are immutable: shared, not copied
        return copy.deepcopy(items, memo)

    def apply(self, project):
        """Put this state into ``project`` (new item objects; the view settings
        are updated in place, as panels hold them)."""
        project.items[:] = self._copy_items(self.items)
        for target, src in ((project.view, self.view), (project.view3d, self.view3d)):
            for k, v in vars(copy.deepcopy(src)).items():
                setattr(target, k, v)
        project.unavailable[:] = copy.deepcopy(self.unavailable)
        for key in set(project.extras) - set(self.extras):  # made after this state: back to the default
            _put(project.extras, key, R.PROJECT_DATA[key].default() if key in R.PROJECT_DATA else None)
        for key, value in self.extras.items():
            _put(project.extras, key, copy.deepcopy(value))

    def changed_parts(self, other: "ProjectState"):
        """What differs from ``other``: a frozenset of ("layer", uid, i) /
        ("item", uid) / ("view",) / ("extra", key[, i]) / ("structure",)
        entries. Plugin data saved as a list gives ("extra", key, i) for each
        element that changed, and ("structure",) when its length changes."""
        a_items, a_view, a_v3d, a_un, a_ex = self.key
        b_items, b_view, b_v3d, b_un, b_ex = other.key
        parts = set()
        if a_view != b_view or a_v3d != b_v3d:
            parts.add(("view",))
        for key in set(a_ex) | set(b_ex):
            x, y = a_ex.get(key), b_ex.get(key)
            if x == y:
                continue
            if isinstance(x, list) and isinstance(y, list):
                if len(x) != len(y):
                    parts.add(("structure",))
                else:
                    parts.update(("extra", key, i) for i, (u, v) in enumerate(zip(x, y)) if u != v)
            else:
                parts.add(("extra", key))
        if [k[0] for k in a_items] != [k[0] for k in b_items] or a_un != b_un:
            return frozenset(parts | {("structure",)})
        for ka, kb in zip(a_items, b_items):
            if ka[:7] != kb[:7] or ka[8] != kb[8]:
                parts.add(("item", ka[0]))
            la, lb = ka[7], kb[7]
            if [x[0] for x in la] != [x[0] for x in lb]:
                parts.add(("item", ka[0]))
                continue
            parts.update(("layer", ka[0], i) for i, (x, y) in enumerate(zip(la, lb)) if x != y)
        return frozenset(parts)


class _Step(QUndoCommand):
    def __init__(self, history: "UndoHistory", before: ProjectState, after: ProjectState, text: str):
        super().__init__(text)
        self.history, self.before, self.after = history, before, after
        self.parts = after.changed_parts(before)
        self.when = time.monotonic()
        self._pushed = False

    def id(self):
        return _MERGE_ID

    def mergeWith(self, other) -> bool:
        if not isinstance(other, _Step) or other.when - self.when > MERGE_SECONDS:
            return False
        if self.parts != other.parts or ("structure",) in self.parts or \
                any(p[0] == "item" for p in self.parts):
            return False
        self.after, self.when = other.after, other.when
        return True

    def redo(self):
        if not self._pushed:  # the edit is already in the project when the step is pushed
            self._pushed = True
            return
        self.history.restore(self.after)

    def undo(self):
        self.history.restore(self.before)


class UndoHistory:
    """The undo stack of a :class:`ProjectController`."""

    def __init__(self, controller):
        self.ctl = controller
        self.stack = QUndoStack(controller)
        self.stack.setUndoLimit(UNDO_LIMIT)
        self._last = ProjectState(controller.project)
        self._restoring = False

    def reset(self):
        """Forget the history (new or opened project)."""
        self.stack.clear()
        self._last = ProjectState(self.ctl.project)

    def record(self):
        """Push a step if the project differs from the last snapshot."""
        if self._restoring or ProjectState.key_of(self.ctl.project) == self._last.key:
            return
        new = ProjectState(self.ctl.project)
        step = _Step(self, self._last, new, self._describe(self._last, new))
        self._last = new
        self.stack.push(step)

    def _describe(self, before: ProjectState, after: ProjectState) -> str:
        parts = after.changed_parts(before)
        names = {it.uid: it.name for it in before.items} | {it.uid: it.name for it in after.items}
        if ("structure",) in parts:
            n0, n1 = len(before.items), len(after.items)
            if n1 > n0:
                return _("add dataset")
            if n1 < n0:
                return _("remove dataset")
            return _("change datasets")
        if parts == {("view",)}:
            if before.view.rotation != after.view.rotation and \
                    {k: v for k, v in asdict(before.view).items() if k != "rotation"} == \
                    {k: v for k, v in asdict(after.view).items() if k != "rotation"}:
                return _("rotation")
            return _("view settings")
        uids = {p[1] for p in parts if p[0] in ("item", "layer")}
        if len(uids) == 1:
            return _("change of {name}").format(name=names[next(iter(uids))])
        return _("changes")

    def restore(self, state: ProjectState):
        ctl = self.ctl
        cur_uid = ctl.current_item.uid if ctl.current_item is not None else None
        cur_layer = (ctl.current_item.layers.index(ctl.current_layer)
                     if ctl.current_item is not None and ctl.current_layer in ctl.current_item.layers else None)
        self._restoring = True
        try:
            state.apply(ctl.project)
        finally:
            self._restoring = False
        self._last = state
        by_uid = {it.uid: it for it in ctl.project.items}
        item = by_uid.get(cur_uid)
        ctl.current_item = item
        ctl.current_layer = (item.layers[cur_layer] if item is not None and cur_layer is not None
                             and cur_layer < len(item.layers) else None)
        ctl.selection = {u: idx for u, idx in ctl.selection.items()
                         if u in by_uid and (len(idx) == 0 or idx.max() < len(by_uid[u].data))}
        ctl.restored()
