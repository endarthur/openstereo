"""Central controller: owns the Project and broadcasts changes with Qt signals.

This replaces the pubsub messages of OpenStereo 0.1: every panel holds a
reference to the controller and connects to the signals it needs. Redraw
requests are coalesced with a zero-delay timer, so many edits in one event
loop iteration cause a single redraw.
"""
from __future__ import annotations

import os
import pickle
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal

from ..i18n import _
from ..project import DatasetItem, Layer, Project


class ProjectController(QObject):
    changed = Signal()  # data, style or view changed -> plots must redraw
    structure_changed = Signal()  # items added/removed/renamed/reordered -> tree rebuild
    selection_changed = Signal()
    current_changed = Signal()
    status = Signal(str)
    error = Signal(str)
    _bootstrap_done = Signal(str)  # emitted from the worker thread (queued to the GUI thread)
    _density_done = Signal()  # emitted from a density thread (queued to the GUI thread)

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
        self._timer.timeout.connect(self._flush)
        from .undo import UndoHistory
        self.history = UndoHistory(self)
        # bootstrap jobs run one at a time in a separate low-priority process
        # (one CPU thread, no GIL shared with the interface)
        self._queue: list = []
        self._results: list = []
        self._job_keys: set = set()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()  # guards _queue and _worker_running
        self._worker_running = False
        self._proc: subprocess.Popen | None = None
        self._closing = False
        self._bootstrap_done.connect(self._on_bootstrap_done)
        # large densities run in threads (numpy releases the GIL in the heavy parts)
        self._density_jobs: dict = {}  # (id(data), key) -> data being computed
        self._density_results: list = []
        self._density_done.connect(self._on_density_done)

    # ------------------------------------------------------------ background bootstrap
    def request_bootstrap(self, item: DatasetItem, layer: Layer):
        st = layer.style
        key, args, kwargs = item.data.bootstrap_job(st.method, **st.bootstrap_kwargs())
        jkey = (id(item.data), key)
        if jkey in self._job_keys:
            return
        self._job_keys.add(jkey)
        self.status.emit(_("Bootstrap of {name} ({n} replicates) running in the background…").format(
            name=item.name, n=st.n_boot))
        job = (item.data, key, jkey, item.name, pickle.dumps((args, kwargs)))
        with self._lock:
            # the flag (not Thread.is_alive) decides: a thread that has just seen an
            # empty queue and is about to exit would otherwise leave this job stranded
            self._queue.append(job)
            if self._worker_running:
                return
            self._worker_running = True
        self._thread = threading.Thread(target=self._run_jobs, name="bootstrap", daemon=True)
        self._thread.start()

    def _run_jobs(self):
        """Thread: runs queued jobs one at a time, each in its own worker process
        (the thread only waits on the process, so it does not compete with the GUI)."""
        env = dict(os.environ)
        env.update({k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                     "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")})
        env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p and os.path.isdir(p))
        env["PYTHONNOUSERSITE"] = "1"
        while True:
            with self._lock:
                if not self._queue or self._closing:
                    self._worker_running = False
                    return
                data, key, jkey, name, payload = self._queue.pop(0)
            try:
                proc = subprocess.Popen([sys.executable, "-m", "openstereo.core.bootstrap_worker"],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        env=env)
                self._proc = proc
                out, err = proc.communicate(payload)
                if proc.returncode != 0:
                    res = ValueError(f"worker process failed (exit {proc.returncode}): "
                                     f"{err.decode(errors='replace').strip()[-400:]}")
                else:
                    try:
                        res = pickle.loads(out)
                    except (pickle.UnpicklingError, EOFError) as exc:
                        res = ValueError(f"unreadable result from the worker process: {exc}")
            except OSError as exc:  # could not start the worker: reported
                res = ValueError(f"could not start the worker process: {exc}")
            finally:
                self._proc = None
            if self._closing:
                with self._lock:
                    self._worker_running = False
                return
            self._results.append((data, key, jkey, name, res))
            self._bootstrap_done.emit("")

    # ------------------------------------------------------------ background density
    def request_density(self, item: DatasetItem, method: str, n_nodes: int, weights, params: dict):
        """Compute a density in a thread; the plots redraw when it is stored."""
        data = item.data
        key, compute = data.density_job(method, n_nodes, weights, **params)
        jkey = (id(data), key)
        if jkey in self._density_jobs:
            return
        self._density_jobs[jkey] = data
        self.status.emit(_("Computing the density of {name}…").format(name=item.name))
        threading.Thread(target=self._run_density, args=(data, key, jkey, item.name, compute),
                         name="density", daemon=True).start()

    def _run_density(self, data, key, jkey, name, compute):
        try:
            res = compute()
            # also triangulate its grid on the sphere (cached), so drawing it does not pause
            from ..plotting.spherecontour import contourer_for
            contourer_for(res.nodes)
        except ValueError as exc:  # bad parameters: shown on the plot, as when drawing
            res = exc
        except Exception as exc:  # noqa: BLE001 - a bug: reported in the window, never lost in the thread
            import traceback
            res = RuntimeError(f"density computation failed: {exc}\n{traceback.format_exc()}")
        self._density_results.append((data, key, jkey, name, res))
        self._density_done.emit()

    def density_busy(self) -> bool:
        return bool(self._density_jobs)

    def _on_density_done(self):
        while self._density_results:
            data, key, jkey, name, res = self._density_results.pop(0)
            data.store_density(key, res)
            self._density_jobs.pop(jkey, None)
            if isinstance(res, RuntimeError):
                self.error.emit(f"{name}: {res}")
            else:
                self.status.emit(_("Density of {name} ready").format(name=name))
        self.notify(modified=False)

    def bootstrap_busy(self) -> bool:
        return bool(self._job_keys)

    def _on_bootstrap_done(self, _msg: str):
        while self._results:
            data, key, jkey, name, res = self._results.pop(0)
            data.store_bootstrap(key, res)
            self._job_keys.discard(jkey)
            if isinstance(res, ValueError):
                self.error.emit(_("Bootstrap of {name} failed: {error}").format(name=name, error=res))
            else:
                self.status.emit(_("Bootstrap of {name} finished ({n} replicates)").format(name=name, n=len(res.axes)))
        self.notify(modified=False)

    def shutdown(self):
        """Stop the background work (called when the window closes)."""
        self._closing = True
        self._queue.clear()
        proc = self._proc
        if proc is not None and proc.poll() is None:
            proc.kill()

    # ------------------------------------------------------------ notifications
    def _flush(self):
        """End of an event-loop pass with edits: one undo step, then one redraw."""
        self.history.record()
        self.changed.emit()

    def restored(self):
        """The project was put back to an earlier state (undo/redo)."""
        self.modified = True
        self.structure_changed.emit()
        self.current_changed.emit()
        self.selection_changed.emit()
        self.notify()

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
        self.status.emit(_("{n} of {total} measurements selected in '{name}'").format(
            n=len(index), total=len(item.data), name=item.name))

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
            self.error.emit(_("Nothing is selected. Choose a dataset and use a selection tool on the stereonet."))
            return None
        item, idx = sel
        if not keep_selected:
            idx = np.setdiff1d(np.arange(len(item.data)), idx)
        sub = item.data.subset(idx)
        n_sub = sum(1 for it in self.project.items if it.source.get("parent") == item.name) + 1
        src = dict(item.source)
        src["parent"] = item.name
        src["parent_rows"] = (np.asarray(sub.parent_index) + 1).tolist()
        new = self.add_item(_("{name} [subset {n}]").format(name=item.name, n=n_sub), sub, src)
        self.clear_selection()
        return new

    def digitize(self, item: DatasetItem | None, vector: np.ndarray, kind: str | None = None) -> DatasetItem:
        """Append one measurement clicked on the stereonet: to ``item`` when it is
        a digitized dataset, otherwise to a new one of ``kind`` ('planes': the
        click is the pole; 'lines'). Returns the dataset."""
        from ..core.datasets import LineSet, PlaneSet
        from ..core.orientation import vector_to_line
        t, p = (float(x) for x in vector_to_line(np.asarray(vector, float)))
        if item is not None and item.source.get("digitized") and item.kind in ("planes", "lines"):
            d = item.data
            if d.kind == "planes":
                item.data = PlaneSet(np.append(d.dipdir, (t + 180.0) % 360.0), np.append(d.dip, 90.0 - p))
            else:
                item.data = LineSet(np.append(d.trend, t), np.append(d.plunge, p))
            self.modified = True
            self.notify_structure()
            return item
        if kind not in ("planes", "lines"):
            raise ValueError("digitizing creates planes (click their poles) or lines")
        data = PlaneSet([(t + 180.0) % 360.0], [90.0 - p]) if kind == "planes" else LineSet([t], [p])
        n = sum(1 for it in self.project.items if it.source.get("digitized")) + 1
        label = _("digitized planes {n}") if kind == "planes" else _("digitized lines {n}")
        return self.add_item(label.format(n=n), data, {"digitized": True})

    def undo_digitize(self, item: DatasetItem) -> bool:
        """Remove the last measurement of a digitized dataset; removing its only
        measurement removes the dataset (datasets are never empty; S24)."""
        from ..core.datasets import LineSet, PlaneSet
        if not (item is not None and item.source.get("digitized") and len(item.data) >= 1):
            return False
        if len(item.data) == 1:
            self.remove_item(item)
            self.modified = True
            return True
        d = item.data
        item.data = PlaneSet(d.dipdir[:-1], d.dip[:-1]) if d.kind == "planes" else LineSet(d.trend[:-1], d.plunge[:-1])
        self.selection.pop(item.uid, None)
        self.modified = True
        self.notify_structure()
        return True

    def split_item(self, item: DatasetItem, groups: list, operation: str) -> list:
        """New datasets from row groups [(suffix, rows)], copying the parent's
        layers (styles and visibility)."""
        import copy
        made = []
        for suffix, rows in groups:
            rows = np.asarray(rows, int)
            if len(rows) == 0:
                continue
            sub = item.data.subset(rows)
            src = dict(item.source)
            src["parent"] = item.name
            src["parent_rows"] = (np.asarray(sub.parent_index) + 1).tolist()
            src["operation"] = operation
            new = self.project.add(f"{item.name} [{suffix}]", sub, src)
            new.layers = copy.deepcopy(item.layers)
            made.append(new)
        if made:
            self.current_item, self.current_layer = made[0], None
            self.notify_structure()
            self.current_changed.emit()
        return made

    def add_set_window(self, item: DatasetItem, corners=None, same_set_as: Layer | None = None) -> Layer:
        """New set-window layer. ``corners`` = (t1, p1, t2, p2) or (t1, p1, t2,
        p2, long_arc); ``same_set_as``: a set-window layer whose set the new
        window joins (union)."""
        from ..project import PALETTE, SetWindowStyle
        if same_set_as is not None:
            name, color = same_set_as.style.set_name, same_set_as.style.color
        else:
            used = {lyr.style.set_name for lyr in item.layers if lyr.kind == "set_window"}
            k = 1
            while _("Set {n}").format(n=k) in used:
                k += 1
            name = _("Set {n}").format(n=k)
            color = PALETTE[(k - 1) % len(PALETTE)]
        st = SetWindowStyle(set_name=name, color=color)
        if corners is not None:
            st.trend1, st.plunge1, st.trend2, st.plunge2 = (float(x) for x in corners[:4])
            st.long_arc = bool(corners[4]) if len(corners) > 4 else False
        layer = Layer("set_window", st, True)
        self.add_layer(item, layer)
        return layer

    def sets_to_datasets(self, item: DatasetItem) -> list:
        groups = [(name, np.flatnonzero(mask)) for name, mask in item.set_membership().items()]
        if not groups:
            raise ValueError("this dataset has no set windows")
        made = self.split_item(item, groups, _("set windows (overlap: {overlap})").format(overlap=item.set_overlap))
        for new in made:  # the new datasets are the sets themselves: drop the windows
            new.layers = [lyr for lyr in new.layers if lyr.kind != "set_window"]
        self.notify_structure()
        return made

    def set_weights(self, item: DatasetItem, sampling_line, max_weight: float):
        """Terzaghi weights of the measurements of ``item`` for a sampling line
        (trend, plunge), or None without a line."""
        from ..core.clustering import terzaghi_weights
        from ..core.orientation import line_to_vector
        from ..project import TERZAGHI_KINDS
        if sampling_line is None:
            return None
        if item.kind not in TERZAGHI_KINDS:
            raise ValueError("Terzaghi weights apply to planes (and fault planes) only")
        return terzaghi_weights(item.selection_vectors(), line_to_vector(*sampling_line), max_weight)

    def cluster_to_datasets(self, item: DatasetItem, k: int, seed: int = 0, method: str = "watson",
                            sampling_line=None, max_weight: float | None = None, m: float | None = None,
                            min_membership: float | None = None) -> list:
        """Automatic sets (core/clustering.py), one new dataset per set ("Set 1"
        the largest), placed just above the parent in the tree:
        * "watson": mixture of k Watson distributions and a uniform background;
          the measurements that fit the background best form a "Background"
          dataset;
        * "fuzzy": fuzzy k-means; measurements whose largest membership is below
          ``min_membership`` form an "Ambiguous" dataset.
        ``sampling_line`` (trend, plunge): Terzaghi weights for planes sampled
        along that line. The leftover datasets keep the parent's colour; the
        parent's windows are not copied: the groups are the sets."""
        from ..core.clustering import fuzzy_kmeans, watson_mixture
        from ..project import FUZZY_EXPONENT, FUZZY_MIN_MEMBERSHIP, TERZAGHI_MAX_WEIGHT
        max_weight = TERZAGHI_MAX_WEIGHT if max_weight is None else max_weight
        m = FUZZY_EXPONENT if m is None else m
        min_membership = FUZZY_MIN_MEMBERSHIP if min_membership is None else min_membership
        v = item.selection_vectors()
        if v is None:
            raise ValueError("this kind of dataset cannot be grouped into sets")
        if k < 1:
            raise ValueError("at least one set is needed")
        weights = self.set_weights(item, sampling_line, max_weight)
        if method == "watson":
            res = watson_mixture(v, k, seed, weights=weights)
            rest = _("Background")
            op = _("automatic sets: Watson mixture with a uniform background, k = {k}, seed {seed}").format(
                k=k, seed=seed)
        elif method == "fuzzy":
            res = fuzzy_kmeans(v, k, seed, m=m, min_membership=min_membership, weights=weights)
            rest = _("Ambiguous")
            op = _("automatic sets: fuzzy k-means (m = {m:g}, minimum membership {u:g}), k = {k}, seed {seed}").format(
                m=m, u=min_membership, k=k, seed=seed)
        else:
            raise ValueError(f"unknown clustering method {method!r}")
        if sampling_line is not None:
            op += _("; Terzaghi weights, sampling line {trend:03.0f}/{plunge:02.0f}, maximum {w:g}").format(
                trend=sampling_line[0], plunge=sampling_line[1], w=max_weight)
        groups = [(_("Set {n}").format(n=j + 1), np.flatnonzero(res.labels == j)) for j in range(k)]
        groups.append((rest, np.flatnonzero(res.labels == -1)))
        made = self.split_item(item, groups, op)
        # just above the parent, so that the new colours show on top of it
        items = self.project.items
        for new in made:
            items.remove(new)
        at = items.index(item)
        items[at:at] = made
        # each set gets its own colour, none equal to the parent's (the palette repeats after 7 sets);
        # the leftover measurements keep the parent's colour
        from ..project import PALETTE, apply_color, dataset_color
        colors = [c for c in PALETTE if c.lower() != dataset_color(item).lower()]
        n_sets = int((res.sizes > 0).sum())  # split_item skips empty groups; the leftovers come last
        for j, new in enumerate(made):
            new.layers = [lyr for lyr in new.layers if lyr.kind != "set_window"]
            if j < n_sets:
                apply_color(new, colors[j % len(colors)])
        self.notify_structure()
        self.status.emit(_("{name}: {k} sets of {sizes} measurements (mean angle to the set axis {angles} deg); "
                           "{b} left apart").format(
            name=item.name, k=k, sizes=", ".join(str(int(s)) for s in res.sizes),
            angles=", ".join(f"{a:.1f}" for a in res.mean_angle), b=int((res.labels == -1).sum())))
        return made

    def split_by_cd(self, item: DatasetItem, k: float, n_nodes: int) -> list:
        res = item.data.dihedra("delvaux", n_nodes, reject_k=k)
        known = item.data.kinematics[2]
        unknown = np.flatnonzero(~known)
        op = _("counting deviation > mean + {k:g} s.d. (Delvaux & Sperner 2003), iterated; "
               "{n} rejected").format(k=k, n=len(res.rejected))
        groups = [(_("CD compatible"), res.used), (_("CD incompatible"), res.rejected)]
        if len(unknown):
            groups.append((_("unknown sense"), unknown))
        made = self.split_item(item, groups, op)
        msg = _("{name}: {ok} compatible, {bad} incompatible").format(
            name=item.name, ok=len(res.used), bad=len(res.rejected))
        if len(unknown):
            msg += _(", {n} of unknown sense").format(n=len(unknown))
        self.status.emit(msg)
        return made

    # ------------------------------------------------------------ project files
    def new_project(self):
        self.project = Project()
        self.selection = {}
        self.current_item = self.current_layer = None
        self.modified = False
        self.history.reset()
        self.structure_changed.emit()
        self.current_changed.emit()
        self.notify(modified=False)

    def load_project(self, path: str | Path):
        proj = Project.load(path)
        self.project = proj
        self.selection = {}
        self.current_item = self.current_layer = None
        self.modified = False
        self.history.reset()
        self.structure_changed.emit()
        self.current_changed.emit()
        self.notify(modified=False)
        note = proj.unavailable_note()
        if note:
            self.error.emit(f"{Path(path).name}: {note}")

    def save_project(self, path: str | Path):
        self.project.save(path)
        self.modified = False
