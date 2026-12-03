"""Stereonet rendering with matplotlib (no Qt).

:class:`StereonetRenderer` draws a :class:`~openstereo.project.Project` on a
matplotlib Figure. All curves are generated in 3-D and projected through a
:class:`~openstereo.core.projection.View`, so equal-area/equal-angle, lower/
upper hemisphere and arbitrary rotations share one code path. The same
renderer is used by the GUI and for headless export (scripts, tests).
"""
from __future__ import annotations

import numpy as np
from matplotlib import patheffects
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch

from .markers import edge_for
from matplotlib.ticker import MaxNLocator
from matplotlib.tri import Triangulation

from ..core.geometry import (
    cardinal_points,
    great_circle_points,
    lower_great_circles,
    net_grid_polylines,
    project_polylines,
    small_circle_points,
)
from ..core.orientation import to_lower_hemisphere, vector_to_line
from ..core.density import fibonacci_hemisphere
from ..core.projection import View
from ..i18n import N_, _
from ..project import GRID_DETAIL, Project, grid_warning

__all__ = ["StereonetRenderer", "view_from_settings", "contour_levels", "tendency_levels", "CARDINAL_LABELS"]

# letters of the cardinal points drawn on the plots (keys: core.geometry.cardinal_points)
CARDINAL_LABELS = {"N": N_("N"), "E": N_("E"), "S": N_("S"), "W": N_("W")}

SIGMA_LABELS = ("σ1", "σ2", "σ3")

GRID_Z = 180
# the primitive and its ticks: above the grid and the density fills (clipped to it), below the data, so
# a pole on the rim (a vertical plane, a horizontal line) is drawn whole, not crossed by the circle
PRIMITIVE_Z = 190


def view_from_settings(vs) -> View:
    return View(vs.projection, vs.hemisphere, np.asarray(vs.rotation, float))


def _parse_levels(text: str) -> np.ndarray:
    """Sorted list of distinct contour levels typed by the user (comma or semicolon separated)."""
    try:
        lv = np.array(sorted(float(x) for x in text.replace(";", ",").split(",") if x.strip()))
    except ValueError:
        raise ValueError(f"invalid custom contour levels: {text!r}") from None
    if lv.size < 2:
        raise ValueError("at least two custom contour levels are needed")
    if not np.all(np.isfinite(lv)):
        raise ValueError(f"custom contour levels must be finite numbers: {text!r}")
    if np.any(np.diff(lv) == 0.0):
        raise ValueError(f"repeated custom contour level: {text!r}")
    return lv


def contour_levels(values: np.ndarray, style) -> np.ndarray:
    vmax = float(np.max(values))
    vmin = float(np.min(values))
    if style.levels == "custom":
        return _parse_levels(style.custom_levels)
    lo = 0.0 if style.levels == "zero-max" else vmin
    if vmax <= lo:
        return np.array([lo, lo + 1.0])
    lv = MaxNLocator(style.n_levels, min_n_ticks=2).tick_values(lo, vmax)
    lv = lv[(lv >= lo) & (lv <= vmax + 1e-12)]
    if lv[-1] < vmax:
        lv = np.append(lv, vmax)
    return lv


def tendency_levels(values: np.ndarray, style, upper: float = 1.0) -> np.ndarray:
    """Contour levels of a tendency map, bounded to [0, ``upper``] (1 for the
    dilation and the normalised slip tendency; Ts max for the slip tendency).

    ``style`` is a :class:`~openstereo.project.PaleostressStyle`:
    ``zero-one`` gives ``tendency_n_levels`` equal intervals over the whole
    range, ``min-max`` "nice" levels spanning the values of this map, and
    ``custom`` the user's list, which must lie within [0, upper].
    """
    mode = style.tendency_levels
    if mode == "zero-one":
        return np.linspace(0.0, upper, style.tendency_n_levels + 1)
    if mode == "custom":
        lv = _parse_levels(style.tendency_custom_levels)
        if lv[0] < 0.0 or lv[-1] > upper + 1e-12:
            raise ValueError(f"tendency levels must lie between 0 and {upper:.3g}, "
                             f"got {style.tendency_custom_levels!r}")
        return lv
    if mode == "min-max":
        vmin, vmax = float(np.min(values)), float(np.max(values))
        if vmax - vmin < 1e-9:  # isotropic tensor in the plane: a constant map
            return np.array([max(vmin - 0.05 * upper, 0.0), min(vmax + 0.05 * upper, upper)])
        # "nice" round levels enclosing the values of the map, kept inside [0, upper]
        lv = MaxNLocator(style.tendency_n_levels, min_n_ticks=2).tick_values(vmin, vmax)
        lv = np.round(lv[(lv >= -1e-12) & (lv <= upper + 1e-12)], 12)
        lo = lv[lv <= vmin + 1e-12]
        hi = lv[lv >= vmax - 1e-12]
        lv = lv[(lv >= (lo[-1] if lo.size else 0.0)) & (lv <= (hi[0] if hi.size else upper))]
        if lv[0] > vmin:
            lv = np.insert(lv, 0, 0.0)
        if lv[-1] < vmax:
            lv = np.append(lv, upper)
        return lv
    raise ValueError(f"unknown tendency level mode {mode!r}")


CONTOUR_ENGINES = ("sphere", "triangulation")


class StereonetRenderer:
    """Draws a project on a matplotlib figure.

    ``contour_engine``: "sphere" contours density and dihedra maps once on
    the sphere and re-projects them for each view (fast rotation, see
    :mod:`.spherecontour`); "triangulation" triangulates the projected nodes
    and runs ``tricontourf`` for every view.

    While drawing, artists that follow the view rotation register an update
    function (:meth:`mover`); :mod:`.blit` uses them to rotate without
    redrawing the figure. Other view-dependent artists of a layer are hidden
    during such a drag; maps among them (tendency, dihedra fields) register a
    draft (:meth:`draft`), a simplified stand-in built when the drag starts.
    """

    def __init__(self, figure, contour_engine: str = "sphere"):
        self.fig = figure
        self.ax = None
        self.cax = None
        self.view: View | None = None
        self.primitive: Circle | None = None
        self.errors: list[str] = []
        if contour_engine not in CONTOUR_ENGINES:
            raise ValueError(f"unknown contour engine {contour_engine!r}")
        self.contour_engine = contour_engine
        self.movers: list[tuple] = []  # (artist, update(view)) of the last draw
        self.drag_hidden: list = []  # view-dependent artists that cannot be moved
        self.static_artists: list = []  # drawn once per view settings (net grid)
        self.drafts: list = []  # factories of drag stand-ins for hidden artists
        self.vs = None
        # interactive use: large densities are left to the caller (pending_density)
        # instead of being computed while drawing
        self.defer_density = False
        self.pending_bootstrap: list = []
        self.pending_density: list = []

    DEFER_MIN_PAIRS = 10_000_000  # data x grid nodes above which a density is deferred
    DEFER_DIGGLE_FISHER_N = 300  # automatic k by cross-validation costs O(n^2)

    def _defer(self, data, n_nodes: int, params: dict) -> bool:
        if not self.defer_density:
            return False
        return (len(data) * n_nodes > self.DEFER_MIN_PAIRS
                or (params.get("k") == "diggle_fisher" and len(data) > self.DEFER_DIGGLE_FISHER_N))

    def mover(self, artist, update):
        """Register an artist drawn for the current view and the function
        ``update(view)`` that moves it to another view (fast rotation).
        For the drawing functions of plugin layers too."""
        self.movers.append((artist, update))
        return artist

    def draft(self, factory):
        """Register a draft for view-dependent artists that cannot be moved
        cheaply (maps contoured for one view): ``factory()`` adds simplified
        artists to the axes and returns ``[(artist, update(view)), ...]``.
        It is called only when a fast-rotation drag starts; while dragging,
        the draft is shown in place of the hidden artists, and the full draw
        after the release removes it. For plugin layers too."""
        self.drafts.append(factory)

    def _draft_contour(self, nodes, values, levels, *, cmap, filled, lines, line_color, line_width, zorder,
                       alpha=1.0, linestyle="-", extend_max=False):
        """Draft of a map contoured with triangulation: the same values and
        levels contoured on the sphere (no labels)."""
        ax = self.ax

        def build():
            from .spherecontour import contour_artist
            art = contour_artist(ax, nodes, values, levels, cmap=cmap, filled=filled, lines=lines,
                                 line_color=line_color, line_width=line_width, zorder=zorder,
                                 extend_max=extend_max)
            if art.fill is not None:
                art.fill.set_alpha(alpha)
            if art.line is not None:
                art.line.set_linestyle(linestyle)
            upd = lambda vw: art.update(vw.rotation, vw.projection, vw.hemisphere)  # noqa: E731
            return [(a, upd if i == 0 else (lambda vw: None)) for i, a in enumerate(art.artists)]
        self.draft(build)

    def _new_artists(self, before: set) -> list:
        return [a for a in self.ax.get_children() if id(a) not in before]

    # ------------------------------------------------------------------
    def setup_axes(self, vs):
        self.fig.clear()
        self.ax = self.fig.add_axes([0.02, 0.03, 0.62, 0.94])
        self.ax.set_aspect("equal", adjustable="box", anchor="W")
        self.ax.set_xlim(-1.08, 1.08)
        self.ax.set_ylim(-1.08, 1.08)
        self.ax.set_axis_off()
        self.cax = None

    def draw(self, project: Project, selection: dict[int, np.ndarray] | None = None):
        vs = project.view
        self.view = view = view_from_settings(vs)
        self.errors = []
        self.pending_bootstrap = []  # (item, layer) whose bootstrap is not computed yet
        self.pending_density = []  # (item, method, n_nodes, weights, params) not computed yet
        self._symbol_drawn = False
        self.movers, self.drag_hidden, self.static_artists, self.drafts = [], [], [], []
        self.vs = vs
        self.setup_axes(vs)
        ax = self.ax
        fs = vs.font_size
        self.primitive = Circle((0, 0), 1.0, transform=ax.transData, fill=False, lw=1.2,
                                ec="black", zorder=PRIMITIVE_Z)
        ax.add_patch(Circle((0, 0), 1.0, fc="white", ec="none", zorder=-10))
        before = {id(a) for a in ax.get_children()}
        self._draw_net(vs, view)
        self.drag_hidden += [a for a in self._new_artists(before) if a not in self.static_artists]
        legend_handles = []
        colorbar_done = False
        counter = 0
        # Layers are stacked by category (densities at the bottom, then
        # curves, points and statistics); within a category the order of the
        # layer tree is kept (first item on top).
        for item in reversed(project.items):
            if not item.visible:
                continue
            for layer in reversed(item.layers):
                if not layer.visible or layer.target != "stereonet":
                    continue
                counter += 1
                z = layer.type.zbase + counter
                before = {id(a) for a in ax.get_children()}
                n_movers = len(self.movers)
                try:
                    h, cs = self._draw_layer(item, layer, view, z, fs)
                except ValueError as exc:  # parameter problems are shown, not hidden
                    self.errors.append(f"{item.name} / {_(layer.label)}: {exc}")
                    continue
                finally:
                    moved = {id(a) for a, _ in self.movers[n_movers:]}
                    self.drag_hidden += [a for a in self._new_artists(before) if id(a) not in moved]
                legend_handles.extend(h)
                if cs is not None and getattr(layer.style, "colorbar", False) and not colorbar_done:
                    self._colorbar(cs, layer, item, fs)
                    colorbar_done = True
        if selection:
            for item in project.items:
                idx = selection.get(item.uid)
                if idx is None or len(idx) == 0 or not item.visible:
                    continue
                if self._selection_on_circles(item):
                    v = item.selection_vectors()[idx]
                    (hl,) = ax.plot(*lower_great_circles(v, view), color="#ffcc00", lw=4.0, alpha=0.7,
                                    zorder=700, solid_capstyle="round")
                    self._move_great_circles(hl, v)
                    continue
                X, Y = item.plot_xy(view, idx)
                (ring,) = ax.plot(X, Y, ls="none", marker="o", ms=9, mfc="none", mec="#ffcc00", mew=2.0,
                                  zorder=700, clip_on=False)
                self.mover(ring, lambda vw, a=ring, it=item, i=idx: a.set_data(*it.plot_xy(vw, i)))
        ax.add_patch(self.primitive)
        if vs.legend and legend_handles:
            ax.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(1.02, 1.0),
                      fontsize=fs, frameon=False, borderaxespad=0.0)
        if self.errors:
            ax.text(-1.05, -1.07, "\n".join(self.errors), color="#b2182b", fontsize=fs,
                    va="bottom", ha="left", zorder=800)

    @staticmethod
    def _selection_on_circles(item) -> bool:
        """Highlight selected planes on their great circles (S22): when the
        great circles (or fault planes) are shown and the poles are not, rings
        at the pole positions would mark empty places."""
        shown = {lyr.kind for lyr in item.layers if lyr.visible and lyr.target == "stereonet"}
        return bool(shown & {"great_circles", "fault_planes"}) and not shown & {"poles", "fault_poles"}

    # ------------------------------------------------------------------ net
    def _draw_net(self, vs, view: View):
        ax = self.ax
        fs = vs.font_size
        if vs.grid:
            # The grid belongs to the projection frame (like a real net under
            # a rotating tracing), so it is drawn with an un-rotated view.
            fixed = View(view.projection, "lower")
            X, Y = project_polylines(net_grid_polylines(vs.grid_spacing), fixed, axial=False)
            self.static_artists += ax.plot(X, Y, color=vs.grid_color, lw=0.5, zorder=GRID_Z)
        if view.is_rotated:
            # geographic horizontal plane and vertical
            Xh, Yh = lower_great_circles(np.array([[0.0, 0.0, 1.0]]), view)
            ax.plot(Xh, Yh, color="#555555", lw=0.9, ls="--", zorder=GRID_Z + 1)
            X, Y = view.project_axes(np.array([0.0, 0.0, -1.0]))
            ax.plot(X, Y, marker="+", color="#555555", ms=10, zorder=GRID_Z + 1)
            if vs.cardinal:
                for name, pos in cardinal_points(view).items():
                    if pos is None:
                        continue
                    t = ax.text(pos[0], pos[1], _(CARDINAL_LABELS[name]), ha="center", va="center", fontsize=fs,
                                fontweight="bold", color="#404040", zorder=600)
                    t.set_path_effects([patheffects.withStroke(linewidth=3, foreground="white")])
            return
        if vs.center_cross:
            ax.plot([-0.03, 0.03], [0, 0], color="black", lw=0.8, zorder=GRID_Z + 1)
            ax.plot([0, 0], [-0.03, 0.03], color="black", lw=0.8, zorder=GRID_Z + 1)
        if vs.ticks or vs.cardinal_ticks:
            # the 10-degree ticks include the cardinal ones; either can be on alone
            az = np.radians(np.arange(0, 360, 10 if vs.ticks else 90))
            segs = [[(np.sin(a), np.cos(a)), (1.025 * np.sin(a), 1.025 * np.cos(a))] for a in az]
            ax.add_collection(LineCollection(segs, colors="black", linewidths=0.8, zorder=PRIMITIVE_Z + 1))
        if vs.cardinal:
            sign = -1.0 if vs.hemisphere == "upper" else 1.0
            ax.text(0, 1.06, _(CARDINAL_LABELS["N"]), ha="center", va="bottom", fontsize=fs + 1, fontweight="bold")
            if sign < 0:
                ax.text(0, -1.06, _("(upper hemisphere)"), ha="center", va="top", fontsize=fs - 1)

    # ------------------------------------------------------------------ layers
    def _draw_layer(self, item, layer, view: View, z: int, fs: float):
        t = layer.type
        if t.draw is not None:  # layer of a plugin
            out = t.draw(self, item, layer, view, z, fs)
            return out if isinstance(out, tuple) else (out, None)
        k = layer.kind
        d = item.data
        st = layer.style
        ax = self.ax
        name = item.name
        handles = []
        cs = None
        if k in ("poles", "points", "slickenlines", "fault_poles"):
            v = d.lines.vectors if k == "slickenlines" else d.planes.vectors if k == "fault_poles" else d.vectors
            X, Y = view.project_axes(v)
            (h,) = ax.plot(X, Y, ls="none", marker=st.marker, ms=st.size, mfc=st.color,
                           mec=edge_for(st.marker, st.color, st.edgecolor), mew=st.edgewidth, alpha=st.alpha, zorder=z, label=f"{name} ({layer.legend_label})",
                           clip_on=False)
            self._move_axes(h, v)
            handles.append(h)
        elif k in ("great_circles", "fault_planes"):
            v = d.vectors if k == "great_circles" else d.planes.vectors
            X, Y = lower_great_circles(v, view)
            (h,) = ax.plot(X, Y, color=st.color, lw=st.width, ls=st.linestyle, alpha=st.alpha, zorder=z,
                           label=f"{name} ({layer.legend_label})")
            self._move_great_circles(h, v)
            handles.append(h)
        elif k == "contours":
            if len(d) < 1:
                raise ValueError(_("no data"))
            tw = item.terzaghi_weights()
            n_nodes, kw = GRID_DETAIL[st.grid], st.density_kwargs()
            res = d.density(st.method, n_nodes, weights=tw, compute=not self._defer(d, n_nodes, kw), **kw)
            if res is None:  # large: computed in the background, drawn when ready
                self.pending_density.append((item, st.method, n_nodes, tw, kw))
                handles.append(Line2D([], [], ls="none", label=_("{name} density: computing…").format(name=name)))
                return handles, None
            cs = self._contour(res.nodes, res.values, st, view, z)
            if res.method == "fisher" and len(res.params) == 2:  # automatic k
                from ..core.density import K_RULES
                handles.append(Line2D([], [], ls="none", label=_("{name} contours: k = {k}\n({rule})").format(
                    name=name, k=f"{res.params[0]:.1f}", rule=_(K_RULES[res.params[1]]))))
            warn = grid_warning(res, len(d), st.grid)
            if warn:  # a36 report: narrow kernels on a coarse grid lose their peaks
                handles.append(Line2D([], [], ls="none", label=_("{name} contours: {warning}").format(
                    name=name, warning=warn.replace(": ", ":\n", 1).replace("; ", ";\n"))))
            if tw is not None:
                tv = item.traverse
                handles.append(Line2D([], [], ls="none", label=(
                    _("{name} contours Terzaghi-weighted (linear traverse, min. angle {angle}°)") if tv.kind == "linear"
                    else _("{name} contours Terzaghi-weighted (planar traverse, min. angle {angle}°)")).format(
                    name=name, angle=f"{tv.min_angle:g}")))
            if st.show_max:
                self._mark_max(res, view, z, fs)
        elif k == "dihedra":
            handles_d, cs = self._dihedra(item, layer, view, z, fs)
            handles += handles_d
        elif k == "eigen":
            e = d.eigen
            if e is None:
                raise ValueError(_("eigenvectors need at least 3 measurements"))
            for i in st.shown("pole"):
                c = st.colors[i]
                X, Y = view.project_axes(e.eigenvectors[i])
                t, p = e.attitudes[i]
                (h,) = ax.plot([X], [Y], ls="none", marker=st.marker, ms=st.size, mfc=c, mec=edge_for(st.marker, c, "black"),
                               mew=0.6, zorder=z + 0.5, label=f"{name} V{i + 1} {t:05.1f}/{p:04.1f}",
                               clip_on=False)
                self._move_axes(h, e.eigenvectors[i])
                handles.append(h)
                if st.labels:
                    self._label(X, Y, f"V{i + 1}", fs, z)
            for i in st.shown("plane"):
                v = e.eigenvectors[i][None]
                t, p = e.attitudes[i]
                what = _(" (best-fit girdle)") if i == 2 else ""
                X, Y = lower_great_circles(v, view)
                (h,) = ax.plot(X, Y, color=st.colors[i], lw=st.plane_width, ls=st.plane_linestyle, zorder=z,
                               label=_("{name} plane ⊥ V{i} {attitude}").format(
                                   name=name, i=i + 1, attitude=f"{(t + 180) % 360:05.1f}/{90 - p:04.1f}") + what)
                self._move_great_circles(h, v)
                handles.append(h)
        elif k == "fisher":
            f = d.fisher(st.confidence)
            if f is None:
                raise ValueError(_("Fisher statistics need at least 2 measurements"))
            X, Y = view.project_axes(f.mean)
            t, p = f.mean_attitude
            (h,) = ax.plot([X], [Y], ls="none", marker=st.marker, ms=st.size, mfc=st.color,
                           mec=edge_for(st.marker, st.color, "black"), mew=0.6, zorder=z + 0.5, clip_on=False,
                           label=_("{name} mean {attitude}").format(name=name, attitude=f"{t:05.1f}/{p:04.1f}"))
            self._move_axes(h, f.mean)
            handles.append(h)
            if st.cone and 0 < f.alpha < 90:
                pts = small_circle_points(f.mean, f.alpha)
                X, Y = project_polylines(pts, view, axial=True)
                (h,) = ax.plot(X, Y, color=st.cone_color, lw=st.cone_width, zorder=z,
                               label=f"{name} α{100 * st.confidence:g} = {f.alpha:.1f}°")
                self._move_polylines(h, pts)
                handles.append(h)
        elif k == "small_circles":
            pts = small_circle_points(d.vectors, d.alpha)
            X, Y = project_polylines(pts, view, axial=True)
            (h,) = ax.plot(X, Y, color=st.color, lw=st.width, ls=st.linestyle, zorder=z,
                           label=_("{name} (small circles)").format(name=name))
            self._move_polylines(h, pts)
            handles.append(h)
            if st.axes:
                X, Y = view.project_axes(d.vectors)
                (a,) = ax.plot(X, Y, ls="none", marker=st.axis_marker, ms=st.axis_size, color=st.color, zorder=z)
                self._move_axes(a, d.vectors)
        elif k in ("angelier", "slip_linear"):
            handles += self._fault_arrows(item, layer, view, z)
        elif k == "pt_axes":
            P, T, B = d.pt
            for vecs, mk, col, lab in ((P, st.p_marker, st.p_color, "P"), (T, st.t_marker, st.t_color, "T")):
                X, Y = view.project_axes(vecs)
                (h,) = ax.plot(X, Y, ls="none", marker=mk, ms=st.size, mfc=col, mec="black", mew=0.6,
                               zorder=z, label=_("{name} {P_or_T} axes").format(name=name, P_or_T=lab), clip_on=False)
                self._move_axes(h, vecs)
                handles.append(h)
        elif k == "paleostress":
            h_p, cs = self._paleostress(item, layer, view, z, fs)
            handles += h_p
        elif k == "set_window":
            handles += self._set_window(item, layer, view, z)
        else:
            raise ValueError(f"layer kind {k!r} cannot be drawn on a stereonet")
        return handles, cs

    def _dihedra(self, item, layer, view: View, z, fs):
        from ..core.density import DensityResult
        from ..core.dihedra import METHODS as DMETHODS
        ax, st, d = self.ax, layer.style, item.data
        res = d.dihedra(st.method, GRID_DETAIL[st.grid], **st.analysis_kwargs())
        handles = []
        if st.display == "dots":
            # graduated symbols on a coarse grid (as TENSOR / Win-Tensor): dot area ~ P %
            from ..core.dihedra import compressional, continuous_tensor
            n_all, s_all, _known, _sense = d.kinematics
            coarse = fibonacci_hemisphere(400)
            if st.method == "continuous":
                S = continuous_tensor(n_all[res.used], s_all[res.used])
                pv = 50.0 * (1.0 + np.einsum("ki,ij,kj->k", coarse, S, coarse))
            else:
                pv = 100.0 * compressional(n_all[res.used], s_all[res.used], coarse).mean(axis=1)
            pts = np.vstack((coarse, -coarse))
            vals2 = np.concatenate((pv, pv))

            def place(vw, a=None):
                dsp = vw.to_display(pts)
                keep = dsp[:, 2] <= 1e-9
                X, Y = vw.project_display_lower(dsp[keep])
                sizes = (vals2[keep] / 100.0) * st.dot_size ** 2
                if a is not None:
                    a.set_offsets(np.column_stack((X, Y)))
                    a.set_sizes(sizes)
                return X, Y, sizes

            X, Y, sizes = place(view)
            dots = ax.scatter(X, Y, s=sizes, c=st.dot_color, edgecolors="none", zorder=z, clip_on=False)
            self.mover(dots, lambda vw, a=dots: place(vw, a))
            handles.append(Line2D([], [], ls="none", marker="o", mfc=st.dot_color, mec="none",
                                  label=_("{name} % compressional (dot area)").format(name=item.name)))
            cs = None
        else:
            cs = self._contour(res.nodes, res.values, st, view, z)
        if st.method == "angelier_mechler" and st.show_max:
            self._mark_max(DensityResult(res.nodes, res.values, res.values, "%", "dihedra", ()), view, z, fs)
        red, blue = "#d62728", "#1f77b4"
        if st.method == "delvaux" and st.show_fields:
            # regions whose mean orientations give sigma1 (100 % P) and sigma3 (0 % P)
            for mask, col, lab in ((res.values >= 100.0 - 1e-9, red, _("100 % P region → σ1")),
                                   (res.values <= 1e-9, blue, _("0 % P region → σ3"))):
                self._region(res.nodes, mask, view, z, col, fill_alpha=0.35)
                handles.append(Patch(facecolor=col, alpha=0.35, edgecolor=col, label=lab))
            if len(res.rejected):
                X, Y = lower_great_circles(d.planes.vectors[res.rejected], view)
                (h,) = ax.plot(X, Y, color="#ff7f0e", lw=1.8, ls="--", zorder=z + 0.4,
                               label=_("rejected (CD), rows\n{rows}").format(
                                   rows=", ".join(str(i + 1) for i in res.rejected)))
                handles.append(h)
        if st.method == "lisle" and st.show_fields and res.sigma1_field is not None:
            th = st.field_threshold
            rd1, rd3 = res.values >= th - 1e-9, res.values <= 100.0 - th + 1e-9
            for rd, tri_f, col, lab in ((rd1, res.sigma1_field, red, "σ1"), (rd3, res.sigma3_field, blue, "σ3")):
                # right-dihedra field (dashed outline) and what survives the trihedra test (filled)
                self._region(res.nodes, rd, view, z, col, fill_alpha=0.0, ls="--", lw=1.2)
                self._region(res.nodes, tri_f, view, z, col, fill_alpha=0.55)
                handles.append(Line2D([], [], color=col, ls="--", label=_("{sigma} field, right dihedra ({n})").format(
                    sigma=lab, n=int(rd.sum()))))
                handles.append(Patch(facecolor=col, alpha=0.55, edgecolor=col,
                                     label=_("{sigma} field, trihedra ({n})").format(sigma=lab, n=int(tri_f.sum()))))
        if res.axes is not None and st.show_axes:
            for i, c in enumerate(("#d62728", "#2ca02c", "#1f77b4")):
                X, Y = view.project_axes(res.axes[i])
                t, p = res.attitudes[i]
                (h,) = ax.plot([X], [Y], ls="none", marker="s", ms=9, mfc=c, mec="black", mew=0.8,
                               zorder=z + 0.6, clip_on=False,
                               label=_("{name} {sigma} {attitude} (dihedra)").format(
                                   name=item.name, sigma=SIGMA_LABELS[i], attitude=f"{t:05.1f}/{p:04.1f}"))
                self._move_axes(h, res.axes[i])
                handles.append(h)
                self._label(X, Y, SIGMA_LABELS[i], fs, z)
        if st.method == "delvaux" and res.axes is not None:
            if st.shmax and not view.is_rotated:
                handles += self._shmax_arrows(res.regime()[2], view, z)
            if st.stress_symbol:
                self._stress_symbol(res.tensor(), np.array([-1.0, -res.ratio, 0.0]), res.axes)
        note = _(DMETHODS[st.method])
        if st.method == "delvaux":
            note += "\n" + _("R = {R}, {n} faults").format(R=f"{res.ratio:.2f}", n=len(res.used)) + (
                _(", {n} rejected").format(n=len(res.rejected)) if len(res.rejected) else "")
        if st.method == "continuous":
            note += "\n" + _("P % = 50 (1 + mean of -2 (u·n)(u·s)), {n} faults").format(n=len(res.used))
        if res.info.get("heterogeneous"):
            note += "\n" + _("σ1 or σ3 field fully eliminated:\nlower the field threshold")
        handles.append(Line2D([], [], ls="none", label=note))
        return handles, cs

    def _paleostress(self, item, layer, view: View, z, fs):
        from ..core.paleostress import METHODS
        ax, st, d = self.ax, layer.style, item.data
        res = d.paleostress(st.method, **st.inversion_kwargs())
        handles = []
        cs = None
        if st.tendency:
            # dilation (Ferrill et al. 1999) or slip (Morris et al. 1996)
            # tendency of planes as a function of their pole
            nodes = fibonacci_hemisphere(GRID_DETAIL["high"])
            tend, upper, label = st.tendency_map(res)
            td = tend(nodes)
            zt = 150  # above density / dihedra maps, under curves and points
            pts = np.vstack((nodes, -nodes))
            vals = np.concatenate((td, td))
            dsp = view.to_display(pts)
            keep = dsp[:, 2] <= 0.08
            X, Y = view.project_display_lower(dsp[keep])
            levels = tendency_levels(vals[keep], st, upper)
            tri = Triangulation(X, Y)
            if st.tendency_filled:
                v = vals[keep]
                covers = levels[0] <= v.min() and levels[-1] >= v.max()
                cs = ax.tricontourf(tri, v, levels=levels, cmap=st.tendency_cmap, alpha=st.tendency_alpha,
                                    extend="neither" if covers else "both", zorder=zt)
                cs.set_clip_path(self.primitive)
            if st.tendency_lines:
                cl = ax.tricontour(tri, vals[keep], levels=levels, colors=st.tendency_line_color,
                                   linewidths=st.tendency_line_width, zorder=zt + 0.5)
                cl.set_clip_path(self.primitive)
                if st.tendency_line_labels:
                    for t in ax.clabel(cl, fontsize=fs - 2, fmt="%.2g", inline=True):
                        t.set_clip_path(self.primitive)
                if cs is None:
                    cs = cl
            if st.tendency_filled or st.tendency_lines:
                self._draft_contour(nodes, td, levels, cmap=st.tendency_cmap, filled=st.tendency_filled,
                                    lines=st.tendency_lines, line_color=st.tendency_line_color,
                                    line_width=st.tendency_line_width, zorder=zt, alpha=st.tendency_alpha,
                                    extend_max=bool(td.max() > levels[-1]))
            if st.tendency_poles:
                n_all = d.kinematics[0]
                Xp, Yp = view.project_axes(to_lower_hemisphere(n_all))
                (h,) = ax.plot(Xp, Yp, ls="none", marker="o", ms=3.5, mfc="black", mec="white", mew=0.4,
                               zorder=zt + 1, label=_("{name} fault poles").format(name=item.name))
                self._move_axes(h, to_lower_hemisphere(n_all))
                handles.append(h)
            td_f = tend(d.kinematics[0])
            shown = _("colours") if st.tendency_filled else (_("contours") if st.tendency_lines else _("not drawn"))
            handles.append(Line2D([], [], ls="none", label=_("{map} ({shown})\nfaults: median {median}").format(
                map=label, shown=shown, median=f"{np.median(td_f):.2f}")))
        if st.bootstrap:
            try:
                b = d.paleostress_bootstrap(st.method, compute=False, **st.bootstrap_kwargs())
            except ValueError as exc:
                self.errors.append(_("{name}: bootstrap failed: {error}").format(name=item.name, error=exc))
                b = False
            if b is False:
                pass
            elif b is None:
                self.pending_bootstrap.append((item, layer))
                handles.append(Line2D([], [], ls="none", label=_("bootstrap ({n}): computing…").format(n=st.n_boot)))
            else:
                cones = b.cone(res.axes, st.confidence)
                for i, c in enumerate((st.color1, st.color2, st.color3)):
                    Xb, Yb = view.project_axes(b.axes[:, i, :])
                    (hb,) = ax.plot(Xb, Yb, ls="none", marker=".", ms=st.cloud_size, color=c, alpha=0.5,
                                    zorder=z + 0.1, clip_on=False, rasterized=len(Xb) > 2000)
                    self._move_axes(hb, b.axes[:, i, :])
                note = _("bootstrap {done}/{n} (seed {seed})\n{conf} % within {cones}").format(
                    done=len(b.axes), n=b.n_boot, seed=b.seed, conf=f"{st.confidence:g}",
                    cones=", ".join(f"{SIGMA_LABELS[i]} {cones[i]:.0f}°" for i in range(3)))
                lo, hi = b.phi_interval(st.confidence)
                if np.isfinite(lo):
                    note += f"\nφ {lo:.2f}–{hi:.2f}"
                if b.failed:
                    note += "\n" + _("{n} replicates failed").format(n=b.failed)
                handles.append(Line2D([], [], ls="none", label=note))
        method = _(METHODS[st.method])
        short = method.split(" (")[0] if "(" in method else method
        if st.resolved_shear and res.tensor is not None:
            # predicted (resolved shear) slip of each fault, drawn like the
            # Angelier plot, to compare with the measured slickenlines
            n_all, _s, _known, _sense = d.kinematics
            used = res.used
            T = res.tensor
            nu = res.info["normals"] if "normals" in res.info else n_all[used]  # Vavryčuk: chosen planes
            t = nu @ T.T
            tau = t - np.sum(t * nu, axis=1, keepdims=True) * nu
            tau = tau / np.linalg.norm(tau, axis=1, keepdims=True)
            base = to_lower_hemisphere(tau)
            X, Y = view.project_axes(base)
            sd = view.to_display(tau)
            sgn = -1.0 if view.hemisphere == "upper" else 1.0
            U, V = sd[:, 0] * sgn, sd[:, 1] * sgn
            nrm = np.hypot(U, V)
            ok = nrm > 1e-9
            ax.quiver(X[ok], Y[ok], (U[ok] / nrm[ok]) * 0.07, (V[ok] / nrm[ok]) * 0.07, angles="xy",
                      scale_units="xy", scale=1.0, color=st.shear_color, width=0.003, headwidth=4,
                      headlength=5, headaxislength=4.5, zorder=z + 0.2)
            handles.append(Line2D([], [], color=st.shear_color, marker=r"$\rightarrow$", ls="none", ms=10,
                                  label=_("{name} resolved shear ({method})").format(name=item.name, method=short)))
        for i, c in enumerate((st.color1, st.color2, st.color3)):
            X, Y = view.project_axes(res.axes[i])
            t, p = res.attitudes[i]
            (h,) = ax.plot([X], [Y], ls="none", marker="D", ms=st.size * 0.8, mfc=c, mec="black", mew=0.8,
                           zorder=z + 0.5, clip_on=False,
                           label=f"{item.name} {SIGMA_LABELS[i]} {t:05.1f}/{p:04.1f} ({short})")  # no words
            self._move_axes(h, res.axes[i])
            handles.append(h)
            if st.labels:
                self._label(X, Y, SIGMA_LABELS[i], fs, z)
        extra = f"φ = {res.phi:.2f}, " if np.isfinite(res.phi) else ""
        mean_ang = (_(", mean ANG = {ang}°").format(ang=f"{np.nanmean(res.ang):.1f}")
                    if np.isfinite(res.ang).any() else "")
        handles.append(Line2D([], [], ls="none", label=f"{method} (n={res.n_faults}):\n"
                                                       f"{extra}{_(res.regime)}{mean_ang}"))
        if st.shmax and not view.is_rotated:
            handles += self._shmax_arrows(res.shmax, view, z)
        if st.stress_symbol and res.tensor is not None:
            self._stress_symbol(res.tensor, res.values, res.axes)
        return handles, cs

    def _set_window(self, item, layer, view: View, z):
        from ..core.sets import window_outline
        from ..core.stats import fisher_stats
        ax, st = self.ax, layer.style
        w = st.window_def()
        handles = []
        if item.selection_vectors() is None:
            raise ValueError(_("set windows need planes, lines, faults or small circles"))
        if st.window:
            X, Y = project_polylines(window_outline(w)[None], view, axial=True)
            (h,) = ax.plot(X, Y, color=st.color, lw=st.window_width, zorder=z + 0.2,
                           label=(_("{name} window (wrapped)") if w.wrapped else _("{name} window")).format(name=w.name))
            handles.append(h)
        # members, mean and cones once per set: by its first window layer
        first = next(lyr for lyr in item.layers if lyr.kind == "set_window" and lyr.style.window_def().name == w.name)
        if first is not layer:
            return handles
        v = item.selection_vectors()
        idx = np.flatnonzero(item.set_membership()[w.name])
        if st.members and len(idx):
            X, Y = view.project_axes(v[idx])
            (h,) = ax.plot(X, Y, ls="none", marker="o", ms=st.member_size, mfc=st.color, mec="black", mew=0.4,
                           zorder=z + 0.3, clip_on=False, label=f"{item.name} {w.name}: n = {len(idx)}")
            handles.append(h)
        if len(idx) >= 2 and (st.mean or st.mean_plane or st.cone or st.variability):
            f = fisher_stats(v[idx], st.confidence)
            t, p = f.mean_attitude
            planes = item.kind in ("planes", "faults")
            if st.mean:
                X, Y = view.project_axes(f.mean)
                what = (_("mean pole {pole} = plane {plane}").format(
                    pole=f"{t:05.1f}/{p:04.1f}", plane=f"{(t + 180) % 360:05.1f}/{90 - p:04.1f}") if planes
                    else _("mean {attitude}").format(attitude=f"{t:05.1f}/{p:04.1f}"))
                (h,) = ax.plot([X], [Y], ls="none", marker="s", ms=8, mfc=st.color, mec="black", mew=1.0,
                               zorder=z + 0.6, clip_on=False, label=f"{w.name} {what}, K = {f.kappa:.1f}")
                handles.append(h)
            tw = item.terzaghi_weights()
            if tw is not None:
                fw = fisher_stats(v[idx], st.confidence, weights=tw[idx])
                Xw, Yw = view.project_axes(fw.mean)
                tw_, pw_ = fw.mean_attitude
                (h,) = ax.plot([Xw], [Yw], ls="none", marker="D", ms=7, mfc="white", mec=st.color, mew=1.8,
                               zorder=z + 0.6, clip_on=False,
                               label=_("{name} Terzaghi-weighted mean {attitude}, K = {K}").format(
                                   name=w.name, attitude=f"{tw_:05.1f}/{pw_:04.1f}", K=f"{fw.kappa:.1f}"))
                handles.append(h)
            if st.mean_plane and planes:
                X, Y = project_polylines(great_circle_points(f.mean[None]), view, axial=False)
                ax.plot(X, Y, color=st.color, lw=2.0, ls="-", zorder=z + 0.5)
            if st.cone and 0 < f.alpha < 90:
                X, Y = project_polylines(small_circle_points(f.mean, f.alpha), view, axial=True)
                (h,) = ax.plot(X, Y, color=st.color, lw=1.2, ls="--", zorder=z + 0.4,
                               label=f"{w.name} α{100 * st.confidence:g} = {f.alpha:.1f}°")
                handles.append(h)
            if st.variability and np.isfinite(f.kappa) and f.kappa > 0:
                th = min(89.0, 81.0 / np.sqrt(f.kappa))
                X, Y = project_polylines(small_circle_points(f.mean, th), view, axial=True)
                (h,) = ax.plot(X, Y, color=st.color, lw=1.0, ls=":", zorder=z + 0.4,
                               label=f"{w.name} θ63 = {th:.1f}°")
                handles.append(h)
        return handles

    # ------------------------------------------------------------------ helpers
    def _shmax_arrows(self, shmax, view: View, z):
        sgn = -1.0 if view.hemisphere == "upper" else 1.0
        for az, fc in ((shmax, "black"), (shmax + 90.0, "white")):
            for a in (az, az + 180.0):
                r = np.radians(a)
                ux, uy = np.sin(r) * sgn, np.cos(r) * sgn
                self.ax.annotate("", xy=(1.02 * ux, 1.02 * uy), xytext=(1.16 * ux, 1.16 * uy),
                                 arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.6", fc=fc,
                                                 ec="black", lw=1.0) if fc == "black" else
                                 dict(arrowstyle="<|-,head_width=0.35,head_length=0.6", fc=fc, ec="black", lw=1.0),
                                 zorder=z + 1, annotation_clip=False)
        return [Line2D([], [], ls="none", label=_("SHmax {shmax}° (black), SHmin {shmin}° (white)").format(
            shmax=f"{shmax:05.1f}", shmin=f"{(shmax + 90) % 180:05.1f}"))]

    def _stress_symbol(self, tensor, values, axes):
        """Horizontal stress symbol in the upper-left corner (first layer that asks for it)."""
        if self._symbol_drawn:
            return
        self._symbol_drawn = True
        from .stress_symbol import draw_stress_symbol
        ins = self.ax.inset_axes([0.0, 0.85, 0.15, 0.15])  # corner outside the primitive
        draw_stress_symbol(ins, tensor, values, axes)

    # helpers for the drawing functions of plugin layers (registry.LayerType.draw)
    def label(self, X, Y, text, fs, z):
        """Label next to a projected point (as the eigenvector labels)."""
        self._label(X, Y, text, fs, z)

    def contour(self, nodes, values, style, view: View, z):
        """Filled/line contours of values at unit-vector nodes, with a style
        that has the fields of project.ContourStyle; returns the contour set."""
        return self._contour(nodes, values, style, view, z)

    def _label(self, X, Y, text, fs, z, below_left=False, box=False):
        """Text next to a marker: above right (axes, σ, Vi), or below left
        (``below_left``: the density maximum, so that it does not cover the
        label of a σ1 or V1 at the same place; S32)."""
        d = -0.03 if below_left else 0.03
        t = self.ax.text(float(X) + d, float(Y) + d, text, fontsize=fs, zorder=z + 1, clip_on=False,
                         ha="right" if below_left else "left", va="top" if below_left else "baseline",
                         bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75) if box else None)
        if not box:
            t.set_path_effects([patheffects.withStroke(linewidth=2.5, foreground="white")])

    # movers of common artists (rotation without redrawing)
    DRAFT_GREAT_CIRCLE_POINTS = 61  # per great circle while dragging (181 in a full draw)

    def _move_axes(self, artist, v):
        self.mover(artist, lambda vw, a=artist, v=v: a.set_data(*(np.atleast_1d(c) for c in vw.project_axes(v))))

    def _move_great_circles(self, artist, normals):
        n = self.DRAFT_GREAT_CIRCLE_POINTS
        self.mover(artist, lambda vw, a=artist, v=normals: a.set_data(*lower_great_circles(v, vw, n=n)))

    def _move_polylines(self, artist, pts, axial=True):
        self.mover(artist, lambda vw, a=artist, p=pts: a.set_data(*project_polylines(p, vw, axial=axial)))

    def _contour(self, nodes, values, st, view: View, z):
        if self.contour_engine == "sphere":
            return self._sphere_contour(nodes, values, st, view, z)
        ax = self.ax
        pts = np.vstack((nodes, -nodes))
        vals = np.concatenate((values, values))
        dsp = view.to_display(pts)
        keep = dsp[:, 2] <= 0.08  # slightly beyond the primitive -> clean edge
        X, Y = view.project_display_lower(dsp[keep])
        tri = Triangulation(X, Y)
        levels = contour_levels(vals, st)
        cs = None
        if st.filled:
            cs = ax.tricontourf(tri, vals[keep], levels=levels, cmap=st.cmap, extend="max", zorder=z)
            cs.set_clip_path(self.primitive)
        if st.lines:
            cl = ax.tricontour(tri, vals[keep], levels=levels, colors=st.line_color,
                               linewidths=st.line_width, zorder=z + 0.1)
            cl.set_clip_path(self.primitive)
            if cs is None:
                cs = cl
        return cs

    def _sphere_contour(self, nodes, values, st, view: View, z):
        from .spherecontour import contour_artist
        levels = contour_levels(np.concatenate((values, values)), st)
        art = contour_artist(self.ax, nodes, values, levels, cmap=st.cmap, filled=st.filled, lines=st.lines,
                             line_color=st.line_color, line_width=st.line_width, zorder=z)
        art.update(view.rotation, view.projection, view.hemisphere)
        upd = lambda vw, a=art: a.update(vw.rotation, vw.projection, vw.hemisphere)  # noqa: E731
        for i, a in enumerate(art.artists):
            self.mover(a, upd if i == 0 else (lambda vw: None))  # one update moves both
        return art.mappable() if st.filled else None  # (no colour bar for lines only)

    def _region(self, nodes, mask, view: View, z, color, *, fill_alpha, ls="-", lw=1.4):
        """Outline (and optionally fill) a set of grid nodes (axial: mask applies to +-nodes)."""
        if not mask.any():
            return
        pts = np.vstack((nodes, -nodes))
        vals = np.concatenate((mask, mask)).astype(float)
        dsp = view.to_display(pts)
        keep = dsp[:, 2] <= 0.08
        X, Y = view.project_display_lower(dsp[keep])
        tri = Triangulation(X, Y)
        if fill_alpha > 0:
            cf = self.ax.tricontourf(tri, vals[keep], levels=[0.5, 1.5], colors=[color], alpha=fill_alpha,
                                     zorder=z + 0.2)
            cf.set_clip_path(self.primitive)
        cl = self.ax.tricontour(tri, vals[keep], levels=[0.5], colors=[color], linewidths=lw,
                                linestyles=ls, zorder=z + 0.25)
        cl.set_clip_path(self.primitive)
        from matplotlib.colors import ListedColormap
        self._draft_contour(nodes, mask.astype(float), np.array([0.5, 1.5]), cmap=ListedColormap([color]),
                            filled=fill_alpha > 0, lines=True, line_color=color, line_width=lw,
                            zorder=z + 0.2, alpha=fill_alpha, linestyle=ls)

    def _mark_max(self, res, view, z, fs):
        v, n_top = res.max_direction
        X, Y = view.project_axes(v)
        t, p = vector_to_line(v)
        (h,) = self.ax.plot([X], [Y], marker="x", color="black", ms=8, mew=1.5, zorder=z + 1)
        self._move_axes(h, v)
        self._label(X, Y, f"{_('max')} {res.maximum:.3g} {res.units}\n{float(t):05.1f}/{float(p):04.1f}", fs - 1, z,
                    below_left=True, box=True)

    def _colorbar(self, cs, layer, item, fs):
        self.cax = self.ax.inset_axes([1.06, 0.02, 0.035, 0.38])
        cb = self.fig.colorbar(cs, cax=self.cax)
        cb.ax.tick_params(labelsize=fs - 1)
        if layer.kind == "dihedra":
            units = _("% compressional")
        elif layer.kind == "paleostress":
            st = layer.style
            units = (_("dilation tendency") if st.tendency_kind == "dilation" else
                     _("slip tendency / max") if st.slip_normalised else _("slip tendency τ/σn"))
        elif layer.style.method == "kamb":
            units = "σ (Kamb)"
        else:
            units = "MUD"
        cb.set_label(f"{item.name}\n{units}", fontsize=fs - 1)

    def _fault_arrows(self, item, layer, view: View, z):
        d = item.data
        st = layer.style
        ax = self.ax
        n, s, known, _sense = d.kinematics
        sgn = -1.0 if view.hemisphere == "upper" else 1.0
        handles = []
        if layer.kind == "angelier":
            # Angelier plot: arrow on the slickenline, along the horizontal
            # component of the hanging-wall slip (centrifugal for normal,
            # centripetal for reverse faults).
            base = to_lower_hemisphere(d.lines.vectors)
            sd = view.to_display(s)
            U, V = sd[:, 0] * sgn, sd[:, 1] * sgn
            pivot = "tail"
            if st.planes:
                X, Y = lower_great_circles(d.planes.vectors, view)
                ax.plot(X, Y, color=st.color, lw=0.6 * st.width, alpha=0.6, zorder=z)
        else:
            # Slip-linear plot (Hoeppner): arrow at the pole, along the great
            # circle containing pole and slip, pointing away from the slip
            # vector (centrifugal for normal faults).
            base = d.planes.vectors
            eps = 1e-3
            p0 = view.to_display(base)
            p1 = view.to_display(base - eps * s)
            X0, Y0 = view.project_display_lower(p0)
            X1, Y1 = view.project_display_lower(p1)
            U, V = X1 - X0, Y1 - Y0
            pivot = "middle"
            if st.planes:
                X, Y = view.project_axes(base)
                ax.plot(X, Y, ls="none", marker=".", color=st.color, ms=3, zorder=z)
        X, Y = view.project_axes(base)
        norm = np.hypot(U, V)
        ok = norm > 1e-9
        U = np.where(ok, U / np.where(ok, norm, 1.0), 0.0) * st.length
        V = np.where(ok, V / np.where(ok, norm, 1.0), 0.0) * st.length
        good = known & ok
        if good.any():
            ax.quiver(X[good], Y[good], U[good], V[good], angles="xy", scale_units="xy", scale=1.0,
                      pivot=pivot, color=st.color, width=0.0035 * st.width, headwidth=4, headlength=5,
                      headaxislength=4.5, zorder=z + 0.5)
        if (~good).any():
            ax.plot(X[~good], Y[~good], ls="none", marker=st.unknown_marker, ms=4, mfc="white",
                    mec=st.color, zorder=z + 0.5)
        handles.append(Line2D([], [], color=st.color, marker=r"$\rightarrow$", ls="none", ms=10,
                              label=f"{item.name} ({layer.legend_label})"))
        return handles
