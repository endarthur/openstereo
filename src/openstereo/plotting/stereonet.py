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

from .markers import UNFILLED_MARKERS, edge_for
from matplotlib.ticker import MaxNLocator
from matplotlib.tri import Triangulation

from ..core.geometry import (
    cardinal_points,
    great_circle_points,
    lower_great_circles,
    net_grid_polylines,
    project_direction_polylines,
    project_polylines,
    small_circle_points,
)
from ..core.orientation import line_to_vector, plane_to_pole, to_lower_hemisphere, vector_to_line
from ..core.density import fibonacci_hemisphere
from ..core.projection import View
from ..core.slope import SlopeParameters, kinematic_analysis
from ..project import GRID_DETAIL, Project

__all__ = ["StereonetRenderer", "view_from_settings", "contour_levels", "tendency_levels"]

SIGMA_LABELS = ("σ1", "σ2", "σ3")

LAYER_ZBASE = {
    "contours": 100, "dihedra": 100,
    "great_circles": 200, "fault_planes": 200, "small_circles": 200, "slope": 250,
    "poles": 300, "points": 300, "slickenlines": 300, "angelier": 300, "slip_linear": 300,
    "pt_axes": 350,
    "eigen": 400, "fisher": 400, "paleostress": 400, "set_window": 450,
    "pm_directions": 300, "ams_axes": 300, "pm_mean": 420, "ams_mean": 420,
}
GRID_Z = 180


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


def tendency_levels(values: np.ndarray, style) -> np.ndarray:
    """Contour levels of a dilation-tendency map (Td is bounded to [0, 1]).

    ``style`` is a :class:`~openstereo.project.PaleostressStyle`:
    ``zero-one`` gives ``tendency_n_levels`` equal intervals over the whole
    range, ``min-max`` "nice" levels spanning the values of this map, and
    ``custom`` the user's list, which must lie within [0, 1].
    """
    mode = style.tendency_levels
    if mode == "zero-one":
        return np.linspace(0.0, 1.0, style.tendency_n_levels + 1)
    if mode == "custom":
        lv = _parse_levels(style.tendency_custom_levels)
        if lv[0] < 0.0 or lv[-1] > 1.0:
            raise ValueError("dilation tendency levels must lie between 0 and 1, "
                             f"got {style.tendency_custom_levels!r}")
        return lv
    if mode == "min-max":
        vmin, vmax = float(np.min(values)), float(np.max(values))
        if vmax - vmin < 1e-9:  # isotropic tensor in the plane: a constant map
            return np.array([max(vmin - 0.05, 0.0), min(vmax + 0.05, 1.0)])
        # "nice" round levels enclosing the values of the map, kept inside [0, 1]
        lv = MaxNLocator(style.tendency_n_levels, min_n_ticks=2).tick_values(vmin, vmax)
        lv = np.round(lv[(lv >= -1e-12) & (lv <= 1.0 + 1e-12)], 12)
        lo = lv[lv <= vmin + 1e-12]
        hi = lv[lv >= vmax - 1e-12]
        lv = lv[(lv >= (lo[-1] if lo.size else 0.0)) & (lv <= (hi[0] if hi.size else 1.0))]
        if lv[0] > vmin:
            lv = np.insert(lv, 0, 0.0)
        if lv[-1] < vmax:
            lv = np.append(lv, 1.0)
        return lv
    raise ValueError(f"unknown dilation tendency level mode {mode!r}")


class StereonetRenderer:
    def __init__(self, figure):
        self.fig = figure
        self.ax = None
        self.cax = None
        self.view: View | None = None
        self.primitive: Circle | None = None
        self.errors: list[str] = []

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
        self._symbol_drawn = False
        self.setup_axes(vs)
        ax = self.ax
        fs = vs.font_size
        self.primitive = Circle((0, 0), 1.0, transform=ax.transData, fill=False, lw=1.2,
                                ec="black", zorder=500)
        ax.add_patch(Circle((0, 0), 1.0, fc="white", ec="none", zorder=-10))
        self._draw_net(vs, view)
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
                z = LAYER_ZBASE.get(layer.kind, 300) + counter
                try:
                    h, cs = self._draw_layer(item, layer, view, z, fs)
                except ValueError as exc:  # parameter problems are shown, not hidden
                    self.errors.append(f"{item.name} / {layer.label}: {exc}")
                    continue
                legend_handles.extend(h)
                if cs is not None and getattr(layer.style, "colorbar", False) and not colorbar_done:
                    self._colorbar(cs, layer, item, fs)
                    colorbar_done = True
        if selection:
            for item in project.items:
                idx = selection.get(item.uid)
                if idx is None or len(idx) == 0 or not item.visible:
                    continue
                X, Y = item.plot_xy(view, idx)
                ax.plot(X, Y, ls="none", marker="o", ms=9, mfc="none", mec="#ffcc00", mew=2.0,
                        zorder=700, clip_on=False)
        ax.add_patch(self.primitive)
        if vs.legend and legend_handles:
            ax.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(1.02, 1.0),
                      fontsize=fs, frameon=False, borderaxespad=0.0)
        if self.errors:
            ax.text(-1.05, -1.07, "\n".join(self.errors), color="#b2182b", fontsize=fs,
                    va="bottom", ha="left", zorder=800)

    # ------------------------------------------------------------------ net
    def _draw_net(self, vs, view: View):
        ax = self.ax
        fs = vs.font_size
        if vs.grid:
            # The grid belongs to the projection frame (like a real net under
            # a rotating tracing), so it is drawn with an un-rotated view.
            fixed = View(view.projection, "lower")
            X, Y = project_polylines(net_grid_polylines(vs.grid_spacing), fixed, axial=False)
            ax.plot(X, Y, color=vs.grid_color, lw=0.5, zorder=GRID_Z)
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
                    t = ax.text(pos[0], pos[1], name, ha="center", va="center", fontsize=fs,
                                fontweight="bold", color="#404040", zorder=600)
                    t.set_path_effects([patheffects.withStroke(linewidth=3, foreground="white")])
            return
        if vs.center_cross:
            ax.plot([-0.03, 0.03], [0, 0], color="black", lw=0.8, zorder=GRID_Z + 1)
            ax.plot([0, 0], [-0.03, 0.03], color="black", lw=0.8, zorder=GRID_Z + 1)
        if vs.ticks:
            az = np.radians(np.arange(0, 360, 10))
            segs = [[(np.sin(a), np.cos(a)), (1.025 * np.sin(a), 1.025 * np.cos(a))] for a in az]
            ax.add_collection(LineCollection(segs, colors="black", linewidths=0.8, zorder=501))
        if vs.cardinal:
            sign = -1.0 if vs.hemisphere == "upper" else 1.0
            ax.text(0, 1.06, "N", ha="center", va="bottom", fontsize=fs + 1, fontweight="bold")
            if sign < 0:
                ax.text(0, -1.06, "(upper hemisphere)", ha="center", va="top", fontsize=fs - 1)

    # ------------------------------------------------------------------ layers
    def _draw_layer(self, item, layer, view: View, z: int, fs: float):
        k = layer.kind
        d = item.data
        st = layer.style
        ax = self.ax
        name = item.name
        handles = []
        cs = None
        if k in ("poles", "points", "slickenlines"):
            v = d.vectors if k != "slickenlines" else d.lines.vectors
            X, Y = view.project_axes(v)
            (h,) = ax.plot(X, Y, ls="none", marker=st.marker, ms=st.size, mfc=st.color,
                           mec=edge_for(st.marker, st.color, st.edgecolor), mew=st.edgewidth, alpha=st.alpha, zorder=z, label=f"{name} ({layer.label.lower()})",
                           clip_on=False)
            handles.append(h)
        elif k in ("great_circles", "fault_planes"):
            v = d.vectors if k == "great_circles" else d.planes.vectors
            X, Y = lower_great_circles(v, view)
            (h,) = ax.plot(X, Y, color=st.color, lw=st.width, ls=st.linestyle, alpha=st.alpha, zorder=z,
                           label=f"{name} ({layer.label.lower()})")
            handles.append(h)
        elif k == "contours":
            if len(d) < 1:
                raise ValueError("no data")
            tw = item.terzaghi_weights()
            res = d.density(st.method, GRID_DETAIL[st.grid], weights=tw, **st.density_kwargs())
            cs = self._contour(res.nodes, res.values, st, view, z)
            if tw is not None:
                tv = item.traverse
                handles.append(Line2D([], [], ls="none", label=f"{name} contours Terzaghi-weighted "
                                                               f"({tv.kind} traverse, min. angle {tv.min_angle:g}°)"))
            if st.show_max:
                self._mark_max(res, view, z, fs)
        elif k == "dihedra":
            handles_d, cs = self._dihedra(item, layer, view, z, fs)
            handles += handles_d
        elif k == "eigen":
            e = d.eigen
            if e is None:
                raise ValueError("eigenvectors need at least 3 measurements")
            for i, c in enumerate((st.color1, st.color2, st.color3)):
                X, Y = view.project_axes(e.eigenvectors[i])
                t, p = e.attitudes[i]
                (h,) = ax.plot([X], [Y], ls="none", marker=st.marker, ms=st.size, mfc=c, mec=edge_for(st.marker, c, "black"),
                               mew=0.6, zorder=z + 0.5, label=f"{name} V{i + 1} {t:05.1f}/{p:04.1f}",
                               clip_on=False)
                handles.append(h)
                if st.labels:
                    self._label(X, Y, f"V{i + 1}", fs, z)
            if st.girdle:
                X, Y = lower_great_circles(e.eigenvectors[2][None], view)
                (h,) = ax.plot(X, Y, color=st.girdle_color, lw=1.2, ls="--", zorder=z,
                               label=f"{name} best-fit girdle")
                handles.append(h)
        elif k == "fisher":
            f = d.fisher(st.confidence)
            if f is None:
                raise ValueError("Fisher statistics need at least 2 measurements")
            X, Y = view.project_axes(f.mean)
            t, p = f.mean_attitude
            (h,) = ax.plot([X], [Y], ls="none", marker=st.marker, ms=st.size, mfc=st.color,
                           mec=edge_for(st.marker, st.color, "black"), mew=0.6, zorder=z + 0.5, clip_on=False,
                           label=f"{name} mean {t:05.1f}/{p:04.1f}")
            handles.append(h)
            if st.cone and 0 < f.alpha < 90:
                X, Y = project_polylines(small_circle_points(f.mean, f.alpha), view, axial=True)
                (h,) = ax.plot(X, Y, color=st.cone_color, lw=st.cone_width, zorder=z,
                               label=f"{name} α{100 * st.confidence:g} = {f.alpha:.1f}°")
                handles.append(h)
        elif k == "small_circles":
            X, Y = project_polylines(small_circle_points(d.vectors, d.alpha), view, axial=True)
            (h,) = ax.plot(X, Y, color=st.color, lw=st.width, ls=st.linestyle, zorder=z,
                           label=f"{name} (small circles)")
            handles.append(h)
            if st.axes:
                X, Y = view.project_axes(d.vectors)
                ax.plot(X, Y, ls="none", marker=st.axis_marker, ms=st.axis_size, color=st.color, zorder=z)
        elif k in ("angelier", "slip_linear"):
            handles += self._fault_arrows(item, layer, view, z)
        elif k == "pt_axes":
            P, T, B = d.pt
            for vecs, mk, col, lab in ((P, st.p_marker, st.p_color, "P"), (T, st.t_marker, st.t_color, "T")):
                X, Y = view.project_axes(vecs)
                (h,) = ax.plot(X, Y, ls="none", marker=mk, ms=st.size, mfc=col, mec="black", mew=0.6,
                               zorder=z, label=f"{name} {lab} axes", clip_on=False)
                handles.append(h)
        elif k == "paleostress":
            h_p, cs = self._paleostress(item, layer, view, z, fs)
            handles += h_p
        elif k == "slope":
            handles += self._slope(item, layer, view, z, fs)
        elif k == "set_window":
            handles += self._set_window(item, layer, view, z)
        elif k == "pm_directions":
            handles += self._pm_directions(item, layer, view, z, fs)
        elif k == "pm_mean":
            handles += self._pm_mean(item, layer, view, z)
        elif k == "ams_axes":
            handles += self._ams_axes(item, layer, view, z)
        elif k == "ams_mean":
            handles += self._ams_mean(item, layer, view, z, fs)
        else:
            raise ValueError(f"layer kind {k!r} cannot be drawn on a stereonet")
        return handles, cs

    # ------------------------------------------------------------------ paleomagnetism
    def _pm_directions(self, item, layer, view: View, z, fs):
        d, st, ax = item.data, layer.style, self.ax
        X, Y, shown = view.project_directions(d.vectors)
        if st.color_by_polarity and len(d) >= 3 and d.coords != "vgp":
            m1 = d.polarity_mask()
            colors = np.where(m1, st.color, st.mode2_color)
        else:
            colors = np.full(len(d), st.color, dtype=object)
        filled = shown if st.open_upper else np.ones(len(d), bool)
        line_marker = st.marker in UNFILLED_MARKERS  # "+" and "x" have no face to leave open
        for sel, face in ((filled, None), (~filled, "white")):
            if not sel.any():
                continue
            if line_marker:
                # upward directions of a line marker: same colour, faded (an open "+" would be invisible)
                ax.scatter(X[sel], Y[sel], s=st.size ** 2, marker=st.marker, c=list(colors[sel]),
                           linewidths=max(st.edgewidth, 0.9), alpha=1.0 if face is None else 0.45,
                           zorder=z, clip_on=False)
                continue
            ax.scatter(X[sel], Y[sel], s=st.size ** 2, marker=st.marker,
                       c=list(colors[sel]) if face is None else face,
                       edgecolors=list(colors[sel]) if face is not None else st.edgecolor,
                       linewidths=max(st.edgewidth, 0.9 if face is not None else st.edgewidth),
                       zorder=z, clip_on=False)
        if st.labels:
            for x, y, nm in zip(X, Y, d.names):
                ax.annotate(nm, (x, y), xytext=(3, 3), textcoords="offset points", fontsize=fs - 2,
                            color="#333333", zorder=z + 0.5)
        what = "VGPs" if d.coords == "vgp" else "directions"
        hemi = "upper" if view.hemisphere == "lower" else "lower"
        handles = [Line2D([], [], ls="none", marker=st.marker, ms=st.size, mfc=st.color,
                          mec=edge_for(st.marker, st.color, st.edgecolor), label=f"{item.name} ({what}, n = {len(d)})")]
        if st.open_upper and (~shown).any():
            sign = "negative latitude" if d.coords == "vgp" else f"{hemi} hemisphere"
            if st.marker in UNFILLED_MARKERS:
                handles.append(Line2D([], [], ls="none", marker=st.marker, ms=st.size, mec=st.color, alpha=0.45,
                                      label=f"   faded: {sign}"))
            else:
                handles.append(Line2D([], [], ls="none", marker=st.marker, ms=st.size, mfc="white", mec=st.color,
                                      label=f"   open: {sign}"))
        if st.color_by_polarity and len(d) >= 3 and d.coords != "vgp":
            handles.append(Line2D([], [], ls="none", marker=st.marker, ms=st.size, mfc=st.mode2_color,
                                  mec=edge_for(st.marker, st.mode2_color, st.edgecolor), label="   mode 2 (opposite polarity)"))
        return handles

    def _pm_mean(self, item, layer, view: View, z):
        d, st, ax = item.data, layer.style, self.ax
        groups = d.fisher_groups(st.confidence, st.polarity)
        if not groups:
            raise ValueError("Fisher statistics need at least 2 directions")
        handles = []
        conf = f"{100 * st.confidence:g}"
        for lab, idx, f in groups:
            X, Y, shown = view.project_directions(f.mean[None, :])
            ax.plot(X, Y, ls="none", marker=st.marker, ms=st.size, mfc=st.color if shown[0] else "white",
                    mec=st.color if not shown[0] else edge_for(st.marker, st.color, "black"), mew=0.8 if shown[0] else 1.4,
                    zorder=z + 0.5, clip_on=False)
            if d.coords == "vgp":
                txt = (f"{item.name} mean pole{'' if lab == 'all' else ' (' + lab + ')'}: "
                       f"lat {f.inc:+.1f}°, lon {f.dec:.1f}°E, A{conf} = {self._alpha_txt(f.alpha)}, K = {f.k:.1f}, N = {f.n}")
            else:
                txt = (f"{item.name} {lab}: D/I = {f.dec:05.1f}/{f.inc:+05.1f}, α{conf} = {self._alpha_txt(f.alpha)}, "
                       f"k = {f.k:.1f}, N = {f.n}")
            handles.append(Line2D([], [], ls="none", marker=st.marker, ms=st.size, mfc=st.color,
                                  mec=edge_for(st.marker, st.color, "black"), label=txt))
            if st.cone and 0 < f.alpha < 90:
                (xs, ys), (xm, ym) = project_direction_polylines(small_circle_points(f.mean, f.alpha), view)
                ax.plot(xs, ys, color=st.color, lw=st.cone_width, zorder=z, clip_on=False)
                ax.plot(xm, ym, color=st.color, lw=st.cone_width, ls="--", zorder=z, clip_on=False)
        return handles

    @staticmethod
    def _alpha_txt(a: float) -> str:
        return f"{a:.1f}°" if a <= 90 else "> 90° (undefined)"

    def _ams_axes(self, item, layer, view: View, z):
        d, st, ax = item.data, layer.style, self.ax
        V = d.principal[1]
        handles = []
        spec = ((st.show_k1, st.k1_marker, st.k1_color, "k1"), (st.show_k2, st.k2_marker, st.k2_color, "k2"),
                (st.show_k3, st.k3_marker, st.k3_color, "k3"))
        for i, (show, mk, col, lab) in enumerate(spec):
            if not show:
                continue
            X, Y = view.project_axes(V[:, i, :])
            (h,) = ax.plot(X, Y, ls="none", marker=mk, ms=st.size, mfc=col, mec="black", mew=0.4, zorder=z,
                           clip_on=False, label=f"{item.name} {lab} ({d.aniso_type}, n = {len(d)})")
            handles.append(h)
        return handles

    def _ams_mean(self, item, layer, view: View, z, fs):
        from ..core.ams import ellipse_points
        d, st, ax = item.data, layer.style, self.ax
        cols = (st.k1_color, st.k2_color, st.k3_color)
        handles = []
        if st.method == "hext":
            h = d.hext
            V = h.V
            for i in range(3):
                t, p = vector_to_line(V[i])
                s1, a1, s2, a2 = h.ellipse(i)
                handles.append(Line2D([], [], ls="none", marker="s", ms=8, mfc=cols[i], mec="black",
                                      label=f"{item.name} mean k{i + 1} {float(t):05.1f}/{float(p):04.1f}, "
                                            f"95 %: {s1:.1f}° × {s2:.1f}°"))
                if st.ellipses:
                    X, Y = project_polylines(ellipse_points(V[i], s1, a1, s2, a2), view, axial=True)
                    ax.plot(X, Y, color=cols[i], lw=1.4, zorder=z, clip_on=False)
            handles.append(Line2D([], [], ls="none", label=f"   Hext: F {h.F:.1f} / {h.F_crit:.2f} "
                                  f"({'anisotropic' if h.anisotropic else 'isotropic'}); "
                                  f"F12 {h.F12:.1f}, F23 {h.F23:.1f} / {h.F12_crit:.2f}"))
        else:
            b = d.bootstrap(st.n_boot, st.seed, 0.95)
            V = np.array([e.mean for e in b.ellipses])
            for i, e in enumerate(b.ellipses):
                if st.cloud:
                    X, Y = view.project_axes(b.V[:, i, :])
                    ax.plot(X, Y, ls="none", marker=".", ms=st.cloud_size, color=cols[i], alpha=0.6, zorder=z - 1,
                            clip_on=False)
                if st.ellipses:
                    X, Y = project_polylines(ellipse_points(e.mean, e.zeta, e.zeta_axis, e.eta, e.eta_axis),
                                             view, axial=True)
                    ax.plot(X, Y, color=cols[i], lw=1.4, zorder=z, clip_on=False)
                t, p = vector_to_line(e.mean)
                handles.append(Line2D([], [], ls="none", marker="s", ms=8, mfc=cols[i], mec="black",
                                      label=f"{item.name} k{i + 1} {float(t):05.1f}/{float(p):04.1f}, "
                                            f"Kent 95 %: {e.zeta:.1f}° × {e.eta:.1f}°"))
            handles.append(Line2D([], [], ls="none", label=f"   bootstrap: {b.n_boot} replicates, seed {b.seed}"))
        for i in range(3):
            X, Y = view.project_axes(V[i])
            ax.plot([X], [Y], ls="none", marker="s", ms=st.size, mfc=cols[i], mec="black", mew=1.0,
                    zorder=z + 0.5, clip_on=False)
            if st.labels:
                self._label(X, Y, f"k{i + 1}", fs, z)
        return handles

    def _dihedra(self, item, layer, view: View, z, fs):
        from ..core.density import DensityResult
        from ..core.dihedra import METHODS as DMETHODS
        ax, st, d = self.ax, layer.style, item.data
        res = d.dihedra(st.method, GRID_DETAIL[st.grid], **st.analysis_kwargs())
        handles = []
        if st.display == "dots":
            # graduated symbols on a coarse grid (as TENSOR / Win-Tensor): dot area ~ P %
            from ..core.dihedra import compressional
            n_all, s_all, _, _ = d.kinematics
            coarse = fibonacci_hemisphere(400)
            pv = 100.0 * compressional(n_all[res.used], s_all[res.used], coarse).mean(axis=1)
            dsp = view.to_display(np.vstack((coarse, -coarse)))
            vals2 = np.concatenate((pv, pv))
            keep = dsp[:, 2] <= 1e-9
            X, Y = view.project_display_lower(dsp[keep])
            v = vals2[keep]
            cs = ax.scatter(X, Y, s=(v / 100.0) * st.dot_size ** 2, c=st.dot_color, edgecolors="none",
                            zorder=z, clip_on=False)
            handles.append(Line2D([], [], ls="none", marker="o", mfc=st.dot_color, mec="none",
                                  label=f"{item.name} % compressional (dot area)"))
            cs = None
        else:
            cs = self._contour(res.nodes, res.values, st, view, z)
        if st.method == "angelier_mechler" and st.show_max:
            self._mark_max(DensityResult(res.nodes, res.values, res.values, "%", "dihedra", ()), view, z, fs)
        red, blue = "#d62728", "#1f77b4"
        if st.method == "delvaux" and st.show_fields:
            # regions whose mean orientations give sigma1 (100 % P) and sigma3 (0 % P)
            for mask, col, lab in ((res.values >= 100.0 - 1e-9, red, "100 % P region → σ1"),
                                   (res.values <= 1e-9, blue, "0 % P region → σ3")):
                self._region(res.nodes, mask, view, z, col, fill_alpha=0.35)
                handles.append(Patch(facecolor=col, alpha=0.35, edgecolor=col, label=lab))
            if len(res.rejected):
                X, Y = lower_great_circles(d.planes.vectors[res.rejected], view)
                (h,) = ax.plot(X, Y, color="#ff7f0e", lw=1.8, ls="--", zorder=z + 0.4,
                               label="rejected (CD), rows\n" + ", ".join(str(i + 1) for i in res.rejected))
                handles.append(h)
        if st.method == "lisle" and st.show_fields and res.sigma1_field is not None:
            th = st.field_threshold
            rd1, rd3 = res.values >= th - 1e-9, res.values <= 100.0 - th + 1e-9
            for rd, tri_f, col, lab in ((rd1, res.sigma1_field, red, "σ1"), (rd3, res.sigma3_field, blue, "σ3")):
                # right-dihedra field (dashed outline) and what survives the trihedra test (filled)
                self._region(res.nodes, rd, view, z, col, fill_alpha=0.0, ls="--", lw=1.2)
                self._region(res.nodes, tri_f, view, z, col, fill_alpha=0.55)
                handles.append(Line2D([], [], color=col, ls="--", label=f"{lab} field, right dihedra ({int(rd.sum())})"))
                handles.append(Patch(facecolor=col, alpha=0.55, edgecolor=col,
                                     label=f"{lab} field, trihedra ({int(tri_f.sum())})"))
        if res.axes is not None and st.show_axes:
            for i, c in enumerate(("#d62728", "#2ca02c", "#1f77b4")):
                X, Y = view.project_axes(res.axes[i])
                t, p = res.attitudes[i]
                (h,) = ax.plot([X], [Y], ls="none", marker="s", ms=9, mfc=c, mec="black", mew=0.8,
                               zorder=z + 0.6, clip_on=False,
                               label=f"{item.name} {SIGMA_LABELS[i]} {t:05.1f}/{p:04.1f} (dihedra)")
                handles.append(h)
                self._label(X, Y, SIGMA_LABELS[i], fs, z)
        if st.method == "delvaux" and res.axes is not None:
            if st.shmax and not view.is_rotated:
                handles += self._shmax_arrows(res.regime()[2], view, z)
            if st.stress_symbol:
                self._stress_symbol(res.tensor(), np.array([-1.0, -res.ratio, 0.0]), res.axes)
        note = DMETHODS[st.method]
        if st.method == "delvaux":
            note += f"\nR = {res.ratio:.2f}, {len(res.used)} faults" + (
                f", {len(res.rejected)} rejected" if len(res.rejected) else "")
        if res.info.get("heterogeneous"):
            note += "\nσ1 or σ3 field fully eliminated:\nlower the field threshold"
        handles.append(Line2D([], [], ls="none", label=note))
        return handles, cs

    def _paleostress(self, item, layer, view: View, z, fs):
        from ..core.paleostress import METHODS, dilation_tendency
        ax, st, d = self.ax, layer.style, item.data
        res = d.paleostress(st.method, **st.inversion_kwargs())
        handles = []
        cs = None
        if st.tendency:
            # dilation tendency of planes as a function of their pole (Ferrill et al. 1999)
            nodes = fibonacci_hemisphere(GRID_DETAIL["high"])
            td = dilation_tendency(res, nodes)
            zt = LAYER_ZBASE["contours"] + 50  # above density / dihedra maps, under curves and points
            pts = np.vstack((nodes, -nodes))
            vals = np.concatenate((td, td))
            dsp = view.to_display(pts)
            keep = dsp[:, 2] <= 0.08
            X, Y = view.project_display_lower(dsp[keep])
            levels = tendency_levels(vals[keep], st)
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
            if st.tendency_poles:
                n_all = d.kinematics[0]
                Xp, Yp = view.project_axes(to_lower_hemisphere(n_all))
                (h,) = ax.plot(Xp, Yp, ls="none", marker="o", ms=3.5, mfc="black", mec="white", mew=0.4,
                               zorder=zt + 1, label=f"{item.name} fault poles")
                handles.append(h)
            td_f = dilation_tendency(res, d.kinematics[0])
            shown = "colours" if st.tendency_filled else ("contours" if st.tendency_lines else "not drawn")
            handles.append(Line2D([], [], ls="none", label=f"Dilation tendency ({shown})\n"
                                                           f"faults: median Td = {np.median(td_f):.2f}"))
        if st.bootstrap:
            try:
                b = d.paleostress_bootstrap(st.method, compute=False, **st.bootstrap_kwargs())
            except ValueError as exc:
                self.errors.append(f"{item.name}: bootstrap failed: {exc}")
                b = False
            if b is False:
                pass
            elif b is None:
                self.pending_bootstrap.append((item, layer))
                handles.append(Line2D([], [], ls="none", label=f"bootstrap ({st.n_boot}): computing…"))
            else:
                cones = b.cone(res.axes, st.confidence)
                for i, c in enumerate((st.color1, st.color2, st.color3)):
                    Xb, Yb = view.project_axes(b.axes[:, i, :])
                    ax.plot(Xb, Yb, ls="none", marker=".", ms=st.cloud_size, color=c, alpha=0.5,
                            zorder=z + 0.1, clip_on=False, rasterized=len(Xb) > 2000)
                note = (f"bootstrap {len(b.axes)}/{b.n_boot} (seed {b.seed})\n{st.confidence:g} % within "
                        + ", ".join(f"{SIGMA_LABELS[i]} {cones[i]:.0f}°" for i in range(3)))
                lo, hi = b.phi_interval(st.confidence)
                if np.isfinite(lo):
                    note += f"\nφ {lo:.2f}–{hi:.2f}"
                if b.failed:
                    note += f"\n{b.failed} replicates failed"
                handles.append(Line2D([], [], ls="none", label=note))
        short = METHODS[st.method].split(" (")[0] if "(" in METHODS[st.method] else METHODS[st.method]
        if st.resolved_shear and res.tensor is not None:
            # predicted (resolved shear) slip of each fault, drawn like the
            # Angelier plot, to compare with the measured slickenlines
            n_all, _, _, _ = d.kinematics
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
                                  label=f"{item.name} resolved shear ({short})"))
        for i, c in enumerate((st.color1, st.color2, st.color3)):
            X, Y = view.project_axes(res.axes[i])
            t, p = res.attitudes[i]
            (h,) = ax.plot([X], [Y], ls="none", marker="D", ms=st.size * 0.8, mfc=c, mec="black", mew=0.8,
                           zorder=z + 0.5, clip_on=False,
                           label=f"{item.name} {SIGMA_LABELS[i]} {t:05.1f}/{p:04.1f} ({short})")
            handles.append(h)
            if st.labels:
                self._label(X, Y, SIGMA_LABELS[i], fs, z)
        extra = f"φ = {res.phi:.2f}, " if np.isfinite(res.phi) else ""
        mean_ang = f", mean ANG = {np.nanmean(res.ang):.1f}°" if np.isfinite(res.ang).any() else ""
        handles.append(Line2D([], [], ls="none", label=f"{METHODS[st.method]} (n={res.n_faults}):\n"
                                                       f"{extra}{res.regime}{mean_ang}"))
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
            raise ValueError("set windows need planes, lines, faults or small circles")
        if st.window:
            X, Y = project_polylines(window_outline(w)[None], view, axial=True)
            (h,) = ax.plot(X, Y, color=st.color, lw=st.window_width, zorder=z + 0.2,
                           label=f"{w.name} window" + (" (wrapped)" if w.wrapped else ""))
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
                what = f"mean pole {t:05.1f}/{p:04.1f} = plane {(t + 180) % 360:05.1f}/{90 - p:04.1f}" if planes \
                    else f"mean {t:05.1f}/{p:04.1f}"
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
                               label=f"{w.name} Terzaghi-weighted mean {tw_:05.1f}/{pw_:04.1f}, K = {fw.kappa:.1f}")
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
        return [Line2D([], [], ls="none", label=f"SHmax {shmax:05.1f}° (black), "
                                               f"SHmin {(shmax + 90) % 180:05.1f}° (white)")]

    def _stress_symbol(self, tensor, values, axes):
        """Horizontal stress symbol in the upper-left corner (first layer that asks for it)."""
        if self._symbol_drawn:
            return
        self._symbol_drawn = True
        from .stress_symbol import draw_stress_symbol
        ins = self.ax.inset_axes([0.0, 0.85, 0.15, 0.15])  # corner outside the primitive
        draw_stress_symbol(ins, tensor, values, axes)

    def _label(self, X, Y, text, fs, z):
        t = self.ax.text(float(X) + 0.03, float(Y) + 0.03, text, fontsize=fs, zorder=z + 1, clip_on=False)
        t.set_path_effects([patheffects.withStroke(linewidth=2.5, foreground="white")])

    def _contour(self, nodes, values, st, view: View, z):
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

    def _mark_max(self, res, view, z, fs):
        v, n_top = res.max_direction
        X, Y = view.project_axes(v)
        t, p = vector_to_line(v)
        self.ax.plot([X], [Y], marker="x", color="black", ms=8, mew=1.5, zorder=z + 1)
        self._label(X, Y, f"max {res.maximum:.3g} {res.units}\n{float(t):05.1f}/{float(p):04.1f}", fs - 1, z)

    def _colorbar(self, cs, layer, item, fs):
        self.cax = self.ax.inset_axes([1.06, 0.02, 0.035, 0.38])
        cb = self.fig.colorbar(cs, cax=self.cax)
        cb.ax.tick_params(labelsize=fs - 1)
        if layer.kind == "dihedra":
            units = "% compressional"
        elif layer.kind == "paleostress":
            units = "dilation tendency"
        elif layer.style.method == "kamb":
            units = "σ (Kamb)"
        else:
            units = "MUD"
        cb.set_label(f"{item.name}\n{units}", fontsize=fs - 1)

    def _fault_arrows(self, item, layer, view: View, z):
        d = item.data
        st = layer.style
        ax = self.ax
        n, s, known, _ = d.kinematics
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
                              label=f"{item.name} ({layer.label.lower()})"))
        return handles

    def _slope(self, item, layer, view: View, z, fs):
        ax = self.ax
        st = layer.style
        d = item.data
        p = SlopeParameters(st.face_dipdir, st.face_dip, st.friction, st.lateral_limit)
        res = kinematic_analysis(d.dipdir, d.dip, p, st.max_pairs, np.random.default_rng(st.seed))
        h = []
        face = plane_to_pole(st.face_dipdir, st.face_dip)
        X, Y = lower_great_circles(face[None], view)
        (hh,) = ax.plot(X, Y, color=st.face_color, lw=1.8, zorder=z, label=f"Slope {st.face_dipdir:03.0f}/{st.face_dip:02.0f}")
        h.append(hh)
        vertical = np.array([0.0, 0.0, -1.0])
        if st.show_planar:
            # daylight envelope: poles of planes whose dip vector lies on the face
            gc = great_circle_points(face[None], 721)[0]
            gc = gc[gc[:, 2] < -1e-9]
            trend, plunge = vector_to_line(gc)
            env = line_to_vector(trend + 180.0, 90.0 - plunge)
            order = np.argsort((trend - st.face_dipdir + 180.0) % 360.0)
            X, Y = project_polylines(env[order][None], view, axial=False)
            ax.plot(X, Y, color=st.planar_color, lw=1.0, ls="--", zorder=z)
            X, Y = project_polylines(small_circle_points(vertical, st.friction), view, axial=True)
            ax.plot(X, Y, color=st.planar_color, lw=0.8, ls=":", zorder=z)
            self._lateral_lines(st.face_dipdir + 180.0, st.lateral_limit, st.planar_color, view, z)
            crit = res.planar
            X, Y = view.project_axes(d.vectors[crit])
            (hh,) = ax.plot(X, Y, ls="none", marker="o", ms=st.size, mfc=st.planar_color, mec="black",
                            mew=0.3, zorder=z + 0.5, clip_on=False,
                            label=f"Planar: {crit.sum()}/{len(crit)} ({100 * crit.mean():.1f}%)")
            h.append(hh)
        if st.show_toppling:
            X, Y = project_polylines(small_circle_points(vertical, 90.0 - (st.face_dip - st.friction)), view,
                                     axial=True) if st.face_dip > st.friction else (np.array([]), np.array([]))
            ax.plot(X, Y, color=st.toppling_color, lw=0.8, ls="-.", zorder=z)
            self._lateral_lines(st.face_dipdir, st.lateral_limit, st.toppling_color, view, z)
            crit = res.toppling
            X, Y = view.project_axes(d.vectors[crit])
            (hh,) = ax.plot(X, Y, ls="none", marker="s", ms=st.size, mfc=st.toppling_color, mec="black",
                            mew=0.3, zorder=z + 0.5, clip_on=False,
                            label=f"Flexural toppling: {crit.sum()}/{len(crit)} ({100 * crit.mean():.1f}%)")
            h.append(hh)
        if st.show_wedge:
            X, Y = project_polylines(small_circle_points(vertical, 90.0 - st.friction), view, axial=True)
            ax.plot(X, Y, color=st.wedge_color, lw=0.8, ls=":", zorder=z)
            X, Y = view.project_axes(res.wedge_lines) if len(res.wedge_lines) else ([], [])
            lab = (f"Wedge: {len(res.wedge_pairs)}/{res.n_pairs_tested} intersections "
                   f"({100 * len(res.wedge_pairs) / max(1, res.n_pairs_tested):.1f}%)"
                   + (" [sampled]" if res.pairs_sampled else ""))
            (hh,) = ax.plot(X, Y, ls="none", marker="^", ms=st.size * 0.8, mfc=st.wedge_color, mec="none",
                            alpha=0.6, zorder=z + 0.4, clip_on=False, label=lab)
            h.append(hh)
        return h

    def _lateral_lines(self, azimuth, limit, color, view, z):
        t = np.radians(np.linspace(0.0, 90.0, 91))
        curves = []
        for az in (azimuth - limit, azimuth + limit):
            hdir = line_to_vector(az, 0.0)
            curves.append(np.cos(t)[:, None] * hdir[None] + np.sin(t)[:, None] * np.array([0, 0, -1.0])[None])
        X, Y = project_polylines(np.array(curves), view, axial=False)
        self.ax.plot(X, Y, color=color, lw=0.8, ls=":", zorder=z)
