"""3-D view of the orientation data on the sphere (matplotlib mplot3d, no Qt).

Geographic frame: x = East, y = North, z = Up, unit sphere centred at the
origin. Axial data are drawn at their lower ends (or upper ends, or both,
following ``View3DSettings.hemisphere``).

The same layers that are visible on the stereonet are drawn here:
poles/lines (points or rods from the centre), planes (great-circle traces
or discs through the centre), eigenvectors, Fisher mean and cone, small
circles, faults (planes, slickenlines and hanging-wall slip vectors), P/T
axes, principal stresses, and densities / right dihedra either on the
sphere surface or on the equatorial plane (as the stereographic projection
chosen in the Projection panel), with adjustable transparency.

mplot3d draws whole artists in a fixed order (no depth buffer). To keep the
equatorial plane in front of or behind the data correctly, each hemisphere
is drawn as a separate pass, and the passes are stacked according to the
side the camera looks from: seen from above, the lower hemisphere is drawn
first, then the equatorial plane, then the upper hemisphere (and the
reverse seen from below). Inside a hemisphere the order is sphere,
density, discs, traces, points, vectors.
"""
from __future__ import annotations

import inspect

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.tri import Triangulation
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

from ..core.geometry import small_circle_points
from ..core.orientation import normalize, to_lower_hemisphere
from ..core.projection import View
from ..i18n import _
from ..project import GRID_DETAIL, Project
from .markers import UNFILLED_MARKERS, edge_for
from .stereonet import CARDINAL_LABELS, SIGMA_LABELS, contour_levels

__all__ = ["Sphere3DRenderer"]

_UP = np.array([0.0, 0.0, 1.0])
Z = {"sphere": 1, "density": 3, "discs": 4, "traces": 5, "points": 6, "vectors": 7}
Z_EQUATOR = 20  # between the two hemisphere passes (bases 0 and 30)
Z_LABELS = 60


def _add_collection(ax, col):
    """Add a 3-D collection without the automatic axis limits (the view sets its
    own). matplotlib 3.10 computes them with ``np.array(segments)``, which fails
    for segments of different lengths (great-circle arcs); 3.8 has no
    ``autolim`` argument and computes nothing."""
    if "autolim" in inspect.signature(ax.add_collection3d).parameters:
        return ax.add_collection3d(col, autolim=False)
    return ax.add_collection3d(col)


class Sphere3DRenderer:
    def __init__(self, figure):
        self.fig = figure
        self.ax = None
        self.errors: list[str] = []
        self.camera = (28.0, -60.0, 0.0)  # elevation, azimuth, roll (deg)
        self.zoom = 1.0  # extra zoom factor (mouse wheel)
        self.half = "lower"  # hemisphere of the current drawing pass
        self.zbase = 0
        self.first_pass = True

    def z(self, key: str) -> float:
        return self.zbase + Z[key]

    def looking_from_above(self) -> bool:
        return (self.ax.elev if self.ax is not None else self.camera[0]) >= 0

    # ------------------------------------------------------------------ helpers
    def _ends(self, v: np.ndarray) -> np.ndarray:
        """Ends of axial data shown for the chosen hemisphere."""
        low = to_lower_hemisphere(np.atleast_2d(v))
        return low if self.half == "lower" else -low

    def _half_circles(self, normals: np.ndarray, n: int = 91) -> list[np.ndarray]:
        """Arcs of the great circles inside the visible hemisphere(s)."""
        normals = normalize(np.atleast_2d(normals))
        h = np.cross(_UP[None, :], normals)
        flat = np.linalg.norm(h, axis=1) < 1e-12
        h[flat] = [1.0, 0.0, 0.0]
        h = normalize(h)
        d = np.cross(normals, h)
        d = np.where((d[:, 2] > 0)[:, None], -d, d)  # pointing down
        t = np.linspace(0.0, np.pi, n)
        lower = h[:, None, :] * np.cos(t)[None, :, None] + d[:, None, :] * np.sin(t)[None, :, None]
        return list(lower) if self.half == "lower" else list(-lower)

    def _visible_part(self, poly: np.ndarray) -> list[np.ndarray]:
        """Split a closed 3-D curve and keep the parts in the visible hemisphere."""
        keep = poly[:, 2] <= 1e-9 if self.half == "lower" else poly[:, 2] >= -1e-9
        out, cur = [], []
        for p, k in zip(poly, keep):
            if k:
                cur.append(p)
            elif cur:
                out.append(np.array(cur))
                cur = []
        if cur:
            out.append(np.array(cur))
        return [c for c in out if len(c) > 1]

    # ------------------------------------------------------------------ main
    def draw(self, project: Project, selection: dict[int, np.ndarray] | None = None):
        if self.ax is not None:  # keep the camera chosen with the mouse
            self.camera = (self.ax.elev, self.ax.azim, getattr(self.ax, "roll", 0.0))
        self.fig.clear()
        self.s = s = project.view3d
        self.errors = []
        self.fs = fs = project.view.font_size
        # the lower hemisphere fills the upper part of its bounding box when seen
        # obliquely, so its axes are shifted down a little to centre the bowl
        rect = {"lower": [0.0, -0.04, 1.0, 1.04], "upper": [0.0, 0.0, 1.0, 1.04],
                "both": [0.0, 0.0, 1.0, 1.0]}[s.hemisphere]
        ax = self.ax = self.fig.add_axes(rect, projection="3d", computed_zorder=False)
        ax.set_axis_off()
        zmin = -1.0 if s.hemisphere in ("lower", "both") else 0.0
        zmax = 1.0 if s.hemisphere in ("upper", "both") else 0.0
        ax.set_xlim(-1.22, 1.22)
        ax.set_ylim(-1.22, 1.22)
        ax.set_zlim(zmin, zmax)
        # zoom chosen so that sphere and N/E/S/W labels fit in the canvas
        self.aspect = (2.44, 2.44, zmax - zmin)
        self.base_zoom = 1.1 if s.hemisphere == "both" else 1.2
        ax.set_box_aspect(self.aspect, zoom=self.base_zoom * self.zoom)
        ax.view_init(*self.camera)
        halves = ["lower", "upper"] if s.hemisphere == "both" else [s.hemisphere]
        from_above = self.camera[0] >= 0
        handles: list = []
        for i, half in enumerate(halves):
            self.half, self.first_pass = half, i == 0
            self.zbase = 0 if (half == "lower") == from_above else 30
            self._shell()
            for item in reversed(project.items):
                if not item.visible:
                    continue
                for layer in reversed(item.layers):
                    if not layer.visible or layer.target != "stereonet":
                        continue
                    try:
                        h = self._layer(item, layer, project)
                    except ValueError as exc:
                        if self.first_pass:
                            self.errors.append(f"{item.name} / {_(layer.label)}: {exc}")
                        continue
                    if self.first_pass:
                        handles += h
            if selection:
                for item in project.items:
                    idx = selection.get(item.uid)
                    if idx is None or len(idx) == 0 or not item.visible or item.selection_vectors() is None:
                        continue
                    p = self._ends(item.selection_vectors()[idx])
                    ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=110, facecolors="none", edgecolors="#ffcc00",
                               linewidths=2.0, depthshade=False, zorder=self.z("vectors") + 1)
        self._equator()
        if handles:
            leg = self.fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.005, 0.995),
                                  fontsize=fs - 1, frameon=True, framealpha=0.85, edgecolor="none")
            leg.set_zorder(Z_LABELS + 10)
        if self.errors:
            self.fig.text(0.01, 0.01, "\n".join(self.errors), color="#b2182b", fontsize=fs, va="bottom")

    # ------------------------------------------------------------------ frame
    def _shell(self):
        """Sphere surface and net lines of the current hemisphere pass."""
        ax, s = self.ax, self.s
        th0, th1 = (np.pi / 2, np.pi) if self.half == "lower" else (0.0, np.pi / 2)
        th = np.linspace(th0, th1, 25)
        ph = np.linspace(0, 2 * np.pi, 73)
        T, P = np.meshgrid(th, ph)
        X, Y, Zs = np.sin(T) * np.sin(P), np.sin(T) * np.cos(P), np.cos(T)
        if s.sphere_alpha > 0:
            ax.plot_surface(X, Y, Zs, color=s.sphere_color, alpha=s.sphere_alpha, linewidth=0,
                            shade=False, zorder=self.z("sphere"))
        if s.net:
            segs = []
            for az in np.radians(np.arange(0, 360, s.net_spacing)):  # meridians
                t = np.linspace(th0, th1, 60)
                segs.append(np.column_stack((np.sin(t) * np.sin(az), np.sin(t) * np.cos(az), np.cos(t))))
            for lat in np.arange(-90 + s.net_spacing, 90, s.net_spacing):  # parallels
                c = np.radians(90 - lat)
                if not th0 - 1e-9 <= c <= th1 + 1e-9 or abs(c - np.pi / 2) < 1e-9:
                    continue
                p = np.linspace(0, 2 * np.pi, 120)
                segs.append(np.column_stack((np.sin(c) * np.sin(p), np.sin(c) * np.cos(p),
                                             np.full_like(p, np.cos(c)))))
            _add_collection(ax, Line3DCollection(segs, colors="#7f7f7f", linewidths=0.4, alpha=0.6,
                                                 zorder=self.z("sphere")))
        if s.labels and self.half == "lower":
            ax.text(0, 0, -1.08, _("down"), fontsize=self.fs - 1, color="#555555", ha="center",
                    zorder=self.z("vectors") + 2)
        if s.labels and self.half == "upper":
            ax.text(0, 0, 1.05, _("up"), fontsize=self.fs - 1, color="#555555", ha="center",
                    zorder=self.z("vectors") + 2)

    def _equator(self):
        """Equatorial plane, primitive circle, N-S/E-W lines and labels -
        drawn between the two hemisphere passes."""
        ax, s = self.ax, self.s
        p = np.linspace(0, 2 * np.pi, 361)
        rim = np.column_stack((np.sin(p), np.cos(p), np.zeros_like(p)))
        if s.equator and s.equator_alpha > 0:
            _add_collection(ax, Poly3DCollection([rim], facecolors=s.equator_color, edgecolors="none",
                                                 alpha=s.equator_alpha, zorder=Z_EQUATOR))
        ax.plot(rim[:, 0], rim[:, 1], rim[:, 2], color="black", lw=1.2, zorder=Z_EQUATOR + 2)
        if s.axes:
            ax.plot([-1, 1], [0, 0], [0, 0], color="#7f7f7f", lw=0.6, zorder=Z_EQUATOR + 2)
            ax.plot([0, 0], [-1, 1], [0, 0], color="#7f7f7f", lw=0.6, zorder=Z_EQUATOR + 2)
        if s.labels:
            r = 1.22  # outside the rim so the letters do not cover it
            for name, (x, y) in {"N": (0, r), "E": (r, 0), "S": (0, -r), "W": (-r, 0)}.items():
                ax.text(x, y, 0, _(CARDINAL_LABELS[name]), fontsize=self.fs + 2, fontweight="bold", ha="center", va="center",
                        zorder=Z_LABELS)

    def set_wheel_zoom(self, factor: float):
        self.zoom = float(np.clip(factor, 0.3, 5.0))
        if self.ax is not None:
            self.ax.set_box_aspect(self.aspect, zoom=self.base_zoom * self.zoom)

    # ------------------------------------------------------------------ layers
    def _points(self, v, st, label):
        p = self._ends(v)
        out = []
        if self.s.lines_as in ("points", "both"):
            self.ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=st.size ** 2, c=st.color,
                            edgecolors=None if st.marker in UNFILLED_MARKERS else st.edgecolor,
                            linewidths=st.edgewidth, alpha=st.alpha, depthshade=False, marker=st.marker,
                            zorder=self.z("points"))
        if self.s.lines_as in ("rods", "both"):
            segs = np.stack((np.zeros_like(p), p), axis=1)
            _add_collection(self.ax, Line3DCollection(segs, colors=st.color, linewidths=max(0.6, st.size / 4),
                                                      alpha=st.alpha, zorder=self.z("vectors")))
        out.append(Line2D([], [], ls="none", marker=st.marker, ms=st.size, mfc=st.color,
                          mec=edge_for(st.marker, st.color, st.edgecolor), label=label))
        return out

    def _directions(self, v, st, label):
        """Paleomagnetic directions are vectors: drawn at their true end in
        the whole-sphere view; in a one-hemisphere view the others are
        mirrored into it (same declination) and drawn open, as on the net."""
        v = np.atleast_2d(v)
        lower = v[:, 2] <= 0
        if self.s.hemisphere == "both":
            sel = lower if self.half == "lower" else ~lower
            groups = [(v[sel], True)]
        else:
            m = v.copy()
            m[:, 2] = -np.abs(m[:, 2]) if self.half == "lower" else np.abs(m[:, 2])
            shown = lower if self.half == "lower" else ~lower
            groups = [(m[shown], True), (m[~shown], False)]
        mk = getattr(st, "marker", "o")
        for p, filled in groups:
            if len(p) == 0:
                continue
            self.ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=st.size ** 2, marker=mk,
                            c=st.color if filled else "white", edgecolors="black" if filled else st.color,
                            linewidths=0.6 if filled else 1.0, depthshade=False, zorder=self.z("points"))
        return [Line2D([], [], ls="none", marker=mk, ms=st.size, mfc=st.color, mec="black", label=label)]

    # helpers for the draw3d functions of plugin layers (registry.LayerType.draw3d);
    # each returns legend handles
    def ends(self, v):
        """Points on the sphere of the axes v in the hemisphere being drawn."""
        return self._ends(v)

    def points(self, v, st, label):
        """Axes (points on the sphere and/or rods) with a PointStyle-like style."""
        return self._points(v, st, label)

    def directions(self, v, st, label):
        """Vectors (e.g. paleomagnetic directions): true end on the whole sphere,
        mirrored and open in a one-hemisphere view. Style: marker, size, color."""
        return self._directions(v, st, label)

    def planes(self, poles, st, label):
        """Planes (traces and/or discs) with a LineStyle-like style."""
        return self._planes(poles, st, label)

    def arrows(self, vecs, colors, labels, length=1.0, lw=2.5, name=""):
        """Axes drawn as arrows from the centre."""
        return self._arrows(vecs, colors, labels, length, lw, name)

    def _planes(self, poles, st, label):
        ax, s = self.ax, self.s
        out = []
        arcs = self._half_circles(poles)
        if s.planes_as in ("traces", "both"):
            _add_collection(ax, Line3DCollection(arcs, colors=st.color, linewidths=st.width, alpha=st.alpha,
                                                 linestyles=st.linestyle, zorder=self.z("traces")))
        if s.planes_as in ("discs", "both"):
            polys = [np.vstack(([0.0, 0.0, 0.0], a)) for a in arcs]
            _add_collection(ax, Poly3DCollection(polys, facecolors=st.color, edgecolors="none",
                                                 alpha=s.disc_alpha, zorder=self.z("discs")))
        out.append(Line2D([], [], color=st.color, lw=st.width, label=label))
        return out

    def _arrows(self, vecs, colors, labels, length=1.0, lw=2.5, name=""):
        ax = self.ax
        out = []
        for v, c, lab in zip(vecs, colors, labels):
            for e in self._ends(v):
                ax.quiver(0, 0, 0, *(e * length), color=c, linewidth=lw, arrow_length_ratio=0.12,
                          zorder=self.z("vectors"))
                if lab:
                    ax.text(*(e * length * 1.1), lab.split()[0], fontsize=self.fs, color=c, fontweight="bold",
                            zorder=self.z("vectors") + 2)
            out.append(Line2D([], [], color=c, lw=lw, label=f"{name} {lab}".strip()))
        return out

    def _density(self, nodes, values, st, units, label):
        ax, s = self.ax, self.s
        levels = contour_levels(values, st)
        cmap = colormaps[st.cmap]
        norm = BoundaryNorm(levels, cmap.N, extend="max")
        out = []
        if s.density_on in ("sphere", "both"):
            # triangulate the hemisphere nodes in their equal-area projection
            X, Y = View("equal-area").project_axes(nodes)
            tri = Triangulation(X, Y)
            low = to_lower_hemisphere(nodes)
            faces_v = values[tri.triangles].mean(axis=1)
            cols = cmap(norm(faces_v))
            sign = 1.0 if self.half == "lower" else -1.0
            pts = sign * low * 0.995  # just inside the sphere
            _add_collection(ax, Poly3DCollection(pts[tri.triangles], facecolors=cols, edgecolors="none",
                                                 alpha=s.density_alpha, zorder=self.z("density")))
        if s.density_on in ("plane", "both") and self.first_pass:
            v = View(self.projection, "upper" if s.hemisphere == "upper" else "lower")
            pts = np.vstack((nodes, -nodes))
            vals = np.concatenate((values, values))
            X, Y = v.project_axes(pts)
            ax.tricontourf(Triangulation(X, Y), vals, levels=levels, cmap=cmap, extend="max", zdir="z",
                           offset=0.0, alpha=s.density_alpha, zorder=Z_EQUATOR + 1)
        out.append(Patch(facecolor=cmap(0.7), alpha=s.density_alpha,
                         label=f"{label} ({levels[0]:.3g}–{levels[-1]:.3g} {units})"))
        return out

    def _layer(self, item, layer, project):
        k, d, st, name = layer.kind, item.data, layer.style, item.name
        self.projection = project.view.projection
        t = layer.type
        if t.draw3d is not None:  # layer of a plugin
            return t.draw3d(self, item, layer)
        if t.plugin != "OpenStereo":
            raise ValueError(_("{layer} has no 3-D representation").format(layer=_(layer.label)))
        if k in ("poles", "points"):
            return self._points(d.vectors, st, f"{name} ({layer.legend_label})")
        if k == "fault_poles":
            return self._points(d.planes.vectors, st, _("{name} (fault poles)").format(name=name))
        if k == "slickenlines":
            return self._points(d.lines.vectors, st, _("{name} (slickenlines)").format(name=name))
        if k == "great_circles":
            return self._planes(d.vectors, st, _("{name} (planes)").format(name=name))
        if k == "fault_planes":
            return self._planes(d.planes.vectors, st, _("{name} (fault planes)").format(name=name))
        if k == "contours":
            res = d.density(st.method, GRID_DETAIL[st.grid], weights=item.terzaghi_weights(), **st.density_kwargs())
            return self._density(res.nodes, res.values, st, res.units, _("{name} density").format(name=name))
        if k == "dihedra":
            res = d.dihedra(st.method, GRID_DETAIL[st.grid], **st.analysis_kwargs())
            out = self._density(res.nodes, res.values, st, "% P", _("{name} right dihedra").format(name=name))
            if res.axes is not None and st.show_axes:
                labs = [f"σ{i + 1} {t:05.1f}/{p:04.1f}" for i, (t, p) in enumerate(res.attitudes)]
                out += self._arrows(res.axes, ["#d62728", "#2ca02c", "#1f77b4"], labs, lw=2.0,
                                    name=_("{name} [dihedra]").format(name=name))
            return out
        if k == "eigen":
            e = d.eigen
            if e is None:
                raise ValueError("eigenvectors need at least 3 measurements")
            idx = st.shown("pole")
            labs = [f"V{i + 1} {e.attitudes[i][0]:05.1f}/{e.attitudes[i][1]:04.1f}" for i in idx]
            out = self._arrows(e.eigenvectors[idx], [st.colors[i] for i in idx], labs, name=name) if idx else []
            for i in st.shown("plane"):
                out += self._planes(e.eigenvectors[i][None], _Tmp(st.colors[i], st.plane_width, st.plane_linestyle, 1.0),
                                    _("{name} plane ⊥ V{i}").format(name=name, i=i + 1)
                                    + (_(" (best-fit girdle)") if i == 2 else ""))
            return out
        if k == "fisher":
            f = d.fisher(st.confidence)
            if f is None:
                raise ValueError("Fisher statistics need at least 2 measurements")
            t, p = f.mean_attitude
            out = self._arrows([f.mean], [st.color], [_("mean {attitude}").format(attitude=f"{t:05.1f}/{p:04.1f}")], lw=2.0, name=name)
            if st.cone and 0 < f.alpha < 90:
                circle = small_circle_points(self._ends(f.mean)[0], f.alpha)[0]
                self.ax.plot(*circle.T, color=st.cone_color, lw=st.cone_width, zorder=self.z("traces"))
            return out
        if k == "small_circles":
            segs = []
            for a, alpha in zip(d.vectors, d.alpha):
                for e in self._ends(a):
                    segs += self._visible_part(small_circle_points(e, alpha)[0])
            _add_collection(self.ax, Line3DCollection(segs, colors=st.color, linewidths=st.width,
                                                      linestyles=st.linestyle, zorder=self.z("traces")))
            return [Line2D([], [], color=st.color, lw=st.width, label=_("{name} (small circles)").format(name=name))]
        if k in ("angelier", "slip_linear"):
            n, s_, known, _known = d.kinematics
            ax = self.ax
            if st.planes and self.s.planes_as != "discs":
                self._planes(d.planes.vectors, _Tmp(st.color, 0.6 * st.width, "-", 0.5), "")
            # hanging-wall slip vectors drawn from the centre (true 3-D direction)
            sv = s_[known] * 0.85
            if self.s.hemisphere == "both":
                sv = sv[sv[:, 2] <= 0] if self.half == "lower" else sv[sv[:, 2] > 0]
            if len(sv) == 0:
                return [Line2D([], [], color=st.color, lw=st.width, label=_("{name} (hanging-wall slip vectors)").format(name=name))]
            ax.quiver(np.zeros(len(sv)), np.zeros(len(sv)), np.zeros(len(sv)), sv[:, 0], sv[:, 1], sv[:, 2],
                      color=st.color, linewidth=st.width, arrow_length_ratio=0.15, zorder=self.z("vectors"))
            return [Line2D([], [], color=st.color, lw=st.width, label=_("{name} (hanging-wall slip vectors)").format(name=name))]
        if k == "pt_axes":
            P, T, _B = d.pt
            out = []
            for vecs, mk, col, lab in ((P, st.p_marker, st.p_color, "P"), (T, st.t_marker, st.t_color, "T")):
                p = self._ends(vecs)
                self.ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=st.size ** 2, c=col, edgecolors="black",
                                marker=mk, depthshade=False, zorder=self.z("points"))
                out.append(Line2D([], [], ls="none", marker=mk, ms=st.size, mfc=col, mec="black",
                                  label=_("{name} {P_or_T} axes").format(name=name, P_or_T=lab)))
            return out
        if k == "paleostress":
            res = d.paleostress(st.method, **st.inversion_kwargs())
            labs = [f"{SIGMA_LABELS[i]} {t:05.1f}/{p:04.1f}" for i, (t, p) in enumerate(res.attitudes)]
            return self._arrows(res.axes, [st.color1, st.color2, st.color3], labs, lw=3.0,
                                name=f"{name} [{st.method}]")
        if k == "set_window":
            return []  # set windows are stereonet tools (members keep their dataset colour in 3-D)
        raise ValueError(f"layer kind {k!r} has no 3-D representation")


class _Tmp:
    """Minimal line style for internal traces."""

    def __init__(self, color, width, linestyle, alpha, marker="o", size=6.0):
        self.color, self.width, self.linestyle, self.alpha = color, width, linestyle, alpha
        self.marker, self.size = marker, size


TraceStyle = _Tmp  # public name, for plugins: TraceStyle(color, width, linestyle, alpha, marker="o", size=6.0)
