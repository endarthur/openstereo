"""Direct toppling: kinematic analysis of rock slopes for the toppling of
blocks bounded by two intersecting joint sets and a base plane.

Criteria of Hudson & Harrison (1997, Engineering Rock Mechanics: An
Introduction to the Principles, Pergamon), as in the "Direct Toppling" mode
of Rocscience Dips. The slope face has dip direction a_f and dip psi_f; phi
is the friction angle and L the lateral limit. For a line (lower hemisphere)
with trend a and plunge p, let d = |a - (a_f + 180)| (0-180): its angle to
the direction *into* the slope.

Intersections of every pair of planes (the axes of possible blocks):
    zone 1   d <= L  and  90 - psi_f <= p < 90 - phi
    zone 2   d <= L  and  p >= 90 - psi_f  and  p >= 90 - phi
             (inside the friction cone: steeper, the greater risk)
    zone 3   L < d <= 90  and  p >= 90 - phi   (oblique toppling of
             near-vertical intersections outside the lateral limits)
    Zones 1 + 2 are the primary critical zone; zone 3 the secondary one.
    The curved limit p >= 90 - psi_f (a cone with half-angle psi_f about
    the vertical) keeps the angle between the face and the blocks <= 90.

Base planes (poles, same zones): planes dipping out of the slope that
undercut the blocks. Poles in zone 1 are release planes that can also slide
(dip between phi and psi_f); poles in zones 2 and 3 (inside the friction
cone, dip < phi) are release planes only. Planes dipping into the slope are
not counted.

Percentages: critical intersections / all intersections tested; base
planes / all planes. With more pairs than ``max_pairs``, a random sample of
pairs (seeded) is tested, as for wedge sliding.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from openstereo.core.orientation import plane_to_pole, to_lower_hemisphere, vector_to_line
from openstereo.core.slope import SlopeParameters, angular_difference
from openstereo.project import opt

NAME = "Direct toppling"
VERSION = "1.0"
API_VERSION = 1
DESCRIPTION = ("Kinematic analysis of direct toppling (Hudson & Harrison 1997): critical intersections of "
               "plane pairs and base planes, with the primary and oblique-toppling zones.")

ZONE_NAMES = {1: "zone 1", 2: "zone 2 (inside friction cone)", 3: "zone 3 (oblique)"}
SHORT = {1: "zone 1", 2: "zone 2", 3: "zone 3, oblique"}


# ---------------------------------------------------------------- science (no Qt, no matplotlib)
def toppling_zones(vectors: np.ndarray, params: SlopeParameters) -> np.ndarray:
    """Zone (0 = not critical, 1, 2, 3) of lines given as unit vectors; the
    zones of the module docstring. Upward vectors are taken as their
    lower-hemisphere equivalents (lines are axes)."""
    v = to_lower_hemisphere(np.atleast_2d(np.asarray(vectors, float)))
    trend, plunge = vector_to_line(v)
    d = angular_difference(trend, params.face_dipdir + 180.0)
    vertical = plunge >= 90.0 - 1e-9  # a vertical line has no trend: it is inside the limits
    d = np.where(vertical, 0.0, d)
    within = d <= params.lateral_limit
    into = d <= 90.0
    slope_cone = plunge >= 90.0 - params.face_dip
    friction_cone = plunge >= 90.0 - params.friction
    zone = np.zeros(len(v), int)
    zone[within & slope_cone & ~friction_cone] = 1
    zone[within & slope_cone & friction_cone] = 2
    zone[into & ~within & friction_cone] = 3
    return zone


@dataclass(frozen=True)
class DirectTopplingResult:
    params: SlopeParameters
    n_planes: int
    pole_zone: np.ndarray  # (n,) zone of each plane as a base plane
    pairs: np.ndarray  # (k, 2) plane indices of the intersections tested
    lines: np.ndarray  # (k, 3) intersection lines (lower hemisphere)
    line_zone: np.ndarray  # (k,) zone of each intersection
    sampled: bool  # True when a random sample of the pairs was tested

    def counts(self) -> dict:
        k, n = len(self.lines), self.n_planes
        out = {}
        for z in (1, 2, 3):
            ni, nb = int((self.line_zone == z).sum()), int((self.pole_zone == z).sum())
            out[z] = (ni, 100.0 * ni / max(1, k), nb, 100.0 * nb / max(1, n))
        return out


def direct_toppling(dipdir, dip, params: SlopeParameters, max_pairs: int, seed: int) -> DirectTopplingResult:
    """Direct-toppling analysis of a set of planes (dip direction / dip, deg)."""
    dipdir = np.asarray(dipdir, float)
    dip = np.asarray(dip, float)
    poles = plane_to_pole(dipdir, dip)
    n = len(poles)
    i, j = np.triu_indices(n, k=1)
    sampled = len(i) > max_pairs
    if sampled:
        pick = np.random.default_rng(seed).choice(len(i), size=max_pairs, replace=False)
        i, j = i[pick], j[pick]
    c = np.cross(poles[i], poles[j])
    norm = np.linalg.norm(c, axis=1)
    ok = norm > 1e-8  # parallel planes have no intersection
    i, j = i[ok], j[ok]
    lines = to_lower_hemisphere(c[ok] / norm[ok, None]) if ok.any() else np.zeros((0, 3))
    return DirectTopplingResult(params, n, toppling_zones(poles, params), np.stack((i, j), axis=1), lines,
                                toppling_zones(lines, params) if len(lines) else np.zeros(0, int), sampled)


# ---------------------------------------------------------------- style (fields generate the Properties panel)
@dataclass
class DirectTopplingStyle:
    face_dipdir: float = opt(180.0, "Slope dip direction", "float", min=0.0, max=360.0, step=1.0)
    face_dip: float = opt(70.0, "Slope dip", "float", min=1.0, max=90.0, step=1.0)
    friction: float = opt(30.0, "Friction angle", "float", min=0.0, max=89.0, step=1.0)
    lateral_limit: float = opt(20.0, "Lateral limits (+/- deg)", "float", min=1.0, max=90.0, step=1.0)
    max_pairs: int = opt(200_000, "Max. plane pairs (intersections)", "int", min=100, max=5_000_000)
    seed: int = opt(0, "Random seed (pair sampling)", "int", min=0, max=2**31 - 1)
    intersections: bool = opt(True, "Critical intersections", "bool")
    other_intersections: bool = opt(False, "Non-critical intersections (grey)", "bool")
    base_planes: bool = opt(True, "Base planes (poles)", "bool")
    oblique: bool = opt(True, "Oblique toppling (zone 3)", "bool")
    face_color: str = opt("#000000", "Slope face colour", "color")
    zone1_color: str = opt("#fd8d3c", "Zone 1 colour", "color")
    zone2_color: str = opt("#d62728", "Zone 2 colour", "color")
    zone3_color: str = opt("#9e9ac8", "Zone 3 colour", "color")
    limits_color: str = opt("#636363", "Zone boundaries colour", "color")
    size: float = opt(4.0, "Marker size", "float", min=1.0, max=20.0, step=0.5)

    def params(self) -> SlopeParameters:
        return SlopeParameters(self.face_dipdir, self.face_dip, self.friction, self.lateral_limit)

    def analysis(self, data) -> DirectTopplingResult:
        return direct_toppling(data.dipdir, data.dip, self.params(), self.max_pairs, self.seed)


# ---------------------------------------------------------------- drawing
def _boundaries(st) -> list:
    """Polylines (unit vectors) of the zone boundaries: lateral limits from
    the primitive to the centre, the slope cone and the friction cone (on the
    side into the slope)."""
    into = st.face_dipdir + 180.0
    down = np.array([0.0, 0.0, -1.0])

    def line_through(az, p0, p1):
        p = np.radians(np.linspace(p0, p1, 91))
        h = np.array([np.sin(np.radians(az)), np.cos(np.radians(az)), 0.0])
        return np.cos(p)[:, None] * h[None] + np.sin(p)[:, None] * down[None]

    def arc(plunge, az0, az1):
        a = np.radians(np.linspace(az0, az1, 181))
        p = np.radians(plunge)
        return np.column_stack((np.cos(p) * np.sin(a), np.cos(p) * np.cos(a), np.full(len(a), -np.sin(p))))

    L = st.lateral_limit
    out = [line_through(into - L, 0.0, 90.0), line_through(into + L, 0.0, 90.0),
           arc(90.0 - st.face_dip, into - L, into + L)]
    if st.friction > 0:
        out.append(arc(90.0 - st.friction, into - 90.0, into + 90.0))
    return out


def draw(renderer, item, layer, view, z, fs):
    from matplotlib.lines import Line2D

    from openstereo.core.geometry import lower_great_circles, project_polylines
    st, ax, d = layer.style, renderer.ax, item.data
    res = st.analysis(d)
    face = plane_to_pole(st.face_dipdir, st.face_dip)
    X, Y = lower_great_circles(face[None], view)
    (h,) = ax.plot(X, Y, color=st.face_color, lw=1.8, zorder=z,
                   label=f"{item.name}: direct toppling, slope {st.face_dipdir:03.0f}/{st.face_dip:02.0f}, "
                         f"φ {st.friction:g}°, ±{st.lateral_limit:g}°")
    handles = [h]
    for poly in _boundaries(st):
        X, Y = project_polylines(poly[None], view, axial=False)
        ax.plot(X, Y, color=st.limits_color, lw=0.8, ls="--", zorder=z)
    colors = {1: st.zone1_color, 2: st.zone2_color, 3: st.zone3_color}
    zones = (1, 2, 3) if st.oblique else (1, 2)
    k = len(res.lines)
    if st.other_intersections and k:
        X, Y = view.project_axes(res.lines[res.line_zone == 0])
        ax.plot(X, Y, ls="none", marker=".", ms=st.size * 0.6, color="#b0b0b0", zorder=z + 0.1, clip_on=False)
    if st.intersections:
        for zn in zones:
            sel = res.line_zone == zn
            X, Y = view.project_axes(res.lines[sel]) if sel.any() else ([], [])
            ax.plot(X, Y, ls="none", marker="^", ms=st.size, mfc=colors[zn], mec="none", alpha=0.8,
                    zorder=z + 0.3, clip_on=False)
            handles.append(Line2D([], [], ls="none", marker="^", ms=st.size + 2, mfc=colors[zn], mec="none",
                                  label=f"   intersections, {SHORT[zn]}: {int(sel.sum())}/{k} "
                                        f"({100 * sel.sum() / max(1, k):.1f}%)"
                                        + (" [sampled]" if res.sampled else "")))
    if st.base_planes:
        for zn in zones:
            sel = res.pole_zone == zn
            X, Y = view.project_axes(d.vectors[sel]) if sel.any() else ([], [])
            # above the poles of the dataset (points are drawn at z ~300)
            ax.plot(X, Y, ls="none", marker="s", ms=st.size + 1, mfc=colors[zn], mec="black", mew=0.4,
                    zorder=z + 120, clip_on=False)
            kind = "sliding" if zn == 1 else "release only"
            handles.append(Line2D([], [], ls="none", marker="s", ms=st.size + 2, mfc=colors[zn], mec="black",
                                  label=f"   base planes, {SHORT[zn]} ({kind}): {int(sel.sum())}/{res.n_planes} "
                                        f"({100 * sel.sum() / max(1, res.n_planes):.1f}%)"))
    return handles


def draw3d(renderer, item, layer):
    raise ValueError("the direct toppling analysis is shown on the stereonet only")


# ---------------------------------------------------------------- report
def report_rows(item) -> list:
    rows = []
    for lyr in item.layers:
        if lyr.kind != "direct_toppling" or not lyr.visible:
            continue
        st = lyr.style
        res = st.analysis(item.data)
        rows.append(("Direct toppling (Hudson & Harrison 1997)",
                     f"slope {st.face_dipdir:05.1f}/{st.face_dip:04.1f}, friction {st.friction:g}°, lateral limits "
                     f"±{st.lateral_limit:g}°; {len(res.lines)} intersections tested"
                     + (f" (random sample of pairs, seed {st.seed})" if res.sampled else "")))
        c = res.counts()
        for zn in (1, 2, 3):
            ni, pi, nb, pb = c[zn]
            rows.append((f"  {ZONE_NAMES[zn].capitalize()}", f"intersections {ni} ({pi:.1f}%); base planes {nb} "
                                                             f"({pb:.1f}%, {'sliding' if zn == 1 else 'non-sliding'})"))
        prim = c[1][0] + c[2][0]
        rows.append(("  Primary critical zone (1 + 2)", f"{prim} intersections "
                                                        f"({100 * prim / max(1, len(res.lines)):.1f}%)"))
    return rows


# ---------------------------------------------------------------- interface
def add_analysis(window, item, layer=None, values=None):
    """Context menu: add a direct-toppling layer; ``values`` = (dip direction,
    dip, friction, lateral limit) skips the dialog (scripts, tests)."""
    from openstereo.project import Layer
    if values is None:
        from openstereo.gui.dialogs import SlopeDialog
        dlg = SlopeDialog(item.name, window)
        dlg.setWindowTitle(f"Direct toppling — {item.name}")
        dlg.dip.setValue(70)
        slope = item.layer("slope")  # same slope as an existing kinematic analysis
        if slope is not None:
            s = slope.style
            dlg.dipdir.setValue(s.face_dipdir)
            dlg.dip.setValue(s.face_dip)
            dlg.friction.setValue(s.friction)
            dlg.lateral.setValue(s.lateral_limit)
        if not dlg.exec():
            return None
        values = (dlg.dipdir.value(), dlg.dip.value(), dlg.friction.value(), dlg.lateral.value())
    st = DirectTopplingStyle(face_dipdir=values[0], face_dip=values[1], friction=values[2], lateral_limit=values[3])
    st.params()  # validates the values
    lyr = Layer("direct_toppling", st, True)
    window.ctl.add_layer(item, lyr)
    window.show_panel("stereonet")
    return lyr


def register(api):
    from openstereo.core.datasets import PlaneSet
    api.layer_type("direct_toppling", "Direct toppling (slope)", DirectTopplingStyle, target="stereonet",
                   zbase=250, draw=draw, draw3d=draw3d)
    api.report_section(report_rows, classes=[PlaneSet])
    api.context_action("add", "Add direct toppling analysis (slope)…",
                       lambda item, layer: layer is None and item.kind == "planes", add_analysis, order=5)
    api.context_action("remove", "Remove this analysis",
                       lambda item, layer: layer is not None and layer.kind == "direct_toppling",
                       lambda w, item, layer: w.ctl.remove_layer(item, layer), order=5)
