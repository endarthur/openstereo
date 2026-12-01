"""Drawing of the kinematic analysis on the stereonet (matplotlib, no Qt).

Planar sliding, wedge sliding and flexural toppling as in the base program
before it became a plugin; direct toppling with its zones."""
from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D

from openstereo.core.geometry import great_circle_points, lower_great_circles, project_polylines, small_circle_points
from openstereo.core.orientation import line_to_vector, plane_to_pole, vector_to_line

from openstereo.i18n import N_, _

from .analysis import equivalent_face, kinematic_analysis

SHORT = {1: N_("zone 1"), 2: N_("zone 2"), 3: N_("zone 3, oblique")}
DOWN = np.array([0.0, 0.0, -1.0])


def _radial(az: float) -> np.ndarray:
    """Line on the net from the primitive (azimuth az) to the centre."""
    p = np.radians(np.linspace(0.0, 90.0, 91))
    h = line_to_vector(az, 0.0)
    return np.cos(p)[:, None] * h[None] + np.sin(p)[:, None] * DOWN[None]


def _arc(plunge: float, az0: float, az1: float) -> np.ndarray:
    a = np.radians(np.linspace(az0, az1, max(3, int(abs(az1 - az0)) + 1)))
    p = np.radians(plunge)
    return np.column_stack((np.cos(p) * np.sin(a), np.cos(p) * np.cos(a), np.full(len(a), -np.sin(p))))


def _lines(ax, polys, view, color, ls, z, lw=0.8):
    for poly in polys:
        X, Y = project_polylines(poly[None], view, axial=False)
        ax.plot(X, Y, color=color, lw=lw, ls=ls, zorder=z)


def draw(renderer, item, layer, view, z, fs):
    ax, st, d = renderer.ax, layer.style, item.data
    p = st.params()
    h = []
    eq_dd, eq_dip = equivalent_face(p)  # same plane with dip <= 90 (the face may overhang)
    face = plane_to_pole(eq_dd, eq_dip)
    X, Y = lower_great_circles(face[None], view)
    (hh,) = ax.plot(X, Y, color=st.face_color, lw=1.8, zorder=z,
                    label=_("{name}: slope {face}, φ {phi}°, ±{limit}°").format(
                        name=item.name, face=f"{st.face_dipdir:03.0f}/{st.face_dip:02.0f}", phi=f"{st.friction:g}",
                        limit=f"{st.lateral_limit:g}"))
    h.append(hh)
    if st.show_planar or st.show_wedge:
        res = kinematic_analysis(d.dipdir, d.dip, p, st.max_pairs, np.random.default_rng(st.seed))
    if st.show_planar:
        into = st.face_dipdir + 180.0
        if st.planar_criterion == "daylight":
            # daylight envelope: poles of planes whose dip vector lies on the face
            gc = great_circle_points(face[None], 721)[0]
            gc = gc[gc[:, 2] < -1e-9]
            trend, plunge = vector_to_line(gc)
            env = line_to_vector(trend + 180.0, 90.0 - plunge)
            order = np.argsort((trend - eq_dd + 180.0) % 360.0)
            X, Y = project_polylines(env[order][None], view, axial=False)
        else:
            # Wyllie & Mah: poles of planes dipping as the face, within the lateral limits
            # (an overhanging face is steeper than every plane: no limit to draw)
            X, Y = project_polylines(_arc(90.0 - st.face_dip, into - st.lateral_limit,
                                          into + st.lateral_limit)[None], view, axial=False) \
                if st.face_dip < 90.0 else ([], [])
        ax.plot(X, Y, color=st.planar_color, lw=1.0, ls="--", zorder=z)
        X, Y = project_polylines(small_circle_points(DOWN, st.friction), view, axial=True)
        ax.plot(X, Y, color=st.planar_color, lw=0.8, ls=":", zorder=z)
        _lines(ax, [_radial(into - st.lateral_limit), _radial(into + st.lateral_limit)], view, st.planar_color, ":", z)
        crit = res.planar
        X, Y = view.project_axes(d.vectors[crit])
        (hh,) = ax.plot(X, Y, ls="none", marker="o", ms=st.size, mfc=st.planar_color, mec="black",
                        mew=0.3, zorder=z + 120, clip_on=False,
                        label="   " + _("planar sliding: {n}/{total} ({pct}%)").format(
                            n=crit.sum(), total=len(crit), pct=f"{100 * crit.mean():.1f}")
                              + (_(" [face dip, Wyllie & Mah]") if st.planar_criterion == "face_dip" else ""))
        h.append(hh)
    if st.show_wedge:
        X, Y = project_polylines(small_circle_points(DOWN, 90.0 - st.friction), view, axial=True)
        ax.plot(X, Y, color=st.wedge_color, lw=0.8, ls=":", zorder=z)
        X, Y = view.project_axes(res.wedge_lines) if len(res.wedge_lines) else ([], [])
        lab = ("   " + _("wedge sliding: {n}/{total} intersections ({pct}%)").format(
            n=len(res.wedge_pairs), total=res.n_pairs_tested,
            pct=f"{100 * len(res.wedge_pairs) / max(1, res.n_pairs_tested):.1f}")
               + (_(" [sampled]") if res.pairs_sampled else ""))
        (hh,) = ax.plot(X, Y, ls="none", marker="^", ms=st.size * 0.8, mfc=st.wedge_color, mec="none",
                        alpha=0.6, zorder=z + 0.4, clip_on=False, label=lab)
        h.append(hh)
    if st.show_toppling:
        from .analysis import flexural_toppling
        polys = [_radial(st.face_dipdir - st.lateral_limit), _radial(st.face_dipdir + st.lateral_limit)]
        if 0.0 < st.face_dip - st.friction < 90.0:  # else no slip limit on the net
            polys.append(_arc(st.face_dip - st.friction, 0.0, 360.0))  # slip limit
        _lines(ax, polys, view, st.toppling_color, "-.", z)
        crit = flexural_toppling(d.dipdir, d.dip, p)
        X, Y = view.project_axes(d.vectors[crit]) if crit.any() else ([], [])
        (hh,) = ax.plot(X, Y, ls="none", marker="s", ms=st.size, mfc=st.toppling_color, mec="black",
                        mew=0.3, zorder=z + 120, clip_on=False,
                        label="   " + _("flexural toppling: {n}/{total} ({pct}%)").format(
                            n=crit.sum(), total=len(crit), pct=f"{100 * crit.mean():.1f}"))
        h.append(hh)
    if st.show_direct:
        h += _direct(ax, st, d, view, z)
    return h


def _direct(ax, st, d, view, z) -> list:
    res = st.direct_analysis(d)
    into = st.face_dipdir + 180.0
    L = st.lateral_limit
    polys = [_radial(into - L), _radial(into + L)]
    if st.face_dip <= 90.0:  # an overhanging face has no curved limit: every plunge is inside the slope cone
        polys.append(_arc(90.0 - st.face_dip, into - L, into + L))
    if st.friction > 0:
        polys.append(_arc(90.0 - st.friction, into - 90.0, into + 90.0))
    _lines(ax, polys, view, st.limits_color, "--", z)
    colors = {1: st.zone1_color, 2: st.zone2_color, 3: st.zone3_color}
    zones = (1, 2, 3) if st.oblique else (1, 2)
    k = len(res.lines)
    handles = []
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
                                  label="   " + _("direct toppling, intersections {zone}: {n}/{total} ({pct}%)").format(
                                      zone=_(SHORT[zn]), n=int(sel.sum()), total=k,
                                      pct=f"{100 * sel.sum() / max(1, k):.1f}")
                                        + (_(" [sampled]") if res.sampled else "")))
    if st.base_planes:
        for zn in zones:
            sel = res.pole_zone == zn
            X, Y = view.project_axes(d.vectors[sel]) if sel.any() else ([], [])
            # above the poles of the dataset (points are drawn at z ~300)
            ax.plot(X, Y, ls="none", marker="D", ms=st.size, mfc=colors[zn], mec="black", mew=0.4,
                    zorder=z + 120, clip_on=False)
            kind = _("sliding") if zn == 1 else _("release only")
            handles.append(Line2D([], [], ls="none", marker="D", ms=st.size + 1, mfc=colors[zn], mec="black",
                                  label="   " + _("direct toppling, base planes {zone} ({kind}): {n}/{total} ({pct}%)").format(
                                      zone=_(SHORT[zn]), kind=kind, n=int(sel.sum()), total=res.n_planes,
                                      pct=f"{100 * sel.sum() / max(1, res.n_planes):.1f}")))
    return handles


def draw3d(renderer, item, layer):
    raise ValueError(_("the kinematic analysis is shown on the stereonet only"))
