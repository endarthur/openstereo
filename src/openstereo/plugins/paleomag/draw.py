"""Drawing of the paleomagnetic layers on the stereonet and in the 3-D view
(registry.LayerType.draw / draw3d; matplotlib only, no Qt).

Directions are vectors: on the net they use the paleomagnetic convention
(upward directions plotted by their antipode with open symbols)."""
from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D

from openstereo.core.geometry import project_direction_polylines, project_polylines, small_circle_points
from openstereo.core.orientation import vector_to_line
from openstereo.i18n import _
from openstereo.plotting.markers import UNFILLED_MARKERS, edge_for
from openstereo.plotting.view3d import TraceStyle


def draw_directions(r, item, layer, view, z, fs):
    d, st, ax = item.data, layer.style, r.ax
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
    what = _("VGPs") if d.coords == "vgp" else _("directions")
    handles = [Line2D([], [], ls="none", marker=st.marker, ms=st.size, mfc=st.color,
                      mec=edge_for(st.marker, st.color, st.edgecolor),
                      label=_("{name} ({what}, n = {n})").format(name=item.name, what=what, n=len(d)))]
    if st.open_upper and (~shown).any():
        sign = (_("negative latitude") if d.coords == "vgp" else
                _("upper hemisphere") if view.hemisphere == "lower" else _("lower hemisphere"))
        if st.marker in UNFILLED_MARKERS:
            handles.append(Line2D([], [], ls="none", marker=st.marker, ms=st.size, mec=st.color, alpha=0.45,
                                  label="   " + _("faded: {what}").format(what=sign)))
        else:
            handles.append(Line2D([], [], ls="none", marker=st.marker, ms=st.size, mfc="white", mec=st.color,
                                  label="   " + _("open: {what}").format(what=sign)))
    if st.color_by_polarity and len(d) >= 3 and d.coords != "vgp":
        handles.append(Line2D([], [], ls="none", marker=st.marker, ms=st.size, mfc=st.mode2_color,
                              mec=edge_for(st.marker, st.mode2_color, st.edgecolor), label="   " + _("mode 2 (opposite polarity)")))
    return handles

def draw_mean(r, item, layer, view, z, fs):
    d, st, ax = item.data, layer.style, r.ax
    groups = d.fisher_groups(st.confidence, st.polarity)
    if not groups:
        raise ValueError(_("Fisher statistics need at least 2 directions"))
    handles = []
    conf = f"{100 * st.confidence:g}"
    for lab, idx, f in groups:
        X, Y, shown = view.project_directions(f.mean[None, :])
        ax.plot(X, Y, ls="none", marker=st.marker, ms=st.size, mfc=st.color if shown[0] else "white",
                mec=st.color if not shown[0] else edge_for(st.marker, st.color, "black"), mew=0.8 if shown[0] else 1.4,
                zorder=z + 0.5, clip_on=False)
        if d.coords == "vgp":
            txt = (_("{name} mean pole").format(name=item.name) + ("" if lab == "all" else f" ({_(lab)})") + ": "
                   + _("lat {lat}°, lon {lon}°E").format(lat=f"{f.inc:+.1f}", lon=f"{f.dec:.1f}")
                   + f", A{conf} = {_alpha_txt(f.alpha)}, K = {f.k:.1f}, N = {f.n}")
        else:
            txt = (f"{item.name} {_(lab)}: D/I = {f.dec:05.1f}/{f.inc:+05.1f}, α{conf} = {_alpha_txt(f.alpha)}, "
                   f"k = {f.k:.1f}, N = {f.n}")
        handles.append(Line2D([], [], ls="none", marker=st.marker, ms=st.size, mfc=st.color,
                              mec=edge_for(st.marker, st.color, "black"), label=txt))
        if st.cone and 0 < f.alpha < 90:
            (xs, ys), (xm, ym) = project_direction_polylines(small_circle_points(f.mean, f.alpha), view)
            ax.plot(xs, ys, color=st.color, lw=st.cone_width, zorder=z, clip_on=False)
            ax.plot(xm, ym, color=st.color, lw=st.cone_width, ls="--", zorder=z, clip_on=False)
    return handles

def _alpha_txt(a: float) -> str:
    return f"{a:.1f}°" if a <= 90 else _("> 90° (undefined)")

def draw_ams_axes(r, item, layer, view, z, fs):
    d, st, ax = item.data, layer.style, r.ax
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

def draw_ams_mean(r, item, layer, view, z, fs):
    from .ams import ellipse_points
    d, st, ax = item.data, layer.style, r.ax
    cols = (st.k1_color, st.k2_color, st.k3_color)
    handles = []
    if st.method == "hext":
        h = d.hext
        V = h.V
        for i in range(3):
            t, p = vector_to_line(V[i])
            s1, a1, s2, a2 = h.ellipse(i)
            handles.append(Line2D([], [], ls="none", marker="s", ms=8, mfc=cols[i], mec="black",
                                  label=_("{name} mean k{i} {attitude}, 95 %: {a}° × {b}°").format(
                                      name=item.name, i=i + 1, attitude=f"{float(t):05.1f}/{float(p):04.1f}",
                                      a=f"{s1:.1f}", b=f"{s2:.1f}")))
            if st.ellipses:
                X, Y = project_polylines(ellipse_points(V[i], s1, a1, s2, a2), view, axial=True)
                ax.plot(X, Y, color=cols[i], lw=1.4, zorder=z, clip_on=False)
        handles.append(Line2D([], [], ls="none", label=f"   Hext: F {h.F:.1f} / {h.F_crit:.2f} "
                              f"({_('anisotropic') if h.anisotropic else _('isotropic')}); "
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
        handles.append(Line2D([], [], ls="none", label="   " + _("bootstrap: {n} replicates, seed {seed}").format(
            n=b.n_boot, seed=b.seed)))
    for i in range(3):
        X, Y = view.project_axes(V[i])
        ax.plot([X], [Y], ls="none", marker="s", ms=st.size, mfc=cols[i], mec="black", mew=1.0,
                zorder=z + 0.5, clip_on=False)
        if st.labels:
            r.label(X, Y, f"k{i + 1}", fs, z)
    return handles


# ------------------------------------------------------------------ 3-D view
def draw3d_directions(r, item, layer):
    d, st = item.data, layer.style
    return r.directions(d.vectors, st, _("{name} ({what}, n = {n})").format(
        name=item.name, what=_("VGPs") if d.coords == "vgp" else _("directions"), n=len(d)))


def draw3d_mean(r, item, layer):
    d, st = item.data, layer.style
    out = []
    for lab, _idx, f in d.fisher_groups(st.confidence, st.polarity):
        out += r.directions(f.mean[None, :], TraceStyle(st.color, 1.0, "-", 1.0, marker=st.marker, size=st.size),
                            _("{name} mean ({group})").format(name=item.name, group=_(lab)))
    return out


def draw3d_ams_axes(r, item, layer):
    d, st = item.data, layer.style
    V = d.principal[1]
    out = []
    for i, (show, mk, col) in enumerate(((st.show_k1, st.k1_marker, st.k1_color),
                                         (st.show_k2, st.k2_marker, st.k2_color),
                                         (st.show_k3, st.k3_marker, st.k3_color))):
        if not show:
            continue
        p = r.ends(V[:, i, :])
        r.ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=st.size ** 2, c=col, edgecolors="black", marker=mk,
                     depthshade=False, zorder=r.z("points"))
        out.append(Line2D([], [], ls="none", marker=mk, ms=st.size, mfc=col, mec="black",
                          label=f"{item.name} k{i + 1}"))
    return out


def draw3d_ams_mean(r, item, layer):
    d, st = item.data, layer.style
    V = d.hext.V if st.method == "hext" else np.array([e.mean for e in d.bootstrap(st.n_boot, st.seed,
                                                                                  0.95).ellipses])
    return r.arrows(V, [st.k1_color, st.k2_color, st.k3_color], ["k1", "k2", "k3"], lw=2.5,
                    name=_("{name} mean").format(name=item.name))
