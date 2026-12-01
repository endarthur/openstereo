"""Paleomagnetism tab: fold test, reversal test and AMS shape diagrams (no Qt)."""
from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

from openstereo.core.geometry import project_direction_polylines, small_circle_points
from .paleomag import tilt_correct
from openstereo.core.projection import View
from openstereo.i18n import _
from openstereo.plotting.stereonet import CARDINAL_LABELS
from openstereo.project import Project
from openstereo.plotting.markers import edge_for

__all__ = ["paleomag_targets", "PaleomagRenderer"]

PM_KINDS = ("pm_fold", "pm_reversal", "ams_shape")


def paleomag_targets(project: Project) -> list:
    """(item, layer) for the fold tests, reversal tests and AMS shape
    diagrams of visible datasets (layer visibility only controls the report)."""
    return [(it, lyr) for it in project.items if it.visible for lyr in it.layers if lyr.kind in PM_KINDS]


def _net(ax, title: str, fs: float):
    ax.set_aspect("equal")
    ax.set_xlim(-1.12, 1.12)
    ax.set_ylim(-1.18, 1.12)
    ax.set_axis_off()
    ax.add_patch(Circle((0, 0), 1.0, fill=False, lw=1.0, ec="black"))
    ax.plot([-0.03, 0.03], [0, 0], color="black", lw=0.7)
    ax.plot([0, 0], [-0.03, 0.03], color="black", lw=0.7)
    ax.text(0, 1.03, _(CARDINAL_LABELS["N"]), ha="center", va="bottom", fontsize=fs, fontweight="bold")
    ax.set_title(title, fontsize=fs)


def _plot_dirs(ax, view: View, v, color, size=4.0, marker="o"):
    X, Y, shown = view.project_directions(v)
    ax.plot(X[shown], Y[shown], ls="none", marker=marker, ms=size, mfc=color, mec="black", mew=0.4)
    ax.plot(X[~shown], Y[~shown], ls="none", marker=marker, ms=size, mfc="white", mec=color, mew=0.9)


def _plot_mean(ax, view: View, f, color, size=11.0):
    X, Y, shown = view.project_directions(f.mean[None, :])
    ax.plot(X, Y, ls="none", marker="*", ms=size, mfc=color if shown[0] else "white", mec="black" if shown[0] else color,
            mew=0.8 if shown[0] else 1.3, zorder=5)
    if 0 < f.alpha < 90:
        (xs, ys), (xm, ym) = project_direction_polylines(small_circle_points(f.mean, f.alpha), view)
        ax.plot(xs, ys, color=color, lw=1.2, zorder=5)
        ax.plot(xm, ym, color=color, lw=1.2, ls="--", zorder=5)


class PaleomagRenderer:
    def __init__(self, figure):
        self.fig = figure

    def draw(self, project: Project, target):
        fig = self.fig
        fig.clear()
        fs = project.view.font_size
        if target is None:
            fig.text(0.5, 0.5, _("No paleomagnetic analysis.\nImport directions (dec/inc, MagIC sites) or "
                                 "anisotropy tensors (MagIC specimens, .s files);\nthe fold test, reversal test and "
                                 "AMS shape diagrams of each dataset are listed above."), ha="center", va="center", fontsize=fs + 1)
            return
        item, layer = target
        try:
            {"pm_fold": self._fold, "pm_reversal": self._reversal, "ams_shape": self._shape}[layer.kind](
                item, layer, fs, View(project.view.projection, "lower"))
        except ValueError as exc:
            fig.clear()
            fig.text(0.5, 0.5, f"{item.name} / {_(layer.label)}:\n{exc}", ha="center", va="center", fontsize=fs + 1,
                     color="#b2182b", wrap=True)

    # ------------------------------------------------------------------ fold test
    def _fold(self, item, layer, fs, view):
        d, st = item.data, layer.style
        r = d.fold_test(**st.test_kwargs())
        fig = self.fig
        a1 = fig.add_axes([0.01, 0.52, 0.25, 0.44])
        a2 = fig.add_axes([0.01, 0.04, 0.25, 0.44])
        _net(a1, _("Geographic"), fs)
        _net(a2, _("Tilt-corrected (100 %)"), fs)
        _plot_dirs(a1, view, d.vectors, "#1f4e79")
        _plot_dirs(a2, view, tilt_correct(d.vectors, d.bed_dipdir, d.bed_dip), "#1f4e79")
        ax = fig.add_axes([0.34, 0.16, 0.58, 0.74])
        for c in r.tau1_examples:
            ax.plot(r.percents, c, color="#d62728", ls="--", lw=0.6, alpha=0.7)
        ax.plot(r.percents, r.tau1_data, color="black", lw=1.8)
        ax.set_xlabel(_("% untilting"), fontsize=fs)
        ax.set_ylabel(_("τ1 (largest eigenvalue)"), fontsize=fs)
        ax.tick_params(labelsize=fs - 1)
        ax2 = ax.twinx()
        cdf = np.arange(r.n_boot) / r.n_boot
        ax2.plot(r.maxima, cdf, color="#2ca02c", lw=1.6)
        ax2.set_ylim(0, 1)
        ax2.set_ylabel(_("cumulative distribution of the maxima"), fontsize=fs, color="#2ca02c")
        ax2.tick_params(labelsize=fs - 1, colors="#2ca02c")
        for x in (r.lower, r.upper):
            ax.axvline(x, color="#1f77b4", ls="--", lw=1.0)
        ax.axvline(0, color="#999999", lw=0.6)
        ax.axvline(100, color="#999999", lw=0.6)
        conf = f"{100 * r.confidence:g}"
        ax.set_title(_("{name}: bootstrap fold test (Tauxe & Watson 1994)\n"
                       "maximum τ1 at {lo}–{hi} % untilting ({conf} %), data {best} %; "
                       "{n} pseudo-samples, seed {seed}").format(
            name=item.name, lo=f"{r.lower:g}", hi=f"{r.upper:g}", conf=conf, best=f"{r.best:g}", n=r.n_boot,
            seed=r.seed), fontsize=fs)
        lines = [_("Result: {verdict}").format(verdict=r._verdict())]
        if r.at_range_edge:
            lines.append("    " + _("a bound reaches the end of the {lo}–{hi} % range: "
                                    "widen the untilting range in Properties").format(
                lo=f"{r.percents[0]:g}", hi=f"{r.percents[-1]:g}"))
        if st.mcelhinny:
            m = d.fold_test_mcelhinny()
            lines.append(_("McElhinny (1964): k geographic {kg}, k tilt-corrected {kt}, "
                           "ratio {ratio} (F95 {f95}, F99 {f99})").format(
                kg=f"{m.k_geo:.1f}", kt=f"{m.k_tilt:.1f}", ratio=f"{m.ratio:.2f}", f95=f"{m.f95:.2f}",
                f99=f"{m.f99:.2f}"))
            lines.append(f"    {m.verdict}")
        fig.text(0.34, 0.01, "\n".join(lines), fontsize=fs - 1, va="bottom", wrap=True)
        ax.legend(handles=[Line2D([], [], color="black", lw=1.8, label=_("data")),
                           Line2D([], [], color="#d62728", ls="--", lw=0.8, label=_("pseudo-samples")),
                           Line2D([], [], color="#2ca02c", lw=1.6, label=_("CDF of the maxima")),
                           Line2D([], [], color="#1f77b4", ls="--", lw=1.0,
                                  label=_("{conf} % bounds").format(conf=conf))],
                  fontsize=fs - 1, loc="lower left", frameon=False)

    # ------------------------------------------------------------------ reversal test
    def _reversal(self, item, layer, fs, view):
        d, st = item.data, layer.style
        r = d.reversal_test(**st.test_kwargs())
        fig = self.fig
        a = fig.add_axes([0.01, 0.16, 0.36, 0.78])
        _net(a, _("Mode 1 and mode 2 (inverted)"), fs)
        v = d.vectors
        _plot_dirs(a, view, v[r.mode1], st.color1)
        _plot_dirs(a, view, -v[r.mode2], st.color2)
        _plot_mean(a, view, r.fisher1, st.color1)
        _plot_mean(a, view, r.fisher2_flipped, st.color2)
        f1, f2 = r.fisher1, r.fisher2_flipped
        conf = f"{100 * st.confidence:g}"
        lines = [_("Mode 1") + f": D/I {f1.dec:.1f}/{f1.inc:.1f}, α{conf} {f1.alpha:.1f}°, k {f1.k:.1f}, N {f1.n}",
                 _("Mode 2 inverted") + f": D/I {f2.dec:.1f}/{f2.inc:.1f}, α{conf} {f2.alpha:.1f}°, k {f2.k:.1f}, "
                 f"N {f2.n}"]
        if r.watson is not None:
            w = r.watson
            res = (_("positive, class {cls}").format(cls=w.classification) if w.passed
                   else _("negative (means differ at 95 %)"))
            lines += [_("Watson V_w = {V}, critical {Vc} ({n} simulations, seed {seed})").format(
                          V=f"{w.V:.2f}", Vc=f"{w.V_crit:.2f}", n=w.n_sim, seed=w.seed),
                      _("angle between means {a}°, critical angle {ac}° - {result}").format(
                          a=f"{w.angle:.1f}", ac=f"{w.critical_angle:.1f}", result=res),
                      _("(McFadden & McElhinny 1990 classes: A ≤ 5°, B ≤ 10°, C ≤ 20°)")]
        if r.bootstrap is not None:
            b = r.bootstrap
            axs = [fig.add_axes([0.44 + 0.185 * i, 0.42, 0.16, 0.48]) for i in range(3)]
            for i, (ax, lab) in enumerate(zip(axs, (_("x (north)"), _("y (east)"), _("z (down)")))):
                cdf = np.arange(b.n_boot) / b.n_boot
                ax.plot(np.sort(b.boot1[:, i]), cdf, color=st.color1, lw=1.4)
                ax.plot(np.sort(b.boot2[:, i]), cdf, color=st.color2, lw=1.4)
                for bnd, c in ((b.bounds1[i], st.color1), (b.bounds2[i], st.color2)):
                    ax.axvline(bnd[0], color=c, ls="--", lw=0.8)
                    ax.axvline(bnd[1], color=c, ls="--", lw=0.8)
                ax.set_xlabel(lab, fontsize=fs - 1)
                ax.tick_params(labelsize=fs - 2)
                ax.set_title(_("overlap") if b.overlap[i] else _("distinct"), fontsize=fs - 1,
                             color="black" if b.overlap[i] else "#b2182b")
            axs[0].set_ylabel(_("cumulative fraction"), fontsize=fs - 1)
            lines.append((_("Bootstrap (Tauxe 2010): positive - 95 % intervals of the mean components overlap in "
                            "x, y and z ({n} replicates)") if b.passed else
                          _("Bootstrap (Tauxe 2010): negative - 95 % intervals of the mean components do not "
                            "overlap in every component ({n} replicates)")).format(n=b.n_boot))
        fig.text(0.44, 0.03 if r.bootstrap is not None else 0.5, "\n".join(lines), fontsize=fs - 1, va="bottom")
        fig.text(0.01, 0.97, _("{name}: reversal test").format(name=item.name), fontsize=fs + 1, va="top")

    # ------------------------------------------------------------------ AMS shape
    def _shape(self, item, layer, fs, view):
        d, st = item.data, layer.style
        sp = d.shape
        fig = self.fig
        panels = ["pj_t", "flinn"] if st.diagram == "both" else [st.diagram]
        mean_sp = None
        if st.mean and len(d) >= 2:
            from .ams import shape_parameters
            mean_sp = shape_parameters(d.hext.tau[None, :])
        w = 0.86 / len(panels)
        for j, kind in enumerate(panels):
            ax = fig.add_axes([0.08 + j * (w + 0.04), 0.12, w - 0.04, 0.78])
            ax.tick_params(labelsize=fs - 1)
            if kind == "pj_t":
                ax.plot(sp.Pj, sp.T, ls="none", marker=st.marker, ms=st.size, mfc=st.color, mec=edge_for(st.marker, st.color, "black"), mew=0.4)
                if mean_sp is not None:
                    ax.plot(mean_sp.Pj, mean_sp.T, ls="none", marker="*", ms=14, mfc="#d62728", mec="black",
                            label=_("mean tensor"))
                ax.axhline(0, color="#999999", lw=0.7)
                ax.set_ylim(-1.0, 1.0)
                ax.set_xlim(1.0, max(1.02, float(np.nanmax(sp.Pj)) * 1.02))
                ax.set_xlabel(_("Pj (corrected anisotropy degree)"), fontsize=fs)
                ax.set_ylabel(_("T (shape)"), fontsize=fs)
                ax.text(0.99, 0.97, _("oblate"), transform=ax.transAxes, ha="right", va="top", fontsize=fs - 1,
                        color="#555555")
                ax.text(0.99, 0.03, _("prolate"), transform=ax.transAxes, ha="right", va="bottom", fontsize=fs - 1,
                        color="#555555")
                ax.set_title("Jelinek (1981)", fontsize=fs)
            else:
                ax.plot(sp.F, sp.L, ls="none", marker=st.marker, ms=st.size, mfc=st.color, mec=edge_for(st.marker, st.color, "black"), mew=0.4)
                if mean_sp is not None:
                    ax.plot(mean_sp.F, mean_sp.L, ls="none", marker="*", ms=14, mfc="#d62728", mec="black",
                            label=_("mean tensor"))
                top = max(1.02, float(np.nanmax(np.r_[sp.F, sp.L])) * 1.02)
                ax.plot([1, top], [1, top], color="#999999", lw=0.7)
                ax.set_xlim(1.0, top)
                ax.set_ylim(1.0, top)
                ax.set_aspect("equal", adjustable="box")
                ax.set_xlabel(_("F = k2/k3 (foliation)"), fontsize=fs)
                ax.set_ylabel(_("L = k1/k2 (lineation)"), fontsize=fs)
                ax.set_title(_("Flinn diagram"), fontsize=fs)
            if mean_sp is not None:
                ax.legend(fontsize=fs - 1, frameon=True, framealpha=0.85, edgecolor="none", loc="best")
        fig.text(0.01, 0.97, _("{name}: {type} shape, n = {n}").format(name=item.name, type=d.aniso_type, n=len(d)), fontsize=fs + 1, va="top")
