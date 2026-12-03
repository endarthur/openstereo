"""Paleostress diagnostics (matplotlib, no Qt): Mohr diagram and ANG/RUP
histograms for one paleostress-inversion layer (Angelier 1990;
Sasvári & Baharev 2014, Fig. 2)."""
from __future__ import annotations

import numpy as np
from matplotlib import patheffects
from matplotlib.patches import Arc

from ..core.paleostress import METHODS, mohr_points
from ..i18n import _
from ..project import Project

__all__ = ["PaleostressRenderer", "paleostress_targets"]


def paleostress_targets(project: Project) -> list:
    """(item, layer) for every visible paleostress or right-dihedra layer of visible datasets."""
    out = []
    for item in project.items:
        if not item.visible or item.kind != "faults":
            continue
        for lyr in item.layers:
            if lyr.kind in ("paleostress", "dihedra") and lyr.visible:
                out.append((item, lyr))
    return out


class PaleostressRenderer:
    def __init__(self, figure):
        self.fig = figure
        self.errors: list[str] = []

    def draw(self, project: Project, target):
        fig = self.fig
        fig.clear()
        fs = project.view.font_size
        self.errors = []
        self.pending_bootstrap = []
        if target is None:
            fig.text(0.5, 0.5, _("No paleostress inversion to show.\n\nRight-click a fault dataset → "
                                 "'Add paleostress inversion', or check its 'Paleostress inversion' layer."),
                     ha="center", va="center", fontsize=fs + 1, color="#555555")
            return
        item, layer = target
        st = layer.style
        if layer.kind == "dihedra":
            self._draw_dihedra(item, layer, fs)
            return
        try:
            res = item.data.paleostress(st.method, **st.inversion_kwargs())
        except ValueError as exc:
            self.errors.append(str(exc))
            fig.text(0.5, 0.5, f"{item.name}: {exc}", ha="center", va="center", fontsize=fs, color="#b2182b")
            return
        n_all = item.data.kinematics[0]
        title = f"{item.name} — {_(METHODS[st.method])} (n = {res.n_faults})"
        fig.suptitle(title, fontsize=fs + 2)
        ax = fig.add_axes([0.06, 0.40, 0.56, 0.48])
        # Vavryčuk (2014) may use the other nodal plane of some events
        self._mohr(ax, res, res.info["normals"] if "normals" in res.info else n_all[res.used], fs)
        ah = fig.add_axes([0.70, 0.62, 0.27, 0.24])
        ar = fig.add_axes([0.70, 0.27, 0.27, 0.24])
        self._hist(ah, res.ang, np.arange(0, 181, 10), _("ANG: slip vs. resolved shear (°)"), fs, "#4c72b0")
        if np.isfinite(res.rup).any():
            top = max(50.0, np.ceil(np.nanmax(res.rup) / 25.0) * 25.0)
            self._hist(ar, res.rup, np.linspace(0, top, 11), _("RUP (%) - Angelier (1990)"), fs, "#dd8452")
        else:
            ar.set_axis_off()
            ar.text(0.5, 0.5, _("RUP is defined for the\nAngelier and Mostafa methods"), ha="center",
                    va="center", fontsize=fs - 1, color="#555555", transform=ar.transAxes)
        lines = [f"σ{i + 1}: {t:05.1f}/{p:04.1f}" for i, (t, p) in enumerate(res.attitudes)]
        if np.isfinite(res.phi):
            lines.append(f"R = (σ2−σ3)/(σ1−σ3) = {res.phi:.3f}")
            lines.append(f"R′ = {res.r_prime:.2f}: {_(res.regime)} (Delvaux et al. 1997)")
        else:
            lines.append(_("Stress ratio not defined (axes only)"))
        lines.append(f"SHmax {res.shmax:05.1f}°   SHmin {(res.shmax + 90) % 180:05.1f}°")
        if np.isfinite(res.ang).any():
            lines.append(_("ANG mean {mean}°, max {max}°").format(mean=f"{np.nanmean(res.ang):.1f}",
                                                                  max=f"{np.nanmax(res.ang):.1f}"))
        if np.isfinite(res.rup).any():
            lines.append(_("RUP mean {mean} %, max {max} %").format(mean=f"{np.nanmean(res.rup):.1f}",
                                                                    max=f"{np.nanmax(res.rup):.1f}"))
        if st.method == "vavrycuk":
            lines.append(f"μ = {res.info['friction']:.2f}"
                         + (_(" (searched)") if res.info["friction_optimized"] else "") + ", "
                         + _("mean instability {value}").format(value=f"{res.info['mean_instability']:.2f}"))
            lines.append(_("other nodal plane chosen for {n} of {total}").format(
                n=len(res.info["second_plane"]), total=res.n_faults))
        if "iterations" in res.info:
            lines.append(_("Iterations: {n}").format(n=res.info["iterations"])
                         + ("" if res.info["converged"] else _(" (not converged)")))
        main_text = fig.text(0.02, 0.02, "\n".join(lines), fontsize=fs, va="bottom", ha="left", family="monospace")
        boot_text = None
        if st.bootstrap:
            try:
                b = item.data.paleostress_bootstrap(st.method, compute=False, **st.bootstrap_kwargs())
            except ValueError as exc:
                self.errors.append(_("bootstrap failed: {error}").format(error=exc))
                b = False
            if b is False:
                blines = [_("Bootstrap failed: {error}").format(error=self.errors[-1])]
            elif b is None:
                self.pending_bootstrap.append((item, layer))
                blines = [_("Bootstrap ({n} replicates): computing…").format(n=st.n_boot)]
            else:
                cones = b.cone(res.axes, st.confidence)
                blines = [_("Bootstrap: {done} of {n} replicates, seed {seed}").format(
                              done=len(b.axes), n=b.n_boot, seed=b.seed),
                          _("{conf} % of the replicate axes within:").format(conf=f"{st.confidence:g}")]
                blines += [f"  σ{i + 1}: {cones[i]:.1f}°" for i in range(3)]
                lo, hi = b.phi_interval(st.confidence)
                if np.isfinite(lo):
                    blines.append(_("R: {lo} – {hi} ({conf} % interval)").format(
                        lo=f"{lo:.2f}", hi=f"{hi:.2f}", conf=f"{st.confidence:g}"))
                if b.failed:
                    blines.append(_("{n} replicates failed: {error}").format(n=b.failed, error=b.first_error))
            boot_text = fig.text(0.52, 0.02, "\n".join(blines), fontsize=fs, va="bottom", ha="left",
                                 family="monospace")
        self._fit(ax, [ah, ar], [main_text, boot_text], fs)

    def _draw_dihedra(self, item, layer, fs):
        """Right-dihedra diagnostics, as the Win-Tensor 'Right Dihedron' page:
        counting-deviation histogram, raw and orthogonalised axes with their
        counting values, R, R', regime and SHmax."""
        from ..core.dihedra import METHODS as DMETHODS
        from ..project import GRID_DETAIL
        from .stress_symbol import draw_stress_symbol
        fig, st, d = self.fig, layer.style, item.data
        try:
            res = d.dihedra(st.method, GRID_DETAIL[st.grid], **st.analysis_kwargs())
        except ValueError as exc:
            self.errors.append(str(exc))
            fig.text(0.5, 0.5, f"{item.name}: {exc}", ha="center", va="center", fontsize=fs, color="#b2182b")
            return
        fig.suptitle(_("{name} — right dihedra: {method} (n = {n})").format(
            name=item.name, method=_(DMETHODS[st.method]), n=len(res.used)), fontsize=fs + 2)
        lines = []
        if res.axes is not None:
            cv = res.counting_values(res.axes)
            lines.append(_("       raw          orthogonal    C.V. (% P)"))
            raw = res.raw_axes
            from ..core.orientation import vector_to_line
            tr, pr = vector_to_line(raw)
            for i, (t, p) in enumerate(res.attitudes):
                rtxt = f"{tr[i]:05.1f}/{pr[i]:04.1f}" if i != 1 else "     -     "
                lines.append(f"σ{i + 1}   {rtxt}   {t:05.1f}/{p:04.1f}    {cv[i]:5.1f}")
            inf = res.info
            lines.append(_("nodes: σ1 field {n1}, σ3 field {n3}; raw σ1–σ3 angle {angle}° ({axis} kept)").format(
                n1=inf["nodes_sigma1"], n3=inf["nodes_sigma3"], angle=f"{inf['raw_angle_13']:.1f}",
                axis=inf["fixed_axis"]))
        if st.method == "delvaux":
            rp, regime, shmax = res.regime()
            lines += [_("R = C.V.(σ2)/100 = {R}  (empirical ±0.1, 0.25 < R < 0.75)").format(R=f"{res.ratio:.2f}"),
                      f"R′ = {rp:.2f}: {_(regime)} (Delvaux et al. 1997)",
                      f"SHmax {shmax:05.1f}°   SHmin {(shmax + 90) % 180:05.1f}°"]
            if len(res.rejected):
                lines.append(_("rejected (CD): rows {rows}").format(rows=", ".join(str(i + 1) for i in res.rejected)))
        elif st.method == "angelier_mechler":
            lines.append(_("Counting net only - choose 'Delvaux & Sperner' or 'Lisle'\n"
                           "in the layer's Method for axes, R and the counting deviation."))
        elif res.info.get("heterogeneous"):
            lines.append(_("σ1 or σ3 field fully eliminated: lower the field threshold."))
        text = fig.text(0.02, 0.02, "\n".join(lines), fontsize=fs, va="bottom", ha="left", family="monospace")
        cd = res.cd[np.isfinite(res.cd)]
        ah = fig.add_axes([0.08, 0.42, 0.50, 0.44])
        if len(cd):
            top = max(10.0, np.ceil(cd.max() / 5.0) * 5.0)
            bins = np.linspace(0.0, top, 21)
            used_cd = res.cd[res.used]
            rej_cd = res.cd[res.rejected] if len(res.rejected) else np.array([])
            ah.hist([used_cd, rej_cd], bins=bins, stacked=True, color=["#1f3fbf", "#ff7f0e"],
                    label=[_("used"), _("rejected")], edgecolor="white")
            mu, sd = used_cd.mean(), used_cd.std()
            ah.axvline(mu, color="black", lw=1.2, label=_("mean {value} %").format(value=f"{mu:.1f}"))
            if st.method == "delvaux" and st.reject != "none":
                k = float(st.reject)
                ah.axvline(mu + k * sd, color="#d62728", lw=1.2, ls="--", label=_("mean + {k} s.d.").format(k=f"{k:g}"))
            ah.legend(fontsize=fs - 2, frameon=False)
            ah.set_xlabel(_("counting deviation CD (%)"), fontsize=fs)
            ah.set_ylabel(_("faults"), fontsize=fs)
            ah.set_title(_("Counting deviation (Delvaux & Sperner 2003)"), fontsize=fs + 1)
            ah.tick_params(labelsize=fs - 1)
        else:
            ah.set_axis_off()
            ah.text(0.5, 0.5, _("Counting deviation is computed by the\nDelvaux & Sperner method"),
                    ha="center", va="center", fontsize=fs, color="#555555", transform=ah.transAxes)
        sym = None
        if st.method == "delvaux" and res.axes is not None:
            sym = fig.add_axes([0.68, 0.52, 0.26, 0.32])
            draw_stress_symbol(sym, res.tensor(), np.array([-1.0, -res.ratio, 0.0]), res.axes)
            sym.set_title(_("horizontal stresses"), fontsize=fs)
        self._fit(ah, [sym] if sym is not None else [], [text], fs, split=0.62)

    def _fit(self, left, right: list, texts: list, fs: float, split: float = 0.64) -> None:
        """Place the axes in the room the figure's text leaves, measured
        rather than assumed, so the page holds in any shape (a wide panel, a
        short frame of a composed figure): ``texts`` (the result blocks) at the
        bottom, the title at the top, ``left`` (with its labels and colour
        bar) beside ``right`` (stacked, with their titles and labels)."""
        fig = self.fig
        root = fig.figure if getattr(fig, "figure", None) is not None else fig
        try:
            r = root.canvas.get_renderer()
        except AttributeError:  # no canvas: keep the fixed layout
            return
        fb = fig.bbox
        W, H = fb.width, fb.height
        if W < 50 or H < 50:
            return
        line = fs * root.dpi / 72.0
        gap, edge = 0.8 * line, 0.5 * line
        texts = [t for t in texts if t is not None]
        if len(texts) == 2:  # a second block (the bootstrap) starts after the first
            x1 = texts[0].get_window_extent(r).x1 - fb.x0
            x = max(texts[1].get_position()[0] * W, x1 + 2 * line)
            texts[1].set_x(x / W)
        bottom = max((t.get_window_extent(r).y1 - fb.y0 for t in texts), default=0.0) + gap
        title = getattr(fig, "_suptitle", None)
        top = (title.get_window_extent(r).y0 - fb.y0 - 0.6 * line) if title is not None else H - edge

        def margins(ax):  # room its decorations take around its box, px: left, bottom, right, top
            ax.apply_aspect()
            tb, bb = ax.get_tightbbox(r), ax.get_window_extent(r)
            return bb.x0 - tb.x0, bb.y0 - tb.y0, tb.x1 - bb.x1, tb.y1 - bb.y1

        def place(ax, x0, y0, x1, y1):
            if x1 - x0 > 2 * line and y1 - y0 > 2 * line:
                ax.set_position([x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H])

        mid = split * W if right else W
        for _round in range(2):  # the decorations change a little with the size: measure again once
            ml, mb, mr, mt = margins(left)
            place(left, edge + ml, bottom + mb, mid - gap - mr, top - mt)
            if right:
                ms = [margins(a) for a in right]
                x0, x1 = mid + max(m[0] for m in ms), W - edge - max(m[2] for m in ms)
                h = (top - bottom - sum(m[1] + m[3] for m in ms) - gap * (len(right) - 1)) / len(right)
                y = top
                for a, m in zip(right, ms):
                    y -= m[3]
                    place(a, x0, y - h, x1, y)
                    y -= h + m[1] + gap

    def _mohr(self, ax, res, n, fs):
        ax.set_aspect("equal")
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(0, 0.6)
        ax.set_xlabel(_("normal stress σn (σ3 = 0, σ1 = 1, compression positive)"), fontsize=fs)
        ax.set_ylabel(_("shear stress |τ|"), fontsize=fs)
        ax.tick_params(labelsize=fs - 1)
        ax.set_title(_("Mohr diagram"), fontsize=fs + 1)
        if res.tensor is None:
            ax.text(0.5, 0.3, _("No stress magnitudes for this method\n(Turner PTN gives the axes only)"),
                    ha="center", va="center", fontsize=fs, color="#555555")
            return
        phi = res.phi
        for a, b in ((0.0, 1.0), (phi, 1.0), (0.0, phi)):
            ax.add_patch(Arc(((a + b) / 2, 0), b - a, b - a, theta1=0, theta2=180, color="#08306b", lw=1.4))
        # the axes' names inside the diagram, just above the axis (below it they ran into the tick labels);
        # σ2 lifted when it is near σ3 or σ1
        for x, lab, ha in ((0.0, "σ3", "left"), (phi, "σ2", "center"), (1.0, "σ1", "right")):
            ax.plot([x], [0], marker="|", color="black", ms=10, clip_on=False)
            near = lab == "σ2" and (phi < 0.12 or phi > 0.88)
            t = ax.text(x + {"left": 0.012, "center": 0.0, "right": -0.012}[ha], 0.05 if near else 0.012, lab,
                        ha=ha, va="bottom", fontsize=fs, zorder=6)
            t.set_path_effects([patheffects.withStroke(linewidth=2.5, foreground="white")])
        sn, tau = mohr_points(res, n)
        sc = ax.scatter(sn, tau, c=res.ang, cmap="plasma", vmin=0, vmax=max(30.0, float(np.nanmax(res.ang))),
                        s=28, edgecolors="black", linewidths=0.4, zorder=5)
        cax = ax.inset_axes([1.03, 0.0, 0.035, 1.0])  # follows the Mohr axes wherever the layout puts them
        cax._os_owner = ax
        cb = self.fig.colorbar(sc, cax=cax)
        cb.set_label("ANG (°)", fontsize=fs - 1)
        cb.ax.tick_params(labelsize=fs - 2)

    @staticmethod
    def _hist(ax, values, bins, title, fs, color):
        v = values[np.isfinite(values)]
        counts, edges = np.histogram(v, bins=bins)
        ax.bar(edges[:-1], 100.0 * counts / max(1, len(v)), width=np.diff(edges), align="edge",
               color=color, edgecolor="white")
        ax.set_title(title, fontsize=fs)
        ax.set_ylabel(_("% of faults"), fontsize=fs - 1)
        ax.tick_params(labelsize=fs - 1)
        ax.set_xlim(edges[0], edges[-1])
