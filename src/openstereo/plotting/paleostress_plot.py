"""Paleostress diagnostics (matplotlib, no Qt): Mohr diagram and ANG/RUP
histograms for one paleostress-inversion layer (Angelier 1990;
Sasvári & Baharev 2014, Fig. 2)."""
from __future__ import annotations

import numpy as np
from matplotlib.patches import Arc

from ..core.paleostress import METHODS, mohr_points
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
            fig.text(0.5, 0.5, "No paleostress inversion to show.\n\nRight-click a fault dataset → "
                     "'Add paleostress inversion', or check its 'Paleostress inversion' layer.",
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
        title = f"{item.name} — {METHODS[st.method]} (n = {res.n_faults})"
        fig.suptitle(title, fontsize=fs + 2)
        ax = fig.add_axes([0.06, 0.40, 0.56, 0.48])
        # Vavryčuk (2014) may use the other nodal plane of some events
        self._mohr(ax, res, res.info["normals"] if "normals" in res.info else n_all[res.used], fs)
        ah = fig.add_axes([0.70, 0.62, 0.27, 0.24])
        ar = fig.add_axes([0.70, 0.27, 0.27, 0.24])
        self._hist(ah, res.ang, np.arange(0, 181, 10), "ANG: slip vs. resolved shear (°)", fs, "#4c72b0")
        if np.isfinite(res.rup).any():
            top = max(50.0, np.ceil(np.nanmax(res.rup) / 25.0) * 25.0)
            self._hist(ar, res.rup, np.linspace(0, top, 11), "RUP (%) - Angelier (1990)", fs, "#dd8452")
        else:
            ar.set_axis_off()
            ar.text(0.5, 0.5, "RUP is defined for the\nAngelier and Mostafa methods", ha="center",
                    va="center", fontsize=fs - 1, color="#555555", transform=ar.transAxes)
        lines = [f"σ{i + 1}: {t:05.1f}/{p:04.1f}" for i, (t, p) in enumerate(res.attitudes)]
        if np.isfinite(res.phi):
            lines.append(f"R = (σ2−σ3)/(σ1−σ3) = {res.phi:.3f}")
            lines.append(f"R′ = {res.r_prime:.2f}: {res.regime} (Delvaux et al. 1997)")
        else:
            lines.append("Stress ratio not defined (axes only)")
        lines.append(f"SHmax {res.shmax:05.1f}°   SHmin {(res.shmax + 90) % 180:05.1f}°")
        if np.isfinite(res.ang).any():
            lines.append(f"ANG mean {np.nanmean(res.ang):.1f}°, max {np.nanmax(res.ang):.1f}°")
        if np.isfinite(res.rup).any():
            lines.append(f"RUP mean {np.nanmean(res.rup):.1f} %, max {np.nanmax(res.rup):.1f} %")
        if st.method == "vavrycuk":
            lines.append(f"μ = {res.info['friction']:.2f}{' (searched)' if res.info['friction_optimized'] else ''}, "
                         f"mean instability {res.info['mean_instability']:.2f}")
            lines.append(f"other nodal plane chosen for {len(res.info['second_plane'])} of {res.n_faults}")
        if "iterations" in res.info:
            lines.append(f"Iterations: {res.info['iterations']}"
                         + ("" if res.info["converged"] else " (not converged)"))
        fig.text(0.06, 0.05, "\n".join(lines), fontsize=fs, va="bottom", ha="left", family="monospace")
        if st.bootstrap:
            try:
                b = item.data.paleostress_bootstrap(st.method, compute=False, **st.bootstrap_kwargs())
            except ValueError as exc:
                self.errors.append(f"bootstrap failed: {exc}")
                b = False
            if b is False:
                blines = [f"Bootstrap failed: {self.errors[-1]}"]
            elif b is None:
                self.pending_bootstrap.append((item, layer))
                blines = [f"Bootstrap ({st.n_boot} replicates): computing…"]
            else:
                cones = b.cone(res.axes, st.confidence)
                blines = [f"Bootstrap: {len(b.axes)} of {b.n_boot} replicates, seed {b.seed}",
                          f"{st.confidence:g} % of the replicate axes within:"]
                blines += [f"  σ{i + 1}: {cones[i]:.1f}°" for i in range(3)]
                lo, hi = b.phi_interval(st.confidence)
                if np.isfinite(lo):
                    blines.append(f"R: {lo:.2f} – {hi:.2f} ({st.confidence:g} % interval)")
                if b.failed:
                    blines.append(f"{b.failed} replicates failed: {b.first_error}")
            fig.text(0.52, 0.05, "\n".join(blines), fontsize=fs, va="bottom", ha="left", family="monospace")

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
        fig.suptitle(f"{item.name} — right dihedra: {DMETHODS[st.method]} (n = {len(res.used)})", fontsize=fs + 2)
        lines = []
        if res.axes is not None:
            cv = res.counting_values(res.axes)
            lines.append("       raw          orthogonal    C.V. (% P)")
            raw = res.raw_axes
            from ..core.orientation import vector_to_line
            tr, pr = vector_to_line(raw)
            for i, (t, p) in enumerate(res.attitudes):
                rtxt = f"{tr[i]:05.1f}/{pr[i]:04.1f}" if i != 1 else "     -     "
                lines.append(f"σ{i + 1}   {rtxt}   {t:05.1f}/{p:04.1f}    {cv[i]:5.1f}")
            inf = res.info
            lines.append(f"nodes: σ1 field {inf['nodes_sigma1']}, σ3 field {inf['nodes_sigma3']}; "
                         f"raw σ1–σ3 angle {inf['raw_angle_13']:.1f}° ({inf['fixed_axis']} kept)")
        if st.method == "delvaux":
            rp, regime, shmax = res.regime()
            lines += [f"R = C.V.(σ2)/100 = {res.ratio:.2f}  (empirical ±0.1, 0.25 < R < 0.75)",
                      f"R′ = {rp:.2f}: {regime} (Delvaux et al. 1997)",
                      f"SHmax {shmax:05.1f}°   SHmin {(shmax + 90) % 180:05.1f}°"]
            if len(res.rejected):
                lines.append(f"rejected (CD): rows {', '.join(str(i + 1) for i in res.rejected)}")
        elif st.method == "angelier_mechler":
            lines.append("Counting net only - choose 'Delvaux & Sperner' or 'Lisle'\n"
                         "in the layer's Method for axes, R and the counting deviation.")
        elif res.info.get("heterogeneous"):
            lines.append("σ1 or σ3 field fully eliminated: lower the field threshold.")
        fig.text(0.06, 0.06, "\n".join(lines), fontsize=fs, va="bottom", ha="left", family="monospace")
        cd = res.cd[np.isfinite(res.cd)]
        ah = fig.add_axes([0.08, 0.42, 0.50, 0.44])
        if len(cd):
            top = max(10.0, np.ceil(cd.max() / 5.0) * 5.0)
            bins = np.linspace(0.0, top, 21)
            used_cd = res.cd[res.used]
            rej_cd = res.cd[res.rejected] if len(res.rejected) else np.array([])
            ah.hist([used_cd, rej_cd], bins=bins, stacked=True, color=["#1f3fbf", "#ff7f0e"],
                    label=["used", "rejected"], edgecolor="white")
            mu, sd = used_cd.mean(), used_cd.std()
            ah.axvline(mu, color="black", lw=1.2, label=f"mean {mu:.1f} %")
            if st.method == "delvaux" and st.reject != "none":
                k = float(st.reject)
                ah.axvline(mu + k * sd, color="#d62728", lw=1.2, ls="--", label=f"mean + {k:g} s.d.")
            ah.legend(fontsize=fs - 2, frameon=False)
            ah.set_xlabel("counting deviation CD (%)", fontsize=fs)
            ah.set_ylabel("faults", fontsize=fs)
            ah.set_title("Counting deviation (Delvaux & Sperner 2003)", fontsize=fs + 1)
            ah.tick_params(labelsize=fs - 1)
        else:
            ah.set_axis_off()
            ah.text(0.5, 0.5, "Counting deviation is computed by the\nDelvaux & Sperner method",
                    ha="center", va="center", fontsize=fs, color="#555555", transform=ah.transAxes)
        if st.method == "delvaux" and res.axes is not None:
            sym = fig.add_axes([0.68, 0.52, 0.26, 0.32])
            draw_stress_symbol(sym, res.tensor(), np.array([-1.0, -res.ratio, 0.0]), res.axes)
            sym.set_title("horizontal stresses", fontsize=fs)

    def _mohr(self, ax, res, n, fs):
        ax.set_aspect("equal")
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(0, 0.6)
        ax.set_xlabel("normal stress σn (σ3 = 0, σ1 = 1, compression positive)", fontsize=fs)
        ax.set_ylabel("shear stress |τ|", fontsize=fs)
        ax.tick_params(labelsize=fs - 1)
        ax.set_title("Mohr diagram", fontsize=fs + 1)
        if res.tensor is None:
            ax.text(0.5, 0.3, "No stress magnitudes for this method\n(Turner PTN gives the axes only)",
                    ha="center", va="center", fontsize=fs, color="#555555")
            return
        phi = res.phi
        for a, b in ((0.0, 1.0), (phi, 1.0), (0.0, phi)):
            ax.add_patch(Arc(((a + b) / 2, 0), b - a, b - a, theta1=0, theta2=180, color="#08306b", lw=1.4))
        for x, lab in ((0.0, "σ3"), (phi, "σ2"), (1.0, "σ1")):
            ax.plot([x], [0], marker="|", color="black", ms=10)
            ax.text(x, -0.035, lab, ha="center", va="top", fontsize=fs)
        sn, tau = mohr_points(res, n)
        sc = ax.scatter(sn, tau, c=res.ang, cmap="plasma", vmin=0, vmax=max(30.0, float(np.nanmax(res.ang))),
                        s=28, edgecolors="black", linewidths=0.4, zorder=5)
        cb = self.fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.02)
        cb.set_label("ANG (°)", fontsize=fs - 1)
        cb.ax.tick_params(labelsize=fs - 2)

    @staticmethod
    def _hist(ax, values, bins, title, fs, color):
        v = values[np.isfinite(values)]
        counts, edges = np.histogram(v, bins=bins)
        ax.bar(edges[:-1], 100.0 * counts / max(1, len(v)), width=np.diff(edges), align="edge",
               color=color, edgecolor="white")
        ax.set_title(title, fontsize=fs)
        ax.set_ylabel("% of faults", fontsize=fs - 1)
        ax.tick_params(labelsize=fs - 1)
        ax.set_xlim(edges[0], edges[-1])
