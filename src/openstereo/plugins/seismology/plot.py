"""Focal mechanisms (matplotlib, no Qt): beach balls and the Kaverina et
al. (1996) classification diagram.

A beach ball is the lower-hemisphere equal-area projection of the radiation
pattern of P first motions: u.M.u > 0 (compression, T quadrant) is shaded.
"""
from __future__ import annotations

import numpy as np
from matplotlib.patches import Circle

from .focal import (FMC_CLASSES, dc_tensor, decomposition, fclvd, fmc_class, hudson_tk, hudson_uv,
                          kagan_clusters, kagan_matrix, kaverina_xy)
from openstereo.core.geometry import lower_great_circles
from openstereo.core.orientation import plane_to_pole
from openstereo.core.projection import EqualArea, View
from openstereo.i18n import _
from openstereo.project import Project

__all__ = ["CLASS_COLORS", "FocalRenderer", "draw_beachball", "draw_nodal_planes", "focal_targets"]

WSM_COLORS = {"NF": "#d62728", "NS": "#ff9896", "SS": "#2ca02c", "TS": "#9edae5", "TF": "#1f77b4", "U": "#7f7f7f"}
CLASS_COLORS = {"N": "#1f77b4", "N-SS": "#6baed6", "SS-N": "#74c476", "SS": "#2ca02c",
                "SS-R": "#fdae6b", "R-SS": "#fd8d3c", "R": "#d62728"}

_NR, _NT = 36, 120
_r = np.linspace(0.0, 1.0, _NR)
_t = np.linspace(0.0, 2 * np.pi, _NT)
_RR, _TT = np.meshgrid(_r, _t, indexing="ij")
_X, _Y = _RR * np.sin(_TT), _RR * np.cos(_TT)  # x East, y North on the unit disk
_U = EqualArea.inverse(_X, _Y)  # lower-hemisphere directions; disk radius 1 = primitive


def focal_targets(project: Project) -> list:
    return [it for it in project.items if getattr(it.data, "is_focal", False)]


def draw_beachball(ax, M: np.ndarray, x0: float, y0: float, radius: float, color: str,
                   edge: str = "black", lw: float = 0.6, zorder: float = 2.0):
    """Beach ball of moment tensor M (E, N, Up) centred at (x0, y0)."""
    val = np.einsum("...i,ij,...j->...", _U, M, _U)
    scale = np.abs(val).max()
    if scale > 0:
        val = val / scale
    ax.contourf(x0 + radius * _X, y0 + radius * _Y, val, levels=[0.0, 2.0], colors=[color], zorder=zorder)
    ax.add_patch(Circle((x0, y0), radius, fill=False, ec=edge, lw=lw, zorder=zorder + 0.1))


def draw_nodal_planes(ax, planes, x0: float, y0: float, radius: float, edge: str = "black", lw: float = 0.6,
                      zorder: float = 2.05):
    """Great circles of the nodal planes [(strike, dip), ...] (Aki & Richards
    strike: dip to the right) on a beach ball centred at (x0, y0)."""
    planes = np.asarray(planes, float).reshape(-1, 2)
    poles = plane_to_pole((planes[:, 0] + 90.0) % 360.0, planes[:, 1])
    X, Y = lower_great_circles(poles, View("equal-area"))
    ax.plot(x0 + radius * X, y0 + radius * Y, color=edge, lw=lw, zorder=zorder)


class FocalRenderer:
    def __init__(self, figure):
        self.fig = figure
        self.errors: list[str] = []
        self.hit_ax = None  # axes of the clickable symbols
        self.hit_xy = np.empty((0, 2))  # positions of the events drawn
        self.hit_idx = np.empty(0, int)  # their row numbers
        self.hit_radius = 0.0

    def _ring(self, ax, x, y, selected, size):
        sel = np.isin(self.hit_idx, selected)
        if sel.any():
            ax.scatter(np.asarray(x)[sel], np.asarray(y)[sel], s=size, facecolors="none", edgecolors="#ffcc00",
                       linewidths=2.2, zorder=10)

    @staticmethod
    def cluster_labels(d, threshold_deg: float) -> np.ndarray:
        cache = d.__dict__.setdefault("_kagan_cluster_cache", {})
        if threshold_deg not in cache:
            cache[threshold_deg] = kagan_clusters(kagan_matrix(*d.axes_pbt), threshold_deg)
        return cache[threshold_deg]

    def _colors(self, d, color_by, color, cluster_deg):
        if color_by == "class":
            return [CLASS_COLORS[c] for c in d.classes]
        if color_by == "wsm":
            return [WSM_COLORS[r] for r, _shmax in d.wsm]
        if color_by == "cluster":
            import matplotlib
            lab = self.cluster_labels(d, cluster_deg)
            cmap = matplotlib.colormaps["tab20"]
            # clusters beyond the 19 largest (and single events) in grey
            sizes = np.bincount(lab)
            return [cmap(c % 20) if c < 19 and sizes[c] > 1 else "#bbbbbb" for c in lab]
        return [color] * len(d)

    def draw(self, project: Project, item, *, view: str, color_by: str, color: str, tensor: str,
             columns: int, page: int, per_page: int, sort: str, cluster_deg: float = 30.0, selected=(),
             nodal_planes: bool = True):
        fig = self.fig
        fig.clear()
        self.errors = []
        self.hit_ax, self.hit_xy, self.hit_idx = None, np.empty((0, 2)), np.empty(0, int)
        self.selected = np.asarray(selected, int)
        fs = project.view.font_size
        if item is None:
            fig.text(0.5, 0.5, _("No focal mechanisms to show.\n\nFile → Import focal mechanisms (GCMT NDK)…"),
                     ha="center", va="center", fontsize=fs + 1, color="#555555")
            return 0
        d = item.data
        if view == "kaverina":
            self._kaverina(item, fs, color_by, color, cluster_deg)
            return 1
        if view == "hudson":
            self._hudson(item, fs, color_by, color, cluster_deg)
            return 1
        if view == "kagan":
            self._kagan(item, fs)
            return 1
        n = len(d)
        order = np.arange(n)
        meta = d.meta or {}
        if sort == "mw" and "mw" in meta:
            order = np.argsort(-np.asarray(meta["mw"], float), kind="stable")
        elif sort == "depth" and "depth" in meta:
            order = np.argsort(np.asarray(meta["depth"], float), kind="stable")
        pages = max(1, int(np.ceil(n / per_page)))
        page = min(max(page, 0), pages - 1)
        idx = order[page * per_page:(page + 1) * per_page]
        rows = int(np.ceil(per_page / columns))
        ax = fig.add_axes([0.01, 0.01, 0.98, 0.94])
        ax.set_xlim(0, columns)
        ax.set_ylim(-rows, 0)
        ax.set_aspect("equal")
        ax.axis("off")
        cols_all = self._colors(d, color_by, color, cluster_deg)
        use_mt = tensor == "full" and d.tensors is not None
        n_dc = 0
        centres = []
        for k, i in enumerate(idx):
            cx, cy = k % columns + 0.5, -(k // columns) - 0.45
            centres.append((cx, cy))
            if use_mt and d.has_tensor(i):
                M = d.tensors[i]
            else:
                M = dc_tensor(*d.nodal[i, 0])
                n_dc += use_mt
            col = cols_all[i]
            draw_beachball(ax, M, cx, cy, 0.33, col)
            if nodal_planes:  # a36 report: the lines of the nodal planes
                draw_nodal_planes(ax, d.nodal[i, :, :2], cx, cy, 0.33)
            lab = []
            if "time" in meta:
                lab.append(str(meta["time"][i]).split()[0])
            if "mw" in meta and np.isfinite(meta["mw"][i]):
                lab.append(f"Mw {meta['mw'][i]:.1f}")
            if "depth" in meta:
                lab.append(f"{meta['depth'][i]:.0f} km")
            s1 = d.nodal[i, 0]
            lab.append(f"{s1[0]:.0f}/{s1[1]:.0f}/{s1[2]:.0f}")
            ax.text(cx, cy - 0.38, "  ".join(lab[:2]) + ("\n" + "  ".join(lab[2:]) if len(lab) > 2 else ""),
                    ha="center", va="top", fontsize=max(5, fs - 3))
            if "region" in meta:
                ax.text(cx, cy + 0.36, str(meta["region"][i])[:22], ha="center", va="bottom",
                        fontsize=max(5, fs - 4), color="#444444")
        self.hit_ax, self.hit_xy, self.hit_idx, self.hit_radius = ax, np.array(centres).reshape(-1, 2), idx, 0.35
        if len(self.selected):
            sel = np.isin(idx, self.selected)
            for (cx, cy) in self.hit_xy[sel]:
                ax.add_patch(Circle((cx, cy), 0.37, fill=False, ec="#ffcc00", lw=3.0, zorder=10))
        what = _("moment tensor") if use_mt else _("double couple of nodal plane 1")
        if n_dc:
            what += "; " + _("{n} without tensor drawn as double couple").format(n=n_dc)
        fig.suptitle(_("{name}: events {first}-{last} of {n} ({what}; shaded = compression / T quadrants)").format(
            name=item.name, first=page * per_page + 1, last=page * per_page + len(idx), n=n, what=what), fontsize=fs)
        return pages

    def _kaverina(self, item, fs, color_by, color, cluster_deg):
        d = item.data
        fig = self.fig
        ax = fig.add_axes([0.05, 0.05, 0.62, 0.88])
        ax.set_aspect("equal")
        ax.axis("off")
        # class fields, coloured lightly by sampling the triangle with the same rule
        g = np.linspace(0.0, 1.0, 241)
        A, Bq = np.meshgrid(g, g)
        ok = A + Bq <= 1.0
        sT, sB = A[ok], Bq[ok]
        sP = np.clip(1.0 - sT - sB, 0.0, 1.0)  # sin^2 of the plunges add up to 1
        pt, pb, pp = (np.degrees(np.arcsin(np.sqrt(v))) for v in (sT, sB, sP))
        cls = np.array([fmc_class(a, b, c) for a, b, c in zip(pt, pb, pp)])
        X, Y = kaverina_xy(pt, pb, pp)
        keys = list(CLASS_COLORS)
        code = np.array([keys.index(c) for c in cls], float)
        from matplotlib.tri import Triangulation
        ax.tricontourf(Triangulation(X, Y), code, levels=np.arange(len(keys) + 1) - 0.5,
                       colors=[CLASS_COLORS[k] for k in keys], alpha=0.15, zorder=1)
        # border
        t = np.linspace(0.0, 1.0, 200)
        for a, b, c in ((t, 0 * t, 1 - t), (0 * t, t, 1 - t), (t, 1 - t, 0 * t)):
            bx, by = kaverina_xy(*(np.degrees(np.arcsin(np.sqrt(v))) for v in (a, b, c)))
            ax.plot(bx, by, color="black", lw=1.5, zorder=2)
        P, B, T = d.axes_pbt
        pl = lambda v: np.degrees(np.arcsin(np.clip(-v[:, 2], -1, 1)))  # noqa: E731
        x, y = kaverina_xy(pl(T), pl(B), pl(P))
        meta = d.meta or {}
        if "mw" in meta:
            mw = np.asarray(meta["mw"], float)
            size = np.where(np.isfinite(mw), 12.0 + 18.0 * (np.nan_to_num(mw, nan=4.0) - 4.0) ** 2, 30.0)
        else:
            size = np.full(len(d), 30.0)
        ax.scatter(x, y, s=size, c=self._colors(d, color_by, color, cluster_deg), edgecolors="black",
                   linewidths=0.5, zorder=3)
        self.hit_ax, self.hit_xy, self.hit_idx, self.hit_radius = ax, np.column_stack((x, y)), np.arange(len(d)), 0.04
        self._ring(ax, x, y, self.selected, size + 60)
        ax.text(-1.0, -0.62, _("Normal"), ha="center", fontsize=fs + 1)
        ax.text(1.0, -0.62, _("Reverse"), ha="center", fontsize=fs + 1)
        ax.text(0.0, 1.03, _("Strike-slip"), ha="center", va="bottom", fontsize=fs + 1)
        ax.set_ylim(-0.75, 1.15)
        fig.suptitle(_("{name}: Kaverina et al. (1996) diagram, classes of Álvarez-Gómez (2019)").format(
            name=item.name), fontsize=fs + 1)
        counts = {c: d.classes.count(c) for c in FMC_CLASSES}
        lines = [_("Álvarez-Gómez (2019) classes:")]
        lines += [f"{c:5s} {_(FMC_CLASSES[c]):24s} {counts[c]:4d}" for c in FMC_CLASSES]
        from .focal import WSM_REGIMES
        reg = [r for r, _shmax in d.wsm]
        lines += ["", _("World Stress Map regimes (Zoback 1992):")]
        lines += [f"{c:5s} {_(WSM_REGIMES[c]):24s} {reg.count(c):4d}" for c in WSM_REGIMES]
        if d.tensors is not None:
            fc = np.array([fclvd(np.linalg.eigvalsh(M)) for M in d.tensors if np.all(np.isfinite(M))])
            lines += ["", _("CLVD ratio fclvd (Frohlich & Davis 1999):"),
                      "  " + _("median {median} (|fclvd|), max {max}").format(
                          median=f"{np.median(np.abs(fc)):.2f}", max=f"{np.abs(fc).max():.2f}")]
        fig.text(0.70, 0.5, "\n".join(lines), family="monospace", fontsize=fs - 1, va="center")

    def _hudson(self, item, fs, color_by, color, cluster_deg):
        """Source-type plot of Hudson et al. (1989) in the skewed diamond (u, v)."""
        d = item.data
        fig = self.fig
        ax = fig.add_axes([0.05, 0.06, 0.6, 0.86])
        ax.set_aspect("equal")
        ax.axis("off")
        ax.plot([0, 4 / 3, 0, -4 / 3, 0], [1, 1 / 3, -1, -1 / 3, 1], color="black", lw=1.5)
        ax.plot([-1, 1], [0, 0], color="grey", lw=0.8)
        ax.plot([0, 0], [-1, 1], color="grey", lw=0.8)
        ax.plot([-4 / 3, 4 / 3], [-1 / 3, 1 / 3], color="grey", lw=0.8, ls="--")
        for (x, y), lab, ha, va in (((0, 1), _("+ISO (explosion)"), "center", "bottom"),
                                    ((0, -1), _("−ISO (implosion)"), "center", "top"),
                                    ((-1, 0), "+CLVD", "right", "center"), ((1, 0), "−CLVD", "left", "center"),
                                    ((0, 0), "DC", "left", "bottom")):
            ax.text(x + (0.03 if lab == "DC" else 0), y + (0.02 if lab == "DC" else 0), lab, ha=ha, va=va,
                    fontsize=fs)
        ok = [i for i in range(len(d)) if d.has_tensor(i)]
        if not ok:
            ax.text(0, -1.25, _("no moment tensors in this dataset"), ha="center", fontsize=fs, color="#b2182b")
            return
        uv = np.array([hudson_uv(*hudson_tk(np.linalg.eigvalsh(d.tensors[i]))) for i in ok])
        cols = self._colors(d, color_by, color, cluster_deg)
        ax.scatter(uv[:, 0], uv[:, 1], s=22, c=[cols[i] for i in ok], edgecolors="black", linewidths=0.4, zorder=3)
        self.hit_ax, self.hit_xy, self.hit_idx, self.hit_radius = ax, uv, np.asarray(ok, int), 0.04
        self._ring(ax, uv[:, 0], uv[:, 1], self.selected, 90)
        dec = np.array([decomposition(np.linalg.eigvalsh(d.tensors[i])) for i in ok])
        fig.suptitle(_("{name}: source-type plot (Hudson et al. 1989), {n} moment tensors").format(
            name=item.name, n=len(ok)), fontsize=fs + 1)
        to = _("to")
        lines = [_("Decomposition (median, 5-95 %):"),
                 f"  ISO   {np.median(dec[:, 0]):+.3f}  ({np.percentile(dec[:, 0], 5):+.3f} {to} "
                 f"{np.percentile(dec[:, 0], 95):+.3f})",
                 f"  CLVD  {np.median(dec[:, 1]):.2f}  ({np.percentile(dec[:, 1], 5):.2f} {to} "
                 f"{np.percentile(dec[:, 1], 95):.2f})",
                 f"  DC    {np.median(dec[:, 2]):.2f}  ({np.percentile(dec[:, 2], 5):.2f} {to} "
                 f"{np.percentile(dec[:, 2], 95):.2f})",
                 "", *_("ISO = k (Hudson et al. 1989); deviatoric part\n"
                        "split as CLVD = 2|ε|, DC = 1 − 2|ε|\n"
                        "(ε = fclvd, Frohlich & Davis 1999).\n"
                        "Catalogues that constrain the trace to zero\n"
                        "(e.g. GCMT) have ISO = 0.").split("\n")]
        fig.text(0.68, 0.5, "\n".join(lines), family="monospace", fontsize=fs - 1, va="center")

    def _kagan(self, item, fs):
        """Kagan angles between solutions of the same event from different authors."""
        d = item.data
        fig = self.fig
        meta = d.meta or {}
        if "event_id" not in meta or "author" not in meta:
            fig.text(0.5, 0.5, _("This dataset has one solution per event.\nImport an ISC file with "
                                 "'all solutions' to compare agencies."), ha="center", va="center", fontsize=fs + 1,
                     color="#555555")
            return
        D = kagan_matrix(*d.axes_pbt)
        ev = np.asarray(meta["event_id"])
        au = np.asarray(meta["author"])
        pairs = {}
        worst = []
        for e in dict.fromkeys(ev):
            idx = np.flatnonzero(ev == e)
            for a in range(len(idx)):
                for b in range(a + 1, len(idx)):
                    i, j = idx[a], idx[b]
                    key = tuple(sorted((au[i], au[j])))
                    pairs.setdefault(key, []).append(D[i, j])
                    worst.append((D[i, j], e, au[i], au[j]))
        if not worst:
            fig.text(0.5, 0.5, _("No event has more than one solution."), ha="center", va="center", fontsize=fs + 1)
            return
        allk = np.array([w[0] for w in worst])
        ax = fig.add_axes([0.07, 0.12, 0.42, 0.75])
        ax.hist(allk, bins=np.arange(0, 125, 5), color="#4c72b0", edgecolor="white")
        ax.set_xlabel(_("Kagan angle (°)"), fontsize=fs)
        ax.set_ylabel(_("pairs of solutions"), fontsize=fs)
        ax.set_title(_("Same event, different solutions ({n} pairs)").format(n=len(allk)), fontsize=fs + 1)
        ax.tick_params(labelsize=fs - 1)
        lines = [_("author pair            n  median  max")]
        for key in sorted(pairs, key=lambda k: -len(pairs[k])):
            v = np.array(pairs[key])
            lines.append(f"{key[0][:9]:9s}-{key[1][:9]:9s} {len(v):4d} {np.median(v):6.1f} {v.max():6.1f}")
        lines += ["", _("largest differences:")]
        for k_, e, a, b in sorted(worst, reverse=True)[:8]:
            lines.append(f"{e} {a}-{b}: {k_:.0f}°")
        fig.suptitle(_("{name}: Kagan (1991) angles between agencies").format(name=item.name), fontsize=fs + 1)
        fig.text(0.53, 0.5, "\n".join(lines), family="monospace", fontsize=fs - 1, va="center")
