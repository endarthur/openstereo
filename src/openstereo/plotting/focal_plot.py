"""Focal mechanisms (matplotlib, no Qt): beach balls and the Kaverina et
al. (1996) classification diagram.

A beach ball is the lower-hemisphere equal-area projection of the radiation
pattern of P first motions: u.M.u > 0 (compression, T quadrant) is shaded.
"""
from __future__ import annotations

import numpy as np
from matplotlib.patches import Circle

from ..core.focal import FMC_CLASSES, dc_tensor, fclvd, fmc_class, kaverina_xy
from ..core.projection import EqualArea
from ..project import Project

__all__ = ["CLASS_COLORS", "FocalRenderer", "draw_beachball", "focal_targets"]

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


class FocalRenderer:
    def __init__(self, figure):
        self.fig = figure
        self.errors: list[str] = []

    def draw(self, project: Project, item, *, view: str, color_by: str, color: str, tensor: str,
             columns: int, page: int, per_page: int, sort: str):
        fig = self.fig
        fig.clear()
        self.errors = []
        fs = project.view.font_size
        if item is None:
            fig.text(0.5, 0.5, "No focal mechanisms to show.\n\nFile → Import focal mechanisms (GCMT NDK)…",
                     ha="center", va="center", fontsize=fs + 1, color="#555555")
            return 0
        d = item.data
        if view == "kaverina":
            self._kaverina(item, fs, color_by, color)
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
        classes = d.classes
        use_mt = tensor == "full" and d.tensors is not None
        n_dc = 0
        for k, i in enumerate(idx):
            cx, cy = k % columns + 0.5, -(k // columns) - 0.45
            if use_mt and d.has_tensor(i):
                M = d.tensors[i]
            else:
                M = dc_tensor(*d.nodal[i, 0])
                n_dc += use_mt
            col = CLASS_COLORS[classes[i]] if color_by == "class" else color
            draw_beachball(ax, M, cx, cy, 0.33, col)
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
        what = "moment tensor" if use_mt else "double couple of nodal plane 1"
        if n_dc:
            what += f"; {n_dc} without tensor drawn as double couple"
        fig.suptitle(f"{item.name}: events {page * per_page + 1}-{page * per_page + len(idx)} of {n} "
                     f"({what}; shaded = compression / T quadrants)", fontsize=fs)
        return pages

    def _kaverina(self, item, fs, color_by, color):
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
        cols = [CLASS_COLORS[c] for c in d.classes] if color_by == "class" else color
        ax.scatter(x, y, s=size, c=cols, edgecolors="black", linewidths=0.5, zorder=3)
        ax.text(-1.0, -0.62, "Normal", ha="center", fontsize=fs + 1)
        ax.text(1.0, -0.62, "Reverse", ha="center", fontsize=fs + 1)
        ax.text(0.0, 1.03, "Strike-slip", ha="center", va="bottom", fontsize=fs + 1)
        ax.set_ylim(-0.75, 1.15)
        fig.suptitle(f"{item.name}: Kaverina et al. (1996) diagram, classes of Álvarez-Gómez (2019)",
                     fontsize=fs + 1)
        counts = {c: d.classes.count(c) for c in FMC_CLASSES}
        lines = [f"{c:5s} {FMC_CLASSES[c]:24s} {counts[c]:4d}" for c in FMC_CLASSES]
        if d.tensors is not None:
            fc = np.array([fclvd(np.linalg.eigvalsh(M)) for M in d.tensors if np.all(np.isfinite(M))])
            lines += ["", "CLVD ratio fclvd (Frohlich & Davis 1999):", f"  median {np.median(np.abs(fc)):.2f} "
                      f"(|fclvd|), max {np.abs(fc).max():.2f}"]
        fig.text(0.70, 0.5, "\n".join(lines), family="monospace", fontsize=fs - 1, va="center")
