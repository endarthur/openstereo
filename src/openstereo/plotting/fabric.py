"""Fabric shape diagrams: Vollmer (1990) PGR triangle and Woodcock (1977) plot."""
from __future__ import annotations

import numpy as np

from ..project import Project
from .markers import edge_for

from ..i18n import _

__all__ = ["FabricRenderer", "vollmer_xy"]

_SQ3 = np.sqrt(3.0)


def vollmer_xy(P, G, R):
    """Barycentric -> cartesian. Vertices: P top, G bottom-left, R bottom-right."""
    return 0.5 * P + R, _SQ3 / 2.0 * P


class FabricRenderer:
    def __init__(self, figure):
        self.fig = figure

    def draw(self, project: Project):
        fig = self.fig
        fig.clear()
        fs = project.view.font_size
        ax1 = fig.add_axes([0.03, 0.12, 0.44, 0.8])
        ax2 = fig.add_axes([0.58, 0.12, 0.38, 0.8])
        self._triangle_frame(ax1, fs)
        pts = []
        for item in project.items:
            lyr = item.layer("fabric")
            if not item.visible or lyr is None or not lyr.visible:
                continue
            e = item.data.eigen
            if e is None:
                continue
            pts.append((item, lyr.style, e))
        xmax = ymax = 2.0
        for item, st, e in pts:
            x, y = vollmer_xy(e.P, e.G, e.R)
            ax1.plot([x], [y], ls="none", marker=st.marker, ms=st.size, color=st.color, mec=edge_for(st.marker, st.color, "black"),
                     mew=0.5, label=item.name, zorder=5)
            if st.label:
                ax1.annotate(item.name, (x, y), xytext=(4, 4), textcoords="offset points", fontsize=fs - 1)
            wx, wy = e.woodcock_xy
            if np.isfinite(wx) and np.isfinite(wy):
                ax2.plot([wx], [wy], ls="none", marker=st.marker, ms=st.size, color=st.color, mec=edge_for(st.marker, st.color, "black"),
                         mew=0.5, zorder=5)
                if st.label:
                    ax2.annotate(item.name, (wx, wy), xytext=(4, 4), textcoords="offset points", fontsize=fs - 1)
                xmax = max(xmax, wx * 1.1)
                ymax = max(ymax, wy * 1.1)
        self._woodcock_frame(ax2, xmax, ymax, fs)

    @staticmethod
    def _triangle_frame(ax, fs):
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.plot([0, 1, 0.5, 0], [0, 0, _SQ3 / 2, 0], color="black", lw=1.0)
        for f in (0.2, 0.4, 0.6, 0.8):  # grid lines of constant P, G and R
            for a, b in (
                (vollmer_xy(f, 1 - f, 0), vollmer_xy(f, 0, 1 - f)),
                (vollmer_xy(0, f, 1 - f), vollmer_xy(1 - f, f, 0)),
                (vollmer_xy(0, 1 - f, f), vollmer_xy(1 - f, 0, f)),
            ):
                ax.plot([a[0], b[0]], [a[1], b[1]], color="#d9d9d9", lw=0.6, zorder=0)
        ax.text(0.5, _SQ3 / 2 + 0.03, _("P (point)"), ha="center", va="bottom", fontsize=fs)
        ax.text(-0.02, -0.03, _("G (girdle)"), ha="left", va="top", fontsize=fs)
        ax.text(1.02, -0.03, _("R (random)"), ha="right", va="top", fontsize=fs)
        ax.set_title(_("Vollmer (1990) PGR diagram"), fontsize=fs + 1)
        ax.set_xlim(-0.08, 1.08)
        ax.set_ylim(-0.1, 0.95)

    @staticmethod
    def _woodcock_frame(ax, xmax, ymax, fs):
        lim = max(xmax, ymax)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_aspect("equal")
        ax.plot([0, lim], [0, lim], color="black", lw=0.8)
        ax.text(lim * 0.92, lim * 0.97, "K = 1", fontsize=fs - 1, ha="right", va="top", rotation=45)
        for C in range(2, int(2 * lim) + 1, 2):
            ax.plot([0, C], [C, 0], color="#bdbdbd", lw=0.6, ls="--")
            if C <= lim:
                ax.text(C, 0.02 * lim, f"C={C}", fontsize=fs - 2, color="#737373", ha="center")
        ax.set_xlabel("ln(S2/S3)", fontsize=fs)
        ax.set_ylabel("ln(S1/S2)", fontsize=fs)
        ax.tick_params(labelsize=fs - 1)
        ax.text(0.04 * lim, 0.95 * lim, _("clusters\n(K > 1)"), fontsize=fs - 1, va="top")
        ax.text(0.95 * lim, 0.2 * lim, _("girdles\n(K < 1)"), fontsize=fs - 1, ha="right")
        ax.set_title(_("Woodcock (1977) diagram"), fontsize=fs + 1)
