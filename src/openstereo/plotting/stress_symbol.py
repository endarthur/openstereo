"""Horizontal stress symbol, after the symbols of Delvaux et al. (1997) and
Win-Tensor (Delvaux & Sperner 2003).

Definition used here (stated, because the published symbol is only described
graphically): with the reduced tensor normalised to sigma1 = 1, sigma3 = 0
(compression positive), let sv be the vertical normal stress and SH, Sh the
principal horizontal stresses (Lund & Townend 2007). Along each horizontal
principal direction an arrow pair is drawn, pointing inwards (black) when that
horizontal stress is more compressive than sv and outwards (white) when it is
less compressive; arrow length is proportional to |S - sv| (a minimum length
keeps a tiny difference visible). The centre dot shows which principal axis
is closest to vertical: black sigma1, grey sigma2, white sigma3.
"""
from __future__ import annotations

import numpy as np
from matplotlib.patches import Circle

__all__ = ["horizontal_stresses", "draw_stress_symbol"]


def horizontal_stresses(tensor_tension_positive: np.ndarray, values: np.ndarray):
    """(SH azimuth deg, SH, Sh, sv) with sigma1 = 1, sigma3 = 0, compression positive."""
    v = np.sort(values)  # tension positive: sigma1 most negative
    T = -(tensor_tension_positive - v[2] * np.eye(3)) / (v[2] - v[0])
    H = T[:2, :2]
    vals, vecs = np.linalg.eigh(H)  # ascending: Sh, SH (compression positive)
    h = vecs[:, 1]
    az = float(np.degrees(np.arctan2(h[0], h[1])) % 180.0)
    return az, float(vals[1]), float(vals[0]), float(T[2, 2])


def draw_stress_symbol(ax, tensor: np.ndarray, values: np.ndarray, axes: np.ndarray):
    """Draw the symbol in ``ax`` (an inset with equal aspect, limits -1..1)."""
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.set_aspect("equal")
    ax.axis("off")
    az, SH, Sh, sv = horizontal_stresses(tensor, values)
    ax.add_patch(Circle((0, 0), 0.55, fill=False, lw=1.0, color="black"))
    vertical = int(np.argmax(np.abs(axes[:, 2])))
    ax.plot([0], [0], marker="o", ms=7, mec="black", mfc=("black", "#999999", "white")[vertical])
    for a, S in ((az, SH), (az + 90.0, Sh)):
        d = S - sv
        length = 0.15 + 0.45 * min(1.0, abs(d))
        r = np.radians(a)
        ux, uy = np.sin(r), np.cos(r)
        for sgn in (1.0, -1.0):
            tip_out, tip_in = 0.6 + length, 0.6
            if d > 0:  # more compressive than vertical: inward black arrows
                xy, xytext, fc = (sgn * tip_in * ux, sgn * tip_in * uy), (sgn * tip_out * ux, sgn * tip_out * uy), "black"
            else:  # less compressive: outward white arrows
                xy, xytext, fc = (sgn * tip_out * ux, sgn * tip_out * uy), (sgn * tip_in * ux, sgn * tip_in * uy), "white"
            ax.annotate("", xy=xy, xytext=xytext,
                        arrowprops=dict(arrowstyle="simple,head_width=0.9,head_length=0.7,tail_width=0.35",
                                        fc=fc, ec="black", lw=0.8))
