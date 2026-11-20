"""Beta diagram: the intersections of every pair of planes of a dataset.

A small, complete OpenStereo plugin, used as the example of docs/PLUGINS.md
(and by the tests). To use it, copy this file to your plugin folder
(Help > Plugins > Open my plugin folder) and restart OpenStereo: datasets of
planes get a hidden "Beta diagram" layer, drawn on the stereonet and in the
3-D view, and the Statistics tab reports the beta axis.

The beta axis is the principal eigenvector (V1) of the intersection lines;
for cylindrical folds it estimates the fold axis (as the pole of the
best-fit girdle of the poles, V3 of the poles, does in a pi diagram).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from openstereo.core.orientation import normalize, to_lower_hemisphere, vector_to_line
from openstereo.core.stats import eigen_stats
from openstereo.project import MARKERS, opt

NAME = "Beta diagram"
VERSION = "1.0"
API_VERSION = 1
DESCRIPTION = "Intersections of all pairs of planes (beta diagram) and their principal axis."


# ---------------------------------------------------------------- science (no Qt, no matplotlib)
def intersections(poles: np.ndarray, max_pairs: int, seed: int) -> np.ndarray:
    """Unit intersection lines (lower hemisphere) of pairs of planes given by
    their poles; pairs of (nearly) parallel planes are skipped. With more than
    ``max_pairs`` pairs, a random sample of pairs (seeded) is used."""
    n = len(poles)
    i, j = np.triu_indices(n, k=1)
    if len(i) > max_pairs:
        pick = np.random.default_rng(seed).choice(len(i), size=max_pairs, replace=False)
        i, j = i[pick], j[pick]
    c = np.cross(poles[i], poles[j])
    norm = np.linalg.norm(c, axis=1)
    keep = norm > np.sin(np.radians(1.0))  # planes less than 1 degree apart give no defined line
    return to_lower_hemisphere(normalize(c[keep]))


# ---------------------------------------------------------------- style (fields generate the Properties panel)
@dataclass
class BetaStyle:
    DATASET_COLOR: ClassVar[tuple] = ()  # keeps its own colour when the dataset colour changes
    marker: str = opt(".", "Marker", "choice", choices=MARKERS)
    size: float = opt(3.0, "Size", "float", min=0.5, max=20.0, step=0.5)
    color: str = opt("#7a0177", "Colour", "color")
    max_pairs: int = opt(20000, "Max. plane pairs", "int", min=10, max=2_000_000)
    seed: int = opt(0, "Random seed (pair sampling)", "int", min=0, max=2**31 - 1)
    axis: bool = opt(True, "Beta axis (V1 of the intersections)", "bool")


def _lines(item, layer):
    st = layer.style
    return intersections(item.data.vectors, st.max_pairs, st.seed)


# ---------------------------------------------------------------- drawing
def draw(renderer, item, layer, view, z, fs):
    """Stereonet: returns legend handles."""
    from matplotlib.lines import Line2D
    st = layer.style
    v = _lines(item, layer)
    if len(v) == 0:
        raise ValueError("no intersections (fewer than two non-parallel planes)")
    X, Y = view.project_axes(v)
    renderer.ax.plot(X, Y, ls="none", marker=st.marker, ms=st.size, color=st.color, zorder=z, clip_on=False)
    handles = [Line2D([], [], ls="none", marker=st.marker, ms=max(st.size, 5), color=st.color,
                      label=f"{item.name} beta intersections (n = {len(v)})")]
    if st.axis and len(v) >= 3:
        b = eigen_stats(v).eigenvectors[0]
        t, p = vector_to_line(b)
        X, Y = view.project_axes(b)
        renderer.ax.plot([X], [Y], ls="none", marker="D", ms=9, mfc=st.color, mec="black", zorder=z + 0.5,
                         clip_on=False)
        renderer.label(X, Y, "β", fs, z)
        handles.append(Line2D([], [], ls="none", marker="D", ms=8, mfc=st.color, mec="black",
                              label=f"   beta axis {float(t):05.1f}/{float(p):04.1f}"))
    return handles


def draw3d(renderer, item, layer):
    return renderer.points(_lines(item, layer), _PointLike(layer.style), f"{item.name} beta intersections")


class _PointLike:
    """The fields renderer.points() reads."""

    def __init__(self, st):
        self.marker, self.size, self.color = st.marker, st.size, st.color
        self.edgecolor, self.edgewidth, self.alpha = st.color, 0.0, 1.0


# ---------------------------------------------------------------- report
def report_rows(item) -> list:
    layer = item.layer("beta")
    if layer is None or not layer.visible:
        return []
    v = _lines(item, layer)
    rows = [("Beta diagram", f"{len(v)} intersections of {len(item.data)} planes")]
    if len(v) >= 3:
        e = eigen_stats(v)
        t, p = vector_to_line(e.eigenvectors[0])
        rows.append(("  Beta axis (V1)", f"{float(t):05.1f}/{float(p):04.1f}, "
                                         f"S1 = {e.eigenvalues[0]:.3f}"))
    return rows


# ---------------------------------------------------------------- registration
def register(api):
    from openstereo.core.datasets import PlaneSet
    api.layer_type("beta", "Beta diagram", BetaStyle, target="stereonet", zbase=320, draw=draw, draw3d=draw3d)
    api.add_default_layer("planes", "beta", visible=False)
    api.report_section(report_rows, classes=[PlaneSet])
