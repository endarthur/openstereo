"""Set windows: persistent regions of the stereonet that group measurements
into sets, after the "curved set windows" of Dips (Rocscience).

A window is the region between two trends and two plunges given by opposite
corners: its sides are lines of constant trend (radial on the net) and of
constant plunge (small circles about the vertical). The trend range is the
shorter arc between the two corner trends, or the longer one (more than
180°, up to the whole ring of 360° when both trends are equal) when the
window is marked ``long_arc``. A negative plunge continues the
window past the primitive onto the opposite side of the net ("wrapped"
window): a measurement (trend, plunge) is also tested as (trend + 180,
-plunge), which is the same axis.

Several windows may share a set name: the set is their union and each
measurement counts once. Overlapping windows of different sets are resolved by
a policy:

``last``   the most recent window (later in the list) takes the measurement -
           the rule of Dips ("each data point can only belong to one set");
``first``  the earlier window keeps it;
``all``    the measurement belongs to every set whose window contains it.

Membership is recomputed from the ordered list of windows every time, so
deleting a window never leaves measurements in an inconsistent state.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .orientation import line_to_vector, normalize
from ..i18n import N_  # labels translated where shown

__all__ = ["OVERLAP", "SetWindow", "in_window", "membership", "window_outline", "vector_to_trend_plunge"]

OVERLAP = {
    "last": N_("most recent window takes the point (as Dips)"),
    "first": N_("first window keeps the point"),
    "all": N_("point belongs to every set containing it"),
}


@dataclass(frozen=True)
class SetWindow:
    name: str
    trend1: float
    plunge1: float
    trend2: float
    plunge2: float
    long_arc: bool = False

    @property
    def trend_range(self) -> tuple[float, float]:
        """(start, width) of the trend range, clockwise from start: the shorter
        arc between the corner trends, or the longer one with ``long_arc``
        (equal trends then give the whole ring, width 360)."""
        a, b = self.trend1 % 360.0, self.trend2 % 360.0
        w = (b - a) % 360.0
        short = (a, w) if w <= 180.0 else (b, 360.0 - w)
        if not self.long_arc:
            return short
        start, width = short
        return (start + width) % 360.0, 360.0 - width

    @property
    def plunge_range(self) -> tuple[float, float]:
        return min(self.plunge1, self.plunge2), max(self.plunge1, self.plunge2)

    @property
    def wrapped(self) -> bool:
        return self.plunge_range[0] < 0.0


def vector_to_trend_plunge(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Trend/plunge of vectors without folding to the lower hemisphere
    (upward vectors give negative plunges)."""
    v = normalize(np.asarray(v, float))
    t = np.degrees(np.arctan2(v[..., 0], v[..., 1])) % 360.0
    p = np.degrees(np.arcsin(np.clip(-v[..., 2], -1.0, 1.0)))
    return t, p


def _inside(t: np.ndarray, p: np.ndarray, w: SetWindow) -> np.ndarray:
    start, width = w.trend_range
    lo, hi = w.plunge_range
    eps = 1e-9
    in_t = ((t - start) % 360.0) <= width + eps
    in_p = (p >= lo - eps) & (p <= hi + eps)
    # near the vertical every trend is (almost) the same axis: a window that
    # reaches plunge 90 contains the vertical whatever its trend range
    vertical = (p >= 90.0 - eps) & (hi >= 90.0 - eps)
    return (in_t & in_p) | vertical


def in_window(v: np.ndarray, w: SetWindow) -> np.ndarray:
    """Boolean mask of axes ``v`` (n, 3) inside window ``w`` (either end of the axis)."""
    t, p = vector_to_trend_plunge(v)
    return _inside(t, p, w) | _inside((t + 180.0) % 360.0, -p, w)


def membership(v: np.ndarray, windows: list[SetWindow], policy: str) -> dict[str, np.ndarray]:
    """{set name: boolean mask over v}, sets in order of first appearance."""
    if policy not in OVERLAP:
        raise ValueError(f"unknown overlap policy {policy!r}; choose from {list(OVERLAP)}")
    n = len(v)
    names = list(dict.fromkeys(w.name for w in windows))
    masks = {name: np.zeros(n, bool) for name in names}
    if policy == "all":
        for w in windows:
            masks[w.name] |= in_window(v, w)
        return masks
    owner = np.full(n, -1)
    for w in windows:
        inside = in_window(v, w)
        k = names.index(w.name)
        if policy == "last":
            owner[inside] = k
        else:  # first
            owner[inside & (owner < 0)] = k
    for k, name in enumerate(names):
        masks[name] = owner == k
    return masks


def window_outline(w: SetWindow, step_deg: float = 1.0) -> np.ndarray:
    """Closed outline (m, 3) of the window as unit vectors (upward vectors
    where the window is wrapped past the primitive)."""
    start, width = w.trend_range
    lo, hi = w.plunge_range
    nt = max(2, int(np.ceil(width / step_deg)) + 1)
    npl = max(2, int(np.ceil((hi - lo) / step_deg)) + 1)
    ts = start + np.linspace(0.0, width, nt)
    ps = np.linspace(lo, hi, npl)
    t = np.concatenate((ts, np.full(npl, ts[-1]), ts[::-1], np.full(npl, ts[0])))
    p = np.concatenate((np.full(nt, lo), ps, np.full(nt, hi), ps[::-1]))
    return line_to_vector(t, p)
