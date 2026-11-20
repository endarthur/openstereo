"""Circular (2-D) statistics for azimuths, used by the rose diagram.

Axial data (e.g. strikes, lineament directions) are handled with the
angle-doubling method (Mardia & Jupp 2000, section 9.3; Fisher 1993).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["CircularStats", "circular_stats", "rose_histogram", "bins_in_half", "HALVES"]


@dataclass(frozen=True)
class CircularStats:
    n: int
    mean: float  # deg (0-360 for vectors, 0-180 for axial)
    mean_resultant: float  # Rbar, 0..1
    circular_std: float  # deg, sqrt(-2 ln Rbar) (halved for axial)
    axial: bool


def circular_stats(azimuths, axial: bool, weights=None) -> CircularStats:
    """Mean direction and dispersion; ``weights`` (e.g. lengths) give each
    azimuth a weight proportional to its value (weighted resultant)."""
    a = np.radians(np.asarray(azimuths, float) % 360.0)
    if a.size == 0:
        raise ValueError("no azimuths")
    w = np.ones_like(a) if weights is None else np.asarray(weights, float)
    if w.shape != a.shape or np.any(w <= 0):
        raise ValueError("weights must be positive and match the azimuths")
    w = w / w.sum()
    f = 2.0 if axial else 1.0
    C = np.sum(w * np.cos(f * a))
    S = np.sum(w * np.sin(f * a))
    Rbar = float(np.hypot(C, S))
    mean = (np.degrees(np.arctan2(S, C)) / f) % (180.0 if axial else 360.0)
    with np.errstate(divide="ignore"):
        std = float(np.degrees(np.sqrt(-2.0 * np.log(Rbar))) / f) if Rbar > 0 else float("inf")
    return CircularStats(int(a.size), float(mean), Rbar, std, axial)


HALVES = {
    "full": (0.0, 360.0),
    "upper": (270.0, 90.0),  # northern half
    "lower": (90.0, 270.0),  # southern half
    "right": (0.0, 180.0),  # eastern half
    "left": (180.0, 360.0),  # western half
}


def bins_in_half(edges, bin_width: float, half: str) -> np.ndarray:
    """Boolean mask of the bins whose centre lies in the chosen half."""
    start, end = HALVES[half]
    c = (np.asarray(edges) + bin_width / 2.0) % 360.0
    if half == "full":
        return np.ones(c.shape, bool)
    if start < end:
        return (c >= start) & (c < end)
    return (c >= start) | (c < end)


def rose_histogram(azimuths, bin_width: float, offset: float, axial: bool,
                   weights=None) -> tuple[np.ndarray, np.ndarray]:
    """Counts (or summed ``weights``, e.g. lengths) per azimuth bin over 0-360.

    For axial data each value is counted at a and a+180 so the rose is
    centrosymmetric; the counts are therefore *per direction*, and each
    measurement contributes once to each half of the rose.
    Returns (bin_left_edges_deg, values).
    """
    if bin_width <= 0 or 360.0 % bin_width > 1e-9:
        raise ValueError("bin width must divide 360")
    a = np.asarray(azimuths, float) % 360.0
    w = None if weights is None else np.asarray(weights, float)
    if axial:
        a = np.concatenate((a, (a + 180.0) % 360.0))
        w = None if w is None else np.concatenate((w, w))
    edges = np.arange(0.0, 360.0 + bin_width / 2, bin_width) + offset
    shifted = (a - offset) % 360.0 + offset
    counts, _ = np.histogram(shifted, bins=edges, weights=w)
    return edges[:-1], counts
