"""Kinematic analysis of rock slopes (Markland test and its extensions).

Criteria follow Wyllie & Mah (2004) *Rock Slope Engineering*, 4th ed.,
and Hoek & Bray (1981):

Planar sliding (for each discontinuity with dip direction a_j, dip psi_j)
    psi_j > phi                         (steeper than the friction angle)
    psi_j < psi_f                       (daylights in the slope face)
    |a_j - a_f| <= lateral limit        (roughly parallel to the face)

Wedge sliding (for each pair of discontinuities, line of intersection
with trend a_i, plunge psi_i)
    psi_i > phi
    psi_i < apparent dip of the face along a_i:
             tan(psi_app) = tan(psi_f) * cos(a_i - a_f)
    |a_i - a_f| < 90                    (intersection points out of the face)

Flexural toppling (Goodman & Bray 1976)
    (90 - psi_j) + phi < psi_f
    |a_j - (a_f + 180)| <= lateral limit (dips into the slope)

where a_f / psi_f are the dip direction / dip of the slope face and phi the
friction angle. Direct toppling is the plugin plugins/toppling.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import plane_intersection
from .orientation import plane_to_pole, vector_to_line

__all__ = ["SlopeParameters", "KinematicResult", "kinematic_analysis", "angular_difference"]


def angular_difference(a, b) -> np.ndarray:
    """Smallest absolute difference between azimuths (deg, 0..180)."""
    d = (np.asarray(a, float) - np.asarray(b, float)) % 360.0
    return np.minimum(d, 360.0 - d)


@dataclass(frozen=True)
class SlopeParameters:
    face_dipdir: float
    face_dip: float
    friction: float
    lateral_limit: float

    def __post_init__(self):
        if not 0 < self.face_dip <= 90:
            raise ValueError("slope face dip must be in (0, 90]")
        if not 0 <= self.friction < 90:
            raise ValueError("friction angle must be in [0, 90)")
        if not 0 < self.lateral_limit <= 90:
            raise ValueError("lateral limit must be in (0, 90]")


@dataclass(frozen=True)
class KinematicResult:
    params: SlopeParameters
    n_planes: int
    planar: np.ndarray  # bool per plane
    toppling: np.ndarray  # bool per plane
    wedge_pairs: np.ndarray  # (k, 2) indices of critical pairs
    wedge_lines: np.ndarray  # (k, 3) critical intersection lines
    n_pairs_tested: int
    pairs_sampled: bool

    def summary(self) -> dict[str, tuple[int, int, float]]:
        n = self.n_planes
        return {
            "Planar sliding": (int(self.planar.sum()), n, 100.0 * self.planar.mean()),
            "Flexural toppling": (int(self.toppling.sum()), n, 100.0 * self.toppling.mean()),
            "Wedge sliding": (
                len(self.wedge_pairs),
                self.n_pairs_tested,
                100.0 * len(self.wedge_pairs) / max(1, self.n_pairs_tested),
            ),
        }


def kinematic_analysis(
    dipdir: np.ndarray,
    dip: np.ndarray,
    params: SlopeParameters,
    max_pairs: int,
    rng: np.random.Generator,
) -> KinematicResult:
    """Run the planar, wedge and flexural-toppling tests.

    ``max_pairs`` limits the number of plane pairs tested for wedges; when
    the dataset has more pairs, a random sample (from ``rng``) is used and
    ``pairs_sampled`` is set.
    """
    dipdir = np.asarray(dipdir, float)
    dip = np.asarray(dip, float)
    p = params
    planar = (dip > p.friction) & (dip < p.face_dip) & (
        angular_difference(dipdir, p.face_dipdir) <= p.lateral_limit
    )
    toppling = ((90.0 - dip) + p.friction < p.face_dip) & (
        angular_difference(dipdir, p.face_dipdir + 180.0) <= p.lateral_limit
    )

    n = len(dip)
    i, j = np.triu_indices(n, k=1)
    sampled = False
    if len(i) > max_pairs:
        pick = rng.choice(len(i), size=max_pairs, replace=False)
        i, j = i[pick], j[pick]
        sampled = True
    poles = plane_to_pole(dipdir, dip)
    c = np.cross(poles[i], poles[j])
    ok = np.linalg.norm(c, axis=1) > 1e-8  # parallel planes do not form wedges
    i, j = i[ok], j[ok]
    if len(i):
        lines = plane_intersection(poles[i], poles[j])
        trend, plunge = vector_to_line(lines)
        rel = angular_difference(trend, p.face_dipdir)
        app = np.degrees(np.arctan(np.tan(np.radians(p.face_dip)) * np.cos(np.radians(rel))))
        crit = (plunge > p.friction) & (rel < 90.0) & (plunge < app)
    else:
        lines = np.zeros((0, 3))
        crit = np.zeros(0, bool)
    return KinematicResult(
        p,
        n,
        planar,
        toppling,
        np.stack((i[crit], j[crit]), axis=1),
        lines[crit],
        int(ok.sum()),
        sampled,
    )
