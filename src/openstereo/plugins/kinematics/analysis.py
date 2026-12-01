"""Kinematic analysis of rock slopes (Markland test and its extensions):
planar sliding, wedge sliding, flexural toppling and direct toppling.
No Qt, no matplotlib.

Sliding criteria follow Wyllie & Mah (2004) *Rock Slope Engineering*, 4th
ed., and Hoek & Bray (1981):

Planar sliding (for each discontinuity with dip direction a_j, dip psi_j)
    psi_j > phi                         (steeper than the friction angle)
    daylights in the slope face, by one of two criteria (``planar_criterion``):
      "daylight" (default, as Dips and the daylight envelope drawn on the
                 net): psi_j < apparent dip of the face along a_j,
                 tan(psi_app) = tan(psi_f) * cos(a_j - a_f)
      "face_dip" (Wyllie & Mah 2004, Hoek & Bray 1981): psi_j < psi_f
    |a_j - a_f| <= lateral limit        (roughly parallel to the face)
    Within the lateral limits the two differ only for oblique planes, which
    "face_dip" may call critical with the pole outside the envelope.

Wedge sliding (for each pair of discontinuities, line of intersection
with trend a_i, plunge psi_i)
    psi_i > phi
    psi_i < apparent dip of the face along a_i:
             tan(psi_app) = tan(psi_f) * cos(a_i - a_f)
    daylights (the line points out of the face; |a_i - a_f| < 90 when psi_f <= 90)

Flexural toppling (Goodman & Bray 1976), for each plane:
    (90 - psi_j) + phi < psi_f
    |a_j - (a_f + 180)| <= lateral limit (dips into the slope)
On the net: poles beyond the slip limit (a small circle of radius
90 - (psi_f - phi) about the vertical), within the lateral limits about
the slope dip direction.

Direct toppling (Hudson & Harrison 1997, Engineering Rock Mechanics: An
Introduction to the Principles, Pergamon; as in Rocscience Dips). For a line
(lower hemisphere) with trend a and plunge p, let d = |a - (a_f + 180)|
(0-180), its angle to the direction *into* the slope.
  Intersections of every pair of planes (the axes of possible blocks):
    zone 1   d <= L  and  90 - psi_f <= p < 90 - phi
    zone 2   d <= L  and  p >= 90 - psi_f  and  p >= 90 - phi
             (inside the friction cone: steeper, the greater risk)
    zone 3   L < d <= 90  and  p >= 90 - phi   (oblique toppling of
             near-vertical intersections outside the lateral limits)
    Zones 1 + 2 are the primary critical zone; zone 3 the secondary one. The
    curved limit p >= 90 - psi_f keeps the angle between the face and the
    blocks <= 90 deg.
  Base planes (poles, same zones): planes dipping out of the slope that
  undercut the blocks. Poles in zone 1 are release planes that can also
  slide (dip between phi and psi_f); poles in zones 2 and 3 (inside the
  friction cone) are release planes only. Planes dipping into the slope are
  not counted.
  Percentages: critical intersections / all intersections tested; base
  planes / all planes.

Overhanging faces (dip psi_f between 90 and 180 deg; the face leans over
the void, the rock lies above it). "Daylights" is then the general test used
everywhere above: the line (the dip vector of a plane, or an intersection)
leaves the rock through the face when it points to the free side,
    v . n > 0,   n = (sin psi_f sin a_f, sin psi_f cos a_f, cos psi_f)
(outward normal of the face; z up), which for psi_f <= 90 is exactly
tan(psi) < tan(psi_f) cos(a - a_f). On an overhang every line within 90 deg
of a_f daylights, whatever its plunge; lines pointing away from the face
daylight only when steep enough. The sliding tests need nothing else. The
toppling tests are applied with the same formulas, which extend smoothly
(the curved limit 90 - psi_f is negative, so every plunge is inside the
slope cone): that is an extension, not a criterion from the references.

where a_f / psi_f are the dip direction / dip of the slope face, phi the
friction angle and L the lateral limit. With more plane pairs than
``max_pairs``, a random sample of pairs (seeded) is tested, for wedges and
for direct toppling.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from openstereo.core.geometry import plane_intersection
from openstereo.i18n import N_
from openstereo.core.orientation import plane_to_pole, to_lower_hemisphere, vector_to_line

__all__ = ["PLANAR_CRITERIA", "SlopeParameters", "KinematicResult", "kinematic_analysis", "angular_difference", "flexural_toppling",
           "toppling_zones", "direct_toppling", "DirectTopplingResult", "ZONE_NAMES", "daylights", "equivalent_face"]

# labels translated where shown: _(label)
PLANAR_CRITERIA = {
    "daylight": N_("daylight envelope (apparent dip of the face; Dips)"),
    "face_dip": N_("dip of the face (Wyllie & Mah 2004)"),
}

ZONE_NAMES = {1: N_("zone 1"), 2: N_("zone 2 (inside friction cone)"), 3: N_("zone 3 (oblique)")}


def angular_difference(a, b) -> np.ndarray:
    """Smallest absolute difference between azimuths (deg, 0..180)."""
    d = (np.asarray(a, float) - np.asarray(b, float)) % 360.0
    return np.minimum(d, 360.0 - d)


def daylights(trend, plunge, params: "SlopeParameters") -> np.ndarray:
    """Lines (trend, plunge in deg; plunging downwards) that leave the rock
    through the slope face: the direction points to the free side of the face
    (see the module docstring). Valid for faces dipping up to 180 deg."""
    pa, pf = np.radians(params.face_dipdir), np.radians(params.face_dip)
    t, p = np.radians(np.asarray(trend, float)), np.radians(np.asarray(plunge, float))
    n = np.array([np.sin(pf) * np.sin(pa), np.sin(pf) * np.cos(pa), np.cos(pf)])
    v = np.stack((np.cos(p) * np.sin(t), np.cos(p) * np.cos(t), -np.sin(p)), axis=-1)
    return v @ n > 0.0


def equivalent_face(params: "SlopeParameters") -> tuple[float, float]:
    """(dip direction, dip) of the plane of the face with dip <= 90: the same
    plane, described from the other side when the face overhangs."""
    if params.face_dip <= 90.0:
        return params.face_dipdir, params.face_dip
    return (params.face_dipdir + 180.0) % 360.0, 180.0 - params.face_dip


@dataclass(frozen=True)
class SlopeParameters:
    face_dipdir: float
    face_dip: float
    friction: float
    lateral_limit: float
    planar_criterion: str = "daylight"  # key of PLANAR_CRITERIA (S33)

    def __post_init__(self):
        if self.planar_criterion not in PLANAR_CRITERIA:
            raise ValueError(f"unknown planar-sliding criterion {self.planar_criterion!r}; "
                             f"choose from {list(PLANAR_CRITERIA)}")
        if not 0 < self.face_dip < 180:
            raise ValueError("slope face dip must be in (0, 180); above 90 the face overhangs")
        if not 0 <= self.friction < 90:
            raise ValueError("friction angle must be in [0, 90)")
        if not 0 < self.lateral_limit <= 90:
            raise ValueError("lateral limit must be in (0, 90]")


@dataclass(frozen=True)
class KinematicResult:
    params: SlopeParameters
    n_planes: int
    planar: np.ndarray  # bool per plane
    wedge_pairs: np.ndarray  # (k, 2) indices of critical pairs
    wedge_lines: np.ndarray  # (k, 3) critical intersection lines
    n_pairs_tested: int
    pairs_sampled: bool

    def summary(self) -> dict[str, tuple[int, int, float]]:
        n = self.n_planes
        return {
            N_("Planar sliding"): (int(self.planar.sum()), n, 100.0 * self.planar.mean()),
            N_("Wedge sliding"): (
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
    """Run the planar and wedge sliding tests.

    ``max_pairs`` limits the number of plane pairs tested for wedges; when
    the dataset has more pairs, a random sample (from ``rng``) is used and
    ``pairs_sampled`` is set.
    """
    dipdir = np.asarray(dipdir, float)
    dip = np.asarray(dip, float)
    p = params
    rel_planes = angular_difference(dipdir, p.face_dipdir)
    if p.planar_criterion == "daylight":
        # pole inside the daylight envelope drawn on the net (S33)
        day = daylights(dipdir, dip, p)
    else:
        day = dip < p.face_dip
    planar = (dip > p.friction) & day & (rel_planes <= p.lateral_limit)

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
        crit = (plunge > p.friction) & daylights(trend, plunge, p)
    else:
        lines = np.zeros((0, 3))
        crit = np.zeros(0, bool)
    return KinematicResult(
        p,
        n,
        planar,
        np.stack((i[crit], j[crit]), axis=1),
        lines[crit],
        int(ok.sum()),
        sampled,
    )


def flexural_toppling(dipdir, dip, params: SlopeParameters) -> np.ndarray:
    """Planes (dip direction / dip, deg) that can fail by flexural toppling."""
    dipdir = np.asarray(dipdir, float)
    dip = np.asarray(dip, float)
    return ((90.0 - dip) + params.friction < params.face_dip) & (
        angular_difference(dipdir, params.face_dipdir + 180.0) <= params.lateral_limit)


def toppling_zones(vectors: np.ndarray, params: SlopeParameters) -> np.ndarray:
    """Zone (0 = not critical, 1, 2, 3) of lines given as unit vectors; the
    zones of the module docstring. Upward vectors are taken as their
    lower-hemisphere equivalents (lines are axes)."""
    v = to_lower_hemisphere(np.atleast_2d(np.asarray(vectors, float)))
    trend, plunge = vector_to_line(v)
    d = angular_difference(trend, params.face_dipdir + 180.0)
    vertical = plunge >= 90.0 - 1e-9  # a vertical line has no trend: it is inside the limits
    d = np.where(vertical, 0.0, d)
    within = d <= params.lateral_limit
    into = d <= 90.0
    slope_cone = plunge >= 90.0 - params.face_dip
    friction_cone = plunge >= 90.0 - params.friction
    zone = np.zeros(len(v), int)
    zone[within & slope_cone & ~friction_cone] = 1
    zone[within & slope_cone & friction_cone] = 2
    zone[into & ~within & friction_cone] = 3
    return zone


@dataclass(frozen=True)
class DirectTopplingResult:
    params: SlopeParameters
    n_planes: int
    pole_zone: np.ndarray  # (n,) zone of each plane as a base plane
    pairs: np.ndarray  # (k, 2) plane indices of the intersections tested
    lines: np.ndarray  # (k, 3) intersection lines (lower hemisphere)
    line_zone: np.ndarray  # (k,) zone of each intersection
    sampled: bool  # True when a random sample of the pairs was tested

    def counts(self) -> dict:
        k, n = len(self.lines), self.n_planes
        out = {}
        for z in (1, 2, 3):
            ni, nb = int((self.line_zone == z).sum()), int((self.pole_zone == z).sum())
            out[z] = (ni, 100.0 * ni / max(1, k), nb, 100.0 * nb / max(1, n))
        return out


def direct_toppling(dipdir, dip, params: SlopeParameters, max_pairs: int, seed: int) -> DirectTopplingResult:
    """Direct-toppling analysis of a set of planes (dip direction / dip, deg)."""
    dipdir = np.asarray(dipdir, float)
    dip = np.asarray(dip, float)
    poles = plane_to_pole(dipdir, dip)
    n = len(poles)
    i, j = np.triu_indices(n, k=1)
    sampled = len(i) > max_pairs
    if sampled:
        pick = np.random.default_rng(seed).choice(len(i), size=max_pairs, replace=False)
        i, j = i[pick], j[pick]
    c = np.cross(poles[i], poles[j])
    norm = np.linalg.norm(c, axis=1)
    ok = norm > 1e-8  # parallel planes have no intersection
    i, j = i[ok], j[ok]
    lines = to_lower_hemisphere(c[ok] / norm[ok, None]) if ok.any() else np.zeros((0, 3))
    return DirectTopplingResult(params, n, toppling_zones(poles, params), np.stack((i, j), axis=1), lines,
                                toppling_zones(lines, params) if len(lines) else np.zeros(0, int), sampled)
