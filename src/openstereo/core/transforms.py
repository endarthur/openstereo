"""Operations that create new datasets: rigid rotation, merging and
intersections.

Rotation is used e.g. to restore bedding to horizontal (tilt correction) or
to undo a fold limb rotation. Rotations follow the right-hand rule about the
given axis (looking down the axis, positive angles are clockwise).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .datasets import AzimuthSet, FaultSet, LineSet, PlaneSet, SmallCircleSet
from .orientation import line_to_vector, normalize, pole_to_plane, to_lower_hemisphere, vector_to_line
from .projection import rotation_matrix
from ..i18n import N_  # labels translated where shown

__all__ = ["rotate_dataset", "merge_datasets", "intersections", "IntersectionResult"]


def rotate_dataset(data, axis_trend: float, axis_plunge: float, angle_deg: float):
    R = rotation_matrix(line_to_vector(axis_trend, axis_plunge), np.radians(angle_deg))
    if data.kind == "planes":
        dd, d = pole_to_plane(data.vectors @ R.T)
        return PlaneSet(dd, d)
    if data.kind == "lines":
        t, p = vector_to_line(data.vectors @ R.T)
        return LineSet(t, p)
    if data.kind == "small_circles":
        t, p = vector_to_line(data.vectors @ R.T)
        return SmallCircleSet(t, p, data.alpha)
    if data.kind == "faults":
        n, s, known, _ = data.kinematics
        n2 = normalize(n @ R.T)
        s2 = normalize(s @ R.T)
        dd, d = pole_to_plane(-n2)
        t, p = vector_to_line(s2)
        # Re-express the (rotated) hanging-wall slip vector with a sense code
        # that reproduces it exactly: N/I by its vertical component, D/S for
        # horizontal slip. The hanging wall is the block above the rotated plane.
        up = np.where(n2[:, 2] < 0, -1.0, 1.0)  # rotated normal may point down
        s_hw = s2 * up[:, None]
        sense = []
        strike = line_to_vector(dd - 90.0, 0.0)
        for i in range(len(s2)):
            if not known[i]:
                sense.append("U")
            elif s_hw[i, 2] < -1e-9:
                sense.append("N")
            elif s_hw[i, 2] > 1e-9:
                sense.append("I")
            else:
                sense.append("D" if np.dot(s_hw[i], strike[i]) < 0 else "S")
        return FaultSet(dd, d, t, p, sense)
    raise ValueError(f"cannot rotate {data.kind} data")


def merge_datasets(datasets: list):
    kinds = {d.kind for d in datasets}
    if len(kinds) != 1:
        raise ValueError("only datasets of the same type can be merged")
    kind = kinds.pop()
    cat = np.concatenate
    if kind == "planes":
        return PlaneSet(cat([d.dipdir for d in datasets]), cat([d.dip for d in datasets]))
    if kind == "lines":
        return LineSet(cat([d.trend for d in datasets]), cat([d.plunge for d in datasets]))
    if kind == "azimuths":
        with_len = [d.has_length for d in datasets]
        if any(with_len) and not all(with_len):
            raise ValueError("cannot merge azimuth datasets with and without lengths")
        return AzimuthSet(cat([d.azimuth for d in datasets]),
                          cat([d.length for d in datasets]) if all(with_len) else None)
    if kind == "small_circles":
        return SmallCircleSet(cat([d.trend for d in datasets]), cat([d.plunge for d in datasets]),
                              cat([d.alpha for d in datasets]))
    if kind == "faults":
        return FaultSet(cat([d.dipdir for d in datasets]), cat([d.dip for d in datasets]),
                        cat([d.trend for d in datasets]), cat([d.plunge for d in datasets]),
                        sum((list(d.sense) for d in datasets), []))
    from .. import registry as R
    t = R.dataset_type(datasets[0])
    if t.merge is not None and all(R.dataset_type(d) is t for d in datasets):  # dataset type of a plugin
        return t.merge(datasets)
    raise ValueError(f"{kind} datasets cannot be merged")


DECLINATION_CONVENTIONS = {
    "east": N_("east declination positive (IGRF / NOAA convention)"),
    "west": N_("west declination positive (Diederichs 1990, DIPS)"),
}


def declination_to_east(declination_deg: float, convention: str) -> float:
    """Declination as the angle from true north to magnetic north, east positive."""
    if convention == "east":
        return float(declination_deg)
    if convention == "west":
        return -float(declination_deg)
    raise ValueError(f"unknown declination convention {convention!r}; choose from {list(DECLINATION_CONVENTIONS)}")


def correct_declination(data, declination_east_deg: float):
    """New dataset with magnetic azimuths converted to true azimuths:
    true = magnetic + declination (east positive). Dips, plunges, fault
    senses, small-circle angles and lengths are unchanged."""
    dlt = float(declination_east_deg)
    if data.kind == "planes":
        return PlaneSet((data.dipdir + dlt) % 360.0, data.dip)
    if data.kind == "lines":
        return LineSet((data.trend + dlt) % 360.0, data.plunge)
    if data.kind == "small_circles":
        return SmallCircleSet((data.trend + dlt) % 360.0, data.plunge, data.alpha)
    if data.kind == "azimuths":
        return AzimuthSet((data.azimuth + dlt) % 360.0, data.length)
    if data.kind == "faults":
        return FaultSet((data.dipdir + dlt) % 360.0, data.dip, (data.trend + dlt) % 360.0, data.plunge,
                        tuple(data.sense))
    from .. import registry as R
    t = R.dataset_type(data)
    if t.correct_declination is not None:  # dataset type of a plugin
        return t.correct_declination(data, dlt)
    raise ValueError(f"cannot correct {data.kind} data")


# ------------------------------------------------------------------ intersections
INTERSECTION_GEOMETRY = {"planes": "planes", "faults": "planes", "lines": "lines"}


def _intersection_axes(data) -> tuple[str, np.ndarray]:
    """(geometry, axes): plane normals (fault planes for faults) or line vectors."""
    geom = INTERSECTION_GEOMETRY.get(data.kind)
    if geom is None:
        raise ValueError(f"intersections need planes, faults or lines, not {data.kind}")
    return geom, (data.planes.vectors if data.kind == "faults" else data.vectors)


@dataclass(frozen=True)
class IntersectionResult:
    data: object            # LineSet (planes x planes) or PlaneSet (lines x lines)
    pairs: np.ndarray       # (n, 2) rows of the input dataset(s) of each intersection
    n_pairs: int            # pairs examined
    n_skipped: int          # pairs left out because they were (nearly) parallel


def intersections(a, b=None, *, min_angle: float, max_pairs: int) -> IntersectionResult:
    """Intersections of every pair of planes (-> lines) or of lines (-> the
    plane that contains both).

    With ``b`` None all pairs i < j of ``a`` are used; otherwise every row of
    ``a`` with every row of ``b`` (``pairs[:, 0]`` indexes ``a`` and
    ``pairs[:, 1]`` indexes ``b``). Faults count as their planes. Pairs whose
    angle (between planes, or between lines) is below ``min_angle`` degrees
    are skipped, since their intersection is undefined or unstable. Raises if
    more than ``max_pairs`` pairs would be examined.
    """
    if not 0.0 < min_angle < 90.0:
        raise ValueError("the minimum angle must be between 0 and 90 degrees")
    ga, va = _intersection_axes(a)
    if b is None:
        gb, vb = ga, va
        i, j = np.triu_indices(len(va), k=1)
    else:
        gb, vb = _intersection_axes(b)
        if ga != gb:
            raise ValueError("intersect planes with planes or lines with lines "
                             "(a plane and a line meet at a point, not along a direction)")
        i, j = (x.ravel() for x in np.meshgrid(np.arange(len(va)), np.arange(len(vb)), indexing="ij"))
    n_pairs = len(i)
    if n_pairs == 0:
        raise ValueError("no pairs to intersect (a dataset needs at least two rows)")
    if n_pairs > max_pairs:
        raise ValueError(f"{n_pairs:,} pairs exceeds the limit of {max_pairs:,}; use subsets of the data")
    c = np.cross(va[i], vb[j])
    # |a x b| = sin(angle between the axes)
    keep = np.linalg.norm(c, axis=1) >= np.sin(np.radians(min_angle))
    if not keep.any():
        raise ValueError(f"all {n_pairs} pairs are within {min_angle:g} degrees of parallel")
    axes = to_lower_hemisphere(normalize(c[keep]))
    if ga == "planes":
        t, p = vector_to_line(axes)
        data = LineSet(t, p)
    else:
        dd, d = pole_to_plane(axes)
        data = PlaneSet(dd, d)
    pairs = np.column_stack((i[keep], j[keep]))
    pairs.setflags(write=False)
    return IntersectionResult(data, pairs, n_pairs, int(n_pairs - keep.sum()))
