"""Operations that create new datasets: rigid rotation and merging.

Rotation is used e.g. to restore bedding to horizontal (tilt correction) or
to undo a fold limb rotation. Rotations follow the right-hand rule about the
given axis (looking down the axis, positive angles are clockwise).
"""
from __future__ import annotations

import numpy as np

from .datasets import AzimuthSet, FaultSet, LineSet, PlaneSet, SmallCircleSet
from .orientation import line_to_vector, normalize, pole_to_plane, vector_to_line
from .projection import rotation_matrix

__all__ = ["rotate_dataset", "merge_datasets"]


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
    raise ValueError(f"{kind} datasets cannot be merged")


DECLINATION_CONVENTIONS = {
    "east": "east declination positive (IGRF / NOAA convention)",
    "west": "west declination positive (Diederichs 1990, DIPS)",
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
    if data.kind == "directions":
        # compass-oriented samples: the declination and the bedding dip
        # direction rotate together about the vertical
        from .datasets import replace_data
        if data.coords != "geographic":
            raise ValueError("the declination correction applies to geographic (in situ) directions; "
                             f"these are {data.coords}")
        return replace_data(data, dec=(data.dec + dlt) % 360.0, parent_index=None,
                            bed_dipdir=None if data.bed_dipdir is None else (data.bed_dipdir + dlt) % 360.0)
    if data.kind == "ams":
        from .ams import tensor_to_s6
        from .datasets import replace_data
        if data.coords != "geographic":
            raise ValueError("the declination correction applies to tensors in geographic coordinates")
        a = np.radians(dlt)
        # clockwise (seen from above) rotation by dlt about the vertical, x = E, y = N, z = up
        R = np.array([[np.cos(a), np.sin(a), 0.0], [-np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
        T = R @ data.tensors @ R.T
        return replace_data(data, s=tensor_to_s6(T), parent_index=None,
                            bed_dipdir=None if data.bed_dipdir is None else (data.bed_dipdir + dlt) % 360.0)
    raise ValueError(f"cannot correct {data.kind} data")
