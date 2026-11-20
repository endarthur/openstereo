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
    raise ValueError(kind)
