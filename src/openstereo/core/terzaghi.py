"""Terzaghi (1965) weighting: correction of the orientation bias of
discontinuities sampled along a line or on a surface.

Linear traverse (scanline, borehole, tunnel line), unit direction t:
    W = 1 / sin(a),  a = smallest angle between the plane and the line,
    sin(a) = |n . t|  (n = unit pole of the plane)            (Terzaghi 1965)
Planar traverse (outcrop or wall mapped over an area), unit normal m:
    W = 1 / sin(d),  d = angle between the plane and the mapped surface,
    sin(d) = |n x m|                         (Palmström 2005, "wJd", eq. 1)
W is capped at 1/sin(minimum bias angle) because it diverges for planes
parallel to the traverse (Dips: minimum bias angle 1-89.9 deg, default 15).
Only meaningful for planar features.
"""
from __future__ import annotations

import numpy as np

from .orientation import line_to_vector, normalize, plane_to_pole

__all__ = ["traverse_vector", "terzaghi_weights"]

KINDS = {"none": "none", "linear": "linear (scanline, borehole)", "planar": "planar (outcrop / wall mapping)"}


def traverse_vector(kind: str, trend: float, plunge: float, dipdir: float, dip: float) -> np.ndarray:
    """Unit direction of a linear traverse, or unit normal of a planar one."""
    if kind == "linear":
        return line_to_vector(trend, plunge)
    if kind == "planar":
        return plane_to_pole(dipdir, dip)
    raise ValueError(f"no traverse direction for traverse type {kind!r}")


def terzaghi_weights(normals: np.ndarray, kind: str, axis: np.ndarray, min_angle_deg: float) -> np.ndarray:
    """Weights W of planes with unit poles ``normals`` (n, 3)."""
    if not 0.0 < min_angle_deg < 90.0:
        raise ValueError("minimum bias angle must be in (0, 90) degrees")
    n = normalize(np.asarray(normals, float))
    axis = normalize(np.asarray(axis, float))
    if kind == "linear":
        s = np.abs(n @ axis)
    elif kind == "planar":
        s = np.linalg.norm(np.cross(n, axis), axis=-1)
    else:
        raise ValueError(f"unknown traverse type {kind!r}")
    return 1.0 / np.maximum(s, np.sin(np.radians(min_angle_deg)))
