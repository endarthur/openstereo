"""Conversions between geological attitudes and unit vectors.

Coordinate system (used everywhere in OpenStereo)
-------------------------------------------------
    x = East, y = North, z = Up  (right-handed)

Conventions
-----------
* Lines are given as trend/plunge (degrees). Plunge is positive downwards,
  so a line maps to a unit vector with z <= 0 (lower hemisphere).
* Planes are given as dip direction/dip (degrees). Strike/dip input uses the
  right-hand rule (dip direction = strike + 90).
* The *pole* of a plane is the lower-hemisphere normal:
  trend = dip direction + 180, plunge = 90 - dip.
* The *upward normal* of a plane points into the hanging wall
  (used in fault kinematics). For vertical planes it points towards
  the dip direction, which is the limit of the dipping case.

Orientation data are axial: v and -v are the same physical direction.
Functions that return attitudes always map vectors to the lower hemisphere.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "line_to_vector",
    "vector_to_line",
    "plane_to_pole",
    "pole_to_plane",
    "plane_upward_normal",
    "strike_to_dipdir",
    "dipdir_to_strike",
    "to_lower_hemisphere",
    "angle_between_axes",
    "angle_between_vectors",
    "normalize",
    "validate_trend_plunge",
    "validate_dipdir_dip",
]


def _as_float_array(a) -> np.ndarray:
    return np.asarray(a, dtype=float)


def validate_trend_plunge(trend, plunge) -> None:
    """Raise ValueError if values are outside their physical range."""
    trend = _as_float_array(trend)
    plunge = _as_float_array(plunge)
    if not np.all(np.isfinite(trend)) or not np.all(np.isfinite(plunge)):
        raise ValueError("trend/plunge contain non-finite values")
    if np.any((plunge < 0.0) | (plunge > 90.0)):
        bad = np.flatnonzero((plunge < 0.0) | (plunge > 90.0))
        raise ValueError(
            f"plunge must be within [0, 90] degrees; offending rows (0-based): {bad[:20].tolist()}"
        )
    if np.any((trend < -360.0) | (trend > 720.0)):
        raise ValueError("trend outside [-360, 720] degrees - check the column order")


def validate_dipdir_dip(dipdir, dip) -> None:
    dipdir = _as_float_array(dipdir)
    dip = _as_float_array(dip)
    if not np.all(np.isfinite(dipdir)) or not np.all(np.isfinite(dip)):
        raise ValueError("dip direction/dip contain non-finite values")
    if np.any((dip < 0.0) | (dip > 90.0)):
        bad = np.flatnonzero((dip < 0.0) | (dip > 90.0))
        raise ValueError(
            f"dip must be within [0, 90] degrees; offending rows (0-based): {bad[:20].tolist()}"
        )
    if np.any((dipdir < -360.0) | (dipdir > 720.0)):
        raise ValueError("dip direction outside [-360, 720] degrees - check the column order")


def normalize(v: np.ndarray) -> np.ndarray:
    """Normalise vectors along the last axis. Zero vectors raise."""
    v = _as_float_array(v)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(n == 0.0):
        raise ValueError("cannot normalise a zero-length vector")
    return v / n


def line_to_vector(trend, plunge) -> np.ndarray:
    """Trend/plunge (deg) -> unit vectors, shape (..., 3), lower hemisphere."""
    t, p = np.broadcast_arrays(np.radians(_as_float_array(trend)), np.radians(_as_float_array(plunge)))
    cp = np.cos(p)
    return np.stack((cp * np.sin(t), cp * np.cos(t), -np.sin(p)), axis=-1)


def to_lower_hemisphere(v: np.ndarray) -> np.ndarray:
    """Flip vectors with z > 0 so that every vector points downwards (axial data)."""
    v = _as_float_array(v)
    sign = np.where(v[..., 2] > 0.0, -1.0, 1.0)
    return v * sign[..., None]


def vector_to_line(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit vectors -> (trend, plunge) in degrees, lower hemisphere.

    Horizontal vectors keep their own trend (the opposite end is equivalent).
    """
    v = to_lower_hemisphere(normalize(v))
    trend = np.degrees(np.arctan2(v[..., 0], v[..., 1])) % 360.0
    plunge = np.degrees(np.arcsin(np.clip(-v[..., 2], -1.0, 1.0)))
    return trend, plunge


def plane_to_pole(dipdir, dip) -> np.ndarray:
    """Dip direction/dip (deg) -> lower-hemisphere pole unit vectors."""
    return line_to_vector(_as_float_array(dipdir) + 180.0, 90.0 - _as_float_array(dip))


def pole_to_plane(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pole vectors -> (dip direction, dip) in degrees."""
    trend, plunge = vector_to_line(v)
    return (trend + 180.0) % 360.0, 90.0 - plunge


def plane_upward_normal(dipdir, dip) -> np.ndarray:
    """Normal vector pointing up into the hanging wall (z >= 0)."""
    return -plane_to_pole(dipdir, dip)


def strike_to_dipdir(strike) -> np.ndarray:
    """Right-hand-rule strike -> dip direction."""
    return (_as_float_array(strike) + 90.0) % 360.0


def dipdir_to_strike(dipdir) -> np.ndarray:
    """Dip direction -> right-hand-rule strike."""
    return (_as_float_array(dipdir) - 90.0) % 360.0


def angle_between_axes(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Acute angle (deg, 0-90) between axial directions a and b (broadcasting)."""
    a, b = normalize(a), normalize(b)
    # atan2 formulation: arccos of a cosine near 1 is only good to ~1e-6 degrees
    cross = np.linalg.norm(np.cross(a, b), axis=-1)
    dot = np.abs(np.sum(a * b, axis=-1))
    return np.degrees(np.arctan2(cross, dot))


def angle_between_vectors(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle (deg, 0-180) between oriented vectors a and b (broadcasting)."""
    a, b = normalize(a), normalize(b)
    # atan2 formulation is accurate for small and near-180 angles
    cross = np.linalg.norm(np.cross(a, b), axis=-1)
    dot = np.sum(a * b, axis=-1)
    return np.degrees(np.arctan2(cross, dot))
