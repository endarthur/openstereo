"""Stereographic (equal-angle) and Lambert (equal-area) projections.

Both projections map the *lower* hemisphere (z <= 0) onto the unit disk:

* equal-area (Schmidt):    r = sqrt(2) * sin(theta / 2)
* equal-angle (Wulff):     r = tan(theta / 2)

where theta is the angle between the vector and the nadir (0, 0, -1).
The primitive circle therefore always has radius 1.

A :class:`View` combines a projection with an arbitrary display rotation
(used by the interactive "drag to rotate" tool) and the choice of hemisphere.
Data are never modified by the view: rotation is applied on the fly.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .orientation import line_to_vector, normalize, vector_to_line

__all__ = [
    "EqualArea",
    "EqualAngle",
    "PROJECTIONS",
    "View",
    "rotation_matrix",
    "rotation_between",
]


class EqualArea:
    name = "equal-area"
    label = "Equal-area (Schmidt)"

    @staticmethod
    def forward(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Lower-hemisphere unit vectors (..., 3) -> (X, Y)."""
        f = 1.0 / np.sqrt(1.0 - v[..., 2])
        return v[..., 0] * f, v[..., 1] * f

    @staticmethod
    def inverse(X, Y) -> np.ndarray:
        """(X, Y) inside the unit disk -> lower-hemisphere unit vectors."""
        X = np.asarray(X, float)
        Y = np.asarray(Y, float)
        rho2 = X * X + Y * Y
        f = np.sqrt(np.clip(2.0 - rho2, 0.0, None))
        return np.stack((X * f, Y * f, rho2 - 1.0), axis=-1)


class EqualAngle:
    name = "equal-angle"
    label = "Equal-angle (Wulff)"

    @staticmethod
    def forward(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        f = 1.0 / (1.0 - v[..., 2])
        return v[..., 0] * f, v[..., 1] * f

    @staticmethod
    def inverse(X, Y) -> np.ndarray:
        X = np.asarray(X, float)
        Y = np.asarray(Y, float)
        rho2 = X * X + Y * Y
        d = 1.0 + rho2
        return np.stack((2.0 * X / d, 2.0 * Y / d, (rho2 - 1.0) / d), axis=-1)


PROJECTIONS = {EqualArea.name: EqualArea, EqualAngle.name: EqualAngle}


def rotation_matrix(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rodrigues rotation matrix (right-handed rotation about ``axis``)."""
    k = normalize(np.asarray(axis, float))
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(angle_rad) * K + (1.0 - np.cos(angle_rad)) * (K @ K)


def rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation taking unit vector ``a`` onto unit vector ``b``."""
    a = normalize(np.asarray(a, float))
    b = normalize(np.asarray(b, float))
    axis = np.cross(a, b)
    s = np.linalg.norm(axis)
    c = float(np.dot(a, b))
    if s < 1e-12:
        if c > 0:
            return np.eye(3)
        # 180 degrees: any axis perpendicular to a
        perp = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(perp) < 1e-6:
            perp = np.cross(a, [0.0, 1.0, 0.0])
        return rotation_matrix(perp, np.pi)
    return rotation_matrix(axis, np.arctan2(s, c))


@dataclass
class View:
    """How the sphere is displayed: projection, hemisphere and rotation.

    ``rotation`` maps geographic vectors to display vectors (v_disp = R @ v).
    """

    projection: str = "equal-area"
    hemisphere: str = "lower"  # "lower" or "upper"
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))

    def __post_init__(self):
        if self.projection not in PROJECTIONS:
            raise ValueError(f"unknown projection {self.projection!r}")
        if self.hemisphere not in ("lower", "upper"):
            raise ValueError(f"hemisphere must be 'lower' or 'upper', got {self.hemisphere!r}")
        R = np.asarray(self.rotation, float)
        if R.shape != (3, 3) or not np.allclose(R @ R.T, np.eye(3), atol=1e-8):
            raise ValueError("rotation must be an orthonormal 3x3 matrix")
        self.rotation = R

    # ------------------------------------------------------------------
    @property
    def proj(self):
        return PROJECTIONS[self.projection]

    @property
    def is_rotated(self) -> bool:
        return not np.allclose(self.rotation, np.eye(3))

    def to_display(self, v: np.ndarray) -> np.ndarray:
        """Geographic vectors -> display-frame vectors (no hemisphere flip)."""
        return np.asarray(v, float) @ self.rotation.T

    def from_display(self, v: np.ndarray) -> np.ndarray:
        return np.asarray(v, float) @ self.rotation

    def project_axes(self, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project *axial* data (v == -v) to plot coordinates."""
        d = self.to_display(v)
        d = np.where((d[..., 2] > 0.0)[..., None], -d, d)
        X, Y = self.proj.forward(d)
        if self.hemisphere == "upper":
            # Seen from above: the upward end of the axis plots on the
            # opposite side of the net.
            X, Y = -X, -Y
        return X, Y

    def project_directions(self, v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project *vectors* (paleomagnetic directions) with the paleomagnetic
        convention: a direction in the hidden hemisphere is mirrored through
        the horizontal plane (same declination, |inclination|), not replaced
        by its antipode. Returns X, Y and a mask of the directions in the
        displayed hemisphere (filled symbols; the others are drawn open)."""
        d = self.to_display(v)
        shown = d[..., 2] <= 0.0 if self.hemisphere == "lower" else d[..., 2] >= 0.0
        m = d.copy()
        m[..., 2] = -np.abs(m[..., 2])
        X, Y = self.proj.forward(m)
        return X, Y, shown

    def project_display_lower(self, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project display-frame vectors that are already in the lower hemisphere."""
        X, Y = self.proj.forward(d)
        if self.hemisphere == "upper":
            X, Y = -X, -Y
        return X, Y

    def unproject(self, X, Y) -> np.ndarray:
        """Plot coordinates -> geographic lower-hemisphere axis."""
        X = np.asarray(X, float)
        Y = np.asarray(Y, float)
        if self.hemisphere == "upper":
            X, Y = -X, -Y
        d = self.proj.inverse(X, Y)
        v = self.from_display(d)
        return np.where((v[..., 2] > 0.0)[..., None], -v, v)

    # ------------------------------------------------------------------
    def centered_on(self, trend: float, plunge: float) -> "View":
        """Return a view rotated so that the given line plots at the centre."""
        target = line_to_vector(trend, plunge)
        R = rotation_between(target, np.array([0.0, 0.0, -1.0]))
        return View(self.projection, self.hemisphere, R)

    def center_attitude(self) -> tuple[float, float]:
        """Trend/plunge of the geographic direction currently at the centre."""
        c = self.from_display(np.array([0.0, 0.0, -1.0]))
        t, p = vector_to_line(c)
        return float(t), float(p)
