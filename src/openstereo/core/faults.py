"""Fault-slip data: sense of slip, P/T axes and right dihedra.
Stress inversion methods are in :mod:`openstereo.core.paleostress`.

Conventions
-----------
* ``n`` is the *upward* unit normal of the fault plane; it points into the
  hanging wall (see :mod:`openstereo.core.orientation`).
* ``s`` is the unit slip vector of the **hanging wall** relative to the
  footwall. It lies on the plane (the measured slickenline is projected onto
  the plane first, and the angular misfit is reported).
* Stress is *tension positive*: sigma1 (most compressive) is the most negative
  principal stress / eigenvalue.

Sense codes (case-insensitive, compatible with OpenStereo 0.1 files)
    normal:    N, 2, -        reverse/inverse: I, R, 1, +
    dextral:   D, 3           sinistral:       S, L, 4
    unknown:   U, F, 0, 5, ?  (slip vector sign undefined - excluded from
               kinematic and dynamic analyses, but still plotted)

Dextral = the opposite block moves to the right for an observer standing on
either block. With t = right-hand-rule strike direction, dextral slip of the
hanging wall has s . t < 0 and sinistral s . t > 0.

References
----------
* Angelier, J. & Mechler, P. (1977) Sur une méthode graphique de recherche des
  contraintes principales également utilisable en tectonique et en
  séismologie: la méthode des dièdres droits. Bull. Soc. géol. Fr. 7, 1309-1318.
* Marrett, R. & Allmendinger, R.W. (1990) Kinematic analysis of fault-slip
  data. J. Struct. Geol. 12, 973-986.  (P = n - s, T = n + s)
"""
from __future__ import annotations

import numpy as np

from .orientation import (
    line_to_vector,
    normalize,
    plane_upward_normal,
    to_lower_hemisphere,
)

__all__ = [
    "SENSE_CODES",
    "parse_sense",
    "slip_vectors",
    "pt_axes",
    "right_dihedra",
    "shear_direction",
]

SENSE_CODES = {
    "normal": ("n", "2", "-"),
    "reverse": ("i", "r", "1", "+"),
    "dextral": ("d", "3"),
    "sinistral": ("s", "l", "4"),
    "unknown": ("u", "f", "0", "5", "?", ""),
}


def parse_sense(code) -> str:
    """Map a sense code (string or number) to one of the SENSE_CODES keys."""
    c = str(code).strip().lower()
    if c.endswith(".0"):
        c = c[:-2]
    c = c[:1] if c not in ("",) else c
    for name, codes in SENSE_CODES.items():
        if c in codes:
            return name
    raise ValueError(f"unknown sense-of-slip code {code!r}")


def slip_vectors(dipdir, dip, trend, plunge, senses) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Resolve hanging-wall slip vectors.

    Returns ``(n, s, known, misfit_deg)``:
        n       (N, 3) upward normals
        s       (N, 3) unit slip vectors on the plane (sign meaningful only
                where ``known`` is True)
        known   (N,) bool, sense of slip defined
        misfit  (N,) angle (deg) between the measured line and the plane
    """
    n = plane_upward_normal(dipdir, dip)
    line = line_to_vector(trend, plunge)
    # angle between the measured line and the plane = arcsin(|line . n|)
    misfit = np.degrees(np.arcsin(np.clip(np.abs(np.sum(line * n, axis=1)), 0.0, 1.0)))
    if np.any(misfit > 89.0):
        bad = np.flatnonzero(misfit > 89.0)
        raise ValueError(
            f"slickenline perpendicular to its fault plane in rows {bad[:20].tolist()} - "
            "check the column order"
        )
    s = line - np.sum(line * n, axis=1, keepdims=True) * n
    s = normalize(s)
    names = np.array([parse_sense(c) for c in senses])
    strike = line_to_vector(np.asarray(dipdir, float) - 90.0, 0.0)  # RHR strike
    sign = np.ones(len(names))
    down = s[:, 2] < 0.0
    along = np.sum(s * strike, axis=1)
    sign[(names == "normal") & ~down] = -1.0
    sign[(names == "reverse") & down] = -1.0
    sign[(names == "dextral") & (along > 0.0)] = -1.0
    sign[(names == "sinistral") & (along < 0.0)] = -1.0
    s = s * sign[:, None]
    known = names != "unknown"
    return n, s, known, misfit


def pt_axes(n: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """P, T and B (null) axes, lower hemisphere (Marrett & Allmendinger 1990)."""
    P = to_lower_hemisphere(normalize(n - s))
    T = to_lower_hemisphere(normalize(n + s))
    B = to_lower_hemisphere(normalize(np.cross(n, s)))
    return P, T, B


def right_dihedra(n: np.ndarray, s: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """Percentage of faults for which each node lies in the compressional
    (P) dihedron. A node u is compressional for a fault if (u.n)(u.s) < 0.
    Returns values in [0, 100] at ``nodes``."""
    if n.shape[0] == 0:
        raise ValueError("no faults with known sense of slip")
    un = nodes @ n.T
    us = nodes @ s.T
    comp = (un * us) < 0.0
    return 100.0 * comp.mean(axis=1)


def shear_direction(stress: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Direction of resolved shear traction on planes with normals n
    (Wallace-Bott hypothesis: predicted slip direction of the hanging wall)."""
    t = n @ stress.T
    tau = t - np.sum(t * n, axis=1, keepdims=True) * n
    return normalize(tau)
