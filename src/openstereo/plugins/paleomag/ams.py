"""Anisotropy of magnetic susceptibility (AMS).

Tensor convention
-----------------
Specimen tensors are read as the six elements used by PmagPy / MagIC
(``.s`` files, ``aniso_s``)::

    s = (x11, x22, x33, x12, x23, x13)

in a frame with x1 = North, x2 = East, x3 = Down (geographic coordinates;
``aniso_tilt_correction`` 0) or after tilt correction (100). Usually
normalised to trace 1. They are converted once to the program frame
(x = East, y = North, z = Up): T_enu = P T_ned P^T with
P = [[0, 1, 0], [1, 0, 0], [0, 0, -1]].

Eigenvalues are sorted k1 >= k2 >= k3 (maximum, intermediate, minimum
susceptibility); eigenvectors are axes, returned in the lower hemisphere.

References
----------
* Hext, G.R. (1963) The estimation of second-order tensors, with related
  tests and designs. Biometrika 50, 353-373.
* Jelinek, V. (1978) Statistical processing of anisotropy of magnetic
  susceptibility measured on groups of specimens. Stud. Geophys. Geod.
  22, 50-62.
* Jelinek, V. (1981) Characterization of the magnetic fabric of rocks.
  Tectonophysics 79, T63-T67.  (Pj, T)
* Constable, C. & Tauxe, L. (1990) The bootstrap for magnetic
  susceptibility tensors. J. Geophys. Res. 95, 8383-8395.
* Kent, J.T. (1982) The Fisher-Bingham distribution on the sphere.
  J. R. Statist. Soc. B 44, 71-80.  (confidence ellipses of the bootstrap)
* Tauxe, L. (2010) Essentials of Paleomagnetism, ch. 13; PmagPy
  ``sbar``, ``dohext``, ``s_boot``, ``dokent`` (algorithms followed here).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from openstereo.core.distributions import f_ppf
from openstereo.core.orientation import normalize, to_lower_hemisphere

__all__ = [
    "NED_TO_ENU", "s6_to_tensor", "tensor_to_s6", "eigen", "shape_parameters", "ShapeParameters",
    "HextResult", "hext_site", "KentEllipse", "kent_ellipse", "AMSBootstrap", "bootstrap_ams",
    "ellipse_points",
]

NED_TO_ENU = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])


def s6_to_tensor(s) -> np.ndarray:
    """(n, 6) NED elements (x11, x22, x33, x12, x23, x13) -> (n, 3, 3) tensors in ENU."""
    s = np.atleast_2d(np.asarray(s, float))
    if s.shape[-1] != 6:
        raise ValueError(f"AMS tensors need 6 elements per specimen, got {s.shape[-1]}")
    if not np.all(np.isfinite(s)):
        raise ValueError("AMS tensor elements must be finite")
    A = np.empty(s.shape[:-1] + (3, 3))
    A[..., 0, 0], A[..., 1, 1], A[..., 2, 2] = s[..., 0], s[..., 1], s[..., 2]
    A[..., 0, 1] = A[..., 1, 0] = s[..., 3]
    A[..., 1, 2] = A[..., 2, 1] = s[..., 4]
    A[..., 0, 2] = A[..., 2, 0] = s[..., 5]
    return NED_TO_ENU @ A @ NED_TO_ENU.T


def tensor_to_s6(T) -> np.ndarray:
    """(n, 3, 3) ENU tensors -> (n, 6) NED elements."""
    A = NED_TO_ENU.T @ np.asarray(T, float) @ NED_TO_ENU
    return np.stack((A[..., 0, 0], A[..., 1, 1], A[..., 2, 2], A[..., 0, 1], A[..., 1, 2], A[..., 0, 2]), axis=-1)


def eigen(T) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues (..., 3) descending and eigenvectors (..., 3, 3) as rows
    V1, V2, V3 (lower hemisphere) of symmetric tensors."""
    vals, vecs = np.linalg.eigh(np.asarray(T, float))
    vals = vals[..., ::-1]
    vecs = np.swapaxes(vecs[..., ::-1], -1, -2)
    return vals, to_lower_hemisphere(vecs)


@dataclass(frozen=True)
class ShapeParameters:
    L: np.ndarray  # lineation k1/k2
    F: np.ndarray  # foliation k2/k3
    P: np.ndarray  # degree of anisotropy k1/k3
    Pj: np.ndarray  # corrected degree of anisotropy (Jelinek 1981)
    T: np.ndarray  # shape parameter (Jelinek 1981): -1 prolate, +1 oblate


def shape_parameters(k) -> ShapeParameters:
    """Jelinek (1981) parameters from principal susceptibilities (n, 3), k1 >= k2 >= k3 > 0.
    Pj = exp sqrt(2 sum (eta_i - eta)^2), eta_i = ln k_i;  T = (2 eta2 - eta1 - eta3)/(eta1 - eta3)."""
    k = np.atleast_2d(np.asarray(k, float))
    if np.any(k <= 0):
        raise ValueError("principal susceptibilities must be positive (shape parameters need ln k)")
    e = np.log(k)
    em = e.mean(axis=-1, keepdims=True)
    Pj = np.exp(np.sqrt(2.0 * np.sum((e - em) ** 2, axis=-1)))
    with np.errstate(invalid="ignore", divide="ignore"):
        T = (2.0 * e[..., 1] - e[..., 0] - e[..., 2]) / (e[..., 0] - e[..., 2])
    return ShapeParameters(k[..., 0] / k[..., 1], k[..., 1] / k[..., 2], k[..., 0] / k[..., 2], Pj, T)


# ---------------------------------------------------------------- Hext / Jelinek
@dataclass(frozen=True)
class HextResult:
    n: int
    nf: int  # degrees of freedom 6 (N - 1)
    sigma: float
    mean_s: np.ndarray  # (6,) NED elements of the mean tensor
    tau: np.ndarray  # (3,) eigenvalues of the mean tensor, descending
    V: np.ndarray  # (3, 3) rows V1, V2, V3 (ENU, lower hemisphere)
    e12: float  # semi-angles of the 95 % ellipses (deg)
    e23: float
    e13: float
    F: float  # anisotropy test
    F12: float  # k1 = k2 ?
    F23: float  # k2 = k3 ?
    F_crit: float  # F(5, nf) 95 %
    F12_crit: float  # F(2, nf) 95 %

    def ellipse(self, i: int) -> tuple[float, np.ndarray, float, np.ndarray]:
        """(semi-angle, axis direction, semi-angle, axis direction) of the
        95 % ellipse about eigenvector i: V1 -> (e12 to V2, e13 to V3),
        V2 -> (e12 to V1, e23 to V3), V3 -> (e13 to V1, e23 to V2)."""
        e = {(0, 1): self.e12, (1, 2): self.e23, (0, 2): self.e13}
        j, k = [x for x in range(3) if x != i]
        return e[tuple(sorted((i, j)))], self.V[j], e[tuple(sorted((i, k)))], self.V[k]

    @property
    def anisotropic(self) -> bool:
        return self.F > self.F_crit


def hext_site(s) -> HextResult:
    """Site statistics of specimen tensors (PmagPy ``sbar`` + ``dohext``):
    the specimens' normalised tensors are averaged; sigma is estimated from
    their scatter with nf = 6 (N - 1) degrees of freedom (Jelinek 1978), and
    the 95 % confidence ellipses use the Hext (1963) formula
    e_ij = atan(f sigma / (2 |tau_i - tau_j|)), f = sqrt(2 F(2, nf))."""
    s = np.atleast_2d(np.asarray(s, float))
    n = s.shape[0]
    if n < 2:
        raise ValueError("site statistics need at least 2 specimens")
    Dm = np.column_stack((s[:, 0], s[:, 1], s[:, 2], s[:, 3] + 0.5 * (s[:, 0] + s[:, 1]),
                          s[:, 4] + 0.5 * (s[:, 1] + s[:, 2]), s[:, 5] + 0.5 * (s[:, 0] + s[:, 2])))
    nf = 6 * (n - 1)
    sigma = float(np.sqrt(np.sum((Dm - Dm.mean(axis=0)) ** 2) / nf))
    avs = s.mean(axis=0)
    tau, V = eigen(s6_to_tensor(avs)[0])
    if sigma == 0.0:
        raise ValueError("identical specimen tensors: sigma = 0, no confidence ellipses")
    f = np.sqrt(2.0 * f_ppf(0.95, 2, nf))

    def half(a, b):
        return float(np.degrees(np.arctan(f * sigma / (2.0 * abs(a - b))))) if a != b else 90.0

    chibar = (avs[0] + avs[1] + avs[2]) / 3.0
    # Hext's F = 0.4 (sum tau^2 - 3 chibar^2) / sigma^2, written as sum (tau - chibar)^2
    # (equal since sum tau = 3 chibar) to avoid cancellation
    F = 0.4 * np.sum((tau - chibar) ** 2) / sigma ** 2
    F12 = 0.5 * ((tau[0] - tau[1]) / sigma) ** 2
    F23 = 0.5 * ((tau[1] - tau[2]) / sigma) ** 2
    return HextResult(n, nf, sigma, avs, tau, V, half(tau[0], tau[1]), half(tau[1], tau[2]),
                      half(tau[0], tau[2]), float(F), float(F12), float(F23), f_ppf(0.95, 5, nf), f_ppf(0.95, 2, nf))


# ---------------------------------------------------------------- Kent ellipses
@dataclass(frozen=True)
class KentEllipse:
    mean: np.ndarray  # unit axis (lower hemisphere)
    zeta: float  # major semi-angle (deg)
    zeta_axis: np.ndarray  # direction of the major axis (unit, perpendicular to mean)
    eta: float  # minor semi-angle (deg)
    eta_axis: np.ndarray
    n: int


def kent_ellipse(axes, confidence: float) -> KentEllipse:
    """Kent (1982) ellipse enclosing ``confidence`` of a cloud of axes
    (e.g. bootstrapped eigenvectors) - PmagPy ``dokent(..., distribution_95=True)``:
    axes are oriented to their principal direction, the Fisher mean m and the
    second moments about two orthogonal axes are computed, and
    semi-angle = asin(sqrt(sigma_i * g)), g = -2 ln(1 - confidence) / xbar^2."""
    x = normalize(np.atleast_2d(np.asarray(axes, float)))
    n = x.shape[0]
    if n < 3:
        raise ValueError("a Kent ellipse needs at least 3 axes")
    T = x.T @ x
    p = np.linalg.eigh(T)[1][:, -1]
    x = np.where((x @ p < 0)[:, None], -x, x)
    m = normalize(x.sum(axis=0))
    # basis perpendicular to m
    ref = np.array([1.0, 0.0, 0.0]) if abs(m[2]) > 0.9 else np.array([0.0, 0.0, 1.0])
    a = normalize(np.cross(m, ref))
    b = np.cross(m, a)
    xa, xb = x @ a, x @ b
    B = np.array([[np.mean(xa * xa), np.mean(xa * xb)], [np.mean(xa * xb), np.mean(xb * xb)]])
    w, U = np.linalg.eigh(B)  # ascending
    e_minor = U[0, 0] * a + U[1, 0] * b
    e_major = U[0, 1] * a + U[1, 1] * b
    xmu = float(np.mean(x @ m))
    g = -2.0 * np.log(1.0 - confidence) / xmu ** 2

    def semi(s2):
        r = np.sqrt(max(s2, 0.0) * g)
        return float(np.degrees(np.arcsin(r))) if r < 1.0 else 90.0

    eta, zeta = semi(w[0]), semi(w[1])
    mean = to_lower_hemisphere(m)
    return KentEllipse(mean, zeta, e_major, eta, e_minor, n)


def ellipse_points(center, semi1: float, axis1, semi2: float, axis2, n: int = 181) -> np.ndarray:
    """Points (n, 3) of a confidence ellipse on the sphere: directions
    normalize(c + tan(s1) cos t a1 + tan(s2) sin t a2), semi-angles s1, s2 in degrees
    (< 90; 90 is drawn as 89.9)."""
    c = normalize(np.asarray(center, float))
    a1 = normalize(np.asarray(axis1, float) - np.dot(axis1, c) * c)
    a2 = normalize(np.asarray(axis2, float) - np.dot(axis2, c) * c)
    t = np.linspace(0.0, 2.0 * np.pi, n)
    t1 = np.tan(np.radians(min(semi1, 89.9)))
    t2 = np.tan(np.radians(min(semi2, 89.9)))
    return normalize(c[None, :] + t1 * np.cos(t)[:, None] * a1[None, :] + t2 * np.sin(t)[:, None] * a2[None, :])


# ---------------------------------------------------------------- bootstrap
@dataclass(frozen=True)
class AMSBootstrap:
    V: np.ndarray  # (n_boot, 3, 3) eigenvectors of the bootstrapped mean tensors
    tau: np.ndarray  # (n_boot, 3)
    ellipses: tuple[KentEllipse, KentEllipse, KentEllipse]
    tau_sigma: np.ndarray  # standard deviation of each eigenvalue over the replicates
    n_boot: int
    seed: int


def bootstrap_ams(s, *, n_boot: int, seed: int, confidence: float) -> AMSBootstrap:
    """Simple bootstrap of the site mean tensor (Constable & Tauxe 1990;
    PmagPy ``s_boot`` with ipar = 0): specimens are drawn with replacement,
    their normalised tensors averaged, and the eigenvectors of each mean
    collected; Kent ellipses summarise each cloud."""
    s = np.atleast_2d(np.asarray(s, float))
    if s.shape[0] < 3:
        raise ValueError("the bootstrap needs at least 3 specimens")
    if n_boot < 100:
        raise ValueError("at least 100 bootstrap replicates are needed")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, s.shape[0], size=(n_boot, s.shape[0]))
    means = s[idx].mean(axis=1)
    tau, V = eigen(s6_to_tensor(means))
    ell = tuple(kent_ellipse(V[:, i, :], confidence) for i in range(3))
    return AMSBootstrap(V, tau, ell, tau.std(axis=0, ddof=1), n_boot, seed)
