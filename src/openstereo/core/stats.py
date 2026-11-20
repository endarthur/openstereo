"""Orientation statistics for axial data on the sphere.

References
----------
* Woodcock, N.H. (1977) Specification of fabric shapes using an eigenvalue
  method. GSA Bulletin 88, 1231-1236.  (K = ln(S1/S2)/ln(S2/S3), C = ln(S1/S3))
* Vollmer, F.W. (1990) An application of eigenvalue methods to structural
  domain analysis. GSA Bulletin 102, 786-791.  (P = S1-S2, G = 2(S2-S3), R = 3 S3)
* Fisher, R.A. (1953) Dispersion on a sphere. Proc. R. Soc. Lond. A 217, 295-305.
* Fisher, N.I., Lewis, T. & Embleton, B.J.J. (1987) Statistical analysis of
  spherical data. Cambridge University Press.

Fisher statistics are defined for *vectors*. For axial data we first orient
every axis into the hemisphere of the principal eigenvector (S1), which is
the usual practice; for girdle distributions the Fisher mean is meaningless
and the eigenvector analysis must be used instead.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .orientation import normalize, to_lower_hemisphere, vector_to_line

__all__ = ["EigenStats", "FisherStats", "eigen_stats", "fisher_stats"]


@dataclass(frozen=True)
class EigenStats:
    n: int
    eigenvalues: np.ndarray  # normalised S1 >= S2 >= S3, sum = 1
    eigenvectors: np.ndarray  # (3, 3) rows = v1, v2, v3 (lower hemisphere)
    K: float  # Woodcock shape parameter
    C: float  # Woodcock strength parameter
    P: float  # Vollmer point
    G: float  # Vollmer girdle
    R: float  # Vollmer random
    B: float  # Vollmer cohesion = P + G

    @property
    def attitudes(self) -> list[tuple[float, float]]:
        t, p = vector_to_line(self.eigenvectors)
        return [(float(a), float(b)) for a, b in zip(t, p)]

    @property
    def woodcock_xy(self) -> tuple[float, float]:
        """(ln(S2/S3), ln(S1/S2)) - coordinates in the Woodcock diagram."""
        S1, S2, S3 = self.eigenvalues
        with np.errstate(divide="ignore"):
            return float(np.log(S2 / S3)), float(np.log(S1 / S2))


@dataclass(frozen=True)
class FisherStats:
    n: int
    mean: np.ndarray  # unit vector, lower hemisphere
    resultant: float  # |sum of vectors|  (R)
    mean_resultant: float  # R / n
    kappa: float  # Fisher concentration estimate (n - 1) / (n - R)
    alpha: float  # confidence cone half-angle (deg) at ``confidence``
    confidence: float  # e.g. 0.95
    spherical_variance: float  # 1 - R/n

    @property
    def mean_attitude(self) -> tuple[float, float]:
        t, p = vector_to_line(self.mean)
        return float(t), float(p)


def orientation_tensor(v: np.ndarray) -> np.ndarray:
    """Normalised orientation tensor T = (1/n) sum v v^T (Scheidegger 1965)."""
    v = np.asarray(v, float)
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError(f"expected (n, 3) vectors, got shape {v.shape}")
    return (v.T @ v) / v.shape[0]


def eigen_stats(v: np.ndarray) -> EigenStats:
    """Eigenvalue analysis of the orientation tensor (axial data)."""
    v = normalize(np.asarray(v, float))
    n = v.shape[0]
    if n < 3:
        raise ValueError("eigenvector analysis needs at least 3 measurements")
    T = orientation_tensor(v)
    vals, vecs = np.linalg.eigh(T)  # ascending, symmetric solver
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order].T
    # round-off can produce tiny negative values for perfect girdles
    vals = np.clip(vals, 0.0, None)
    vecs = to_lower_hemisphere(vecs)
    S1, S2, S3 = vals
    with np.errstate(divide="ignore", invalid="ignore"):
        lnS1S2 = np.log(S1 / S2)
        lnS2S3 = np.log(S2 / S3)
        K = float(lnS1S2 / lnS2S3)
        C = float(np.log(S1 / S3))
    P = float(S1 - S2)
    G = float(2.0 * (S2 - S3))
    R = float(3.0 * S3)
    return EigenStats(n, vals, vecs, K, C, P, G, R, P + G)


def fisher_stats(v: np.ndarray, confidence: float, axial: bool = True,
                 weights: np.ndarray | None = None) -> FisherStats:
    """Fisher mean vector, concentration and confidence cone.

    alpha = arccos(1 - (n - R)/R * ((1/p)^(1/(n-1)) - 1)),  p = 1 - confidence
    (Fisher 1953, eq. 5.30 of Fisher et al. 1987).

    ``weights`` (e.g. Terzaghi): normalised to w' = w N / sum(w) so that they
    add up to N, and R = |sum w' v| (Diederichs 1990, eqs. 3.6-3.7).
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    v = normalize(np.asarray(v, float))
    n = v.shape[0]
    if n < 2:
        raise ValueError("Fisher statistics need at least 2 measurements")
    if weights is not None:
        weights = np.asarray(weights, float)
        if weights.shape != (n,) or np.any(weights <= 0):
            raise ValueError("one positive weight per vector is needed")
        wn = weights * n / weights.sum()
    else:
        wn = np.ones(n)
    if axial:
        if weights is None:
            ref = eigen_stats(v).eigenvectors[0] if n >= 3 else v[0]
        else:
            ref = np.linalg.eigh((v * wn[:, None]).T @ v)[1][:, -1]
        v = np.where((v @ ref < 0.0)[:, None], -v, v)
    s = (v * wn[:, None]).sum(axis=0)
    R = float(np.linalg.norm(s))
    mean = to_lower_hemisphere(s / R) if axial else s / R
    p = 1.0 - confidence
    if n - R <= 1e-12:  # all vectors identical
        kappa = np.inf
        alpha = 0.0
    else:
        kappa = (n - 1.0) / (n - R)
        cos_a = 1.0 - (n - R) / R * ((1.0 / p) ** (1.0 / (n - 1.0)) - 1.0)
        alpha = float(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))
    return FisherStats(n, mean, R, R / n, float(kappa), alpha, confidence, 1.0 - R / n)


def weighted_mean_axis(v: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted mean of axial unit vectors: axes oriented to the principal
    eigenvector of the weighted orientation tensor, then sum(w v) normalised
    (lower hemisphere)."""
    v = normalize(np.asarray(v, float))
    w = np.asarray(w, float)
    if v.shape[0] != w.shape[0] or np.any(w < 0):
        raise ValueError("one non-negative weight per vector is needed")
    T = (v * w[:, None]).T @ v
    ref = np.linalg.eigh(T)[1][:, -1]
    v = np.where((v @ ref < 0.0)[:, None], -v, v)
    return to_lower_hemisphere(normalize((v * w[:, None]).sum(axis=0)))
