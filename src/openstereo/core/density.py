"""Density estimation of axial orientation data on the sphere.

Densities are evaluated at nodes of a quasi-uniform Fibonacci grid on the
lower hemisphere. Because the data are axial, the density at -u equals the
density at u, so the full sphere is covered by symmetry. This is what allows
contours to be redrawn instantly when the net is rotated: the density is
computed once (and cached) and only re-projected.

Methods (cos c = |u . v| between node u and datum v):

``fisher``      exponential kernel exp(k (|c| - 1)) (as in QuickPlot / Stereo32)
``cosine``      cosine sums |c|^m (Stereo32 help)
``cone_area``   counting cone covering a fraction of the hemisphere area
                (classic Schmidt 1 % counting circle, Kalkani & von Frese 1979)
``cone_angle``  counting cone of a given half-angle
``kamb``        Kamb (1959) counting cone chosen so that, for a uniform
                distribution, the expected count is sigma^2 standard deviations
                (sigma = 3 is the usual choice). Result in units of sigma.

All methods except ``kamb`` are reported in multiples of a uniform
distribution (MUD): the value expected for an isotropic sample is 1.
For the counting cone with 1 % area, MUD equals the traditional
"% per 1 % area" value.

Expected kernel values under a uniform distribution (|c| ~ U(0, 1)):
    fisher: (1 - e^-k) / k     cosine: 1 / (m + 1)     cone(theta): 1 - cos(theta)
"""
from __future__ import annotations

from dataclasses import dataclass

import functools

import numpy as np

from .orientation import normalize

__all__ = [
    "METHODS",
    "fibonacci_hemisphere",
    "DensityResult",
    "density",
    "counting_cone_from_area",
]

METHODS = {
    "fisher": "Fisher (exponential) kernel",
    "cosine": "Cosine sums",
    "cone_area": "Counting cone - % area",
    "cone_angle": "Counting cone - angle",
    "kamb": "Kamb (sigma)",
}

_CHUNK_ELEMENTS = 4_000_000  # max nodes*data entries held in memory at once


def fibonacci_hemisphere(n_nodes: int) -> np.ndarray:
    """Quasi-uniform nodes on the lower hemisphere (z <= 0), shape (n, 3)."""
    if n_nodes < 10:
        raise ValueError("at least 10 grid nodes are needed")
    i = np.arange(n_nodes) + 0.5
    z = -i / n_nodes  # uniform in z => uniform area on the hemisphere
    r = np.sqrt(1.0 - z * z)
    golden = np.pi * (3.0 - np.sqrt(5.0))
    phi = golden * i
    return np.stack((r * np.cos(phi), r * np.sin(phi), z), axis=1)


def counting_cone_from_area(area_fraction: float) -> float:
    """Half-angle (deg) of a cone covering ``area_fraction`` of a hemisphere.

    Area of a cone = 2*pi*(1 - cos a); hemisphere = 2*pi.
    """
    if not 0.0 < area_fraction < 1.0:
        raise ValueError("area fraction must be in (0, 1)")
    return float(np.degrees(np.arccos(1.0 - area_fraction)))


@dataclass(frozen=True)
class DensityResult:
    nodes: np.ndarray  # (n, 3) lower hemisphere
    values: np.ndarray  # (n,) density in ``units``
    counts: np.ndarray  # (n,) raw kernel sums
    units: str  # "MUD" or "sigma"
    method: str
    params: tuple

    @property
    def max_index(self) -> int:
        return int(np.argmax(self.values))

    @property
    def maximum(self) -> float:
        return float(self.values.max())

    @property
    def max_direction(self) -> tuple[np.ndarray, int]:
        """Direction of the density maximum and the number of grid nodes that
        share the maximum value. Counting-cone methods and right dihedra
        produce plateaus; the principal axis of the plateau nodes is returned
        instead of an arbitrary node."""
        top = self.nodes[self.values >= self.maximum - 1e-9 * max(1.0, abs(self.maximum))]
        if len(top) == 1:
            return top[0], 1
        vals, vecs = np.linalg.eigh(top.T @ top)
        v = vecs[:, -1]
        return (v if v[2] <= 0 else -v), len(top)


@functools.lru_cache(maxsize=16)
def dips_fisher_influence(cone_deg: float, n_table: int = 201) -> tuple[np.ndarray, np.ndarray, float]:
    """Influence function of the Fisher contouring of DIPS (Diederichs 1990,
    sec. 5.3.5 and appendix): each pole is a Fisher distribution truncated at
    the counting-cone angle p, with K chosen so that the density at p is 5 %
    of its maximum, K = ln(0.05)/(cos p - 1). The influence on a grid node at
    angular distance xi is the probability of that distribution falling inside
    the node's counting circle (radius p); it is zero beyond 2p and its
    integral equals the Schmidt (0/1) cylinder's. Computed by quadrature.

    Returns (xi table in degrees, influence values, K).
    """
    p = np.radians(cone_deg)
    K = float(np.log(0.05) / (np.cos(p) - 1.0))
    # quadrature over the truncated cap (theta, phi) around the pole (z axis)
    th = (np.arange(400) + 0.5) * (p / 400)
    ph = (np.arange(720) + 0.5) * (2 * np.pi / 720)
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    dens = np.exp(K * (np.cos(TH) - 1.0)) * np.sin(TH)  # Fisher density x area element
    dens /= dens.sum()
    pts = np.stack((np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)), axis=-1)
    xi = np.linspace(0.0, 2.0 * p, n_table)
    cos_p = np.cos(p)
    infl = np.empty(n_table)
    for i, x in enumerate(xi):
        g = np.array([np.sin(x), 0.0, np.cos(x)])  # grid node at distance x from the pole
        infl[i] = dens[(pts @ g) >= cos_p].sum()
    return np.degrees(xi), infl, K


def _kernel_sum(nodes: np.ndarray, data: np.ndarray, kernel, weights=None) -> np.ndarray:
    out = np.zeros(nodes.shape[0])
    step = max(1, _CHUNK_ELEMENTS // max(1, nodes.shape[0]))
    for start in range(0, data.shape[0], step):
        c = np.abs(nodes @ data[start:start + step].T)
        np.clip(c, 0.0, 1.0, out=c)
        if weights is None:
            out += kernel(c).sum(axis=1)
        else:
            out += kernel(c) @ weights[start:start + step]
    return out


def density(
    data: np.ndarray,
    method: str,
    n_nodes: int,
    *,
    k: float | None = None,
    exponent: float | None = None,
    area_percent: float | None = None,
    angle_deg: float | None = None,
    sigma: float | None = None,
    weights: np.ndarray | None = None,
) -> DensityResult:
    """Evaluate the density of axial unit vectors ``data`` (N, 3).

    The parameter required by ``method`` must be given explicitly.
    ``weights`` (e.g. Terzaghi): each vector counts ``w`` times and the
    normalisation uses sum(w) instead of N, so 1 MUD still means a uniform
    distribution. Not defined for the Kamb method (its sigma assumes counts).
    """
    data = normalize(np.asarray(data, float))
    n = data.shape[0]
    if n == 0:
        raise ValueError("no data")
    if weights is not None:
        weights = np.asarray(weights, float)
        if weights.shape != (n,) or np.any(weights <= 0) or not np.all(np.isfinite(weights)):
            raise ValueError("weights must be positive, one per vector")
        if method == "kamb":
            raise ValueError("the Kamb method is not defined for weighted data - use another density method")
        n = float(weights.sum())
    nodes = fibonacci_hemisphere(n_nodes)

    if method == "fisher":
        if k is None or k <= 0:
            raise ValueError("fisher method needs k > 0")
        counts = _kernel_sum(nodes, data, lambda c: np.exp(k * (c - 1.0)), weights)
        expected = (1.0 - np.exp(-k)) / k
        values = counts / (n * expected)
        units, params = "MUD", (k,)
    elif method == "cosine":
        if exponent is None or exponent <= 0:
            raise ValueError("cosine method needs exponent > 0")
        counts = _kernel_sum(nodes, data, lambda c: c ** exponent, weights)
        values = counts / (n / (exponent + 1.0))
        units, params = "MUD", (exponent,)
    elif method in ("cone_area", "cone_angle"):
        if method == "cone_area":
            if area_percent is None:
                raise ValueError("cone_area method needs area_percent")
            angle = counting_cone_from_area(area_percent / 100.0)
            params = (area_percent,)
        else:
            if angle_deg is None or not 0 < angle_deg < 90:
                raise ValueError("cone_angle method needs 0 < angle_deg < 90")
            angle = angle_deg
            params = (angle_deg,)
        cos_a = np.cos(np.radians(angle))
        counts = _kernel_sum(nodes, data, lambda c: (c >= cos_a).astype(float), weights)
        values = counts / (n * (1.0 - cos_a))
        units = "MUD"
    elif method == "dips_fisher":
        if area_percent is None:
            raise ValueError("dips_fisher method needs area_percent")
        angle = counting_cone_from_area(area_percent / 100.0)
        xi_tab, infl_tab, K = dips_fisher_influence(round(angle, 6))
        cos_lim = np.cos(np.radians(xi_tab[-1]))

        def kernel(c):
            out = np.interp(np.degrees(np.arccos(c)), xi_tab, infl_tab)
            out[c < cos_lim] = 0.0
            return out

        counts = _kernel_sum(nodes, data, kernel, weights)
        values = counts / (n * (1.0 - np.cos(np.radians(angle))))  # MUD (= % per 1 % area for 1 %)
        units, params = "MUD", (area_percent, K)
    elif method == "kamb":
        if sigma is None or sigma <= 0:
            raise ValueError("kamb method needs sigma > 0")
        area = sigma ** 2 / (n + sigma ** 2)
        cos_a = 1.0 - area
        counts = _kernel_sum(nodes, data, lambda c: (c >= cos_a).astype(float), weights)
        std = np.sqrt(n * area * (1.0 - area))
        values = counts / std
        units, params = "sigma", (sigma,)
    else:
        raise ValueError(f"unknown density method {method!r}; choose from {list(METHODS)}")

    assert values.shape == (nodes.shape[0],)
    return DensityResult(nodes, values, counts, units, method, params)
