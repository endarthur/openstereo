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

Automatic smoothing of the Fisher kernel (``k`` given as a rule name, see
``K_RULES``):

``diggle_fisher``  k maximising the leave-one-out likelihood of the kernel
                   estimate (Diggle & Fisher 1985), as OpenStereo 2 did
                   (auttitude ``SphericalGrid.optimize_k``); exact, O(n^2),
                   up to ``DIGGLE_FISHER_MAX_N`` measurements; computed
                   on the unweighted data (also when Terzaghi weights are
                   used for the density itself).
``robin_jowett``   k = 2 (1 + n / sigma^2) (Robin & Jowett 1986; Vollmer's
                   1995 "exponential Kamb"), sigma as for the Kamb method.

Expected kernel values under a uniform distribution (|c| ~ U(0, 1)):
    fisher: (1 - e^-k) / k     cosine: 1 / (m + 1)     cone(theta): 1 - cos(theta)
"""
from __future__ import annotations

from dataclasses import dataclass

import functools

import numpy as np

from ..i18n import N_  # labels translated where shown
from .orientation import normalize

__all__ = [
    "METHODS",
    "K_RULES",
    "diggle_fisher_k",
    "robin_jowett_k",
    "fibonacci_hemisphere",
    "DensityResult",
    "density",
    "counting_cone_from_area",
    "kernel_scale_deg",
    "grid_spacing_deg",
    "nodes_for_scale",
]

METHODS = {
    "fisher": "Fisher (exponential) kernel",
    "cosine": "Cosine sums",
    "cone_area": "Counting cone - % area",
    "cone_angle": "Counting cone - angle",
    "kamb": "Kamb (sigma)",
    "dips_fisher": "Fisher, DIPS (Diederichs 1990; uses cone area)",
}

_CHUNK_ELEMENTS = 4_000_000  # max nodes*data entries held in memory at once
# Fisher and cosine kernels: pairs contributing less than this fraction of a
# datum's expected kernel value are skipped (the density changes by less than
# this, in MUD); the counting cones, Kamb and DIPS kernels are exactly zero
# beyond their angle, so their results are exact.
TRUNCATION = 1e-7


def _power(m: float):
    """|c|^m; integer exponents by repeated squaring (much faster than pow)."""
    if float(m).is_integer() and 0 < m <= 1024:
        m = int(m)

        def f(c):
            out, base, e = None, c, m
            while e:
                if e & 1:
                    out = base.copy() if out is None else out * base
                e >>= 1
                if e:
                    base = base * base
            return out
        return f
    return lambda c: c ** m

K_RULES = {
    "diggle_fisher": N_("Diggle & Fisher (1985) cross-validation"),
    "robin_jowett": N_("Robin & Jowett (1986), k = 2(1 + n/σ²)"),
}
DIGGLE_FISHER_MAX_N = 3000  # the n x n matrix of |cos| is kept in memory (72 MB)
_DF_CACHE: dict = {}


def robin_jowett_k(n: float, sigma: float) -> float:
    """k = 2 (1 + n / sigma^2): the exponential kernel equivalent of a Kamb
    counting cone for ``sigma`` standard deviations (Robin & Jowett 1986)."""
    if n <= 0 or sigma <= 0:
        raise ValueError("Robin & Jowett's k needs n > 0 and sigma > 0")
    return 2.0 * (1.0 + n / sigma ** 2)


def diggle_fisher_k(vectors: np.ndarray, k_min: float = 0.05, k_max: float = 5000.0) -> float:
    """Fisher-kernel k by likelihood cross-validation (Diggle & Fisher 1985).

    Maximises sum_i log( 1/(n-1) sum_{j != i} C(k) exp(k |v_i . v_j|) ),
    C(k) = k / (4 pi sinh k), over log k: a coarse scan, then golden-section
    search around the best point. Same objective as auttitude's
    ``SphericalGrid.optimize_k`` (OpenStereo 2's automatic k); no scipy.
    """
    v = normalize(np.asarray(vectors, float))
    n = len(v)
    if n < 3:
        raise ValueError("automatic k (Diggle & Fisher) needs at least 3 measurements")
    if n > DIGGLE_FISHER_MAX_N:
        raise ValueError(f"automatic k (Diggle & Fisher) is limited to {DIGGLE_FISHER_MAX_N} measurements "
                         f"(this dataset has {n}); use Robin & Jowett's rule or a fixed k")
    key = (v.shape, hash(v.tobytes()))
    if key in _DF_CACHE:
        return _DF_CACHE[key]
    c = np.abs(np.clip(v @ v.T, -1.0, 1.0)) - 1.0
    np.fill_diagonal(c, -np.inf)  # leave one out: exp(-inf) = 0

    def neg_loglik(logk: float) -> float:
        k = float(np.exp(logk))
        log_c = np.log(k) - np.log(4.0 * np.pi) - (k + np.log1p(-np.exp(-2.0 * k)) - np.log(2.0))
        s = np.exp(k * c).sum(axis=1)  # kernel scaled by e^-k to avoid overflow
        if np.any(s <= 0.0):
            return np.inf
        return -float(np.sum(np.log(s) + k + log_c - np.log(n - 1.0)))

    xs = np.linspace(np.log(k_min), np.log(k_max), 25)
    ys = [neg_loglik(x) for x in xs]
    j = int(np.argmin(ys))
    lo, hi = xs[max(j - 1, 0)], xs[min(j + 1, len(xs) - 1)]
    g = (np.sqrt(5.0) - 1.0) / 2.0
    a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    fa, fb = neg_loglik(a), neg_loglik(b)
    while hi - lo > 1e-3:  # k to 0.1 %
        if fa < fb:
            hi, b, fb = b, a, fa
            a = hi - g * (hi - lo)
            fa = neg_loglik(a)
        else:
            lo, a, fa = a, b, fb
            b = lo + g * (hi - lo)
            fb = neg_loglik(b)
    k = float(np.exp((lo + hi) / 2.0))
    _DF_CACHE[key] = k
    return k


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


def grid_spacing_deg(n_nodes: int) -> float:
    """Typical distance between nodes of an ``n_nodes`` hemisphere grid (deg):
    the side of the area per node, sqrt(2 pi / n)."""
    return float(np.degrees(np.sqrt(2.0 * np.pi / n_nodes)))


def nodes_for_scale(scale_deg: float) -> int:
    """Fewest grid nodes whose spacing is at most ``scale_deg``."""
    return int(np.ceil(2.0 * np.pi / np.radians(scale_deg) ** 2))


def kernel_scale_deg(method: str, params: tuple, n: float) -> float:
    """Angular scale of a density kernel (deg), to compare with the grid
    spacing: 1/sqrt(k) for the Fisher kernel (its standard deviation; exp(k(c - 1))
    ~ exp(-k theta^2 / 2)), 1/sqrt(m) for cosine sums, and the cone radius for
    the counting cones, Kamb and the DIPS kernel. ``params`` as in
    :class:`DensityResult`; ``n`` = number of data (for Kamb).

    When the grid spacing exceeds this scale, a narrow peak falling between
    nodes is underestimated by 20 % or more (k = 1000 on 2000 nodes: down to
    about half) - a36 test report, A. Endlein."""
    if method in ("fisher", "cosine"):
        return float(np.degrees(1.0 / np.sqrt(params[0])))
    if method in ("cone_area", "dips_fisher"):
        return counting_cone_from_area(params[0] / 100.0)
    if method == "cone_angle":
        return float(params[0])
    if method == "kamb":
        s2 = params[0] ** 2
        return float(np.degrees(np.arccos(1.0 - s2 / (n + s2))))
    raise ValueError(f"unknown density method {method!r}")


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


def _kernel_sum(nodes: np.ndarray, data: np.ndarray, kernel, weights=None, max_angle: float | None = None
                ) -> np.ndarray:
    """Sum over the data of ``kernel(|node . datum|)`` at each node.

    ``max_angle`` (deg): the kernel is zero (or negligible, see ``density``)
    beyond this angle, so only nearby pairs are evaluated
    (:func:`_kernel_sum_local`); None evaluates every pair."""
    if max_angle is not None and max_angle < LOCAL_MAX_ANGLE and len(data) * len(nodes) > LOCAL_MIN_PAIRS:
        return _kernel_sum_local(nodes, data, kernel, weights, max_angle)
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


LOCAL_MAX_ANGLE = 60.0  # deg: beyond this, evaluating every pair is as fast
LOCAL_MIN_PAIRS = 2_000_000  # small problems: every pair (no bookkeeping)
_N_CELLS = 600  # cells (whole sphere) used to find nearby pairs


def _fibonacci_sphere(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    z = 1.0 - 2.0 * i / n
    r = np.sqrt(1.0 - z * z)
    phi = np.pi * (3.0 - np.sqrt(5.0)) * i
    return np.stack((r * np.cos(phi), r * np.sin(phi), z), axis=1)


def _assign(points: np.ndarray, centres: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nearest centre of each point and, per centre, the largest angle (rad)
    to a point assigned to it (0 for empty cells)."""
    cell = np.empty(len(points), int)
    best = np.empty(len(points))
    step = max(1, _CHUNK_ELEMENTS // len(centres))
    for s0 in range(0, len(points), step):
        c = points[s0:s0 + step] @ centres.T
        cell[s0:s0 + step] = np.argmax(c, axis=1)
        best[s0:s0 + step] = c[np.arange(len(c)), cell[s0:s0 + step]]
    radius = np.zeros(len(centres))
    np.maximum.at(radius, cell, np.arccos(np.clip(best, -1.0, 1.0)))
    return cell, radius


def _kernel_sum_local(nodes, data, kernel, weights, max_angle) -> np.ndarray:
    """``_kernel_sum`` evaluating only pairs closer than ``max_angle``.

    The axial data are put on the whole sphere (each datum and its antipode)
    and grouped, like the nodes, by the nearest of ``_N_CELLS`` quasi-uniform
    cell centres. For the nodes of one cell, only the data of cells whose
    centres are within max_angle + both cell radii can be closer than
    max_angle, and only those are evaluated. As max_angle < 90 deg, at most
    one of a datum and its antipode is within reach of a node, so the sum
    equals the axial one, sum kernel(|node . datum|)."""
    full = np.vstack((data, -data))
    w = None if weights is None else np.concatenate((weights, weights))
    centres = _fibonacci_sphere(_N_CELLS)
    dcell, drad = _assign(full, centres)
    ncell, nrad = _assign(nodes, centres)
    order = np.argsort(dcell, kind="stable")
    starts = np.searchsorted(dcell[order], np.arange(_N_CELLS + 1))
    centre_angle = np.arccos(np.clip(centres @ centres.T, -1.0, 1.0))
    reach = np.radians(max_angle) + 1e-9
    cos_cut = np.cos(reach)
    out = np.zeros(len(nodes))
    for g in np.unique(ncell):
        rows = np.flatnonzero(ncell == g)
        near = np.flatnonzero(centre_angle[g] <= reach + nrad[g] + drad)
        idx = np.concatenate([order[starts[b]:starts[b + 1]] for b in near]) if len(near) else order[:0]
        if len(idx) == 0:
            continue
        c = nodes[rows] @ full[idx].T
        np.clip(c, 0.0, 1.0, out=c)
        val = np.where(c > cos_cut, kernel(c), 0.0)
        out[rows] = val.sum(axis=1) if w is None else val @ w[idx]
    return out


def density(
    data: np.ndarray,
    method: str,
    n_nodes: int,
    *,
    k: float | str | None = None,
    exponent: float | None = None,
    area_percent: float | None = None,
    angle_deg: float | None = None,
    sigma: float | None = None,
    weights: np.ndarray | None = None,
) -> DensityResult:
    """Evaluate the density of axial unit vectors ``data`` (N, 3).

    The parameter required by ``method`` must be given explicitly. For
    ``fisher``, ``k`` may be a rule of ``K_RULES`` (``robin_jowett`` also
    needs ``sigma``); the k used is the first entry of ``params``.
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
        rule = None
        if isinstance(k, str):
            rule = k
            if rule == "diggle_fisher":
                k = diggle_fisher_k(data)
            elif rule == "robin_jowett":
                if sigma is None:
                    raise ValueError("Robin & Jowett's k needs sigma")
                k = robin_jowett_k(n, sigma)
            else:
                raise ValueError(f"unknown rule for k {rule!r}; choose from {list(K_RULES)}")
        if k is None or k <= 0:
            raise ValueError("fisher method needs k > 0")
        expected = (1.0 - np.exp(-k)) / k
        # pairs whose kernel is below TRUNCATION x a datum's expected value are
        # skipped: the density changes by less than TRUNCATION (in MUD)
        cut = 1.0 + np.log(TRUNCATION * expected) / k
        counts = _kernel_sum(nodes, data, lambda c: np.exp(k * (c - 1.0)), weights,
                             max_angle=float(np.degrees(np.arccos(cut))) if cut > -1.0 else None)
        values = counts / (n * expected)
        units, params = "MUD", ((k,) if rule is None else (k, rule))
    elif method == "cosine":
        if exponent is None or exponent <= 0:
            raise ValueError("cosine method needs exponent > 0")
        cut = (TRUNCATION / (exponent + 1.0)) ** (1.0 / exponent)  # as for fisher
        counts = _kernel_sum(nodes, data, _power(exponent), weights, max_angle=float(np.degrees(np.arccos(cut))))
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
        counts = _kernel_sum(nodes, data, lambda c: (c >= cos_a).astype(float), weights, max_angle=angle)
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

        counts = _kernel_sum(nodes, data, kernel, weights, max_angle=float(xi_tab[-1]))
        values = counts / (n * (1.0 - np.cos(np.radians(angle))))  # MUD (= % per 1 % area for 1 %)
        units, params = "MUD", (area_percent, K)
    elif method == "kamb":
        if sigma is None or sigma <= 0:
            raise ValueError("kamb method needs sigma > 0")
        area = sigma ** 2 / (n + sigma ** 2)
        cos_a = 1.0 - area
        counts = _kernel_sum(nodes, data, lambda c: (c >= cos_a).astype(float), weights,
                             max_angle=float(np.degrees(np.arccos(cos_a))))
        std = np.sqrt(n * area * (1.0 - area))
        values = counts / std
        units, params = "sigma", (sigma,)
    else:
        raise ValueError(f"unknown density method {method!r}; choose from {list(METHODS)}")

    assert values.shape == (nodes.shape[0],)
    return DensityResult(nodes, values, counts, units, method, params)
