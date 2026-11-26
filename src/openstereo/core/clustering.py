"""Automatic grouping of orientation data into sets (families): k-means on
axial data (no Qt, no matplotlib).

Orientations are axes: v and -v are the same measurement (poles of planes,
lines). The distance between two axes is the acute angle between them,
theta = arccos|u . v|. Groups are formed so as to minimise the dispersion

    W = sum over measurements of sin^2(theta to the centre of its group),

whose minimiser for a given group is the dominant eigenvector of the group's
orientation tensor sum(v v^T) (the mean axis of the eigen statistics of the
base program); each measurement goes to the centre at the smallest angle.
This is the spherical k-means for axial data, with hard memberships.

Runs are reproducible: the seed is explicit, the best (smallest W) of
``n_init`` starts (k-means++ seeding) is kept, and groups are numbered by
decreasing size.

Number of sets (``suggest_k``): the gap statistic (Tibshirani, Walther &
Hastie 2001), which compares log W of the data with its expectation for axes
uniform on the sphere, for k = 1, 2, ...; unlike the silhouette it can answer
k = 1, and it tells "no preferred orientation" (no k with a gap above 3
standard errors) from "one set". Checked on synthetic data, 50 samples per
case (sets with normal deviations about their centre, close to Fisher):
uniform axes, n = 60 and 300 -> k = 1 in 50 and 49 (flagged ``uniform`` in
50 and 41); one set, n = 200 / 100 -> 1 in 40 / 45 (otherwise 2); two sets of
unequal spread -> 2 in 43 (otherwise 3); four sets of 10 measurements -> 4 in
44; three mutually orthogonal sets (isotropic eigenvalues) -> 3. So the
uniform reference tends to split one concentrated set in two (about 1 time in
5); a Watson mixture with BIC would decide k = 1 better. Other limits: a set
with a flat top (uniform within a cone, rare in field data) is split into 3-6;
a set made of a small fraction of the measurements over a uniform background
is reported as one set (k-means has no background group). The paper's
alternative reference (uniform over the principal-axes box of the data, here
in equal-area coordinates) fixed the flat top but found four small sets only
half of the time and doubled the time, so it was not kept.
A girdle (measurements spread along a
great circle, e.g. poles of folded bedding) has no natural number of sets:
``suggest_k`` flags it. These are guides, not tests - the number of sets in a
rock mass is a geological decision.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .orientation import normalize, to_lower_hemisphere

__all__ = ["AxialClusters", "KSuggestion", "axial_kmeans", "girdle_check", "silhouette", "suggest_k"]


@dataclass(frozen=True)
class AxialClusters:
    labels: np.ndarray  # (n,) group of each measurement, 0 = largest
    centers: np.ndarray  # (k, 3) mean axes, lower hemisphere
    sizes: np.ndarray  # (k,)
    mean_angle: np.ndarray  # (k,) mean angle (deg) of the members to their centre
    total_angle: float  # mean angle (deg) of all measurements to their centres
    dispersion: float  # W = sum of sin^2 of the angles to the centres (the minimised quantity)
    n_iter: int  # iterations of the best start


@dataclass(frozen=True)
class KSuggestion:
    k: int  # suggested number of sets (1 = one set, or no preferred orientation: see ``uniform``)
    uniform: bool  # no k with a gap above 3 standard errors of the uniform reference: no preferred orientation (k = 1)
    girdle: bool  # measurements spread along a great circle (see girdle_check)
    girdle_axis: np.ndarray  # (3,) pole of the best-fit great circle (beta axis), lower hemisphere
    gap: dict  # {k: gap statistic}
    gap_se: dict  # {k: s_k, standard error of the reference, sd * sqrt(1 + 1/B)}
    n_used: int  # measurements used (a seeded sample when there are more than max_points)


def _axes(v) -> np.ndarray:
    v = np.asarray(v, float)
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError("axial clustering needs an (n, 3) array of unit vectors")
    return normalize(v)


def _angles(v: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """(n, k) acute angles (deg) between axes and centres."""
    return np.degrees(np.arccos(np.clip(np.abs(v @ centers.T), 0.0, 1.0)))


def _center(v: np.ndarray) -> np.ndarray:
    """Dominant eigenvector of the orientation tensor, lower hemisphere."""
    _, vec = np.linalg.eigh(v.T @ v)
    return to_lower_hemisphere(vec[:, -1])


def _seed_centers(v: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k-means++ seeding with sin^2 of the angle as the distance."""
    centers = [v[rng.integers(len(v))]]
    for _ in range(1, k):
        d2 = np.min(1.0 - (v @ np.array(centers).T) ** 2, axis=1).clip(0.0)
        if d2.sum() <= 0.0:  # all remaining points coincide with a centre
            centers.append(v[rng.integers(len(v))])
        else:
            centers.append(v[rng.choice(len(v), p=d2 / d2.sum())])
    return to_lower_hemisphere(np.array(centers))


def _run(v: np.ndarray, k: int, rng: np.random.Generator, max_iter: int):
    centers = _seed_centers(v, k, rng)
    labels = np.full(len(v), -1)
    for it in range(1, max_iter + 1):
        cos2 = (v @ centers.T) ** 2
        new = cos2.argmax(axis=1)
        for j in range(k):  # an empty group takes the point farthest from its centre
            if not (new == j).any():
                far = int(cos2[np.arange(len(v)), new].argmin())
                new[far] = j
                cos2[far, j] = 1.0
        if np.array_equal(new, labels):
            break
        labels = new
        centers = np.array([_center(v[labels == j]) for j in range(k)])
    w = float((1.0 - (v @ centers.T)[np.arange(len(v)), labels] ** 2).clip(0.0).sum())
    return labels, centers, w, it


def axial_kmeans(v, k: int, seed: int, n_init: int = 20, max_iter: int = 100) -> AxialClusters:
    """Group axes ``v`` (n, 3) into ``k`` sets; ``seed`` makes the run reproducible."""
    v = _axes(v)
    if not 1 <= k <= len(v):
        raise ValueError(f"the number of sets must be between 1 and the number of measurements ({len(v)}), got {k}")
    if n_init < 1 or max_iter < 1:
        raise ValueError("n_init and max_iter must be at least 1")
    rng = np.random.default_rng(seed)
    labels, centers, w, n_iter = min((_run(v, k, rng, max_iter) for _ in range(n_init)), key=lambda r: r[2])
    order = np.argsort(-np.bincount(labels, minlength=k), kind="stable")  # largest first
    rank = np.empty(k, int)
    rank[order] = np.arange(k)
    labels, centers = rank[labels], centers[order]
    ang = _angles(v, centers)[np.arange(len(v)), labels]
    sizes = np.bincount(labels, minlength=k)
    mean_angle = np.array([ang[labels == j].mean() for j in range(k)])
    return AxialClusters(labels, centers, sizes, mean_angle, float(ang.mean()), w, n_iter)


def silhouette(v, labels, max_points: int = 3000, seed: int = 0) -> float:
    """Mean silhouette (Rousseeuw 1987) with the angle between axes as the
    distance: from -1 to 1, higher = better separated groups. More than
    ``max_points`` measurements are subsampled (seeded). Defined for two or
    more groups only, so it cannot say that there is a single set (or none):
    ``suggest_k`` uses the gap statistic instead."""
    v = _axes(v)
    labels = np.asarray(labels)
    if len(labels) != len(v):
        raise ValueError("labels and vectors differ in length")
    groups = np.unique(labels)
    if len(groups) < 2:
        raise ValueError("the silhouette needs at least two groups")
    if len(v) > max_points:
        pick = np.sort(np.random.default_rng(seed).choice(len(v), max_points, replace=False))
        v, labels = v[pick], labels[pick]
        groups = np.unique(labels)
        if len(groups) < 2:
            raise ValueError("the sample has fewer than two groups")
    d = np.degrees(np.arccos(np.clip(np.abs(v @ v.T), 0.0, 1.0)))
    s = np.zeros(len(v))
    own_n = np.array([(labels == g).sum() for g in labels])
    for g in groups:
        m = labels == g
        others = [d[:, labels == h].mean(axis=1) for h in groups if h != g]
        b = np.min(others, axis=0)
        a = d[:, m].sum(axis=1) / np.maximum(m.sum() - 1, 1)
        den = np.maximum(a, b)
        sg = np.where(den > 0, (b - a) / np.where(den > 0, den, 1.0), 0.0)
        s[m] = sg[m]
    s[own_n == 1] = 0.0  # Rousseeuw: a singleton group scores 0
    return float(s.mean())


def girdle_check(v, max_plane_dispersion: float = 0.05, bin_deg: float = 10.0,
                 min_occupied: float = 0.75) -> tuple[bool, np.ndarray]:
    """(is_girdle, beta axis): the axes lie near one great circle (mean sin^2 of
    their angle to the best-fit plane, the smallest normalised eigenvalue,
    below ``max_plane_dispersion``: about 13 deg) *and* fill it without large
    empty arcs (at least ``min_occupied`` of the ``bin_deg`` bins along the
    half circle hold a quarter of the expected count). Two or three distinct
    sets also lie near a great circle, but leave most of it empty. This is a
    heuristic warning, not a test."""
    v = _axes(v)
    n = len(v)
    val, vec = np.linalg.eigh(v.T @ v / n)
    beta = to_lower_hemisphere(vec[:, 0])
    if val[0] > max_plane_dispersion:
        return False, beta
    a, b = vec[:, 2], vec[:, 1]
    ang = np.degrees(np.arctan2(v @ b, v @ a)) % 180.0  # position along the circle; axes: 0-180
    nbins = int(round(180.0 / bin_deg))
    counts = np.bincount(np.minimum((ang / (180.0 / nbins)).astype(int), nbins - 1), minlength=nbins)
    occupied = (counts >= max(1.0, 0.25 * n / nbins)).sum()
    return bool(occupied >= min_occupied * nbins), beta


def _uniform_axes(n: int, rng: np.random.Generator) -> np.ndarray:
    x = rng.normal(size=(n, 3))
    return x / np.linalg.norm(x, axis=1)[:, None]


def _gap(v: np.ndarray, refs: list, ks, seed: int, n_init: int) -> tuple[dict, dict]:
    gap, se = {}, {}
    for k in ks:
        log_w = np.log(max(axial_kmeans(v, k, seed, n_init).dispersion, 1e-12))
        log_ref = np.array([np.log(max(axial_kmeans(r, k, seed, n_init).dispersion, 1e-12)) for r in refs])
        gap[k] = float(log_ref.mean() - log_w)
        se[k] = float(log_ref.std() * np.sqrt(1.0 + 1.0 / len(refs)))
    return gap, se


def suggest_k(v, k_max: int, seed: int, n_refs: int = 10, n_init: int = 5,
              max_points: int = 2000) -> KSuggestion:
    """Number of sets (1..k_max) by the gap statistic (Tibshirani et al. 2001):
    Gap(k) = mean_b log W*_kb - log W_k over ``n_refs`` samples of the same
    size of axes uniform on the sphere; the smallest k with
    Gap(k) >= Gap(k+1) - s_(k+1). ``uniform`` when no k has a gap above 3
    standard errors (3, not 2: up to k_max + 1 values of k are compared; with
    2, uniform data passed about 1 time in 3). More than ``max_points``
    measurements are subsampled (seeded)."""
    v = _axes(v)
    rng = np.random.default_rng(seed)
    if len(v) > max_points:
        v = v[np.sort(rng.choice(len(v), max_points, replace=False))]
    n = len(v)
    k_max = min(k_max, n - 1)
    if k_max < 1:
        raise ValueError("at least 2 measurements are needed to suggest a number of sets")
    if n_refs < 2:
        raise ValueError("the gap statistic needs at least 2 reference samples")
    ks = list(range(1, min(k_max + 1, n) + 1))
    gap, se = _gap(v, [_uniform_axes(n, rng) for _ in range(n_refs)], ks, seed, n_init)
    best = min(next((k for k in ks[:-1] if gap[k] >= gap[k + 1] - se[k + 1]), ks[-1]), k_max)
    keep = [k for k in ks if k <= k_max]
    uniform = all(gap[k] < 3.0 * se[k] for k in keep)
    if uniform:
        best = 1
    girdle, beta = girdle_check(v)
    return KSuggestion(best, uniform, girdle, beta, {k: gap[k] for k in keep}, {k: se[k] for k in keep}, n)
