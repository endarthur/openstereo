"""Automatic grouping of orientation data into sets (families): k-means on
axial data (no Qt, no matplotlib).

Orientations are axes: v and -v are the same measurement (poles of planes,
lines). The distance between two axes is the acute angle between them,
arccos|u . v|, and the centre of a group is the dominant eigenvector of its
orientation tensor sum(v v^T) - the axis that maximises sum |u . v| (the same
mean axis as the Fisher/eigen statistics of the base program). This is the
"spherical k-means" for axial data, close to the clustering of Dips (after
Shanley & Mahtab 1976) but with hard memberships.

Runs are reproducible: the seed is explicit, the best of ``n_init`` starts
(k-means++ seeding) is kept, and groups are numbered by decreasing size.
``silhouette`` and ``suggest_k`` help to choose the number of groups; they are
guides, not tests - the number of sets in a rock mass is a geological decision.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .orientation import normalize, to_lower_hemisphere

__all__ = ["AxialClusters", "axial_kmeans", "silhouette", "suggest_k"]


@dataclass(frozen=True)
class AxialClusters:
    labels: np.ndarray  # (n,) group of each measurement, 0 = largest
    centers: np.ndarray  # (k, 3) mean axes, lower hemisphere
    sizes: np.ndarray  # (k,)
    mean_angle: np.ndarray  # (k,) mean angle (deg) of the members to their centre
    total_angle: float  # mean angle (deg) of all measurements to their centres
    n_iter: int  # iterations of the best start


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
    """k-means++ seeding with the squared angle as distance."""
    centers = [v[rng.integers(len(v))]]
    for _ in range(1, k):
        d2 = np.min(_angles(v, np.array(centers)), axis=1) ** 2
        if d2.sum() <= 0.0:  # all remaining points coincide with a centre
            centers.append(v[rng.integers(len(v))])
        else:
            centers.append(v[rng.choice(len(v), p=d2 / d2.sum())])
    return to_lower_hemisphere(np.array(centers))


def _run(v: np.ndarray, k: int, rng: np.random.Generator, max_iter: int):
    centers = _seed_centers(v, k, rng)
    labels = np.full(len(v), -1)
    for it in range(1, max_iter + 1):
        ang = _angles(v, centers)
        new = ang.argmin(axis=1)
        for j in range(k):  # an empty group takes the point farthest from its centre
            if not (new == j).any():
                far = int(ang[np.arange(len(v)), new].argmax())
                new[far] = j
                ang[far, j] = 0.0
        if np.array_equal(new, labels):
            break
        labels = new
        centers = np.array([_center(v[labels == j]) for j in range(k)])
    ang = _angles(v, centers)
    return labels, centers, float(ang[np.arange(len(v)), labels].mean()), it


def axial_kmeans(v, k: int, seed: int, n_init: int = 20, max_iter: int = 100) -> AxialClusters:
    """Group axes ``v`` (n, 3) into ``k`` sets; ``seed`` makes the run reproducible."""
    v = _axes(v)
    if not 1 <= k <= len(v):
        raise ValueError(f"the number of sets must be between 1 and the number of measurements ({len(v)}), got {k}")
    if n_init < 1 or max_iter < 1:
        raise ValueError("n_init and max_iter must be at least 1")
    rng = np.random.default_rng(seed)
    best = min((_run(v, k, rng, max_iter) for _ in range(n_init)), key=lambda r: r[2])
    labels, centers, total, n_iter = best
    order = np.argsort(-np.bincount(labels, minlength=k), kind="stable")  # largest first
    rank = np.empty(k, int)
    rank[order] = np.arange(k)
    labels, centers = rank[labels], centers[order]
    ang = _angles(v, centers)[np.arange(len(v)), labels]
    sizes = np.bincount(labels, minlength=k)
    mean_angle = np.array([ang[labels == j].mean() for j in range(k)])
    return AxialClusters(labels, centers, sizes, mean_angle, total, n_iter)


def silhouette(v, labels, max_points: int = 3000, seed: int = 0) -> float:
    """Mean silhouette (Rousseeuw 1987) with the angle between axes as the
    distance: from -1 to 1, higher = better separated groups. More than
    ``max_points`` measurements are subsampled (seeded)."""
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


def suggest_k(v, k_max: int, seed: int, n_init: int = 10) -> tuple[int, dict]:
    """Number of sets (2..k_max) with the highest mean silhouette, and the
    silhouette of every k tried."""
    v = _axes(v)
    k_max = min(k_max, len(v) - 1)
    if k_max < 2:
        raise ValueError("at least 3 measurements are needed to compare numbers of sets")
    scores = {k: silhouette(v, axial_kmeans(v, k, seed, n_init).labels, seed=seed) for k in range(2, k_max + 1)}
    return max(scores, key=scores.get), scores
