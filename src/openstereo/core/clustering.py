"""Automatic grouping of orientation data into sets (families): k-means and
Watson mixtures on axial data (no Qt, no matplotlib).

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

Sets with a background (``watson_mixture``, used by the interface): a
mixture of k Watson (bipolar) distributions and a uniform component for
scattered measurements, fitted by EM; it also estimates how concentrated
each set is (kappa) and leaves measurements that belong to no set apart.

Fuzzy k-means (``fuzzy_kmeans``; Hammah & Curran 1998): every measurement
belongs to every set in some degree; low largest memberships mark the
measurements between sets.

Measurement weights (all three methods): ``terzaghi_weights`` for planes
sampled along a scanline or borehole (Terzaghi 1965), normalised to mean 1.

Number of sets (``suggest_k``): the k of smallest BIC among those mixtures,
k = 0 (uniform alone) meaning no preferred orientation. Checked on synthetic
data, 50 samples per case (sets with normal deviations about their centre,
close to Watson): uniform axes, n = 60 and 300 -> 0 in 50 and 49; one set,
n = 100 / 200, concentrated or diffuse -> 1 in 50 each; two sets of unequal
spread -> 2 in 50; three sets 60/40/30 -> 3 in 50; three mutually
orthogonal sets -> 3 in 50; four sets of 10 measurements -> 4 in 49; one set
of 30 over 270 uniform axes -> 1 in 49; one or three tight sets read to the
whole degree (repeated readings) -> 1 / 3 in 50. The gap statistic
(Tibshirani, Walther & Hastie 2001), used in 3.0.0a48, split one set in two
about 1 time in 5 and could not tell a set over a scattered background.
Limits: a set with a flat top (uniform within a cone, rare in field data)
is not Watson-shaped and is split into 2-6 in half (15 deg cone) to nearly
all (40 deg) of the samples; a girdle
(measurements spread along a great circle, e.g. poles of folded bedding) has
no natural number of sets and takes as many as allowed, so ``suggest_k``
flags it. These are guides, not tests - the number of sets in a rock mass is
a geological decision.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .orientation import normalize, to_lower_hemisphere

__all__ = ["AxialClusters", "FuzzyClusters", "KSuggestion", "WatsonMixture", "axial_kmeans", "fuzzy_kmeans",
           "girdle_check", "silhouette", "suggest_k", "terzaghi_weights", "watson_mixture"]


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
    k: int  # suggested number of sets; 0 = no preferred orientation (the uniform distribution fits best)
    girdle: bool  # measurements spread along a great circle (see girdle_check)
    girdle_axis: np.ndarray  # (3,) pole of the best-fit great circle (beta axis), lower hemisphere
    bic: dict  # {k: BIC of the Watson mixture with k sets and a uniform background}
    background: float  # mixing proportion of the uniform background in the suggested model
    n_used: int  # measurements used (a seeded sample when there are more than max_points)


def _axes(v) -> np.ndarray:
    v = np.asarray(v, float)
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError("axial clustering needs an (n, 3) array of unit vectors")
    return normalize(v)


def _weights(weights, n: int) -> np.ndarray:
    """Measurement weights normalised to mean 1 (None = all equal), so that
    weighted sums keep the scale of counts."""
    if weights is None:
        return np.ones(n)
    w = np.asarray(weights, float)
    if w.shape != (n,):
        raise ValueError(f"{n} measurements but {w.size} weights")
    if not np.all(np.isfinite(w)) or (w <= 0).any():
        raise ValueError("weights must be positive and finite")
    return w / w.mean()


def terzaghi_weights(poles, line, max_weight: float = 10.0) -> np.ndarray:
    """Terzaghi (1965) weights for planes sampled along a line (scanline,
    borehole): a plane at angle delta between its pole and the line is
    crossed with probability proportional to |cos delta|, so it counts
    1 / |cos delta|. Capped at ``max_weight`` (10: delta up to 84.3 deg),
    since planes nearly parallel to the line are hardly sampled at all and
    their weight would be unbounded (Priest 1993). ``poles``: (n, 3) unit
    poles; ``line``: unit vector of the sampling line."""
    if not max_weight >= 1.0:
        raise ValueError("the maximum Terzaghi weight must be at least 1")
    c = np.abs(_axes(poles) @ normalize(np.asarray(line, float)))
    return 1.0 / np.maximum(c, 1.0 / max_weight)


def _angles(v: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """(n, k) acute angles (deg) between axes and centres."""
    return np.degrees(np.arccos(np.clip(np.abs(v @ centers.T), 0.0, 1.0)))


def _center(v: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Dominant eigenvector of the weighted orientation tensor, lower hemisphere."""
    _, vec = np.linalg.eigh((v * w[:, None]).T @ v)
    return to_lower_hemisphere(vec[:, -1])


def _seed_centers(v: np.ndarray, k: int, rng: np.random.Generator, w: np.ndarray) -> np.ndarray:
    """k-means++ seeding with sin^2 of the angle as the distance (weighted)."""
    centers = [v[rng.choice(len(v), p=w / w.sum())]]
    for _ in range(1, k):
        d2 = np.min(1.0 - (v @ np.array(centers).T) ** 2, axis=1).clip(0.0) * w
        if d2.sum() <= 0.0:  # all remaining points coincide with a centre
            centers.append(v[rng.integers(len(v))])
        else:
            centers.append(v[rng.choice(len(v), p=d2 / d2.sum())])
    return to_lower_hemisphere(np.array(centers))


def _run(v: np.ndarray, k: int, rng: np.random.Generator, max_iter: int, w: np.ndarray):
    centers = _seed_centers(v, k, rng, w)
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
        centers = np.array([_center(v[labels == j], w[labels == j]) for j in range(k)])
    disp = float((w * (1.0 - (v @ centers.T)[np.arange(len(v)), labels] ** 2)).clip(0.0).sum())
    return labels, centers, disp, it


def axial_kmeans(v, k: int, seed: int, n_init: int = 20, max_iter: int = 100, weights=None) -> AxialClusters:
    """Group axes ``v`` (n, 3) into ``k`` sets; ``seed`` makes the run
    reproducible. ``weights`` (e.g. ``terzaghi_weights``) weigh each
    measurement in the centres and in W."""
    v = _axes(v)
    w = _weights(weights, len(v))
    if not 1 <= k <= len(v):
        raise ValueError(f"the number of sets must be between 1 and the number of measurements ({len(v)}), got {k}")
    if n_init < 1 or max_iter < 1:
        raise ValueError("n_init and max_iter must be at least 1")
    rng = np.random.default_rng(seed)
    labels, centers, disp, n_iter = min((_run(v, k, rng, max_iter, w) for _ in range(n_init)), key=lambda r: r[2])
    order = np.argsort(-np.bincount(labels, minlength=k), kind="stable")  # largest first
    rank = np.empty(k, int)
    rank[order] = np.arange(k)
    labels, centers = rank[labels], centers[order]
    ang = _angles(v, centers)[np.arange(len(v)), labels]
    sizes = np.bincount(labels, minlength=k)
    mean_angle = np.array([ang[labels == j].mean() for j in range(k)])
    return AxialClusters(labels, centers, sizes, mean_angle, float(ang.mean()), disp, n_iter)


def silhouette(v, labels, max_points: int = 3000, seed: int = 0) -> float:
    """Mean silhouette (Rousseeuw 1987) with the angle between axes as the
    distance: from -1 to 1, higher = better separated groups. More than
    ``max_points`` measurements are subsampled (seeded). Defined for two or
    more groups only, so it cannot say that there is a single set (or none):
    ``suggest_k`` uses Watson mixtures instead."""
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


# ---------------------------------------------------------------- Watson mixture
# Watson (bipolar) density on the sphere, for axes x and mean axis mu:
#     f(x) = exp(kappa (mu . x)^2) / (4 pi I(kappa)),  I(kappa) = int_0^1 exp(kappa t^2) dt
# (Mardia & Jupp 2000, sec. 9.4.2). log I: the power series sum kappa^n / (n! (2n+1))
# (positive terms, summed in log space) up to kappa = 200, and above it the
# asymptotic series I = e^kappa / (2 kappa) sum (2m-1)!! / (2 kappa)^m, both
# checked against numerical quadrature to 1e-11.
_TERMS = np.arange(400)
_LOG_FACT = np.cumsum(np.r_[0.0, np.log(np.arange(1, 400))])
_ASYMPTOTIC_FROM = 200.0
_DOUBLE_FACT = np.cumprod(np.r_[1.0, 2.0 * np.arange(1, 12) - 1.0])  # (2m-1)!!, m = 0..11


def _logsumexp(a: np.ndarray, axis: int = -1) -> np.ndarray:
    m = a.max(axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return (m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def _watson_log_i(kappa) -> np.ndarray:
    """log I(kappa) for kappa >= 0 (log of 4 pi times the normalising constant)."""
    k = np.atleast_1d(np.asarray(kappa, float))
    out = np.empty_like(k)
    small = k <= _ASYMPTOTIC_FROM
    ks = np.maximum(k[small], 1e-300)[:, None]
    out[small] = _logsumexp(_TERMS * np.log(ks) - _LOG_FACT - np.log(2 * _TERMS + 1))
    kb = k[~small][:, None]
    out[~small] = kb[:, 0] - np.log(2 * kb[:, 0]) + np.log((_DOUBLE_FACT / (2 * kb) ** np.arange(12)).sum(1))
    return out


def _watson_mean_cos2(kappa) -> np.ndarray:
    """A(kappa) = E[(mu . x)^2] = d log I / d kappa, from 1/3 (kappa = 0) to 1."""
    k = np.atleast_1d(np.asarray(kappa, float))
    out = np.empty_like(k)
    small = k <= _ASYMPTOTIC_FROM
    ks = np.maximum(k[small], 1e-300)[:, None]
    base = _TERMS * np.log(ks) - _LOG_FACT
    out[small] = np.exp(_logsumexp(base - np.log(2 * _TERMS + 3)) - _logsumexp(base - np.log(2 * _TERMS + 1)))
    kb = k[~small][:, None]  # integration by parts: A = e^kappa / (2 kappa I) - 1 / (2 kappa)
    out[~small] = 1.0 / (_DOUBLE_FACT / (2 * kb) ** np.arange(12)).sum(1) - 1.0 / (2 * kb[:, 0])
    return out


# Maximum-likelihood kappa solves A(kappa) = largest eigenvalue of the (weighted)
# orientation tensor. A is tabulated once; log(1 - A) is close to linear in
# log kappa (A ~ 1 - 1/kappa for large kappa), so linear interpolation is accurate.
_TABLE_LOG_K = np.linspace(np.log(1e-6), np.log(1e6), 4001)
_TABLE_X = np.log1p(-_watson_mean_cos2(np.exp(_TABLE_LOG_K)))  # decreasing


def _watson_kappa(lam: np.ndarray, max_kappa: float) -> np.ndarray:
    x = np.log1p(-np.clip(lam, 1.0 / 3.0 + 1e-12, 1.0 - 1e-15))
    k = np.exp(np.interp(-x, -_TABLE_X, _TABLE_LOG_K))
    return np.minimum(k, max_kappa)


@dataclass(frozen=True)
class WatsonMixture:
    labels: np.ndarray  # (n,) set of each measurement, 0 = largest; -1 = background (fits the uniform part best)
    centers: np.ndarray  # (k, 3) mean axes, lower hemisphere
    kappas: np.ndarray  # (k,) Watson concentrations
    proportions: np.ndarray  # (k,) mixing proportions of the sets
    background: float  # mixing proportion of the uniform background
    sizes: np.ndarray  # (k,) measurements assigned to each set
    mean_angle: np.ndarray  # (k,) mean angle (deg) of the members to their set axis (nan for an empty set)
    loglik: float
    n_params: int  # 4k: per set an axis (2), kappa and a weight (the background weight closes the sum)
    bic: float  # -2 loglik + n_params ln n (smaller is better)
    n_iter: int  # EM iterations of the best start


def _e_step(v, mu, kappa, pi, pi0):
    """(log density of each measurement, posterior probabilities (n, k + 1), last column the background)."""
    log_c = -np.log(4.0 * np.pi)
    with np.errstate(divide="ignore"):
        lp = np.column_stack([np.log(pi) + kappa * (v @ mu.T) ** 2 - _watson_log_i(kappa),
                              np.full(len(v), np.log(pi0))]) + log_c
    tot = _logsumexp(lp, axis=1)
    return tot, np.exp(lp - tot[:, None])


def _em(v, w, mu, kappa, pi, pi0, max_kappa, max_iter, tol):
    """EM with measurement weights ``w`` (mean 1): weighted log-likelihood."""
    n, k = len(v), len(mu)
    outer = v[:, :, None] * v[:, None, :]  # (n, 3, 3)
    ll_old = -np.inf
    for it in range(1, max_iter + 1):
        tot, r = _e_step(v, mu, kappa, pi, pi0)
        ll = float(w @ tot)
        if ll - ll_old < tol * n:
            break
        ll_old = ll
        rw = r * w[:, None]
        nk = rw.sum(axis=0)
        pi, pi0 = nk[:k] / n, nk[k] / n
        val, vec = np.linalg.eigh(np.einsum("nj,nab->jab", rw[:, :k], outer) / np.maximum(nk[:k], 1e-300)[:, None, None])
        mu, kappa = vec[:, :, -1], _watson_kappa(val[:, -1], max_kappa)
    return mu, kappa, pi, pi0, ll, r, it


def _density_start(v: np.ndarray, w: np.ndarray, k: int, rng: np.random.Generator, radius_deg: float = 15.0,
                   max_ref: int = 2000):
    """Start at density peaks: the axis with most neighbours within
    ``radius_deg``, then the next one farther than twice that from those
    chosen, and so on (weighted counts on a seeded sample of at most ``max_ref``).
    Measurements within twice the radius of a peak start in its set, the rest
    in the background. k-means starts miss a small set over a scattered
    background, which this one finds."""
    pick = np.arange(len(v)) if len(v) <= max_ref else np.sort(rng.choice(len(v), max_ref, replace=False))
    ref = v[pick]
    cos2 = (ref @ ref.T) ** 2
    counts = (cos2 >= np.cos(np.radians(radius_deg)) ** 2) @ w[pick]
    far = np.cos(np.radians(2.0 * radius_deg)) ** 2
    free = np.ones(len(ref), bool)
    centers = []
    for _ in range(k):
        if free.any():
            i = int(np.flatnonzero(free)[counts[free].argmax()])
        else:  # peaks exhausted: the axis farthest from those chosen
            i = int(np.max((ref @ np.array(centers).T) ** 2, axis=1).argmin())
        centers.append(ref[i])
        free &= cos2[i] < far
    centers = np.array(centers)
    c2 = (v @ centers.T) ** 2
    labels = np.where(c2.max(axis=1) >= far, c2.argmax(axis=1), -1)
    return labels, centers


def _start_params(v, w, labels, centers, max_kappa):
    """EM start from hard groups (label -1 = background): centres as given,
    kappa from each group's (weighted) orientation tensor, proportions from
    the group sizes (at least 5 % for the background)."""
    n, k = len(v), len(centers)
    nk = np.bincount(labels[labels >= 0], weights=w[labels >= 0], minlength=k)
    lam = np.array([np.linalg.eigh((v[labels == j] * w[labels == j, None]).T @ v[labels == j] / nk[j])[0][-1]
                    if (labels == j).sum() >= 2 else 1.0 for j in range(k)])
    pi0 = max(0.05, 1.0 - nk.sum() / n)
    pi = np.maximum(nk, 1.0) / max(nk.sum(), 1.0) * (1.0 - pi0)
    return np.array(centers, float), _watson_kappa(lam, max_kappa), pi, pi0


def watson_mixture(v, k: int, seed: int, n_init: int = 5, min_size: float = 5.0,
                   min_spread_deg: float = 1.0, max_iter: int = 300, tol: float = 1e-6,
                   max_points: int = 5000, weights=None) -> WatsonMixture:
    """Mixture of ``k`` Watson (bipolar) distributions and a uniform background,
    fitted by EM (Peel, Whiten & McLachlan 2001, without the Kent shape; the
    uniform component follows the noise component of Banfield & Raftery 1993).
    Starts: density peaks (``_density_start``) and ``n_init`` axial k-means
    runs (seeded); the start of largest likelihood among those whose sets all
    have an expected size of at least ``min_size`` (for small datasets half of
    n / k, but never below 2) is kept: a set on a few repeated readings would
    otherwise win by an unbounded likelihood. Concentrations are capped at an
    rms angle of ``min_spread_deg`` (kappa = 1 / rms^2), the precision of
    compass readings. ``k = 0`` is the uniform distribution alone. Each measurement
    goes to the component of largest posterior probability; label -1 is the
    background. With more than ``max_points`` measurements the parameters are
    fitted on a seeded sample of that size and all measurements are then
    classified with them (likelihood and BIC of the whole dataset).
    ``weights`` (e.g. ``terzaghi_weights``, normalised to mean 1) weigh each
    measurement's log-likelihood: a weighted likelihood, so the BIC is an
    approximation that keeps n as the sample size."""
    v = _axes(v)
    n = len(v)
    wts = _weights(weights, n)
    if not 0 <= k <= n:
        raise ValueError(f"the number of sets must be between 0 and the number of measurements ({n}), got {k}")
    if n_init < 1 or max_iter < 1:
        raise ValueError("n_init and max_iter must be at least 1")
    if min_spread_deg <= 0:
        raise ValueError("min_spread_deg must be positive")
    if k == 0:
        ll = -n * np.log(4.0 * np.pi)  # the weights sum to n
        return WatsonMixture(np.full(n, -1), np.zeros((0, 3)), np.zeros(0), np.zeros(0), 1.0, np.zeros(0, int),
                             np.zeros(0), float(ll), 0, float(-2.0 * ll), 0)
    max_kappa = 1.0 / np.radians(min_spread_deg) ** 2
    min_size = min(min_size, max(2.0, 0.5 * n / k))
    rng = np.random.default_rng(seed)
    pick = np.arange(n) if n <= max_points else np.sort(rng.choice(n, max_points, replace=False))
    fit_v, fit_w = v[pick], _weights(wts[pick], len(pick))
    min_size *= len(fit_v) / n
    best = None
    starts = [_density_start(fit_v, fit_w, k, rng)] + [_run(fit_v, k, rng, 100, fit_w)[:2] for _ in range(n_init)]
    for labels, centers in starts:
        fit = _em(fit_v, fit_w, *_start_params(fit_v, fit_w, labels, centers, max_kappa), max_kappa, max_iter, tol)
        if fit[5][:, :k].sum(axis=0).min() >= min_size and (best is None or fit[4] > best[4]):
            best = fit
    if best is None:
        raise ValueError(f"no fit with {k} sets of at least {min_size * n / len(fit_v):g} measurements each; "
                         "try fewer sets")
    mu, kappa, pi, pi0, _, _, n_iter = best
    tot, r = _e_step(v, mu, kappa, pi, pi0)
    ll = float(wts @ tot)
    hard = r.argmax(axis=1)
    hard[hard == k] = -1
    order = np.lexsort((-pi, -np.bincount(hard[hard >= 0], minlength=k)))  # largest first
    rank = np.empty(k, int)
    rank[order] = np.arange(k)
    labels = np.where(hard >= 0, rank[np.maximum(hard, 0)], -1)
    mu, kappa, pi = to_lower_hemisphere(mu[order]), kappa[order], pi[order]
    sizes = np.bincount(labels[labels >= 0], minlength=k)
    ang = _angles(v, mu)
    mean_angle = np.array([ang[labels == j, j].mean() if sizes[j] else np.nan for j in range(k)])
    p = 4 * k
    return WatsonMixture(labels, mu, kappa, pi, float(pi0), sizes, mean_angle, ll, p, float(-2.0 * ll + p * np.log(n)),
                         n_iter)


def suggest_k(v, k_max: int, seed: int, n_init: int = 5, max_points: int = 2000, weights=None) -> KSuggestion:
    """Number of sets, 0..k_max: the Watson mixture with a uniform background
    (``watson_mixture``) of smallest BIC (Schwarz 1978); 0 = no preferred
    orientation. A k whose fit needs a set smaller than ``min_size`` is skipped.
    More than ``max_points`` measurements are subsampled (seeded). ``weights``
    as in ``watson_mixture``."""
    v = _axes(v)
    w = _weights(weights, len(v))
    rng = np.random.default_rng(seed)
    if len(v) > max_points:
        pick = np.sort(rng.choice(len(v), max_points, replace=False))
        v, w = v[pick], w[pick]
    n = len(v)
    if n < 2:
        raise ValueError("at least 2 measurements are needed to suggest a number of sets")
    if k_max < 1:
        raise ValueError("k_max must be at least 1")
    fits = {}
    for k in range(0, min(k_max, n) + 1):
        try:
            fits[k] = watson_mixture(v, k, seed, n_init, weights=w)
        except ValueError:  # no start with all sets large enough: this k is not a candidate
            continue
    best = min(fits, key=lambda k: fits[k].bic)
    girdle, beta = girdle_check(v)
    return KSuggestion(best, girdle, beta, {k: f.bic for k, f in fits.items()}, fits[best].background, n)


# ------------------------------------------------------------- fuzzy k-means
@dataclass(frozen=True)
class FuzzyClusters:
    labels: np.ndarray  # (n,) set of largest membership, 0 = largest; -1 = ambiguous (below min_membership)
    memberships: np.ndarray  # (n, k) degrees of membership, rows sum to 1
    centers: np.ndarray  # (k, 3) mean axes, lower hemisphere
    sizes: np.ndarray  # (k,) measurements assigned to each set (ambiguous ones excluded)
    mean_angle: np.ndarray  # (k,) mean angle (deg) of the members to their set axis (nan for an empty set)
    objective: float  # J = sum of w u^m sin^2(angle to the centre) (the minimised quantity)
    n_iter: int  # iterations of the best start


def _fuzzy_run(v, w, centers, m, max_iter, tol):
    j_old = np.inf
    outer = v[:, :, None] * v[:, None, :]
    for it in range(1, max_iter + 1):
        d2 = np.maximum(1.0 - (v @ centers.T) ** 2, 1e-12)
        u = d2 ** (-1.0 / (m - 1.0))
        u /= u.sum(axis=1, keepdims=True)
        um = u ** m
        obj = float(w @ (um * d2).sum(axis=1))
        if j_old - obj <= tol * abs(obj):
            break
        j_old = obj
        _, vec = np.linalg.eigh(np.einsum("nj,nab->jab", um * w[:, None], outer))
        centers = vec[:, :, -1]
    return u, centers, obj, it


def fuzzy_kmeans(v, k: int, seed: int, m: float = 2.0, n_init: int = 5, max_iter: int = 300, tol: float = 1e-9,
                 min_membership: float = 0.0, weights=None) -> FuzzyClusters:
    """Fuzzy k-means of axes (fuzzy c-means, Bezdek 1981, with the distance of
    Hammah & Curran 1998, d^2 = 1 - (u . v)^2 = sin^2 of the angle): each
    measurement has a degree of membership in every set,

        u_ij = 1 / sum_l (d_ij^2 / d_il^2)^(1 / (m - 1)),

    and each centre is the dominant eigenvector of the orientation tensor
    weighted by u^m (times the measurement ``weights``, e.g. Terzaghi). ``m``
    > 1 is the fuzziness (2 is the usual choice; close to 1 gives k-means).
    Starts: ``n_init`` axial k-means runs (seeded); the smallest J is kept.
    Each measurement goes to the set of largest membership; label -1 when that
    membership is below ``min_membership`` (ambiguous: between sets). Unlike
    the Watson mixture there is no background: every measurement belongs to
    the sets in some degree."""
    v = _axes(v)
    n = len(v)
    w = _weights(weights, n)
    if not 1 <= k <= n:
        raise ValueError(f"the number of sets must be between 1 and the number of measurements ({n}), got {k}")
    if not m > 1.0:
        raise ValueError("the fuzziness exponent m must be greater than 1")
    if n_init < 1 or max_iter < 1:
        raise ValueError("n_init and max_iter must be at least 1")
    if not 0.0 <= min_membership <= 1.0:
        raise ValueError("min_membership must be between 0 and 1")
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        fit = _fuzzy_run(v, w, _run(v, k, rng, 100, w)[1], m, max_iter, tol)
        if best is None or fit[2] < best[2]:
            best = fit
    u, centers, obj, n_iter = best
    hard = u.argmax(axis=1)
    order = np.argsort(-np.bincount(hard, minlength=k), kind="stable")  # largest first
    rank = np.empty(k, int)
    rank[order] = np.arange(k)
    u, centers = u[:, order], to_lower_hemisphere(centers[order])
    labels = np.where(u.max(axis=1) >= min_membership, rank[hard], -1)
    sizes = np.bincount(labels[labels >= 0], minlength=k)
    ang = _angles(v, centers)
    mean_angle = np.array([ang[labels == j, j].mean() if sizes[j] else np.nan for j in range(k)])
    return FuzzyClusters(labels, u, centers, sizes, mean_angle, obj, n_iter)
