"""Paleomagnetic directions: statistics, tilt correction, poles and field tests.

Conventions
-----------
* Directions are *vectors* (not axes): declination D clockwise from north,
  inclination I positive downwards. Unit vectors are in the program frame
  x = East, y = North, z = Up:  v = (cos I sin D, cos I cos D, -sin I).
* Bedding is given as dip direction / dip (the MagIC ``bed_dip_direction``
  and ``bed_dip``). Overturned beds are not handled specially: give the
  dip that restores the bed to horizontal by the smallest rotation.
* Geographic positions: latitude positive north, longitude positive east.

References
----------
* Fisher, R.A. (1953) Dispersion on a sphere. Proc. R. Soc. Lond. A 217, 295-305.
* McElhinny, M.W. (1964) Statistical significance of the fold test in
  palaeomagnetism. Geophys. J. R. astr. Soc. 8, 338-340.
* McFadden, P.L. & McElhinny, M.W. (1990) Classification of the reversal
  test in palaeomagnetism. Geophys. J. Int. 103, 725-729.
* Watson, G.S. (1983) Large sample theory of the Langevin distributions.
  J. Stat. Plann. Inference 8, 245-256.  (V_w statistic)
* Tauxe, L. & Watson, G.S. (1994) The fold test: an eigen analysis
  approach. Earth Planet. Sci. Lett. 122, 331-341.
* Tauxe, L. (2010) Essentials of Paleomagnetism, UC Press, ch. 11-12
  (bootstrap common-mean / reversal test, VGPs, dp/dm).
* Butler, R.F. (1992) Paleomagnetism, Blackwell, ch. 7 (VGP, dp, dm).
* Vandamme, D. (1994) A new method to determine paleosecular variation.
  Phys. Earth Planet. Int. 85, 131-142.
* Deenen, M.H.L. et al. (2011) Geomagnetic secular variation and the
  statistics of palaeomagnetic directions. Geophys. J. Int. 186, 509-520.

The algorithms follow PmagPy (Tauxe et al. 2016, G-cubed 17, 2450-2463)
where PmagPy implements them; the tests compare with PmagPy 4.x.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from openstereo.core.distributions import f_ppf
from openstereo.core.orientation import normalize, plane_upward_normal
from openstereo.core.stats import eigen_stats, fisher_stats
from openstereo.i18n import _

__all__ = [
    "di_to_vector", "vector_to_di", "PmagFisher", "fisher_mean", "angle_deg", "tilt_correct",
    "tilt_rotations", "principal_direction", "split_polarity", "fisher_deviates", "VGPResult",
    "vgp", "paleolatitude", "PoleResult", "pole_statistics", "common_pole_polarity", "vandamme_cutoff", "deenen_envelope",
    "FoldTestResult", "fold_test_bootstrap", "McElhinnyResult", "fold_test_mcelhinny",
    "WatsonResult", "watson_common_mean", "BootstrapMeanResult", "bootstrap_common_mean",
    "ReversalResult", "reversal_test", "geo_to_vector", "vector_to_geo",
]


# ---------------------------------------------------------------- conversions
def di_to_vector(dec, inc) -> np.ndarray:
    """Declination / inclination (deg, I positive down) -> unit vectors (E, N, Up)."""
    d = np.radians(np.asarray(dec, float))
    i = np.radians(np.asarray(inc, float))
    return np.stack((np.cos(i) * np.sin(d), np.cos(i) * np.cos(d), -np.sin(i)), axis=-1)


def vector_to_di(v) -> tuple[np.ndarray, np.ndarray]:
    """Unit (or any non-zero) vectors (E, N, Up) -> declination [0, 360), inclination (deg)."""
    v = normalize(np.asarray(v, float))
    dec = np.degrees(np.arctan2(v[..., 0], v[..., 1])) % 360.0
    inc = np.degrees(np.arcsin(np.clip(-v[..., 2], -1.0, 1.0)))
    return dec, inc


def geo_to_vector(lat, lon) -> np.ndarray:
    """Geographic latitude / longitude (deg) -> geocentric unit vectors
    (X to 0°N 0°E, Y to 0°N 90°E, Z to the north pole)."""
    la = np.radians(np.asarray(lat, float))
    lo = np.radians(np.asarray(lon, float))
    return np.stack((np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)), axis=-1)


def vector_to_geo(v) -> tuple[np.ndarray, np.ndarray]:
    v = normalize(np.asarray(v, float))
    lat = np.degrees(np.arcsin(np.clip(v[..., 2], -1.0, 1.0)))
    lon = np.degrees(np.arctan2(v[..., 1], v[..., 0])) % 360.0
    return lat, lon


def angle_deg(a, b) -> np.ndarray:
    """Angle (deg) between unit *vectors* (0-180)."""
    a = normalize(np.asarray(a, float))
    b = normalize(np.asarray(b, float))
    return np.degrees(np.arccos(np.clip(np.sum(a * b, axis=-1), -1.0, 1.0)))


# ---------------------------------------------------------------- Fisher
@dataclass(frozen=True)
class PmagFisher:
    """Fisher (1953) statistics of a set of directions (vectors)."""
    n: int
    dec: float
    inc: float
    mean: np.ndarray  # unit vector (E, N, Up)
    R: float  # resultant length
    k: float  # precision parameter (n - 1)/(n - R)
    alpha: float  # half-angle of the cone of confidence (deg) at ``confidence``
    confidence: float
    csd: float  # circular standard deviation 81/sqrt(k) (deg)


def fisher_mean(v, confidence: float) -> PmagFisher:
    """Fisher mean of unit vectors (E, N, Up), not axes."""
    f = fisher_stats(np.asarray(v, float), confidence, axial=False)
    dec, inc = vector_to_di(f.mean)
    csd = 0.0 if not np.isfinite(f.kappa) else 81.0 / np.sqrt(f.kappa)
    return PmagFisher(f.n, float(dec), float(inc), f.mean, f.resultant, f.kappa, f.alpha, confidence, float(csd))


# ---------------------------------------------------------------- tilt correction
def tilt_rotations(bed_dipdir, bed_dip, fraction: float = 1.0) -> np.ndarray:
    """Rotation matrices (n, 3, 3) that restore beds to horizontal by
    ``fraction`` x dip about their strike (fraction 1 = full tilt correction,
    0.5 = 50 % unfolding, negative = more tilting)."""
    dd = np.atleast_1d(np.asarray(bed_dipdir, float))
    dip = np.atleast_1d(np.asarray(bed_dip, float))
    if dd.shape != dip.shape:
        raise ValueError("bedding dip direction and dip must have the same length")
    if np.any(~np.isfinite(dip)) or np.any((dip < 0) | (dip > 180)):
        raise ValueError("bedding dips must be finite and in [0, 180] degrees")
    # Rotation axis: the strike, oriented so that a right-handed rotation by
    # +dip brings the upward bedding normal to the vertical. For dip = 0 any
    # axis works (zero angle); use the dip-direction-based strike.
    d = np.radians(dd)
    # n_up x z_up = sin(dip) (cos d, -sin d, 0): the strike at dip direction + 90°
    axis = np.stack((np.cos(d), -np.sin(d), np.zeros_like(d)), axis=-1)
    ang = np.radians(dip * fraction)
    K = np.zeros(axis.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2] = -axis[..., 2], axis[..., 1]
    K[..., 1, 0], K[..., 1, 2] = axis[..., 2], -axis[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -axis[..., 1], axis[..., 0]
    s = np.sin(ang)[..., None, None]
    c = np.cos(ang)[..., None, None]
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def tilt_correct(v, bed_dipdir, bed_dip, fraction: float = 1.0) -> np.ndarray:
    """Tilt-corrected vectors (n, 3). One bedding per vector (or one for all)."""
    v = np.atleast_2d(np.asarray(v, float))
    R = tilt_rotations(bed_dipdir, bed_dip, fraction)
    if R.shape[0] == 1 and v.shape[0] > 1:
        R = np.broadcast_to(R, (v.shape[0], 3, 3))
    if R.shape[0] != v.shape[0]:
        raise ValueError("one bedding attitude per direction (or a single one) is needed")
    return np.einsum("nij,nj->ni", R, v)


def _check_tilt_rotation():
    """Self-check of the axis orientation (cheap, run at import)."""
    n_up = plane_upward_normal(np.array([135.0]), np.array([30.0]))
    R = tilt_rotations([135.0], [30.0])
    assert np.allclose(R[0] @ n_up[0], [0.0, 0.0, 1.0], atol=1e-12), "tilt rotation sense is wrong"


_check_tilt_rotation()


# ---------------------------------------------------------------- polarity
def principal_direction(v) -> np.ndarray:
    """Principal eigenvector of the orientation tensor, pointing downwards
    (as PmagPy ``doprinc``)."""
    e = eigen_stats(np.asarray(v, float))
    return e.eigenvectors[0]  # stats returns lower-hemisphere (z <= 0) axes


def _common_polarity(v: np.ndarray) -> np.ndarray:
    m = split_polarity(v)
    return np.where(m[:, None], v, -v)


def split_polarity(v) -> np.ndarray:
    """Boolean mask of mode 1: directions within 90° of the downward-pointing
    principal direction (PmagPy ``flip``). Mode 2 is the complement."""
    v = normalize(np.asarray(v, float))
    p = principal_direction(v)
    return (v @ p) >= 0.0


# ---------------------------------------------------------------- simulation
def fisher_deviates(kappa: float, n, rng: np.random.Generator) -> np.ndarray:
    """Fisher-distributed unit vectors about +z (shape n + (3,)).
    cos(theta) = 1 + ln(u + (1 - u) exp(-2 kappa)) / kappa  (Fisher et al. 1987, 3.6.2)."""
    if not kappa > 0:
        raise ValueError("kappa must be positive")
    u = rng.random(n)
    w = 1.0 + np.log(u + (1.0 - u) * np.exp(-2.0 * kappa)) / kappa
    w = np.clip(w, -1.0, 1.0)
    phi = rng.random(n) * 2.0 * np.pi
    s = np.sqrt(1.0 - w * w)
    return np.stack((s * np.cos(phi), s * np.sin(phi), w), axis=-1)


# ---------------------------------------------------------------- VGPs and poles
def paleolatitude(inc) -> np.ndarray:
    """Paleolatitude (deg) from inclination by the dipole formula tan I = 2 tan λ."""
    return np.degrees(np.arctan(np.tan(np.radians(np.asarray(inc, float))) / 2.0))


@dataclass(frozen=True)
class VGPResult:
    lat: np.ndarray
    lon: np.ndarray  # [0, 360)
    dp: np.ndarray | None  # semi-axes of the confidence oval (deg), when alpha95 is given
    dm: np.ndarray | None
    paleolat: np.ndarray


def vgp(dec, inc, site_lat, site_lon, alpha95=None) -> VGPResult:
    """Virtual geomagnetic poles (Butler 1992, eqs. 7.1-7.4).

    The pole lies at angular distance p (colatitude, tan I = 2 cot p) from
    the site along the great circle leaving the site at azimuth D; this is
    computed with vectors, which avoids the longitude branch test.
    """
    dec = np.asarray(dec, float)
    inc = np.asarray(inc, float)
    slat = np.broadcast_to(np.asarray(site_lat, float), dec.shape)
    slon = np.broadcast_to(np.asarray(site_lon, float), dec.shape)
    if np.any(~np.isfinite(slat)) or np.any(~np.isfinite(slon)):
        raise ValueError("site latitude and longitude are needed for every direction")
    if np.any(np.abs(slat) > 90):
        raise ValueError("site latitudes must be within ±90°")
    I = np.radians(inc)
    D = np.radians(dec)
    p = np.arctan2(2.0, np.tan(I))  # magnetic colatitude, 0-180°
    la = np.radians(slat)
    lo = np.radians(slon)
    s = np.stack((np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)), axis=-1)
    north = np.stack((-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)), axis=-1)
    east = np.stack((-np.sin(lo), np.cos(lo), np.zeros_like(lo)), axis=-1)
    u = np.cos(D)[..., None] * north + np.sin(D)[..., None] * east
    pole = np.cos(p)[..., None] * s + np.sin(p)[..., None] * u
    plat, plon = vector_to_geo(pole)
    dp = dm = None
    if alpha95 is not None:
        a = np.radians(np.broadcast_to(np.asarray(alpha95, float), dec.shape))
        dp = np.degrees(a * (1.0 + 3.0 * np.cos(p) ** 2) / 2.0)
        dm = np.degrees(a * np.sin(p) / np.cos(I))
    return VGPResult(plat, plon, dp, dm, paleolatitude(inc))


@dataclass(frozen=True)
class PoleResult:
    n: int
    lat: float
    lon: float
    A95: float
    K: float
    asd: float  # angular standard deviation of the VGPs about the mean pole (deg)
    A95_min: float  # Deenen et al. (2011) envelope
    A95_max: float


def deenen_envelope(n: int) -> tuple[float, float]:
    """A95min = 12 N^-0.40, A95max = 82 N^-0.63 (Deenen et al. 2011, eqs. 4-5):
    the range of A95 expected from paleosecular variation alone."""
    if n < 1:
        raise ValueError("N must be positive")
    return 12.0 * n ** -0.40, 82.0 * n ** -0.63


def common_pole_polarity(lat, lon) -> np.ndarray:
    """Geocentric VGP vectors with the reversed ones inverted: every VGP is
    taken within 90° of the principal axis of the set oriented to the
    northern hemisphere (the usual 'north pole' convention for paleopoles)."""
    v = geo_to_vector(lat, lon)
    if len(v) >= 2:
        p = np.linalg.eigh(v.T @ v)[1][:, -1]
        p = p if p[2] >= 0 else -p
        v = np.where((v @ p < 0)[:, None], -v, v)
    return v


def pole_statistics(lat, lon, confidence: float) -> PoleResult:
    """Fisher mean pole of VGPs (reversed VGPs inverted, see
    :func:`common_pole_polarity`), A95, K, ASD and the Deenen envelope."""
    v = common_pole_polarity(lat, lon)
    f = fisher_stats(v, confidence, axial=False)
    plat, plon = vector_to_geo(f.mean)
    n = len(v)
    delta = angle_deg(v, f.mean[None, :])
    asd = float(np.sqrt(np.sum(delta ** 2) / (n - 1)))
    lo, hi = deenen_envelope(n)
    return PoleResult(n, float(plat), float(plon), f.alpha, f.kappa, asd, lo, hi)


def vandamme_cutoff(lat, lon, max_iter: int = 1000) -> tuple[np.ndarray, float, float]:
    """Vandamme (1994) iterative cut-off of VGPs.

    At each step the mean pole and the angular standard deviation
    ASD = sqrt(sum Δ² / (N - 1)) of the retained VGPs are recomputed, the
    cut-off angle is A = 1.8 ASD + 5°, and the single VGP farthest from the
    mean is rejected if Δ > A. Returns (mask of retained VGPs, A, ASD).
    (PmagPy measures Δ from the spin axis after rotating the data; here the
    mean is recomputed each step, as in Vandamme 1994.)
    """
    v = common_pole_polarity(lat, lon)
    keep = np.ones(len(v), bool)
    for _it in range(max_iter):
        idx = np.flatnonzero(keep)
        if idx.size < 3:
            raise ValueError("the Vandamme cut-off needs at least 3 VGPs")
        m = normalize(v[idx].sum(axis=0))
        delta = angle_deg(v[idx], m[None, :])
        asd = float(np.sqrt(np.sum(delta ** 2) / (idx.size - 1)))
        A = 1.8 * asd + 5.0
        j = int(np.argmax(delta))
        if delta[j] <= A:
            return keep, A, asd
        keep[idx[j]] = False
    raise ArithmeticError("Vandamme cut-off did not converge")


# ---------------------------------------------------------------- fold tests
@dataclass(frozen=True)
class FoldTestResult:
    """Tauxe & Watson (1994) bootstrap fold test."""
    percents: np.ndarray  # untilting steps (%)
    tau1_data: np.ndarray  # largest eigenvalue of the data at each step
    tau1_examples: np.ndarray  # (k, steps) curves of the first pseudo-samples (for the plot)
    maxima: np.ndarray  # sorted untilting of maximum tau1 of every pseudo-sample
    lower: float  # bounds enclosing ``confidence`` of the maxima
    upper: float
    confidence: float
    n_boot: int
    seed: int

    @property
    def best(self) -> float:
        return float(self.percents[int(np.argmax(self.tau1_data))])

    @property
    def at_range_edge(self) -> bool:
        """A bound equals the first or last untilting step: widen the range."""
        return self.lower <= self.percents[0] or self.upper >= self.percents[-1]

    @property
    def verdict(self) -> str:
        v = self._verdict()
        if self.at_range_edge:
            v += _(" [a bound reaches the end of the {lo}–{hi} % range: widen it]").format(
                lo=f"{self.percents[0]:g}", hi=f"{self.percents[-1]:g}")
        return v

    def _verdict(self) -> str:
        if self.lower <= 100.0 <= self.upper and self.lower > 0.0:
            return _("positive (100 % unfolding inside the bounds, 0 % outside): magnetisation pre-folding")
        if self.lower <= 0.0 <= self.upper and self.upper < 100.0:
            return _("negative (0 % inside, 100 % outside): magnetisation post-folding")
        if self.lower <= 0.0 and self.upper >= 100.0:
            return _("inconclusive (both 0 % and 100 % inside the bounds)")
        return _("syn-folding or inconclusive (neither 0 % nor 100 % inside the bounds)")


def _max_eigenvalue(T: np.ndarray) -> np.ndarray:
    return np.linalg.eigvalsh(T)[..., -1]


def fold_test_bootstrap(v, bed_dipdir, bed_dip, *, n_boot: int, seed: int, min_untilt: float,
                        max_untilt: float, step: float, confidence: float, n_examples: int = 25
                        ) -> FoldTestResult:
    """Tauxe & Watson (1994): for each pseudo-sample (rows - direction and
    its bedding - drawn with replacement) find the untilting that maximises
    tau1, the largest eigenvalue of the orientation tensor. The data pass
    if the ``confidence`` bounds of these maxima include 100 % and not 0 %.

    Bounds are taken at the sorted indices int(0.025 n) and int(0.975 n)
    (for 95 %), as in PmagPy ``bootstrap_fold_test``.
    """
    v = normalize(np.atleast_2d(np.asarray(v, float)))
    n = v.shape[0]
    if n < 3:
        raise ValueError("the fold test needs at least 3 directions")
    dd = np.asarray(bed_dipdir, float)
    dp = np.asarray(bed_dip, float)
    if dd.shape != (n,) or dp.shape != (n,):
        raise ValueError("the fold test needs one bedding attitude per direction")
    if len(np.unique(np.round(np.column_stack((dd % 360, dp)), 6), axis=0)) < 2:
        raise ValueError("the fold test needs at least two different bedding attitudes")
    if not (n_boot >= 20 and step > 0 and max_untilt > min_untilt):
        raise ValueError("invalid fold-test settings")
    if not 0.5 <= confidence < 1.0:
        raise ValueError("confidence must be in [0.5, 1)")
    percents = np.arange(min_untilt, max_untilt + 0.5 * step, step, dtype=float)
    # outer products of the partially untilted vectors: (P, n, 3, 3)
    O = np.empty((percents.size, n, 3, 3))
    for j, perc in enumerate(percents):
        w = tilt_correct(v, dd, dp, perc / 100.0)
        O[j] = w[:, :, None] * w[:, None, :]
    tau_data = _max_eigenvalue(O.sum(axis=1) / n)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    counts = np.zeros((n_boot, n))
    np.add.at(counts, (np.repeat(np.arange(n_boot), n), idx.ravel()), 1.0)
    maxima = np.empty(n_boot)
    examples = []
    chunk = 200
    for b0 in range(0, n_boot, chunk):
        C = counts[b0:b0 + chunk]
        T = np.einsum("bn,pnij->bpij", C, O) / n
        tau = _max_eigenvalue(T)  # (b, P)
        maxima[b0:b0 + chunk] = percents[np.argmax(tau, axis=1)]
        if len(examples) < n_examples:
            examples.extend(tau[: n_examples - len(examples)])
    srt = np.sort(maxima)
    a = (1.0 - confidence) / 2.0
    lower = float(srt[int(a * n_boot)])
    upper = float(srt[min(int((1.0 - a) * n_boot), n_boot - 1)])
    return FoldTestResult(percents, tau_data, np.array(examples), srt, lower, upper, confidence, n_boot, seed)


@dataclass(frozen=True)
class McElhinnyResult:
    k_geo: float
    k_tilt: float
    ratio: float  # larger k / smaller k
    f95: float
    f99: float
    n: int

    @property
    def verdict(self) -> str:
        if self.ratio > self.f95:
            level = 99 if self.ratio > self.f99 else 95
            return (_("significant at {level} % (tilt-corrected coordinates group better)") if self.k_tilt > self.k_geo
                    else _("significant at {level} % (geographic coordinates group better)")).format(level=level)
        return _("not significant at 95 %")


def fold_test_mcelhinny(v, bed_dipdir, bed_dip) -> McElhinnyResult:
    """McElhinny (1964): ratio of the Fisher precisions after and before tilt
    correction against F with (2(N-1), 2(N-1)) degrees of freedom. Kept for
    comparison with older literature: it compares precisions, not the
    common-mean hypothesis, and is considered too permissive (McFadden &
    Jones 1981); prefer the bootstrap test. Reversed directions are inverted
    before computing k (separately in each coordinate system)."""
    v = normalize(np.atleast_2d(np.asarray(v, float)))
    n = v.shape[0]
    if n < 3:
        raise ValueError("the fold test needs at least 3 directions")
    # mixed polarities are brought to a common polarity (mode 2 inverted) in
    # each coordinate system, otherwise k ~ 1 for any bimodal data set
    kg = fisher_stats(_common_polarity(v), 0.95, axial=False).kappa
    kt = fisher_stats(_common_polarity(tilt_correct(v, bed_dipdir, bed_dip)), 0.95, axial=False).kappa
    ratio = max(kg, kt) / min(kg, kt)
    dof = 2 * (n - 1)
    return McElhinnyResult(float(kg), float(kt), float(ratio), f_ppf(0.95, dof, dof), f_ppf(0.99, dof, dof), n)


# ---------------------------------------------------------------- common mean / reversal
@dataclass(frozen=True)
class WatsonResult:
    """Watson (1983) V_w common-mean test with McFadden & McElhinny (1990) classification."""
    V: float
    V_crit: float
    angle: float  # angle between the two means (deg)
    critical_angle: float
    n_sim: int
    seed: int

    @property
    def passed(self) -> bool:
        return self.V <= self.V_crit

    @property
    def classification(self) -> str:
        if not self.passed:
            return "-"
        g = self.critical_angle
        return "A" if g < 5 else "B" if g < 10 else "C" if g < 20 else _("indeterminate")


def _fisher_kR(v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batched Fisher parameters: v (..., n, 3) -> (k, R, resultant vector)."""
    s = v.sum(axis=-2)
    R = np.linalg.norm(s, axis=-1)
    n = v.shape[-2]
    with np.errstate(divide="ignore"):
        k = (n - 1.0) / (n - R)
    return k, R, s


def _vw(k1, s1, k2, s2):
    """V_w = 2 (k1 R1 + k2 R2 - |k1 s1 + k2 s2|)."""
    R1 = np.linalg.norm(s1, axis=-1)
    R2 = np.linalg.norm(s2, axis=-1)
    Rw = np.linalg.norm(k1[..., None] * s1 + k2[..., None] * s2, axis=-1)
    return 2.0 * (k1 * R1 + k2 * R2 - Rw)


def watson_common_mean(v1, v2, *, n_sim: int, seed: int) -> WatsonResult:
    """Watson's V_w test of a common mean (as PmagPy ``common_mean_watson``):
    the critical value is the 95th percentile of V_w for pairs of Fisher
    samples of the same sizes and estimated precisions about one direction."""
    v1 = normalize(np.atleast_2d(np.asarray(v1, float)))
    v2 = normalize(np.atleast_2d(np.asarray(v2, float)))
    n1, n2 = len(v1), len(v2)
    if n1 < 2 or n2 < 2:
        raise ValueError("each group needs at least 2 directions")
    if n_sim < 100:
        raise ValueError("at least 100 simulations are needed")
    k1, R1, s1 = _fisher_kR(v1)
    k2, R2, s2 = _fisher_kR(v2)
    if not (np.isfinite(k1) and np.isfinite(k2)):
        raise ValueError("a group has identical directions (infinite precision)")
    V = float(_vw(k1, s1, k2, s2))
    rng = np.random.default_rng(seed)
    a = fisher_deviates(float(k1), (n_sim, n1), rng)
    b = fisher_deviates(float(k2), (n_sim, n2), rng)
    ka, _ra, sa = _fisher_kR(a)
    kb, _rb, sb = _fisher_kR(b)
    Vs = np.sort(_vw(ka, sa, kb, sb))
    V_crit = float(Vs[int(0.95 * n_sim)])
    Sr = k1 * R1 + k2 * R2
    Rwc = Sr - V_crit / 2.0
    cos_g = (Rwc ** 2 - (k1 * R1) ** 2 - (k2 * R2) ** 2) / (2.0 * k1 * R1 * k2 * R2)
    crit = float(np.degrees(np.arccos(np.clip(cos_g, -1.0, 1.0))))
    ang = float(angle_deg(s1, s2))
    return WatsonResult(V, V_crit, ang, crit, n_sim, seed)


@dataclass(frozen=True)
class BootstrapMeanResult:
    """Tauxe (2010) bootstrap common-mean test on Cartesian components."""
    boot1: np.ndarray  # (n_boot, 3) unit mean vectors, NED components (x = N, y = E, z = down)
    boot2: np.ndarray
    bounds1: np.ndarray  # (3, 2)
    bounds2: np.ndarray
    overlap: tuple[bool, bool, bool]
    n_boot: int
    seed: int

    @property
    def passed(self) -> bool:
        return all(self.overlap)


def _boot_means(v: np.ndarray, n_boot: int, rng) -> np.ndarray:
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    return normalize(v[idx].sum(axis=1))


def bootstrap_common_mean(v1, v2, *, n_boot: int, seed: int) -> BootstrapMeanResult:
    """Bootstrap the Fisher mean of each group (resampling directions); the
    groups share a mean if the 95 % intervals of x, y and z overlap.
    Intervals are taken at sorted indices int(0.025 n), int(0.975 n), as PmagPy."""
    v1 = normalize(np.atleast_2d(np.asarray(v1, float)))
    v2 = normalize(np.atleast_2d(np.asarray(v2, float)))
    if len(v1) < 2 or len(v2) < 2:
        raise ValueError("each group needs at least 2 directions")
    if n_boot < 100:
        raise ValueError("at least 100 bootstrap replicates are needed")
    rng = np.random.default_rng(seed)
    to_ned = lambda b: np.column_stack((b[:, 1], b[:, 0], -b[:, 2]))  # noqa: E731
    b1 = to_ned(_boot_means(v1, n_boot, rng))
    b2 = to_ned(_boot_means(v2, n_boot, rng))
    lo, hi = int(0.025 * n_boot), min(int(0.975 * n_boot), n_boot - 1)
    s1 = np.sort(b1, axis=0)
    s2 = np.sort(b2, axis=0)
    bounds1 = np.column_stack((s1[lo], s1[hi]))
    bounds2 = np.column_stack((s2[lo], s2[hi]))
    overlap = tuple(bool(max(bounds1[i, 0], bounds2[i, 0]) <= min(bounds1[i, 1], bounds2[i, 1])) for i in range(3))
    return BootstrapMeanResult(b1, b2, bounds1, bounds2, overlap, n_boot, seed)


@dataclass(frozen=True)
class ReversalResult:
    mode1: np.ndarray  # indices of mode 1 (down-pointing principal direction)
    mode2: np.ndarray
    fisher1: PmagFisher
    fisher2_flipped: PmagFisher  # mode 2 after inversion to its antipode
    watson: WatsonResult | None
    bootstrap: BootstrapMeanResult | None


def reversal_test(v, *, method: str, n_sim: int, seed: int, confidence: float) -> ReversalResult:
    """Split by polarity (PmagPy ``flip``), invert mode 2 and test for a
    common mean: ``method`` 'watson' (McFadden & McElhinny 1990), 'bootstrap'
    (Tauxe 2010) or 'both'."""
    if method not in ("watson", "bootstrap", "both"):
        raise ValueError(f"unknown reversal-test method {method!r}")
    v = normalize(np.atleast_2d(np.asarray(v, float)))
    if len(v) < 4:
        raise ValueError("the reversal test needs at least 4 directions")
    m1 = split_polarity(v)
    i1, i2 = np.flatnonzero(m1), np.flatnonzero(~m1)
    if i1.size < 2 or i2.size < 2:
        raise ValueError(f"both polarities need at least 2 directions (found {i1.size} and {i2.size})")
    a, b = v[i1], -v[i2]
    w = watson_common_mean(a, b, n_sim=n_sim, seed=seed) if method in ("watson", "both") else None
    bt = bootstrap_common_mean(a, b, n_boot=n_sim, seed=seed) if method in ("bootstrap", "both") else None
    return ReversalResult(i1, i2, fisher_mean(a, confidence), fisher_mean(b, confidence), w, bt)
