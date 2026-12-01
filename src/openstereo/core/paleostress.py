"""Paleostress inversion of fault-slip data - several published methods.

All methods share the conventions of :mod:`openstereo.core.faults`:
``n`` = upward unit normal (into the hanging wall), ``s`` = unit slip vector
of the hanging wall, tension positive (sigma1 = most negative eigenvalue).

Methods (overview in Sasvári & Baharev 2014, Computers & Geosciences 66,
81-93, Appendix 1; reference implementation SG2PS, LGPL):

``michael``   Michael (1984) - linear least squares, slip parallel to the
              resolved shear stress, equal |tau| on all faults.
``angelier``  Angelier (1990) direct inversion: minimise
              sum |tau_i - lambda s_i|^2 with the tensor parameterised as
              diag(cos psi, cos(psi+2pi/3), cos(psi+4pi/3)) plus free
              off-diagonal terms (trace 0, s11^2+s22^2+s33^2 = 3/2), and
              lambda = sqrt(3)/2. Angelier reduces the problem to a quartic in
              psi; here the same objective is minimised exactly over psi by a
              dense scan + golden-section refinement, solving the linear
              least-squares problem in the off-diagonal terms at each psi.
``mostafa``   Mostafa (2005): Angelier (1990) iterated with lambda_i set to
              the resolved shear stress of each fault from the previous step.
``fry``       Fry (1999): 6-D regression of b.T.n = 0 (b = s x n), one unit
              hyperplane normal per fault; the eigenvector of the 2nd smallest
              eigenvalue (the smallest is the isotropic tensor, which
              satisfies every equation).
``shan``      Shan et al. (2004): as Fry but in 5-D with trace(T) = 0;
              eigenvector of the smallest eigenvalue.
``spang``     Spang (1972) numerical dynamic analysis: sum of p p^T - t t^T
              with p, t at an a-priori angle alpha from the slip direction.
``turner``    Turner (1953) P-T-N: sigma1/sigma3 from the principal
              directions of the P and T axes; no stress magnitudes.

Fry and Shan do not need the sense of slip to find the axes, so they use
every fault; the sign of their tensor is then fixed with the faults whose
sense is known. The other methods use only faults with known sense.

For Spang/Turner, by default p = cos(a) s - sin(a) n and t = sin(a) s +
cos(a) n, i.e. sigma1 at exactly ``alpha`` from the slip direction in the
plane containing the slip and the normal. SG2PS instead weights s and n
linearly by alpha/90 (exact only for 45 degrees); that construction is
available as ``pt_weighting="sg2ps"`` to reproduce its results.

Estimators (Angelier 1990, as implemented in SG2PS): ANG = angle between
the observed slip and the resolved shear stress (all methods with a
tensor); RUP = 100 |tau - lambda s|^2 / lambda (%), computed with the
tensor in Angelier's normalisation, so only for ``angelier`` and
``mostafa`` (for Mostafa with the per-fault lambda of the last step).

Validation: on the SG2PS reference data set (tests/data/sg2ps_ST_INV.txt)
Angelier, Mostafa, Michael, Fry and Shan reproduce the SG2PS principal
axes and stress ratio exactly, Spang with ``pt_weighting="sg2ps"`` too,
and ANG/RUP per fault match (tests/test_paleostress.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .orientation import angle_between_vectors, normalize, to_lower_hemisphere, vector_to_line
from ..i18n import N_  # labels translated where shown

__all__ = ["METHODS", "StressResult", "invert", "stress_regime", "shmax_azimuth", "mohr_points",
           "dilation_tendency", "slip_tendency", "max_slip_tendency", "frictional_limit_ratio",
           "BootstrapResult", "bootstrap"]

METHODS = {  # in chronological order (as listed in the interface)
    "turner": N_("Turner (1953) PTN"),
    "spang": N_("Spang (1972) NDA"),
    "michael": N_("Michael (1984)"),
    "angelier": N_("Angelier (1990) direct inversion"),
    "fry": N_("Fry (1999)"),
    "shan": N_("Shan et al. (2004)"),
    "mostafa": N_("Mostafa (2005) iterative Angelier"),
    "vavrycuk": N_("Vavryčuk (2014) joint, focal mechanisms"),
}

LAMBDA_ANGELIER = np.sqrt(3.0) / 2.0
_E = np.eye(3)


@dataclass(frozen=True)
class StressResult:
    method: str
    n_faults: int
    axes: np.ndarray  # rows sigma1, sigma2, sigma3 (lower hemisphere)
    values: np.ndarray  # principal values, tension positive, sigma1 <= sigma2 <= sigma3 (nan if none)
    tensor: np.ndarray | None  # deviatoric, tension positive (None for Turner)
    phi: float  # (s2 - s3)/(s1 - s3); nan without magnitudes
    regime: str
    r_prime: float  # Delvaux et al. (1997) regime index 0..3
    shmax: float  # azimuth of the maximum horizontal compression (deg)
    ang: np.ndarray  # per fault (deg), nan without tensor
    rup: np.ndarray  # per fault (%), nan without tensor
    used: np.ndarray  # indices (into the dataset) of the faults used
    info: dict = field(default_factory=dict)

    @property
    def attitudes(self) -> list[tuple[float, float]]:
        t, p = vector_to_line(self.axes)
        return [(float(a), float(b)) for a, b in zip(t, p)]


# ------------------------------------------------------------------ helpers
def _shear(T: np.ndarray, n: np.ndarray) -> np.ndarray:
    t = n @ T.T
    return t - np.sum(t * n, axis=1, keepdims=True) * n


def _sym(E1, E2, E3, E12, E13, E23) -> np.ndarray:
    return np.array([[E1, E12, E13], [E12, E2, E23], [E13, E23, E3]], float)


def _fix_sign(T: np.ndarray, n: np.ndarray, s: np.ndarray) -> np.ndarray:
    """T and -T explain the same slip lines; keep the one whose resolved
    shear agrees with the observed sense of slip (mean misfit < 90)."""
    if len(n) == 0:
        raise ValueError("the sign of the tensor needs at least one fault with known sense of slip")
    tau = _shear(T, n)
    return T if np.sum(np.sum(tau * s, axis=1)) >= 0 else -T


def shmax_azimuth(T: np.ndarray) -> float:
    """Azimuth of the maximum horizontal compressive stress: the horizontal
    direction h minimising h.T.h (tension positive). This is exact for any
    tensor (Lund & Townend 2007)."""
    H = T[:2, :2]
    vals, vecs = np.linalg.eigh(H)
    h = vecs[:, 0]  # most compressive horizontal direction (x=E, y=N)
    return float(np.degrees(np.arctan2(h[0], h[1])) % 180.0)


# names are data (English); translated where shown: _(regime)
REGIMES = [(0.25, N_("radial extension")), (0.75, N_("pure extension")), (1.25, N_("transtension")),
           (1.75, N_("pure strike-slip")), (2.25, N_("transpression")), (2.75, N_("pure compression")),
           (3.01, N_("radial compression"))]


def stress_regime(axes: np.ndarray, phi: float) -> tuple[float, str]:
    """Delvaux et al. (1997) index R': R if sigma1 is the most vertical axis,
    2 - R if sigma2, 2 + R if sigma3 (R = phi)."""
    if not np.isfinite(phi):
        return float("nan"), N_("undetermined (no stress ratio)")
    vertical = int(np.argmax(np.abs(axes[:, 2])))
    rp = (phi, 2.0 - phi, 2.0 + phi)[vertical]
    for lim, name in REGIMES:
        if rp < lim:
            return float(rp), name
    return float(rp), REGIMES[-1][1]


def _result(method, T, axes_override, n_all, s_all, used, info, lam=None) -> StressResult:
    n, s = n_all[used], s_all[used]
    if T is not None:
        T = 0.5 * (T + T.T)
        T = T - np.trace(T) / 3.0 * _E
        vals, vecs = np.linalg.eigh(T)  # ascending: sigma1 (most compressive) first
        axes = to_lower_hemisphere(vecs.T)
        phi = float((vals[1] - vals[2]) / (vals[0] - vals[2])) if vals[0] != vals[2] else float("nan")
        tau = _shear(T, n)
        ang = angle_between_vectors(tau, s)
        if lam is not None:
            lam = np.broadcast_to(np.asarray(lam, float), (len(n),))
            rup = 100.0 * np.sum((tau - lam[:, None] * s) ** 2, axis=1) / lam
        else:
            rup = np.full(len(n), np.nan)
        shmax = shmax_azimuth(T)
    else:
        axes = to_lower_hemisphere(axes_override)
        vals = np.full(3, np.nan)
        phi = float("nan")
        ang = np.full(len(n), np.nan)
        rup = np.full(len(n), np.nan)
        # no magnitudes: SHmax along the more horizontal of sigma1/sigma2
        # (sigma2 when sigma1 is the most vertical axis)
        k = 1 if int(np.argmax(np.abs(axes[:, 2]))) == 0 else 0
        h = axes[k, :2]
        shmax = float(np.degrees(np.arctan2(h[0], h[1])) % 180.0)
    rp, regime = stress_regime(axes, phi)
    return StressResult(method, len(used), axes, vals, T, phi, regime, rp, shmax, ang, rup,
                        np.asarray(used), info)


# ------------------------------------------------------------------ methods
def _michael(n, s):
    basis = [_sym(1, 0, -1, 0, 0, 0), _sym(0, 0, 0, 1, 0, 0), _sym(0, 0, 0, 0, 1, 0),
             _sym(0, 1, -1, 0, 0, 0), _sym(0, 0, 0, 0, 0, 1)]
    A = np.stack([_shear(E, n) for E in basis], axis=2).reshape(3 * len(n), 5)
    x, *_ = np.linalg.lstsq(A, s.reshape(-1), rcond=None)
    return sum(c * E for c, E in zip(x, basis))


def _angelier_tensor(psi, x):
    a12, a13, a23 = x
    return _sym(np.cos(psi), np.cos(psi + 2 * np.pi / 3), np.cos(psi + 4 * np.pi / 3), a12, a13, a23)


def _angelier(n, s, lam):
    """Minimise F = sum |tau_i(T) - lam_i s_i|^2 (see module docstring)."""
    lam = np.broadcast_to(np.asarray(lam, float), (len(n),))
    tD = [_shear(_sym(*(np.eye(3)[k]), 0, 0, 0), n).reshape(-1) for k in range(3)]  # E11, E22, E33
    A = np.stack([_shear(_sym(0, 0, 0, 1, 0, 0), n), _shear(_sym(0, 0, 0, 0, 1, 0), n),
                  _shear(_sym(0, 0, 0, 0, 0, 1), n)], axis=2).reshape(3 * len(n), 3)
    target = (lam[:, None] * s).reshape(-1)
    pinv = np.linalg.pinv(A)

    def solve(psi):
        psi = np.atleast_1d(psi)
        d = (np.cos(psi)[:, None] * tD[0] + np.cos(psi + 2 * np.pi / 3)[:, None] * tD[1]
             + np.cos(psi + 4 * np.pi / 3)[:, None] * tD[2])
        y = target[None, :] - d  # (k, 3m)
        x = y @ pinv.T  # (k, 3)
        r = x @ A.T - y
        return np.sum(r * r, axis=1), x

    grid = np.linspace(0.0, 2 * np.pi, 7201)[:-1]
    F, _ = solve(grid)
    i = int(np.argmin(F))
    lo, hi = grid[i] - 2 * np.pi / 7200, grid[i] + 2 * np.pi / 7200
    g = (np.sqrt(5) - 1) / 2
    for _ in range(80):  # golden-section search (F is smooth near the minimum)
        c, d = hi - g * (hi - lo), lo + g * (hi - lo)
        if solve(c)[0][0] < solve(d)[0][0]:
            hi = d
        else:
            lo = c
    psi = 0.5 * (lo + hi)
    Fm, x = solve(psi)
    return _angelier_tensor(psi, x[0]), float(Fm[0]), float(psi)


def _fry_shan(n, s, method):
    b = np.cross(s, n)
    n1, n2, n3 = n.T
    b1, b2, b3 = b.T
    if method == "fry":
        P = np.stack([b1 * n1, b2 * n2, b3 * n3, b1 * n2 + b2 * n1, b2 * n3 + b3 * n2, b1 * n3 + b3 * n1], axis=1)
        # each fault is a hyperplane in 6-D: unit normals give every fault
        # the same weight (as in SG2PS)
        P = P / np.linalg.norm(P, axis=1, keepdims=True)
        M = P.T @ P
        # The isotropic tensor satisfies every equation (b.I.n = b.n = 0), so
        # it spans the eigenvalue 0. Fry takes the 2nd smallest eigenvector;
        # removing the isotropic direction explicitly gives the same result and
        # stays well defined when the data fit a tensor exactly (two zeros).
        iso = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]) / np.sqrt(3.0)
        assert abs(iso @ M @ iso) < 1e-10 * max(1.0, np.trace(M)), "Fry regression: isotropic tensor not null"
        Q = np.eye(6) - np.outer(iso, iso)
        vals, vecs = np.linalg.eigh(Q @ M @ Q + np.trace(M) * np.outer(iso, iso))
        E = vecs[:, 0]
        return _sym(E[0], E[1], E[2], E[3], E[5], E[4]), float(vals[0])
    P = np.stack([b1 * n1 - b3 * n3, b2 * n2 - b3 * n3, b1 * n2 + b2 * n1, b1 * n3 + b3 * n1,
                  b2 * n3 + b3 * n2], axis=1)
    vals, vecs = np.linalg.eigh(P.T @ P)
    E = vecs[:, 0]
    return _sym(E[0], E[1], -E[0] - E[1], E[2], E[3], E[4]), float(vals[0])


def _pt(n, s, alpha_deg, weighting):
    """P and T directions at ``alpha_deg`` from the slip direction.
    ``weighting`` = "exact" (true rotation) or "sg2ps" (linear weights
    alpha/90 and 1 - alpha/90, as in SG2PS; exact only at 45 degrees)."""
    if weighting == "exact":
        a = np.radians(alpha_deg)
        cs, sn = np.cos(a), np.sin(a)
    elif weighting == "sg2ps":
        sn = alpha_deg / 90.0
        cs = 1.0 - sn
    else:
        raise ValueError(f"unknown P/T weighting {weighting!r}")
    p = normalize(cs * s - sn * n)
    t = normalize(sn * s + cs * n)
    return p, t


def fault_instability(T: np.ndarray, n: np.ndarray, friction: float) -> np.ndarray:
    """Fault instability I of Vavryčuk (2014, eqs. 14-18): 0 most stable, 1 for
    optimally oriented faults. Stress scaled to sigma1 = 1, sigma2 = 1 - 2R,
    sigma3 = -1 (compression positive), R = (s1 - s2)/(s1 - s3)."""
    vals, vecs = np.linalg.eigh(T)  # tension positive: sigma1 first
    if vals[2] - vals[0] <= 0:
        raise ValueError("isotropic stress: fault instability undefined")
    R = (vals[0] - vals[1]) / (vals[0] - vals[2])
    m = n @ vecs  # components along sigma1, sigma2, sigma3
    sig = m[:, 0] ** 2 + (1 - 2 * R) * m[:, 1] ** 2 - m[:, 2] ** 2
    tau = np.sqrt(np.clip(m[:, 0] ** 2 + (1 - 2 * R) ** 2 * m[:, 1] ** 2 + m[:, 2] ** 2 - sig ** 2, 0.0, None))
    mu = friction
    return (tau - mu * (sig - 1.0)) / (mu + np.sqrt(1.0 + mu * mu))


def _vavrycuk(n1, s1, friction, max_iter, rng):
    """Iterative joint inversion: Michael (1984) with, in each iteration, the
    more unstable nodal plane of every mechanism as the fault (Vavryčuk 2014).
    Returns (T, use_second, instability, iterations, converged)."""
    n2, s2 = s1.copy(), n1.copy()
    flip = n2[:, 2] < 0  # keep normals upward (the pair n, s and -n, -s is the same double couple)
    n2[flip] *= -1
    s2[flip] *= -1
    second = rng.random(len(n1)) < 0.5  # first iteration: planes picked at random (sec. 7)
    for it in range(1, max_iter + 1):
        n = np.where(second[:, None], n2, n1)
        s = np.where(second[:, None], s2, s1)
        T = _michael(n, s)
        i1 = fault_instability(T, n1, friction)
        i2 = fault_instability(T, n2, friction)
        new = i2 > i1
        if np.array_equal(new, second):
            inst = np.where(second, i2, i1)
            return T, second, inst, it, True, n, s
        second = new
    n = np.where(second[:, None], n2, n1)
    s = np.where(second[:, None], s2, s1)
    T = _michael(n, s)
    inst = np.where(second, fault_instability(T, n2, friction), fault_instability(T, n1, friction))
    return T, second, inst, max_iter, False, n, s


def invert(n_all: np.ndarray, s_all: np.ndarray, known: np.ndarray, method: str, *,
           alpha_deg: float | None = None, lam: float | None = None,
           max_iter: int | None = None, tol: float | None = None,
           pt_weighting: str | None = None, friction: float | None = None,
           optimize_friction: bool | None = None, plane_seed: int | None = None) -> StressResult:
    """Run ``method`` on faults with normals ``n_all`` and slip ``s_all``.

    ``known`` marks faults with known sense. Parameters: ``alpha_deg`` for
    spang/turner (angle between sigma1 and the fault plane), ``lam`` for
    angelier/mostafa (Angelier: sqrt(3)/2), ``max_iter``/``tol`` for mostafa,
    ``friction``/``optimize_friction``/``plane_seed`` (seed of the random first
    choice of nodal planes)/``max_iter`` for vavrycuk.
    """
    n_all = normalize(np.asarray(n_all, float))
    s_all = normalize(np.asarray(s_all, float))
    known = np.asarray(known, bool)
    idx_known = np.flatnonzero(known)
    nk, sk = n_all[known], s_all[known]
    info: dict = {}
    if method in ("fry", "shan"):
        used = np.arange(len(n_all))
        need = 6 if method == "fry" else 5
        if len(used) < need:
            raise ValueError(f"{METHODS[method]} needs at least {need} faults")
        T, ev = _fry_shan(n_all, s_all, method)
        T = _fix_sign(T, nk, sk)
        info["eigenvalue"] = ev
        return _result(method, T, None, n_all, s_all, used, info)
    if method == "vavrycuk":
        if len(idx_known) < 5:
            raise ValueError("Vavryčuk (2014) needs at least 5 mechanisms")
        if friction is None or optimize_friction is None or plane_seed is None or max_iter is None:
            raise ValueError("Vavryčuk (2014) needs friction, optimize_friction, plane_seed and max_iter")
        frictions = np.round(np.arange(0.2, 1.2001, 0.05), 2) if optimize_friction else [float(friction)]
        best = None
        for mu in frictions:
            out = _vavrycuk(nk, sk, float(mu), max_iter, np.random.default_rng(plane_seed))
            # rank converged runs first: a run whose plane choice keeps oscillating
            # can show a spuriously high mean instability (found in synthetic tests)
            score = (bool(out[4]), float(out[2].mean()))
            if best is None or score > best[0]:
                best = (score, float(mu), out)
        (_, score), mu, (T, second, inst, it, conv, n_sel, s_sel) = best
        n_use = n_all.copy()
        s_use = s_all.copy()
        n_use[idx_known] = n_sel
        s_use[idx_known] = s_sel
        info.update(friction=mu, friction_optimized=bool(optimize_friction), mean_instability=score,
                    iterations=it, converged=conv, plane_seed=plane_seed,
                    second_plane=idx_known[second], instability=inst, normals=n_sel, slips=s_sel)
        return _result(method, T, None, n_use, s_use, idx_known, info)
    if method == "michael":
        if len(idx_known) < 5:
            raise ValueError("Michael (1984) needs at least 5 faults with known sense of slip")
        return _result(method, _michael(nk, sk), None, n_all, s_all, idx_known, info)
    if method in ("angelier", "mostafa"):
        if lam is None or lam <= 0:
            raise ValueError("lambda (assumed shear stress magnitude) must be > 0")
        if len(idx_known) < 4:
            raise ValueError("Angelier (1990) needs at least 4 faults with known sense of slip")
        T, F, psi = _angelier(nk, sk, lam)
        info.update(objective=F, psi_deg=float(np.degrees(psi)) % 360)
        if method == "mostafa":
            if max_iter is None or tol is None:
                raise ValueError("Mostafa (2005) needs max_iter and tol")
            lam_i = np.full(len(nk), lam)
            for it in range(1, max_iter + 1):
                new = np.linalg.norm(_shear(T, nk), axis=1)
                if np.any(new < 1e-12):
                    raise ValueError("Mostafa iteration: zero shear stress on a fault")
                change = float(np.max(np.abs(new - lam_i)))
                lam_i = new
                T, F, psi = _angelier(nk, sk, lam_i)
                if change < tol:
                    break
            info.update(iterations=it, converged=change < tol, last_change=change, objective=F)
            return _result(method, T, None, n_all, s_all, idx_known, info, lam=lam_i)
        return _result(method, T, None, n_all, s_all, idx_known, info, lam=lam)
    if method in ("spang", "turner"):
        if alpha_deg is None or not 0 < alpha_deg < 90:
            raise ValueError("the angle between sigma1 and the fault plane must be in (0, 90) degrees")
        if len(idx_known) < 2:
            raise ValueError(f"{METHODS[method]} needs at least 2 faults with known sense of slip")
        if pt_weighting is None:
            raise ValueError("pt_weighting ('exact' or 'sg2ps') must be given")
        p, t = _pt(nk, sk, alpha_deg, pt_weighting)
        info.update(alpha_deg=alpha_deg, pt_weighting=pt_weighting)
        if method == "spang":
            S = p.T @ p - t.T @ t  # compression positive
            return _result(method, -S, None, n_all, s_all, idx_known, info)
        Pm = p.T @ p
        Tm = t.T @ t
        s1 = np.linalg.eigh(Pm)[1][:, -1]
        t1 = np.linalg.eigh(Tm)[1][:, -1]
        s3 = normalize(t1 - np.dot(t1, s1) * s1)
        s2 = np.cross(s1, s3)
        info["orthogonalisation_deg"] = float(90 - np.degrees(np.arccos(abs(np.dot(t1, s1)))))
        return _result(method, None, np.array([s1, s2, s3]), n_all, s_all, idx_known, info)
    raise ValueError(f"unknown inversion method {method!r}; choose from {list(METHODS)}")


def _normalised_compressive(result: StressResult) -> np.ndarray:
    """Tensor scaled so that sigma1 = 1 and sigma3 = 0, compression positive."""
    if result.tensor is None:
        raise ValueError(f"{METHODS[result.method]} gives no stress ratio - choose another inversion method")
    v = result.values
    return -(result.tensor - v[2] * _E) / (v[2] - v[0])


def dilation_tendency(result: StressResult, n: np.ndarray) -> np.ndarray:
    """Dilation tendency Td = (sigma1 - sigma_n)/(sigma1 - sigma3) of planes
    with unit normals ``n`` (Ferrill et al. 1999, GSA Today 9(5)). Depends only
    on the orientation of the principal axes and the stress ratio, so it is
    defined by any inversion that gives a reduced tensor. 0 for planes normal
    to sigma1, 1 for planes normal to sigma3."""
    T = _normalised_compressive(result)
    n = np.asarray(n, float)
    sn = np.einsum("ij,jk,ik->i", n, T, n)
    return 1.0 - sn


def frictional_limit_ratio(friction: float) -> float:
    """Effective sigma3/sigma1 of a crust at the frictional limit for the
    friction coefficient mu: sigma1/sigma3 = (sqrt(1 + mu^2) + mu)^2
    (Jaeger & Cook; Zoback 2007). 0.32 for mu = 0.6 (Byerlee 1978)."""
    if friction <= 0:
        raise ValueError("friction coefficient must be > 0")
    return float(1.0 / (np.sqrt(1.0 + friction ** 2) + friction) ** 2)


def max_slip_tendency(sigma3_ratio: float) -> float:
    """Largest slip tendency over all planes, (sigma1 - sigma3)/(2 sqrt(sigma1
    sigma3)), with sigma1 = 1 and sigma3 = ``sigma3_ratio`` (reached in the
    sigma1-sigma3 plane)."""
    if not 0.0 < sigma3_ratio < 1.0:
        raise ValueError("effective sigma3/sigma1 must be between 0 and 1 (exclusive)")
    return float((1.0 - sigma3_ratio) / (2.0 * np.sqrt(sigma3_ratio)))


def slip_tendency(result: StressResult, n: np.ndarray, sigma3_ratio: float, normalised: bool) -> np.ndarray:
    """Slip tendency Ts = tau / sigma_n of planes with unit normals ``n``
    (Morris et al. 1996, Geology 24(3)). Unlike the dilation tendency it needs
    the stress magnitudes, not only the reduced tensor: the effective
    principal stresses are taken as sigma1 = 1, sigma3 = ``sigma3_ratio``
    (compression positive, pore pressure subtracted) and sigma2 from the
    stress ratio of the inversion. ``normalised``: Ts / Ts_max (Morris et
    al.'s normalised slip tendency, 0-1); otherwise Ts itself, to compare with
    the friction coefficient (slip when Ts >= mu)."""
    T = _normalised_compressive(result)  # sigma1 = 1, sigma3 = 0
    ts_max = max_slip_tendency(sigma3_ratio)
    S = sigma3_ratio * _E + (1.0 - sigma3_ratio) * T  # sigma1 = 1, sigma3 = sigma3_ratio
    n = np.asarray(n, float)
    t = n @ S
    sn = np.einsum("ij,ij->i", t, n)
    tau = np.linalg.norm(t - sn[:, None] * n, axis=1)  # not sqrt(|t|^2 - sn^2): that loses ~1e-8 near tau = 0
    ts = tau / sn
    return ts / ts_max if normalised else ts


@dataclass(frozen=True)
class BootstrapResult:
    """Non-parametric bootstrap of a stress inversion (Efron & Tibshirani 1993):
    faults resampled with replacement, the inversion repeated for each
    replicate. Measures the uncertainty due to the finite number of faults
    only (not the misfit of the model or errors common to all data)."""
    method: str
    n_boot: int
    seed: int
    axes: np.ndarray  # (k, 3, 3) replicate axes (rows sigma1..3, lower hemisphere)
    phi: np.ndarray  # (k,) replicate stress ratio (nan without magnitudes)
    failed: int  # replicates where the inversion raised (degenerate resample)
    first_error: str

    def cone(self, reference_axes: np.ndarray, confidence_pct: float) -> np.ndarray:
        """Angle (deg) containing ``confidence_pct`` % of the replicate axes
        around each reference axis (sigma1, sigma2, sigma3)."""
        cosang = np.abs(np.einsum("kij,ij->ki", self.axes, reference_axes))
        ang = np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))
        return np.percentile(ang, confidence_pct, axis=0)

    def phi_interval(self, confidence_pct: float) -> tuple[float, float]:
        ok = self.phi[np.isfinite(self.phi)]
        if len(ok) == 0:
            return float("nan"), float("nan")
        a = (100.0 - confidence_pct) / 2.0
        lo, hi = np.percentile(ok, [a, 100.0 - a])
        return float(lo), float(hi)


def bootstrap(n_all: np.ndarray, s_all: np.ndarray, known: np.ndarray, method: str, *,
              n_boot: int, seed: int, progress=None, **params) -> BootstrapResult:
    """Repeat ``invert`` on ``n_boot`` resamples (with replacement) of the
    faults, using ``numpy.random.default_rng(seed)``. ``progress(i, n_boot)``
    is called after each replicate if given."""
    if n_boot < 1:
        raise ValueError("number of bootstrap replicates must be >= 1")
    n_all = np.asarray(n_all, float)
    s_all = np.asarray(s_all, float)
    known = np.asarray(known, bool)
    rng = np.random.default_rng(seed)
    m = len(n_all)
    axes, phis = [], []
    failed, first_error = 0, ""
    for _ in range(n_boot):
        idx = rng.integers(0, m, m)
        try:
            r = invert(n_all[idx], s_all[idx], known[idx], method, **params)
        except (ValueError, np.linalg.LinAlgError) as exc:  # degenerate resample: counted and reported
            failed += 1
            first_error = first_error or str(exc)
        else:
            axes.append(r.axes)
            phis.append(r.phi)
        finally:
            if progress is not None:
                progress(len(axes) + failed, n_boot)
    if not axes:
        raise ValueError(f"all bootstrap replicates failed: {first_error}")
    return BootstrapResult(method, n_boot, seed, np.array(axes), np.array(phis), failed, first_error)


def bootstrap_or_error(args, kwargs):
    """Worker-process entry: the result, or the ValueError (pickled back)."""
    try:
        return bootstrap(*args, **kwargs)
    except ValueError as exc:
        return exc


def mohr_points(result: StressResult, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalised (sigma_n, tau) of each fault: sigma3 = 0, sigma1 = 1,
    compression positive (the usual Mohr-diagram convention)."""
    if result.tensor is None:
        raise ValueError("no stress magnitudes for this method (Mohr diagram unavailable)")
    T = _normalised_compressive(result)  # sigma1 -> 1, sigma3 -> 0, compression +
    t = n @ T.T
    sn = np.sum(t * n, axis=1)
    tau = np.linalg.norm(t - sn[:, None] * n, axis=1)
    return sn, tau


