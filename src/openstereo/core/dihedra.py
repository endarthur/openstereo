"""Right-dihedra methods for fault-slip data.

Conventions as in :mod:`openstereo.core.faults` (n = upward normal into the
hanging wall, s = hanging-wall slip). A direction u lies in the
compressional (P) dihedron of a fault when (u.n)(u.s) < 0 and in the
extensional (T) dihedron when (u.n)(u.s) > 0. The counting net reports the
percentage of faults whose P dihedron contains each node ("P %"): sigma1
must lie where it is 100 % and sigma3 where it is 0 %. (Delvaux & Sperner
count the extensional dihedra instead, i.e. 100 - P %.)

Methods
-------
``angelier_mechler``  Angelier & Mechler (1977): the counting net only.
``delvaux``           Delvaux & Sperner (2003), "improved right dihedron"
                      (TENSOR / Win-Tensor): sigma1 = mean orientation of
                      the nodes at 100 % P, sigma3 = mean of the nodes at
                      0 % P, made orthogonal; stress ratio from the
                      counting value at sigma2, R = P%(sigma2)/100
                      (= (100 - S2val)/100 in their extensional counting);
                      optional rejection of incompatible faults by their
                      Counting Deviation (CD = mean absolute difference
                      between the average net and the fault's own net),
                      rejecting CD > mean + k standard deviations,
                      iterated until no fault is rejected.
``lisle``             Lisle (1987, 1988, 1992) right-trihedra constraint:
                      sigma1 and sigma3 cannot lie in the same pair of the
                      quadrants bounded by the planes S-N (normal O = N x S)
                      and O-N (normal S). With q(u) = (u.O)(u.S), q(sigma1)
                      and q(sigma3) have opposite signs. Starting from the
                      right-dihedra fields of sigma1 and sigma3, whenever a
                      fault's quadrant pair completely encloses the field of
                      one axis, the part of the other axis's field in the
                      same pair is eliminated; repeated until no change.

``continuous``        Continuous right dihedra, as OpenStereo 2 (auttitude
                      ``angelier_graphical``): instead of counting 0 or 1
                      per fault, each fault contributes -2 (u.n)(u.s),
                      which is +1 on its P axis, -1 on its T axis and 0 on
                      its nodal planes (the radiation pattern of the fault
                      as a double couple). The mean C(u) = u.S.u, with
                      S = -mean(n s^T + s n^T), is shown as
                      "P %" = 50 (1 + C) for comparison with the counting
                      net. As C is a quadratic form, its maximum and minimum
                      are exactly the eigenvectors of S: they are given as
                      sigma1 and sigma3 (no stress ratio).

Differences from the original programs: nodes are a quasi-uniform
Fibonacci grid instead of TENSOR's 384-point rectangular grid; Delvaux &
Sperner do not say which axis is kept fixed when sigma1 and sigma3 are made
orthogonal - here the axis with the smaller (better constrained) field is
kept; TENSOR's per-fault weights (1-9, by exposed surface) are not used.

References
----------
Angelier & Mechler (1977) Bull. Soc. géol. France 7(19), 1309-1318.
Delvaux & Sperner (2003) Geol. Soc. London Spec. Publ. 212, 75-100.
Lisle (1987) Annales Tectonicae 1, 155-158; Lisle (1988) Comput. Geosci.
14, 255-259; Lisle (1992) Geophys. J. Int. 110, 276-282.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .faults import right_dihedra
from .orientation import normalize, to_lower_hemisphere, vector_to_line
from ..i18n import N_  # labels translated where shown

__all__ = ["METHODS", "DihedraResult", "compressional", "continuous_tensor", "right_dihedra_analysis"]

METHODS = {  # in chronological order
    "angelier_mechler": N_("Angelier & Mechler (1977)"),
    "lisle": N_("Lisle (1988) right trihedra"),
    "delvaux": N_("Delvaux & Sperner (2003) improved"),
    "continuous": N_("Continuous (OpenStereo 2)"),
}


@dataclass(frozen=True)
class DihedraResult:
    method: str
    nodes: np.ndarray  # (k, 3) lower hemisphere
    values: np.ndarray  # P % at each node (faults used)
    used: np.ndarray  # indices of the faults used (into the known-sense faults given)
    rejected: np.ndarray  # indices rejected by the compatibility test
    cd: np.ndarray  # counting deviation (%) of every fault given (nan if not computed)
    axes: np.ndarray | None = None  # rows sigma1, sigma2, sigma3 (delvaux, lisle), orthogonal
    ratio: float = float("nan")  # stress ratio R (delvaux)
    sigma1_field: np.ndarray | None = None  # bool mask over nodes (lisle)
    sigma3_field: np.ndarray | None = None
    info: dict = field(default_factory=dict)
    raw_axes: np.ndarray | None = None  # sigma1, sigma3 field means before orthogonalisation (+ their cross)

    @property
    def attitudes(self):
        t, p = vector_to_line(self.axes)
        return [(float(a), float(b)) for a, b in zip(t, p)]

    def counting_values(self, axes: np.ndarray) -> np.ndarray:
        """P % at the grid node nearest to each axis (Win-Tensor 'C.V.')."""
        k = np.argmax(np.abs(self.nodes @ np.atleast_2d(axes).T), axis=0)
        return self.values[k]

    def tensor(self) -> np.ndarray:
        """Reduced tensor from the axes and R (tension positive, sigma1 = -1,
        sigma3 = 0, sigma2 = -R); only for 'delvaux' (R defined)."""
        if self.axes is None or not np.isfinite(self.ratio):
            raise ValueError("no stress ratio for this right-dihedra method")
        lam = np.array([-1.0, -self.ratio, 0.0])
        return (self.axes.T * lam) @ self.axes

    def regime(self) -> tuple[float, str, float]:
        """(R', regime name, SHmax azimuth) - Delvaux et al. (1997), Lund & Townend (2007)."""
        from .paleostress import shmax_azimuth, stress_regime
        rp, name = stress_regime(self.axes, self.ratio)
        return rp, name, shmax_azimuth(self.tensor())


def compressional(n: np.ndarray, s: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """Boolean (nodes, faults): node inside the fault's compressional dihedron."""
    return ((nodes @ n.T) * (nodes @ s.T)) < 0.0


def _mean_axis(points: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eigh(points.T @ points)
    return to_lower_hemisphere(vecs[:, -1])


def _orthogonal_axes(f1: np.ndarray, f3: np.ndarray, nodes: np.ndarray) -> tuple[np.ndarray, dict]:
    a1, a3 = _mean_axis(nodes[f1]), _mean_axis(nodes[f3])
    raw = to_lower_hemisphere(np.array([a1, normalize(np.cross(a1, a3)), a3]))
    keep1 = f1.sum() <= f3.sum()  # keep the better constrained (smaller) field
    if keep1:
        a3 = normalize(a3 - np.dot(a3, a1) * a1)
    else:
        a1 = normalize(a1 - np.dot(a1, a3) * a3)
    a2 = normalize(np.cross(a1, a3))
    info = {"fixed_axis": "sigma1" if keep1 else "sigma3",
            "nodes_sigma1": int(f1.sum()), "nodes_sigma3": int(f3.sum()), "raw_axes": raw,
            "raw_angle_13": float(np.degrees(np.arccos(min(1.0, abs(float(np.dot(raw[0], raw[2])))))))}
    return to_lower_hemisphere(np.array([a1, a2, a3])), info


def right_dihedra_analysis(n: np.ndarray, s: np.ndarray, nodes: np.ndarray, method: str, *,
                           reject_k: float | None = None, max_iter: int = 20,
                           field_threshold: float | None = None) -> DihedraResult:
    """Run a right-dihedra method on faults with known sense of slip.

    ``reject_k`` (delvaux): reject faults with CD > mean + k sd (None = keep all).
    ``field_threshold`` (lisle): P % defining the sigma1 field (and 100 - it
    for the sigma3 field); 100 means perfect compatibility.
    """
    n = normalize(np.asarray(n, float))
    s = normalize(np.asarray(s, float))
    m = len(n)
    if m == 0:
        raise ValueError("no faults with known sense of slip")
    comp = compressional(n, s, nodes)  # (k, m)
    all_idx = np.arange(m)
    if method == "angelier_mechler":
        vals = right_dihedra(n, s, nodes)
        return DihedraResult(method, nodes, vals, all_idx, np.array([], int), np.full(m, np.nan))

    if method == "delvaux":
        used = all_idx.copy()
        rejected: list[int] = []
        it = 0
        while True:
            avg = 100.0 * comp[:, used].mean(axis=1)
            cd = np.mean(np.abs(avg[:, None] - 100.0 * comp), axis=0)  # every fault vs current average
            if reject_k is None or it >= max_iter:
                break
            mu, sd = cd[used].mean(), cd[used].std()
            bad = used[cd[used] > mu + reject_k * sd]
            if len(bad) == 0 or len(used) - len(bad) < 4:
                break
            rejected.extend(bad.tolist())
            used = np.setdiff1d(used, bad)
            it += 1
        vals = 100.0 * comp[:, used].mean(axis=1)
        f1 = vals >= 100.0 - 1e-9
        f3 = vals <= 1e-9
        if not f1.any() or not f3.any():
            raise ValueError("the counting net does not reach both 100 % and 0 % - sigma1/sigma3 undefined; "
                             "filter incompatible faults (compatibility test) or separate the data")
        axes, info = _orthogonal_axes(f1, f3, nodes)
        k2 = int(np.argmax(np.abs(nodes @ axes[1])))
        ratio = float(vals[k2] / 100.0)
        info.update(iterations=it, s2_counting_value=float(vals[k2]))
        return DihedraResult(method, nodes, vals, used, np.array(sorted(rejected), int), cd, axes, ratio,
                             f1, f3, info, info["raw_axes"])

    if method == "lisle":
        if field_threshold is None or not 50.0 < field_threshold <= 100.0:
            raise ValueError("field threshold must be in (50, 100] %")
        vals = 100.0 * comp.mean(axis=1)
        f1 = vals >= field_threshold - 1e-9
        f3 = vals <= 100.0 - field_threshold + 1e-9
        f1_rd, f3_rd = f1.copy(), f3.copy()
        if not f1.any() or not f3.any():
            raise ValueError(f"no node reaches {field_threshold:g} % - lower the field threshold or "
                             "remove incompatible faults")
        O = normalize(np.cross(n, s))
        q = (nodes @ O.T) * (nodes @ s.T)  # (k, m): sign gives the A/B quadrant pair
        changed, sweeps = True, 0
        while changed and sweeps < 100:
            changed, sweeps = False, sweeps + 1
            for j in range(m):
                for fa, fb in ((f1, f3), (f3, f1)):
                    qa = q[fa, j]
                    if len(qa) == 0:
                        continue
                    if np.all(qa > 0):
                        drop = fb & (q[:, j] > 0)
                    elif np.all(qa < 0):
                        drop = fb & (q[:, j] < 0)
                    else:
                        continue
                    if drop.any():
                        fb &= ~drop
                        changed = True
        info = {"nodes_sigma1_rd": int(f1_rd.sum()), "nodes_sigma3_rd": int(f3_rd.sum()),
                "nodes_sigma1": int(f1.sum()), "nodes_sigma3": int(f3.sum()), "sweeps": sweeps}
        if not f1.any() or not f3.any():
            info["heterogeneous"] = True
            return DihedraResult(method, nodes, vals, all_idx, np.array([], int), np.full(m, np.nan),
                                 None, float("nan"), f1, f3, info)
        axes, info2 = _orthogonal_axes(f1, f3, nodes)
        info.update(fixed_axis=info2["fixed_axis"])
        return DihedraResult(method, nodes, vals, all_idx, np.array([], int), np.full(m, np.nan), axes,
                             float("nan"), f1, f3, info, info2["raw_axes"])
    if method == "continuous":
        S = continuous_tensor(n, s)
        vals = 50.0 * (1.0 + np.einsum("ki,ij,kj->k", nodes, S, nodes))
        ev, vec = np.linalg.eigh(S)  # ascending: sigma3 (most T-like) ... sigma1 (most P-like)
        axes = to_lower_hemisphere(vec[:, ::-1].T)
        info = {"eigenvalues": ev[::-1].tolist()}
        return DihedraResult(method, nodes, vals, all_idx, np.array([], int), np.full(m, np.nan), axes,
                             float("nan"), None, None, info, axes)
    raise ValueError(f"unknown right-dihedra method {method!r}; choose from {list(METHODS)}")


def continuous_tensor(n: np.ndarray, s: np.ndarray) -> np.ndarray:
    """S = -mean(n s^T + s n^T) of the faults (unit n, s): u.S.u is the mean of
    -2 (u.n)(u.s), +1 at the P axis of every fault and -1 at its T axis."""
    n = normalize(np.asarray(n, float))
    s = normalize(np.asarray(s, float))
    return -(np.einsum("ki,kj->ij", n, s) + np.einsum("ki,kj->ij", s, n)) / len(n)
