"""Earthquake focal mechanisms.

Conventions
-----------
* Nodal planes: strike / dip / rake of Aki & Richards (1980): strike with the
  plane dipping to its right, rake measured in the plane from the strike
  direction, positive for a reverse component. The rake gives the slip of the
  hanging wall relative to the footwall.
* Vectors: x = East, y = North, z = Up (as the rest of OpenStereo).
* Moment tensors in GCMT files are in (r, t, p) = (Up, South, East);
  :func:`mt_use_to_enu` converts them.
* First motion u.M.u > 0 (compression, T quadrant) is shaded in a beach ball.

References
----------
Aki & Richards (1980) Quantitative Seismology. Dziewonski et al. (1981) and
Ekström et al. (2012) for the GCMT catalogue; NDK format description by
G. Ekström (globalcmt.org). Kanamori (1977) Mw. Frohlich & Apperson (1992),
Kaverina et al. (1996) diagram; classification of Álvarez-Gómez (2019,
SoftwareX 9, 299-307, FMC). Kagan (1991) rotation angle. Frohlich & Davis
(1999) CLVD ratio.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from openstereo.core.orientation import normalize, to_lower_hemisphere, vector_to_line
from openstereo.i18n import N_  # labels translated where shown

__all__ = ["NdkEvent", "parse_ndk", "sdr_vectors", "auxiliary_plane", "fault_columns", "mt_use_to_enu",
           "dc_tensor", "pbt_axes", "kaverina_xy", "fmc_class", "FMC_CLASSES", "kagan_angle", "fclvd"]

FMC_CLASSES = {"N": N_("normal"), "SS": N_("strike-slip"), "R": N_("reverse"), "N-SS": N_("normal - strike-slip"),
               "SS-N": N_("strike-slip - normal"), "SS-R": N_("strike-slip - reverse"),
               "R-SS": N_("reverse - strike-slip")}


@dataclass(frozen=True)
class NdkEvent:
    name: str
    time: str  # reference (hypocentre) date and time, as in the file
    lat: float  # centroid
    lon: float
    depth: float  # centroid depth, km
    region: str
    exponent: int
    mrr: float  # moment tensor in units of 10**exponent dyne-cm
    mtt: float
    mpp: float
    mrt: float
    mrp: float
    mtp: float
    scalar_moment: float  # units of 10**exponent dyne-cm
    plane1: tuple  # strike, dip, rake
    plane2: tuple
    t_axis: tuple  # eigenvalue, plunge, azimuth
    n_axis: tuple
    p_axis: tuple

    @property
    def m0(self) -> float:
        """Scalar moment in dyne-cm."""
        return self.scalar_moment * 10.0 ** self.exponent

    @property
    def mw(self) -> float:
        """Moment magnitude, Mw = 2/3 log10(M0 [dyne-cm]) - 10.7 (Kanamori 1977; GCMT)."""
        return 2.0 / 3.0 * np.log10(self.m0) - 10.7


def parse_ndk(text: str) -> list[NdkEvent]:
    """Parse a GCMT 'NDK' file (5 lines per event, fixed format). Blank lines
    are ignored (S27); errors give the line number in the file."""
    numbered = [(i + 1, ln.rstrip("\n")) for i, ln in enumerate(text.splitlines()) if ln.strip()]
    if len(numbered) % 5:
        raise ValueError(f"an NDK file has 5 lines per event; this one has {len(numbered)} non-blank lines")
    line_no = [i for i, _ln in numbered]
    lines = [ln for _i, ln in numbered]
    out = []
    for k in range(0, len(lines), 5):
        l1, l2, l3, l4, l5 = lines[k:k + 5]
        try:
            date, time = l1[5:15].strip(), l1[16:26].strip()
            region = l1[56:80].strip()
            name = l2[0:16].strip()
            c = l3[9:].split()
            # time shift, err, lat, err, lon, err, depth, err, type, timestamp
            lat, lon, depth = float(c[2]), float(c[4]), float(c[6])
            v4 = l4.split()
            exponent = int(v4[0])
            mrr, mtt, mpp, mrt, mrp, mtp = (float(v4[i]) for i in (1, 3, 5, 7, 9, 11))
            v5 = l5[3:].split()
            ev = [float(x) for x in v5]
            t_axis, n_axis, p_axis = tuple(ev[0:3]), tuple(ev[3:6]), tuple(ev[6:9])
            scalar = ev[9]
            plane1, plane2 = tuple(ev[10:13]), tuple(ev[13:16])
        except (IndexError, ValueError) as exc:
            raise ValueError(f"NDK event starting at line {line_no[k]} cannot be read: {exc}") from exc
        out.append(NdkEvent(name, f"{date} {time}", lat, lon, depth, region, exponent,
                            mrr, mtt, mpp, mrt, mrp, mtp, scalar, plane1, plane2, t_axis, n_axis, p_axis))
    if not out:
        raise ValueError("no events in the NDK file")
    return out


def sdr_vectors(strike, dip, rake) -> tuple[np.ndarray, np.ndarray]:
    """Upward unit normal (into the hanging wall) and hanging-wall slip vector
    of nodal planes (Aki & Richards 1980, eqs. 4.88, in East-North-Up)."""
    f, d, r = (np.radians(np.asarray(a, float)) for a in (strike, dip, rake))
    n = np.stack((np.sin(d) * np.cos(f), -np.sin(d) * np.sin(f), np.cos(d)), axis=-1)
    s = np.stack((np.cos(r) * np.sin(f) - np.cos(d) * np.sin(r) * np.cos(f),
                  np.cos(r) * np.cos(f) + np.cos(d) * np.sin(r) * np.sin(f),
                  np.sin(r) * np.sin(d)), axis=-1)
    return n, s


def _vectors_to_sdr(n: np.ndarray, s: np.ndarray):
    up = np.where(n[..., 2] < 0, -1.0, 1.0)[..., None]
    n, s = n * up, s * up  # plane normal upwards (slip of the block above)
    dip = np.degrees(np.arccos(np.clip(n[..., 2], -1.0, 1.0)))
    strike = np.degrees(np.arctan2(-n[..., 1], n[..., 0])) % 360.0
    f = np.radians(strike)
    sin_d = np.sin(np.radians(dip))
    cos_r = s[..., 0] * np.sin(f) + s[..., 1] * np.cos(f)
    with np.errstate(invalid="ignore", divide="ignore"):
        sin_r = np.where(sin_d > 1e-12, s[..., 2] / sin_d, 0.0)
    rake = np.degrees(np.arctan2(sin_r, cos_r))
    return strike, dip, rake


def auxiliary_plane(strike, dip, rake):
    """The other nodal plane: normal and slip vector exchanged."""
    n, s = sdr_vectors(strike, dip, rake)
    return _vectors_to_sdr(s, n)


def fault_columns(strike, dip, rake):
    """(dipdir, dip, slip trend, slip plunge, sense codes) for a FaultSet."""
    from openstereo.core.orientation import line_to_vector
    n, s = sdr_vectors(strike, dip, rake)
    dipdir = (np.asarray(strike, float) + 90.0) % 360.0
    t, p = vector_to_line(s)
    strike_vec = line_to_vector(np.asarray(strike, float), 0.0)
    sense = []
    for i in range(len(dipdir)):
        if s[i, 2] < -1e-9:
            sense.append("N")
        elif s[i, 2] > 1e-9:
            sense.append("I")
        else:  # pure strike-slip: rake 0 = sinistral, 180 = dextral (Aki & Richards)
            sense.append("D" if np.dot(s[i], strike_vec[i]) < 0 else "S")
    return dipdir, np.asarray(dip, float), np.asarray(t, float), np.asarray(p, float), tuple(sense)


def mt_use_to_enu(mrr, mtt, mpp, mrt, mrp, mtp) -> np.ndarray:
    """(r, t, p) = (Up, South, East) components -> 3x3 tensor in (E, N, Up)."""
    return np.array([[mpp, -mtp, mrp],
                     [-mtp, mtt, -mrt],
                     [mrp, -mrt, mrr]], dtype=float)


def dc_tensor(strike, dip, rake) -> np.ndarray:
    """Unit double-couple moment tensor(s) n s' + s n' (E, N, Up)."""
    n, s = sdr_vectors(strike, dip, rake)
    return np.einsum("...i,...j->...ij", n, s) + np.einsum("...i,...j->...ij", s, n)


def pbt_axes(M: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """P, B, T axes (lower hemisphere) and eigenvalues (ascending) of moment tensor(s)."""
    vals, vecs = np.linalg.eigh(M)
    P, B, T = (to_lower_hemisphere(vecs[..., :, i]) for i in range(3))
    return P, B, T, vals


def kaverina_xy(plunge_t, plunge_b, plunge_p):
    """Position in the Kaverina et al. (1996) diagram (as in FMC, Álvarez-Gómez
    2019): T (reverse) to the right, P (normal) to the left, B (strike-slip) at the top."""
    zt, zb, zp = (np.sin(np.radians(np.asarray(a, float))) for a in (plunge_t, plunge_b, plunge_p))
    arg = np.clip((zt + zb + zp) / np.sqrt(3.0), -1.0, 1.0)
    L = 2.0 * np.sin(0.5 * np.arccos(arg))
    N = np.sqrt(2.0 * ((zb - zp) ** 2 + (zb - zt) ** 2 + (zt - zp) ** 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(N > 1e-12, L / N, 0.0)
    return np.sqrt(3.0) * ratio * (zt - zp), ratio * (2.0 * zb - zp - zt)


def fmc_class(plunge_t: float, plunge_b: float, plunge_p: float) -> str:
    """Rupture class of Álvarez-Gómez (2019, FMC) from the axis plunges (deg)."""
    pl = (plunge_p, plunge_b, plunge_t)
    axis = int(np.argmax(pl))
    P, B, T = pl
    if max(pl) >= 67.5:
        return ("N", "SS", "R")[axis]
    if axis == 0:
        return "N-SS" if B > T else "N"
    if axis == 1:
        return "SS-N" if P > T else "SS-R"
    return "R-SS" if B > P else "R"


def kagan_angle(axes1: np.ndarray, axes2: np.ndarray) -> float:
    """Minimum rotation angle (deg) between two double couples given by
    their (P, B, T) axes as rows (Kagan 1991)."""
    A = np.asarray(axes1, float)
    B = np.asarray(axes2, float)
    # make each frame right-handed (axes are only defined up to sign)
    if np.linalg.det(A) < 0:
        A = A * np.array([1.0, 1.0, -1.0])[:, None]
    if np.linalg.det(B) < 0:
        B = B * np.array([1.0, 1.0, -1.0])[:, None]
    best = 180.0
    for S in (np.diag([1.0, 1.0, 1.0]), np.diag([1.0, -1.0, -1.0]), np.diag([-1.0, 1.0, -1.0]),
              np.diag([-1.0, -1.0, 1.0])):
        c = (np.trace(B.T @ S @ A) - 1.0) / 2.0
        best = min(best, float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))))
    return best


def fclvd(eigenvalues: np.ndarray) -> float:
    """CLVD ratio -lambda_B / max(|lambda_T|, |lambda_P|) of the deviatoric
    eigenvalues (Frohlich & Davis 1999); 0 for a pure double couple, +-0.5 pure CLVD."""
    v = np.sort(np.asarray(eigenvalues, float))
    v = v - v.mean()
    return float(-v[1] / max(abs(v[0]), abs(v[2])))


def mechanism_axes(strike, dip, rake) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """P, B, T of the double couple of a nodal plane: T = (n + s)/sqrt 2, P = (n - s)/sqrt 2."""
    n, s = sdr_vectors(strike, dip, rake)
    T = normalize(n + s)
    P = normalize(n - s)
    B = normalize(np.cross(T, P))
    return to_lower_hemisphere(P), to_lower_hemisphere(B), to_lower_hemisphere(T)


# ---------------------------------------------------------------------- ISC bulletin
ISC_COLUMNS = ["EVENT_ID", "TYPE", "AUTHOR", "DATE", "TIME", "LAT", "LON", "DEPTH", "CENTROID", "AUTHOR",
               "EX", "MO", "MW", "EX", "MRR", "MTT", "MPP", "MRT", "MTP", "MPR", "STRIKE", "DIP", "RAKE",
               "STRIKE", "DIP", "RAKE", "EX", "T_VAL", "T_PL", "T_AZM", "P_VAL", "P_PL", "P_AZM",
               "N_VAL", "N_PL", "N_AZM"]


@dataclass(frozen=True)
class IscSolution:
    event_id: str
    author: str  # author of the focal mechanism
    time: str
    lat: float
    lon: float
    depth: float
    mw: float  # nan if not given (computed from M0 when possible)
    tensor: np.ndarray | None  # E, N, Up in dyne-cm (ISC gives N m), or None
    plane1: tuple
    plane2: tuple | None
    t_axis: tuple | None  # plunge, azimuth
    p_axis: tuple | None


def is_isc_focal(text: str) -> bool:
    head = text[:2000]
    return "FOCAL_MECHANISM_SOLUTIONS" in head or ("EVENT_ID" in head and "STRIKE" in head and "MRR" in head)


def parse_isc_focal(text: str, skipped: list | None = None) -> list[IscSolution]:
    """Parse the CSV output of the ISC Bulletin search for focal mechanism
    solutions (one row per solution; several agencies per event).

    A row that cannot be read (no nodal plane, a malformed number) raises
    ValueError with its line number; when ``skipped`` is a list, such rows
    are left out and recorded in it as (line number, reason) instead (S27)."""
    lines = text.splitlines()
    try:
        h = next(i for i, ln in enumerate(lines) if "EVENT_ID" in ln and "STRIKE" in ln)
    except StopIteration:
        raise ValueError("no ISC focal-mechanism header (EVENT_ID ... STRIKE) found") from None
    cols = [c.strip() for c in lines[h].split(",")]
    if cols != ISC_COLUMNS:
        raise ValueError("unexpected ISC column layout:\n" + ", ".join(cols))

    def num(x):
        x = x.strip()
        return float(x) if x else float("nan")

    out = []
    for k in range(h + 1, len(lines)):
        ln = lines[k]
        if not ln.strip():
            continue
        if ln.strip() == "STOP":
            break
        try:
            out.append(_isc_row(ln.split(","), num))
        except ValueError as exc:
            if skipped is None:
                raise ValueError(f"line {k + 1}: {exc}") from exc
            skipped.append((k + 1, str(exc)))
    if not out:
        msg = "no focal mechanism solutions in the ISC file"
        if skipped:
            msg += "; rows skipped: " + "; ".join(f"line {i}: {why}" for i, why in skipped[:10])
        raise ValueError(msg)
    return out


def _isc_row(f: list, num) -> IscSolution:
    """One ISC CSV row (fields ``f``) -> solution; ValueError if unreadable."""
    if len(f) < len(ISC_COLUMNS):
        raise ValueError(f"{len(f)} fields, {len(ISC_COLUMNS)} expected")
    p1 = (num(f[20]), num(f[21]), num(f[22]))
    if not np.all(np.isfinite(p1)):
        raise ValueError("no nodal plane")
    p2 = (num(f[23]), num(f[24]), num(f[25]))
    p2 = p2 if np.all(np.isfinite(p2)) else None
    ex_mt = f[13].strip()
    comps = [num(f[i]) for i in range(14, 20)]  # MRR MTT MPP MRT MTP MPR
    tensor = None
    if ex_mt and np.all(np.isfinite(comps)):
        mrr, mtt, mpp, mrt, mtp, mpr = comps
        tensor = mt_use_to_enu(mrr, mtt, mpp, mrt, mpr, mtp) * 10.0 ** int(ex_mt) * 1e7  # N m -> dyne-cm
    mw = num(f[12])
    if not np.isfinite(mw) and f[10].strip() and np.isfinite(num(f[11])):
        m0_nm = num(f[11]) * 10.0 ** int(f[10])
        mw = 2.0 / 3.0 * (np.log10(m0_nm) - 9.1)  # Hanks & Kanamori (1979), M0 in N m
    t_ax = (num(f[28]), num(f[29])) if np.isfinite(num(f[28])) else None
    p_ax = (num(f[31]), num(f[32])) if np.isfinite(num(f[31])) else None
    return IscSolution(f[0].strip(), f[9].strip(), f"{f[3].strip()} {f[4].strip()}", num(f[5]), num(f[6]),
                       num(f[7]), float(mw), tensor, p1, p2, t_ax, p_ax)


DEFAULT_AUTHOR_PRIORITY = ("GCMT", "NEIC", "GFZ", "IPGP", "ISC-PPSM")


def select_isc(solutions: list[IscSolution], mode: str, priority=DEFAULT_AUTHOR_PRIORITY) -> list[IscSolution]:
    """``mode`` 'all': every solution; 'preferred': one per event - the first
    author in ``priority`` that has a solution (other authors after them, in
    file order); several solutions of the same author: the first in the file."""
    if mode == "all":
        return list(solutions)
    if mode != "preferred":
        raise ValueError(f"unknown selection {mode!r}")
    rank = {a: i for i, a in enumerate(priority)}
    best: dict[str, tuple] = {}
    order = []
    for k, s in enumerate(solutions):
        key = (rank.get(s.author, len(rank)), k)
        if s.event_id not in best:
            order.append(s.event_id)
            best[s.event_id] = (key, s)
        elif key < best[s.event_id][0]:
            best[s.event_id] = (key, s)
    return [best[e][1] for e in order]


# ---------------------------------------------------------------------- source type, Kagan matrix, clusters
def hudson_tk(eigenvalues) -> tuple[float, float]:
    """Hudson et al. (1989) source-type parameters (T, k) from moment-tensor
    eigenvalues (any order). k: isotropic part (+1 explosion, -1 implosion);
    T: deviatoric shape (0 double couple, -1 / +1 the +/- CLVD). Same
    definitions as RFOC (m2tk; Kim & Lees)."""
    m = np.sort(np.asarray(eigenvalues, float))[::-1]
    M = m.mean()
    d = m - M
    if d[1] >= 0:
        k = M / (abs(M) - d[2]) if (abs(M) - d[2]) > 0 else 0.0
        T = -2.0 * d[1] / d[2] if d[2] != 0 else 0.0
    else:
        k = M / (abs(M) + d[0])
        T = 2.0 * d[1] / d[0]
    return float(T), float(k)


def hudson_uv(T: float, k: float) -> tuple[float, float]:
    """(T, k) -> (u, v) of the skewed-diamond, equal-area source-type plot (Hudson et al. 1989)."""
    tau = T * (1.0 - abs(k))
    if (tau >= 0 and k <= 0) or (tau <= 0 and k >= 0):
        return tau, k
    if tau > 0 and k > 0:
        f = (1.0 - tau / 2.0) if tau <= 4.0 * k else (1.0 - 2.0 * k)
        return tau / f, k / f
    f = (1.0 + tau / 2.0) if tau >= 4.0 * k else (1.0 + 2.0 * k)
    return tau / f, k / f


def decomposition(eigenvalues) -> tuple[float, float, float]:
    """(ISO, CLVD, DC) fractions: ISO = k of Hudson et al. (1989); the deviatoric
    remainder split as CLVD = 2|eps|, DC = 1 - 2|eps| (eps = fclvd)."""
    T, k = hudson_tk(eigenvalues)
    eps = abs(fclvd(eigenvalues))
    dev = 1.0 - abs(k)
    return float(k), float(dev * 2.0 * eps), float(dev * (1.0 - 2.0 * eps))


def _frames(P: np.ndarray, B: np.ndarray, T: np.ndarray) -> np.ndarray:
    F = np.stack((P, B, T), axis=1)  # rows P, B, T
    det = np.linalg.det(F)
    F[det < 0, 2] *= -1.0  # right-handed (axes are defined up to sign)
    return F


def kagan_matrix(P: np.ndarray, B: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Kagan (1991) angles (deg) between all pairs of double couples (n, n)."""
    F = _frames(P, B, T)
    best = np.full((len(F), len(F)), -np.inf)
    for S in (np.diag([1.0, 1.0, 1.0]), np.diag([1.0, -1.0, -1.0]), np.diag([-1.0, 1.0, -1.0]),
              np.diag([-1.0, -1.0, 1.0])):
        tr = np.einsum("jkl,ikl->ij", F, np.einsum("kk,ikl->ikl", S, F))
        best = np.maximum(best, tr)
    return np.degrees(np.arccos(np.clip((best - 1.0) / 2.0, -1.0, 1.0)))


def kagan_clusters(D: np.ndarray, threshold_deg: float) -> np.ndarray:
    """Average-linkage hierarchical clustering on a Kagan-angle matrix, merging
    while the average angle between clusters is <= ``threshold_deg``. Labels
    0, 1, ... by decreasing cluster size (ties: first member)."""
    n = len(D)
    if n > 2000:
        raise ValueError("clustering is limited to 2000 mechanisms")
    members = [[i] for i in range(n)]
    S = D.astype(float).copy()
    np.fill_diagonal(S, np.inf)
    sizes = np.ones(n)
    alive = np.ones(n, bool)
    while alive.sum() > 1:
        sub = np.where(alive[:, None] & alive[None, :], S, np.inf)
        i, j = np.unravel_index(np.argmin(sub), sub.shape)
        if sub[i, j] > threshold_deg:
            break
        # average linkage update (Lance-Williams)
        S[i, :] = (sizes[i] * S[i, :] + sizes[j] * S[j, :]) / (sizes[i] + sizes[j])
        S[:, i] = S[i, :]
        S[i, i] = np.inf
        sizes[i] += sizes[j]
        members[i] += members[j]
        alive[j] = False
        S[j, :] = np.inf
        S[:, j] = np.inf
    groups = [members[i] for i in np.flatnonzero(alive)]
    groups.sort(key=lambda g: (-len(g), min(g)))
    labels = np.empty(n, int)
    for c, g in enumerate(groups):
        labels[g] = c
    return labels


WSM_REGIMES = {"NF": N_("normal faulting"), "NS": N_("normal - strike-slip"), "SS": N_("strike-slip"),
               "TS": N_("thrust - strike-slip"), "TF": N_("thrust faulting"), "U": N_("unknown")}


def wsm_regime(p_plunge: float, p_azimuth: float, b_plunge: float, b_azimuth: float,
               t_plunge: float, t_azimuth: float) -> tuple[str, float]:
    """Stress regime and SHmax azimuth of one mechanism from its P, B, T axes,
    by the rules of Zoback (1992), used by the World Stress Map (Heidbach et
    al. 2016, Table 3.5-1). SHmax is nan for the unknown regime."""
    P, B, T = p_plunge, b_plunge, t_plunge
    if P >= 52 and T <= 35:
        return "NF", b_azimuth % 180.0
    if 40 <= P < 52 and T <= 20:
        return "NS", (t_azimuth + 90.0) % 180.0
    if P < 40 and B >= 45 and T <= 20:
        return "SS", (t_azimuth + 90.0) % 180.0
    if P <= 20 and B >= 45 and T < 40:
        return "SS", p_azimuth % 180.0
    if P <= 20 and 40 <= T < 52:
        return "TS", p_azimuth % 180.0
    if P <= 35 and T >= 52:
        return "TF", p_azimuth % 180.0
    return "U", float("nan")


def gmt_meca_lines(data, fmt: str) -> list[str]:
    """Lines for GMT's meca/psmeca: fmt 'a' (Aki & Richards: lon lat depth strike
    dip rake mag) or 'm' (moment tensor: lon lat depth mrr mtt mff mrt mrf mtf
    exponent, dyne-cm). The event name is written as the title column."""
    meta = data.meta or {}
    for key in ("lon", "lat", "depth"):
        if key not in meta:
            raise ValueError(f"the dataset has no '{key}' for the events (import a catalogue with locations)")
    names = meta.get("name", [str(i + 1) for i in range(len(data))])
    out = []
    planes = np.where((data.plane_choice == 2)[:, None], data.nodal[:, 1], data.nodal[:, 0])
    for i in range(len(data)):
        lon, lat, dep = meta["lon"][i], meta["lat"][i], meta["depth"][i]
        title = str(names[i]).replace(" ", "_")
        if fmt == "a":
            mw = meta.get("mw", [float("nan")] * len(data))[i]
            if not np.isfinite(mw):
                raise ValueError(f"event {names[i]} has no magnitude (needed by meca -Sa)")
            st, dp, rk = planes[i]
            out.append(f"{lon:.4f} {lat:.4f} {dep:.1f} {st:.0f} {dp:.0f} {rk:.0f} {mw:.2f} 0 0 {title}")
        elif fmt == "m":
            if not data.has_tensor(i):
                raise ValueError(f"event {names[i]} has no moment tensor (use the Aki & Richards format)")
            M = data.tensors[i]
            use = np.array([M[2, 2], M[1, 1], M[0, 0], -M[1, 2], M[0, 2], -M[0, 1]])  # rr tt pp rt rp tp
            ex = int(np.floor(np.log10(np.abs(use).max())))
            c = use / 10.0 ** ex
            out.append(f"{lon:.4f} {lat:.4f} {dep:.1f} " + " ".join(f"{x:.4f}" for x in c) + f" {ex} 0 0 {title}")
        else:
            raise ValueError(f"unknown GMT meca format {fmt!r}")
    return out


# ---------------------------------------------------------------------- first-motion polarities
def ray_vectors(azimuth, takeoff) -> np.ndarray:
    """Unit rays (E, N, Up) leaving the source: azimuth from north, takeoff angle
    from the downward vertical (0-180 deg; > 90 = upgoing)."""
    a, i = np.radians(np.asarray(azimuth, float)), np.radians(np.asarray(takeoff, float))
    return np.stack((np.sin(i) * np.sin(a), np.sin(i) * np.cos(a), -np.cos(i)), axis=-1)


POLARITY_CODES = {"C": 1, "U": 1, "+": 1, "1": 1, "D": -1, "-": -1, "-1": -1}


def parse_polarities(codes) -> np.ndarray:
    out = []
    for c in codes:
        key = str(c).strip().upper()
        if key not in POLARITY_CODES:
            raise ValueError(f"unknown polarity {c!r}: use C/U/+/1 (compression, up) or D/-/-1 (dilatation, down)")
        out.append(POLARITY_CODES[key])
    return np.asarray(out, int)


@dataclass(frozen=True)
class PolarityFit:
    best: tuple  # strike, dip, rake
    misfits: int  # wrong polarities of the best solution
    n: int
    acceptable: np.ndarray  # (k, 3) all grid solutions with misfits <= best + tolerance
    wrong: np.ndarray  # indices of the stations misfit by the best solution
    max_kagan: float  # largest Kagan angle between the best and an acceptable solution
    grid_steps: tuple


def fit_polarities(rays: np.ndarray, polarity: np.ndarray, *, strike_step: float, dip_step: float,
                   rake_step: float, tolerance: int) -> PolarityFit:
    """Grid search for the double couples that best explain first-motion
    polarities (sign of u.M.u: + compression). Among the solutions with the
    fewest wrong polarities, the best is the one whose correct stations lie
    farthest from the nodal planes (largest sum of p * u.M.u). ``tolerance``:
    extra misfits allowed in the set of acceptable solutions (as in FPFIT)."""
    rays = normalize(np.asarray(rays, float))
    pol = np.asarray(polarity, int)
    if len(rays) != len(pol) or len(rays) < 3:
        raise ValueError("at least 3 polarities with ray directions are needed")
    st = np.arange(0.0, 360.0, strike_step)
    dp = np.arange(dip_step, 90.0 + 1e-9, dip_step)
    rk = np.arange(-180.0, 180.0, rake_step)
    S, D, R = (g.ravel() for g in np.meshgrid(st, dp, rk, indexing="ij"))
    n, s = sdr_vectors(S, D, R)
    un = rays @ n.T  # (stations, mechanisms)
    us = rays @ s.T
    amp = 2.0 * un * us  # u.M.u for M = n s' + s n'
    score = pol[:, None] * amp
    mis = (score < 0).sum(axis=0)
    best_mis = int(mis.min())
    cand = np.flatnonzero(mis == best_mis)
    k = cand[np.argmax(score[:, cand].sum(axis=0))]
    best = (float(S[k]), float(D[k]), float(R[k]))
    acc = np.flatnonzero(mis <= best_mis + tolerance)
    P0 = np.array(mechanism_axes(*best))
    Pa, Ba, Ta = mechanism_axes(S[acc], D[acc], R[acc])
    kag = kagan_matrix(np.vstack((P0[0], Pa)), np.vstack((P0[1], Ba)), np.vstack((P0[2], Ta)))[0, 1:]
    return PolarityFit(best, best_mis, len(pol), np.column_stack((S[acc], D[acc], R[acc])),
                       np.flatnonzero(score[:, k] < 0), float(kag.max()) if len(kag) else 0.0,
                       (strike_step, dip_step, rake_step))
