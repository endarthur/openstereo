"""Immutable orientation datasets with cached derived quantities.

As in the original OpenStereo, statistics (eigenvectors, Fisher statistics,
density grids, ...) are computed once and reused by every plot. Here this
is done lazily with ``functools.cached_property`` / per-parameter caches,
and the raw arrays are read-only so cached results can never go stale.

Subsets (e.g. from an interactive selection) are new datasets that keep a
reference to the indices of their parent - raw data are never modified.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from . import density as _density
from . import dihedra as _dihedra
from . import paleostress as _paleostress
from .faults import pt_axes, slip_vectors
from .orientation import (
    dipdir_to_strike,
    line_to_vector,
    plane_to_pole,
    validate_dipdir_dip,
    validate_trend_plunge,
)
from .stats import EigenStats, FisherStats, eigen_stats, fisher_stats

__all__ = ["PlaneSet", "LineSet", "AzimuthSet", "FaultSet", "SmallCircleSet", "DirectionSet", "AMSSet",
           "DATASET_TYPES"]


def _frozen(a, dtype=float) -> np.ndarray:
    a = np.array(a, dtype=dtype, copy=True)
    a.setflags(write=False)
    return a


class _VectorStatsMixin:
    """Eigen/Fisher/density for datasets that expose ``vectors`` (axial)."""

    @property
    def vectors(self) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    @cached_property
    def eigen(self) -> EigenStats | None:
        return eigen_stats(self.vectors) if len(self.vectors) >= 3 else None

    def fisher(self, confidence: float) -> FisherStats | None:
        cache = self.__dict__.setdefault("_fisher_cache", {})
        if confidence not in cache:
            cache[confidence] = fisher_stats(self.vectors, confidence) if len(self.vectors) >= 2 else None
        return cache[confidence]

    def density(self, method: str, n_nodes: int, weights=None, **params) -> _density.DensityResult:
        cache = self.__dict__.setdefault("_density_cache", {})
        wkey = None if weights is None else hash(np.asarray(weights, float).tobytes())
        key = (method, n_nodes, wkey, tuple(sorted(params.items())))
        if key not in cache:
            cache[key] = _density.density(self.vectors, method, n_nodes, weights=weights, **params)
        return cache[key]


@dataclass(frozen=True, eq=False)
class PlaneSet(_VectorStatsMixin):
    dipdir: np.ndarray
    dip: np.ndarray
    parent_index: np.ndarray | None = field(default=None)
    kind = "planes"

    def __post_init__(self):
        validate_dipdir_dip(self.dipdir, self.dip)
        object.__setattr__(self, "dipdir", _frozen(np.asarray(self.dipdir, float) % 360.0))
        object.__setattr__(self, "dip", _frozen(self.dip))
        if self.dipdir.shape != self.dip.shape or self.dip.ndim != 1:
            raise ValueError("dipdir and dip must be 1-D arrays of equal length")

    def __len__(self):
        return len(self.dip)

    @cached_property
    def vectors(self) -> np.ndarray:
        """Lower-hemisphere poles."""
        return _frozen(plane_to_pole(self.dipdir, self.dip))

    @property
    def strike(self) -> np.ndarray:
        return dipdir_to_strike(self.dipdir)

    def subset(self, index) -> "PlaneSet":
        index = np.asarray(index)
        return PlaneSet(self.dipdir[index], self.dip[index], _compose(self.parent_index, index))


@dataclass(frozen=True, eq=False)
class LineSet(_VectorStatsMixin):
    trend: np.ndarray
    plunge: np.ndarray
    parent_index: np.ndarray | None = field(default=None)
    kind = "lines"

    def __post_init__(self):
        validate_trend_plunge(self.trend, self.plunge)
        object.__setattr__(self, "trend", _frozen(np.asarray(self.trend, float) % 360.0))
        object.__setattr__(self, "plunge", _frozen(self.plunge))
        if self.trend.shape != self.plunge.shape or self.trend.ndim != 1:
            raise ValueError("trend and plunge must be 1-D arrays of equal length")

    def __len__(self):
        return len(self.trend)

    @cached_property
    def vectors(self) -> np.ndarray:
        return _frozen(line_to_vector(self.trend, self.plunge))

    def subset(self, index) -> "LineSet":
        index = np.asarray(index)
        return LineSet(self.trend[index], self.plunge[index], _compose(self.parent_index, index))


@dataclass(frozen=True, eq=False)
class AzimuthSet:
    """Directions without plunge (e.g. lineaments) - rose diagrams only.

    ``length`` (optional, same units for all rows) allows rose diagrams
    weighted by length instead of by number of measurements.
    """

    azimuth: np.ndarray
    length: np.ndarray | None = field(default=None)
    parent_index: np.ndarray | None = field(default=None)
    kind = "azimuths"

    def __post_init__(self):
        a = np.asarray(self.azimuth, float)
        if a.ndim != 1 or not np.all(np.isfinite(a)):
            raise ValueError("azimuths must be a finite 1-D array")
        object.__setattr__(self, "azimuth", _frozen(a % 360.0))
        if self.length is not None:
            ln = np.asarray(self.length, float)
            if ln.shape != a.shape:
                raise ValueError("azimuth and length columns must have the same length")
            bad = np.flatnonzero(~np.isfinite(ln) | (ln <= 0))
            if bad.size:
                raise ValueError(f"lengths must be positive; offending rows (0-based): {bad[:20].tolist()}")
            object.__setattr__(self, "length", _frozen(ln))

    def __len__(self):
        return len(self.azimuth)

    @property
    def has_length(self) -> bool:
        return self.length is not None

    def subset(self, index) -> "AzimuthSet":
        index = np.asarray(index)
        return AzimuthSet(self.azimuth[index], None if self.length is None else self.length[index],
                          _compose(self.parent_index, index))


@dataclass(frozen=True, eq=False)
class SmallCircleSet:
    trend: np.ndarray
    plunge: np.ndarray
    alpha: np.ndarray  # half apical angle (deg)
    parent_index: np.ndarray | None = field(default=None)
    kind = "small_circles"

    def __post_init__(self):
        validate_trend_plunge(self.trend, self.plunge)
        a = np.asarray(self.alpha, float)
        if np.any((a <= 0) | (a > 90)):
            raise ValueError("small circle half-angle must be in (0, 90] degrees")
        object.__setattr__(self, "trend", _frozen(np.asarray(self.trend, float) % 360.0))
        object.__setattr__(self, "plunge", _frozen(self.plunge))
        object.__setattr__(self, "alpha", _frozen(a))

    def __len__(self):
        return len(self.trend)

    @cached_property
    def vectors(self) -> np.ndarray:
        return _frozen(line_to_vector(self.trend, self.plunge))

    def subset(self, index) -> "SmallCircleSet":
        index = np.asarray(index)
        return SmallCircleSet(self.trend[index], self.plunge[index], self.alpha[index],
                              _compose(self.parent_index, index))


@dataclass(frozen=True, eq=False)
class FaultSet:
    dipdir: np.ndarray
    dip: np.ndarray
    trend: np.ndarray
    plunge: np.ndarray
    sense: tuple[str, ...]
    parent_index: np.ndarray | None = field(default=None)
    kind = "faults"

    def __post_init__(self):
        validate_dipdir_dip(self.dipdir, self.dip)
        validate_trend_plunge(self.trend, self.plunge)
        object.__setattr__(self, "dipdir", _frozen(np.asarray(self.dipdir, float) % 360.0))
        object.__setattr__(self, "dip", _frozen(self.dip))
        object.__setattr__(self, "trend", _frozen(np.asarray(self.trend, float) % 360.0))
        object.__setattr__(self, "plunge", _frozen(self.plunge))
        object.__setattr__(self, "sense", tuple(str(s) for s in self.sense))
        n = len(self.dip)
        if not (len(self.dipdir) == len(self.trend) == len(self.plunge) == len(self.sense) == n):
            raise ValueError("all fault columns must have the same length")
        _ = self.kinematics  # validate sense codes and plane/line consistency now

    def __len__(self):
        return len(self.dip)

    @cached_property
    def planes(self) -> PlaneSet:
        return PlaneSet(self.dipdir, self.dip)

    @cached_property
    def lines(self) -> LineSet:
        return LineSet(self.trend, self.plunge)

    @cached_property
    def kinematics(self):
        """(n_up, slip, known, misfit_deg) - see :func:`faults.slip_vectors`."""
        return slip_vectors(self.dipdir, self.dip, self.trend, self.plunge, self.sense)

    @cached_property
    def pt(self):
        n, s, known, _ = self.kinematics
        return pt_axes(n[known], s[known])

    def dihedra(self, method: str, n_nodes: int, **params) -> _dihedra.DihedraResult:
        """Right-dihedra analysis (cached per method, grid and parameters)."""
        cache = self.__dict__.setdefault("_dihedra_cache", {})
        key = (method, n_nodes, tuple(sorted(params.items())))
        if key not in cache:
            n, s, known, _ = self.kinematics
            nodes = _density.fibonacci_hemisphere(n_nodes)
            res = _dihedra.right_dihedra_analysis(n[known], s[known], nodes, method, **params)
            idx = np.flatnonzero(known)  # map back to dataset rows
            cd = np.full(len(self), np.nan)
            cd[idx] = res.cd  # per dataset row (nan for faults of unknown sense)
            cache[key] = _dihedra.DihedraResult(res.method, res.nodes, res.values, idx[res.used],
                                                idx[res.rejected], cd, res.axes, res.ratio,
                                                res.sigma1_field, res.sigma3_field, res.info, res.raw_axes)
        return cache[key]

    def paleostress(self, method: str, **params) -> _paleostress.StressResult:
        """Stress inversion (cached per method and parameters)."""
        cache = self.__dict__.setdefault("_paleostress_cache", {})
        key = (method, tuple(sorted(params.items())))
        if key not in cache:
            n, s, known, _ = self.kinematics
            cache[key] = _paleostress.invert(n, s, known, method, **params)
        return cache[key]

    @staticmethod
    def _bootstrap_key(method, n_boot, seed, params):
        return (method, n_boot, seed, tuple(sorted(params.items())))

    def paleostress_bootstrap(self, method: str, n_boot: int, seed: int, *, compute: bool = True,
                              **params) -> _paleostress.BootstrapResult | None:
        """Bootstrap of a stress inversion (cached per method, parameters, size
        and seed). With ``compute=False`` only a cached result is returned
        (None if not computed yet) - used by the plots, while the GUI computes
        it in a background process (:meth:`bootstrap_job` / :meth:`store_bootstrap`)."""
        cache = self.__dict__.setdefault("_bootstrap_cache", {})
        key = self._bootstrap_key(method, n_boot, seed, params)
        if key not in cache:
            if not compute:
                return None
            n, s, known, _ = self.kinematics
            try:
                cache[key] = _paleostress.bootstrap(n, s, known, method, n_boot=n_boot, seed=seed, **params)
            except ValueError as exc:
                cache[key] = exc  # remembered so that a failed bootstrap is not restarted
        if isinstance(cache[key], ValueError):
            raise cache[key]
        return cache[key]

    def bootstrap_job(self, method: str, n_boot: int, seed: int, **params) -> tuple:
        """(key, picklable arguments of core.paleostress.bootstrap) for a worker process."""
        n, s, known, _ = self.kinematics
        return (self._bootstrap_key(method, n_boot, seed, params),
                (n, s, known, method), dict(n_boot=n_boot, seed=seed, **params))

    def store_bootstrap(self, key, result) -> None:
        """Store a result (or ValueError) computed elsewhere."""
        self.__dict__.setdefault("_bootstrap_cache", {})[key] = result

    def subset(self, index) -> "FaultSet":
        index = np.asarray(index)
        if index.dtype == bool:
            index = np.flatnonzero(index)
        return FaultSet(self.dipdir[index], self.dip[index], self.trend[index], self.plunge[index],
                        tuple(self.sense[i] for i in index), _compose(self.parent_index, index))


def _compose(parent: np.ndarray | None, index: np.ndarray) -> np.ndarray:
    idx = np.flatnonzero(index) if index.dtype == bool else index
    return _frozen(idx if parent is None else parent[idx], dtype=int)


DATASET_TYPES = {
    "planes": PlaneSet,
    "lines": LineSet,
    "azimuths": AzimuthSet,
    "faults": FaultSet,
    "small_circles": SmallCircleSet,
}


@dataclass(frozen=True, eq=False)
class FocalMechanismSet(FaultSet):
    """Earthquake focal mechanisms. Behaves as a FaultSet built from one of the
    two nodal planes (``fault_plane`` 1 or 2, the same for all events), so every
    fault tool (P/T, right dihedra, paleostress, rose) applies; keeps both
    nodal planes, the moment tensors (if any) and the event information.

    nodal: (n, 2, 3) strike/dip/rake of both planes (Aki & Richards 1980).
    tensors: (n, 3, 3) moment tensors in E, N, Up and dyne-cm, or None.
    meta: dict of per-event lists (name, time, lat, lon, depth, mw, region).
    """
    nodal: np.ndarray | None = field(default=None)
    fault_plane: int | tuple = 1  # 1, 2, or one value per event
    tensors: np.ndarray | None = field(default=None)
    meta: dict | None = field(default=None)
    is_focal = True

    @classmethod
    def from_planes(cls, sdr1, sdr2=None, fault_plane: int = 1, tensors=None, meta=None, parent_index=None):
        from .focal import auxiliary_plane, fault_columns
        sdr1 = np.atleast_2d(np.asarray(sdr1, float))
        if sdr2 is None:
            sdr2 = np.column_stack(auxiliary_plane(sdr1[:, 0], sdr1[:, 1], sdr1[:, 2]))
        sdr2 = np.atleast_2d(np.asarray(sdr2, float))
        if sdr1.shape != sdr2.shape or sdr1.shape[1] != 3:
            raise ValueError("nodal planes must be (n, 3) arrays of strike, dip, rake")
        fp = np.asarray(fault_plane)
        if fp.ndim == 0:
            if int(fp) not in (1, 2):
                raise ValueError("fault_plane must be 1 or 2 (or one value per event)")
            fault_plane = int(fp)
            use = sdr1 if fault_plane == 1 else sdr2
        else:
            if fp.shape != (len(sdr1),) or not np.isin(fp, (1, 2)).all():
                raise ValueError("per-event fault planes must be 1 or 2, one per event")
            fault_plane = tuple(int(x) for x in fp)
            use = np.where((fp == 2)[:, None], sdr2, sdr1)
        dd, d, t, p, sense = fault_columns(use[:, 0], use[:, 1], use[:, 2])
        n = len(sdr1)
        if tensors is not None:
            tensors = np.asarray(tensors, float)
            if tensors.shape != (n, 3, 3):
                raise ValueError("one 3x3 moment tensor per event is needed")
        if meta is not None:
            bad = [k for k, v in meta.items() if len(v) != n]
            if bad:
                raise ValueError(f"event information {bad} does not have one value per event")
        return cls(dd, d, t, p, sense, parent_index, _frozen(np.stack((sdr1, sdr2), axis=1)), fault_plane,
                   None if tensors is None else _frozen(tensors), meta)

    @property
    def plane_choice(self) -> np.ndarray:
        """Fault plane (1 or 2) of every event."""
        fp = np.asarray(self.fault_plane)
        return np.full(len(self), int(fp)) if fp.ndim == 0 else fp.astype(int)

    def with_fault_plane(self, fault_plane) -> "FocalMechanismSet":
        return FocalMechanismSet.from_planes(self.nodal[:, 0], self.nodal[:, 1], fault_plane, self.tensors,
                                             self.meta, self.parent_index)

    @cached_property
    def axes_pbt(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """P, B, T axes: of the moment tensor when available (tensors with NaN
        = not given for that event), else of the double couple."""
        from .focal import mechanism_axes, pbt_axes
        P, B, T = mechanism_axes(self.nodal[:, 0, 0], self.nodal[:, 0, 1], self.nodal[:, 0, 2])
        if self.tensors is not None:
            ok = np.all(np.isfinite(self.tensors), axis=(1, 2))
            if ok.any():
                Pm, Bm, Tm, _ = pbt_axes(self.tensors[ok])
                P, B, T = P.copy(), B.copy(), T.copy()
                P[ok], B[ok], T[ok] = Pm, Bm, Tm
        return P, B, T

    def has_tensor(self, i: int) -> bool:
        return self.tensors is not None and bool(np.all(np.isfinite(self.tensors[i])))

    @cached_property
    def classes(self) -> list[str]:
        from .focal import fmc_class
        P, B, T = self.axes_pbt
        pl = lambda v: np.degrees(np.arcsin(np.clip(-v[:, 2], -1, 1)))  # noqa: E731
        pt, pb, pp = pl(T), pl(B), pl(P)
        return [fmc_class(pt[i], pb[i], pp[i]) for i in range(len(self))]

    @cached_property
    def wsm(self) -> list[tuple[str, float]]:
        """(regime, SHmax azimuth) of each event (Zoback 1992; World Stress Map)."""
        from .focal import wsm_regime
        from .orientation import vector_to_line
        P, B, T = self.axes_pbt
        (tp, pp), (tb, pb), (tt, pt_) = vector_to_line(P), vector_to_line(B), vector_to_line(T)
        return [wsm_regime(pp[i], tp[i], pb[i], tb[i], pt_[i], tt[i]) for i in range(len(self))]

    def subset(self, index) -> "FocalMechanismSet":
        index = np.asarray(index)
        if index.dtype == bool:
            index = np.flatnonzero(index)
        meta = None if self.meta is None else {k: [v[i] for i in index] for k, v in self.meta.items()}
        fp = self.fault_plane if isinstance(self.fault_plane, int) else self.plane_choice[index]
        return FocalMechanismSet.from_planes(self.nodal[index, 0], self.nodal[index, 1], fp,
                                             None if self.tensors is None else self.tensors[index], meta,
                                             _compose(self.parent_index, index))


def focal_from_ndk(events, fault_plane: int = 1) -> FocalMechanismSet:
    """FocalMechanismSet from parsed GCMT NDK events (:func:`focal.parse_ndk`)."""
    from .focal import mt_use_to_enu
    sdr1 = np.array([e.plane1 for e in events], float)
    sdr2 = np.array([e.plane2 for e in events], float)
    tens = np.array([mt_use_to_enu(e.mrr, e.mtt, e.mpp, e.mrt, e.mrp, e.mtp) * 10.0 ** e.exponent
                     for e in events])
    meta = {"name": [e.name for e in events], "time": [e.time for e in events],
            "lat": [e.lat for e in events], "lon": [e.lon for e in events],
            "depth": [e.depth for e in events], "mw": [round(e.mw, 2) for e in events],
            "region": [e.region for e in events]}
    return FocalMechanismSet.from_planes(sdr1, sdr2, fault_plane, tens, meta)


def focal_from_isc(solutions, fault_plane: int = 1) -> FocalMechanismSet:
    """FocalMechanismSet from parsed ISC solutions (:func:`focal.parse_isc_focal`).
    Missing second planes are computed; missing tensors are NaN."""
    from .focal import auxiliary_plane
    sdr1 = np.array([s.plane1 for s in solutions], float)
    sdr2 = np.array([s.plane2 if s.plane2 is not None else
                     tuple(float(x) for x in auxiliary_plane(*s.plane1)) for s in solutions], float)
    tens = np.array([s.tensor if s.tensor is not None else np.full((3, 3), np.nan) for s in solutions])
    meta = {"name": [f"{s.event_id} {s.author}" for s in solutions], "event_id": [s.event_id for s in solutions],
            "author": [s.author for s in solutions], "time": [s.time for s in solutions],
            "lat": [s.lat for s in solutions], "lon": [s.lon for s in solutions],
            "depth": [s.depth for s in solutions],
            "mw": [round(s.mw, 2) if np.isfinite(s.mw) else float("nan") for s in solutions],
            "region": [s.author for s in solutions]}
    return FocalMechanismSet.from_planes(sdr1, sdr2, fault_plane, tens if np.isfinite(tens).any() else None, meta)


# ====================================================================== paleomagnetism
def _optional(a, n: int, name: str) -> np.ndarray | None:
    """Optional per-row float column (NaN allowed = missing)."""
    if a is None:
        return None
    a = np.asarray(a, float)
    if a.shape != (n,):
        raise ValueError(f"{name}: one value per row is needed ({n}), got shape {a.shape}")
    return _frozen(a)


def _subset_opt(a, index):
    return None if a is None else a[index]


PMAG_COORDS = {"geographic": "geographic", "tilt-corrected": "tilt-corrected (stratigraphic)",
               "specimen": "specimen", "vgp": "VGPs (longitude / latitude)"}


@dataclass(frozen=True, eq=False)
class DirectionSet:
    """Paleomagnetic directions (vectors: declination / inclination, I > 0 down).

    Optional per-row columns (NaN = missing): ``bed_dipdir``/``bed_dip``
    (bedding, for the tilt correction and fold test), ``site_lat``/``site_lon``
    (for VGPs), ``alpha95`` (site cones, for dp/dm), ``intensity``.
    ``coords`` records the coordinate system of dec/inc. For ``coords ==
    'vgp'`` the rows are poles: dec = longitude, inc = latitude.
    """
    dec: np.ndarray
    inc: np.ndarray
    names: tuple = ()
    bed_dipdir: np.ndarray | None = None
    bed_dip: np.ndarray | None = None
    site_lat: np.ndarray | None = None
    site_lon: np.ndarray | None = None
    alpha95: np.ndarray | None = None
    intensity: np.ndarray | None = None
    coords: str = "geographic"
    parent_index: np.ndarray | None = field(default=None)
    kind = "directions"

    def __post_init__(self):
        dec = np.asarray(self.dec, float)
        inc = np.asarray(self.inc, float)
        if dec.ndim != 1 or dec.shape != inc.shape:
            raise ValueError("declination and inclination must be 1-D columns of equal length")
        bad = np.flatnonzero(~np.isfinite(dec) | ~np.isfinite(inc) | (np.abs(inc) > 90))
        if bad.size:
            raise ValueError(f"declinations must be finite and inclinations within ±90°; "
                             f"offending rows (0-based): {bad[:20].tolist()}")
        if self.coords not in PMAG_COORDS:
            raise ValueError(f"unknown coordinate system {self.coords!r}")
        n = dec.size
        object.__setattr__(self, "dec", _frozen(dec % 360.0))
        object.__setattr__(self, "inc", _frozen(inc))
        names = tuple(str(x) for x in self.names) if len(self.names) else tuple(str(i + 1) for i in range(n))
        if len(names) != n:
            raise ValueError("one name per direction is needed")
        object.__setattr__(self, "names", names)
        for f_ in ("bed_dipdir", "bed_dip", "site_lat", "site_lon", "alpha95", "intensity"):
            object.__setattr__(self, f_, _optional(getattr(self, f_), n, f_))
        if (self.bed_dipdir is None) != (self.bed_dip is None):
            raise ValueError("bedding needs both dip direction and dip")
        if self.bed_dip is not None:
            b = self.bed_dip[np.isfinite(self.bed_dip)]
            if np.any((b < 0) | (b > 180)):
                raise ValueError("bedding dips must be within [0, 180]°")

    def __len__(self):
        return len(self.dec)

    @cached_property
    def vectors(self) -> np.ndarray:
        """Unit vectors (E, N, Up), full sphere (not axes)."""
        from .paleomag import di_to_vector
        return _frozen(di_to_vector(self.dec, self.inc))

    @property
    def display_vectors(self) -> np.ndarray:
        """Lower-hemisphere equivalents: where the directions plot on the
        stereonet (upward directions mirrored through the horizontal, i.e. at
        the same declination - the paleomagnetic convention)."""
        v = self.vectors.copy()
        v[:, 2] = -np.abs(v[:, 2])
        return v

    @property
    def has_bedding(self) -> bool:
        return self.bed_dip is not None and bool(np.all(np.isfinite(self.bed_dip)) and
                                                 np.all(np.isfinite(self.bed_dipdir)))

    @property
    def has_sites(self) -> bool:
        return self.site_lat is not None and bool(np.all(np.isfinite(self.site_lat)) and
                                                  np.all(np.isfinite(self.site_lon)))

    @cached_property
    def eigen(self) -> EigenStats | None:
        return eigen_stats(self.vectors) if len(self) >= 3 else None

    def _cache(self, name, key, fn):
        c = self.__dict__.setdefault(name, {})
        if key not in c:
            c[key] = fn()
        return c[key]

    def polarity_mask(self) -> np.ndarray:
        """Mode 1 (within 90° of the downward principal direction)."""
        from .paleomag import split_polarity
        return self._cache("_pol", 0, lambda: split_polarity(self.vectors))

    def fisher_groups(self, confidence: float, polarity: str) -> list:
        """[(label, row indices, PmagFisher)] for polarity 'all', 'split'
        (each mode) or 'common' (mode 2 inverted and combined)."""
        from .paleomag import fisher_mean

        def compute():
            v = self.vectors
            if polarity == "all":
                groups = [("all", np.arange(len(self)), v)]
            else:
                m = self.polarity_mask() if len(self) >= 3 else np.ones(len(self), bool)
                i1, i2 = np.flatnonzero(m), np.flatnonzero(~m)
                if polarity == "split":
                    groups = [("mode 1", i1, v[i1]), ("mode 2", i2, v[i2])]
                elif polarity == "common":
                    groups = [("common polarity", np.arange(len(self)), np.where(m[:, None], v, -v))]
                else:
                    raise ValueError(f"unknown polarity option {polarity!r}")
            return [(lab, idx, fisher_mean(vv, confidence)) for lab, idx, vv in groups if len(idx) >= 2]
        return self._cache("_fisher", (confidence, polarity), compute)

    def tilt_corrected(self, fraction: float = 1.0) -> "DirectionSet":
        from .paleomag import tilt_correct, vector_to_di
        if self.coords != "geographic":
            raise ValueError(f"the tilt correction applies to geographic directions (these are {self.coords})")
        if not self.has_bedding:
            raise ValueError("the tilt correction needs a bedding attitude for every direction")
        d, i = vector_to_di(tilt_correct(self.vectors, self.bed_dipdir, self.bed_dip, fraction))
        return replace_data(self, dec=d, inc=i, coords="tilt-corrected", parent_index=None)

    def vgp(self):
        from .paleomag import vgp
        if self.coords == "vgp":
            raise ValueError("these rows are already VGPs")
        if not self.has_sites:
            raise ValueError("VGPs need the site latitude and longitude of every direction")
        return self._cache("_vgp", 0, lambda: vgp(self.dec, self.inc, self.site_lat, self.site_lon, self.alpha95))

    def vgp_set(self) -> "DirectionSet":
        r = self.vgp()
        return DirectionSet(r.lon, r.lat, self.names, coords="vgp")

    def fold_test(self, **params):
        from .paleomag import fold_test_bootstrap
        if self.coords != "geographic":
            raise ValueError("the fold test starts from geographic (in situ) directions")
        if not self.has_bedding:
            raise ValueError("the fold test needs a bedding attitude for every direction")
        key = tuple(sorted(params.items()))
        return self._cache("_fold", key, lambda: fold_test_bootstrap(self.vectors, self.bed_dipdir, self.bed_dip,
                                                                     **params))

    def fold_test_mcelhinny(self):
        from .paleomag import fold_test_mcelhinny
        if self.coords != "geographic" or not self.has_bedding:
            raise ValueError("the fold test needs geographic directions with bedding")
        return self._cache("_mcel", 0, lambda: fold_test_mcelhinny(self.vectors, self.bed_dipdir, self.bed_dip))

    def reversal_test(self, **params):
        from .paleomag import reversal_test
        key = tuple(sorted(params.items()))
        return self._cache("_rev", key, lambda: reversal_test(self.vectors, **params))

    def subset(self, index) -> "DirectionSet":
        index = np.asarray(index)
        idx = np.flatnonzero(index) if index.dtype == bool else index
        return DirectionSet(self.dec[idx], self.inc[idx], tuple(self.names[i] for i in idx),
                            _subset_opt(self.bed_dipdir, idx), _subset_opt(self.bed_dip, idx),
                            _subset_opt(self.site_lat, idx), _subset_opt(self.site_lon, idx),
                            _subset_opt(self.alpha95, idx), _subset_opt(self.intensity, idx),
                            self.coords, _compose(self.parent_index, idx))


def replace_data(d, **changes):
    """dataclasses.replace for frozen datasets (cached properties are not copied)."""
    from dataclasses import fields as _fields
    kw = {f.name: getattr(d, f.name) for f in _fields(d)}
    kw.update(changes)
    return type(d)(**kw)


AMS_COORDS = {"geographic": "geographic", "tilt-corrected": "tilt-corrected (stratigraphic)"}


@dataclass(frozen=True, eq=False)
class AMSSet:
    """Specimen anisotropy tensors (AMS, or AARM/ATRM) - see :mod:`core.ams`.

    ``s``: (n, 6) elements (x11, x22, x33, x12, x23, x13) with x1 = North,
    x2 = East, x3 = Down, as in PmagPy/MagIC; stored as read.
    ``sigma``: per-specimen standard error of the fit (optional),
    ``bulk``: mean susceptibility (optional), ``groups``: sample/site of
    each specimen (optional).
    """
    s: np.ndarray
    names: tuple = ()
    sigma: np.ndarray | None = None
    bulk: np.ndarray | None = None
    groups: tuple = ()
    bed_dipdir: np.ndarray | None = None
    bed_dip: np.ndarray | None = None
    coords: str = "geographic"
    aniso_type: str = "AMS"
    parent_index: np.ndarray | None = field(default=None)
    kind = "ams"

    def __post_init__(self):
        s = np.atleast_2d(np.asarray(self.s, float))
        if s.ndim != 2 or s.shape[1] != 6:
            raise ValueError("anisotropy tensors need 6 elements per specimen")
        bad = np.flatnonzero(~np.all(np.isfinite(s), axis=1))
        if bad.size:
            raise ValueError(f"tensor elements must be finite; offending rows (0-based): {bad[:20].tolist()}")
        n = s.shape[0]
        if self.coords not in AMS_COORDS:
            raise ValueError(f"unknown coordinate system {self.coords!r}")
        object.__setattr__(self, "s", _frozen(s))
        names = tuple(str(x) for x in self.names) if len(self.names) else tuple(str(i + 1) for i in range(n))
        if len(names) != n:
            raise ValueError("one name per specimen is needed")
        object.__setattr__(self, "names", names)
        groups = tuple(str(x) for x in self.groups) if len(self.groups) else ()
        if groups and len(groups) != n:
            raise ValueError("one group (sample/site) per specimen is needed")
        object.__setattr__(self, "groups", groups)
        for f_ in ("sigma", "bulk", "bed_dipdir", "bed_dip"):
            object.__setattr__(self, f_, _optional(getattr(self, f_), n, f_))
        vals = self.principal[0]
        if np.any(vals <= 0):
            rows = np.flatnonzero(np.any(vals <= 0, axis=1))
            raise ValueError(f"tensors must be positive definite (susceptibility); offending rows: {rows[:20].tolist()}")

    def __len__(self):
        return self.s.shape[0]

    @cached_property
    def tensors(self) -> np.ndarray:
        from .ams import s6_to_tensor
        return _frozen(s6_to_tensor(self.s))

    @cached_property
    def principal(self) -> tuple[np.ndarray, np.ndarray]:
        """(eigenvalues (n, 3) k1 >= k2 >= k3, eigenvectors (n, 3, 3) rows V1, V2, V3)."""
        from .ams import eigen
        vals, vecs = eigen(self.tensors)
        return _frozen(vals), _frozen(vecs)

    @property
    def vectors(self) -> np.ndarray:
        """k1 axes (used for selection on the stereonet)."""
        return self.principal[1][:, 0, :]

    @cached_property
    def shape(self):
        from .ams import shape_parameters
        return shape_parameters(self.principal[0])

    @property
    def has_bedding(self) -> bool:
        return self.bed_dip is not None and bool(np.all(np.isfinite(self.bed_dip)) and
                                                 np.all(np.isfinite(self.bed_dipdir)))

    @cached_property
    def hext(self):
        from .ams import hext_site
        return hext_site(self.s)

    def bootstrap(self, n_boot: int, seed: int, confidence: float):
        from .ams import bootstrap_ams
        c = self.__dict__.setdefault("_boot", {})
        key = (n_boot, seed, confidence)
        if key not in c:
            c[key] = bootstrap_ams(self.s, n_boot=n_boot, seed=seed, confidence=confidence)
        return c[key]

    def tilt_corrected(self) -> "AMSSet":
        from .ams import tensor_to_s6
        from .paleomag import tilt_rotations
        if self.coords != "geographic":
            raise ValueError("the tilt correction applies to tensors in geographic coordinates")
        if not self.has_bedding:
            raise ValueError("the tilt correction needs a bedding attitude for every specimen")
        R = tilt_rotations(self.bed_dipdir, self.bed_dip)
        T = R @ self.tensors @ np.swapaxes(R, -1, -2)
        return replace_data(self, s=tensor_to_s6(T), coords="tilt-corrected", parent_index=None)

    def subset(self, index) -> "AMSSet":
        index = np.asarray(index)
        idx = np.flatnonzero(index) if index.dtype == bool else index
        return AMSSet(self.s[idx], tuple(self.names[i] for i in idx), _subset_opt(self.sigma, idx),
                      _subset_opt(self.bulk, idx), tuple(self.groups[i] for i in idx) if self.groups else (),
                      _subset_opt(self.bed_dipdir, idx), _subset_opt(self.bed_dip, idx), self.coords,
                      self.aniso_type, _compose(self.parent_index, idx))


DATASET_TYPES.update({"directions": DirectionSet, "ams": AMSSet})
