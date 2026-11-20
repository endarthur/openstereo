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

__all__ = ["PlaneSet", "LineSet", "AzimuthSet", "FaultSet", "SmallCircleSet", "DATASET_TYPES"]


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
