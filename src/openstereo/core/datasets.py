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

__all__ = ["PlaneSet", "LineSet", "AzimuthSet", "FaultSet", "SmallCircleSet", "replace_data", "compose_index",
           "frozen"]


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

    @staticmethod
    def _density_key(method, n_nodes, weights, params) -> tuple:
        wkey = None if weights is None else hash(np.asarray(weights, float).tobytes())
        return (method, n_nodes, wkey, tuple(sorted(params.items())))

    def density(self, method: str, n_nodes: int, weights=None, *, compute: bool = True,
                **params) -> _density.DensityResult | None:
        """Density on ``n_nodes`` grid nodes, cached per parameters. With
        ``compute=False`` only a cached result is returned (None if there is
        none yet; see :meth:`density_job`)."""
        cache = self.__dict__.setdefault("_density_cache", {})
        key = self._density_key(method, n_nodes, weights, params)
        if key not in cache:
            if not compute:
                return None
            cache[key] = _density.density(self.vectors, method, n_nodes, weights=weights, **params)
        res = cache[key]
        if isinstance(res, Exception):  # computed elsewhere and failed (store_density)
            raise res
        return res

    def density_job(self, method: str, n_nodes: int, weights=None, **params) -> tuple:
        """(key, function) to compute a density elsewhere (a worker thread):
        ``function()`` returns the result, to be given to :meth:`store_density`."""
        vectors = self.vectors
        return (self._density_key(method, n_nodes, weights, params),
                lambda: _density.density(vectors, method, n_nodes, weights=weights, **params))

    def store_density(self, key, result) -> None:
        """Store a result, or the exception raised computing it, from elsewhere."""
        self.__dict__.setdefault("_density_cache", {})[key] = result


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


def compose_index(parent: np.ndarray | None, index: np.ndarray) -> np.ndarray:
    """Row indices of a subset in the original dataset (for subsets of subsets)."""
    return _compose(parent, index)


frozen = _frozen  # read-only float array (public name, for dataset classes of plugins)


def replace_data(d, **changes):
    """dataclasses.replace for frozen datasets (cached properties are not copied)."""
    from dataclasses import fields as _fields
    kw = {f.name: getattr(d, f.name) for f in _fields(d)}
    kw.update(changes)
    return type(d)(**kw)


