"""Paleomagnetic direction and anisotropy-tensor datasets (no Qt)."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from openstereo.core.datasets import compose_index as _compose
from openstereo.core.datasets import frozen as _frozen
from openstereo.core.datasets import replace_data
from openstereo.core.stats import EigenStats, eigen_stats
from openstereo.i18n import N_  # labels translated where shown

__all__ = ["DirectionSet", "AMSSet", "PMAG_COORDS", "AMS_COORDS"]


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


PMAG_COORDS = {"geographic": N_("geographic"), "tilt-corrected": N_("tilt-corrected (stratigraphic)"),
               "specimen": N_("specimen"), "vgp": N_("VGPs (longitude / latitude)")}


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
                groups = [(N_("all"), np.arange(len(self)), v)]
            else:
                m = self.polarity_mask() if len(self) >= 3 else np.ones(len(self), bool)
                i1, i2 = np.flatnonzero(m), np.flatnonzero(~m)
                if polarity == "split":
                    groups = [(N_("mode 1"), i1, v[i1]), (N_("mode 2"), i2, v[i2])]
                elif polarity == "common":
                    groups = [(N_("common polarity"), np.arange(len(self)), np.where(m[:, None], v, -v))]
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


AMS_COORDS = {"geographic": N_("geographic"), "tilt-corrected": N_("tilt-corrected (stratigraphic)")}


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

