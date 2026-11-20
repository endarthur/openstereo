"""Earthquake focal-mechanism datasets (no Qt)."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from openstereo.core.datasets import FaultSet
from openstereo.core.datasets import compose_index as _compose
from openstereo.core.datasets import frozen as _frozen

__all__ = ["FocalMechanismSet", "focal_from_ndk", "focal_from_isc"]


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
        from openstereo.core.orientation import vector_to_line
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