"""Build datasets from tables, with an explicit column mapping."""
from __future__ import annotations

from dataclasses import dataclass

from .core.datasets import AzimuthSet, FaultSet, LineSet, PlaneSet, SmallCircleSet
from .core.io import Table
import numpy as np

from .core.orientation import line_to_vector, plane_upward_normal, strike_to_dipdir

IMPORT_TYPES = {
    "planes_dd": ("Planes - dip direction / dip", ["Dip direction", "Dip"]),
    "planes_rhr": ("Planes - strike (right-hand rule) / dip", ["Strike (RHR)", "Dip"]),
    "lines": ("Lines - trend / plunge", ["Trend", "Plunge"]),
    "azimuths": ("Azimuths only (e.g. lineaments)", ["Azimuth"]),
    "azimuths_length": ("Azimuths with length (e.g. lineaments)", ["Azimuth", "Length"]),
    "faults": ("Faults - dip dir / dip / trend / plunge / sense", ["Dip direction", "Dip", "Trend", "Plunge", "Sense"]),
    "faults_rhr": ("Faults - strike (RHR) / dip / trend / plunge / sense", ["Strike (RHR)", "Dip", "Trend", "Plunge", "Sense"]),
    "small_circles": ("Small circles - trend / plunge / half-angle", ["Axis trend", "Axis plunge", "Half-angle"]),
    "focal_sdr": ("Focal mechanisms - strike / dip / rake (Aki & Richards)", ["Strike", "Dip", "Rake"]),
    "focal_sdr_mag": ("Focal mechanisms - strike / dip / rake / magnitude", ["Strike", "Dip", "Rake", "Magnitude"]),
    "pmag_di": ("Paleomag directions - declination / inclination (geographic)", ["Declination", "Inclination"]),
    "pmag_di_bed": ("Paleomag directions - dec / inc / bedding dip direction / bedding dip",
                    ["Declination", "Inclination", "Bedding dip direction", "Bedding dip"]),
    "pmag_di_site": ("Paleomag directions - dec / inc / site latitude / site longitude",
                     ["Declination", "Inclination", "Site latitude", "Site longitude"]),
    "pmag_di_tc": ("Paleomag directions - declination / inclination (tilt-corrected)", ["Declination", "Inclination"]),
    "ams_s": ("Anisotropy tensors (.s) - x11 x22 x33 x12 x23 x13, x1 = N, x2 = E, x3 = down",
              ["x11", "x22", "x33", "x12", "x23", "x13"]),
    "ams_s_sigma": ("Anisotropy tensors (.s) with sigma - x11 x22 x33 x12 x23 x13 sigma",
                    ["x11", "x22", "x33", "x12", "x23", "x13", "sigma"]),
}


@dataclass
class ImportSpec:
    kind: str
    columns: list[int]  # one index per field of IMPORT_TYPES[kind]

    def to_dict(self):
        return {"kind": self.kind, "columns": self.columns}


def fault_line_misfit(table: Table, spec: ImportSpec) -> tuple[float, float]:
    """Mean and max angle (deg) between slickenlines and their planes for a
    fault import spec - a check of the column convention (dip direction vs.
    right-hand-rule strike): measured lines should lie on their planes."""
    if spec.kind not in ("faults", "faults_rhr"):
        raise ValueError("not a fault import")
    c = spec.columns
    f = table.float_column
    dd = f(c[0]) if spec.kind == "faults" else strike_to_dipdir(f(c[0]))
    n = plane_upward_normal(dd, f(c[1]))
    line = line_to_vector(f(c[2]), f(c[3]))
    m = np.degrees(np.arcsin(np.clip(np.abs(np.sum(n * line, axis=1)), 0.0, 1.0)))
    return float(m.mean()), float(m.max())


def _looks_like_s(table: Table) -> bool:
    """Six (or more) numeric columns whose first three add up to ~1 or to
    ~3 times the mean (trace-normalised tensors, PmagPy .s files)."""
    if table.n_columns < 6:
        return False
    try:
        t = sum(np.asarray(table.float_column(i), float) for i in range(3))
        off = [np.abs(np.asarray(table.float_column(i), float)) for i in range(3, 6)]
    except ValueError:
        return False
    return bool(np.all(np.abs(t - 1.0) < 0.02) and max(o.max() for o in off) < 0.2)


def guess_spec(table: Table) -> ImportSpec:
    n = table.n_columns
    if _looks_like_s(table):
        return ImportSpec("ams_s_sigma", list(range(7))) if n == 7 else ImportSpec("ams_s", list(range(6)))
    if n >= 5:
        dd = ImportSpec("faults", [0, 1, 2, 3, 4])
        rhr = ImportSpec("faults_rhr", [0, 1, 2, 3, 4])
        try:
            m_dd, m_rhr = fault_line_misfit(table, dd)[0], fault_line_misfit(table, rhr)[0]
        except ValueError:
            return dd
        # choose the convention that puts the slickenlines on their planes
        return rhr if m_rhr + 5.0 < m_dd else dd
    if n == 1:
        return ImportSpec("azimuths", [0])
    if n == 4:
        # dec / inc / bedding dip direction / bedding dip: a negative second
        # column is an inclination, never the dip of a plane
        try:
            if float(min(table.float_column(1))) < 0.0:
                return ImportSpec("pmag_di_bed", [0, 1, 2, 3])
        except ValueError:
            pass  # non-numeric column: fall through to the generic guess
    if n == 2:
        # a second column above 90 cannot be a dip/plunge -> azimuth/length
        try:
            if float(max(table.float_column(1))) > 90.0:
                return ImportSpec("azimuths_length", [0, 1])
        except ValueError:
            pass
    return ImportSpec("planes_dd", [0, 1])


def build_dataset(table: Table, spec: ImportSpec):
    fields = IMPORT_TYPES[spec.kind][1]
    if len(spec.columns) != len(fields):
        raise ValueError(f"{spec.kind} needs {len(fields)} columns")
    c = spec.columns
    f = table.float_column
    if spec.kind == "planes_dd":
        return PlaneSet(f(c[0]), f(c[1]))
    if spec.kind == "planes_rhr":
        return PlaneSet(strike_to_dipdir(f(c[0])), f(c[1]))
    if spec.kind == "lines":
        return LineSet(f(c[0]), f(c[1]))
    if spec.kind == "azimuths":
        return AzimuthSet(f(c[0]))
    if spec.kind == "azimuths_length":
        return AzimuthSet(f(c[0]), f(c[1]))
    if spec.kind in ("faults", "faults_rhr"):
        dd = f(c[0]) if spec.kind == "faults" else strike_to_dipdir(f(c[0]))
        return FaultSet(dd, f(c[1]), f(c[2]), f(c[3]), table.str_column(c[4]))
    if spec.kind == "small_circles":
        return SmallCircleSet(f(c[0]), f(c[1]), f(c[2]))
    if spec.kind in ("focal_sdr", "focal_sdr_mag"):
        from .core.datasets import FocalMechanismSet
        strike, dip, rake = f(c[0]), f(c[1]), f(c[2])
        if np.any((dip < 0) | (dip > 90)):
            raise ValueError("dips must be between 0 and 90 degrees (strike with the plane dipping to its right)")
        if np.any((rake < -180) | (rake > 360)):
            raise ValueError("rakes must be between -180 and 180 (or 0-360) degrees")
        rake = np.where(rake > 180, rake - 360, rake)
        meta = {"mw": [float(x) for x in f(c[3])]} if spec.kind == "focal_sdr_mag" else None
        return FocalMechanismSet.from_planes(np.column_stack((strike % 360.0, dip, rake)), meta=meta)
    if spec.kind in ("pmag_di", "pmag_di_tc"):
        from .core.datasets import DirectionSet
        return DirectionSet(f(c[0]), f(c[1]), coords="geographic" if spec.kind == "pmag_di" else "tilt-corrected")
    if spec.kind == "pmag_di_bed":
        from .core.datasets import DirectionSet
        return DirectionSet(f(c[0]), f(c[1]), bed_dipdir=f(c[2]), bed_dip=f(c[3]))
    if spec.kind == "pmag_di_site":
        from .core.datasets import DirectionSet
        return DirectionSet(f(c[0]), f(c[1]), site_lat=f(c[2]), site_lon=f(c[3]))
    if spec.kind in ("ams_s", "ams_s_sigma"):
        from .core.datasets import AMSSet
        S = np.column_stack([f(c[i]) for i in range(6)])
        return AMSSet(S, sigma=f(c[6]) if spec.kind == "ams_s_sigma" else None)
    raise ValueError(f"unknown import type {spec.kind!r}")
