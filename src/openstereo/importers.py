"""Build datasets from tables, with an explicit column mapping."""
from __future__ import annotations

from dataclasses import dataclass

from .core.datasets import AzimuthSet, FaultSet, LineSet, PlaneSet, SmallCircleSet
from . import registry as R
from .i18n import N_  # labels translated where shown
from .core.io import Table
from .core.faults import parse_senses
from .core.notation import looks_like_attitude, parse_direction
import numpy as np

from .core.orientation import line_to_vector, plane_upward_normal

IMPORT_TYPES = R.IMPORT_TYPES  # key -> registry.ImportType (base and plugins)


@dataclass
class ImportSpec:
    kind: str
    columns: list[int]  # one index per field of IMPORT_TYPES[kind]
    # fault imports: slickenlines farther than this from their plane (deg)
    # are left out (None keeps every row)
    max_misfit: float | None = None

    def to_dict(self):
        d = {"kind": self.kind, "columns": self.columns}
        if self.max_misfit is not None:
            d["max_misfit"] = self.max_misfit
        return d


FAULT_KINDS = ("faults", "faults_rhr")
DEFAULT_MAX_MISFIT = 20.0  # deg, as OpenStereo 2 (filteranglecheck)


def _fault_columns(table: Table, kind: str, c):
    """(dip direction, dip, trend, plunge) of a fault import."""
    dd, dip = table.attitude_columns(c[0], c[1], strike=(kind == "faults_rhr"))
    tr, pl = table.attitude_columns(c[2], c[3], dip_what="plunge")
    return dd, dip, tr, pl


def fault_misfits(table: Table, spec: ImportSpec) -> np.ndarray:
    """Angle (deg) between each slickenline and its plane for a fault import."""
    if spec.kind not in FAULT_KINDS:
        raise ValueError("not a fault import")
    dd, dip, tr, pl = _fault_columns(table, spec.kind, spec.columns)
    n = plane_upward_normal(dd, dip)
    line = line_to_vector(tr, pl)
    return np.degrees(np.arcsin(np.clip(np.abs(np.sum(n * line, axis=1)), 0.0, 1.0)))


def fault_line_misfit(table: Table, spec: ImportSpec) -> tuple[float, float]:
    """Mean and max angle (deg) between slickenlines and their planes for a
    fault import spec - a check of the column convention (dip direction vs.
    right-hand-rule strike): measured lines should lie on their planes."""
    m = fault_misfits(table, spec)
    return float(m.mean()), float(m.max())


def rejected_faults(table: Table, spec: ImportSpec) -> list[int]:
    """Source line numbers of the faults left out by ``spec.max_misfit``."""
    if spec.kind not in FAULT_KINDS or spec.max_misfit is None:
        return []
    m = fault_misfits(table, spec)
    return [table.line_numbers[k] for k in np.flatnonzero(m > spec.max_misfit)]


def _by_header(table: Table, names: dict[str, tuple[str, ...]]) -> list[int] | None:
    """Columns whose header names match, in the order of ``names``; None if
    any is missing."""
    if not table.header:
        return None
    head = [h.strip().lower().replace("_", " ") for h in table.header]
    out = []
    for aliases in names.values():
        j = next((i for i, h in enumerate(head) if h in aliases), None)
        if j is None:
            return None
        out.append(j)
    return out


_LINE_NAMES = {"trend": ("trend", "azimuth", "plunge direction", "plunge azimuth", "trd"),
               "plunge": ("plunge", "inclination", "plg")}
_PLANE_NAMES = {"dipdir": ("dip direction", "dipdir", "dip dir", "dd", "dipaz", "dip azimuth"),
                "dip": ("dip",)}
_RHR_NAMES = {"strike": ("strike", "strike rhr", "rhr"), "dip": ("dip",)}
_SC_NAMES = dict(_LINE_NAMES, alpha=("half-angle", "half angle", "alpha", "semi-apical angle",
                                     "apical angle", "cone", "radius", "angle"))


def guess_spec(table: Table) -> ImportSpec:
    """The most likely import type for a table: the guesses of plugin import
    types first (highest priority first), then the column names of the
    header, then the number of columns."""
    for t in sorted(IMPORT_TYPES.values(), key=lambda t: -t.priority):
        if t.guess is not None:
            cols = t.guess(table)
            if cols is not None:
                return ImportSpec(t.key, list(cols))
    n = table.n_columns
    if n >= 5:
        dd = ImportSpec("faults", [0, 1, 2, 3, 4], DEFAULT_MAX_MISFIT)
        rhr = ImportSpec("faults_rhr", [0, 1, 2, 3, 4], DEFAULT_MAX_MISFIT)
        try:
            m_dd, m_rhr = fault_line_misfit(table, dd)[0], fault_line_misfit(table, rhr)[0]
        except ValueError:
            return dd
        # choose the convention that puts the slickenlines on their planes
        return rhr if m_rhr + 5.0 < m_dd else dd
    for kind, names in (("small_circles", _SC_NAMES), ("lines", _LINE_NAMES),
                        ("planes_dd", _PLANE_NAMES), ("planes_rhr", _RHR_NAMES)):
        cols = _by_header(table, names)
        if cols is not None:
            return ImportSpec(kind, cols)
    if n == 1:
        return ImportSpec("azimuths", [0])
    if n == 2:
        # a second column above 90 cannot be a dip/plunge -> azimuth/length
        try:
            if float(max(table.float_column(1))) > 90.0:
                return ImportSpec("azimuths_length", [0, 1])
        except ValueError:
            pass
    return ImportSpec("planes_dd", [0, 1])


def build_dataset(table: Table, spec: ImportSpec):
    try:
        t = IMPORT_TYPES[spec.kind]
    except KeyError:
        raise ValueError(f"unknown import type {spec.kind!r}") from None
    if len(spec.columns) != len(t.fields):
        raise ValueError(f"{spec.kind} needs {len(t.fields)} columns")
    if spec.kind in FAULT_KINDS and spec.max_misfit is not None:
        m = fault_misfits(table, spec)
        keep = np.flatnonzero(m <= spec.max_misfit)
        if len(keep) == 0:
            raise ValueError(f"every slickenline is more than {spec.max_misfit:g}° from its plane - "
                             "check the columns")
        table = table.subset(keep)
    return t.build(table, spec.columns)


def _faults(t: Table, c, kind):
    dd, dip, tr, pl = _fault_columns(t, kind, c)
    sense = t.str_column(c[4])
    parse_senses(sense, t.line_numbers)  # unknown codes reported with their lines
    return FaultSet(dd, dip, tr, pl, sense)


def _register_base_types():
    def reg(key, label, fields, build):
        R.register_import_type(R.ImportType(key, label, fields, build))

    reg("planes_dd", N_("Planes - dip direction / dip"), [N_("Dip direction"), N_("Dip")],
        lambda t, c: PlaneSet(*t.attitude_columns(c[0], c[1])))
    reg("planes_rhr", N_("Planes - strike (right-hand rule) / dip"), [N_("Strike (RHR)"), N_("Dip")],
        lambda t, c: PlaneSet(*t.attitude_columns(c[0], c[1], strike=True)))
    reg("lines", N_("Lines - trend / plunge"), [N_("Trend"), N_("Plunge")],
        lambda t, c: LineSet(*t.attitude_columns(c[0], c[1], dip_what="plunge")))
    reg("azimuths", N_("Azimuths only (e.g. lineaments)"), [N_("Azimuth")],
        lambda t, c: AzimuthSet(np.array([parse_direction(x) for x in t.str_column(c[0])])
                                if _has_quadrants(t, c[0]) else t.float_column(c[0])))
    reg("azimuths_length", N_("Azimuths with length (e.g. lineaments)"), [N_("Azimuth"), N_("Length")],
        lambda t, c: AzimuthSet(t.float_column(c[0]), t.float_column(c[1], lo=0.0, what="length")))
    reg("faults", N_("Faults - dip dir / dip / trend / plunge / sense"),
        [N_("Dip direction"), N_("Dip"), N_("Trend"), N_("Plunge"), N_("Sense")],
        lambda t, c: _faults(t, c, "faults"))
    reg("faults_rhr", N_("Faults - strike (RHR) / dip / trend / plunge / sense"),
        [N_("Strike (RHR)"), N_("Dip"), N_("Trend"), N_("Plunge"), N_("Sense")],
        lambda t, c: _faults(t, c, "faults_rhr"))
    reg("small_circles", N_("Small circles - trend / plunge / half-angle"),
        [N_("Axis trend"), N_("Axis plunge"), N_("Half-angle")],
        lambda t, c: SmallCircleSet(*t.attitude_columns(c[0], c[1], dip_what="plunge"),
                                    t.float_column(c[2], lo=0.0, hi=180.0, what="half-angle")))


def _has_quadrants(t: Table, j: int) -> bool:
    return any(looks_like_attitude(x) for x in t.str_column(j, missing=""))


_register_base_types()
