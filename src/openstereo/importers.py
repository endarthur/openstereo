"""Build datasets from tables, with an explicit column mapping."""
from __future__ import annotations

from dataclasses import dataclass

from .core.datasets import AzimuthSet, FaultSet, LineSet, PlaneSet, SmallCircleSet
from . import registry as R
from .i18n import N_  # labels translated where shown
from .core.io import Table
import numpy as np

from .core.orientation import line_to_vector, plane_upward_normal, strike_to_dipdir

IMPORT_TYPES = R.IMPORT_TYPES  # key -> registry.ImportType (base and plugins)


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


def guess_spec(table: Table) -> ImportSpec:
    """The most likely import type for a table: the guesses of plugin import
    types first (highest priority first), then the base heuristics."""
    for t in sorted(IMPORT_TYPES.values(), key=lambda t: -t.priority):
        if t.guess is not None:
            cols = t.guess(table)
            if cols is not None:
                return ImportSpec(t.key, list(cols))
    n = table.n_columns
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
    return t.build(table, spec.columns)


def _register_base_types():
    def reg(key, label, fields, build):
        R.register_import_type(R.ImportType(key, label, fields, build))

    reg("planes_dd", N_("Planes - dip direction / dip"), [N_("Dip direction"), N_("Dip")],
        lambda t, c: PlaneSet(t.float_column(c[0]), t.float_column(c[1])))
    reg("planes_rhr", N_("Planes - strike (right-hand rule) / dip"), [N_("Strike (RHR)"), N_("Dip")],
        lambda t, c: PlaneSet(strike_to_dipdir(t.float_column(c[0])), t.float_column(c[1])))
    reg("lines", N_("Lines - trend / plunge"), [N_("Trend"), N_("Plunge")],
        lambda t, c: LineSet(t.float_column(c[0]), t.float_column(c[1])))
    reg("azimuths", N_("Azimuths only (e.g. lineaments)"), [N_("Azimuth")],
        lambda t, c: AzimuthSet(t.float_column(c[0])))
    reg("azimuths_length", N_("Azimuths with length (e.g. lineaments)"), [N_("Azimuth"), N_("Length")],
        lambda t, c: AzimuthSet(t.float_column(c[0]), t.float_column(c[1])))
    reg("faults", N_("Faults - dip dir / dip / trend / plunge / sense"),
        [N_("Dip direction"), N_("Dip"), N_("Trend"), N_("Plunge"), N_("Sense")],
        lambda t, c: FaultSet(t.float_column(c[0]), t.float_column(c[1]), t.float_column(c[2]),
                              t.float_column(c[3]), t.str_column(c[4])))
    reg("faults_rhr", N_("Faults - strike (RHR) / dip / trend / plunge / sense"),
        [N_("Strike (RHR)"), N_("Dip"), N_("Trend"), N_("Plunge"), N_("Sense")],
        lambda t, c: FaultSet(strike_to_dipdir(t.float_column(c[0])), t.float_column(c[1]), t.float_column(c[2]),
                              t.float_column(c[3]), t.str_column(c[4])))
    reg("small_circles", N_("Small circles - trend / plunge / half-angle"),
        [N_("Axis trend"), N_("Axis plunge"), N_("Half-angle")],
        lambda t, c: SmallCircleSet(t.float_column(c[0]), t.float_column(c[1]), t.float_column(c[2])))

_register_base_types()
