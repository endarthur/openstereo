"""Readers for paleomagnetic files: MagIC tables (data model 3.0 and the
older 2.5 tables) with directions or anisotropy tensors.

MagIC text format: line 1 ``tab <table name>`` (or ``tab delimited``),
line 2 the column names, then one tab-separated row per record; ``>>>>>>``
separates tables in a combined file (e.g. a whole MagIC contribution);
:func:`read_magic_tables` reads them all. Files may start with a UTF-8 BOM.
Column names follow https://www2.earthref.org/MagIC/data-models/3.0
(``dir_dec``, ``dir_inc``, ``dir_tilt_correction``, ``bed_dip_direction``,
``bed_dip``, ``lat``, ``lon``, ``dir_alpha95``, ``aniso_s``,
``aniso_s_sigma``, ``aniso_tilt_correction``, ``aniso_type`` ...).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from openstereo.i18n import N_

__all__ = ["MagicTable", "read_magic", "read_magic_tables", "magic_table_has_data", "looks_like_magic", "magic_tilt_corrections", "directions_from_magic",
           "ams_from_magic", "MAGIC_TILT_LABELS"]

# labels translated where shown
MAGIC_TILT_LABELS = {-1.0: N_("specimen coordinates"), 0.0: N_("geographic (in situ)"), 100.0: N_("tilt-corrected")}

# MagIC 2.5 column names -> 3.0
_V25 = {"er_site_name": "site", "er_sample_name": "sample", "er_specimen_name": "specimen",
        "site_lat": "lat", "site_lon": "lon", "site_dec": "dir_dec", "site_inc": "dir_inc",
        "site_alpha95": "dir_alpha95", "site_k": "dir_k", "site_n": "dir_n_samples",
        "site_tilt_correction": "dir_tilt_correction", "sample_dec": "dir_dec", "sample_inc": "dir_inc",
        "sample_tilt_correction": "dir_tilt_correction", "specimen_dec": "dir_dec", "specimen_inc": "dir_inc",
        "specimen_tilt_correction": "dir_tilt_correction", "sample_bed_dip_direction": "bed_dip_direction",
        "sample_bed_dip": "bed_dip", "site_bed_dip_direction": "bed_dip_direction", "site_bed_dip": "bed_dip",
        "anisotropy_sigma": "aniso_s_sigma", "anisotropy_type": "aniso_type",
        "anisotropy_tilt_correction": "aniso_tilt_correction", "anisotropy_mean": "aniso_s_mean",
        "anisotropy_n": "aniso_s_n_measurements"}


@dataclass
class MagicTable:
    name: str  # table name as declared (e.g. "sites", "pmag_sites", "rmag_anisotropy")
    columns: list[str]  # MagIC 3.0 names (2.5 names translated)
    rows: list[dict[str, str]]
    path: str

    @property
    def level(self) -> str:
        """Name column of the table: specimen, sample, site or location."""
        for key in ("specimen", "sample", "site", "location"):
            if self.name.rstrip("s").endswith(key) or self.name.endswith(key + "s"):
                return key
        for key in ("specimen", "sample", "site", "location"):
            if key in self.columns:
                return key
        raise ValueError(f"cannot tell the level (specimen/sample/site) of MagIC table {self.name!r}")


def looks_like_magic(path) -> bool:
    try:
        with open(path, encoding="utf-8-sig", errors="replace") as f:  # S28: Excel/Windows BOM
            first = f.readline()
    except OSError:
        return False
    return first.strip().lower().startswith("tab") and len(first.split()) >= 2


def read_magic_tables(path) -> list[MagicTable]:
    """Every table of a MagIC file, in file order (tables separated by a line
    of '>>>>'; tables without records are left out). S28: the BOM some
    editors write is ignored, and all tables of a combined file are read."""
    path = Path(path)
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    blocks: list[list[str]] = [[]]
    for ln in lines:
        if ln.startswith(">>>>"):
            blocks.append([])
        else:
            blocks[-1].append(ln)
    tables = []
    for i, block in enumerate(blocks):
        while block and not block[0].strip():
            block = block[1:]
        if not block and i > 0:
            continue  # trailing separator
        if len(block) < 2 or not block[0].strip().lower().startswith("tab"):
            where = "" if i == 0 else f" (table {i + 1})"
            raise ValueError(f"{path.name}{where}: not a MagIC table (first line must be 'tab <table name>')")
        name = block[0].split("\t")[1].strip() if "\t" in block[0] else block[0].split()[-1].strip()
        cols = [_V25.get(c.strip(), c.strip()) for c in block[1].split("\t")]
        rows = []
        for ln in block[2:]:
            if not ln.strip():
                continue
            vals = ln.split("\t")
            rows.append({c: (vals[j].strip() if j < len(vals) else "") for j, c in enumerate(cols)})
        if rows:
            tables.append(MagicTable(name, cols, rows, str(path)))
    if not tables:
        raise ValueError(f"{path.name}: the MagIC file has no records")
    return tables


def magic_table_has_data(table: MagicTable) -> bool:
    """True if the table has directions (dir_dec/dir_inc) or anisotropy tensors."""
    return any((r.get("dir_dec") and r.get("dir_inc")) or _aniso_s(r) is not None for r in table.rows)


def read_magic(path, table: str | None = None) -> MagicTable:
    """One table of a MagIC file: the one named ``table``, or - when None -
    the only table with directions or tensors (ValueError if there are
    several: name one)."""
    tables = read_magic_tables(path)
    name = Path(path).name
    if table is not None:
        match = [t for t in tables if t.name == table]
        if not match:
            raise ValueError(f"{name}: no MagIC table {table!r}; tables: " + ", ".join(t.name for t in tables))
        return match[0]
    if len(tables) == 1:
        return tables[0]
    with_data = [t for t in tables if magic_table_has_data(t)]
    if len(with_data) == 1:
        return with_data[0]
    if not with_data:
        return tables[0]  # reported by the caller as a table without directions or tensors
    raise ValueError(f"{name}: several MagIC tables with directions or tensors - choose one: "
                     + ", ".join(t.name for t in with_data))


def _num(x: str) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def magic_tilt_corrections(table: MagicTable, prefix: str = "dir") -> list[float]:
    """Tilt corrections present in rows that carry directions (prefix 'dir')
    or tensors (prefix 'aniso')."""
    key = f"{prefix}_tilt_correction"
    if prefix == "dir":
        has = [r for r in table.rows if r.get("dir_dec") and r.get("dir_inc")]
    else:
        has = [r for r in table.rows if _aniso_s(r) is not None]
    vals = sorted({_num(r.get(key, "")) for r in has if np.isfinite(_num(r.get(key, "")))})
    if any(not np.isfinite(_num(r.get(key, ""))) for r in has):
        vals.append(np.nan)  # rows without a declared coordinate system
    return vals


def directions_from_magic(table: MagicTable, tilt_correction: float, *, exclude_bad: bool = True):
    """DirectionSet from a MagIC table (sites, samples or specimens).

    Rows are grouped by name (site, sample ...). The direction of a name is
    taken from its first row with ``dir_dec``/``dir_inc`` in the requested
    coordinate system (NaN = rows that do not declare one); bedding,
    latitude/longitude and alpha95 from the first non-empty value among
    the rows of that name (MagIC often puts bedding in a separate row).
    Rows with ``result_quality`` (or 2.5 ``*_flag``) 'b' are skipped when
    ``exclude_bad``. Returns (DirectionSet, notes).
    """
    from .datasets import DirectionSet
    level = table.level
    order: list[str] = []
    by_name: dict[str, list[dict]] = {}
    for r in table.rows:
        nm = r.get(level, "")
        if nm not in by_name:
            by_name[nm] = []
            order.append(nm)
        by_name[nm].append(r)
    names, dec, inc, bdd, bdip, lat, lon, a95, inten = ([] for _ in range(9))
    skipped_bad = ambiguous = 0
    for nm in order:
        rows = by_name[nm]

        def first(col, rows=rows):
            for r in rows:
                v = _num(r.get(col, ""))
                if np.isfinite(v):
                    return v
            return np.nan

        cands = []
        for r in rows:
            if not (r.get("dir_dec") and r.get("dir_inc")):
                continue
            tc = _num(r.get("dir_tilt_correction", ""))
            same = (np.isnan(tc) and np.isnan(tilt_correction)) or tc == tilt_correction
            if not same:
                continue
            if exclude_bad and (r.get("result_quality", "").strip().lower() == "b" or
                                r.get(f"{level}_flag", "").strip().lower() == "b"):
                skipped_bad += 1
                continue
            cands.append(r)
        if not cands:
            continue
        r = cands[0]
        d, i = _num(r["dir_dec"]), _num(r["dir_inc"])
        if any(abs(_num(c["dir_dec"]) - d) > 1e-6 or abs(_num(c["dir_inc"]) - i) > 1e-6 for c in cands[1:]):
            ambiguous += 1
        names.append(nm)
        dec.append(d)
        inc.append(i)
        bdd.append(first("bed_dip_direction"))
        bdip.append(first("bed_dip"))
        lat.append(first("lat"))
        lon.append(first("lon"))
        a95.append(_num(r.get("dir_alpha95", "")))
        inten.append(np.nan)
    if not names:
        raise ValueError(f"no directions in {Path(table.path).name} for tilt correction {tilt_correction:g}")
    arr = lambda x: np.array(x, float)  # noqa: E731
    any_ = lambda x: bool(np.any(np.isfinite(arr(x))))  # noqa: E731
    coords = {0.0: "geographic", 100.0: "tilt-corrected", -1.0: "specimen"}.get(tilt_correction, "geographic")
    ds = DirectionSet(arr(dec), arr(inc), tuple(names),
                      arr(bdd) if any_(bdip) else None, arr(bdip) if any_(bdip) else None,
                      arr(lat) if any_(lat) else None, arr(lon) if any_(lon) else None,
                      arr(a95) if any_(a95) else None, None, coords)
    notes = []
    if skipped_bad:
        notes.append(f"{skipped_bad} record(s) flagged bad were skipped")
    if ambiguous:
        notes.append(f"{ambiguous} {level}(s) have several different directions in this coordinate system; "
                     "the first was used")
    if np.isnan(tilt_correction):
        notes.append("the coordinate system of these rows is not declared (dir_tilt_correction empty); "
                     "they were read as geographic")
    return ds, notes


def _aniso_s(r: dict) -> list[float] | None:
    if r.get("aniso_s"):
        vals = [_num(x) for x in r["aniso_s"].replace(",", ":").split(":")]
        return vals if len(vals) == 6 and all(np.isfinite(vals)) else None
    keys = [f"aniso_s{i}" for i in range(1, 7)]
    keys25 = [f"anisotropy_s{i}" for i in range(1, 7)]
    for ks in (keys, keys25):
        if all(r.get(k) for k in ks):
            vals = [_num(r[k]) for k in ks]
            return vals if all(np.isfinite(vals)) else None
    return None


def ams_from_magic(table: MagicTable, tilt_correction: float, *, aniso_type: str | None = None,
                   exclude_bad: bool = True):
    """AMSSet from a MagIC specimens table (``aniso_s`` colon list, or
    ``aniso_s1``..``aniso_s6``; 2.5: ``anisotropy_s1``..). ``aniso_type``
    filters AMS / AARM / ATRM (None: all of one type - mixed types raise).
    Specimen coordinates (-1) are refused: converting them needs the sample
    orientations. Returns (AMSSet, notes)."""
    from .datasets import AMSSet
    if tilt_correction == -1:
        raise ValueError("these tensors are in specimen coordinates; convert them to geographic coordinates "
                         "(e.g. PmagPy aniso_magic / s_geo) before importing")
    level = table.level
    rows = []
    bad = 0
    for r in table.rows:
        s = _aniso_s(r)
        if s is None:
            continue
        tc = _num(r.get("aniso_tilt_correction", ""))
        if not ((np.isnan(tc) and np.isnan(tilt_correction)) or tc == tilt_correction):
            continue
        t = (r.get("aniso_type") or "AMS").strip() or "AMS"
        if aniso_type is not None and t != aniso_type:
            continue
        if exclude_bad and r.get("result_quality", "").strip().lower() == "b":
            bad += 1
            continue
        rows.append((r, s, t))
    if not rows:
        raise ValueError(f"no anisotropy tensors in {Path(table.path).name} for tilt correction {tilt_correction:g}")
    types = sorted({t for _, _, t in rows})
    if len(types) > 1:
        raise ValueError(f"several anisotropy types in this table ({', '.join(types)}); choose one")
    S = np.array([s for _, s, _ in rows], float)
    names = tuple(r.get(level, "") or str(k + 1) for k, (r, _, _) in enumerate(rows))
    group_key = "site" if any(r.get("site") for r, _, _ in rows) else "sample"
    groups = tuple(r.get(group_key, "") for r, _, _ in rows)
    sigma = np.array([_num(r.get("aniso_s_sigma", "")) for r, _, _ in rows])
    bulk = np.array([_num(r.get("aniso_s_mean", "")) for r, _, _ in rows])
    coords = "tilt-corrected" if tilt_correction == 100 else "geographic"
    ds = AMSSet(S, names, sigma if np.any(np.isfinite(sigma)) else None, bulk if np.any(np.isfinite(bulk)) else None,
                groups if any(groups) else (), coords=coords, aniso_type=types[0])
    notes = [f"{bad} specimen(s) flagged bad were skipped"] if bad else []
    if np.isnan(tilt_correction):
        notes.append("the coordinate system is not declared (aniso_tilt_correction empty); read as geographic")
    return ds, notes
