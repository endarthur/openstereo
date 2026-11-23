"""Reading the data files of OpenStereo 2 items the way OpenStereo 2 did
(``openstereo/io.py: get_data``): comment lines dropped first (lines that
*start* with the marker), then ``header_row + 1`` and ``skip_rows`` rows
skipped, then Python's csv reader with the stored dialect. Excel ``.xlsx`` is
read with :mod:`openstereo.core.xlsx` (OS2 used xlrd): rows are counted from
the top of the sheet, comments are rows whose first cell starts with the
marker. Returns rows of strings plus notes."""
from __future__ import annotations

import csv
import io

from openstereo.core import xlsx

_DIALECT_KEYS = ("delimiter", "doublequote", "escapechar", "lineterminator", "quotechar", "quoting",
                 "skipinitialspace", "strict")


def _skip_count(kwargs: dict) -> int:
    n = 0
    try:
        if kwargs.get("header_row") is not None:
            n += int(kwargs["header_row"]) + 1
        if kwargs.get("skip_rows") is not None:
            n += int(kwargs["skip_rows"])
    except (TypeError, ValueError):
        pass
    return max(n, 0)


def _decode(raw: bytes, kwargs: dict, notes: list) -> str:
    enc = kwargs.get("encoding") or "utf-8-sig"
    try:
        return raw.decode(enc)
    except (UnicodeDecodeError, LookupError):
        pass
    for enc2 in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc2)
            notes.append(f"the file is not in the {enc} encoding it was imported with; read as {enc2}")
            return text
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")


def read_text_rows(raw: bytes, kwargs: dict, notes: list | None = None) -> list[list[str]]:
    notes = [] if notes is None else notes
    if kwargs.get("is_geoeas") and kwargs.get("geoeas_offset"):
        try:
            raw = raw[int(kwargs["geoeas_offset"]):]
        except (TypeError, ValueError):
            pass
    text = _decode(raw, kwargs, notes)
    marker = kwargs.get("comment_marker", "#")
    lines = io.StringIO(text, newline=None)  # as open(fname, "r")
    if isinstance(marker, str) and marker:
        lines = [ln for ln in lines if not ln.startswith(marker)]
    else:
        lines = list(lines)
    d = kwargs.get("dialect_data") if isinstance(kwargs.get("dialect_data"), dict) else None
    rows = None
    if d:
        dialect = {k: (str(v) if isinstance(v, str) else v) for k, v in d.items() if k in _DIALECT_KEYS}
        try:
            rows = list(csv.reader(lines, **dialect))
        except (csv.Error, TypeError, ValueError) as exc:
            notes.append(f"the stored column separator could not be used ({exc}); columns split at blanks")
    if rows is None:
        rows = [ln.split() for ln in lines]
    return rows[_skip_count(kwargs):]


# ---------------------------------------------------------------- xlsx
def xlsx_sheets(raw: bytes) -> list[str]:
    return xlsx.sheet_names(raw)


def read_xlsx_rows(raw: bytes, kwargs: dict, notes: list | None = None) -> list[list[str]]:
    notes = [] if notes is None else notes
    names = xlsx.sheet_names(raw)
    wanted = kwargs.get("worksheet") or names[0]
    if wanted not in names:
        notes.append(f"worksheet {wanted!r} not found; read the first one ({names[0]!r})")
        wanted = names[0]
    rows, _sheet = xlsx.read_grid(raw, wanted)  # as xlrd row_values: rows at their sheet positions
    rows = rows[_skip_count(kwargs):]
    marker = kwargs.get("comment_marker", "#")
    if isinstance(marker, str) and marker:
        rows = [r for r in rows if not (len(r) > 0 and str(r[0]).startswith(marker))]
    return rows


def read_rows(raw: bytes, filename: str, kwargs: dict, notes: list | None = None) -> list[list[str]]:
    low = filename.lower()
    if low.endswith((".xlsx", ".xlsm")):
        return read_xlsx_rows(raw, kwargs, notes)
    if low.endswith(".xls"):
        if raw[:2] == b"PK":  # an .xlsx renamed .xls
            return read_xlsx_rows(raw, kwargs, notes)
        raise ValueError("old Excel .xls files cannot be read; save the sheet as .xlsx or as text and "
                         "point to it when asked")
    return read_text_rows(raw, kwargs, notes)
