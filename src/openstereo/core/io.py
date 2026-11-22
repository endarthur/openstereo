"""Reading tabular orientation data from text files and Excel worksheets.

Accepted input:

* delimited text (whitespace, tab, comma or semicolon), in UTF-8, UTF-16
  (with byte-order mark, as Excel's "Unicode text"), Windows-1252 or
  Latin-1. Blank lines and lines starting with ``#`` are ignored, and so are
  lines starting with ``;`` unless ``;`` is the column delimiter. Fields may
  be quoted (``"a, b"``);
* Excel ``.xlsx`` workbooks (one worksheet at a time; rows whose first cell
  starts with ``#`` are comments).

The delimiter is the one that splits most of the lines into several fields
(``delimiter=`` forces one). If the first row has text in a column that is
numeric below it, it is a header (``header=`` forces the choice).

Decimal commas are accepted when the comma is not the column delimiter.
Parsing errors are reported with the line (or worksheet row) number in the
source - values are never silently dropped or replaced.
"""
from __future__ import annotations

import csv
import io as _io
import re
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from . import xlsx
from .notation import looks_like_attitude, translate_attitude

__all__ = ["Table", "read_table", "parse_table", "DELIMITERS", "decode_text"]

# delimiter key -> label; "auto" chooses
DELIMITERS = {"whitespace": "whitespace", "\t": "tab", ",": "comma", ";": "semicolon"}
_SAMPLE = 200  # lines looked at to choose the delimiter and the header


@dataclass(frozen=True)
class Table:
    rows: list[list[str]]
    line_numbers: list[int]  # 1-based line (or worksheet row) of each row in the source
    header: list[str] | None
    delimiter: str  # "whitespace", the delimiter character, or "xlsx"
    source: str
    sheet: str | None = None  # worksheet read (Excel)
    sheets: tuple[str, ...] = ()  # all worksheets of the workbook (Excel)
    encoding: str = ""  # text encoding used (text files)

    @property
    def n_columns(self) -> int:
        return max((len(r) for r in self.rows), default=0)

    def column_names(self) -> list[str]:
        n = self.n_columns
        if self.header:
            return [self.header[i] if i < len(self.header) and self.header[i] else f"col {i + 1}"
                    for i in range(n)]
        return [f"col {i + 1}" for i in range(n)]

    def _where(self, ln: int) -> str:
        if self.sheet is not None:
            return f"{self.source} [{self.sheet}]: row {ln}"
        return f"{self.source}: line {ln}"

    def _cell(self, k: int, index: int) -> str:
        row = self.rows[k]
        if index >= len(row) or row[index].strip() == "":
            raise ValueError(f"{self._where(self.line_numbers[k])} has no value in column {index + 1}")
        return row[index].strip()

    def _number(self, text: str) -> float:
        return float(text.replace(",", ".") if self.delimiter != "," else text)

    def float_column(self, index: int, lo: float | None = None, hi: float | None = None,
                     what: str = "value") -> np.ndarray:
        """Numbers of a column; ``lo``/``hi`` bound them (errors name the line)."""
        out = np.empty(len(self.rows))
        for k in range(len(self.rows)):
            text = self._cell(k, index)
            try:
                out[k] = self._number(text)
            except ValueError:
                raise ValueError(f"{self._where(self.line_numbers[k])}, column {index + 1}: "
                                 f"{text!r} is not a number") from None
        self._check_range(out, index, lo, hi, what)
        return out

    def _check_range(self, values, index, lo, hi, what):
        bad = ~np.isfinite(values)
        if lo is not None:
            bad |= values < lo
        if hi is not None:
            bad |= values > hi
        if bad.any():
            k = np.flatnonzero(bad)
            where = ", ".join(str(self.line_numbers[i]) for i in k[:10]) + (" …" if len(k) > 10 else "")
            unit = "rows" if self.sheet is not None else "lines"
            rng = f" (must be within {lo:g}–{hi:g})" if lo is not None and hi is not None else ""
            raise ValueError(f"{self.source}: {what} out of range in column {index + 1}{rng}, "
                             f"{unit} {where}")

    def attitude_columns(self, i_dir: int, i_dip: int, strike: bool = False,
                         dip_what: str = "dip") -> tuple[np.ndarray, np.ndarray]:
        """(dip direction or trend, dip or plunge) from two columns that may use
        quadrant notation (``N30E``, ``45SE``; see :mod:`.notation`).

        ``strike`` reads the direction column as a strike: plain numbers follow
        the right-hand rule, and a dip quadrant chooses the side.
        """
        n = len(self.rows)
        d, p = np.empty(n), np.empty(n)
        for k in range(n):
            a, b = self._cell(k, i_dir), self._cell(k, i_dip)
            try:
                if self.delimiter != ",":
                    a, b = a.replace(",", "."), b.replace(",", ".")
                d[k], p[k] = translate_attitude(a, b, strike=strike)
            except ValueError as exc:
                raise ValueError(f"{self._where(self.line_numbers[k])}, columns {i_dir + 1}-{i_dip + 1}: "
                                 f"{exc}") from None
        self._check_range(p, i_dip, 0.0, 90.0, dip_what)
        return d % 360.0, p

    def str_column(self, index: int, missing: str | None = None) -> list[str]:
        out = []
        for row, ln in zip(self.rows, self.line_numbers):
            if index >= len(row):
                if missing is None:
                    raise ValueError(f"{self._where(ln)} has no column {index + 1}")
                out.append(missing)
            else:
                out.append(row[index].strip())
        return out

    def subset(self, keep) -> Table:
        """The table with only the rows at indices ``keep`` (in order)."""
        keep = [int(k) for k in keep]
        return replace(self, rows=[self.rows[k] for k in keep],
                       line_numbers=[self.line_numbers[k] for k in keep])


# ---------------------------------------------------------------- detection
def _is_value(s: str) -> bool:
    """A number (decimal point or comma) or an attitude in quadrant notation."""
    s = s.strip()
    try:
        float(s.replace(",", "."))
        return True
    except ValueError:
        return looks_like_attitude(s)


def _is_header(rows: list[list[str]]) -> bool:
    """The first row is a header when one of its cells is text in a column that
    is numeric in the following rows (a text column such as station names or
    sense codes does not make the first data row a header)."""
    first, rest = rows[0], rows[1:51]
    if not rest:
        return not any(_is_value(c) for c in first if c.strip())
    for j, cell in enumerate(first):
        if not cell.strip() or _is_value(cell):
            continue
        below = [r[j] for r in rest if j < len(r) and r[j].strip()]
        if below and all(_is_value(c) for c in below):
            return True
    return False


_NUMS_WITH_BLANKS = re.compile(r"^[-+]?\d+(?:[.,]\d*)?(?:\s+[-+]?\d+(?:[.,]\d*)?)+$")


def _split(lines: list[str], delimiter: str) -> list[list[str]]:
    if delimiter == "whitespace":
        return [ln.split() for ln in lines]
    rows = []
    for r in csv.reader(_io.StringIO("\n".join(lines)), delimiter=delimiter, skipinitialspace=True):
        r = [c.strip() for c in r]
        while r and r[-1] == "":  # trailing delimiters / blanks
            r.pop()
        rows.append(r)
    return rows


def _guess_delimiter(lines: list[str]) -> str:
    """The delimiter that splits most sampled lines into several fields.

    A delimiter is refused when its fields are themselves numbers separated
    by blanks (``120,5 45,2`` is two numbers with decimal commas, not the
    fields ``120`` / ``5 45`` / ``2``)."""
    sample = lines[:_SAMPLE]
    for cand in ("\t", ";", ","):
        if not any(cand in ln for ln in sample):
            continue
        rows = _split(sample, cand)
        multi = sum(len(r) > 1 for r in rows)
        if multi * 2 < len(rows):
            continue
        blanks = sum(any(_NUMS_WITH_BLANKS.match(c) for c in r) for r in rows)
        if blanks * 2 >= len(rows):
            continue
        return cand
    return "whitespace"


def _finish(rows, numbers, header, delimiter, source, **kw) -> Table:
    if header is None:
        header = bool(rows and rows[0] and _is_header(rows))
    head = None
    if header:
        head, rows, numbers = rows[0], rows[1:], numbers[1:]
    if not rows:
        raise ValueError(f"{source}: header found but no data rows" if head else f"{source}: no data rows")
    return Table(rows, numbers, head, delimiter, source, **kw)


def parse_table(text: str, source: str = "<text>", *, delimiter: str | None = None,
                header: bool | None = None, encoding: str = "") -> Table:
    """Table from delimited text. ``delimiter`` is None (choose), "whitespace"
    or one of ``\\t , ;``; ``header`` is None (detect), True or False."""
    if delimiter is not None and delimiter not in DELIMITERS:
        raise ValueError(f"unknown delimiter {delimiter!r}")
    lines = [(i + 1, ln) for i, ln in enumerate(text.splitlines())
             if ln.strip() and not ln.lstrip().startswith("#")]
    if delimiter is None:
        delimiter = _guess_delimiter([ln for _, ln in lines if not ln.lstrip().startswith(";")])
    if delimiter != ";":
        lines = [(n, ln) for n, ln in lines if not ln.lstrip().startswith(";")]
    if not lines:
        raise ValueError(f"{source}: no data lines found")
    rows = _split([ln for _, ln in lines], delimiter)
    numbers = [n for n, _ in lines]
    return _finish(rows, numbers, header, delimiter, source, encoding=encoding)


def decode_text(raw: bytes) -> tuple[str, str]:
    """(text, encoding) of a text file: UTF-16 by its byte-order mark, else
    UTF-8, Windows-1252 or Latin-1 (the first that decodes)."""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16"), "utf-16"
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    raise AssertionError("latin-1 decodes any bytes")


def _read_sheet(raw, sheet, header, source, names) -> Table:
    rows, numbers, name = xlsx.read_sheet(raw, sheet)
    keep = [k for k, r in enumerate(rows) if not (r and r[0].startswith("#"))]
    rows, numbers = [rows[k] for k in keep], [numbers[k] for k in keep]
    if not rows:
        raise ValueError(f"{source}: worksheet {name!r} is empty")
    return _finish(rows, numbers, header, "xlsx", source, sheet=name, sheets=names)


def read_table(path: str | Path, *, delimiter: str | None = None, header: bool | None = None,
               sheet: str | None = None) -> Table:
    """Table from a text file or an Excel ``.xlsx`` worksheet (by content, not
    by extension). ``sheet`` picks the worksheet (default: the first one with
    data rows)."""
    path = Path(path)
    raw = path.read_bytes()
    if xlsx.is_xlsx(raw):
        names = tuple(xlsx.sheet_names(raw))
        if sheet is not None:
            return _read_sheet(raw, sheet, header, path.name, names)
        first_error = None
        for name in names:  # the first worksheet with data
            try:
                return _read_sheet(raw, name, header, path.name, names)
            except ValueError as exc:
                first_error = first_error or exc
        raise first_error
    if xlsx.is_old_xls(raw):
        raise ValueError(f"{path.name}: old Excel .xls files cannot be read; "
                         "save the worksheet as .xlsx or as CSV text")
    if raw.startswith(xlsx.ZIP_MAGIC):
        raise ValueError(f"{path.name}: a zip archive, not a data table")
    text, enc = decode_text(raw)
    if "\x00" in text[:4000]:
        raise ValueError(f"{path.name}: a binary file, not a data table")
    return parse_table(text, source=path.name, delimiter=delimiter, header=header, encoding=enc)
