"""Reading tabular orientation data from text files.

Accepted input: any delimited text (whitespace, tab, comma, semicolon).
Lines starting with ``#`` or ``;`` and blank lines are ignored. If the first
non-comment row contains non-numeric fields in the columns used for
orientation it is taken as a header.

Parsing errors are reported with the line number in the original file -
values are never silently dropped or replaced.
"""
from __future__ import annotations

import csv
import io as _io
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["Table", "read_table", "parse_table"]

COMMENT_PREFIXES = ("#", ";")


@dataclass(frozen=True)
class Table:
    rows: list[list[str]]
    line_numbers: list[int]  # 1-based line number of each row in the source
    header: list[str] | None
    delimiter: str  # "whitespace" or the delimiter character
    source: str

    @property
    def n_columns(self) -> int:
        return max((len(r) for r in self.rows), default=0)

    def column_names(self) -> list[str]:
        n = self.n_columns
        if self.header:
            return [self.header[i] if i < len(self.header) else f"col {i + 1}" for i in range(n)]
        return [f"col {i + 1}" for i in range(n)]

    def float_column(self, index: int) -> np.ndarray:
        out = np.empty(len(self.rows))
        for k, (row, ln) in enumerate(zip(self.rows, self.line_numbers)):
            if index >= len(row):
                raise ValueError(f"{self.source}: line {ln} has no column {index + 1}")
            text = row[index].strip().replace(",", ".") if self.delimiter != "," else row[index].strip()
            try:
                out[k] = float(text)
            except ValueError:
                raise ValueError(
                    f"{self.source}: line {ln}, column {index + 1}: {row[index]!r} is not a number"
                ) from None
        return out

    def str_column(self, index: int, missing: str | None = None) -> list[str]:
        out = []
        for row, ln in zip(self.rows, self.line_numbers):
            if index >= len(row):
                if missing is None:
                    raise ValueError(f"{self.source}: line {ln} has no column {index + 1}")
                out.append(missing)
            else:
                out.append(row[index].strip())
        return out


def _is_number(s: str) -> bool:
    try:
        float(s.replace(",", "."))
        return True
    except ValueError:
        return False


def _is_header(rows: list[list[str]]) -> bool:
    """The first row is a header when one of its cells is text in a column that
    is numeric in the following rows (a text column such as station names or
    sense codes does not make the first data row a header)."""
    first, rest = rows[0], rows[1:51]
    if not rest:
        return not any(_is_number(c) for c in first)
    for j, cell in enumerate(first):
        if _is_number(cell):
            continue
        below = [r[j] for r in rest if j < len(r)]
        if below and all(_is_number(c) for c in below):
            return True
    return False


def parse_table(text: str, source: str = "<text>") -> Table:
    lines = text.splitlines()
    data_lines = [
        (i + 1, ln) for i, ln in enumerate(lines)
        if ln.strip() and not ln.lstrip().startswith(COMMENT_PREFIXES)
    ]
    if not data_lines:
        raise ValueError(f"{source}: no data lines found")
    delimiter = "whitespace"
    for cand in ("\t", ";", ","):
        counts = [ln.count(cand) for _, ln in data_lines[:50]]
        if min(counts) > 0 and len(set(counts)) == 1:
            delimiter = cand
            break
    if delimiter == "\t":
        # tabs mixed with trailing spaces (as in lineaments.txt) -> whitespace
        delimiter = "whitespace"
    if delimiter == "whitespace":
        rows = [ln.split() for _, ln in data_lines]
    else:
        reader = csv.reader(_io.StringIO("\n".join(ln for _, ln in data_lines)), delimiter=delimiter)
        rows = [[c.strip() for c in r] for r in reader]
    numbers = [n for n, _ in data_lines]
    header = None
    if rows and rows[0] and _is_header(rows):
        header = rows[0]
        rows = rows[1:]
        numbers = numbers[1:]
    if not rows:
        raise ValueError(f"{source}: header found but no data rows")
    return Table(rows, numbers, header, delimiter, source)


def read_table(path: str | Path) -> Table:
    path = Path(path)
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    return parse_table(text, source=path.name)
