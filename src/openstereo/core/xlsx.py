"""Reading Excel ``.xlsx`` worksheets with the standard library only.

An ``.xlsx`` file is a zip archive of XML parts (Office Open XML,
ECMA-376). Only cell *values* are read: the shared-string table, inline
strings, numbers and booleans. Formulas give their cached value; formatting,
dates (left as Excel serial numbers) and merged cells are ignored.

Adapted from the OpenStereo 2 project importer by Arthur Endlein
(``openstereo2_import/tables.py``, 2026), contributed to OpenStereo.
"""
from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
import zipfile

__all__ = ["is_xlsx", "is_old_xls", "sheet_names", "read_sheet", "read_grid"]

_M = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_NS = {"m": _M, "r": _R}
_REF = re.compile(r"([A-Z]+)(\d+)")

ZIP_MAGIC = b"PK\x03\x04"
OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"  # old binary .xls (and .doc)


def is_xlsx(raw: bytes) -> bool:
    """True when ``raw`` is a zip archive holding an Excel workbook."""
    if not raw.startswith(ZIP_MAGIC):
        return False
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            return "xl/workbook.xml" in z.namelist()
    except zipfile.BadZipFile:
        return False


def is_old_xls(raw: bytes) -> bool:
    return raw.startswith(OLE_MAGIC)


def _col_index(ref: str) -> int:
    m = _REF.match(ref)
    if m is None:
        raise ValueError(f"invalid cell reference {ref!r}")
    n = 0
    for ch in m.group(1):
        n = n * 26 + (ord(ch) - 64)
    return n - 1


def _shared_text(si) -> str:
    """Text of a shared string without its phonetic runs (rPh)."""
    skip = {id(t) for rph in si.findall("m:rPh", _NS) for t in rph.iter()}
    return "".join(t.text or "" for t in si.iter(f"{{{_M}}}t") if id(t) not in skip)


def _cell_text(c, shared: list[str]) -> str:
    t = c.get("t")
    if t == "inlineStr":
        return "".join(x.text or "" for x in c.iter(f"{{{_M}}}t"))
    v = c.find("m:v", _NS)
    if v is None or v.text is None:
        return ""
    if t == "s":
        return shared[int(v.text)]
    if t == "b":
        return "TRUE" if v.text == "1" else "FALSE"
    s = v.text
    if t in (None, "n"):  # 2.0 -> "2", so that integer codes (sense of slip) read as typed
        try:
            f = float(s)
        except ValueError:
            return s
        if f.is_integer() and abs(f) < 1e15:
            return str(int(f))
    return s


def _open(raw: bytes) -> zipfile.ZipFile:
    try:
        return zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile:
        raise ValueError("the Excel file is damaged (not a valid .xlsx)") from None


def _sheets(z: zipfile.ZipFile) -> list[tuple[str, str]]:
    """(name, part path) of every worksheet, in workbook order."""
    try:
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    except KeyError:
        raise ValueError("the Excel file is damaged (no workbook)") from None
    targets = {r.get("Id"): r.get("Target") for r in rels}
    out = []
    sheets = wb.find("m:sheets", _NS)
    for s in (sheets if sheets is not None else []):
        target = targets.get(s.get(f"{{{_R}}}id"))
        if target is None:
            continue
        target = target.lstrip("/") if target.startswith("/") else "xl/" + target
        out.append((s.get("name"), target))
    if not out:
        raise ValueError("the Excel file has no worksheet")
    return out


def sheet_names(raw: bytes) -> list[str]:
    with _open(raw) as z:
        return [name for name, _ in _sheets(z)]


def _cells(raw: bytes, sheet: str | None) -> tuple[dict[int, dict[int, str]], str]:
    """Non-empty cells of a worksheet: {1-based row: {0-based column: text}}."""
    with _open(raw) as z:
        sheets = _sheets(z)
        if sheet is None:
            sheet = sheets[0][0]
        parts = dict(sheets)
        if sheet not in parts:
            raise ValueError(f"the Excel file has no worksheet {sheet!r}")
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            sst = ET.fromstring(z.read("xl/sharedStrings.xml"))
            shared = [_shared_text(si) for si in sst.findall("m:si", _NS)]
        try:
            root = ET.fromstring(z.read(parts[sheet]))
        except KeyError:
            raise ValueError(f"the Excel file is damaged (worksheet {sheet!r} missing)") from None
    by_row: dict[int, dict[int, str]] = {}
    nxt = 0
    for r in root.iter(f"{{{_M}}}row"):
        ri = int(r.get("r")) if r.get("r") else nxt + 1
        nxt = ri
        cells, cj = {}, 0
        for c in r.findall("m:c", _NS):
            ci = _col_index(c.get("r")) if c.get("r") else cj
            cj = ci + 1
            text = _cell_text(c, shared)
            if text.strip():
                cells[ci] = text
        if cells:
            by_row[ri] = cells
    return by_row, sheet


def read_sheet(raw: bytes, sheet: str | None = None) -> tuple[list[list[str]], list[int], str]:
    """Rows of one worksheet (the first when ``sheet`` is None) as strings.

    Returns ``(rows, row_numbers, sheet_name)``: empty rows are dropped,
    ``row_numbers`` are the 1-based spreadsheet row numbers, cells are
    stripped and trailing empty cells are removed from each row.
    """
    by_row, sheet = _cells(raw, sheet)
    rows, numbers = [], []
    for ri in sorted(by_row):
        cells = by_row[ri]
        rows.append([cells.get(j, "").strip() for j in range(max(cells) + 1)])
        numbers.append(ri)
    return rows, numbers, sheet


def read_grid(raw: bytes, sheet: str | None = None) -> tuple[list[list[str]], str]:
    """The whole worksheet as a rectangular grid from row 1 and column A
    (empty rows and cells as ""), cell texts as stored - like xlrd's
    ``row_values``. Returns ``(grid, sheet_name)``."""
    by_row, sheet = _cells(raw, sheet)
    nrows = max(by_row, default=0)
    width = max((max(c) + 1 for c in by_row.values()), default=0)
    return [[by_row.get(i, {}).get(j, "") for j in range(width)] for i in range(1, nrows + 1)], sheet
