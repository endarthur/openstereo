"""Reading data tables: delimiters, headers, encodings, Excel, quadrant
notation, sense codes and the fault-misfit filter (items S1, S4, S5, S14-S17,
S26 and the Excel/quadrant requests of the a36 test report by A. Endlein)."""
import zipfile

import numpy as np
import pytest

from openstereo.core.faults import parse_sense
from openstereo.core.io import parse_table, read_table
from openstereo.core.notation import translate_attitude
from openstereo.importers import ImportSpec, build_dataset, guess_spec, rejected_faults
from test_core import DATA


# ---------------------------------------------------------------- delimiters
def test_comma_file_with_short_line_is_not_read_as_decimal_commas():
    # S1: used to become the azimuths 120.45, 130, 300.1 without any error
    t = parse_table("120,45\n130\n300,10\n")
    assert t.delimiter == ","
    assert t.rows == [["120", "45"], ["130"], ["300", "10"]]
    with pytest.raises(ValueError, match="line 2"):
        build_dataset(t, ImportSpec("planes_dd", [0, 1]))


@pytest.mark.parametrize("text, delim", [
    ("120,5 45,2\n130,1 40\n", "whitespace"),
    ("120,5\t45,2\n130,1\t40\n", "\t"),
    ("120,5;45,2\n130,1;40\n", ";"),
])
def test_decimal_comma_still_read(text, delim):
    t = parse_table(text)
    assert t.delimiter == delim
    p = build_dataset(t, ImportSpec("planes_dd", [0, 1]))
    assert np.allclose(p.dipdir, [120.5, 130.1]) and np.allclose(p.dip, [45.2, 40.0])


def test_quoted_fields_with_commas():
    # S14
    t = parse_table('dd,dip,site\n120,45,"Serra, A"\n130,40,B\n')
    assert t.delimiter == "," and t.header == ["dd", "dip", "site"]
    assert t.rows[0] == ["120", "45", "Serra, A"]


def test_semicolon_is_not_a_comment_in_semicolon_files():
    # S15: the second row (empty first field) used to be dropped
    t = parse_table("120;45;a\n;30;b\n140;50;c\n")
    assert t.delimiter == ";" and len(t.rows) == 3
    # and still a comment marker elsewhere
    t = parse_table("; comment\n120 45\n")
    assert t.rows == [["120", "45"]]


def test_forced_delimiter_and_header():
    t = parse_table("1,5 2\n3,5 4\n", delimiter=",")
    assert t.rows == [["1", "5 2"], ["3", "5 4"]]
    t = parse_table("a b\nc d\n10 20\n", header=False)
    assert t.header is None and len(t.rows) == 3
    t = parse_table("10 20\n30 40\n", header=True)
    assert t.header == ["10", "20"] and t.rows == [["30", "40"]]
    with pytest.raises(ValueError):
        parse_table("1 2\n", delimiter="|")


# ---------------------------------------------------------------- encodings
def test_utf16_with_bom(tmp_path):
    # S16: Excel "Unicode text" is UTF-16 with a byte-order mark
    p = tmp_path / "u16.txt"
    p.write_bytes("direção\tmergulho\n120\t45\n".encode("utf-16"))
    t = read_table(p)
    assert t.encoding == "utf-16" and t.header == ["direção", "mergulho"] and t.rows == [["120", "45"]]


def test_cp1252_text(tmp_path):
    p = tmp_path / "w.txt"
    p.write_bytes("# medições – campo\n120 45\n".encode("cp1252"))
    assert read_table(p).rows == [["120", "45"]]


def test_binary_and_archives_refused(tmp_path):
    p = tmp_path / "x.xls"
    p.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\0" * 100)
    with pytest.raises(ValueError, match=r"\.xls"):
        read_table(p)
    z = tmp_path / "a.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("a.txt", "1 2\n")
    with pytest.raises(ValueError, match="zip"):
        read_table(z)


# ---------------------------------------------------------------- line numbers
def test_range_errors_give_file_lines():
    # S17: used to give 0-based row indices
    t = parse_table("# planes\n120 45\n\n130 95\n140 30\n")
    with pytest.raises(ValueError, match=r"lines 4\b"):
        build_dataset(t, ImportSpec("planes_dd", [0, 1]))


# ---------------------------------------------------------------- Excel
def _xlsx(path, sheets: dict[str, list[list]]):
    """Minimal .xlsx: shared strings for text, numbers inline."""
    strings: list[str] = []

    def cell(ref, v):
        if isinstance(v, str):
            if v not in strings:
                strings.append(v)
            return f'<c r="{ref}" t="s"><v>{strings.index(v)}</v></c>'
        return f'<c r="{ref}"><v>{v}</v></c>'

    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    rns = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
    parts = {}
    for k, (name, rows) in enumerate(sheets.items(), 1):
        xml_rows = []
        for i, r in enumerate(rows, 1):
            if r is None:
                continue
            cells = "".join(cell(f"{chr(65 + j)}{i}", v) for j, v in enumerate(r) if v is not None)
            xml_rows.append(f'<row r="{i}">{cells}</row>')
        parts[f"xl/worksheets/sheet{k}.xml"] = f'<worksheet {ns}><sheetData>{"".join(xml_rows)}</sheetData></worksheet>'
    wb_sheets = "".join(f'<sheet name="{n}" sheetId="{k}" r:id="rId{k}"/>' for k, n in enumerate(sheets, 1))
    rels = "".join(
        f'<Relationship Id="rId{k}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/'
        f'worksheet" Target="worksheets/sheet{k}.xml"/>' for k in range(1, len(sheets) + 1))
    sst = "".join(f"<si><t>{s}</t></si>" for s in strings)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/workbook.xml", f"<workbook {ns} {rns}><sheets>{wb_sheets}</sheets></workbook>")
        z.writestr("xl/_rels/workbook.xml.rels",
                   f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{rels}'
                   "</Relationships>")
        z.writestr("xl/sharedStrings.xml", f"<sst {ns}>{sst}</sst>")
        for name, xml in parts.items():
            z.writestr(name, xml)


def test_xlsx_sheets_header_comments_and_gaps(tmp_path):
    p = tmp_path / "faults.xlsx"
    _xlsx(p, {
        "notes": [["just text"]],
        "faults": [["# field data"], ["dipdir", "dip", "trend", "plunge", "sense"], None,
                   [120, 40, 120, 40.0, "N"], [300.5, 60, 300.5, 60, 2.0]],
    })
    t = read_table(p)  # the first worksheet with data rows
    assert t.sheet == "faults" and t.sheets == ("notes", "faults")
    with pytest.raises(ValueError, match="header found but no data"):
        read_table(p, sheet="notes")
    assert read_table(p, sheet="notes", header=False).rows == [["just text"]]
    t = read_table(p, sheet="faults")
    assert t.delimiter == "xlsx" and t.header == ["dipdir", "dip", "trend", "plunge", "sense"]
    assert t.rows[1] == ["300.5", "60", "300.5", "60", "2"]  # 2.0 -> "2" (sense code)
    assert t.line_numbers == [4, 5]  # worksheet rows
    spec = guess_spec(t)
    assert spec.kind == "faults"
    f = build_dataset(t, spec)
    assert np.allclose(f.dipdir, [120, 300.5]) and f.sense == ("N", "2")
    with pytest.raises(ValueError, match="no worksheet 'x'"):
        read_table(p, sheet="x")


def test_xlsx_errors_name_the_row(tmp_path):
    p = tmp_path / "bad.xlsx"
    _xlsx(p, {"s": [[120, 45], [130, "x"]]})
    with pytest.raises(ValueError, match=r"\[s\]: row 2"):
        build_dataset(read_table(p), ImportSpec("planes_dd", [0, 1]))


def test_xlsx_by_content_not_extension(tmp_path):
    p = tmp_path / "data.txt"
    _xlsx(p, {"s": [[10, 20]]})
    assert read_table(p).rows == [["10", "20"]]


# ---------------------------------------------------------------- quadrant notation
@pytest.mark.parametrize("direction, dip, strike, expected", [
    ("N30E", "45", False, (30, 45)),
    ("N30W", "45", False, (330, 45)),
    ("S10E", "45", False, (170, 45)),
    ("S10W", "45", False, (190, 45)),
    ("N30E", "45SE", True, (120, 45)),
    ("N30E", "45NW", True, (300, 45)),
    ("S10W", "80W", True, (280, 80)),
    ("S10W", "80W", False, (190, 80)),
    ("30", "45SE", True, (120, 45)),
    ("120", "45", True, (210, 45)),  # plain strike: right-hand rule
    ("N", "30E", True, (90, 30)),
    ("N90E", "20S", True, (180, 20)),
])
def test_translate_attitude(direction, dip, strike, expected):
    assert np.allclose(translate_attitude(direction, dip, strike), expected)


@pytest.mark.parametrize("direction, dip, strike", [("N30E", "45NE", True), ("N30E", "45SE", False),
                                                     ("N95E", "45", False), ("X30", "45", False)])
def test_translate_attitude_rejects(direction, dip, strike):
    with pytest.raises(ValueError):
        translate_attitude(direction, dip, strike)


def test_quadrant_notation_in_files():
    t = parse_table("strike dip\nN30E 45SE\nS10W 80W\n")
    assert t.header == ["strike", "dip"]
    p = build_dataset(t, ImportSpec("planes_rhr", [0, 1]))
    assert np.allclose(p.dipdir, [120, 280]) and np.allclose(p.dip, [45, 80])
    t = parse_table("N30E 45SE\nN40E 50SE\n")
    assert t.header is None  # quadrant values are data, not a header
    with pytest.raises(ValueError, match="line 2"):
        build_dataset(parse_table("N30E 45SE\nN30E 45NE\n"), ImportSpec("planes_rhr", [0, 1]))


# ---------------------------------------------------------------- import types
def test_header_names_choose_the_type():
    # S26
    assert guess_spec(parse_table("trend plunge\n10 20\n30 40\n")).kind == "lines"
    sc = guess_spec(parse_table("trend plunge alpha\n10 20 5\n30 40 6\n"))
    assert sc.kind == "small_circles" and sc.columns == [0, 1, 2]
    assert guess_spec(parse_table("id dip_direction dip\na 10 20\nb 30 40\n")).columns == [1, 2]
    assert guess_spec(parse_table("10 20\n30 40\n")).kind == "planes_dd"
    assert guess_spec(parse_table("strike dip\n10 20\n30 40\n")).kind == "planes_rhr"


def test_sense_codes_whole_words():
    # S4: only the first character used to count ("right-lateral" -> reverse)
    for code, name in [("N", "normal"), ("normal", "normal"), ("2", "normal"), ("-", "normal"),
                       ("I", "reverse"), ("R", "reverse"), ("thrust", "reverse"), ("+", "reverse"),
                       ("1", "reverse"), ("D", "dextral"), ("3", "dextral"), ("right-lateral", "dextral"),
                       ("S", "sinistral"), ("L", "sinistral"), ("left", "sinistral"), ("4", "sinistral"),
                       ("U", "unknown"), ("F", "unknown"), ("0", "unknown"), ("5", "unknown"), ("?", "unknown"),
                       ("", "unknown"), (2.0, "normal")]:
        assert parse_sense(code) == name, code
    for bad in ("right", "rl", "dip-slip", "strike-slip", "10", "-1", "nonsense"):
        with pytest.raises(ValueError):
            parse_sense(bad)


def test_unknown_sense_codes_listed_with_lines():
    t = parse_table("90 60 90 60 N\n180 45 180 45 rl\n0 50 0 50 x\n")
    with pytest.raises(ValueError, match=r"'rl' \(line 2\); 'x' \(line 3\)"):
        build_dataset(t, ImportSpec("faults", [0, 1, 2, 3, 4]))


def test_fault_misfit_filter():
    # S5: slickenlines far from their plane are left out (OS2: 20 deg)
    text = ("90 60 90 60 N\n"      # on the plane
            "180 45 180 35 N\n"    # 10 deg off: kept (projected)
            "0 50 0 10 N\n")       # 40 deg off: left out
    t = parse_table(text)
    spec = guess_spec(t)
    assert spec.max_misfit == 20.0
    assert rejected_faults(t, spec) == [3]
    f = build_dataset(t, spec)
    assert len(f) == 2
    assert len(build_dataset(t, ImportSpec("faults", spec.columns))) == 3  # no filter
    with pytest.raises(ValueError, match="every slickenline"):
        build_dataset(parse_table("0 50 0 10 N\n"), ImportSpec("faults", [0, 1, 2, 3, 4], 20.0))


def test_irregular_fault_file_reaches_the_import():
    # S2: a missing sense in the last row made the seismology sniff raise
    from openstereo.plugins.seismology.gui import looks_like_polarities
    t = parse_table("90 60 90 60 N\n180 45 180 45\n")
    assert looks_like_polarities(t) is False
    with pytest.raises(ValueError, match="line 2 has no column 5"):
        build_dataset(t, guess_spec(t))


def test_right_hand_rule_sample_matches_dip_direction_sample():
    """qplot_rhr.txt holds the planes of qplot.txt as strike (RHR) / dip and
    is recognised by its header (Ginaldo, a54 feedback)."""
    dd, rhr = read_table(DATA / "qplot.txt"), read_table(DATA / "qplot_rhr.txt")
    assert guess_spec(rhr).kind == "planes_rhr"
    np.testing.assert_allclose(build_dataset(rhr, guess_spec(rhr)).vectors,
                               build_dataset(dd, guess_spec(dd)).vectors, atol=1e-12)
