"""OpenStereo 2 project import (plugin openstereo2_import).

Adapted from the tests written with the plugin by Arthur Endlein (2026). The
projects in tests/data/os2_import/projs were written by OpenStereo 2's own
save code (plus hand-edited and damaged variants); the comparisons with
OpenStereo 2 and auttitude themselves need those programs and stay in the
plugin author's suite.
"""
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest

from openstereo_plugins import openstereo2_import as pkg
from openstereo_plugins.openstereo2_import import attitude as A
from openstereo_plugins.openstereo2_import import legacy as L
from openstereo_plugins.openstereo2_import import tables as T
from test_core import DATA
from test_io import _xlsx

CORPUS = Path(__file__).resolve().parent / "data" / "os2_import"
PROJS = CORPUS / "projs"


def _import(name, **kw):
    kw.setdefault("extra_dirs", [])
    path = name if not isinstance(name, str) else PROJS / (name if "." in name else f"{name}.openstereo")
    return pkg.import_project(path, **kw)


# ------------------------------------------------------------------ attitude notation
def test_plane_and_line_round_trip():
    assert A.plane_from(120, 95) == pytest.approx((300, 85))
    assert A.line_from(30, -20) == pytest.approx((210, 20))
    assert A.plane_from(-10, 30) == pytest.approx((350, 30))
    assert A.split_attitude(" N30E / 45SE ") == ["N30E", "45SE"]
    assert A.translate_attitude("N30E", "45SE", strike=True) == pytest.approx((120, 45))


# ------------------------------------------------------------------ packed names
def test_packed_members_replays_os2_save():
    It = type("It", (), {})

    def it(p):
        x = It()
        x.path = p
        return x
    items = [it("C:\\d\\A\\a.txt"), it(None), it("C:\\d\\B\\a.txt"), it("C:\\d\\A\\a.txt"), it("C:\\d\\C\\a.txt"),
             it("rel/b.csv"), it("..\\x\\b.csv")]
    assert L.packed_members(items) == {0: "a.txt", 2: "a(1).txt", 3: "a.txt", 4: "a(2).txt", 5: "b.csv",
                                       6: "b(1).csv"}
    names = zipfile.ZipFile(PROJS / "dupnames_packed.openstereo").namelist()  # what OS2 actually wrote
    assert {"a.txt", "a(1).txt"} <= set(names)


# ------------------------------------------------------------------ tables
def test_text_rows_like_os2_get_data():
    raw = b"\xef\xbb\xbf# c\n\nheader\n# c2\n10 20\n  # indented is data in OS2\n30 40\n"
    kw = {"header_row": 0, "skip_rows": 1, "comment_marker": "#",
          "dialect_data": {"delimiter": " ", "quotechar": '"', "skipinitialspace": False}}
    # OS2: comments dropped first ("startswith"), then 2 rows skipped: the blank line and "header"
    assert T.read_text_rows(raw, kw) == [["10", "20"], ["", "", "#", "indented", "is", "data", "in", "OS2"],
                                         ["30", "40"]]


def test_text_rows_bad_encoding_and_no_dialect():
    notes = []
    rows = T.read_text_rows("120 30\n140  35\n".encode("cp1252") + b"\xe7\n", {"encoding": "utf-8"}, notes)
    assert rows[:2] == [["120", "30"], ["140", "35"]] and notes


def test_xlsx_rows_keep_sheet_positions(tmp_path):
    """Missing rows still count for header_row/skip_rows (as xlrd's row_values)."""
    p = tmp_path / "d.xlsx"
    _xlsx(p, {"Dados": [None, None, ["dd", "dip"], [120, 30.5], None, ["# note"], [140, 35, "N"]]})
    raw = p.read_bytes()
    rows = T.read_xlsx_rows(raw, {"worksheet": "Dados", "header_row": 2, "skip_rows": None, "comment_marker": "#"})
    assert rows == [["120", "30.5", ""], ["", "", ""], ["140", "35", "N"]]
    notes = []
    assert T.read_xlsx_rows(raw, {"worksheet": "Planilha1", "header_row": 2}, notes) and "not found" in notes[0]


def test_xls_reported_not_crashing():
    with pytest.raises(ValueError, match="xls"):
        T.read_rows(b"\xd0\xcf\x11\xe0junk", "old.xls", {})


# ------------------------------------------------------------------ sniff and broken files
def test_sniff_claims_os2_projects_only(tmp_path):
    assert pkg.sniff(PROJS / "every_type_linked.openstereo", "PK\x03\x04")
    assert pkg.sniff(PROJS / "broken_not_a_zip.openstereo", "this is not")  # -> clear message from open
    assert pkg.sniff(PROJS / "renamed_zip.zip", "PK\x03\x04")
    other = tmp_path / "other.zip"
    with zipfile.ZipFile(other, "w") as z:
        z.writestr("a.txt", "1")
    assert not pkg.sniff(other, "PK\x03\x04")
    assert not pkg.sniff(DATA / "tocher.txt", "299 ")


@pytest.mark.parametrize("name,msg", [
    ("broken_not_a_zip", "not a zip"), ("broken_truncated", "damaged"), ("broken_no_project_data", "project_data.json"),
    ("broken_bad_json", "cannot be read"), ("nonexistent", "not found")])
def test_broken_projects_clear_error(name, msg):
    with pytest.raises(L.LegacyProjectError, match=msg):
        _import(name)


def test_missing_settings_file_partial():
    project, report, missing = _import("broken_missing_lyr")
    assert "Field / Qplot" not in [it.name for it in project.items]
    assert any("Qplot" in i and "missing from the project" in m for i, m in report.skipped)
    assert len(project.items) == 13


def test_no_items_and_unknown_type():
    project, report, _ = _import("edited_no_items")
    assert not project.items and "nothing" in report.text()
    project, report, _ = _import("edited_unknown_type")
    assert not project.items and "unknown OpenStereo 2 item type 'mesh_data'" in report.text()


# ------------------------------------------------------------------ linked data
def test_missing_files_partial_import():
    project, report, missing = _import("edited_missing_files")
    assert set(missing) == {"..\\gone\\nowhere_qplot.txt", "..\\gone\\nowhere_faults.txt"}
    names = [it.name for it in project.items]
    assert "Field / Qplot" not in names and "(F) faults" not in names and "Tocher (planes)" in names
    txt = report.text()
    assert "data file not found (..\\gone\\nowhere_qplot.txt)" in txt
    assert "(F) faults: its plane or line dataset was not imported" in txt


def test_missing_files_located_by_user():
    d = CORPUS / "data"
    found = {"..\\gone\\nowhere_qplot.txt": d / "qplot.txt", "..\\gone\\nowhere_faults.txt": d / "normal_faults.txt"}
    project, report, missing = _import("edited_missing_files", found=found)
    assert not missing and len(project.items) == 14


def _items(d):
    for it in d["items"]:
        if it.get("items") is not None:
            yield from _items(it)
        else:
            yield it


def test_absolute_paths(tmp_path):
    """every_type_linked with each item path made absolute (as saved on this platform)."""
    src, dst = PROJS / "every_type_linked.openstereo", tmp_path / "absolute.openstereo"
    with zipfile.ZipFile(src) as zi, zipfile.ZipFile(dst, "w") as zo:
        for info in zi.infolist():
            raw = zi.read(info)
            if info.filename == "project_data.json":
                d = json.loads(raw)
                for it in _items(d):
                    if it.get("path"):
                        it["path"] = str((PROJS / it["path"].replace("\\", "/")).resolve())  # native
                raw = json.dumps(d, indent=3).encode()
            zo.writestr(info, raw)
    project, report, missing = _import(dst)
    assert not missing and len(project.items) == 14, report.text()


@pytest.mark.parametrize("name", ["edited_posix_paths", "renamed_zip.zip"])
def test_path_variants(name):
    project, report, missing = _import(name)
    assert not missing and len(project.items) == 14, report.text()


def test_other_machine_paths_found_in_extra_folder():
    project, report, missing = _import("edited_other_machine")
    assert missing  # D:\Users\fulano\... does not exist
    project, report, missing = _import("edited_other_machine", extra_dirs=[CORPUS / "data"])
    assert not missing and len(project.items) == 14


def test_non_ascii_relative_path():
    project, report, missing = _import("odd_paths")
    lp = L.read_project(PROJS / "odd_paths.openstereo")
    assert lp.items[0].path == "..\\dados de campo çã\\planos ç.txt"
    assert project.items[0].name == "Planos ç" and len(project.items[0].data) == 3


@pytest.mark.parametrize("name", ["every_type_linked", "every_type_packed", "notations", "faults_sense_column",
                                  "faults_no_sense_column", "dupnames_packed"])
def test_converted_project_saves_and_reloads(tmp_path, name):
    from openstereo.project import Project
    project, report, missing = _import(name)
    assert project.items and not missing
    out = tmp_path / f"{name}.osproj"
    project.save(out)
    q = Project.load(out)
    assert json.loads(json.dumps(q.to_dict())) == json.loads(json.dumps(project.to_dict()))


def test_large_dataset():
    project, report, _ = _import("big_15k")
    assert len(project.items[0].data) == 15000
    assert any("Robin & Jowett" in m for _, m in report.notes)


# ------------------------------------------------------------------ settings
@pytest.fixture(scope="module")
def every():
    project, report, missing = _import("every_type_linked")
    assert not missing
    return project, {it.name: it for it in project.items}, report


def test_view(every):
    project, items, report = every
    v = project.view
    assert (v.projection, v.hemisphere, v.grid, v.grid_spacing, v.grid_color) == \
        ("equal-angle", "upper", True, 15.0, "#aaaaaa")
    assert v.font_size == 8.5  # 'small'
    assert not np.allclose(v.rotation, np.eye(3))
    assert any("title: Every type" in m for _, m in report.notes)


def test_vector_styles(every):
    _, items, report = every
    t = items["Tocher (planes)"]
    poles = t.layer("poles").style
    assert (poles.marker, poles.color, poles.edgecolor, poles.size) == ("s", "#ff0000", "#ff0000", 5.0)
    gc = t.layer("great_circles")
    assert gc.visible and (gc.style.color, gc.style.width, gc.style.linestyle) == ("#0000ff", 1.2, "--")
    c = t.layer("contours")
    assert c.visible and c.style.method == "fisher" and c.style.levels == "zero-max" and c.style.n_levels == 7
    assert c.style.cmap == "viridis" and c.style.lines and c.style.line_color == "#333333"
    assert c.style.k_rule == "diggle_fisher" and c.style.k == pytest.approx(81.0, abs=0.2)  # OS2's automatic k
    e = t.layer("eigen")
    assert e.visible and e.style.plane_v3 and e.style.color1 == "#00aa00" and e.style.marker == "D"
    f = t.layer("fisher")
    assert f.visible and f.style.color == "#aa00aa" and not f.style.cone
    r = t.layer("rose").style
    assert (r.quantity, r.axial, r.bin_width, r.facecolor) == ("strike", "axial", 15.0, "#88ccee")


def test_contour_variants(every):
    _, items, report = every
    q = items["Field / Qplot"].layer("contours")
    assert q.visible and q.style.method == "cone_angle" and q.style.angle_deg == 12.0
    assert not q.style.filled and q.style.lines and q.style.levels == "min-max" and q.style.n_levels == 5
    k = items["Unchecked kamb"].layer("contours").style
    assert k.method == "cone_area" and k.area_percent == pytest.approx(3.98, abs=0.01)  # OS2's 2 % -> 16.2 deg
    assert k.levels == "min-max"  # custom intervals were in OS2 percent units


def test_visibility_groups_and_order(every):
    project, items, report = every
    assert [it.name for it in project.items][:4] == ["Tocher (planes)", "Field / Qplot",
                                                     "Field / Hidden group / Strike lines", "Field / Plane (N30E 45SE)"]
    assert not items["Field / Hidden group / Strike lines"].visible  # group unchecked
    assert not items["Unchecked kamb"].visible
    assert items["Field / Plane (N30E 45SE)"].layer("poles").style.color == "#123456"


def test_small_circles_and_singles(every):
    _, items, _ = every
    sc = items["Small circles"].layer("small_circles")
    assert (sc.style.color, sc.style.width, sc.style.linestyle, sc.style.axis_marker, sc.style.axis_size) == \
        ("#aa5500", 2.0, ":", "x", 6.0)
    line = items["Line (200 60)"]
    assert line.layer("points").style.color == "#ff8800" and line.layer("points").style.size == 8.0
    assert not line.layer("rose").visible
    arc = items["Arc"]
    assert arc.kind == "planes" and arc.layer("great_circles").visible and not arc.layer("poles").visible
    az = items["Lineaments"]
    assert az.kind == "azimuths" and az.layer("rose").style.bin_width == 7.5


def test_slope_layer(every):
    _, items, _ = every
    st = items["Slope (140 70)"].layer("slope").style
    assert (st.face_dipdir, st.face_dip, st.friction, st.lateral_limit) == (140.0, 70.0, 35.0, 25.0)
    assert st.show_planar and st.show_wedge and not st.show_direct and not st.show_toppling


def test_fault_layers(every):
    _, items, _ = every
    f = items["(F) faults"]
    assert not f.layer("dihedra").visible and f.layer("paleostress").visible
    assert f.layer("angelier").visible and not f.layer("angelier").style.planes
    assert not f.layer("fault_planes").visible
    assert f.layer("paleostress").style.color1 == "#ff0000"  # OS2 m1 red


def test_report_text(every):
    _, _, report = every
    txt = report.text()
    assert txt.startswith("Imported 14 of 14 item(s)")
    assert "Changed, approximated or not carried over" in txt


def test_every_imported_project_draws(every):
    """The converted projects draw without errors (renderer and report)."""
    from matplotlib.figure import Figure
    from openstereo.plotting.stereonet import StereonetRenderer
    from openstereo.report import item_report
    for name in ("every_type_linked", "notations", "faults_sense_column", "faults_no_sense_column"):
        project, _, _ = _import(name)
        r = StereonetRenderer(Figure())
        r.draw(project)
        assert r.errors == [], (name, r.errors)
        for it in project.items:
            item_report(it)
