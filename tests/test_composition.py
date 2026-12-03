"""Figure composition (composition.py, plotting/composition.py, gui/composition.py)."""
import datetime as dt
import json
import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from openstereo.composition import (  # noqa: E402
    PAGE_SIZES,
    Figure,
    Page,
    fill_fields,
    format_number,
    letter_frames,
    new_figure,
    snap_box,
)
from openstereo.core.io import read_table  # noqa: E402
from openstereo.importers import build_dataset, guess_spec  # noqa: E402
from openstereo.project import Project  # noqa: E402

from test_core import DATA  # noqa: E402


@pytest.fixture
def project():
    p = Project()
    t = read_table(DATA / "tocher.txt")
    it = p.add("tocher", build_dataset(t, guess_spec(t)))
    for lyr in it.layers:
        if lyr.kind == "contours":
            lyr.visible = True
    return p


def env_of(p):
    from openstereo.plotting.composition import host_fields
    return {"project": p, "fields": host_fields(p)}


# ====================================================================== model
def test_page_sizes_and_orientation():
    assert Page(size="A4").mm == (210.0, 297.0)
    assert Page(size="A4", orientation="landscape").mm == (297.0, 210.0)
    assert Page(size="custom", width=190, height=120).mm == (190.0, 120.0)
    assert Page(size="custom", width=190, height=120, orientation="landscape").mm == (190.0, 120.0)
    assert new_figure(journal="1 column").page.mm[0] == 90.0
    p = Page(size="custom", width=100, height=80, margins=[5, 6, 7, 8])
    assert p.content_box() == [8, 5, 86, 68]
    assert set(PAGE_SIZES) >= {"A4", "A3", "Letter"}


def test_ids_add_remove_rename():
    f = new_figure()
    a = f.add("plot", [0, 0, 50, 50], {"source": "stereonet"})
    b = f.add("key", [55, 0, 30, 50], {"of": a.id})
    t = f.add("text", [0, 55, 80, 10], {"md": "n = {n@plot-1}, {fig}"})
    assert (a.id, b.id, t.id) == ("plot-1", "key-1", "text-1")
    with pytest.raises(ValueError):
        f.add("text", [0, 0, 1, 1], fid="plot-1")
    with pytest.raises(ValueError):
        f.add("text", [0, 0, 1, 1], fid="has space")
    assert f.rename("plot-1", "net") is None
    assert b.content["of"] == "net"
    assert t.content["md"] == "n = {n@net}, {fig}"
    assert f.rename("net", "key-1") is not None  # taken
    assert f.rename("net", "a b") is not None  # not a token
    f.remove("net")
    assert "of" not in b.content  # the key falls back to "the nearest"
    f.raise_frame("key-1", to_front=True)
    assert f.frames[-1].id == "key-1"
    f.raise_frame("key-1", to_front=False)
    assert f.frames[0].id == "key-1"


def test_json_round_trip_keeps_other_hosts_keys():
    """compo documents from other GCU hosts (micro, wuffle) keep what
    OpenStereo does not draw: unknown kinds, frame keys, page keys."""
    doc = {"format": "compo", "version": 1, "title": "Pit A",
           "page": {"size": "A3", "orientation": "landscape", "margins": [12, 12, 12, 12],
                    "grid": {"size": 2, "show": True, "snap": True}, "guides": {"x": [10], "y": []},
                    "bleed": 3},
           "frames": [{"id": "qr-1", "kind": "qr", "box": [10, 10, 30, 30], "content": {"text": "x"},
                       "style": {"border": True}, "group": "g1", "_img": "runtime"}],
           "props": {"drawing": "D-001"}, "styles": {"caption": {"size": 8}}}
    fig = Figure.from_dict(doc)
    assert fig.page.mm == (420.0, 297.0)
    out = fig.to_dict()
    assert out["page"]["bleed"] == 3 and out["styles"] == doc["styles"]
    assert out["frames"][0]["group"] == "g1" and "_img" not in out["frames"][0]
    assert out["props"] == {"drawing": "D-001"}
    assert Figure.from_dict(json.loads(json.dumps(out))).to_dict() == out
    with pytest.raises(ValueError):
        Figure.from_dict({"format": "other"})
    with pytest.raises(ValueError):
        Figure.from_dict({**doc, "version": 99})


# ====================================================================== fields
def test_fields():
    fig = new_figure(title="Fabric")
    a = fig.add("text", [0, 50, 10, 10], {"md": "**Figure {fig}.** lower"})
    b = fig.add("text", [0, 10, 10, 10], {"md": "Figure {fig}: upper"})
    fig.props["client"] = "SPAMLab"
    now = dt.datetime(2026, 12, 2, 14, 5)
    host = {"n": lambda arg, frame: {"": 200, "tocher": 200}.get(arg),
            "where": lambda arg, frame: frame.id}
    assert fill_fields(b.content["md"], fig, b) == "Figure 1: upper"  # reading order: b is above a
    assert fill_fields(a.content["md"], fig, a) == "**Figure 2.** lower"
    assert fill_fields("{date:DD/MM/YYYY} {time}", fig, a, now=now) == "02/12/2026 14:05"
    assert fill_fields("{title}, {prop:client}, {prop:none}", fig, a) == "Fabric, SPAMLab, —"
    assert fill_fields("n = {n}, {n:tocher}, {n:missing}", fig, a, host) == "n = 200, 200, {n:missing}"
    assert fill_fields("{where@text-2}", fig, a, host) == "text-2"
    assert fill_fields("{where@nope} {unknown} {not a field}", fig, a, host) == "{where@nope} {unknown} {not a field}"
    assert fill_fields("{n::,.1f}", fig, a, {"n": lambda arg, f: 2343000.0}) == "2,343,000.0"


def test_format_number():
    assert format_number(2343000, ",") == "2,343,000"
    assert format_number(2343000, "_") == "2 343 000"
    assert format_number(0.12345678) == "0.123457"
    assert format_number(7604123.456) == "7604123"  # the integer part is never rounded away
    assert format_number(42) == "42" and format_number(0.25, ".0%") == "25%"
    assert format_number("text") == "text"


# ====================================================================== snapping and letters
def test_snapping():
    fig = new_figure(journal="2 columns", height=100)  # 190 x 100, margins 5
    fig.page.grid["snap"] = False
    other = fig.add("plot", [100, 20, 50, 40])
    box, guides = snap_box([6.2, 30, 40, 20], fig, tol=2.0)  # left edge near the margin (5)
    assert box[0] == pytest.approx(5.0) and ("x", 5.0) in guides
    box, guides = snap_box([30, 21.5, 40, 20], fig, moving_ids=set(), tol=2.0)  # top near the other's top
    assert box[1] == pytest.approx(20.0)
    # resizing moves only the dragged edge: the right edge to the other's left edge
    box, _g = snap_box([30, 70, 68.8, 10], fig, tol=2.0, edges=("x1",))
    assert box[0] == 30 and box[0] + box[2] == pytest.approx(100.0)
    # far from everything: the grid
    fig.page.grid.update(snap=True, size=5.0)
    fig.remove(other.id)
    box, guides = snap_box([42.3, 61.9, 20, 20], fig, tol=0.5)
    assert box[:2] == [pytest.approx(40.0), pytest.approx(60.0)] and guides == []


def test_letters_reading_order_and_replacement():
    fig = new_figure()
    fig.add("plot", [100, 5, 50, 50])  # top right
    fig.add("plot", [5, 6, 50, 50])  # top left (1 mm lower: the same row)
    fig.add("plot", [5, 60, 50, 50])  # second row
    letters = letter_frames(fig)
    assert [(t.content["md"], t.content["of"]) for t in letters] == [
        ("**(a)**", "plot-2"), ("**(b)**", "plot-1"), ("**(c)**", "plot-3")]
    assert len(letter_frames(fig, style="{}")) == 3
    assert sum(1 for f in fig.frames if f.content.get("letter")) == 3  # replaced, not added


# ====================================================================== drawing
def test_page_places_frames_in_mm(project):
    from openstereo.plotting.composition import page_figure
    fig = new_figure(height=120)
    fig.add("plot", [20, 10, 80, 60], {"source": "stereonet", "keys": "none"})
    page = page_figure(fig, env_of(project), dpi=100)
    page.canvas.draw()
    (sub,) = page.subfigs
    px_mm = 100 / 25.4
    x0, y0, x1, y1 = sub.bbox.extents  # pixels, origin at the bottom left
    ph = 120 * px_mm
    assert (x0 / px_mm, (ph - y1) / px_mm, (x1 - x0) / px_mm, (y1 - y0) / px_mm) == pytest.approx(
        (20, 10, 80, 60), abs=0.05)
    ax = sub.axes[0]  # the net fills the frame: its circle (2 x 1.12 units) uses the frame's height
    assert ax.bbox.height / px_mm == pytest.approx(60 * 0.98, rel=0.02)


def test_text_wraps_and_marks_bold(project):
    from openstereo.plotting.composition import frame_figure
    fig = new_figure()
    t = fig.add("text", [0, 0, 40, 30], {"md": "**Figure {fig}.** " + "word " * 20, "size": 9})
    mf = frame_figure(t, fig, env_of(project), dpi=100)
    ys = sorted({round(x.get_position()[1], 3) for x in mf.texts})
    assert len(ys) >= 3  # wrapped into lines
    bold = [x.get_text() for x in mf.texts if x.get_fontweight() == "bold"]
    assert bold == ["Figure 1."]  # a run of one weight is one text object (one piece in Inkscape)
    assert any(x.get_text().startswith("word word") for x in mf.texts)  # no leading space (PDF drops it)
    xs = [x.get_position()[0] for x in mf.texts if x.get_position()[1] == max(ys)]
    assert xs == sorted(xs)


def test_key_draws_legend_and_colour_bar(project):
    from openstereo.plotting.composition import frame_figure
    fig = new_figure()
    fig.add("plot", [0, 0, 80, 80], {"source": "stereonet", "keys": "none"})
    key = fig.add("key", [82, 0, 40, 70], {})
    mf = frame_figure(key, fig, env_of(project), dpi=100)
    assert mf.legends and any("tocher" in t.get_text() for t in mf.legends[0].get_texts())
    assert len(mf.axes) == 1  # the colour bar of the contours
    key.content["bars"] = False
    assert len(frame_figure(key, fig, env_of(project), dpi=100).axes) == 0


@pytest.mark.parametrize("suffix", [".pdf", ".svg", ".eps", ".png"])
def test_export(project, tmp_path, suffix):
    from openstereo.plotting.composition import export_figure
    fig = new_figure(title="Fig T", height=110)
    fig.add("plot", [5, 5, 70, 70], {"source": "stereonet", "keys": "none"})
    fig.add("plot", [80, 5, 60, 60], {"source": "rose"})
    fig.add("plot", [5, 78, 180, 25], {"source": "fabric"})
    fig.add("text", [145, 5, 40, 20], {"md": "**Figure {fig}.** n = {n}"})
    fig.add("micro-only", [150, 30, 20, 20], {})  # another host's kind: drawn as a note, not an error
    path = export_figure(fig, env_of(project), tmp_path / f"f{suffix}", dpi=100)
    data = path.read_bytes()
    assert len(data) > 1000
    if suffix == ".svg":
        s = data.decode("utf-8")
        assert "n = 200" in s and "Figure" in s  # text stays text
        assert 'width="538.' in s  # 190 mm in points
    if suffix == ".png":
        from matplotlib.image import imread
        assert imread(path).shape[:2] == (round(110 / 25.4 * 100), round(190 / 25.4 * 100))


# ====================================================================== the project
def test_project_saves_figures(project, tmp_path):
    fig = new_figure(title="Saved")
    fig.add("plot", [5, 5, 70, 70], {"source": "stereonet"})
    project.figures.append(fig)
    project.save(tmp_path / "p.json")
    q = Project.load(tmp_path / "p.json")
    assert [f.to_dict() for f in q.figures] == [fig.to_dict()]
    d = json.loads((tmp_path / "p.json").read_text())
    del d["figures"]  # a project of an older version
    (tmp_path / "old.json").write_text(json.dumps(d))
    assert Project.load(tmp_path / "old.json").figures == []
    project.figures.clear()
    assert "figures" not in project.to_dict()


def test_undo_snapshot_holds_figures(project):
    pytest.importorskip("PySide6")
    from openstereo.gui.undo import ProjectState
    before = ProjectState(project)
    fig = new_figure()
    project.figures.append(fig)
    added = ProjectState(project)
    assert ("structure",) in added.changed_parts(before)
    fig.add("text", [0, 0, 10, 10], {"md": "x"})
    edited = ProjectState(project)
    assert edited.changed_parts(added) == frozenset({("figure", 0)})
    added.apply(project)
    assert project.figures[0].frames == []
    before.apply(project)
    assert project.figures == []


# ====================================================================== the editor
def test_figures_tab(project, tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication, QMessageBox
    app = QApplication.instance() or QApplication([])
    QMessageBox.warning = staticmethod(lambda *a, **k: None)
    QMessageBox.information = staticmethod(lambda *a, **k: None)
    from openstereo.gui.main_window import MainWindow
    w = MainWindow()
    try:
        w.resize(1300, 850)
        w.show()
        t = read_table(DATA / "tocher.txt")
        w.ctl.add_item("tocher", build_dataset(t, guess_spec(t)))
        app.processEvents()
        w.ctl.modified = False
        w.show_panel("figures")
        app.processEvents()
        P = w.figures
        assert w.ctl.project.figures == [] and not w.ctl.modified  # opening the tab changes nothing
        P.add_plot("stereonet")
        P.add_key()
        P.add_plot("rose")
        P.add_caption()
        P.add_letters()
        assert len(w.ctl.project.figures) == 1
        ids = [f.id for f in P.fig.frames]
        assert ids[:4] == ["plot-1", "key-1", "plot-2", "text-1"] and len(ids) == 6
        # frames fit across the page, inside the margins
        cx, cy, cw, ch = P.fig.page.content_box()
        for f in P.fig.frames[:3]:
            assert cx <= f.box[0] and f.box[0] + f.box[2] <= cx + cw + 1e-6
        P.render_frames()
        assert all(P.items[f.id].image is not None for f in P.fig.frames)
        # nudge, duplicate, delete, undo
        P.select(["plot-2"])
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest
        x0 = P.fig.frame("plot-2").box[0]
        QTest.keyClick(P.view, Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier)
        assert P.fig.frame("plot-2").box[0] == pytest.approx(x0 + 5)
        import openstereo.gui.undo as undo_mod
        merge, undo_mod.MERGE_SECONDS = undo_mod.MERGE_SECONDS, -1.0  # one step per edit here
        try:
            w.ctl._flush()
            P.duplicate_selected()
            w.ctl._flush()
            assert len(P.fig.frames) == 7
            P.delete_selected()
            w.ctl._flush()
            assert len(P.fig.frames) == 6
            w.ctl.history.stack.undo()
            app.processEvents()
            assert len(w.ctl.project.figures[0].frames) == 7  # the duplicate is back
            assert len(P.fig.frames) == 7  # and the tab shows the restored figure
            w.ctl.history.stack.redo()
            app.processEvents()
            assert len(P.fig.frames) == 6
        finally:
            undo_mod.MERGE_SECONDS = merge
        # a mouse drag moves the frame (and snaps)
        f = P.fig.frame("plot-1")
        c = P.view.mapFromScene(f.box[0] + 10, f.box[1] + 10)
        QTest.mousePress(P.view.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, c)
        from PySide6.QtCore import QPoint
        QTest.mouseMove(P.view.viewport(), QPoint(c.x() + 40, c.y() + 30))
        QTest.mouseRelease(P.view.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                           QPoint(c.x() + 40, c.y() + 30))
        assert P.fig.frame("plot-1").box[:2] != [5.0, 5.0]
        # export through the panel's own path
        from openstereo.plotting.composition import export_figure
        out = export_figure(P.fig, P.env(), tmp_path / "tab.pdf")
        assert out.read_bytes()[:4] == b"%PDF"
        assert np.isfinite(P.view.px_per_mm())
    finally:
        w.ctl.modified = False
        w.close()


# ====================================================================== per-frame data and view
@pytest.fixture
def three_sets():
    from openstereo.core.datasets import PlaneSet
    p = Project()
    t = read_table(DATA / "tocher.txt")
    d = build_dataset(t, guess_spec(t))
    for name, (lo, hi) in (("NE", (0, 120)), ("S", (120, 240)), ("W", (240, 360))):
        m = (d.dipdir >= lo) & (d.dipdir < hi)
        p.add(name, PlaneSet(d.dipdir[m], d.dip[m]))
    p.items[2].visible = False
    return p


def test_project_for(three_sets):
    from openstereo.plotting.composition import project_for
    p = three_sets
    before = json.dumps(p.to_dict(), sort_keys=True)
    q = project_for(p, {"datasets": ["W", "NE"], "layers": ["contours"], "projection": "equal-angle",
                        "hemisphere": "upper", "rotation": "none", "grid": True, "font_size": 7})
    assert [it.name for it in q.items] == ["W", "NE"]  # the frame's order; W shown though hidden
    assert all(it.visible for it in q.items)
    assert [lyr.kind for lyr in q.items[0].layers if lyr.visible] == ["contours"]
    assert (q.view.projection, q.view.hemisphere, q.view.grid, q.view.font_size) == ("equal-angle", "upper",
                                                                                       True, 7.0)
    assert json.dumps(p.to_dict(), sort_keys=True) == before  # the project itself is untouched
    assert [it.name for it in project_for(p, {"layers": ["poles"]}).items] == ["NE", "S"]  # visible ones
    assert project_for(p, {}).items == p.items


def test_net_radius_in_mm(project):
    from openstereo.plotting.composition import fit_radius, frame_figure
    fig = new_figure()
    f = fig.add("plot", [0, 0, 90, 70], {"source": "stereonet", "keys": "none", "radius": 25})
    mf = frame_figure(f, fig, env_of(project), dpi=100)
    mf.canvas.draw()
    ax = mf.axes[0]
    (x0, _y), (x1, _y1) = ax.transData.transform([(-1, 0), (1, 0)])
    assert (x1 - x0) / 2 / (100 / 25.4) == pytest.approx(25.0, rel=1e-3)  # the primitive's radius in mm
    assert fit_radius([0, 0, 90, 70]) == pytest.approx(70 / 2.30)


def test_markup_and_math_fields(project):
    from openstereo.plotting.composition import parse_markup
    assert parse_markup("**Figure 1.** *n* = $\\sigma_1$-axis") == [
        ("Figure", True, False, False), ("1.", True, False, True), ("n", False, True, True),
        ("=", False, False, True), ("$\\sigma_1$-axis", False, False, True)]
    assert parse_markup("US$ 5") == [("US\\$", False, False, False), ("5", False, False, True)]
    assert parse_markup("a**b**c") == [("a", False, False, False), ("b", True, False, False),
                                       ("c", False, False, False)]
    fig = new_figure()
    t = fig.add("text", [0, 0, 50, 10], {"md": "$\\sigma_{n}$ and {n}"})
    assert fill_fields(t.content["md"], fig, t, {"n": lambda a, f: 200}) == "$\\sigma_{n}$ and 200"


def test_statistics_fields_and_scope(three_sets):
    from openstereo.plotting.composition import host_fields
    from openstereo.report import att
    p = three_sets
    fig = new_figure()
    net = fig.add("plot", [0, 0, 60, 60], {"source": "stereonet", "datasets": ["W"]})
    cap = fig.add("text", [0, 62, 60, 10], {"md": "", "of": net.id})
    fields = host_fields(p, fig)

    def fill(md, frame=cap):
        return fill_fields(md, fig, frame, fields)
    w = p.items[2].data
    assert fill("{n} {datasets}") == f"{len(w)} W"  # about the plot the caption refers to
    assert fill("{n} {datasets}", fig.add("text", [0, 0, 1, 1], {})) == \
        f"{len(p.items[0].data) + len(p.items[1].data)} NE, S"  # the whole project: the visible ones
    f = p.items[0].data.fisher(0.95)
    assert fill("{mean:NE} {kappa:NE:.2f} {a95:NE:.1f}") == f"{att(f.mean)} {f.kappa:.2f} {f.alpha:.1f}"
    e = w.eigen
    assert fill("{v1} {s1::.3f} {K::.2f}") == f"{att(e.eigenvectors[0])} {e.eigenvalues[0]:.3f} {e.K:.2f}"


# ====================================================================== tables and images
def test_tables(three_sets):
    from openstereo.plotting.composition import frame_figure, table_rows
    p = three_sets
    cols, rows = table_rows(p, {"table": "eigen"})
    assert cols[0] == "Dataset" and [r[0] for r in rows] == ["NE", "S"]  # visible only
    assert rows[0][5] == f"{p.items[0].data.eigen.eigenvalues[0]:.3f}"
    cols, rows = table_rows(p, {"table": "fisher", "datasets": ["W"]})
    assert [r[0] for r in rows] == ["W"] and cols[-1] == "α95"
    cols, rows = table_rows(p, {"table": "tsv", "tsv": "Site\tn\nA\t12\nB\t7"})
    assert cols == ["Site", "n"] and rows == [["A", "12"], ["B", "7"]]
    assert table_rows(p, {"table": "tsv", "tsv": "Site; n\nA; 3"}) == (["Site", "n"], [["A", "3"]])
    with pytest.raises(ValueError):
        table_rows(p, {"table": "nope"})
    fig = new_figure()
    small = fig.add("table", [0, 0, 60, 12], {"table": "tsv", "tsv": "a\tb\n" + "\n".join(f"{k}\t{k}" for k in
                                                                                        range(30))})
    texts = [t.get_text() for t in frame_figure(small, fig, env_of(p), dpi=100).texts]
    assert any("more rows" in s for s in texts)  # what does not fit is counted


def test_image_frames(tmp_path, project):
    from matplotlib.image import imsave
    from openstereo.plotting.composition import frame_figure, image_array, image_src
    arr = np.zeros((40, 80, 3))
    arr[:, :40] = 1.0
    imsave(tmp_path / "half.png", arr)
    src = image_src(tmp_path / "half.png")
    assert src.startswith("data:image/png;base64,")
    assert image_array(src).shape == (40, 80, 4)
    fig = new_figure()
    f = fig.add("image", [0, 0, 40, 40], {"src": src, "fit": "cover"})
    shown = frame_figure(f, fig, env_of(project), dpi=50).axes[0].images[0].get_array()
    assert shown.shape[0] == shown.shape[1] == 40  # cropped to the frame's square
    f.content["fit"] = "contain"
    assert frame_figure(f, fig, env_of(project), dpi=50).axes[0].images[0].get_array().shape[:2] == (40, 80)


# ====================================================================== files
def test_pdf_carries_the_figure(tmp_path, project):
    import shutil
    import subprocess
    from openstereo.plotting.composition import export_figure, figure_from_pdf, read_figure_file
    fig = new_figure(title="Carried")
    fig.add("plot", [5, 5, 60, 60], {"source": "stereonet", "datasets": ["tocher"]})
    fig.font_size = 8.0
    pdf = export_figure(fig, env_of(project), tmp_path / "f.pdf")
    data = pdf.read_bytes()
    assert data.startswith(b"%PDF") and data.rstrip().endswith(b"%%EOF") and data.count(b"startxref") == 2
    assert figure_from_pdf(pdf).to_dict() == fig.to_dict()
    assert read_figure_file(pdf).to_dict() == fig.to_dict()
    plain = export_figure(fig, env_of(project), tmp_path / "plain.pdf", embed=False)
    assert figure_from_pdf(plain) is None
    with pytest.raises(ValueError):
        read_figure_file(plain)
    js = export_figure(fig, env_of(project), tmp_path / "f.compo.json")
    assert read_figure_file(js).to_dict() == fig.to_dict()
    if shutil.which("pdfdetach"):  # poppler reads the attachment too
        out = subprocess.run(["pdfdetach", "-list", str(pdf)], capture_output=True, text=True)
        assert "figure.compo.json" in out.stdout


# ====================================================================== arranging and templates
def test_groups_align_distribute_match():
    from openstereo.composition import multiples_grid
    fig = new_figure()
    a = fig.add("text", [10, 10, 20, 10])
    b = fig.add("text", [40, 30, 30, 10])
    c = fig.add("text", [100, 5, 10, 20])
    fig.add("text", [0, 90, 5, 5])
    assert fig.group([a.id, b.id]) == "group-1"
    assert fig.group_of(a.id) == [a.id, b.id] and fig.group_of(c.id) == [c.id]
    assert fig.units([a.id, b.id, c.id]) == [[a.id, b.id], [c.id]]
    fig.align([a.id, b.id, c.id], "top")  # the group moves as one
    assert (a.box[1], b.box[1], c.box[1]) == (5, 25, 5)
    c.locked = True
    fig.align([a.id, c.id], "left")  # the locked frame is the reference
    assert a.box[0] == 100 and c.box[0] == 100 and b.box[0] == 130
    fig.ungroup([a.id])
    assert fig.group_of(b.id) == [b.id]
    c.locked = False
    for k, f in enumerate((a, b, c)):
        f.box = [[0, 0, 10, 10], [17, 0, 20, 10], [90, 0, 10, 10]][k]
    fig.distribute([c.id, a.id, b.id], "h")  # outer ones stay, equal gaps
    assert b.box[0] == pytest.approx(10 + (90 - 10 - 20 - 10 + 10 - 10) / 2 + 0, abs=30)
    gaps = [b.box[0] - (a.box[0] + a.box[2]), c.box[0] - (b.box[0] + b.box[2])]
    assert gaps[0] == pytest.approx(gaps[1])
    fig.match_size([b.id, a.id], "height")
    assert a.box[3] == b.box[3] and a.box[2] == 10
    fig.page.margins = [5, 5, 4, 5]
    assert fig.fit_height() and fig.page.height == 99.0  # the lowest frame (95) + the bottom margin
    boxes = multiples_grid([0, 0, 100, 50], 3, 2, gap=2, caption=5)
    assert boxes[0] == [0, 5, 49, 19] and boxes[2] == [0, 31, 49, 19]
    with pytest.raises(ValueError):
        multiples_grid([0, 0, 10, 10], 9, 3)


def test_templates():
    from openstereo.composition import BUILTIN_TEMPLATES, builtin_template, from_template
    for key in BUILTIN_TEMPLATES:
        fig = builtin_template(key, "T", tr=str.upper)
        assert fig.frames and any(f.content.get("letter") for f in fig.frames)
        cx, cy, cw, ch = fig.page.content_box()
        for f in fig.frames:  # inside the page
            assert f.box[0] + f.box[2] <= fig.page.mm[0] + 1e-6 and f.box[1] + f.box[3] <= fig.page.mm[1] + 1e-6
        assert any(f.content.get("md", "").isupper() for f in fig.frames if not f.content.get("letter"))
    tpl = builtin_template("three_nets", "My layout")
    tpl.template = True
    fig = from_template(tpl, "Figure 3")
    assert fig.title == "Figure 3" and not fig.template and len(fig.frames) == len(tpl.frames)


def test_figure_sources_registry():
    from openstereo import registry as R
    from openstereo.plotting.composition import FIGURE_SOURCES
    assert {"stereonet", "rose", "fabric", "3d", "paleostress", "focal", "paleomag"} <= set(FIGURE_SOURCES)
    assert R.FIGURE_SOURCES["focal"].plugin != R.BASE
    from openstereo.plugin_loader import PluginAPI
    api = PluginAPI("test-plugin", DATA)
    api.figure_source("test-src", "Test", lambda t, p, o: None)
    with pytest.raises(R.RegistryError):
        api.figure_source("test-src", "Again", lambda t, p, o: None)
    R.unregister_plugin("test-plugin")
    assert "test-src" not in R.FIGURE_SOURCES


def test_plugin_and_paleostress_frames(tmp_path):
    from openstereo.plotting.composition import FIGURE_SOURCES, export_figure
    p = Project()
    t = read_table(DATA / "angelier_1979.txt")
    it = p.add("angelier", build_dataset(t, guess_spec(t)))
    for lyr in it.layers:
        if lyr.kind == "paleostress":
            lyr.visible = True
    it.visible = False  # a frame shows its target anyway
    assert FIGURE_SOURCES["paleostress"].targets(p) == []  # (the project's own list skips hidden ones)
    fig = new_figure(height=110)
    f = fig.add("plot", [5, 5, 180, 100], {"source": "paleostress", "target": "angelier|paleostress"})
    from openstereo.plotting.composition import frame_figure
    mf = frame_figure(f, fig, env_of(p), dpi=60)
    assert "angelier" in (mf._suptitle.get_text() if mf._suptitle else "")
    export_figure(fig, env_of(p), tmp_path / "ps.svg")


def test_figures_tab_round_two(three_sets, tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication, QMessageBox
    app = QApplication.instance() or QApplication([])
    QMessageBox.warning = staticmethod(lambda *a, **k: None)
    from openstereo.gui.main_window import MainWindow
    w = MainWindow()
    try:
        w.resize(1300, 850)
        w.show()
        for it in three_sets.items:
            w.ctl.add_item(it.name, it.data)
        app.processEvents()
        w.show_panel("figures")
        P = w.figures
        P.templates_dir = tmp_path / "templates"
        P.new_from_builtin("three_nets")
        assert len(w.ctl.project.figures) == 1 and len(P.fig.frames) == 7
        net = P.add_plot("stereonet")
        made = P.small_multiples(net.id, ["NE", "S", "W"], cols=3)
        assert len(made) == 6 and P.fig.group_of(made[0]) == made
        radii = {P.fig.frame(i).content["radius"] for i in made if P.fig.frame(i).kind == "plot"}
        assert len(radii) == 1
        P.select([f.id for f in P.fig.frames if f.kind == "plot"][:3])
        P.same_net_size()
        P.group_selected()
        P.ungroup_selected()
        P.align("top")
        P.add_table()
        P.add_text()
        P.render_frames()
        assert all(P.items[f.id].image is not None for f in P.fig.frames if not f.hidden)
        P.save_template("Mine")
        assert [t.title for _p, t in P.user_templates()] == ["Mine"]
        P.new_from_template(P.user_templates()[0][1])
        assert len(w.ctl.project.figures) == 2
        from openstereo.plotting.composition import export_figure
        pdf = export_figure(P.fig, P.env(), tmp_path / "x.pdf")
        P.open_figure(pdf)
        assert len(w.ctl.project.figures) == 3 and P.fig.to_dict()["frames"] == \
            w.ctl.project.figures[1].to_dict()["frames"]
    finally:
        w.ctl.modified = False
        w.close()
