"""The Figures plugin: figure composition (model.py, draw.py, panel.py)."""
import datetime as dt
import json
import os
import re

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from openstereo_plugins.figures.model import (  # noqa: E402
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
    from openstereo_plugins.figures.draw import host_fields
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
    from openstereo_plugins.figures.draw import page_figure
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
    from openstereo_plugins.figures.draw import frame_figure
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
    from openstereo_plugins.figures.draw import frame_figure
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
    from openstereo_plugins.figures.draw import export_figure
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
    project.extra("figures").append(fig)
    project.save(tmp_path / "p.json")
    q = Project.load(tmp_path / "p.json")
    assert [f.to_dict() for f in q.extra("figures")] == [fig.to_dict()]
    d = json.loads((tmp_path / "p.json").read_text())
    del d["extras"]  # a project of an older version
    (tmp_path / "old.json").write_text(json.dumps(d))
    assert Project.load(tmp_path / "old.json").extra("figures") == []
    project.extra("figures").clear()
    assert "extras" not in project.to_dict()


def test_figures_are_the_plugins_project_data(project, tmp_path):
    """The tab is a plugin: a project opened without it keeps its figures."""
    from openstereo import registry as R
    assert R.PROJECT_DATA["figures"].plugin == "figures" and R.PANELS["figures"].plugin == "figures"
    assert {"figures", "fields"} <= set(R.CLI_COMMANDS)
    assert R.FIGURE_SOURCES["stereonet"].plugin == "figures" and R.FIGURE_SOURCES["focal"].plugin == "seismology"
    fig = new_figure(title="Kept")
    fig.add("plot", [5, 5, 70, 70], {"source": "stereonet"})
    project.extra("figures").append(fig)
    project.save(tmp_path / "p.osproj")
    held = R.PROJECT_DATA.pop("figures")  # as if the plugin were disabled
    try:
        q = Project.load(tmp_path / "p.osproj")
        assert "figures" in q.unavailable_note()
        q.save(tmp_path / "q.osproj")
    finally:
        R.PROJECT_DATA["figures"] = held
    assert [f.to_dict() for f in Project.load(tmp_path / "q.osproj").extra("figures")] == [fig.to_dict()]


def test_export_without_the_caption(project, tmp_path):
    """For documents that typeset the caption themselves (LaTeX's caption command)."""
    from openstereo_plugins.figures.draw import _without_caption, export_figure, host_fields
    from openstereo_plugins.figures.model import caption_frame
    fig = new_figure("Figure 1", height=100)
    fig.add("plot", [5, 5, 80, 80], {"source": "stereonet", "keys": "none"})
    fig.add("text", [5, 87, 180, 9], {"md": "**Figure {fig}.** Poles of {n} planes"})
    assert caption_frame(fig) is fig.frames[1]
    short = _without_caption(fig)
    assert caption_frame(short) is None and short.page.height == pytest.approx(85 + 5)  # net's bottom + margin
    assert fig.page.height == 100  # the figure itself is unchanged
    export_figure(fig, {"project": project, "fields": host_fields(project, fig)}, tmp_path / "n.svg",
                  without_caption=True)
    assert "Poles of" not in (tmp_path / "n.svg").read_text(encoding="utf-8")


def test_undo_snapshot_holds_figures(project):
    pytest.importorskip("PySide6")
    from openstereo.gui.undo import ProjectState
    before = ProjectState(project)
    fig = new_figure()
    project.extra("figures").append(fig)
    added = ProjectState(project)
    assert ("structure",) in added.changed_parts(before)
    fig.add("text", [0, 0, 10, 10], {"md": "x"})
    edited = ProjectState(project)
    assert edited.changed_parts(added) == frozenset({("extra", "figures", 0)})
    added.apply(project)
    assert project.extra("figures")[0].frames == []
    before.apply(project)
    assert project.extra("figures") == []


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
        P = w.panels["figures"]
        assert w.ctl.project.extra("figures") == [] and not w.ctl.modified  # opening the tab changes nothing
        P.add_plot("stereonet")
        P.add_key()
        P.add_plot("rose")
        P.add_caption()
        P.add_letters()
        assert len(w.ctl.project.extra("figures")) == 1
        ids = [f.id for f in P.fig.frames]
        assert ids[:4] == ["plot-1", "key-1", "plot-2", "text-1"] and len(ids) == 6
        # frames fit across the page, inside the margins
        cx, cy, cw, ch = P.fig.page.content_box()
        for f in P.fig.frames[:3]:
            assert cx <= f.box[0] and f.box[0] + f.box[2] <= cx + cw + 1e-6
        P.render_all()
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
            assert len(w.ctl.project.extra("figures")[0].frames) == 7  # the duplicate is back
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
        from openstereo_plugins.figures.draw import export_figure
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
    from openstereo_plugins.figures.draw import project_for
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
    from openstereo_plugins.figures.draw import fit_radius, frame_figure
    fig = new_figure()
    f = fig.add("plot", [0, 0, 90, 70], {"source": "stereonet", "keys": "none", "radius": 25})
    mf = frame_figure(f, fig, env_of(project), dpi=100)
    mf.canvas.draw()
    ax = mf.axes[0]
    (x0, _y), (x1, _y1) = ax.transData.transform([(-1, 0), (1, 0)])
    assert (x1 - x0) / 2 / (100 / 25.4) == pytest.approx(25.0, rel=1e-3)  # the primitive's radius in mm
    assert fit_radius([0, 0, 90, 70]) == pytest.approx(70 / 2.30)


def test_markup_and_math_fields(project):
    from openstereo_plugins.figures.draw import parse_markup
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
    from openstereo_plugins.figures.draw import host_fields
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
    from openstereo_plugins.figures.draw import frame_figure, table_rows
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
    from openstereo_plugins.figures.draw import frame_figure, image_array, image_src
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
    from openstereo_plugins.figures.draw import export_figure, figure_from_pdf, read_figure_file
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
    from openstereo_plugins.figures.model import multiples_grid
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
    from openstereo_plugins.figures.model import BUILTIN_TEMPLATES, builtin_template, from_template
    for key in BUILTIN_TEMPLATES:
        fig = builtin_template(key, "T", tr=str.upper)
        assert fig.frames and any(f.content.get("letter") for f in fig.frames)
        cx, cy, cw, ch = fig.page.content_box()
        for f in fig.frames:  # inside the margins (the figure check would complain otherwise)
            assert cx - 1e-6 <= f.box[0] and f.box[0] + f.box[2] <= cx + cw + 1e-6, (key, f.id, f.box)
            assert cy - 1e-6 <= f.box[1] and f.box[1] + f.box[3] <= cy + ch + 1e-6, (key, f.id, f.box)
        assert any(f.content.get("md", "").isupper() for f in fig.frames if not f.content.get("letter"))
    tpl = builtin_template("three_nets", "My layout")
    tpl.template = True
    fig = from_template(tpl, "Figure 3")
    assert fig.title == "Figure 3" and not fig.template and len(fig.frames) == len(tpl.frames)


def test_figure_sources_registry():
    from openstereo import registry as R
    from openstereo_plugins.figures.draw import FIGURE_SOURCES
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
    from openstereo_plugins.figures.draw import FIGURE_SOURCES, export_figure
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
    from openstereo_plugins.figures.draw import frame_figure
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
        P = w.panels["figures"]
        P.templates_dir = tmp_path / "templates"
        P.new_from_builtin("three_nets")
        assert len(w.ctl.project.extra("figures")) == 1 and len(P.fig.frames) == 7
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
        P.render_all()
        assert all(P.items[f.id].image is not None for f in P.fig.frames if not f.hidden)
        P.save_template("Mine")
        assert [t.title for _p, t in P.user_templates()] == ["Mine"]
        P.new_from_template(P.user_templates()[0][1])
        assert len(w.ctl.project.extra("figures")) == 2
        from openstereo_plugins.figures.draw import export_figure
        pdf = export_figure(P.fig, P.env(), tmp_path / "x.pdf")
        P.open_figure(pdf)
        assert len(w.ctl.project.extra("figures")) == 3 and P.fig.to_dict()["frames"] == \
            w.ctl.project.extra("figures")[1].to_dict()["frames"]
    finally:
        w.ctl.modified = False
        w.close()


# ====================================================================== round 3: scales, marks, maps, checks
@pytest.fixture
def contoured(three_sets):
    for it in three_sets.items:
        it.visible = True
        for lyr in it.layers:
            if lyr.kind == "contours":
                lyr.visible = True
    return three_sets


def test_shared_scale(contoured):
    from openstereo_plugins.figures.draw import frame_figure, host_fields, shared_levels, shared_problems
    p = contoured
    fig = new_figure()
    a = fig.add("plot", [0, 0, 60, 60], {"source": "stereonet", "datasets": ["NE"], "share": "s"})
    b = fig.add("plot", [62, 0, 60, 60], {"source": "stereonet", "datasets": ["W"], "share": "s"})
    fig.add("plot", [0, 62, 60, 60], {"source": "stereonet", "datasets": ["S"]})  # its own scale
    levels = shared_levels(fig, p)["s"]
    from openstereo.project import GRID_DETAIL
    st = p.items[0].layers[[lyr.kind for lyr in p.items[0].layers].index("contours")].style
    maxima = [it.data.density(st.method, GRID_DETAIL[st.grid], **st.density_kwargs()).maximum
              for it in (p.items[0], p.items[2])]
    assert levels[0] == 0.0 and levels[-1] >= max(maxima) - 1e-9  # covers both nets
    env = {"project": p, "fields": host_fields(p, fig)}

    def drawn_levels(frame):
        mf = frame_figure(frame, fig, env, dpi=40)
        from matplotlib.contour import ContourSet
        cs = [a_ for a_ in mf.axes[0].get_children() if isinstance(a_, ContourSet)]
        from matplotlib.collections import Collection
        if cs:
            return list(cs[0].levels)
        arts = [c for c in mf.axes[0].get_children() if isinstance(c, Collection) and getattr(c, "_os_levels", None)]
        return list(arts[0]._os_levels) if arts else None
    assert shared_problems(fig, p) == []
    from openstereo_plugins.figures.draw import _plot_options
    env2 = {**env, "shared": shared_levels(fig, p)}
    assert _plot_options(a, env2)["contour_levels"] == _plot_options(b, env2)["contour_levels"] == levels
    assert "contour_levels" not in _plot_options(fig.frames[2], env2)
    # the frames' own copies of the layers say so; the project's are untouched
    from openstereo_plugins.figures.draw import project_for
    q = project_for(p, _plot_options(a, env2))
    cst = [lyr for lyr in q.items[0].layers if lyr.kind == "contours"][0].style
    assert cst.levels == "custom" and st.levels != "custom"
    # mixed counting methods: no shared scale
    from dataclasses import replace
    cl = [lyr for lyr in p.items[2].layers if lyr.kind == "contours"][0]
    cl.style = replace(cl.style, method="kamb")
    assert shared_problems(fig, p) == ["s"]


def test_marks():
    from openstereo_plugins.figures.draw import parse_marks
    m = parse_marks("plane 120/40 Bedding S0\npole N30E/40SE #c0392b\n% a comment\n\nline 30/090 Fold axis\n"
                    "line 090->30\ncone 30/090 15 #123456 Cone")
    assert [x["kind"] for x in m] == ["plane", "pole", "line", "line", "cone"]
    assert (m[0]["a"], m[0]["b"], m[0]["label"]) == (120.0, 40.0, "Bedding S0")
    assert m[1]["color"] == "#c0392b" and m[1]["a"] == pytest.approx(120.0)  # N30E/40SE: dip direction 120
    assert (m[2]["a"], m[2]["b"]) == (90.0, 30.0) and (m[3]["a"], m[3]["b"]) == (90.0, 30.0)
    assert m[4]["half"] == 15.0 and m[4]["label"] == "Cone"
    for bad in ("plane", "spiral 1/2", "plane abc", "cone 30/090"):
        with pytest.raises(ValueError):
            parse_marks(bad)


def test_marks_follow_the_view(project):
    from openstereo_plugins.figures.draw import frame_figure
    fig = new_figure()
    f = fig.add("plot", [0, 0, 60, 60], {"source": "stereonet", "keys": "none", "marks": "line 0/090 E end"})
    env = env_of(project)

    def mark_xy(frame):
        mf = frame_figure(frame, fig, env, dpi=40)
        lines = [ln for ln in mf.axes[0].lines if ln.get_marker() == "^"]
        return lines[0].get_xydata()[0]
    assert mark_xy(f) == pytest.approx([1.0, 0.0], abs=1e-6)  # horizontal, toward east: on the primitive, right
    f.content["hemisphere"] = "upper"
    assert mark_xy(f)[0] == pytest.approx(-1.0, abs=1e-6)  # seen from above: on the left


def test_map_frame(contoured):
    from openstereo_plugins.figures.draw import frame_figure, parse_stations
    assert parse_stations("name\tx\ty\nNE\t1\t2\nW;3;4;S\n5 6 7") == [
        ("NE", 1.0, 2.0, "NE"), ("W", 3.0, 4.0, "S"), ("5", 6.0, 7.0, "5")]
    with pytest.raises(ValueError):
        parse_stations("A 1 2\nB x y")
    fig = new_figure()
    f = fig.add("map", [0, 0, 120, 80], {"stations": "NE 0 0\nS 1000 500\nnowhere 400 400", "radius": 8,
                                         "scale": 500, "units": "m"})
    mf = frame_figure(f, fig, env_of(contoured), dpi=40)
    assert len(mf.subfigs) == 2  # one net per station with a dataset
    labels = [t.get_text() for t in mf.texts]
    assert "NE" in labels and "nowhere (?)" in labels
    assert any(t.get_text() == "500 m" for t in mf.axes[0].texts)


def test_simulate_vision():
    from openstereo_plugins.figures.draw import simulate_vision
    img = np.zeros((1, 3, 4), np.uint8)
    img[0, 0] = [220, 30, 30, 255]  # red
    img[0, 1] = [30, 160, 30, 255]  # green
    img[0, 2] = [30, 30, 220, 128]  # blue, half transparent
    g = simulate_vision(img, "greyscale")
    assert (g[..., 0] == g[..., 1]).all() and (g[..., 1] == g[..., 2]).all() and g[0, 2, 3] == 128
    d = simulate_vision(img, "deuteranopia").astype(int)
    assert abs(d[0, 0, 0] - d[0, 1, 0]) < abs(int(img[0, 0, 0]) - int(img[0, 1, 0]))  # red and green converge
    assert (simulate_vision(img, "") == img).all()


def test_check_figure(project, tmp_path):
    from matplotlib.image import imsave
    from openstereo_plugins.figures.model import limits
    from openstereo_plugins.figures.draw import check_figure, image_src
    fig = new_figure(height=120)
    fig.props["journal"] = "elsevier"
    assert limits(fig)["max_height"] == 240 and limits(fig)["min_font"] == 6.0
    fig.props["min_font"] = 7
    assert limits(fig)["min_font"] == 7.0
    fig.add("plot", [5, 5, 80, 80], {"source": "stereonet", "keys": "none"})
    fig.add("plot", [60, 5, 60, 60], {"source": "stereonet", "datasets": ["nothing"]})  # overlaps, empty
    fig.add("text", [5, 90, 50, 10], {"md": "tiny {nope}", "size": 4})
    fig.add("text", [150, 110, 60, 20], {"md": "off the page"})
    imsave(tmp_path / "small.png", np.zeros((20, 20, 3)))
    fig.add("image", [100, 70, 40, 40], {"src": image_src(tmp_path / "small.png")})
    issues = check_figure(fig, env_of(project))
    by = {(i["frame"], i["message"].split()[0]) for i in issues}
    msgs = " | ".join(f"{i['frame']}: {i['message']}" for i in issues)
    assert ("text-1", "1") in by or any(i["frame"] == "text-1" and "smaller than 7" in i["message"] for i in issues), msgs
    assert any(i["frame"] == "text-1" and "{nope}" in i["message"] for i in issues), msgs
    assert any(i["frame"] == "text-2" and i["level"] == "error" for i in issues), msgs
    assert any(i["frame"] == "plot-1" and "overlaps plot-2" in i["message"] for i in issues), msgs
    assert any(i["frame"] == "plot-2" and "no data" in i["message"] for i in issues), msgs
    assert any(i["frame"] == "image-1" and "dpi" in i["message"] for i in issues), msgs
    fig.page.height = 260
    assert any(i["frame"] is None and "240" in i["message"] for i in check_figure(fig, env_of(project)))
    clean = new_figure(height=90)
    clean.add("plot", [5, 5, 80, 80], {"source": "stereonet", "keys": "none"})
    assert [i for i in check_figure(clean, env_of(project)) if i["level"] == "error"] == []


def test_equal_spacing_snap():
    fig = new_figure(height=60)
    fig.page.grid["snap"] = False
    fig.add("plot", [10, 10, 20, 20])
    fig.add("plot", [40, 10, 20, 20])  # a 10 mm gap
    box, guides = snap_box([71.5, 12, 20, 20], fig, tol=2.0)
    assert box[0] == pytest.approx(70.0)  # the same 10 mm gap after the second frame
    fig.add("plot", [100, 10, 20, 20])
    box, _g = snap_box([69, 40, 20, 20], fig, tol=2.0)  # another row: no gap snapping there
    assert box[0] == pytest.approx(69.0) or box[0] != pytest.approx(70.0)


def test_atlas(project, tmp_path):
    import shutil
    import subprocess
    from openstereo_plugins.figures.draw import export_atlas, figures_from_pdf, read_figures_file
    f1 = new_figure("One", height=60)
    f1.add("plot", [5, 5, 50, 50], {"source": "stereonet", "keys": "none"})
    f1.add("text", [60, 5, 100, 10], {"md": "**Figure {fig}.** first"})
    f2 = new_figure("Two", height=60)
    f2.add("text", [5, 5, 100, 10], {"md": "**Figure {fig}.** second, page {page} of {pages}"})
    pdf = export_atlas([f1, f2], project, tmp_path / "atlas.pdf", header="{title}")
    data = pdf.read_bytes()
    assert len(re.findall(rb"/Type\s*/Page\b(?!s)", data)) == 2
    back = figures_from_pdf(pdf)
    assert [f.title for f in back] == ["One", "Two"] and len(read_figures_file(pdf)) == 2
    if shutil.which("pdftotext"):
        txt = subprocess.run(["pdftotext", str(pdf), "-"], capture_output=True, text=True).stdout
        flat = re.sub(r"\s+", "", txt)  # (pdftotext does not keep the gaps between separately drawn words)
        assert "Figure2.second,page2of2" in flat and "1/2" in flat and "2/2" in flat and "One" in txt


def test_figures_tab_round_three(contoured, tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QMessageBox
    app = QApplication.instance() or QApplication([])
    QMessageBox.warning = staticmethod(lambda *a, **k: None)
    from openstereo.gui.main_window import MainWindow
    w = MainWindow()
    try:
        w.resize(1300, 850)
        w.show()
        for it in contoured.items:
            w.ctl.add_item(it.name, it.data)
        app.processEvents()
        w.show_panel("figures")
        P = w.panels["figures"]
        net = P.add_plot("stereonet")
        made = P.small_multiples(net.id, ["NE", "S"], cols=2)
        shares = {P.fig.frame(i).content.get("share") for i in made if P.fig.frame(i).kind == "plot"}
        assert len(shares) == 1 and None not in shares
        m = P.add_map()
        assert m.kind == "map" and "draft" in m.content
        for mode in range(P.preview.count()):
            P.preview.setCurrentIndex(mode)
            P.render_all()
        assert all(P.items[f.id].image is not None for f in P.fig.frames if not f.hidden)
        assert isinstance(P.check(), list)
        # a guide dragged out of the left ruler, at x = 50 mm
        app.processEvents()
        v = P.view
        target = v.mapFromScene(50.2, 40)
        QTest.mousePress(v.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(5, 300))
        QTest.mouseMove(v.viewport(), target)
        QTest.mouseRelease(v.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, target)
        assert P.fig.page.guides["x"] and abs(P.fig.page.guides["x"][-1] - 50) <= 1.0
        # copy and paste the frames
        P.select(made[:2])
        n = len(P.fig.frames)
        P.copy_selected()
        P.paste()
        assert len(P.fig.frames) == n + 2
        # an atlas opens as figures
        from openstereo_plugins.figures.draw import export_atlas
        P.new_from_builtin("one_column")
        pdf = export_atlas(w.ctl.project.extra("figures"), w.ctl.project, tmp_path / "a.pdf")
        before = len(w.ctl.project.extra("figures"))
        P.open_figure(pdf)
        assert len(w.ctl.project.extra("figures")) == 2 * before
    finally:
        # Qt's offscreen platform (the tests', CI's) crashes at exit when the clipboard still holds
        # data; the real platforms do not
        QApplication.clipboard().clear()
        w.ctl.modified = False
        w.close()


# ====================================================================== densities in the background
def test_large_densities_are_counted_in_the_background(contoured, monkeypatch):
    """The editor leaves large densities to the controller's workers: a frame
    first shows "counting the density…", is not kept as final, and is drawn
    again, complete, when the worker stores the density. Pages render a
    frame per turn of the event loop."""
    pytest.importorskip("PySide6")
    import time

    from PySide6.QtWidgets import QApplication, QMessageBox

    from openstereo.plotting.stereonet import StereonetRenderer
    app = QApplication.instance() or QApplication([])
    QMessageBox.warning = staticmethod(lambda *a, **k: None)
    from openstereo.gui.main_window import MainWindow
    w = MainWindow()
    try:
        w.resize(1300, 850)
        w.show()
        for it in contoured.items:
            new = w.ctl.add_item(it.name, it.data)
            for lyr in new.layers:
                if lyr.kind == "contours":
                    lyr.visible = True
        app.processEvents()
        monkeypatch.setattr(StereonetRenderer, "DEFER_MIN_PAIRS", 1)  # every density counts as large
        w.show_panel("figures")
        P = w.panels["figures"]
        net = P.add_plot("stereonet")
        made = P.small_multiples(net.id, ["NE", "S", "W"], cols=3)  # a shared scale, waiting for three
        plots = [i for i in made if P.fig.frame(i).kind == "plot"]
        requested = []
        orig = w.ctl.request_density
        monkeypatch.setattr(w.ctl, "request_density", lambda *job: (requested.append(job), orig(*job)))
        # a fresh dataset object: nothing cached yet
        for it in w.ctl.project.items:
            it.data.__dict__.pop("_density_cache", None)
        P.cache.clear()
        P.render_frames(budget=1)  # one frame now, the others on the next turns
        drawn_now = sum(1 for f in P.fig.frames if f.id in P._rendered_this_round)
        assert drawn_now == 1
        assert requested  # sent to the workers, not computed here
        assert all(P.cache.get(i, (1,))[0] is None for i in plots if i in P.cache)  # not kept as final
        end = time.monotonic() + 60
        while (w.ctl.density_busy() or any(P.cache.get(i, (None,))[0] is None for i in plots)) \
                and time.monotonic() < end:
            app.processEvents()
            time.sleep(0.02)
        assert not w.ctl.density_busy()
        assert all(P.cache[i][0] is not None for i in plots)  # complete now, kept
        from openstereo_plugins.figures.draw import shared_levels
        assert shared_levels(P.fig, w.ctl.project, pending=[]) != {}  # the shared scale is made
    finally:
        w.ctl.modified = False
        w.close()


# ====================================================================== maps: lines, world files, grid, spread nets
def test_world_files(tmp_path):
    from matplotlib.image import imsave
    from openstereo_plugins.figures.draw import world_extent, world_file
    imsave(tmp_path / "map.png", np.zeros((200, 300, 3)))
    assert world_file(tmp_path / "map.png") is None and world_extent(tmp_path / "map.png", 300, 200) is None
    # 10 m pixels, the upper-left pixel's centre at (500005, 7600995)
    (tmp_path / "map.pgw").write_text("10\n0\n0\n-10\n500005\n7600995\n")
    assert world_extent(tmp_path / "map.png", 300, 200) == pytest.approx([500000, 503000, 7599000, 7601000])
    (tmp_path / "map.pgw").unlink()
    (tmp_path / "map.wld").write_text("10 0 0 -10 500005 7600995")
    assert world_file(tmp_path / "map.png").name == "map.wld"
    (tmp_path / "map.wld").write_text("10 0.5 0.5 -10 500005 7600995")
    with pytest.raises(ValueError):
        world_extent(tmp_path / "map.png", 300, 200)  # rotated


def test_map_lines_from_gis_files(tmp_path):
    from openstereo_plugins.figures.draw import read_map_lines
    from test_vector_io import LINES, UTM23S, write_gpkg, write_shp
    write_gpkg(tmp_path / "geo.gpkg", UTM23S, LINES)
    lines = read_map_lines(tmp_path / "geo.gpkg")
    assert len(lines) == 3 and lines[0] == [[700000.0, 7400000.0], [700500.0, 7401000.0]]
    write_shp(tmp_path / "faults.shp", [[LINES[0]], [LINES[1], LINES[2]]])
    assert len(read_map_lines(tmp_path / "faults.shp")) == 3  # the second feature has two parts


def test_spread_nets():
    from openstereo_plugins.figures.draw import spread_nets
    apart = [(20, 20), (80, 20)]
    assert spread_nets(apart, 8, [0, 0, 100, 100]) == [(20.0, 20.0), (80.0, 20.0)]  # far apart: unchanged
    out = spread_nets([(50, 50), (55, 50), (50, 50)], 8, [0, 0, 100, 100])
    for i in range(3):
        for j in range(i + 1, 3):
            assert np.hypot(out[i][0] - out[j][0], out[i][1] - out[j][1]) >= 16.9
    assert all(8 - 1e-9 <= x <= 92 + 1e-9 and 8 - 1e-9 <= y <= 92 + 1e-9 for x, y in out)


def test_map_draws_lines_grid_and_leaders(contoured, tmp_path):
    from matplotlib.collections import LineCollection
    from openstereo_plugins.figures.draw import frame_figure
    fig = new_figure()
    f = fig.add("map", [0, 0, 120, 90], {
        "stations": "NE 1000 1000\nS 1020 1000\nW 3000 2500",  # NE and S nearly at one place
        "radius": 8, "vectors": [{"name": "contacts", "color": "#c0392b", "width": 1.0,
                                  "lines": [[[0, 0], [3500, 3000]], [[0, 3000], [3500, 0]]]}]})
    mf = frame_figure(f, fig, env_of(contoured), dpi=40)
    ax = mf.axes[0]
    assert any(isinstance(c, LineCollection) and len(c.get_segments()) == 2 for c in ax.collections)
    assert ax.xaxis._major_tick_kw.get("gridOn") or any(g.get_visible() for g in ax.get_xgridlines())
    from openstereo.plotting.stereonet import PRIMITIVE_Z
    nets = [a for sf in mf.subfigs for a in sf.axes]
    assert nets and not [c for a in nets for c in a.collections
                         if isinstance(c, LineCollection) and c.get_zorder() == PRIMITIVE_Z + 1]  # no ticks
    leaders = [a for a in mf.artists if a.__class__.__name__ == "Line2D" and len(a.get_xdata()) == 2]
    assert len(leaders) == 2  # NE and S moved apart, each with a leader; W stays
    f.content["spread"] = False
    mf2 = frame_figure(f, fig, env_of(contoured), dpi=40)
    assert not [a for a in mf2.artists if a.__class__.__name__ == "Line2D" and len(a.get_xdata()) == 2]


def test_map_tools_in_the_tab(contoured, tmp_path):
    pytest.importorskip("PySide6")
    from matplotlib.image import imsave
    from PySide6.QtWidgets import QApplication, QMessageBox
    from test_vector_io import LINES, UTM23S, write_gpkg
    app = QApplication.instance() or QApplication([])
    QMessageBox.warning = staticmethod(lambda *a, **k: None)
    from openstereo.gui.main_window import MainWindow
    w = MainWindow()
    try:
        w.show()
        for it in contoured.items:
            w.ctl.add_item(it.name, it.data)
        app.processEvents()
        w.show_panel("figures")
        P = w.panels["figures"]
        m = P.add_map()
        imsave(tmp_path / "geo.png", np.zeros((100, 100, 3)))
        (tmp_path / "geo.pgw").write_text("20\n0\n0\n-20\n640010\n7402990\n")
        P.set_map_image(m, tmp_path / "geo.png")
        assert m.content["extent"] == pytest.approx([640000, 642000, 7401000, 7403000])
        write_gpkg(tmp_path / "geo.gpkg", UTM23S, LINES)
        P.add_map_lines(m, tmp_path / "geo.gpkg")
        P.add_map_lines(m, tmp_path / "geo.gpkg")
        assert [v["name"] for v in m.content["vectors"]] == ["geo", "geo"]
        assert m.content["vectors"][0]["color"] != m.content["vectors"][1]["color"]
        P.render_all()
        assert P.items[m.id].image is not None
    finally:
        w.ctl.modified = False
        w.close()
