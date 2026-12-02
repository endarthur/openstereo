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
    assert any(x.get_text().startswith(" word word") for x in mf.texts)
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
