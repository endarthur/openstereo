"""Set windows (Dips-like curved set windows)."""
import numpy as np
import pytest

from openstereo.core.orientation import line_to_vector
from openstereo.core.sets import SetWindow, in_window, membership, window_outline


def test_window_basic_and_shorter_arc():
    w = SetWindow("A", 60, 50, 100, 30)
    v = line_to_vector([80, 80, 120, 80, 59.5], [40, 55, 40, 30, 40])
    assert in_window(v, w).tolist() == [True, False, False, True, False]
    # corners given the other way round: same window (shorter trend arc)
    assert in_window(v, SetWindow("A", 100, 30, 60, 50)).tolist() == in_window(v, w).tolist()
    # window across north
    wn = SetWindow("N", 350, 10, 20, 40)
    assert in_window(line_to_vector([5, 355, 30], [20, 20, 20]), wn).tolist() == [True, True, False]


def test_wrapped_window_takes_the_opposite_side():
    # from 10 deg plunge, past the primitive to -10: near-horizontal axes on both sides
    w = SetWindow("W", 80, 10, 100, -10)
    assert w.wrapped
    v = line_to_vector([90, 270, 270, 90], [5, 5, 15, 15])
    # (270, 5) is the axis (90, -5): inside; (270, 15) = (90, -15): outside
    assert in_window(v, w).tolist() == [True, True, False, False]


def test_overlap_policies_and_union():
    v = line_to_vector([80, 85, 120], [40, 40, 40])
    w1 = SetWindow("A", 70, 30, 90, 50)  # contains rows 0, 1
    w2 = SetWindow("B", 82, 30, 125, 50)  # contains rows 1, 2
    last = membership(v, [w1, w2], "last")
    assert last["A"].tolist() == [True, False, False] and last["B"].tolist() == [False, True, True]
    first = membership(v, [w1, w2], "first")
    assert first["A"].tolist() == [True, True, False] and first["B"].tolist() == [False, False, True]
    both = membership(v, [w1, w2], "all")
    assert both["A"].tolist() == [True, True, False] and both["B"].tolist() == [False, True, True]
    # two windows with the same set name: union, each point once
    u = membership(v, [w1, SetWindow("A", 82, 30, 125, 50)], "last")
    assert list(u) == ["A"] and u["A"].tolist() == [True, True, True]
    with pytest.raises(ValueError):
        membership(v, [w1], "sometimes")


def test_outline_is_closed_on_window_boundary():
    w = SetWindow("A", 60, 50, 100, 30)
    o = window_outline(w)
    assert np.allclose(o[0], line_to_vector(60, 30), atol=1e-12)
    assert in_window(o, SetWindow("A", 59.99, 29.99, 100.01, 50.01)).all()


def test_long_arc_windows():
    # A. Endlein (a36, P3 11): windows wider than 180 deg of trend
    w = SetWindow("L", 60, 30, 100, 50, long_arc=True)
    assert w.trend_range == (100.0, 320.0)
    v = line_to_vector([80, 200, 350, 40, 200], [40, 40, 40, 40, 60])
    assert in_window(v, w).tolist() == [False, True, True, True, False]
    # the complement of the shorter arc, at the same plunges
    short = in_window(v, SetWindow("S", 60, 30, 100, 50))
    assert (in_window(v, w) ^ short).tolist() == [True, True, True, True, False]
    # equal trends: the whole ring between the two plunges
    ring = SetWindow("R", 0, 20, 0, 40, long_arc=True)
    assert ring.trend_range == (0.0, 360.0)
    assert in_window(line_to_vector(np.arange(0, 360, 15), 30), ring).all()
    assert not in_window(line_to_vector(np.arange(0, 360, 15), 10), ring).any()
    # the outline runs along the longer arc
    o = window_outline(w)
    assert in_window(o, SetWindow("L", 60.01, 29.99, 99.99, 50.01, long_arc=True)).all()
    assert not in_window(line_to_vector(80, 40)[None], SetWindow("L", 60.01, 29.99, 99.99, 50.01, True)).any()


def test_long_arc_style_label_and_old_projects():
    from openstereo.project import Layer, SetWindowStyle
    st = SetWindowStyle(trend1=60, plunge1=30, trend2=100, plunge2=50, long_arc=True)
    assert st.window_def().trend_range == (100.0, 320.0)
    assert "(longer arc)" in Layer("set_window", st, True).display_label
    assert SetWindowStyle().long_arc is False  # projects saved before a45 keep the shorter arc


def test_set_names_escaped_once_in_report():
    # S21 (A. Endlein, a36): set names were HTML-escaped twice
    from openstereo.core.io import read_table
    from openstereo.importers import ImportSpec, build_dataset
    from openstereo.project import Layer, Project, SetWindowStyle
    from openstereo.report import item_report
    from test_core import DATA
    it = Project().add("tocher", build_dataset(read_table(DATA / "tocher.txt"), ImportSpec("planes_dd", [0, 1])))
    it.layers.append(Layer("set_window", SetWindowStyle(set_name="A&B <1>", trend1=0, plunge1=0,
                                                         trend2=359, plunge2=89)))
    html = item_report(it)
    assert "A&amp;B &lt;1&gt;" in html and "&amp;amp;" not in html
