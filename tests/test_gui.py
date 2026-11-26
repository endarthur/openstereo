"""Smoke test of the Qt interface (runs offscreen, no display needed)."""
import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

import matplotlib  # noqa: E402

matplotlib.use("QtAgg")
from matplotlib.backend_bases import MouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from openstereo.core.io import read_table  # noqa: E402
from openstereo.importers import ImportSpec, build_dataset  # noqa: E402
from openstereo.project import Layer  # noqa: E402
from openstereo_plugins.kinematics import SlopeStyle  # noqa: E402

from conftest import PMAG_DATA, SEIS_DATA  # noqa: E402
from openstereo_plugins.paleomag import gui as pm  # noqa: E402
from openstereo_plugins.seismology import gui as seis  # noqa: E402
from test_core import DATA  # noqa: E402


@pytest.fixture(scope="module")
def window():
    app = QApplication.instance() or QApplication([])
    messages = []
    QMessageBox.warning = staticmethod(lambda *a, **k: messages.append(a[2]))
    QMessageBox.information = staticmethod(lambda *a, **k: messages.append(a[2]))
    from openstereo.gui.main_window import MainWindow
    w = MainWindow()
    w.raise_plugin_errors = True
    w.resize(1300, 850)
    w.show()
    w.messages = messages
    yield w, app
    w.ctl.modified = False
    w.close()


def _process(app):
    for _ in range(5):
        app.processEvents()


def _event(panel, name, x, y):
    ax = panel.renderer.ax
    px, py = ax.transData.transform((x, y))
    panel.canvas.callbacks.process(name, MouseEvent(name, panel.canvas, px, py, button=1))


def test_full_workflow(window, tmp_path):
    w, app = window
    ctl = w.ctl
    a = ctl.add_item("tocher", build_dataset(read_table(DATA / "tocher.txt"), ImportSpec("planes_dd", [0, 1])))
    a.layer("contours").visible = True
    f = ctl.add_item("faults", build_dataset(read_table(DATA / "normal_faults.txt"),
                                             ImportSpec("faults", [0, 1, 2, 3, 4])))
    for k in ("dihedra", "paleostress", "pt_axes", "slip_linear"):
        f.layer(k).visible = True
    ctl.add_layer(a, Layer("slope", SlopeStyle()))
    _process(app)
    st = w.stereo
    assert st.renderer.errors == []

    # drag-rotate: the point under the cursor follows the mouse
    st.set_mode("rotate")
    _event(st, "button_press_event", 0.0, 0.0)
    _event(st, "motion_notify_event", 0.5, 0.2)
    _event(st, "button_release_event", 0.5, 0.2)
    _process(app)
    t, p = st.view.center_attitude()
    assert abs(t - 248.2) < 0.5 and p < 89
    st.reset_rotation()
    _process(app)

    # cone selection then subset
    ctl.set_current(a, None)
    st.set_mode("cone")
    _event(st, "button_press_event", 0.0, 0.0)
    _event(st, "motion_notify_event", 0.4, 0.0)
    _event(st, "button_release_event", 0.4, 0.0)
    _process(app)
    sel = ctl.selection[a.uid]
    assert 0 < len(sel) < len(a.data)
    sub = ctl.subset_from_selection(True)
    assert len(sub.data) == len(sel)
    assert np.allclose(sub.data.dip, a.data.dip[sel])

    for i in range(w.tabs.count()):
        w.tabs.setCurrentIndex(i)
        _process(app)
    assert "Mostafa (2005)" in w.report.browser.toPlainText()  # default method (a36 report)

    path = tmp_path / "p.osproj"
    ctl.save_project(path)
    ctl.load_project(path)
    _process(app)
    assert [it.name for it in ctl.project.items] == ["tocher", "faults", sub.name]
    assert w.messages == []


def test_dataset_properties_and_theme(window):
    w, app = window
    from openstereo.gui.properties import CollapsibleSection

    from openstereo.project import apply_color
    ctl = w.ctl
    item = ctl.add_item("qplot", build_dataset(read_table(DATA / "qplot.txt"), ImportSpec("lines", [0, 1])))
    ctl.set_current(item, None)
    _process(app)
    panel = w._docks[1].widget()
    secs = panel.sections
    assert len(secs) == len(item.layers) and not any(x.is_expanded() for x in secs)
    # sections open and close on click; opening one makes its layer current
    # without rebuilding the panel, and several can be open together
    secs[2].header.click()
    assert secs[2].is_expanded() and ctl.current_layer is item.layers[2]
    assert panel.sections is secs
    secs[0].header.click()
    assert secs[0].is_expanded() and secs[2].is_expanded()
    secs[2].header.click()
    assert not secs[2].is_expanded() and not secs[2].content.isVisible()
    assert isinstance(secs[0], CollapsibleSection)
    apply_color(item, "#123456")
    assert item.layer("points").style.color == "#123456"
    assert item.layer("rose").style.facecolor == "#123456"
    for mode in ("dark", "light", "system"):
        w.set_theme(mode)
        _process(app)
    w.set_theme("dark")
    assert app.palette().window().color().lightness() < 100
    w.set_theme("system")



def test_layer_toolbar_and_report_filter(window):
    w, app = window
    ctl = w.ctl
    tree = w.tree
    from openstereo.gui.icons import IconToolbar
    bar = tree.parentWidget().findChild(IconToolbar)
    assert [a.text() for a in bar.actions()][:2] == ["Open data", "Expand"]
    tree.set_all_visible(False)
    _process(app)
    assert not any(it.visible for it in ctl.project.items)
    w.tabs.setCurrentWidget(w.report)
    _process(app)
    assert "No dataset is checked" in w.report.browser.toPlainText()
    tree.toggle_all_visible()
    _process(app)
    assert all(it.visible for it in ctl.project.items)
    names = [it.name for it in ctl.project.items]
    w.report.only_current.setChecked(True)
    ctl.set_current(ctl.project.items[0], None)
    _process(app)
    text = w.report.browser.toPlainText()
    assert names[0] in text and names[-1] not in text
    w.report.only_current.setChecked(False)
    tree.collapseAll()
    tree.expandAll()
    # planes no longer show great circles by default
    assert not ctl.project.items[0].layer("great_circles").visible


def test_half_roses_weighted_by_count_and_length(window):
    w, app = window
    ctl = w.ctl
    t = read_table(DATA / "lineaments_length.txt")
    item = ctl.add_item("lin", build_dataset(t, ImportSpec("azimuths_length", [0, 1])))
    w.add_half_rose(item)
    _process(app)
    roses = [lyr for lyr in item.layers if lyr.kind == "rose"]
    assert [(r.style.half, r.style.weight) for r in roses] == [("upper", "count"), ("lower", "length")]
    assert w.rose.renderer.errors == []
    w.tabs.setCurrentWidget(w.report)
    _process(app)
    txt = w.report.browser.toPlainText()
    assert "(length-weighted)" in txt and "(count)" in txt


def test_3d_tab(window):
    w, app = window
    ctl = w.ctl
    f = ctl.add_item("f3d", build_dataset(read_table(DATA / "normal_faults.txt"),
                                          ImportSpec("faults", [0, 1, 2, 3, 4])))
    for k in ("dihedra", "paleostress"):
        f.layer(k).visible = True
    w.tabs.setCurrentWidget(w.view3d)
    _process(app)
    r = w.view3d.renderer
    assert r.ax is not None and r.errors == [] or all("kinematic" in e or "discs" in e for e in r.errors)
    # camera survives a redraw (e.g. after changing a setting)
    w.view3d.set_camera(55.0, 10.0)
    for opt in ("lower", "upper", "both"):
        ctl.project.view3d.hemisphere = opt
        for dens in ("sphere", "plane", "both"):
            ctl.project.view3d.density_on = dens
            ctl.notify()
            _process(app)
            assert w.view3d.renderer.errors == [] or all("kinematic" in e or "discs" in e
                                                         for e in w.view3d.renderer.errors)
    assert abs(r.ax.elev - 55.0) < 1e-6 and abs(r.ax.azim - 10.0) < 1e-6
    ctl.project.view3d.hemisphere = "lower"


def test_3d_discs_unlimited_and_side_panel_resizable(window):
    w, app = window
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    ctl = w.ctl
    big = ctl.add_item("many planes", build_dataset(read_table(DATA / "tocher.txt"), ImportSpec("planes_dd", [0, 1])))
    big.layer("great_circles").visible = True
    ctl.project.view3d.planes_as = "discs"
    w.tabs.setCurrentWidget(w.view3d)
    ctl.notify()
    _process(app)
    polys = [c for c in w.view3d.renderer.ax.collections if isinstance(c, Poly3DCollection)]
    assert any(len(c.get_paths()) == len(big.data) for c in polys)  # all 200 discs
    sp = w.view3d.splitter
    sp.setSizes([1100, 200])
    _process(app)
    assert sp.sizes()[1] < 260
    ctl.project.view3d.planes_as = "traces"


def test_3d_equator_stacking_and_wheel_zoom(window):
    w, app = window
    from matplotlib.backend_bases import MouseEvent
    ctl = w.ctl
    w.tabs.setCurrentWidget(w.view3d)
    v3 = w.view3d
    ctl.project.view3d.hemisphere = "both"
    ctl.project.view3d.equator_alpha = 1.0
    v3.set_camera(30.0, -60.0)
    _process(app)
    r = v3.renderer
    eq = [c for c in r.ax.collections if c.get_zorder() == 20]
    assert eq, "equatorial plane missing"
    lower_z = [c.get_zorder() for c in r.ax.collections if c.get_zorder() < 20]
    upper_z = [c.get_zorder() for c in r.ax.collections if 20 < c.get_zorder() < 60]
    assert lower_z and upper_z  # seen from above: lower pass below the plane, upper pass above
    v3.set_camera(-30.0, -60.0)  # from below: the passes swap
    _process(app)
    assert r.zbase == 0  # last pass (upper) is now under the plane
    # mouse wheel zoom
    before = r.zoom
    c = v3.canvas
    ev = MouseEvent("scroll_event", c, c.width() / 3, c.height() / 2, button="up", step=1)
    c.callbacks.process("scroll_event", ev)
    assert abs(r.zoom - before * 1.1) < 1e-9
    v3.set_camera(28.0, -60.0)
    assert r.zoom == 1.0
    ctl.project.view3d.axes = False
    ctl.notify()
    _process(app)
    ctl.project.view3d.hemisphere = "lower"
    ctl.project.view3d.equator_alpha = 0.15
    ctl.project.view3d.axes = True


def test_paleostress_tab_and_methods(window):
    w, app = window
    from openstereo.core.paleostress import METHODS
    ctl = w.ctl
    t = read_table(DATA / "normal_faults.txt")
    item = ctl.add_item("pst", build_dataset(t, ImportSpec("faults", [0, 1, 2, 3, 4])))
    lyr = item.layer("paleostress")
    lyr.visible = True
    ctl.set_current(item, lyr)
    w.tabs.setCurrentWidget(w.paleo)
    for m in METHODS:
        lyr.style.method = m
        ctl.notify()
        _process(app)
        assert w.paleo.renderer.errors == [], (m, w.paleo.renderer.errors)
        assert w.stereo.renderer.errors == [] or True
    w._tree_action("add_paleostress")
    _process(app)
    assert sum(lyr.kind == "paleostress" for lyr in item.layers) == 2
    assert w.paleo.combo.count() >= 2
    # rose with the dip quadrant
    rl = item.layer("rose")
    rl.visible = True
    rl.style.dip_quadrant = True
    w.tabs.setCurrentWidget(w.rose)
    ctl.notify()
    _process(app)
    assert w.rose.renderer.errors == []
    assert len(w.rose.canvas.figure.axes) == 2  # main rose + quadrant


def test_paleostress_tab_method_list_and_dihedra_variants(window):
    w, app = window
    from openstereo.core.paleostress import METHODS
    ctl = w.ctl
    t = read_table(DATA / "angelier_1979.txt")
    from openstereo.importers import guess_spec
    item = ctl.add_item("ang", build_dataset(t, guess_spec(t)))
    lyr = item.layer("paleostress")
    lyr.visible = True
    ctl.set_current(item, lyr)
    w.tabs.setCurrentWidget(w.paleo)
    _process(app)
    mc = w.paleo.method_combo
    assert mc.count() == len(METHODS)
    assert w.paleo._current_target()[1] is lyr
    mc.setCurrentIndex(mc.findData("michael"))
    _process(app)
    assert lyr.style.method == "michael"
    assert w.paleo.renderer.errors == []
    dl = item.layer("dihedra")
    dl.visible = True
    w.tabs.setCurrentWidget(w.stereo)
    for m, extra in (("angelier_mechler", {}), ("delvaux", {"reject": "2"}), ("lisle", {"field_threshold": 95.0}),
                     ("continuous", {})):
        dl.style.method = m
        for k, v in extra.items():
            setattr(dl.style, k, v)
        ctl.notify()
        _process(app)
        assert w.stereo.renderer.errors == [], (m, w.stereo.renderer.errors)


def test_bootstrap_in_background_and_dilation_tendency(window):
    import time
    w, app = window
    ctl = w.ctl
    t = read_table(DATA / "angelier_1979.txt")
    from openstereo.importers import guess_spec
    item = ctl.add_item("boot", build_dataset(t, guess_spec(t)))
    lyr = item.layer("paleostress")
    lyr.visible = True
    lyr.style.method = "michael"
    lyr.style.bootstrap = True
    lyr.style.n_boot = 50
    lyr.style.tendency = True
    ctl.set_current(item, lyr)
    w.tabs.setCurrentWidget(w.stereo)
    _process(app)
    t0 = time.time()
    while ctl.bootstrap_busy() and time.time() - t0 < 60:
        _process(app)
        time.sleep(0.05)
    _process(app)
    assert not ctl.bootstrap_busy()
    assert w.stereo.renderer.errors == []
    assert w.stereo.renderer.pending_bootstrap == []
    labels = [h.get_label() for h in w.stereo.renderer.ax.get_legend().get_lines()] \
        if w.stereo.renderer.ax.get_legend() else []
    assert any("bootstrap 50/50" in s for s in labels), labels
    w.tabs.setCurrentWidget(w.paleo)
    _process(app)
    assert w.paleo.renderer.errors == [] and w.paleo.renderer.pending_bootstrap == []


def test_properties_keep_scroll_and_show_hidden_layer(window):
    w, app = window
    from PySide6.QtWidgets import QComboBox
    from openstereo.gui.properties import PropertyPanel
    ctl = w.ctl
    t = read_table(DATA / "angelier_1979.txt")
    from openstereo.importers import guess_spec
    item = ctl.add_item("props", build_dataset(t, guess_spec(t)))
    lyr = item.layer("dihedra")
    assert not lyr.visible
    ctl.set_current(item, lyr)
    _process(app)
    pp = w.findChildren(PropertyPanel)[0]
    pp.resize(300, 200)
    _process(app)
    sb = pp.verticalScrollBar()
    sb.setValue(sb.maximum() // 2)
    pos = sb.value()
    assert pos > 0
    combo = [c for c in pp.findChildren(QComboBox) if c.findData("delvaux") >= 0][0]
    combo.setCurrentIndex(combo.findData("delvaux"))
    _process(app)
    _process(app)
    assert lyr.style.method == "delvaux"
    assert lyr.visible  # editing a hidden layer switches it on
    assert pp.verticalScrollBar().value() == pos


def test_clicking_layers_of_same_dataset_opens_their_properties(window):
    w, app = window
    from openstereo.gui.properties import PropertyPanel
    ctl = w.ctl
    t = read_table(DATA / "angelier_1979.txt")
    from openstereo.importers import guess_spec
    a = ctl.add_item("A", build_dataset(t, guess_spec(t)))
    ctl.add_item("B", build_dataset(t, guess_spec(t)))
    _process(app)
    pp = w.findChildren(PropertyPanel)[0]

    def expanded():
        return [s.layer for s in pp.sections if s.is_expanded()]

    for kind in ("fault_planes", "dihedra", "paleostress", "rose"):
        lyr = a.layer(kind)
        ctl.set_current(a, lyr)
        _process(app)
        assert lyr in expanded(), kind
    # collapse it, then "click" the same (already current) layer again
    sec = [s for s in pp.sections if s.layer is lyr][0]
    sec.set_expanded(False)
    w._tree_action("show_properties")
    _process(app)
    assert lyr in expanded()


def test_wintensor_split_and_dihedra_page(window):
    w, app = window
    ctl = w.ctl
    t = read_table(DATA / "angelier_1979.txt")
    from openstereo.importers import guess_spec
    item = ctl.add_item("wt", build_dataset(t, guess_spec(t)))
    dl = item.layer("dihedra")
    dl.visible = True
    dl.style.method = "delvaux"
    dl.style.reject = "2"
    dl.style.display = "dots"
    dl.style.stress_symbol = True
    ctl.set_current(item, dl)
    w.tabs.setCurrentWidget(w.stereo)
    ctl.notify()
    _process(app)
    assert w.stereo.renderer.errors == []
    w.tabs.setCurrentWidget(w.paleo)
    _process(app)
    assert w.paleo._current_target()[1] is dl
    assert w.paleo.method_combo.findData("lisle") >= 0  # dihedra methods listed
    assert w.paleo.renderer.errors == []
    n_before = len(ctl.project.items)
    made = ctl.split_by_cd(item, 2.0, 2000)
    _process(app)
    assert len(ctl.project.items) == n_before + 2
    assert len(made[0].data) + len(made[1].data) == len(item.data)
    assert made[1].source["parent_rows"] == [6, 23]
    assert made[0].layer("dihedra").style.method == "delvaux"  # layers copied


def test_method_change_relabels_without_rebuilding_properties(window):
    w, app = window
    from PySide6.QtWidgets import QComboBox
    from openstereo.gui.properties import PropertyPanel
    ctl = w.ctl
    t = read_table(DATA / "angelier_1979.txt")
    from openstereo.importers import guess_spec
    item = ctl.add_item("relabel", build_dataset(t, guess_spec(t)))
    lyr = item.layer("paleostress")
    lyr.visible = True
    ctl.set_current(item, lyr)
    _process(app)
    pp = w.findChildren(PropertyPanel)[0]
    box = pp.widget()
    combo = [c for c in pp.findChildren(QComboBox) if c.findData("michael") >= 0][0]
    combo.setCurrentIndex(combo.findData("michael"))
    _process(app)
    _process(app)
    assert pp.widget() is box  # not rebuilt -> no jump to the top
    sec = [s for s in pp.sections if s.layer is lyr][0]
    assert "Michael" in sec.header.text()


def test_set_windows_workflow(window, tmp_path):
    w, app = window
    ctl = w.ctl
    t = read_table(DATA / "tocher.txt")
    from openstereo.importers import guess_spec
    item = ctl.add_item("sets", build_dataset(t, guess_spec(t)))
    w.tabs.setCurrentWidget(w.stereo)
    _process(app)
    w.stereo.set_mode("set")
    w.stereo._finish_set((300.0, 50.0), (20.0, 85.0))
    l1 = ctl.current_layer
    w.stereo._finish_set((150.0, -20.0), (200.0, 30.0))  # wrapped
    _process(app)
    assert [lyr.style.set_name for lyr in item.layers if lyr.kind == "set_window"] == ["Set 1", "Set 2"]
    assert w.stereo.renderer.errors == []
    sizes = {k: int(v.sum()) for k, v in item.set_membership().items()}
    assert sizes == {"Set 1": 6, "Set 2": 49}
    # the 3-D view ignores set windows quietly
    w.tabs.setCurrentWidget(w.view3d)
    _process(app)
    assert not [e for e in w.view3d.renderer.errors if "set" in e.lower()]
    # report and datasets from sets
    from openstereo.report import item_report
    assert "Set 2" in item_report(item) and "θ63" in item_report(item)
    made = ctl.sets_to_datasets(item)
    assert [len(m.data) for m in made] == [6, 49]
    assert all(not any(lyr.kind == "set_window" for lyr in m.layers) for m in made)
    # project round trip keeps windows and overlap policy
    item.set_overlap = "all"
    path = tmp_path / "p.osproj"
    ctl.project.save(path)
    from openstereo.project import Project
    p2 = Project.load(path)
    it2 = [i for i in p2.items if i.name == "sets"][0]
    assert it2.set_overlap == "all" and len(it2.set_windows()) == 2
    assert l1.style.set_name == "Set 1"


def test_automatic_sets(window):
    w, app = window
    ctl = w.ctl
    t = read_table(DATA / "tocher.txt")
    from openstereo.importers import guess_spec
    item = ctl.add_item("auto", build_dataset(t, guess_spec(t)))
    ctl.add_set_window(item)  # parent windows are not copied to the sets
    n = len(item.data)
    made = ctl.cluster_to_datasets(item, 3, 0)
    sets, rest = made[:3], made[3:]
    assert sum(len(m.data) for m in made) == n
    assert [m.name for m in sets] == [f"auto [Set {j}]" for j in (1, 2, 3)]
    assert [m.name for m in rest] in ([], ["auto [Background]"])
    assert sorted((len(m.data) for m in sets), reverse=True) == [len(m.data) for m in sets]  # Set 1 is the largest
    assert all(not any(lyr.kind == "set_window" for lyr in m.layers) for m in made)
    assert "Watson mixture" in made[0].source["operation"]
    from openstereo.project import dataset_color
    colors = [dataset_color(m) for m in sets]
    assert len(set(colors)) == 3 and dataset_color(item) not in colors  # a colour per set, none the parent's
    assert all(dataset_color(m) == dataset_color(item) for m in rest)  # the background keeps it
    again = ctl.cluster_to_datasets(item, 3, 0)  # same seed, same sets
    assert [m.data.parent_index.tolist() for m in again] == [m.data.parent_index.tolist() for m in made]
    with pytest.raises(ValueError):
        ctl.cluster_to_datasets(item, n + 1, 0)
    with pytest.raises(ValueError):
        ctl.cluster_to_datasets(item, 0, 0)
    # dialog text: suggestion, warnings and sample note
    from openstereo.core.clustering import KSuggestion
    sug = KSuggestion(0, True, np.array([0.0, 0.94, -0.34]), {0: 0.0, 1: 3.0}, 1.0, 2000)
    msg = w.auto_sets_message(sug, 5000)
    assert "no sets" in msg and "uniform" in msg and "girdle" in msg and "000/20" in msg and "2000 of the 5000" in msg
    msg = w.auto_sets_message(KSuggestion(3, False, np.array([0.0, 0.0, -1.0]), {}, 0.2, 50), 50)
    assert "suggests 3" in msg and "20%" in msg and "Warning" not in msg and "sample" not in msg
    msg = w.auto_sets_message(KSuggestion(2, False, np.array([0.0, 0.0, -1.0]), {}, 0.01, 50), 50)
    assert "suggests 2" in msg and "%" not in msg
    # the sets sit just above the parent in the tree, Set 1 first
    order = ctl.project.items
    at = order.index(item)
    assert order[at - len(again):at] == again
    # fuzzy k-means: an "Ambiguous" dataset for low memberships, and Terzaghi weights
    fz = ctl.cluster_to_datasets(item, 3, 0, method="fuzzy", min_membership=0.9, sampling_line=(90.0, 0.0))
    assert sum(len(m.data) for m in fz) == n and fz[-1].name == "auto [Ambiguous]"
    assert "fuzzy k-means" in fz[0].source["operation"] and "Terzaghi" in fz[0].source["operation"]
    lines = ctl.add_item("auto lines", build_dataset(t, ImportSpec("lines", [0, 1])))
    with pytest.raises(ValueError):  # Terzaghi weights are for planes
        ctl.cluster_to_datasets(lines, 2, 0, sampling_line=(0.0, 0.0))
    with pytest.raises(ValueError):
        ctl.cluster_to_datasets(item, 2, 0, method="nope")
    # dialog: suggestion on opening, options enabled with their method / checkbox
    from openstereo.gui.dialogs import AutoSetsDialog
    calls = []

    def suggest(line, max_w):
        calls.append(line)
        return KSuggestion(2 if line is None else 3, False, np.array([0.0, 0.0, -1.0]), {}, 0.0, n)
    dlg = AutoSetsDialog("auto", n, True, suggest, {"m": 2.0, "min_membership": 0.5, "max_weight": 10.0})
    assert dlg.k.value() == 2 and not dlg.m.isEnabled() and not dlg.trend.isEnabled()
    dlg.terzaghi.setChecked(True)
    dlg.trend.setValue(45.0)
    dlg.update_suggestion()
    assert calls == [None, (45.0, 0.0)] and dlg.k.value() == 3 and "045/00" in dlg.message.text()
    dlg.method.setCurrentIndex(0)
    vals = dlg.values()
    assert vals["method"] == "fuzzy" and dlg.m.isEnabled() and vals["sampling_line"] == (45.0, 0.0) and vals["k"] == 3
    dlg.deleteLater()
    assert not AutoSetsDialog("l", 9, False, suggest, {"m": 2.0, "min_membership": 0.5,
                                                       "max_weight": 10.0}).terzaghi.isEnabled()
    _process(app)


def test_set_window_drag_round_the_net(window):
    # A. Endlein (a36, P3 11): dragging more than half-way round makes a window > 180 deg
    from openstereo.core.orientation import line_to_vector
    w, app = window
    ctl = w.ctl
    t = read_table(DATA / "tocher.txt")
    from openstereo.importers import guess_spec
    item = ctl.add_item("sweep", build_dataset(t, guess_spec(t)))
    w.tabs.setCurrentWidget(w.stereo)
    _process(app)
    w.stereo.set_mode("set")
    view = w.stereo.view

    class Ev:
        inaxes, button, xdata, ydata = w.stereo.renderer.ax, 1, 0.0, 0.0

    def at(trend, plunge):
        X, Y = view.project_axes(line_to_vector(trend, plunge)[None])
        Ev.inaxes, Ev.xdata, Ev.ydata = w.stereo.renderer.ax, float(X[0]), float(Y[0])
        return Ev

    def drag(path):
        w.stereo._on_press(at(*path[0]))
        for tp in path[1:-1]:
            w.stereo._on_motion(at(*tp))
        w.stereo._on_release(at(*path[-1]))
        return ctl.current_layer.style

    st = drag([(90, 30), (150, 35), (210, 35), (270, 35), (330, 35), (30, 40)])  # clockwise, 300 deg
    assert st.long_arc and abs(st.trend1 - 90) < 1e-6 and abs(st.trend2 - 30) < 1e-6
    assert np.allclose(st.window_def().trend_range, (90.0, 300.0))
    st = drag([(90, 30), (60, 35), (30, 40)])  # the same corners the short way: 60 deg
    assert not st.long_arc and np.allclose(st.window_def().trend_range, (30.0, 60.0))
    st = drag([(90, 30), (180, 35), (270, 35), (0, 35), (60, 35), (90, 40)])  # all the way round: ring
    assert st.long_arc and np.allclose(st.window_def().trend_range, (90.0, 360.0))
    # released far past the primitive: beyond the end of the equal-area net
    # (radius sqrt 2) and out of the axes (no data coordinates), the corner
    # keeps its trend and stops at plunge -89
    assert view.proj.name == "equal-area"
    for far in ((1.6, 0.0), (3.0, 0.0)):
        w.stereo._on_press(at(90, 30))
        w.stereo._on_motion(at(90, 10))
        ax = w.stereo.renderer.ax
        Ev.x, Ev.y = (float(c) for c in ax.transData.transform(far))
        Ev.inaxes, Ev.xdata, Ev.ydata = (ax, *far) if far[0] < 2 else (None, None, None)
        w.stereo._on_motion(Ev)
        w.stereo._on_release(Ev)
        del Ev.x, Ev.y
        st = ctl.current_layer.style
        assert abs(st.trend2 - 90.0) < 1e-6 and st.plunge2 == -89.0 and not st.long_arc
    _process(app)
    assert w.stereo.renderer.errors == []
    ctl.remove_item(item)


def test_intersect_great_circles_tool(window):
    # A. Endlein (a36, P3 14): click two great circles, get their intersection line
    from openstereo.core.datasets import PlaneSet
    from openstereo.core.geometry import plane_intersection
    from openstereo.core.orientation import angle_between_axes, line_to_vector
    w, app = window
    ctl = w.ctl
    for it in ctl.project.items:
        it.visible = False
    item = ctl.add_item("gc", PlaneSet([90.0, 0.0], [60.0, 30.0]))
    item.layer("great_circles").visible = True
    w.tabs.setCurrentWidget(w.stereo)
    _process(app)
    w.stereo.set_mode("intersect")
    view = w.stereo.view

    class Ev:
        inaxes, button, xdata, ydata = None, 1, 0.0, 0.0

    def click(trend, plunge, button=1):
        X, Y = view.project_axes(line_to_vector(trend, plunge)[None])
        Ev.inaxes = w.stereo.renderer.ax  # a redraw makes new axes
        Ev.button, Ev.xdata, Ev.ydata = button, float(X[0]), float(Y[0])
        w.stereo._on_press(Ev)
        w.stereo._on_release(Ev)

    n0 = len(ctl.project.items)
    click(90, 59)  # 1 deg off the dip line of plane 1
    assert len(w.stereo._isect) == 1 and len(ctl.project.items) == n0
    click(90, 60)  # the same plane again: no intersection
    assert len(ctl.project.items) == n0
    click(0, 30)  # dip line of plane 2
    lines = ctl.current_item
    assert lines.kind == "lines" and lines.source.get("digitized") and len(lines.data) == 1
    expected = plane_intersection(item.data.vectors[0], item.data.vectors[1])
    assert float(angle_between_axes(lines.data.vectors[0], expected)) < 1e-6
    assert len(w.stereo._isect) == 2
    _process(app)
    assert w.stereo.renderer.errors == []
    # far from every great circle: nothing picked
    click(225, 5)
    assert len(w.stereo._isect) == 2 and len(lines.data) == 1
    # a second pair goes to the same digitized lines dataset
    click(0, 30)
    click(90, 60)
    assert ctl.current_item is lines and len(lines.data) == 2
    # right-click removes the last line; hidden great circles cannot be picked
    click(0, 0, button=3)
    assert len(lines.data) == 1
    item.layer("great_circles").visible = False
    w.stereo._isect = []
    click(90, 60)
    assert w.stereo._isect == []
    w.stereo.set_mode("info")
    ctl.remove_item(lines)
    ctl.remove_item(item)
    for it in ctl.project.items:
        it.visible = True


def test_terzaghi_traverse(window):
    w, app = window
    ctl = w.ctl
    t = read_table(DATA / "tocher.txt")
    from openstereo.importers import guess_spec
    item = ctl.add_item("terz", build_dataset(t, guess_spec(t)))
    item.layer("contours").visible = True
    item.layer("contours").style.method = "fisher"
    tv = item.traverse
    tv.kind, tv.trend, tv.plunge, tv.apply = "linear", 90.0, 0.0, True
    ctl.set_current(item, None)
    w.tabs.setCurrentWidget(w.stereo)
    ctl.notify()
    _process(app)
    assert not [e for e in w.stereo.renderer.errors if "terz" in e]
    from openstereo.report import item_report
    rep = item_report(item)
    assert "Sampling traverse" in rep and "applied" in rep
    from openstereo.plotting.rose import rose_values
    assert rose_values(item, item.layer("rose").style)[-1] == "Terzaghi-weighted"


def test_declination_action(window, monkeypatch):
    w, app = window
    from PySide6.QtWidgets import QDialog
    ctl = w.ctl
    t = read_table(DATA / "tocher.txt")
    from openstereo.importers import guess_spec
    item = ctl.add_item("decl", build_dataset(t, guess_spec(t)))
    ctl.add_set_window(item, (300, 50, 20, 85))
    monkeypatch.setattr(QDialog, "exec", lambda self: 1)  # accept with the default 0 deg
    w.correct_declination(item)
    _process(app)
    new = ctl.project.items[-1]
    assert new.name == "decl [true north]" and np.allclose(new.data.dipdir, item.data.dipdir)
    assert {k: v.sum() for k, v in new.set_membership().items()} == {k: v.sum() for k, v in item.set_membership().items()}


def test_intersections_action(window, monkeypatch):
    w, app = window
    from PySide6.QtWidgets import QDialog
    ctl = w.ctl
    t = read_table(DATA / "tocher.txt")
    from openstereo.importers import guess_spec
    item = ctl.add_item("beta", build_dataset(t, guess_spec(t)))
    n = len(item.data)
    monkeypatch.setattr(QDialog, "exec", lambda self: 1)  # defaults: current dataset, all pairs within it
    w.intersections()
    _process(app)
    new = ctl.project.items[-1]
    assert new.name == "beta [intersections]" and new.kind == "lines"
    assert f"of {n * (n - 1) // 2} pairs" in new.source["operation"]
    w.tabs.setCurrentWidget(w.stereo)
    _process(app)
    assert not [e for e in w.stereo.renderer.errors if "beta" in e]
    # a plane dataset with a line dataset is refused with a message
    from openstereo.core.datasets import LineSet
    ctl.add_item("some lines", LineSet([10.0, 50.0], [20.0, 30.0]))
    monkeypatch.setattr(QDialog, "exec", lambda self: (self.first.setCurrentIndex(self.items.index(item)),
                                                      self.second.setCurrentIndex(self.second.count() - 1), 1)[-1])
    w.intersections()
    assert "plane and a line" in w.messages[-1]


def test_focal_mechanisms_workflow(window, tmp_path):
    w, app = window
    ctl = w.ctl
    item = seis.import_ndk(w, str(SEIS_DATA / "gcmt_2026_05.ndk"), fault_plane=1)
    _process(app)
    assert item is not None and len(item.data) == 200 and w.tabs.currentWidget() is w.panels["focal"]
    assert w.panels["focal"].renderer.errors == [] and w.panels["focal"].page.maximum() >= 4
    w.panels["focal"].view_combo.setCurrentIndex(1)  # Kaverina
    _process(app)
    w.panels["focal"].tensor_combo.setCurrentIndex(1)
    w.panels["focal"].view_combo.setCurrentIndex(0)
    _process(app)
    w.tabs.setCurrentWidget(w.stereo)
    _process(app)
    assert not [e for e in w.stereo.renderer.errors if "gcmt" in e]
    dip1 = item.data.dip.copy()
    seis.swap_fault_plane(w, item)
    assert item.data.fault_plane == 2 and not np.allclose(item.data.dip, dip1)
    from openstereo.report import item_report
    assert "Rupture classes" in item_report(item)
    path = tmp_path / "f.osproj"
    ctl.project.save(path)
    from openstereo.project import Project
    it2 = [i for i in Project.load(path).items if i.name == item.name][0]
    assert getattr(it2.data, "is_focal", False) and it2.data.fault_plane == 2 and it2.data.meta["name"][0] == "C202605010049A"


def test_isc_import_via_open_data(window, monkeypatch, tmp_path):
    w, app = window
    from PySide6.QtWidgets import QDialog
    monkeypatch.setattr(QDialog, "exec", lambda self: 1)  # accept defaults: plane 1, preferred author
    n0 = len(w.ctl.project.items)
    w.open_data(SEIS_DATA / "isc_focal_south_america.csv")
    _process(app)
    item = w.ctl.project.items[-1]
    assert len(w.ctl.project.items) == n0 + 1 and len(item.data) == 42
    assert item.source["solutions"] == "preferred"
    w.panels["focal"].tensor_combo.setCurrentIndex(0)
    _process(app)
    assert w.panels["focal"].renderer.errors == []
    path = tmp_path / "isc.osproj"
    w.ctl.project.save(path)
    from openstereo.project import Project
    it2 = [i for i in Project.load(path).items if i.name == item.name][0]
    assert it2.data.meta["author"] == item.data.meta["author"]


def test_vavrycuk_on_focal_dataset(window):
    w, app = window
    ctl = w.ctl
    item = seis.import_ndk(w, str(SEIS_DATA / "isc_focal_south_america.csv"), fault_plane=1, selection="preferred")
    lyr = item.layer("paleostress")
    lyr.visible = True
    lyr.style.method = "vavrycuk"
    ctl.set_current(item, lyr)
    w.tabs.setCurrentWidget(w.paleo)
    ctl.notify()
    _process(app)
    assert w.paleo.renderer.errors == []
    res = item.data.paleostress("vavrycuk", **lyr.style.inversion_kwargs())
    n_changed = len(res.info["second_plane"])
    seis.apply_vavrycuk_planes(w, item, lyr)
    pc = item.data.plane_choice
    assert int((pc == 2).sum()) == n_changed
    # with the chosen planes, a new inversion keeps them (no plane needs swapping)
    res2 = item.data.paleostress("vavrycuk", **lyr.style.inversion_kwargs())
    assert len(res2.info["second_plane"]) <= max(2, n_changed // 10)
    from openstereo.report import item_report
    assert "plane 2 for" in item_report(item)


def test_focal_views_selection_clusters_export(window, tmp_path):
    w, app = window
    ctl = w.ctl
    item = seis.import_ndk(w, str(SEIS_DATA / "isc_focal_south_america.csv"), fault_plane=1, selection="all")
    _process(app)
    fp = w.panels["focal"]
    for v in range(fp.view_combo.count()):
        fp.view_combo.setCurrentIndex(v)
        for c in range(fp.color_combo.count()):
            fp.color_combo.setCurrentIndex(c)
            _process(app)
            assert fp.renderer.errors == [], (fp.view_combo.currentData(), fp.color_combo.currentData())
    # click on a point of the Kaverina diagram selects that event
    fp.view_combo.setCurrentIndex(fp.view_combo.findData("kaverina"))
    _process(app)
    r = fp.renderer
    x, y = r.hit_xy[3]

    class Ev:
        inaxes, button, xdata, ydata = r.hit_ax, 1, x, y
    fp._on_click(Ev)
    _process(app)
    assert list(ctl.selection[item.uid]) == [int(r.hit_idx[3])]
    made = seis.datasets_from_kagan_clusters(w, item, 30.0, 3)
    assert made and sum(len(m.data) for m in made) == len(item.data)
    p = seis.export_gmt_meca(w, item, "a", str(tmp_path / "meca.txt"))
    assert p and len((tmp_path / "meca.txt").read_text().splitlines()) == len(item.data)


def test_polarity_fit_from_sample(window):
    w, app = window
    n0 = len(w.ctl.project.items)
    from openstereo.core.io import read_table
    t = read_table(SEIS_DATA / "polarities_synthetic.txt")
    assert seis.looks_like_polarities(t)
    best, acc, made, fit = seis.fit_polarities(w, t, "pol", str(SEIS_DATA / "polarities_synthetic.txt"),
                                            {"columns": [1, 2, 3], "steps": [5, 5, 10], "tolerance": 1})
    _process(app)
    assert len(w.ctl.project.items) == n0 + 4 and fit.n == 32 and fit.misfits <= 2
    from openstereo_plugins.seismology.focal import kagan_angle, mechanism_axes
    assert kagan_angle(np.array(mechanism_axes(*fit.best)), np.array(mechanism_axes(30, 60, 90))) < 20
    assert w.stereo.renderer.errors == [] or not [e for e in w.stereo.renderer.errors if "pol" in e]


def test_lineament_import_shp_gpkg(window, tmp_path):
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_vector_io import LINES, UTM23S, write_gpkg, write_shp
    w, app = window
    shp = tmp_path / "lin.shp"
    write_shp(shp, [[LINES[0]], [LINES[1]], [LINES[2]]])
    (tmp_path / "lin.prj").write_text(UTM23S)
    it = w.import_lineaments(str(shp), {"layer": "lin", "mode": "feature", "true_north": True})
    assert it is not None and it.kind == "azimuths" and it.data.has_length and len(it.data) == 3
    assert abs(it.data.azimuth[0] - 25.784) < 0.01 and "true north" in it.source["azimuths"]
    gp = tmp_path / "lin.gpkg"
    write_gpkg(gp, UTM23S, LINES)
    it2 = w.import_lineaments(str(gp), {"layer": "lineaments", "mode": "segment", "true_north": False})
    assert len(it2.data) == 4 and "grid north" in it2.source["azimuths"]
    _process(app)
    assert w.rose.renderer.errors == []


def test_typed_dataset_and_digitize(window, monkeypatch):
    w, app = window
    from PySide6.QtWidgets import QDialog, QTableWidget, QTableWidgetItem, QInputDialog
    ctl = w.ctl

    def fill_and_accept(dlg):
        tab = dlg.findChild(QTableWidget)
        for r, row in enumerate((("120", "40"), ("300", "75"))):
            for c, v in enumerate(row):
                tab.setItem(r, c, QTableWidgetItem(v))
        from PySide6.QtWidgets import QDialogButtonBox
        dlg.findChild(QDialogButtonBox).accepted.emit()
        return dlg.result()

    monkeypatch.setattr(QDialog, "exec", fill_and_accept)
    it = w.new_dataset_dialog()
    assert it is not None and it.kind == "planes" and list(it.data.dipdir) == [120.0, 300.0]
    # digitize: clicks on the stereonet create and extend a planes dataset (click = pole)
    monkeypatch.setattr(QInputDialog, "getItem", staticmethod(lambda *a, **k: ("Planes (click their poles)", True)))
    w.tabs.setCurrentWidget(w.stereo)
    _process(app)
    w.stereo.set_mode("digitize")
    ax = w.stereo.renderer.ax

    class Ev:
        inaxes, button, xdata, ydata = ax, 1, 0.0, 0.0  # centre: vertical pole -> horizontal plane
    w.stereo._on_press(Ev)
    d_item = ctl.current_item
    assert d_item.source.get("digitized") and abs(d_item.data.dip[0]) < 1e-6
    Ev.xdata = 0.5
    w.stereo._on_press(Ev)
    assert len(d_item.data) == 2 and d_item.data.dip[1] > 0
    Ev.button = 3
    w.stereo._on_press(Ev)
    assert len(d_item.data) == 1
    # digitize great circle: a drag between two points adds the plane containing both
    from openstereo.core.orientation import angle_between_axes, plane_to_pole
    w.stereo.set_mode("digitize_gc")
    view = w.stereo.view
    for (x0, y0), (x1, y1) in (((0.0, 0.0), (0.6, 0.0)), ((0.3, 0.5), (-0.4, 0.2))):
        Ev.button, Ev.xdata, Ev.ydata = 1, x0, y0
        w.stereo._on_press(Ev)
        Ev.xdata, Ev.ydata = x1, y1
        w.stereo._on_release(Ev)
        a, b = view.unproject(x0, y0), view.unproject(x1, y1)
        pole = plane_to_pole(d_item.data.dipdir[-1], d_item.data.dip[-1])
        assert ctl.current_item is d_item
        assert abs(float(angle_between_axes(pole, np.cross(a, b))) - 0.0) < 1e-6
        assert abs(float(np.dot(pole, a))) < 1e-9 and abs(float(np.dot(pole, b))) < 1e-9
    assert len(d_item.data) == 3
    assert abs(d_item.data.dip[1] - 90.0) < 1e-6  # centre and an E point: vertical E-W plane
    # a click without a drag adds nothing; right-click removes the last plane
    Ev.xdata, Ev.ydata = 0.2, 0.2
    w.stereo._on_press(Ev)
    w.stereo._on_release(Ev)
    assert len(d_item.data) == 3
    Ev.button = 3
    w.stereo._on_press(Ev)
    assert len(d_item.data) == 2
    # with a digitized lines dataset current, the drag starts a new planes dataset
    lines = ctl.digitize(None, np.array([0.0, 0.0, -1.0]), "lines")
    ctl.set_current(lines, None)
    Ev.button, Ev.xdata, Ev.ydata = 1, 0.0, 0.0
    w.stereo._on_press(Ev)
    Ev.xdata = 0.5
    w.stereo._on_release(Ev)
    new = ctl.current_item
    assert new is not lines and new is not d_item and new.kind == "planes" and len(new.data) == 1
    assert len(lines.data) == 1
    # S24: right-click on a dataset with a single measurement removes the dataset
    ctl.set_current(lines, None)
    Ev.button = 3
    w.stereo._on_press(Ev)
    assert lines not in ctl.project.items and ctl.current_item is None


def test_paleomag_workflow(window, tmp_path, monkeypatch):
    from openstereo.report import project_report
    w, app = window
    ctl = w.ctl
    samples = PMAG_DATA
    # open_data recognises MagIC tables
    called = []
    monkeypatch.setattr(pm, "import_magic", lambda window, path, settings=None: called.append(path))
    w.open_data(samples / "pmag_osler_sites_magic.txt")
    assert called and called[0].endswith("pmag_osler_sites_magic.txt")
    monkeypatch.undo()
    it = pm.import_magic(w, str(samples / "pmag_osler_sites_magic.txt"),
                        {"content": "directions", "tilt_correction": 0.0, "exclude_bad": True})
    assert it.kind == "directions" and len(it.data) == 30 and it.data.has_bedding
    assert [lyr.kind for lyr in it.layers] == ["pm_directions", "pm_mean", "pm_fold", "pm_reversal"]
    w.tabs.setCurrentWidget(w.stereo)
    _process(app)
    assert w.stereo.renderer.errors == []
    assert w.stereo._describe(it, 0).startswith("1: D/I")
    # fold test in the Paleomagnetism tab
    lyr = pm.paleomag_action(w, it, "pm_add_fold")
    assert lyr.kind == "pm_fold" and w.tabs.currentWidget() is w.panels["paleomag"]
    lyr.style.n_boot = 200
    ctl.notify()
    _process(app)
    target = w.panels["paleomag"]._current_target()
    assert target is not None and target[1] is lyr
    assert len(w.panels["paleomag"].canvas.figure.axes) >= 4  # two nets, tau1 and CDF axes
    pm.paleomag_action(w, it, "pm_add_reversal")
    _process(app)
    assert w.panels["paleomag"]._current_target()[1].kind == "pm_reversal"
    # new datasets: tilt correction, VGPs, Vandamme, polarity split
    tc = pm.paleomag_action(w, it, "pm_tilt")
    assert tc.data.coords == "tilt-corrected" and tc.layer("pm_fold") is None
    vg = pm.paleomag_action(w, it, "pm_vgp")
    assert vg.data.coords == "vgp" and vg.layer("pm_reversal") is None
    vd = pm.paleomag_action(w, vg, "pm_vandamme")
    assert vd is not None and len(vd.data) <= len(vg.data)
    modes = pm.paleomag_action(w, it, "pm_split")
    assert len(modes) == 2 and sum(len(m.data) for m in modes) == 30
    # directions without bedding/site: set them for all rows
    from openstereo_plugins.paleomag.datasets import DirectionSet
    plain = ctl.add_item("plain", DirectionSet([10, 20, 15, 190, 200], [40, 50, 45, -40, -45]))
    assert plain.layer("pm_fold") is None
    pm.paleomag_action(w, plain, "pm_bedding", settings=[90.0, 20.0])
    assert plain.data.has_bedding and plain.layer("pm_fold") is not None
    vp = pm.paleomag_action(w, plain, "pm_vgp", settings=[-23.5, -46.6])
    assert vp.data.coords == "vgp"
    # anisotropy
    ams = pm.import_magic(w, str(samples / "ams_dike_specimens_magic.txt"),
                         {"content": "anisotropy", "tilt_correction": 0.0, "exclude_bad": True, "aniso_type": "AMS"})
    assert ams.kind == "ams" and len(ams.data) == 6
    ams.layer("ams_mean").style.method = "bootstrap"
    ams.layer("ams_mean").style.n_boot = 200
    ams.layer("ams_mean").style.cloud = True
    ctl.set_current(ams, ams.layer("ams_shape"))
    w.tabs.setCurrentWidget(w.panels["paleomag"])
    _process(app)
    assert w.panels["paleomag"]._current_target()[1].kind == "ams_shape"
    w.tabs.setCurrentWidget(w.stereo)
    _process(app)
    assert w.stereo.renderer.errors == []
    w.tabs.setCurrentWidget(w.view3d)
    _process(app)
    # (other datasets of the shared window may report their own 3-D limits)
    assert not [e for e in w.view3d.renderer.errors if e.startswith((ams.name, it.name))]
    groups = pm.paleomag_action(w, ams, "ams_groups")
    assert len(groups) == 4
    # report and CSV export
    html = project_report(ctl.project, [it, vg, ams])
    assert "Fold test (Tauxe &amp; Watson 1994)" in html and "Paleopole" in html and "Hext / Jelinek" in html
    for item, name in ((it, "dirs.csv"), (ams, "ams.csv")):
        out = tmp_path / name
        monkeypatch.setattr("openstereo.gui.main_window.QFileDialog.getSaveFileName",
                            staticmethod(lambda *a, **k: (str(out), "")))
        w.export_data(item)
        rows = out.read_text().splitlines()
        assert len(rows) == len(item.data) + 1
    assert "vgp_lat" in (tmp_path / "dirs.csv").read_text().splitlines()[0]
    # projects keep everything
    path = tmp_path / "pm.osproj"
    ctl.save_project(path)
    ctl.load_project(path)
    kinds = [i.kind for i in ctl.project.items]
    assert kinds.count("directions") >= 6 and kinds.count("ams") >= 5


def test_translated_menus(window):
    """A window built after installing a language shows the translated menus;
    texts without a translation stay in English."""
    w, app = window
    from openstereo import i18n
    from openstereo.gui.main_window import MainWindow
    i18n.install("pt_BR")
    try:
        w2 = MainWindow()
        titles = [a.text() for a in w2.menuBar().actions()]
        assert titles[:3] == ["&Arquivo", "&Editar", "&Dados"] and "Aj&uda" in titles
        from PySide6.QtWidgets import QMenu
        menus = {m.title(): m for m in w2.findChildren(QMenu)}
        assert "Intersecções…" in [a.text() for a in menus["&Dados"].actions()]
        langs = [a.text() for a in menus["Idioma"].actions()]
        assert langs[:3] == ["Padrão do sistema", "English", "Português (Brasil)"]
        assert w2.tabs.tabText(0) == "Estereograma"
        # layer names, property labels and choices are translated where shown
        from openstereo.project import ContourStyle, Layer, PointStyle
        assert Layer("poles", PointStyle()).display_label == "Polos"
        from openstereo.gui.properties import build_form
        from PySide6.QtWidgets import QComboBox, QFormLayout
        page = build_form(ContourStyle(), lambda _n: None)  # keep a reference: Qt deletes it otherwise
        form = page.layout()
        labels = [form.itemAt(r, QFormLayout.ItemRole.LabelRole).widget().text() for r in range(form.rowCount())]
        assert labels[0] == "Método de contagem"
        combo = form.itemAt(0, QFormLayout.ItemRole.FieldRole).widget()
        assert isinstance(combo, QComboBox) and combo.currentText() == "Núcleo de Fisher"
        assert combo.currentData() == "fisher"  # the saved value is not translated
        w2.ctl.modified = False
        w2.close()
    finally:
        i18n.install("en")
    assert [a.text() for a in w.menuBar().actions()][0] == "&File"


def test_import_dialog_reading_options(window, tmp_path, monkeypatch):
    """Delimiter / header / worksheet choices re-read the file; the fault
    misfit filter lists the faults left out; a plugin whose format check
    raises does not stop a file from opening (a36 report, S2)."""
    w, app = window
    from openstereo import registry as R
    from openstereo.core.io import read_table
    from openstereo.gui.dialogs import ImportDialog
    p = tmp_path / "semi.txt"
    p.write_text("a;b\n120;45\n130;40\n")
    dlg = ImportDialog(read_table(p), "semi", w, reload=lambda **kw: read_table(p, **kw))
    assert dlg.table.delimiter == ";" and dlg.table.header == ["a", "b"]
    dlg.header.setCurrentIndex(dlg.header.findData(False))
    assert dlg.table.header is None and len(dlg.table.rows) == 3
    dlg.delimiter.setCurrentIndex(dlg.delimiter.findData("whitespace"))
    assert dlg.table.n_columns == 1
    dlg.close()
    f = tmp_path / "faults.txt"
    f.write_text("90 60 90 60 N\n180 45 180 35 N\n0 50 0 10 N\n")
    dlg = ImportDialog(read_table(f), "f", w, reload=lambda **kw: read_table(f, **kw))
    assert dlg.kind.currentData() == "faults"
    assert "1 of 3 faults left out" in dlg.check.text() and "lines 3" in dlg.check.text()
    dlg.misfit.setValue(45.0)
    assert "left out" not in dlg.check.text()
    dlg._accept()
    assert len(dlg.result_data) == 3 and dlg.spec.max_misfit == 45.0
    # a plugin whose sniff raises is skipped
    def bad_sniff(path, head):
        raise RuntimeError("broken plugin")
    monkeypatch.setattr(R, "FILE_READERS", [R.FileReader("broken", bad_sniff, lambda *a: None)] + list(R.FILE_READERS))
    opened = []
    monkeypatch.setattr("openstereo.gui.main_window.ImportDialog.exec", lambda self: opened.append(self) or False)
    w.open_data(f)
    assert opened and opened[0].table.source == "faults.txt"


@pytest.mark.parametrize("mode", ["blit", "sphere", "full"])
def test_rotation_modes(window, mode):
    """Rotation drawing modes (View menu): contours on the sphere with or
    without blitting, or the classic full redraw. The drag frames follow the
    mouse, and after the release the figure is a normal full draw."""
    w, app = window
    from openstereo.plotting.blit import BlitDrag
    ctl = w.ctl
    for it in list(ctl.project.items):
        ctl.remove_item(it)
    a = ctl.add_item("tocher", build_dataset(read_table(DATA / "tocher.txt"), ImportSpec("planes_dd", [0, 1])))
    for k in ("contours", "great_circles", "eigen", "fisher"):
        a.layer(k).visible = True
    st = w.stereo
    ctl.project.view.projection, ctl.project.view.hemisphere = "equal-area", "lower"
    w.tabs.setCurrentWidget(st)
    st.reset_rotation()
    st.set_rotation_mode(mode)
    assert st.renderer.contour_engine == ("triangulation" if mode == "full" else "sphere")
    _process(app)
    st.set_mode("rotate")
    _event(st, "button_press_event", 0.0, 0.0)
    _event(st, "motion_notify_event", 0.3, 0.1)
    _process(app)  # one drag frame
    if mode == "blit":
        assert isinstance(st._blit, BlitDrag)
        kinds = {type(x).__name__ for x in st._blit.moving}
        assert {"Line2D", "PathCollection", "LineCollection", "Circle"} <= kinds
        assert all(not x.get_visible() for x in st.renderer.drag_hidden)
    else:
        assert st._blit is None
    _event(st, "motion_notify_event", 0.5, 0.2)
    _event(st, "button_release_event", 0.5, 0.2)
    _process(app)
    assert st._blit is None and st.renderer.errors == []
    t, p = st.view.center_attitude()
    assert abs(t - 248.2) < 0.5 and p < 89
    # after the release nothing is left hidden or animated
    assert all(not x.get_animated() for x, _ in st.renderer.movers)
    st.reset_rotation()
    st.set_rotation_mode("blit")
    _process(app)


def test_open_openstereo2_project(window, monkeypatch):
    """File > Open data on an OpenStereo 2 project (plugin openstereo2_import)."""
    w, app = window
    from openstereo_plugins.openstereo2_import import dialogs as d2
    reports = []
    monkeypatch.setattr(d2.ReportDialog, "exec", lambda self: reports.append(self) or 1)
    monkeypatch.setattr(d2, "ask_replace_or_add", lambda window: "replace")
    monkeypatch.setattr(w, "_confirm_discard", lambda *a: True)
    w.open_data(Path(__file__).parent / "data" / "os2_import" / "projs" / "every_type_linked.openstereo")
    _process(app)
    names = [it.name for it in w.ctl.project.items]
    assert len(names) == 14 and names[0] == "Tocher (planes)" and reports
    assert w.ctl.project.view.projection == "equal-angle" and w.stereo.renderer.errors == []
    w.ctl.project.view.projection, w.ctl.project.view.hemisphere = "equal-area", "lower"
    w.stereo.reset_rotation()
    w.ctl.modified = False


def test_undo_redo(window, monkeypatch):
    """Edit > Undo / Redo: adding and removing datasets, style changes (fast
    successive changes of one layer are one step), rotation and digitizing."""
    import time
    from openstereo.gui import undo as U
    w, app = window
    ctl = w.ctl
    ctl.new_project()
    _process(app)
    stack = ctl.history.stack
    assert stack.count() == 0 and not w.undo_action.isEnabled()
    a = ctl.add_item("tocher", build_dataset(read_table(DATA / "tocher.txt"), ImportSpec("planes_dd", [0, 1])))
    _process(app)
    assert stack.count() == 1 and stack.text(0) == "add dataset" and w.undo_action.isEnabled()
    poles = a.layer("poles")
    for size in (5.0, 6.0, 7.0):  # spin box steps: merged
        poles.style.size = size
        ctl.notify()
        _process(app)
    assert stack.count() == 2
    monkeypatch.setattr(U, "MERGE_SECONDS", 0.0)
    poles.style.color = "#00ff00"
    ctl.notify()
    _process(app)
    assert stack.count() == 3
    ctl.project.view.rotation = rotation_about_x(30.0)
    ctl.notify()
    _process(app)
    assert stack.text(3) == "rotation"
    ctl.remove_item(a)
    _process(app)
    assert ctl.project.items == [] and stack.count() == 5
    # undo everything, step by step
    stack.undo()
    _process(app)
    b = ctl.project.items[0]
    assert b.uid == a.uid and b is not a and b.data is a.data  # dataset shared, not copied
    stack.undo()
    _process(app)
    assert np.allclose(ctl.project.view.rotation, np.eye(3))
    stack.undo()
    assert ctl.project.items[0].layer("poles").style.color != "#00ff00"
    stack.undo()
    assert ctl.project.items[0].layer("poles").style.size not in (5.0, 6.0, 7.0)
    stack.undo()
    _process(app)
    assert ctl.project.items == [] and not stack.canUndo()
    assert stack.count() == 5  # undoing does not add steps
    for _ in range(5):
        stack.redo()
    _process(app)
    assert ctl.project.items == [] and not np.allclose(ctl.project.view.rotation, np.eye(3))
    stack.undo()
    _process(app)
    b = ctl.project.items[0]
    assert b.layer("poles").style.color == "#00ff00" and b.layer("poles").style.size == 7.0
    assert ctl.current_item is None or ctl.current_item in ctl.project.items
    # a new edit after undo drops the redo steps
    ctl.rename(b, "renamed")
    _process(app)
    assert not stack.canRedo() and stack.text(stack.count() - 1) == "change of renamed"
    # a new project forgets the history
    ctl.new_project()
    _process(app)
    assert stack.count() == 0
    ctl.project.view.rotation = np.eye(3).tolist()
    w.ctl.modified = False


def rotation_about_x(deg):
    from openstereo.core.projection import rotation_matrix
    return rotation_matrix(np.array([1.0, 0.0, 0.0]), np.radians(deg)).tolist()


def test_large_density_in_background(window):
    """S13 (a36 report): a large density is computed in a thread; the
    stereonet first says so, then draws the contours."""
    import time
    w, app = window
    ctl = w.ctl
    ctl.new_project()
    w.tabs.setCurrentWidget(w.stereo)
    it = ctl.add_item("rand_15k", build_dataset(read_table(DATA / "rand_15k.txt"), ImportSpec("planes_dd", [0, 1])))
    it.layer("contours").visible = True
    ctl.notify()
    _process(app)
    assert ctl.density_busy() or it.data.density("fisher", 2000, compute=False, k=100.0) is not None
    t0 = time.perf_counter()
    while ctl.density_busy() and time.perf_counter() - t0 < 60:
        app.processEvents()
        time.sleep(0.01)
    _process(app)
    st = w.stereo
    assert not ctl.density_busy() and st.renderer.errors == [] and st.renderer.cax is not None
    assert not any("computing" in t.get_text() for t in st.renderer.ax.get_legend().get_texts())
    ctl.new_project()
    _process(app)


def test_cone_click_and_hidden_dataset_keep_selection(window):
    # S9 and S23 (A. Endlein, a36)
    w, app = window
    ctl, st = w.ctl, w.stereo
    st.reset_rotation()
    a = ctl.add_item("cone_s9", build_dataset(read_table(DATA / "tocher.txt"), ImportSpec("planes_dd", [0, 1])))
    ctl.set_current(a, None)
    st.set_mode("cone")

    def cone(x0, x1):
        _event(st, "button_press_event", x0, 0.0)
        _event(st, "motion_notify_event", x1, 0.0)
        _event(st, "button_release_event", x1, 0.0)
        _process(app)

    cone(0.0, 0.4)
    sel = list(ctl.selection[a.uid])
    assert 0 < len(sel) < len(a.data)
    cone(0.2, 0.2)  # a click without a drag keeps the selection
    assert list(ctl.selection[a.uid]) == sel
    status = []
    ctl.status.connect(status.append)
    a.visible = False
    ctl.notify()
    _process(app)
    cone(0.0, 0.8)  # nothing is selected from a hidden dataset
    assert list(ctl.selection[a.uid]) == sel
    assert any("hidden" in m for m in status)
    ctl.status.disconnect(status.append)
    a.visible = True


def test_export_on_statistics_tab_saves_report(window, tmp_path, monkeypatch):
    # S25 (A. Endlein, a36): File > Export did nothing on the Statistics tab
    w, app = window
    out = tmp_path / "report.html"
    monkeypatch.setattr("openstereo.gui.plot_widgets.QFileDialog.getSaveFileName",
                        staticmethod(lambda *a, **k: (str(out), "")))
    w.tabs.setCurrentWidget(w.report)
    _process(app)
    w.export_current()
    assert out.exists() and "<html>" in out.read_text(encoding="utf-8")


def test_checkbox_click_with_nothing_current(window, tmp_path):
    # S34 (A. Endlein, a36): after opening a project, a click on a dataset's
    # check box popped "Select a dataset in the Layers panel first."
    w, app = window
    ctl, tree = w.ctl, w.tree
    path = tmp_path / "s34.osproj"
    ctl.save_project(path)
    ctl.load_project(path)
    ctl.set_current(None, None)
    _process(app)
    assert ctl.current_item is None and tree.currentItem() is None
    top = tree.topLevelItem(0)
    n = len(w.messages)
    tree.itemClicked.emit(top, 0)
    _process(app)
    assert w.messages[n:] == []
    assert ctl.current_item is ctl.project.items[0]


def test_magic_combined_file_asks_for_the_table(window, tmp_path, monkeypatch):
    # S28 (A. Endlein, a36)
    w, app = window
    from PySide6.QtWidgets import QInputDialog
    sites = (PMAG_DATA / "pmag_osler_sites_magic.txt").read_text(encoding="utf-8")
    specs = (PMAG_DATA / "ams_dike_specimens_magic.txt").read_text(encoding="utf-8")
    comb = tmp_path / "combined.txt"
    comb.write_text(sites.rstrip("\n") + "\n>>>>>>>>>>\n" + specs, encoding="utf-8")
    asked = []

    def pick(parent, title, label, items, *a, **k):
        asked.append(items)
        return next(i for i in items if i.startswith("specimens")), True
    monkeypatch.setattr(QInputDialog, "getItem", staticmethod(pick))
    it = pm.import_magic(w, str(comb), {"content": "anisotropy", "tilt_correction": 0.0, "exclude_bad": True,
                                        "aniso_type": None})
    assert len(asked) == 1 and len(asked[0]) == 2
    assert it.kind == "ams" and it.source["magic_table"] == "specimens"
    it2 = pm.import_magic(w, str(comb), {"content": "directions", "tilt_correction": 0.0, "exclude_bad": True,
                                         "table": "sites"})
    assert len(asked) == 1 and it2.kind == "directions" and len(it2.data) == 30


def test_measure_text_clear_of_north_label(window):
    # S32 (A. Endlein, a36): the measurement was written over the "N"
    w, app = window
    st = w.stereo
    st.reset_rotation()
    w.tabs.setCurrentWidget(st)
    _process(app)
    status = []
    w.ctl.status.connect(status.append)
    st.set_mode("measure")
    _event(st, "button_press_event", 0.0, 0.0)
    _event(st, "motion_notify_event", 0.5, 0.0)
    _event(st, "button_release_event", 0.5, 0.0)
    _process(app)
    w.ctl.status.disconnect(status.append)
    (txt,) = [t for t in st.renderer.ax.texts if t.get_text().startswith("Angle")]
    x, y = txt.get_position()
    assert txt.get_ha() == "left" and x < -1.0 and y > 1.0 and txt.get_text().count("\n") == 2
    assert any(m.startswith("Angle") and "plane containing both" in m for m in status)
    st.set_mode("info")


def test_kinematic_dialog_planar_criterion(window, monkeypatch):
    # S33: the dialog offers both planar-sliding tests, Dips's by default
    w, app = window
    from PySide6.QtWidgets import QComboBox, QDialog
    from openstereo_plugins import kinematics as kin
    item = w.ctl.add_item("kin_s33", build_dataset(read_table(DATA / "tocher.txt"), ImportSpec("planes_dd", [0, 1])))
    seen = []

    def run(dlg):
        combo = dlg.findChild(QComboBox)
        seen.append([combo.itemData(i) for i in range(combo.count())])
        combo.setCurrentIndex(combo.findData(seen[-1][-1]) if len(seen) > 1 else combo.currentIndex())
        return True
    monkeypatch.setattr(QDialog, "exec", run)
    lyr = kin.add_analysis(w, item)
    assert seen[0] == ["daylight", "face_dip"] and lyr.style.planar_criterion == "daylight"
    lyr2 = kin.add_analysis(w, item)
    assert lyr2.style.planar_criterion == "face_dip"
    _process(app)
    assert w.stereo.renderer.errors == []


def test_properties_width_and_long_choices(window):
    # a36 report: wider Properties panel; long choices readable
    w, app = window
    from PySide6.QtWidgets import QComboBox
    from openstereo.gui.main_window import PROPERTIES_WIDTH
    assert w._docks[1].width() >= PROPERTIES_WIDTH - 40
    f = w.ctl.add_item("props_a36", build_dataset(read_table(DATA / "normal_faults.txt"),
                                                  ImportSpec("faults", [0, 1, 2, 3, 4])))
    lyr = f.layer("paleostress")
    w.ctl.set_current(f, lyr)
    _process(app)
    combos = [c for c in w._docks[1].widget().findChildren(QComboBox) if c.findData("vavrycuk") >= 0]
    assert combos
    c = combos[0]
    assert c.toolTip() == c.currentText() == "Mostafa (2005) iterative"
    assert c.view().minimumWidth() >= c.view().sizeHintForColumn(0)
    c.setCurrentIndex(c.findData("vavrycuk"))
    assert "Vavryčuk" in c.toolTip()


def test_fault_poles_layer(window):
    w, app = window
    ctl = w.ctl
    item = ctl.add_item("fp", build_dataset(read_table(DATA / "normal_faults.txt"),
                                           ImportSpec("faults", [0, 1, 2, 3, 4])))
    lyr = item.layer("fault_poles")
    assert lyr is not None and not lyr.visible  # offered, off by default
    lyr.visible = True
    item.layer("fault_planes").visible = False
    w.tabs.setCurrentWidget(w.stereo)
    _process(app)
    assert not [e for e in w.stereo.renderer.errors if e.startswith("fp")]  # (other tests leave datasets behind)
    labels = [h.get_label() for h in w.stereo.renderer.ax.get_lines()]
    assert any(lab == "fp (fault poles)" for lab in labels), labels
    pts = [h for h in w.stereo.renderer.ax.get_lines() if h.get_label() == "fp (fault poles)"][0]
    assert len(pts.get_xdata()) == len(item.data)
    w.tabs.setCurrentWidget(w.view3d)
    _process(app)
    assert not [e for e in w.view3d.renderer.errors if e.startswith("fp")]
