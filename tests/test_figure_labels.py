"""Stereonet figure: selection highlight, legend texts and label placement
(S22, S31, S32 of A. Endlein's a36 test report)."""
import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from matplotlib.colors import to_hex  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from openstereo.core.io import read_table  # noqa: E402
from openstereo.importers import ImportSpec, build_dataset  # noqa: E402
from openstereo.plotting.stereonet import PRIMITIVE_Z, StereonetRenderer  # noqa: E402
from openstereo.project import Project  # noqa: E402
from test_core import DATA  # noqa: E402

HIGHLIGHT = "#ffcc00"


def _planes(poles: bool, circles: bool):
    proj = Project()
    it = proj.add("tocher", build_dataset(read_table(DATA / "tocher.txt"), ImportSpec("planes_dd", [0, 1])))
    it.layer("poles").visible = poles
    it.layer("great_circles").visible = circles
    return proj, it


def _highlights(proj, it, rows):
    r = StereonetRenderer(Figure())
    r.draw(proj, {it.uid: np.asarray(rows)})
    assert r.errors == []
    return [ln for ln in r.ax.get_lines() if to_hex(ln.get_color()) == HIGHLIGHT
            or (ln.get_marker() == "o" and to_hex(ln.get_markeredgecolor()) == HIGHLIGHT)]


def test_selection_on_great_circles_when_poles_are_hidden():
    proj, it = _planes(poles=True, circles=True)
    (ring,) = _highlights(proj, it, [0, 3])
    assert ring.get_linestyle() == "None" and len(ring.get_xdata()) == 2  # rings at the poles
    proj, it = _planes(poles=False, circles=True)
    (hl,) = _highlights(proj, it, [0, 3])
    assert hl.get_linestyle() == "-" and len(hl.get_xdata()) > 100  # the two great circles
    assert np.isnan(hl.get_xdata()).sum() >= 1  # separate curves


def test_short_legend_texts():
    proj = Project()
    f = proj.add("angelier_1979", build_dataset(read_table(DATA / "normal_faults.txt"),
                                                ImportSpec("faults", [0, 1, 2, 3, 4])))
    for lyr in f.layers:
        lyr.visible = lyr.kind in ("angelier", "fault_planes")
    r = StereonetRenderer(Figure())
    r.draw(proj)
    texts = [t.get_text() for t in r.ax.get_legend().get_texts()]
    assert "angelier_1979 (Angelier plot)" in texts and "angelier_1979 (fault planes)" in texts
    assert not any("((" in t or "))" in t for t in texts)


def test_density_maximum_label_below_left_with_background():
    proj, it = _planes(poles=False, circles=False)
    c = it.layer("contours")
    c.visible = True
    c.style.show_max = True
    it.layer("eigen").visible = True
    r = StereonetRenderer(Figure())
    r.draw(proj)
    (mx,) = [t for t in r.ax.texts if t.get_text().startswith("max ")]
    (v1,) = [t for t in r.ax.texts if t.get_text() == "V1"]
    assert mx.get_ha() == "right" and mx.get_va() == "top" and mx.get_bbox_patch() is not None
    assert v1.get_ha() == "left"


def test_coarse_grid_note_in_legend():
    proj, it = _planes(poles=True, circles=False)
    c = it.layer("contours")
    c.visible = True
    c.style.k_rule, c.style.k, c.style.grid = "fixed", 1000.0, "medium"
    r = StereonetRenderer(Figure())
    r.draw(proj)
    texts = [t.get_text() for t in r.ax.get_legend().get_texts()]
    assert any("coarser than the kernel" in t and '"very high"' in t for t in texts)
    c.style.k = 100.0
    r.draw(proj)
    assert not any("coarser" in t.get_text() for t in r.ax.get_legend().get_texts())


def _tick_count(**view):
    """Azimuth tick segments around the primitive (Ginaldo, a54 feedback)."""
    from matplotlib.collections import LineCollection
    proj, _it = _planes(poles=True, circles=False)
    for k, v in view.items():
        setattr(proj.view, k, v)
    r = StereonetRenderer(Figure())
    r.draw(proj)
    assert r.errors == []
    return sum(len(c.get_segments()) for c in r.ax.collections
               if isinstance(c, LineCollection) and c.get_zorder() == PRIMITIVE_Z + 1)


def test_cardinal_ticks_without_the_ten_degree_ticks():
    assert _tick_count(ticks=True, cardinal_ticks=True) == 36
    assert _tick_count(ticks=True, cardinal_ticks=False) == 36
    assert _tick_count(ticks=False, cardinal_ticks=True) == 4
    assert _tick_count(ticks=False, cardinal_ticks=False) == 0


def test_woodcock_without_the_line_joining_the_axis_maxima():
    from openstereo.plotting.fabric import FabricRenderer
    proj, _it = _planes(poles=True, circles=False)
    fig = Figure()
    FabricRenderer(fig).draw(proj)
    wood = fig.axes[1]
    lim = wood.get_xlim()[1]
    for ln in wood.get_lines():
        x, y = ln.get_xdata(), ln.get_ydata()
        if len(x) == 2:  # only the K = 1 diagonal is drawn across the frame
            assert not (np.allclose(x, [0, lim]) and np.allclose(y, [lim, 0]))
