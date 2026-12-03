"""The paleostress tab's figures lay themselves out from the size of their
parts: no text runs into another part's text and nothing falls outside the
figure, in a wide panel, a squarer one and a short frame of a composed
figure."""
import matplotlib
import pytest

matplotlib.use("Agg")

from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.text import Text  # noqa: E402

from openstereo.core.io import read_table  # noqa: E402
from openstereo.importers import build_dataset, guess_spec  # noqa: E402
from openstereo.plotting.paleostress_plot import PaleostressRenderer, paleostress_targets  # noqa: E402
from openstereo.project import Project  # noqa: E402

from test_core import DATA  # noqa: E402

SIZES = [(11.0, 7.0), (8.0, 7.0), (7.1, 3.9)]  # inches: a wide panel, a squarer one, a 180 x 100 mm frame


def _undrawn_ticklabels(fig):
    """Tick labels of ticks outside the view: kept by matplotlib, never drawn."""
    out = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            eps = (hi - lo) * 1e-6
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not lo - eps <= tick.get_loc() <= hi + eps:
                    out.update({id(tick.label1), id(tick.label2)})
    return out


def _texts(fig):
    """(owner, text) for every drawn piece of text; the owner is the axes
    (with its colour bar) or the figure for figure-level text."""
    out = []
    hidden = _undrawn_ticklabels(fig)
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip() or id(t) in hidden:
            continue
        ax = t.axes
        owner = getattr(ax, "_os_owner", None) or ax or fig  # a colour bar belongs to its axes
        out.append((owner, t))
    return out


def _check(fig):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    items = [(o, t, t.get_window_extent(r)) for o, t in _texts(fig)]
    W, H = fig.bbox.width, fig.bbox.height
    outside = [t.get_text() for _o, t, b in items if b.x0 < -1 or b.y0 < -1 or b.x1 > W + 1 or b.y1 > H + 1]
    clashes = [(a.get_text(), b.get_text()) for i, (oa, a, ba) in enumerate(items) for (ob, b, bb) in items[i + 1:]
               if oa is not ob and ba.overlaps(bb)]
    return outside, clashes


@pytest.fixture(scope="module")
def faults_project():
    p = Project()
    t = read_table(DATA / "angelier_1979.txt")
    it = p.add("angelier_1979", build_dataset(t, guess_spec(t)))
    for lyr in it.layers:
        if lyr.kind in ("paleostress", "dihedra"):
            lyr.visible = True
    return p


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("kind", ["paleostress", "dihedra"])
def test_no_clashes(faults_project, size, kind):
    targets = [t for t in paleostress_targets(faults_project) if t[1].kind == kind]
    if not targets:
        pytest.skip(f"no {kind} layer")
    fig = Figure(figsize=size, dpi=100)
    FigureCanvasAgg(fig)
    PaleostressRenderer(fig).draw(faults_project, targets[0])
    outside, clashes = _check(fig)
    assert not outside, f"outside the figure: {outside}"
    assert not clashes, f"text running into other text: {clashes[:6]}"
