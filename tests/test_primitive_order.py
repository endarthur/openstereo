"""The primitive circle is drawn above the density fills (clipped to it) and
below the data, so a pole on the rim (a vertical plane, a horizontal line)
is drawn whole instead of crossed by the circle."""
import matplotlib
import numpy as np

matplotlib.use("Agg")

from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from openstereo.core.datasets import PlaneSet  # noqa: E402
from openstereo.plotting.stereonet import GRID_Z, PRIMITIVE_Z, StereonetRenderer  # noqa: E402
from openstereo.project import Project  # noqa: E402
from openstereo.registry import LAYER_TYPES  # noqa: E402


def test_order_of_the_primitive():
    assert GRID_Z < PRIMITIVE_Z
    density = [t.zbase for k, t in LAYER_TYPES.items() if t.target == "stereonet" and t.zbase < 200]
    data = [t.zbase for t in LAYER_TYPES.values() if t.target == "stereonet" and t.zbase >= 200]
    assert density and data
    assert all(z + 50 < PRIMITIVE_Z for z in density)  # a density layer and its few sub-layers stay below
    assert all(PRIMITIVE_Z + 1 < z for z in data)  # every curve, point and statistic is above (ticks too)


def test_a_pole_on_the_rim_is_not_crossed():
    p = Project()
    it = p.add("vertical", PlaneSet(np.array([90.0]), np.array([90.0])))  # its pole: the west point of the rim
    f = Figure(figsize=(4, 4), dpi=200)
    FigureCanvasAgg(f)
    r = StereonetRenderer(f)
    r.draw(p)
    poles = next(lyr for lyr in it.layers if lyr.kind == "poles")
    colour = np.array(to_rgb(poles.style.color))
    for a in r.ax.lines:
        if a.get_marker() not in (None, "None", "", " "):
            a.set_markersize(14)
    f.canvas.draw()
    img = np.asarray(f.canvas.buffer_rgba())[..., :3] / 255.0
    x, y = r.ax.transData.transform((-1.0, 0.0))
    px = img[int(round(f.bbox.height - y)), int(round(x))]  # where the circle crosses the pole
    assert np.abs(px - colour).max() < 0.08, f"the circle is drawn over the pole: {px} vs {colour}"
