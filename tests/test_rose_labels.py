"""The rose's radial labels do not run into each other or into the angle
labels, from a small figure (a panel of a composed figure) to a large one."""
import matplotlib
import pytest

matplotlib.use("Agg")

from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from openstereo.core.io import read_table  # noqa: E402
from openstereo.importers import build_dataset, guess_spec  # noqa: E402
from openstereo.plotting.rose import RoseRenderer  # noqa: E402
from openstereo.project import Project  # noqa: E402

from test_core import DATA  # noqa: E402


@pytest.mark.parametrize("inches", [2.4, 3.5, 6.0])
def test_radial_labels_do_not_collide(inches):
    p = Project()
    t = read_table(DATA / "tocher.txt")
    p.add("tocher", build_dataset(t, guess_spec(t)))
    f = Figure(figsize=(inches, inches), dpi=150)
    FigureCanvasAgg(f)
    r = RoseRenderer(f)
    r.draw(p)
    f.canvas.draw()
    ren = f.canvas.get_renderer()
    radial = [x.get_window_extent(ren) for x in r.ax.get_yticklabels() if x.get_text()]
    angles = [x.get_window_extent(ren) for x in r.ax.get_xticklabels() if x.get_text()]
    assert len(radial) >= 1  # a scale is always given
    assert not any(radial[i].overlaps(radial[j]) for i in range(len(radial)) for j in range(i + 1, len(radial)))
    assert not any(a.overlaps(b) for a in radial for b in angles)
