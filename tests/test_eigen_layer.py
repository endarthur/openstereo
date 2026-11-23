"""Eigenvector layer: point and plane for each of V1, V2, V3 (request of the
a36 test report, A. Endlein)."""
import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from openstereo.core.io import read_table  # noqa: E402
from openstereo.importers import ImportSpec, build_dataset  # noqa: E402
from openstereo.plotting.stereonet import StereonetRenderer  # noqa: E402
from openstereo.project import EigenStyle, Layer, Project  # noqa: E402
from openstereo.report import item_report  # noqa: E402
from test_core import DATA  # noqa: E402


def _project(**style):
    proj = Project()
    it = proj.add("tocher", build_dataset(read_table(DATA / "tocher.txt"), ImportSpec("planes_dd", [0, 1])))
    for lyr in it.layers:
        lyr.visible = lyr.kind == "eigen"
    for k, v in style.items():
        setattr(it.layer("eigen").style, k, v)
    return proj, it


def _labels(proj):
    r = StereonetRenderer(Figure())
    r.draw(proj)
    assert r.errors == []
    return [h.get_label() for h in r.ax.get_lines() if h.get_label().startswith("tocher")]


def test_points_and_planes_per_eigenvector():
    proj, it = _project()
    labels = _labels(proj)
    assert [lab.split()[1] for lab in labels] == ["V1", "V2", "V3"]  # default: three points, no planes
    proj, it = _project(pole_v2=False, plane_v1=True, plane_v3=True)
    labels = _labels(proj)
    assert sum(" V2 " in lab for lab in labels) == 0
    planes = [lab for lab in labels if "plane ⊥" in lab]
    assert len(planes) == 2 and "V1" in planes[0] and "best-fit girdle" in planes[1]
    # the plane normal to V3 is the classic best-fit girdle: dip direction = V3 trend + 180
    t, p = it.data.eigen.attitudes[2]
    assert f"{(t + 180) % 360:05.1f}/{90 - p:04.1f}" in planes[1]


def test_old_girdle_option_maps_to_plane_v3():
    d = Layer("eigen", EigenStyle()).to_dict()
    d["style"].pop("plane_v3")
    d["style"].update(girdle=True, girdle_color="#000000")
    lyr = Layer.from_dict(d)
    assert lyr.style.plane_v3 is True and lyr.style.shown("plane") == [2]


def test_report_lists_the_three_planes():
    proj, it = _project()
    html = item_report(it)
    assert all(f"Plane ⊥ V{i}" in html for i in (1, 2, 3))
