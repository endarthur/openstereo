"""Kinematic-analysis plugin (plugins/kinematics): planar and wedge sliding,
flexural toppling (Goodman & Bray 1976) and the direct-toppling zones of
Hudson & Harrison (1997) as in Rocscience Dips, checked on hand-made lines
and planes."""
import numpy as np
import pytest
from matplotlib.figure import Figure

from openstereo.core.datasets import PlaneSet
from openstereo.core.orientation import line_to_vector, plane_to_pole
from openstereo.core.orientation import vector_to_line
from openstereo.project import Layer, Project
from openstereo_plugins.kinematics import SlopeStyle
from openstereo_plugins.kinematics.analysis import (SlopeParameters, direct_toppling, flexural_toppling,
                                                    kinematic_analysis, toppling_zones)

# slope face dipping south 70 deg: "into the slope" is north (000)
P = SlopeParameters(face_dipdir=180.0, face_dip=70.0, friction=30.0, lateral_limit=20.0)


@pytest.mark.parametrize("trend, plunge, zone", [
    (0, 75, 2),     # into the slope, inside the friction cone (plunge >= 60)
    (10, 61, 2),
    (0, 40, 1),     # between the slope cone (plunge 20) and the friction cone (60)
    (350, 25, 1),
    (0, 19, 0),     # flatter than 90 - slope dip: outside the curved limit
    (25, 40, 0),    # outside the lateral limits, outside the friction cone
    (45, 75, 3),    # outside the lateral limits but near vertical: oblique toppling
    (300, 70, 3),
    (100, 75, 0),   # dips out of the slope (more than 90 deg from 000)
    (180, 75, 0),
    (0, 90, 2),     # vertical
])
def test_line_zones(trend, plunge, zone):
    assert toppling_zones(line_to_vector(trend, plunge), P)[0] == zone
    # lines are axes: the upward end of the same line is in the same zone
    assert toppling_zones(-line_to_vector(trend, plunge), P)[0] == zone


def test_zone_boundaries_and_vertical_face():
    eps = 1e-6
    assert toppling_zones(line_to_vector(20 - eps, 40), P)[0] == 1
    assert toppling_zones(line_to_vector(20 + 1e-3, 40), P)[0] == 0
    assert toppling_zones(line_to_vector(0, 20 + eps), P)[0] == 1
    assert toppling_zones(line_to_vector(0, 60 + eps), P)[0] == 2
    vertical = SlopeParameters(180.0, 90.0, 30.0, 20.0)  # zone 1 reaches the primitive (Dips)
    assert toppling_zones(line_to_vector(0, 1), vertical)[0] == 1
    # friction angle larger than the slope dip: zone 1 is empty, zone 2 ends at the slope cone
    steep_phi = SlopeParameters(180.0, 40.0, 60.0, 20.0)
    assert toppling_zones(line_to_vector(0, 55), steep_phi)[0] == 2
    assert toppling_zones(line_to_vector(0, 45), steep_phi)[0] == 0


def _planes_with_intersection(trend, plunge):
    """Two planes whose intersection is the line trend/plunge."""
    line = line_to_vector(trend, plunge)
    h = np.array([1.0, 0.3, 0.0])
    n1 = np.cross(line, h)
    n2 = np.cross(line, n1)  # also contains the line, at 90 deg to the first plane
    from openstereo.core.orientation import pole_to_plane
    dd, d = pole_to_plane(np.array([n1 / np.linalg.norm(n1), n2 / np.linalg.norm(n2)]))
    return dd, d


def test_intersections_and_base_planes():
    dd, d = _planes_with_intersection(0.0, 75.0)
    res = direct_toppling(dd, d, P, 1000, 0)
    assert len(res.lines) == 1 and res.line_zone[0] == 2
    t = np.degrees(np.arctan2(res.lines[0, 0], res.lines[0, 1])) % 360
    assert abs((t + 180) % 360 - 180) < 1e-6 and abs(np.degrees(np.arcsin(-res.lines[0, 2])) - 75) < 1e-6
    # base planes: dipping out of the slope (180) at 10 deg -> non-sliding (zone 2);
    # at 45 deg -> sliding (zone 1); dipping into the slope -> not counted; vertical -> no
    res = direct_toppling([180, 180, 0, 180, 120], [10, 45, 10, 89, 10], P, 1000, 0)
    assert list(res.pole_zone) == [2, 1, 0, 0, 3]
    c = res.counts()
    assert c[2][2] == 1 and c[1][2] == 1 and c[3][2] == 1 and abs(c[1][3] - 20.0) < 1e-12


def test_pair_sampling_is_seeded():
    rng = np.random.default_rng(3)
    dd, d = rng.uniform(0, 360, 60), rng.uniform(5, 89, 60)
    a = direct_toppling(dd, d, P, 500, 7)
    b = direct_toppling(dd, d, P, 500, 7)
    full = direct_toppling(dd, d, P, 10**6, 7)
    assert a.sampled and not full.sampled and len(full.lines) == 60 * 59 // 2
    assert np.array_equal(a.pairs, b.pairs) and len(a.lines) == 500
    # every tested pair gives the same zone as in the full analysis
    key = {tuple(p): z for p, z in zip(full.pairs, full.line_zone)}
    assert all(key[tuple(p)] == z for p, z in zip(a.pairs, a.line_zone))


def test_layer_draw_report_and_project(tmp_path):
    rng = np.random.default_rng(11)
    p = Project()
    item = p.add("joints", PlaneSet(rng.uniform(0, 360, 40), rng.uniform(5, 89, 40)))
    st = SlopeStyle(face_dipdir=180, face_dip=70, friction=30, lateral_limit=20)
    item.layers.append(Layer("slope", st, True))
    from openstereo.plotting.stereonet import StereonetRenderer
    r = StereonetRenderer(Figure())
    r.draw(p)
    assert r.errors == []
    labels = [t.get_text() for t in r.ax.get_legend().get_texts()]
    assert any(": slope 180/70" in t for t in labels) and any("base planes zone 1" in t for t in labels)
    for what in ("planar sliding", "wedge sliding", "flexural toppling", "direct toppling, intersections zone 2"):
        assert any(what in t for t in labels), what
    from openstereo.report import item_report
    html = item_report(item)
    assert "Direct toppling (Hudson &amp; Harrison 1997)" in html and "primary zone (1 + 2)" in html
    assert "Flexural toppling (Goodman &amp; Bray 1976)" in html and "Planar sliding" in html
    path = tmp_path / "t.osproj"
    p.save(path)
    lyr = Project.load(path).items[0].layer("slope")
    assert lyr is not None and lyr.style.face_dip == 70
    # poles drawn are those of the planes (sanity of the vectors used)
    assert np.allclose(item.data.vectors, plane_to_pole(item.data.dipdir, item.data.dip))


def test_kinematic_planar():
    p = SlopeParameters(face_dipdir=90, face_dip=60, friction=30, lateral_limit=20)
    dd = np.array([90.0, 90.0, 90.0, 150.0, 270.0, 270.0])
    d = np.array([45.0, 20.0, 70.0, 45.0, 80.0, 40.0])
    r = kinematic_analysis(dd, d, p, max_pairs=1000, rng=np.random.default_rng(0))
    assert r.planar.tolist() == [True, False, False, False, False, False]


def test_kinematic_wedge():
    p = SlopeParameters(face_dipdir=180, face_dip=70, friction=30, lateral_limit=20)
    # symmetric wedge plunging 45 towards 180
    r = kinematic_analysis(np.array([135.0, 225.0]), np.array([55.0, 55.0]), p, 10, np.random.default_rng(0))
    assert len(r.wedge_pairs) == 1
    t, pl = vector_to_line(r.wedge_lines[0])
    assert np.isclose(t, 180.0) and 30 < pl < 70


def test_flexural_toppling():
    # same planes and result as the flexural test of the base program before the plugin
    p = SlopeParameters(face_dipdir=90, face_dip=60, friction=30, lateral_limit=20)
    dd = np.array([90.0, 90.0, 90.0, 150.0, 270.0, 270.0])
    d = np.array([45.0, 20.0, 70.0, 45.0, 80.0, 40.0])
    # toppling needs dip > 90 - 60 + 30 = 60 into the slope (dip direction 270 +/- 20)
    assert flexural_toppling(dd, d, p).tolist() == [False, False, False, False, True, False]
    assert flexural_toppling([290.0, 291.0], [61.0, 61.0], p).tolist() == [True, False]
    assert flexural_toppling([270.0], [60.0], p).tolist() == [False]  # strict inequality at the slip limit


def test_menu_context_and_old_projects(tmp_path):
    import json
    from openstereo import registry as R
    assert [a.text for a in R.MENU_ACTIONS if a.plugin == "kinematics"] == ["Kinematic analysis (slope stability)…"]
    p = Project()
    item = p.add("x", PlaneSet([10, 20], [30, 40]))
    assert "Add kinematic analysis (slope)…" in [a.text for a in R.context_actions(item, None)]
    # a project saved by the base program (before the plugin): same layer kind and style, all tests now on
    old = {"kind": "slope", "visible": True, "style_type": "SlopeStyle",
           "style": {"face_dipdir": 120.0, "face_dip": 65.0, "friction": 32.0, "lateral_limit": 25.0,
                     "max_pairs": 1000, "seed": 3, "show_planar": True, "show_wedge": False,
                     "show_toppling": False, "toppling_color": "#00ff00", "size": 6.0}}
    d = p.to_dict()
    d["items"][0]["layers"].append(old)
    path = tmp_path / "old.osproj"
    path.write_text(json.dumps(d))
    lyr = Project.load(path).items[0].layer("slope")
    st = lyr.style
    assert (st.face_dipdir, st.friction, st.show_wedge, st.show_toppling, st.toppling_color) == \
        (120.0, 32.0, False, False, "#00ff00")
    assert st.show_direct  # new test, on by default


def test_planar_criteria_daylight_and_face_dip():
    # S33 (A. Endlein, a36): the planar test used the face dip while the net
    # shows the daylight envelope. Default now as Dips (envelope); Wyllie &
    # Mah's face-dip test is an option.
    dd = np.array([90.0, 110.0, 110.0, 70.0])
    d = np.array([45.0, 59.0, 58.0, 59.0])
    # face 090/60, L = 20: apparent dip at 20 deg off the face is atan(tan 60 cos 20) = 58.43
    day = SlopeParameters(90.0, 60.0, 30.0, 20.0)
    wm = SlopeParameters(90.0, 60.0, 30.0, 20.0, "face_dip")
    rng = np.random.default_rng(0)
    assert kinematic_analysis(dd, d, day, 10, rng).planar.tolist() == [True, False, True, False]
    assert kinematic_analysis(dd, d, wm, 10, rng).planar.tolist() == [True, True, True, True]
    with pytest.raises(ValueError, match="planar-sliding criterion"):
        SlopeParameters(90.0, 60.0, 30.0, 20.0, "other")
    # the daylight test is the envelope drawn: a pole on the envelope is a plane
    # whose dip vector lies on the face
    for rel in (-19.0, -5.0, 0.0, 12.0, 19.0):
        app = np.degrees(np.arctan(np.tan(np.radians(60.0)) * np.cos(np.radians(rel))))
        dip_vec = line_to_vector(90.0 + rel, app)
        assert abs(float(np.dot(dip_vec, plane_to_pole(90.0, 60.0)))) < 1e-9
        r = kinematic_analysis(np.array([90.0 + rel] * 2), np.array([app - 0.01, app + 0.01]), day, 10, rng)
        assert r.planar.tolist() == [True, False]
    # both draw without errors; style default is Dips, old projects get it too
    assert SlopeStyle().planar_criterion == "daylight"
    from openstereo.plotting.stereonet import StereonetRenderer
    for crit in ("daylight", "face_dip"):
        p = Project()
        item = p.add("x", PlaneSet(dd, d))
        item.layers.append(Layer("slope", SlopeStyle(face_dipdir=90.0, face_dip=60.0, planar_criterion=crit)))
        r = StereonetRenderer(Figure())
        r.draw(p)
        assert r.errors == []
        labels = [h.get_label() for h in r.ax.get_lines()]
        n = 2 if crit == "daylight" else 4
        assert any(lab.startswith(f"   planar sliding: {n}/4") for lab in labels), labels


# ---------------------------------------------------------------- overhanging faces (dip > 90)
def test_daylights_matches_apparent_dip_for_ordinary_faces():
    from openstereo_plugins.kinematics.analysis import daylights
    p = SlopeParameters(90.0, 60.0, 30.0, 20.0)
    for rel in (0.0, 30.0, 60.0, 89.0, 100.0, 180.0):
        app = np.degrees(np.arctan(np.tan(np.radians(60.0)) * np.cos(np.radians(rel))))
        if rel < 90.0:
            assert daylights(90.0 + rel, app - 0.01, p) and not daylights(90.0 + rel, app + 0.01, p)
        else:
            assert not daylights(90.0 + rel, 5.0, p)


def test_overhanging_face_daylight_geometry():
    from openstereo_plugins.kinematics.analysis import daylights, equivalent_face
    # face dipping 120 deg towards east = overhang; the free side is east and down
    p = SlopeParameters(90.0, 120.0, 30.0, 20.0)
    assert equivalent_face(p) == (270.0, 60.0)
    # every line within 90 deg of east daylights, even a near-vertical one
    for plunge in (1.0, 45.0, 89.0):
        assert daylights(90.0, plunge, p) and daylights(150.0, plunge, p)
    # lines pointing west daylight only if steeper than atan(|tan 120| cos(rel)); rel = 180 -> 60 deg
    assert daylights(270.0, 61.0, p) and not daylights(270.0, 59.0, p)
    # rel = 120: tan(p) > 1.732 * 0.5 -> 40.9 deg
    assert daylights(210.0, 41.5, p) and not daylights(210.0, 40.3, p)
    # a vertical face is the limit: 90 +- 0 behaves as the ordinary rule
    assert not daylights(270.0, 10.0, SlopeParameters(90.0, 90.0, 30.0, 20.0))


def test_overhanging_planar_and_wedge():
    p = SlopeParameters(90.0, 120.0, 30.0, 20.0)
    rng = np.random.default_rng(0)
    # planes dipping towards the face within the lateral limits slide when steeper than phi, whatever the dip
    r = kinematic_analysis(np.array([90.0, 100.0, 120.0, 90.0, 270.0]),
                           np.array([35.0, 85.0, 50.0, 25.0, 70.0]), p, 10, rng)
    assert r.planar.tolist() == [True, True, False, False, False]
    # an ordinary 60 deg face rejects the 85 deg plane (it does not daylight); the overhang accepts it
    q = SlopeParameters(90.0, 60.0, 30.0, 20.0)
    assert not kinematic_analysis(np.array([90.0]), np.array([85.0]), q, 10, rng).planar[0]
    # wedge: a steep line (60/70) trending 150 -> within 90 of the face, daylights on the overhang only
    dd, d = _planes_with_intersection(150.0, 70.0)
    assert len(kinematic_analysis(dd, d, p, 10, rng).wedge_pairs) == 1
    assert len(kinematic_analysis(dd, d, q, 10, rng).wedge_pairs) == 0


def test_overhanging_validation_and_drawing():
    with pytest.raises(ValueError):
        SlopeParameters(90.0, 180.0, 30.0, 20.0)
    SlopeParameters(90.0, 179.0, 30.0, 20.0)
    from openstereo.plotting.stereonet import StereonetRenderer
    pts = PlaneSet(np.array([90.0, 100.0, 270.0, 0.0]), np.array([40.0, 80.0, 65.0, 50.0]))
    for dip in (95.0, 120.0, 150.0):
        for crit in ("daylight", "face_dip"):
            proj = Project()
            item = proj.add("p", pts, {})
            item.layers.append(Layer("slope", SlopeStyle(face_dipdir=90.0, face_dip=dip, planar_criterion=crit)))
            r = StereonetRenderer(Figure())
            r.draw(proj)
            assert r.errors == []
