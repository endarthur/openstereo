"""Validation of the core against analytical cases and the 2010 code."""
from pathlib import Path

import numpy as np
import pytest

from openstereo.core import density as dens
from openstereo.core.circular import circular_stats, rose_histogram
from openstereo.core.datasets import FaultSet, LineSet, PlaneSet
from openstereo.core.faults import parse_sense, right_dihedra, shear_direction, slip_vectors
from openstereo.core.geometry import lower_great_circles, project_polylines, small_circle_points
from openstereo.core.io import read_table
from openstereo.core.orientation import (
    angle_between_axes,
    line_to_vector,
    normalize,
    plane_to_pole,
    pole_to_plane,
    to_lower_hemisphere,
    vector_to_line,
)
from openstereo.core.projection import View
from openstereo.core.stats import eigen_stats, fisher_stats

DATA = Path(__file__).resolve().parents[1] / "sample_data"


# --------------------------------------------------------------- orientation
def test_line_vector_roundtrip():
    rng = np.random.default_rng(1)
    t = rng.uniform(0, 360, 500)
    p = rng.uniform(0.001, 89.999, 500)
    t2, p2 = vector_to_line(line_to_vector(t, p))
    assert np.allclose(p, p2)
    assert np.allclose(np.cos(np.radians(t - t2)), 1.0)


def test_pole_of_plane():
    # plane dipping 30 to the east: pole plunges 60 to the west
    t, p = vector_to_line(plane_to_pole(90.0, 30.0))
    assert np.isclose(t, 270.0) and np.isclose(p, 60.0)
    dd, d = pole_to_plane(plane_to_pole([10.0, 200.0], [45.0, 80.0]))
    assert np.allclose(dd, [10.0, 200.0]) and np.allclose(d, [45.0, 80.0])


def test_invalid_dip_raises():
    with pytest.raises(ValueError):
        PlaneSet([10, 20], [30, 95])


# --------------------------------------------------------------- projection
@pytest.mark.parametrize("proj", ["equal-area", "equal-angle"])
def test_projection_known_radii(proj):
    v = View(projection=proj)
    # vertical line at centre, horizontal line on primitive
    X, Y = v.project_axes(line_to_vector([0.0, 90.0], [90.0, 0.0]))
    assert np.allclose([X[0], Y[0]], 0.0, atol=1e-12)
    assert np.allclose([X[1], Y[1]], [1.0, 0.0])
    # plunge 30 -> angle from nadir 60
    X, Y = v.project_axes(line_to_vector(0.0, 30.0))
    r = np.hypot(X, Y)
    expected = np.sqrt(2) * np.sin(np.radians(30)) if proj == "equal-area" else np.tan(np.radians(30))
    assert np.isclose(r, expected) and np.isclose(X, 0.0)


@pytest.mark.parametrize("proj", ["equal-area", "equal-angle"])
def test_projection_inverse(proj):
    rng = np.random.default_rng(2)
    v = line_to_vector(rng.uniform(0, 360, 200), rng.uniform(0, 90, 200))
    view = View(projection=proj).centered_on(123.0, 34.0)
    X, Y = view.project_axes(v)
    back = view.unproject(X, Y)
    assert np.allclose(angle_between_axes(v, back), 0.0, atol=1e-6)


def test_angle_between_axes_small_and_near_90():
    # arccos of a cosine near 1 is only good to ~1e-6 deg (this made the projection round trip flaky on
    # some platforms); the atan2 form is accurate at both ends and ignores the sign of the axes
    for ang in (1e-9, 1e-7, 1e-3, 45.0, 89.999, 90.0):
        t = np.radians(ang)
        a, b = np.array([1.0, 0.0, 0.0]), np.array([np.cos(t), np.sin(t), 0.0])
        for bb in (b, -b):
            assert angle_between_axes(a, bb) == pytest.approx(ang, rel=1e-9, abs=1e-12)
    assert angle_between_axes(np.eye(3)[0], np.eye(3)[0]) == 0.0
    assert angle_between_axes(np.eye(3)[0], -np.eye(3)[0]) == 0.0


@pytest.mark.parametrize("hemisphere", ["lower", "upper"])
def test_cardinal_labels_stay_put_under_small_rotation(hemisphere):
    # S7 (A. Endlein, a36): in the upper hemisphere the labels flipped
    # through the centre after any rotation.
    from openstereo.core.geometry import cardinal_points
    from openstereo.core.projection import rotation_matrix
    expected = {"N": (0.0, 1.0), "E": (1.0, 0.0), "S": (0.0, -1.0), "W": (-1.0, 0.0)}
    for axis in ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]):
        R = rotation_matrix(np.array(axis), np.radians(0.1))
        pts = cardinal_points(View(hemisphere=hemisphere, rotation=R))
        for name, xy in expected.items():
            if pts[name] is None:  # tilted just below the primitive
                continue
            assert np.allclose(pts[name], xy, atol=5e-3), (axis, name, pts[name])
        assert sum(p is not None for p in pts.values()) >= 2
    # unrotated: all four at their azimuths
    pts = cardinal_points(View(hemisphere=hemisphere))
    for name, xy in expected.items():
        assert np.allclose(pts[name], xy, atol=1e-9)


def test_upper_hemisphere_is_antipode():
    lower, upper = View(), View(hemisphere="upper")
    v = line_to_vector(30.0, 40.0)
    assert np.allclose(np.array(upper.project_axes(v)), -np.array(lower.project_axes(v)))


def test_rotation_centres_line():
    view = View().centered_on(250.0, 20.0)
    X, Y = view.project_axes(line_to_vector(250.0, 20.0))
    assert np.allclose([X, Y], 0.0, atol=1e-12)
    assert np.allclose(view.center_attitude(), (250.0, 20.0))


def test_great_circle_on_plane_and_ends_on_primitive():
    view = View(projection="equal-area")
    X, Y = lower_great_circles(plane_to_pole([40.0], [60.0]), view)
    X, Y = X[:-1], Y[:-1]
    assert np.isclose(np.hypot(X[0], Y[0]), 1.0) and np.isclose(np.hypot(X[-1], Y[-1]), 1.0)
    pts = view.unproject(X, Y)
    pole = plane_to_pole(40.0, 60.0)
    assert np.allclose(pts @ pole, 0.0, atol=1e-9)


def test_small_circle_angle():
    axis = line_to_vector(100.0, 50.0)
    pts = small_circle_points(axis, 25.0)[0]
    assert np.allclose(angle_between_axes(pts, axis), 25.0)
    X, Y = project_polylines(small_circle_points(line_to_vector(0.0, 5.0), 20.0), View())
    ok = ~np.isnan(X)
    assert np.all(np.hypot(X[ok], Y[ok]) <= 1.0 + 1e-9)


# --------------------------------------------------------------- statistics
def _original_eigen_plane(azim, dip):
    """Port of OpenStereo 0.1.2 EigenStat.CalcEigenPlane (Python 2 -> 3)."""
    phi, th = np.radians(azim), np.radians(dip)
    l, m, n = np.sin(th) * np.sin(phi), np.sin(th) * np.cos(phi), np.cos(th)
    T = np.array([[np.sum(a * b) for b in (l, m, n)] for a in (l, m, n)])
    vals, vecs = np.linalg.eig(T)
    o = np.argsort(vals)[::-1]
    S = vals[o] / len(azim)
    K = np.log(S[0] / S[1]) / np.log(S[1] / S[2])
    C = np.log(S[0] / S[2])
    T1, T2, T3 = l.sum(), m.sum(), n.sum()
    Vect = np.sqrt(T1 * T1 + T2 * T2 + T3 * T3)
    N = len(azim) - Vect
    a = np.power(1.0 / 0.05, 1.0 / (len(azim) - 1.0))
    confC = 1.0 - N * (a - 1.0) / Vect
    cone = np.degrees(np.arctan2(np.sqrt(1 - confC * confC), confC + 1e-11))
    return S, vecs[:, o].T, K, C, Vect, cone, (len(azim) - 1) / N


def test_eigen_matches_openstereo_0_1():
    tab = read_table(DATA / "tocher.txt")
    dd, d = tab.float_column(0), tab.float_column(1)
    S, vecs, K, C, Vect, cone, kappa = _original_eigen_plane(dd, d)
    ps = PlaneSet(dd, d)
    e = ps.eigen
    assert np.allclose(e.eigenvalues, S, rtol=1e-10)
    assert np.isclose(e.K, K) and np.isclose(e.C, C)
    assert np.allclose(np.abs(np.sum(e.eigenvectors * vecs, axis=1)), 1.0)
    assert np.isclose(e.eigenvalues.sum(), 1.0)
    # The Tocher poles straddle the primitive. The 2010 code summed upward
    # normals without reorienting them, so opposite ends of the same axis
    # partly cancelled and the resultant was underestimated. Now the axes are
    # oriented to S1 first, which gives a larger (correct) resultant.
    f = ps.fisher(0.95)
    assert f.resultant > Vect
    # For gently dipping planes (all normals already in one hemisphere)
    # both formulations must agree exactly.
    rng = np.random.default_rng(10)
    dd2, d2 = rng.normal(140, 15, 80) % 360, np.clip(rng.normal(25, 8, 80), 1, 60)
    _, _, _, _, Vect2, cone2, kappa2 = _original_eigen_plane(dd2, d2)
    f2 = PlaneSet(dd2, d2).fisher(0.95)
    assert np.isclose(f2.resultant, Vect2)
    assert np.isclose(f2.alpha, cone2, atol=1e-6)
    assert np.isclose(f2.kappa, kappa2)


def test_eigen_limiting_cases():
    # perfect cluster -> S1 = 1, P = 1
    e = eigen_stats(line_to_vector([10, 10, 10, 10], [40, 40, 40, 40]))
    assert np.isclose(e.eigenvalues[0], 1.0) and np.isclose(e.P, 1.0)
    # perfect girdle in the vertical E-W plane -> S1 = S2 = 0.5, G = 1, S3 axis = N-S
    ang = np.radians(np.arange(0, 180, 1.0))
    v = np.stack((np.cos(ang), np.zeros_like(ang), -np.sin(ang)), axis=1)
    e = eigen_stats(v)
    assert np.allclose(e.eigenvalues, [0.5, 0.5, 0.0], atol=1e-12)
    assert np.isclose(e.G, 1.0)
    t, p = e.attitudes[2]
    assert np.isclose(p, 0.0, atol=1e-6) and np.isclose(np.cos(np.radians(2 * t)), 1.0)
    # uniform -> R ~ 1
    rng = np.random.default_rng(3)
    u = rng.normal(size=(200_000, 3))
    e = eigen_stats(u / np.linalg.norm(u, axis=1, keepdims=True))
    assert abs(e.R - 1.0) < 0.01


def test_fisher_kappa_recovers_true_value():
    # sample a Fisher distribution around the vertical with kappa = 50
    rng = np.random.default_rng(4)
    kappa, n = 50.0, 20_000
    w = 1 + np.log(np.exp(-2 * kappa) + (1 - np.exp(-2 * kappa)) * rng.uniform(size=n)) / kappa
    phi = rng.uniform(0, 2 * np.pi, n)
    r = np.sqrt(1 - w * w)
    v = np.stack((r * np.cos(phi), r * np.sin(phi), -w), axis=1)
    f = fisher_stats(v, 0.95)
    assert abs(f.kappa - kappa) / kappa < 0.03
    assert f.mean[2] < -0.999


# --------------------------------------------------------------- density
@pytest.mark.parametrize(
    "method,kw",
    [("fisher", {"k": 100}), ("cosine", {"exponent": 20}), ("cone_area", {"area_percent": 1.0}),
     ("cone_angle", {"angle_deg": 10.0})],
)
def test_density_uniform_is_one_mud(method, kw):
    rng = np.random.default_rng(5)
    u = rng.normal(size=(100_000, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    r = dens.density(u, method, 500, **kw)
    assert r.units == "MUD"
    assert abs(r.values.mean() - 1.0) < 0.02


def test_kamb_uniform_is_sigma():
    rng = np.random.default_rng(6)
    u = rng.normal(size=(20_000, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    r = dens.density(u, "kamb", 400, sigma=3.0)
    assert abs(r.values.mean() - 3.0) < 0.1


def test_density_max_at_cluster_and_one_percent_cone():
    assert np.isclose(dens.counting_cone_from_area(0.01), 8.1096, atol=1e-3)
    ls = LineSet(np.full(50, 120.0), np.full(50, 35.0))
    r = ls.density("cone_area", 2000, area_percent=1.0)
    best, n_top = r.max_direction
    assert n_top > 1  # counting cone -> plateau of nodes
    assert angle_between_axes(best, line_to_vector(120.0, 35.0)) < 1.0
    # all points in one cone of 1 % area -> 100 % per 1 % area
    assert np.isclose(r.maximum, 100.0)


# --------------------------------------------------------------- faults
def test_sense_codes():
    assert parse_sense("N") == "normal" and parse_sense(2) == "normal" and parse_sense("-") == "normal"
    assert parse_sense("i") == "reverse" and parse_sense("+") == "reverse"
    assert parse_sense("D") == "dextral" and parse_sense("4") == "sinistral"
    assert parse_sense("u") == "unknown"
    with pytest.raises(ValueError):
        parse_sense("x")


def test_slip_vectors_conventions():
    # plane dipping 45 E with down-dip slickenline
    n, s, known, mis = slip_vectors([90], [45], [90], [45], ["N"])
    assert s[0, 2] < 0 and np.isclose(mis[0], 0.0)
    n, s, *_ = slip_vectors([90], [45], [90], [45], ["I"])
    assert s[0, 2] > 0
    # vertical N-S fault dipping E, horizontal slip: dextral -> east block moves S
    n, s, *_ = slip_vectors([90], [90], [0], [0], ["D"])
    assert np.allclose(s[0], [0, -1, 0], atol=1e-12)
    n, s, *_ = slip_vectors([90], [90], [180], [0], ["S"])
    assert np.allclose(s[0], [0, 1, 0], atol=1e-12)


def _synthetic_faults(stress, n_faults, rng):
    dd = rng.uniform(0, 360, n_faults)
    d = rng.uniform(20, 85, n_faults)
    n = -plane_to_pole(dd, d)
    s = shear_direction(stress, n)
    t, p = vector_to_line(s)
    sense = np.where(s[:, 2] < 0, "N", "I")
    return dd, d, t, p, sense, n, s


def test_michael_recovers_known_stress():
    rng = np.random.default_rng(7)
    # tension positive: sigma1 vertical (most compressive), sigma3 E-W, phi = 0.3
    s1, s3 = -1.0, 0.0
    s2 = s3 + 0.3 * (s1 - s3)
    stress = np.diag([s3, s2, s1])  # x=E, y=N, z=Up
    dd, d, t, p, sense, n, s = _synthetic_faults(stress, 60, rng)
    fs = FaultSet(dd, d, t, p, sense)
    inv = fs.paleostress("michael")
    # Michael's method assumes equal |tau| on every fault, which synthetic
    # data from a single tensor do not satisfy exactly -> small bias.
    assert abs(inv.phi - 0.3) < 0.02
    assert angle_between_axes(inv.axes[0], [0, 0, -1]) < 5.0
    assert angle_between_axes(inv.axes[2], [1, 0, 0]) < 5.0
    assert np.mean(inv.ang) < 2.0


def test_right_dihedra_normal_faults():
    tab = read_table(DATA / "normal_faults.txt")
    fs = FaultSet(tab.float_column(0), tab.float_column(1), tab.float_column(2), tab.float_column(3),
                  tab.str_column(4))
    from openstereo.core.density import DensityResult
    r = fs.dihedra("angelier_mechler", 2000)
    # compressional maximum should be steep for a normal-fault population
    best, n_top = DensityResult(r.nodes, r.values, r.values, "%", "", ()).max_direction
    _, plunge = vector_to_line(best)
    assert plunge > 60
    assert 0.0 <= r.values.min() and r.values.max() <= 100.0
    _, pl1 = vector_to_line(fs.paleostress("michael").axes[0])
    assert pl1 > 60


def test_right_dihedra_single_fault_quadrants():
    n = -plane_to_pole([90.0], [45.0])
    s = line_to_vector([90.0], [45.0])
    nodes = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    vals = right_dihedra(n, s, nodes)
    assert vals[0] == 100.0 and vals[1] == 0.0  # P vertical, T horizontal E-W


# --------------------------------------------------------------- circular & io
def test_circular_axial_mean():
    s = circular_stats([10, 190, 350, 170], axial=True)
    assert np.isclose(s.mean, 0.0) or np.isclose(s.mean, 180.0)
    s = circular_stats([80, 100], axial=False)
    assert np.isclose(s.mean, 90.0)
    edges, counts = rose_histogram([5, 15, 25], 10, 0, axial=True)
    assert counts.sum() == 6 and counts[0] == 1 and counts[18] == 1


def test_read_sample_files():
    t = read_table(DATA / "normal_faults.txt")
    assert t.n_columns == 5 and t.header is None
    t = read_table(DATA / "lineaments.txt")
    assert t.n_columns == 1
    t = read_table(DATA / "rand_50k.txt")
    assert len(t.rows) == 50_000


def test_michael_linear_system_is_exact_with_true_tractions():
    """With the true shear tractions (not unit vectors) as data, the
    least-squares system must return the deviatoric tensor exactly."""
    from openstereo.core import paleostress as P
    rng = np.random.default_rng(7)
    stress = np.diag([0.0, -0.3, -1.0])
    n = -plane_to_pole(rng.uniform(0, 360, 60), rng.uniform(20, 85, 60))
    t = n @ stress.T
    tau = t - np.sum(t * n, axis=1, keepdims=True) * n
    # _michael normalises nothing: feeding |tau|-scaled slip gives the tensor back
    T = P._michael(n, tau)
    dev = stress - np.trace(stress) / 3 * np.eye(3)
    assert np.allclose(T, dev)


# --------------------------------------------------------------- transforms
def test_rotation_roundtrip_and_untilt():
    from openstereo.core.transforms import rotate_dataset
    ps = PlaneSet([90.0, 120.0], [30.0, 50.0])
    back = rotate_dataset(rotate_dataset(ps, 10, 20, 35), 10, 20, -35)
    assert np.allclose(angle_between_axes(back.vectors, ps.vectors), 0, atol=1e-9)
    flat = [rotate_dataset(PlaneSet([90.0], [30.0]), 0, 0, a).dip[0] for a in (30, -30)]
    assert np.isclose(min(flat), 0.0, atol=1e-9)


def test_fault_rotation_preserves_slip_vectors():
    from openstereo.core.transforms import rotate_dataset
    tab = read_table(DATA / "normal_faults.txt")
    fs = FaultSet(tab.float_column(0), tab.float_column(1), tab.float_column(2), tab.float_column(3),
                  tab.str_column(4))
    from openstereo.core.projection import rotation_matrix
    axis, ang = (40.0, 10.0), 70.0
    R = rotation_matrix(line_to_vector(*axis), np.radians(ang))
    rot = rotate_dataset(fs, *axis, ang)
    n0, s0, *_ = fs.kinematics
    n1, s1, *_ = rot.kinematics
    # hanging-wall slip vectors rotate rigidly (projected slip is used)
    s0r = s0 @ R.T
    flip = np.where((n0 @ R.T)[:, 2] < 0, -1.0, 1.0)  # plane overturned -> hanging wall swaps
    assert np.allclose(s1, s0r * flip[:, None], atol=1e-6)
    # stress axes rotate with the data
    a0 = fs.paleostress("michael").axes @ R.T
    assert np.all(angle_between_axes(a0, rot.paleostress("michael").axes) < 1e-4)


# --------------------------------------------------------------- intersections
def test_intersections_known_cases():
    from openstereo.core.transforms import intersections
    kw = dict(min_angle=5.0, max_pairs=1000)
    # two limbs dipping E and W at 30 deg meet along a horizontal N-S line
    r = intersections(PlaneSet([90.0], [30.0]), PlaneSet([270.0], [30.0]), **kw)
    assert np.isclose(r.data.plunge[0], 0.0, atol=1e-9) and np.isclose(r.data.trend[0] % 180, 0.0, atol=1e-9)
    # 090/45 and 000/45: line plunging NE, tan(p) = tan(45) sin(45) -> 35.26 deg
    r = intersections(PlaneSet([90.0, 0.0], [45.0, 45.0]), **kw)
    assert np.isclose(r.data.trend[0], 45.0) and np.isclose(r.data.plunge[0], np.degrees(np.arctan(np.sqrt(0.5))))
    # two horizontal lines -> horizontal plane; E-W horizontal + vertical -> vertical E-W plane
    r = intersections(LineSet([0.0, 90.0, 90.0], [0.0, 0.0, 90.0]), **kw)
    assert r.data.kind == "planes" and r.pairs.tolist() == [[0, 1], [0, 2], [1, 2]]
    assert np.isclose(r.data.dip[0], 0.0, atol=1e-9)
    assert np.isclose(r.data.dip[2], 90.0) and np.isclose(r.data.dipdir[2] % 180, 0.0, atol=1e-9)


def test_intersections_cylindrical_fold_and_pairs():
    """Every beta axis of planes containing a fold axis is that axis (and vice versa)."""
    from openstereo.core.orientation import vector_to_line
    from openstereo.core.transforms import intersections
    axis = line_to_vector(30.0, 20.0)
    rng = np.random.default_rng(1)
    u = normalize(np.cross(axis, [0.0, 0.0, 1.0]))
    w = np.cross(axis, u)
    t = rng.uniform(0, np.pi, 12)
    poles = to_lower_hemisphere(u * np.cos(t)[:, None] + w * np.sin(t)[:, None])
    planes = PlaneSet(*pole_to_plane(poles))
    r = intersections(planes, min_angle=5.0, max_pairs=1000)
    assert r.n_pairs == 66 and len(r.data) + r.n_skipped == 66
    assert np.all(angle_between_axes(r.data.vectors, axis) < 1e-6)
    # lines lying in one plane: every common plane is that plane
    lines = LineSet(*vector_to_line(to_lower_hemisphere(axis * np.cos(t)[:, None] + u * np.sin(t)[:, None])))
    pl = intersections(lines, min_angle=5.0, max_pairs=1000).data
    assert np.all(angle_between_axes(pl.vectors, np.cross(axis, u)) < 1e-6)
    # between two datasets: rows of a x rows of b; faults count as their planes
    tab = read_table(DATA / "normal_faults.txt")
    fs = FaultSet(tab.float_column(0), tab.float_column(1), tab.float_column(2), tab.float_column(3),
                  tab.str_column(4))
    r = intersections(fs, planes, min_angle=5.0, max_pairs=10_000)
    assert r.n_pairs == len(fs) * 12
    i, j = r.pairs.T
    assert np.allclose(np.einsum("ij,ij->i", r.data.vectors, fs.planes.vectors[i]), 0, atol=1e-9)
    assert np.allclose(np.einsum("ij,ij->i", r.data.vectors, planes.vectors[j]), 0, atol=1e-9)


def test_intersections_refusals():
    from openstereo.core.transforms import intersections
    kw = dict(min_angle=5.0, max_pairs=1000)
    with pytest.raises(ValueError, match="plane and a line"):
        intersections(PlaneSet([0.0], [10.0]), LineSet([0.0], [10.0]), **kw)
    with pytest.raises(ValueError, match="parallel"):
        intersections(PlaneSet([0.0, 2.0], [40.0, 41.0]), **kw)
    with pytest.raises(ValueError, match="limit"):
        intersections(PlaneSet(np.arange(50.0), np.full(50, 30.0)), min_angle=5.0, max_pairs=100)
    with pytest.raises(ValueError, match="at least two"):
        intersections(PlaneSet([0.0], [10.0]), **kw)
    # nearly parallel pairs are counted, not silently dropped
    r = intersections(PlaneSet([0.0, 2.0, 90.0], [40.0, 41.0, 40.0]), **kw)
    assert r.n_skipped == 1 and r.pairs.tolist() == [[0, 2], [1, 2]]


# --------------------------------------------------------------- weighted / half roses
def test_weighted_rose_and_mean():
    from openstereo.core.circular import bins_in_half
    az = [5.0, 15.0, 15.0, 100.0]
    w = [1.0, 2.0, 3.0, 10.0]
    edges, vals = rose_histogram(az, 10, 0, axial=False, weights=w)
    assert vals[0] == 1.0 and vals[1] == 5.0 and vals[10] == 10.0 and vals.sum() == 16.0
    edges, vals = rose_histogram(az, 10, 0, axial=True, weights=w)
    assert vals.sum() == 32.0 and vals[19] == 5.0  # 15 -> 195 for axial data
    # weighted mean is pulled towards the heavy direction
    assert circular_stats([0.0, 90.0], axial=False, weights=[1.0, 3.0]).mean > 60.0
    assert np.isclose(circular_stats([0.0, 90.0], axial=False, weights=[1.0, 1.0]).mean, 45.0)
    with pytest.raises(ValueError):
        circular_stats([0.0, 90.0], axial=False, weights=[1.0, -1.0])
    # halves partition the bins
    e = np.arange(0, 360, 10.0)
    up, lo = bins_in_half(e, 10, "upper"), bins_in_half(e, 10, "lower")
    assert up.sum() == 18 and lo.sum() == 18 and not np.any(up & lo)
    assert up[0] and up[35] and lo[9] and lo[26]


def test_azimuth_length_import_and_validation():
    from openstereo.core.datasets import AzimuthSet
    from openstereo.importers import build_dataset, guess_spec
    t = read_table(DATA / "lineaments_length.txt")
    spec = guess_spec(t)
    assert spec.kind == "azimuths_length"
    d = build_dataset(t, spec)
    assert d.has_length and len(d) == 300
    assert d.subset([0, 1]).length.tolist() == d.length[:2].tolist()
    with pytest.raises(ValueError):
        AzimuthSet([10.0, 20.0], [5.0, 0.0])


def test_header_detection_with_text_columns():
    from openstereo.core.io import parse_table
    t = parse_table("ST01 64.4 74.2 D\nST02 230.4 61.3 C\n")
    assert t.header is None and len(t.rows) == 2  # station names are not a header
    t2 = parse_table("station azimuth takeoff pol\nST01 64.4 74.2 D\nST02 230.4 61.3 C\n")
    assert t2.header == ["station", "azimuth", "takeoff", "pol"] and len(t2.rows) == 2
    t3 = parse_table("dipdir dip trend plunge sense\n120 40 100 38 N\n")
    assert t3.header is not None and len(t3.rows) == 1


def test_line_markers_take_the_layer_colour():
    # "+" and "x" are drawn with the edge colour only: it must be the chosen colour
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from matplotlib.colors import to_hex
    from openstereo.plotting.markers import edge_for
    from openstereo.plotting.stereonet import StereonetRenderer
    from openstereo.project import Project
    assert edge_for("+", "#ff0000", "#000000") == "#ff0000"
    assert edge_for("o", "#ff0000", "#000000") == "#000000"
    p = Project()
    item = p.add("p", PlaneSet(np.array([10.0, 200.0]), np.array([30.0, 60.0])))
    lyr = item.layer("poles")
    lyr.style.marker, lyr.style.color = "+", "#ff0000"
    r = StereonetRenderer(Figure())
    r.draw(p)
    marks = [ln for ln in r.ax.get_lines() if ln.get_marker() == "+"]
    assert marks and all(to_hex(ln.get_markeredgecolor()) == "#ff0000" for ln in marks)


def test_density_methods_list_every_method():
    # S30 (A. Endlein, a36): dips_fisher was missing from METHODS
    from openstereo.project import ContourStyle
    assert set(dens.METHODS) == set(ContourStyle.__dataclass_fields__["method"].metadata["choices"])
    v = line_to_vector([10.0, 20.0, 30.0], [40.0, 50.0, 60.0])
    for m in dens.METHODS:
        dens.density(v, m, 200, **ContourStyle(method=m).density_kwargs())


def test_documented_conventions():
    """The conventions stated in docs/CONVENTIONS.md."""
    from openstereo.core.orientation import validate_trend_plunge
    # negative plunges are rejected, not turned into antipodes
    with pytest.raises(ValueError, match="plunge must be within"):
        validate_trend_plunge([10.0], [-20.0])
    # R is reverse, L is sinistral
    assert parse_sense("R") == "reverse" and parse_sense("L") == "sinistral"
    assert parse_sense("right-lateral") == "dextral"
    # axial rose: each half adds up to 100 %, the whole rose to 200 %
    edges, counts = rose_histogram([5.0, 15.0, 100.0, 170.0], 10, 0, axial=True)
    pct = 100.0 * counts / 4
    assert abs(pct.sum() - 200.0) < 1e-9 and abs(pct[edges < 180].sum() - 100.0) < 1e-9
    # OpenStereo 2 showed 100 * sum(kernel) / n: MUD x 100 (1 - e^-k) / k for
    # the Fisher kernel, MUD x A for a counting cone of A % of the hemisphere
    v = line_to_vector([10.0, 40.0, 200.0, 300.0, 85.0], [20.0, 60.0, 5.0, 45.0, 80.0])
    k = 30.0
    r = dens.density(v, "fisher", 300, k=k)
    assert np.allclose(100.0 * r.counts / len(v), r.values * 100.0 * (1.0 - np.exp(-k)) / k)
    r = dens.density(v, "cone_area", 300, area_percent=2.0)
    assert np.allclose(100.0 * r.counts / len(v), r.values * 2.0)
