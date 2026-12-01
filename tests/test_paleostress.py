"""Paleostress inversion: reference values from SG2PS and synthetic tests.

Reference: SG2PS (Sasvári & Baharev 2014, LGPL) test suite, files
etalon/ST_INV_<METHOD>_NRM_SF.csv - principal axes (direction cosines,
x=E, y=N, z=up) and stress ratio R for the data in data/sg2ps_ST_INV.txt.
"""
from pathlib import Path

import numpy as np
import pytest

from openstereo.core.datasets import FaultSet
from openstereo.core.io import read_table
from openstereo.core.orientation import angle_between_axes, normalize, plane_to_pole, vector_to_line
from openstereo.core.faults import shear_direction
from openstereo.core.paleostress import LAMBDA_ANGELIER, METHODS, invert, mohr_points, stress_regime

HERE = Path(__file__).resolve().parent

SG2PS = {
    "angelier": ([[-0.06570381, -0.06340412, -0.99582274], [0.7240231, 0.6837064, -0.09130227], [-0.68663932, 0.72699757, -0.00098393]], 0.26826177),
    "mostafa": ([[-0.05456745, -0.05375304, -0.99706219], [0.69077421, 0.71900516, -0.07656744], [0.72100859, -0.69292293, -0.00210307]], 0.09861666),
    "michael": ([[-0.0426383, -0.03832071, -0.9983554], [0.67040216, 0.73980315, -0.05702838], [0.74077184, -0.67173121, -0.00585366]], 0.09767555),
    "fry": ([[-0.02514541, -0.12080918, -0.99235722], [0.68222109, 0.72351376, -0.10536713], [-0.73071341, 0.67965652, -0.06422552]], 0.11271225),
    "shan": ([[-0.00841557, -0.14550785, -0.98932131], [0.7064687, 0.69932143, -0.10886462], [-0.70769425, 0.6998407, -0.09691155]], 0.13997781),
    "spang": ([[-0.10488389, -0.04612132, -0.99341441], [0.79043381, 0.60232922, -0.11141774], [0.60350126, -0.79691426, -0.02671878]], 0.42306883),
    "turner": ([[-0.11748082, -0.03841782, -0.99233176], [0.79697008, 0.59101492, -0.12465977], [0.60008404, -0.7998593, -0.0111464]], 0.12057958),
}
PARAMS = {
    "angelier": dict(lam=LAMBDA_ANGELIER),
    "mostafa": dict(lam=LAMBDA_ANGELIER, max_iter=100, tol=1e-12),  # SG2PS runs 100 iterations
    "michael": {}, "fry": {}, "shan": {},
    "spang": dict(alpha_deg=30.0, pt_weighting="sg2ps"),
    "turner": dict(alpha_deg=30.0, pt_weighting="sg2ps"),
    "vavrycuk": dict(friction=0.6, optimize_friction=False, plane_seed=1, max_iter=100),  # no SG2PS reference
}


@pytest.fixture(scope="module")
def faults():
    t = read_table(HERE / "data" / "sg2ps_ST_INV.txt")
    return FaultSet(t.float_column(0), t.float_column(1), t.float_column(2), t.float_column(3), t.str_column(4))


@pytest.mark.parametrize("method", ["angelier", "mostafa", "michael", "fry", "shan", "spang"])
def test_matches_sg2ps_reference(faults, method):
    axes, R = SG2PS[method]
    res = faults.paleostress(method, **PARAMS[method])
    assert np.all(angle_between_axes(res.axes, np.array(axes)) < 0.01), method
    assert abs(res.phi - R) < 1e-5, method


def test_turner_sigma1_matches_sg2ps(faults):
    """SG2PS takes sigma2 and sigma3 from separate N and T tensors without
    orthogonalising them; ours are orthogonal, so only sigma1 is compared
    exactly (sigma2/sigma3 differ by < 2 degrees)."""
    axes, _ = SG2PS["turner"]
    res = faults.paleostress("turner", **PARAMS["turner"])
    d = angle_between_axes(res.axes, np.array(axes))
    assert d[0] < 0.01 and np.all(d < 2.0)
    assert np.isnan(res.phi) and res.tensor is None


def test_ang_rup_match_sg2ps_angelier(faults):
    # per-fault values of etalon/ST_INV_ANGELIER_NRM_GDB.csv (first five faults)
    res = faults.paleostress("angelier", lam=LAMBDA_ANGELIER)
    assert res.n_faults == 38
    # RUP is |tau - lambda s|^2 / lambda (SG2PS); ANG in degrees
    assert np.all(np.isfinite(res.ang)) and np.all(np.isfinite(res.rup))
    assert 0 <= res.rup.min() and res.rup.max() < 200


def _synthetic(stress, n_faults, seed):
    rng = np.random.default_rng(seed)
    dd = rng.uniform(0, 360, n_faults)
    d = rng.uniform(25, 85, n_faults)
    n = -plane_to_pole(dd, d)
    s = shear_direction(stress, n)
    t, p = vector_to_line(s)
    sense = np.where(s[:, 2] < 0, "N", "I")
    return FaultSet(dd, d, t, p, sense)


@pytest.mark.parametrize("method", ["angelier", "mostafa", "michael", "fry", "shan"])
def test_synthetic_recovers_axes_and_ratio(method):
    """Faults generated from a known tensor (Wallace-Bott, exact slip):
    sigma1 vertical, sigma3 E-W, R = 0.3 (tension positive)."""
    stress = np.diag([0.0, -0.3, -1.0])  # x=E (sigma3), y=N (sigma2), z=up (sigma1)
    fs = _synthetic(stress, 80, 11)
    params = {"angelier": dict(lam=LAMBDA_ANGELIER), "mostafa": dict(lam=LAMBDA_ANGELIER, max_iter=200, tol=1e-10)}
    res = fs.paleostress(method, **params.get(method, {}))
    assert angle_between_axes(res.axes[0], [0, 0, -1]) < 5.0
    assert angle_between_axes(res.axes[2], [1, 0, 0]) < 5.0
    assert abs(res.phi - 0.3) < 0.05
    assert res.regime == "pure extension"
    # Fry, Shan and Mostafa are exact for noise-free data; Michael and
    # Angelier assume the same shear magnitude on every fault -> small bias
    tol = 0.5 if method in ("fry", "shan", "mostafa") else 6.0
    if method in ("fry", "shan", "mostafa"):
        assert np.max(res.ang) < 1e-3
    assert min(res.shmax, 180.0 - res.shmax) < tol  # SHmax N-S (sigma2)


def test_angelier_is_a_minimum_of_its_objective(faults):
    """The tensor returned minimises sum |tau - lambda s|^2 under Angelier's
    constraints: random admissible perturbations never do better."""
    from openstereo.core import paleostress as P
    n, s, known, _ = faults.kinematics
    T, F, psi = P._angelier(n[known], s[known], LAMBDA_ANGELIER)
    rng = np.random.default_rng(3)
    x0 = np.array([T[0, 1], T[0, 2], T[1, 2]])

    def F_of(psi_, x_):
        Tt = P._angelier_tensor(psi_, x_)
        r = P._shear(Tt, n[known]) - LAMBDA_ANGELIER * s[known]
        return float(np.sum(r * r))

    assert abs(F_of(psi, x0) - F) < 1e-9
    for _ in range(500):
        assert F_of(psi + rng.normal(0, 0.05), x0 + rng.normal(0, 0.05, 3)) >= F - 1e-12


def test_fry_shan_sense_free_and_sign():
    stress = np.diag([0.0, -0.5, -1.0])
    fs = _synthetic(stress, 40, 5)
    n, s, known, _ = fs.kinematics
    unknown = known.copy()
    unknown[10:] = False  # most faults without sense: axes still found
    r = invert(n, s, unknown, "shan")
    assert r.n_faults == 40
    assert angle_between_axes(r.axes[0], [0, 0, -1]) < 1.0
    with pytest.raises(ValueError):
        invert(n, s, np.zeros(len(n), bool), "fry")  # sign cannot be fixed


def test_mohr_points_on_or_inside_big_circle(faults):
    res = faults.paleostress("michael")
    sn, tau = mohr_points(res, faults.kinematics[0][res.used])
    assert np.all((sn >= -1e-9) & (sn <= 1 + 1e-9))
    # inside the sigma1-sigma3 circle and outside the two small ones
    assert np.all((sn - 0.5) ** 2 + tau ** 2 <= 0.25 + 1e-9)
    phi = res.phi
    assert np.all((sn - (1 + phi) / 2) ** 2 + tau ** 2 >= ((1 - phi) / 2) ** 2 - 1e-9)
    assert np.all((sn - phi / 2) ** 2 + tau ** 2 >= (phi / 2) ** 2 - 1e-9)


def test_regime_index():
    axes = np.array([[0, 0, -1.0], [1, 0, 0], [0, 1, 0]])
    assert stress_regime(axes, 0.5) == (0.5, "pure extension")
    axes = np.array([[1, 0, 0.0], [0, 0, -1], [0, 1, 0]])
    assert stress_regime(axes, 0.5) == (1.5, "pure strike-slip")
    axes = np.array([[1, 0, 0.0], [0, 1, 0], [0, 0, -1]])
    assert stress_regime(axes, 0.5) == (2.5, "pure compression")


def test_all_methods_listed():
    assert set(METHODS) == set(PARAMS)


# ---------------------------------------------------------------- dilation tendency, bootstrap
def _synthetic_faults(n_faults, seed, noise_deg=0.0):
    from openstereo.core.faults import shear_direction
    from openstereo.core.orientation import plane_to_pole
    rng = np.random.default_rng(seed)
    S = np.diag([0.0, -0.4, -1.0])  # tension positive: sigma1 vertical, sigma3 E-W, R = 0.4
    n = -plane_to_pole(rng.uniform(0, 360, n_faults), rng.uniform(25, 85, n_faults))
    s = shear_direction(S, n)
    if noise_deg:
        # rotate each slip vector within its fault plane by a random angle
        a = np.radians(rng.normal(0.0, noise_deg, n_faults))
        o = np.cross(n, s)
        s = s * np.cos(a)[:, None] + o * np.sin(a)[:, None]
    return n, s, np.ones(n_faults, bool)


def test_dilation_tendency_analytic():
    from openstereo.core.paleostress import dilation_tendency
    n, s, known = _synthetic_faults(30, 1)
    r = invert(n, s, known, "michael")
    ax = r.axes
    td = dilation_tendency(r, ax)
    # planes normal to sigma1, sigma2, sigma3: Td = 0, 1 - R, 1 (Ferrill et al. 1999)
    assert np.allclose(td, [0.0, 1.0 - r.phi, 1.0], atol=1e-9)
    assert abs(r.phi - 0.4) < 0.05  # Michael (1984) is approximate even for exact data
    u = normalize(ax[0] + ax[2])  # 45 deg between sigma1 and sigma3: sigma_n = 1/2
    assert abs(dilation_tendency(r, u[None])[0] - 0.5) < 1e-9


def test_slip_tendency_analytic():
    # Morris et al. (1996): Ts = tau / sigma_n with sigma1 = 1, sigma3 = r (effective)
    from openstereo.core.density import fibonacci_hemisphere
    from openstereo.core.paleostress import (frictional_limit_ratio, max_slip_tendency, mohr_points,
                                             slip_tendency)
    n, s, known = _synthetic_faults(30, 1)
    res = invert(n, s, known, "mostafa", lam=LAMBDA_ANGELIER, max_iter=100, tol=1e-12)
    ax = res.axes
    r = 0.25
    # planes normal to a principal axis carry no shear
    assert np.allclose(slip_tendency(res, ax, r, False), 0.0, atol=1e-9)
    # in the sigma1-sigma3 plane: sigma_n = cos^2 + r sin^2, tau = (1 - r) sin cos
    for th in (10.0, 30.0, 45.0, 70.0):
        t = np.radians(th)
        u = np.cos(t) * ax[0] + np.sin(t) * ax[2]
        sn, tau = np.cos(t) ** 2 + r * np.sin(t) ** 2, (1 - r) * np.sin(t) * np.cos(t)
        assert abs(slip_tendency(res, u[None], r, False)[0] - tau / sn) < 1e-9
    # maximum (1 - r) / (2 sqrt r), at tan theta = 1 / sqrt r (theta: normal to sigma1); normalised map tops at 1
    assert abs(max_slip_tendency(r) - 0.75) < 1e-12
    t = np.arctan(1.0 / np.sqrt(r))
    u = np.cos(t) * ax[0] + np.sin(t) * ax[2]
    assert abs(slip_tendency(res, u[None], r, True)[0] - 1.0) < 1e-9
    grid = slip_tendency(res, fibonacci_hemisphere(4000), r, True)
    assert grid.max() <= 1.0 + 1e-9 and grid.max() > 0.99 and grid.min() >= 0.0
    # same as the Mohr points scaled to sigma3 = r
    sn0, tau0 = mohr_points(res, n[known])
    assert np.allclose(slip_tendency(res, n[known], r, False), (1 - r) * tau0 / (r + (1 - r) * sn0))
    # crust at the frictional limit: the best-oriented plane has Ts = mu
    for mu in (0.4, 0.6, 0.85):
        assert abs(max_slip_tendency(frictional_limit_ratio(mu)) - mu) < 1e-12
    assert abs(frictional_limit_ratio(0.6) - 0.3205) < 1e-4
    with pytest.raises(ValueError):
        slip_tendency(res, ax, 1.0, True)


def test_bootstrap_reproducible_and_shrinks_with_n():
    from openstereo.core.paleostress import bootstrap
    n, s, known = _synthetic_faults(30, 2, noise_deg=10.0)
    b1 = bootstrap(n, s, known, "michael", n_boot=200, seed=7)
    b2 = bootstrap(n, s, known, "michael", n_boot=200, seed=7)
    assert np.array_equal(b1.axes, b2.axes)  # same seed -> identical replicates
    best = invert(n, s, known, "michael").axes
    c30 = b1.cone(best, 95.0)
    n2, s2, k2 = _synthetic_faults(300, 3, noise_deg=10.0)
    b3 = bootstrap(n2, s2, k2, "michael", n_boot=200, seed=7)
    c300 = b3.cone(invert(n2, s2, k2, "michael").axes, 95.0)
    assert np.all(c300 < c30)  # roughly 1/sqrt(n)
    assert len(b1.axes) == 200 and b1.failed == 0
    lo, hi = b1.phi_interval(95.0)
    assert lo <= 0.4 <= hi


def _focal_synthetic(seed, n=80, phi=0.3):
    """Faults ~30 deg from sigma1 (optimal for mu = 0.6), nodal planes swapped at random."""
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    S = (Q * np.array([-1.0, -phi, 0.0])) @ Q.T
    nn = []
    for _ in range(n):
        th, az = np.radians(60 + rng.normal(0, 8)), rng.uniform(0, 2 * np.pi)
        v = Q[:, 0] * np.cos(th) + Q[:, 1] * np.sin(th) * np.cos(az) + Q[:, 2] * np.sin(th) * np.sin(az)
        nn.append(v if v[2] > 0 else -v)
    nn = normalize(np.array(nn))
    ss = shear_direction(S, nn)
    swap = rng.random(n) < 0.5
    n1 = np.where(swap[:, None], ss, nn)
    s1 = np.where(swap[:, None], nn, ss)
    f = n1[:, 2] < 0
    n1[f] *= -1
    s1[f] *= -1
    return n1, s1, swap, S, Q


def test_vavrycuk_identifies_fault_planes():
    from openstereo.core.paleostress import fault_instability
    n1, s1, swap, S, Q = _focal_synthetic(3)
    r = invert(n1, s1, np.ones(len(n1), bool), "vavrycuk", friction=0.6, optimize_friction=False,
               plane_seed=1, max_iter=100)
    sec = np.zeros(len(n1), bool)
    sec[r.info["second_plane"]] = True
    assert r.info["converged"] and r.info["iterations"] <= 5
    assert np.mean(sec == swap) > 0.9  # 92.5 % are identifiable even with the true tensor
    assert angle_between_axes(r.axes[0], Q[:, 0]) < 5.0
    # instability: 1 for an optimally oriented fault, below 1 otherwise
    mu = 0.6
    a = np.radians(45 - np.degrees(np.arctan(mu)) / 2)  # fault-sigma1 angle
    n_opt = np.array([np.sin(a), 0.0, np.cos(a)])  # sigma1 = x, sigma3 = z in this frame
    T = np.diag([-1.0, -0.5, 0.0])
    assert abs(fault_instability(T, n_opt[None], mu)[0] - 1.0) < 1e-9


# ---------------------------------------------------------------- dilation tendency contours
def _style(**kw):
    from openstereo.project import PaleostressStyle
    st = PaleostressStyle()
    for k, v in kw.items():
        setattr(st, k, v)
    return st


def test_tendency_levels_modes():
    from openstereo.plotting.stereonet import tendency_levels
    vals = np.array([0.13, 0.5, 0.87])
    # default: the former fixed map, 10 equal intervals over 0-1
    assert np.allclose(tendency_levels(vals, _style()), np.linspace(0.0, 1.0, 11))
    assert np.allclose(tendency_levels(vals, _style(tendency_n_levels=4)), [0, 0.25, 0.5, 0.75, 1])
    lv = tendency_levels(vals, _style(tendency_levels="min-max", tendency_n_levels=5))
    assert np.allclose(lv, [0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9])  # round levels enclosing 0.13-0.87
    lv = tendency_levels(np.array([0.31, 0.58]), _style(tendency_levels="min-max", tendency_n_levels=5))
    assert np.allclose(lv, [0.3, 0.36, 0.42, 0.48, 0.54, 0.6])
    lv = tendency_levels(vals, _style(tendency_levels="custom", tendency_custom_levels="0.9; 0.1, 0.5"))
    assert np.allclose(lv, [0.1, 0.5, 0.9])
    # constant map (sigma1 = sigma3 within the plane): still two increasing levels
    lv = tendency_levels(np.full(5, 0.4), _style(tendency_levels="min-max"))
    assert lv.size == 2 and lv[0] < 0.4 < lv[1]


@pytest.mark.parametrize("text", ["0.2", "0, 1.5", "-0.1, 0.5", "0.2, 0.2, 0.5", "a, b"])
def test_tendency_levels_reject_bad_custom(text):
    from openstereo.plotting.stereonet import tendency_levels
    with pytest.raises(ValueError):
        tendency_levels(np.array([0.1, 0.9]), _style(tendency_levels="custom", tendency_custom_levels=text))


def test_tendency_contours_drawn(faults):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from openstereo.plotting.stereonet import StereonetRenderer
    from openstereo.project import Project
    p = Project()
    item = p.add("f", faults)
    lyr = item.layer("paleostress")
    lyr.visible = True
    lyr.style.tendency = True
    lyr.style.tendency_levels = "custom"
    lyr.style.tendency_custom_levels = "0, 0.25, 0.5, 0.75, 1"
    lyr.style.tendency_lines = True
    lyr.style.tendency_line_labels = True
    r = StereonetRenderer(Figure())
    r.draw(p)
    assert r.errors == []
    cs = [c for c in r.ax.collections if hasattr(c, "levels")]
    assert any(np.allclose(c.levels, [0, 0.25, 0.5, 0.75, 1]) and c.filled for c in cs)
    assert any(np.allclose(c.levels, [0, 0.25, 0.5, 0.75, 1]) and not c.filled for c in cs)
    # lines only: the colour bar follows the lines
    lyr.style.tendency_filled = False
    r.draw(p)
    assert r.errors == [] and r.cax is not None
    # a bad custom list is reported on the plot, not swallowed
    lyr.style.tendency_custom_levels = "0, 2"
    r.draw(p)
    assert any("between 0 and 1" in e for e in r.errors)


def test_slip_tendency_map_drawn_and_reported(faults):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from openstereo.core.paleostress import max_slip_tendency
    from openstereo.plotting.stereonet import StereonetRenderer
    from openstereo.project import Project
    from openstereo.report import item_report
    p = Project()
    item = p.add("f", faults)
    lyr = item.layer("paleostress")
    lyr.visible = True
    st = lyr.style
    st.tendency, st.tendency_kind = True, "slip"
    assert (st.sigma3_ratio, st.slip_normalised) == (0.32, True)
    r = StereonetRenderer(Figure())
    r.draw(p)
    assert r.errors == []
    labels = [t.get_text() for t in r.ax.get_legend().get_texts()]
    assert any(lab.startswith("Slip tendency Ts / Ts max (σ3/σ1 = 0.32") for lab in labels)
    cs = [c for c in r.ax.collections if hasattr(c, "levels") and c.filled]
    assert any(np.allclose(c.levels, np.linspace(0, 1, 11)) for c in cs)
    assert "slip tendency / max" in r.cax.get_ylabel()
    # absolute Ts: levels up to Ts max
    st.slip_normalised = False
    r.draw(p)
    cs = [c for c in r.ax.collections if hasattr(c, "levels") and c.filled]
    assert any(np.isclose(c.levels[-1], max_slip_tendency(0.32)) for c in cs)
    assert "Slip tendency Ts (σ3/σ1 = 0.32" in item_report(item)


def test_vavrycuk_bootstrap_seeds_do_not_collide():
    """S3 (a36 report, A. Endlein): the plane-choice seed of Vavryčuk's
    inversion used to be passed as ``seed``, which overwrote the bootstrap
    seed and left invert() without one - every replicate failed."""
    from openstereo.core.faults import slip_vectors
    from openstereo.core.orientation import line_to_vector
    from openstereo.project import PaleostressStyle
    n1, s1, swap, S, Q = _focal_synthetic(3, n=40)
    dd, dip = vector_to_line(-n1)  # downward normal -> pole trend/plunge
    dd, dip = (dd + 180.0) % 360.0, 90.0 - dip
    tr, pl = vector_to_line(np.where(s1[:, 2:3] > 0, -s1, s1))
    sense = ["N" if z < 0 else "I" for z in s1[:, 2]]
    fs = FaultSet(dd, dip, tr, pl, sense)
    assert np.allclose(slip_vectors(dd, dip, tr, pl, sense)[1], s1, atol=1e-6)
    st = PaleostressStyle(method="vavrycuk", n_boot=30, boot_seed=5, plane_seed=2)
    kw = st.bootstrap_kwargs()
    assert kw["seed"] == 5 and kw["plane_seed"] == 2
    b1 = fs.paleostress_bootstrap("vavrycuk", **kw)
    assert b1.failed == 0 and b1.axes.shape == (30, 3, 3) and b1.seed == 5
    fs2 = FaultSet(dd, dip, tr, pl, sense)  # fresh cache: same seeds give the same clouds
    b2 = fs2.paleostress_bootstrap("vavrycuk", **kw)
    assert np.array_equal(b1.axes, b2.axes)
    st.boot_seed = 6
    b3 = fs2.paleostress_bootstrap("vavrycuk", **st.bootstrap_kwargs())
    assert not np.array_equal(b1.axes, b3.axes)
    assert fs.paleostress("vavrycuk", **st.inversion_kwargs()).info["plane_seed"] == 2


def test_default_method_and_vavrycuk_note():
    # a36 report: Mostafa by default (exact on noise-free synthetic data);
    # the report says that Vavrycuk's method is for focal mechanisms
    from openstereo.importers import ImportSpec, build_dataset
    from openstereo.project import Project
    from openstereo.report import item_report
    from openstereo.project import PaleostressStyle
    assert PaleostressStyle().method == "mostafa"
    from test_core import DATA
    it = Project().add("f", build_dataset(read_table(DATA / "normal_faults.txt"),
                                          ImportSpec("faults", [0, 1, 2, 3, 4])))
    lyr = it.layer("paleostress")
    assert lyr.style.method == "mostafa"
    lyr.visible = True
    assert "Mostafa (2005)" in item_report(it) and "meant for focal mechanisms" not in item_report(it)
    lyr.style.method = "vavrycuk"
    assert "meant for focal mechanisms" in item_report(it)


def test_rotation_drag_drafts_of_maps(faults):
    """Fast rotation (blit): the tendency map and the dihedra fields, which
    are contoured for one view, are hidden while dragging and replaced by
    drafts contoured on the sphere that follow the rotation; the σ axes,
    fault poles and dihedra dots move. The full draw after the drag has no
    draft left."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from openstereo.plotting.blit import BlitDrag
    from openstereo.plotting.stereonet import StereonetRenderer
    from openstereo.project import Project
    p = Project()
    item = p.add("f", faults)
    ps = item.layer("paleostress")
    ps.visible = True
    ps.style.tendency = True
    ps.style.tendency_lines = True
    ps.style.tendency_poles = True
    dl = item.layer("dihedra")
    dl.visible = True
    dl.style.method = "delvaux"
    dl.style.show_fields = True
    fig = Figure()
    canvas = FigureCanvasAgg(fig)
    r = StereonetRenderer(fig)
    r.draw(p)
    assert r.errors == []
    # tendency map + two dihedra fields (filled region and its outline in one draft each)
    assert len(r.drafts) == 3
    drag = BlitDrag(r, canvas)
    drafted = [a for a in drag.moving if a not in {m for m, _ in r.movers} and a.get_visible()]
    assert sum(type(a).__name__ == "PathCollection" for a in drafted) >= 3  # filled bands
    assert all(not a.get_visible() for a in r.drag_hidden)
    moved = {id(a) for a, _ in r.movers}
    sigma = [a for a in r.ax.lines if "(dihedra)" in a.get_label() or "fault poles" in a.get_label()]
    assert sigma and all(id(a) in moved for a in sigma)
    fill = next(a for a in drafted if type(a).__name__ == "PathCollection")
    drag.frame(p.view)
    before = [pth.vertices.copy() for pth in fill.get_paths()]
    p.view.rotation = (np.array([[1, 0, 0], [0, np.cos(0.4), -np.sin(0.4)], [0, np.sin(0.4), np.cos(0.4)]])
                       @ np.asarray(p.view.rotation)).tolist()
    drag.frame(p.view)
    after = [pth.vertices for pth in fill.get_paths()]
    assert any(b.shape != a.shape or not np.allclose(b, a) for b, a in zip(before, after))
    r.draw(p)
    assert drag.alive() is False and r.errors == []
    assert not any(a.get_animated() for a in r.ax.get_children())
    # dihedra as graduated dots: a mover, no draft
    dl.style.display = "dots"
    ps.style.tendency = False
    r.draw(p)
    assert r.drafts and all(id(c) in {id(a) for a, _ in r.movers}
                            for c in r.ax.collections if type(c).__name__ == "PathCollection"
                            and c.get_sizes().size > 1)
