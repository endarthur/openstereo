"""Right-dihedra variants: Angelier & Mechler, Delvaux & Sperner, Lisle."""
import numpy as np
import pytest

from openstereo.core.datasets import FaultSet
from openstereo.core.density import fibonacci_hemisphere
from openstereo.core.dihedra import compressional, right_dihedra_analysis
from openstereo.core.faults import shear_direction
from openstereo.core.orientation import angle_between_axes, plane_to_pole, vector_to_line


def _synthetic(stress, n_faults, seed, extra=None):
    rng = np.random.default_rng(seed)
    dd = rng.uniform(0, 360, n_faults)
    d = rng.uniform(25, 85, n_faults)
    n = -plane_to_pole(dd, d)
    s = shear_direction(stress, n)
    t, p = vector_to_line(s)
    sense = list(np.where(s[:, 2] < 0, "N", "I"))
    if extra is not None:  # append an incompatible fault
        dd = np.append(dd, extra[0]); d = np.append(d, extra[1])
        t = np.append(t, extra[2]); p = np.append(p, extra[3]); sense.append(extra[4])
    return FaultSet(dd, d, t, p, sense)


STRESS = np.diag([0.0, -0.5, -1.0])  # sigma1 vertical, sigma3 E-W, R = 0.5


def test_every_fault_puts_sigma1_in_p_and_sigma3_in_t():
    fs = _synthetic(STRESS, 50, 1)
    n, s, known, _ = fs.kinematics
    axes = np.array([[0, 0, -1.0], [0, 1.0, 0], [1.0, 0, 0]])
    c = compressional(n, s, axes)
    assert c[0].all() and not c[2].any()  # McKenzie (1969) / Angelier & Mechler (1977)


def test_delvaux_axes_and_ratio():
    fs = _synthetic(STRESS, 400, 2)
    r = fs.dihedra("delvaux", 4000, reject_k=None)
    assert angle_between_axes(r.axes[0], [0, 0, -1]) < 6.0
    assert angle_between_axes(r.axes[2], [1, 0, 0]) < 6.0
    # Delvaux & Sperner (2003): R within +-0.1 for large, varied populations
    assert abs(r.ratio - 0.5) < 0.1
    assert abs(np.dot(r.axes[0], r.axes[2])) < 1e-9  # made orthogonal


def test_delvaux_rejects_incompatible_fault():
    # a reverse fault in a normal-fault population (cf. the example of Delvaux & Sperner 2003)
    fs = _synthetic(STRESS, 30, 3, extra=(90.0, 45.0, 90.0, 45.0, "I"))
    r_all = fs.dihedra("angelier_mechler", 2000)
    assert r_all.values.max() < 100.0  # incompatibility: no node at 100 %
    r = fs.dihedra("delvaux", 2000, reject_k=2.0)
    assert 30 in r.rejected.tolist()
    assert r.values.max() == 100.0


def test_lisle_shrinks_fields_and_keeps_true_axes():
    fs = _synthetic(STRESS, 12, 4)
    r = fs.dihedra("lisle", 4000, field_threshold=100.0)
    i = r.info
    assert i["nodes_sigma1"] <= i["nodes_sigma1_rd"] and i["nodes_sigma3"] <= i["nodes_sigma3_rd"]
    assert i["nodes_sigma1"] + i["nodes_sigma3"] < i["nodes_sigma1_rd"] + i["nodes_sigma3_rd"]
    nodes = r.nodes
    k1 = int(np.argmax(np.abs(nodes @ [0, 0, -1.0])))
    k3 = int(np.argmax(np.abs(nodes @ [1.0, 0, 0])))
    # the true axes satisfy every constraint, so their nearest nodes usually survive;
    # require that the fields stay close to them
    d1 = angle_between_axes(nodes[r.sigma1_field], [0, 0, -1.0]).min()
    d3 = angle_between_axes(nodes[r.sigma3_field], [1.0, 0, 0]).min()
    assert d1 < 3.0 and d3 < 3.0, (d1, d3, k1, k3)


def test_lisle_constraint_holds_for_true_stress():
    """q(sigma1) q(sigma3) < 0 for every fault (Lisle 1987 rule, triaxial stress)."""
    fs = _synthetic(STRESS, 100, 5)
    n, s, known, _ = fs.kinematics
    O = np.cross(n, s)
    q = lambda u: (O @ u) * (s @ u)
    assert np.all(q(np.array([0, 0, -1.0])) * q(np.array([1.0, 0, 0])) < 0)


def test_parameters_are_validated():
    fs = _synthetic(STRESS, 10, 6)
    n, s, known, _ = fs.kinematics
    with pytest.raises(ValueError):
        right_dihedra_analysis(n, s, fibonacci_hemisphere(500), "lisle", field_threshold=40.0)
    with pytest.raises(ValueError):
        right_dihedra_analysis(n, s, fibonacci_hemisphere(500), "unknown")


def test_delvaux_regime_shmax_and_raw_axes():
    # normal faulting, sigma3 E-W: SHmax N-S, R' = R (sigma1 vertical)
    fs = _synthetic(STRESS, 400, 7)
    r = fs.dihedra("delvaux", 4000, reject_k=None)
    rp, regime, shmax = r.regime()
    assert abs(rp - r.ratio) < 1e-12
    assert min(abs(shmax - 0.0), abs(shmax - 180.0)) < 8.0
    assert r.raw_axes.shape == (3, 3)
    cv = r.counting_values(r.axes)
    assert cv[0] == 100.0 and cv[2] == 0.0
    T = r.tensor()
    vals = np.linalg.eigvalsh(T)
    assert np.allclose(vals, [-1.0, -r.ratio, 0.0], atol=1e-12)


def test_stress_symbol_horizontal_stresses():
    from openstereo.plotting.stress_symbol import horizontal_stresses
    # sigma1 vertical (=1), sigma2 N-S (=R), sigma3 E-W (=0); compression positive after normalisation
    axes = np.array([[0, 0, -1.0], [0, 1.0, 0], [1.0, 0, 0]])
    R = 0.3
    lam = np.array([-1.0, -R, 0.0])
    T = (axes.T * lam) @ axes
    az, SH, Sh, sv = horizontal_stresses(T, lam)
    assert min(az, 180 - az) < 1e-6 and abs(SH - R) < 1e-12 and abs(Sh) < 1e-12 and abs(sv - 1.0) < 1e-12


def test_continuous_right_dihedra():
    # OpenStereo 2's continuous map (auttitude angelier_graphical): each fault
    # adds -2 (u.n)(u.s), +1 at its P axis, -1 at its T axis, 0 on its planes
    from openstereo.core.dihedra import continuous_tensor
    from openstereo.core.orientation import normalize
    fs = _synthetic(STRESS, 1, 3)
    n, s, known, _ = fs.kinematics
    P, T = normalize(n[0] - s[0]), normalize(n[0] + s[0])
    nodes = np.array([P, T, normalize(np.cross(n[0], s[0])), s[0]])
    one = right_dihedra_analysis(n, s, nodes, "continuous")
    assert np.allclose(one.values, [100.0, 0.0, 50.0, 50.0])
    # many faults: values in [0, 100]; the exact axes are the extremes of the
    # map and lie near the true stress axes
    fs = _synthetic(STRESS, 400, 2)
    r = fs.dihedra("continuous", 4000)
    assert r.values.min() >= 0.0 and r.values.max() <= 100.0
    assert np.isnan(r.ratio) and np.allclose(r.axes @ r.axes.T, np.eye(3), atol=1e-9)
    spacing = np.degrees(np.sqrt(2 * np.pi / 4000))
    assert angle_between_axes(r.nodes[np.argmax(r.values)], r.axes[0]) < spacing
    assert angle_between_axes(r.nodes[np.argmin(r.values)], r.axes[2]) < spacing
    assert angle_between_axes(r.axes[0], [0, 0, -1]) < 8.0
    assert angle_between_axes(r.axes[2], [1, 0, 0]) < 8.0
    n, s, known, _ = fs.kinematics
    S = continuous_tensor(n[known], s[known])
    assert np.allclose(r.values, 50.0 * (1.0 + np.einsum("ki,ij,kj->k", r.nodes, S, r.nodes)))
    # the continuous map agrees with the counting net in sign: P % > 50 where most faults are P
    count = fs.dihedra("angelier_mechler", 4000)
    assert np.corrcoef(r.values, count.values)[0, 1] > 0.9
