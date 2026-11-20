"""Terzaghi weighting."""
import numpy as np
import pytest

from openstereo.core.density import density
from openstereo.core.orientation import plane_to_pole
from openstereo.core.terzaghi import terzaghi_weights, traverse_vector


def test_linear_traverse_weights():
    t = traverse_vector("linear", 0.0, 90.0, 0.0, 0.0)  # vertical borehole
    poles = plane_to_pole([0, 0, 0, 0], [0, 60, 80, 90])  # horizontal ... vertical planes
    w = terzaghi_weights(poles, "linear", t, 15.0)
    # a = angle between plane and line = 90 - dip
    assert np.allclose(w, [1.0, 1 / np.sin(np.radians(30)), 1 / np.sin(np.radians(15)), 1 / np.sin(np.radians(15))])


def test_planar_traverse_weights():
    m = traverse_vector("planar", 0.0, 0.0, 90.0, 90.0)  # vertical wall striking N-S (normal E-W)
    poles = plane_to_pole([0, 90, 90], [90, 90, 45])  # wall-perpendicular, wall-parallel, 45 deg
    w = terzaghi_weights(poles, "planar", m, 10.0)
    assert np.allclose(w, [1.0, 1 / np.sin(np.radians(10)), 1 / np.sin(np.radians(45))])


def test_weighted_density_normalisation():
    rng = np.random.default_rng(0)
    v = rng.normal(size=(300, 3))
    v /= np.linalg.norm(v, axis=1)[:, None]
    a = density(v, "fisher", 1000, k=50.0)
    b = density(v, "fisher", 1000, k=50.0, weights=np.full(300, 3.7))
    assert np.allclose(a.values, b.values)  # constant weights change nothing
    with pytest.raises(ValueError):
        density(v, "kamb", 1000, sigma=3.0, weights=np.ones(300))
    with pytest.raises(ValueError):
        terzaghi_weights(v, "linear", np.array([0, 0, 1.0]), 0.0)


def test_dips_fisher_influence_properties():
    from openstereo.core.density import counting_cone_from_area, dips_fisher_influence
    a = counting_cone_from_area(0.01)
    xi, f, K = dips_fisher_influence(round(a, 6))
    assert abs(K / (np.log(0.05) / (np.cos(np.radians(a)) - 1)) - 1) < 1e-6  # angle rounded to 1e-6 deg
    assert abs(f[0] - 1.0) < 1e-12 and f[-1] == 0.0 and np.all(np.diff(f) <= 1e-12)
    x = np.radians(xi)
    # the influence integrates to the area of the Schmidt counting circle (Diederichs 1990)
    assert abs(np.trapezoid(f * 2 * np.pi * np.sin(x), x) / (2 * np.pi * (1 - np.cos(np.radians(a)))) - 1) < 1e-3
    rng = np.random.default_rng(1)
    v = rng.normal(size=(5000, 3))
    v /= np.linalg.norm(v, axis=1)[:, None]
    r = density(v, "dips_fisher", 2000, area_percent=1.0)
    assert abs(r.values.mean() - 1.0) < 0.02  # uniform data: 1 MUD on average


def test_weighted_fisher_stats():
    from openstereo.core.stats import fisher_stats
    rng = np.random.default_rng(2)
    v = np.array([0, 0, -1.0]) + 0.1 * rng.normal(size=(50, 3))
    v /= np.linalg.norm(v, axis=1)[:, None]
    a = fisher_stats(v, 0.95)
    b = fisher_stats(v, 0.95, weights=np.full(50, 7.0))
    assert np.allclose(a.mean, b.mean) and abs(a.kappa - b.kappa) < 1e-9  # constant weights: no change
    w = np.ones(50)
    w[0] = 40.0
    c = fisher_stats(v, 0.95, weights=w)
    assert np.degrees(np.arccos(abs(c.mean @ v[0]))) < np.degrees(np.arccos(abs(a.mean @ v[0])))


def test_declination_correction():
    from openstereo.core.datasets import FaultSet, PlaneSet
    from openstereo.core.transforms import correct_declination, declination_to_east
    assert declination_to_east(10.0, "west") == -10.0 and declination_to_east(10.0, "east") == 10.0
    p = correct_declination(PlaneSet([355.0, 10.0], [30.0, 40.0]), 10.0)
    assert np.allclose(p.dipdir, [5.0, 20.0]) and np.allclose(p.dip, [30.0, 40.0])
    f = correct_declination(FaultSet([90.0], [60.0], [90.0], [60.0], ("N",)), -20.0)
    assert np.allclose(f.dipdir, [70.0]) and np.allclose(f.trend, [70.0]) and f.sense == ("N",)
    with pytest.raises(ValueError):
        declination_to_east(5.0, "north")
