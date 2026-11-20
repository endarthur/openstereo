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
