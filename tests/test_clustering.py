"""Axial k-means (core/clustering.py): synthetic sets with known centres."""
import numpy as np
import pytest

from openstereo.core.clustering import axial_kmeans, silhouette, suggest_k
from openstereo.core.orientation import line_to_vector, plane_to_pole


def _fisher_like(center, n, spread_deg, rng):
    """n axes scattered about ``center`` (random sign, as for axes)."""
    c = np.asarray(center, float)
    a = np.cross(c, [0.3, 0.5, 0.8]); a /= np.linalg.norm(a)
    b = np.cross(c, a)
    r = np.radians(spread_deg) * np.sqrt(rng.uniform(0, 1, n))
    phi = rng.uniform(0, 2 * np.pi, n)
    v = np.cos(r)[:, None] * c + np.sin(r)[:, None] * (np.cos(phi)[:, None] * a + np.sin(phi)[:, None] * b)
    return v * rng.choice([-1.0, 1.0], n)[:, None]


@pytest.fixture
def three_sets():
    rng = np.random.default_rng(5)
    centers = [plane_to_pole(30, 60), plane_to_pole(150, 75), plane_to_pole(270, 20)]
    v = np.vstack([_fisher_like(c, n, 8.0, rng) for c, n in zip(centers, (60, 40, 30))])
    truth = np.repeat([0, 1, 2], (60, 40, 30))
    return v, truth, np.array(centers)


def test_recovers_sets_and_centres(three_sets):
    v, truth, centers = three_sets
    res = axial_kmeans(v, 3, seed=0)
    assert res.sizes.tolist() == [60, 40, 30]  # numbered by decreasing size
    assert (res.labels == truth).all()
    for c, t in zip(res.centers, centers):
        assert np.degrees(np.arccos(min(1.0, abs(c @ t)))) < 3.0
    assert (res.centers[:, 2] <= 0).all()  # lower hemisphere
    assert res.mean_angle.max() < 8.0


def test_axial_signs_do_not_matter(three_sets):
    v, truth, _ = three_sets
    flip = np.random.default_rng(1).choice([-1.0, 1.0], len(v))[:, None]
    assert (axial_kmeans(v * flip, 3, seed=0).labels == axial_kmeans(v, 3, seed=0).labels).all()


def test_seed_reproducible_and_group_across_the_primitive():
    rng = np.random.default_rng(2)
    # one set straddling the primitive: trend 090/plunge 2 and trend 270/plunge 3 are 5 deg apart
    v = np.vstack([line_to_vector(rng.normal(90, 2, 30), np.abs(rng.normal(2, 1.5, 30))),
                   line_to_vector(rng.normal(270, 2, 30), np.abs(rng.normal(3, 1.5, 30))),
                   line_to_vector(rng.normal(0, 3, 30), rng.normal(70, 3, 30))])
    a, b = axial_kmeans(v, 2, seed=4), axial_kmeans(v, 2, seed=4)
    assert (a.labels == b.labels).all()
    assert a.sizes.tolist() == [60, 30]
    assert len(set(a.labels[:60])) == 1  # the two ends of the horizontal set stay together


def test_k_one_and_errors(three_sets):
    v, _, _ = three_sets
    one = axial_kmeans(v, 1, seed=0)
    assert (one.labels == 0).all() and one.sizes.tolist() == [len(v)]
    with pytest.raises(ValueError):
        axial_kmeans(v, 0, seed=0)
    with pytest.raises(ValueError):
        axial_kmeans(v[:3], 4, seed=0)
    with pytest.raises(ValueError):
        axial_kmeans(v[:, :2], 2, seed=0)
    with pytest.raises(ValueError):
        silhouette(v, np.zeros(len(v), int))


def test_silhouette_and_suggested_k(three_sets):
    v, truth, _ = three_sets
    assert silhouette(v, truth) > 0.6
    k, scores = suggest_k(v, 6, seed=0)
    assert k == 3 and scores[3] == max(scores.values())
    # a random relabelling is much worse than the true sets
    assert silhouette(v, np.random.default_rng(0).integers(0, 3, len(v))) < 0.1
