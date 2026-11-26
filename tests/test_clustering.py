"""Axial k-means (core/clustering.py): synthetic sets with known centres."""
import numpy as np
import pytest

from openstereo.core.clustering import axial_kmeans, girdle_check, silhouette, suggest_k
from openstereo.core.orientation import line_to_vector, plane_to_pole


def _cap(center, n, spread_deg, rng):
    """n axes uniform within a cone of ``spread_deg`` about ``center`` (flat
    top; random sign, as for axes)."""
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
    v = np.vstack([_cap(c, n, 8.0, rng) for c, n in zip(centers, (60, 40, 30))])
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


def test_silhouette(three_sets):
    v, truth, _ = three_sets
    assert silhouette(v, truth) > 0.6
    # a random relabelling is much worse than the true sets
    assert silhouette(v, np.random.default_rng(0).integers(0, 3, len(v))) < 0.1


def _uniform(n, rng):
    x = rng.normal(size=(n, 3))
    return x / np.linalg.norm(x, axis=1)[:, None]


def test_suggested_k_finds_the_sets(three_sets):
    v, _, _ = three_sets
    s = suggest_k(v, 6, seed=0)
    assert s.k == 3 and not s.uniform and not s.girdle
    assert set(s.gap) == set(range(1, 7)) and s.n_used == len(v)
    # three orthogonal sets: isotropic eigenvalues (an eigenvalue test would call them uniform), still 3
    rng = np.random.default_rng(7)
    ortho = np.vstack([_blob(c, 50, 0.15, rng) for c in np.eye(3)])
    s = suggest_k(ortho, 6, seed=0)
    assert s.k == 3 and not s.uniform


def _blob(center, n, sigma, rng):
    """n axes about ``center``, concentrated in the middle (isotropic normal
    deviations of s.d. ``sigma`` before normalising: close to a Fisher
    distribution, kappa ~ 1/sigma^2); random sign."""
    x = np.asarray(center, float) + rng.normal(scale=sigma, size=(n, 3))
    return x / np.linalg.norm(x, axis=1)[:, None] * rng.choice([-1.0, 1.0], n)[:, None]


# The suggestion is right in about 80-100 % of synthetic samples, depending on
# the case (rates in the docstring of core/clustering.py): the tests below are
# regression checks on fixed samples, not proofs that it is always right.
def test_suggested_k_one_set_and_no_orientation():
    rng = np.random.default_rng(1000)
    one = _blob(plane_to_pole(30, 60), 200, 0.12, rng)
    s = suggest_k(one, 6, seed=0)
    assert s.k == 1 and not s.uniform  # one set: the gap of k = 1 is far above the uniform reference
    s = suggest_k(_uniform(60, rng), 6, seed=0)
    assert s.k == 1 and s.uniform  # no preferred orientation (the silhouette suggested 5-6 here)


def test_girdle_is_flagged():
    rng = np.random.default_rng(4)
    beta = line_to_vector(90.0, 20.0)
    a = np.cross(beta, [0.0, 0.0, 1.0]); a /= np.linalg.norm(a)
    b = np.cross(beta, a)
    th = rng.uniform(0, np.pi, 200)
    g = np.cos(th)[:, None] * a + np.sin(th)[:, None] * b + rng.normal(scale=0.05, size=(200, 3))
    g /= np.linalg.norm(g, axis=1)[:, None]
    s = suggest_k(g, 6, seed=0)
    assert s.girdle
    assert np.degrees(np.arccos(min(1.0, abs(s.girdle_axis @ beta)))) < 5.0
    # two sets also lie on a great circle, but leave most of it empty: not a girdle
    two = np.vstack([_cap(plane_to_pole(0, 50), 80, 8.0, rng), _cap(plane_to_pole(90, 50), 80, 8.0, rng)])
    assert not girdle_check(two)[0]


def test_suggested_k_small_and_unequal_sets():
    rng = np.random.default_rng(1000)
    four = np.vstack([_blob(plane_to_pole(a, 70), 10, 0.15, rng) for a in (0, 60, 120, 200)])
    assert suggest_k(four, 6, seed=0).k == 4
    unequal = np.vstack([_blob(plane_to_pole(0, 50), 150, 0.05, rng), _blob(plane_to_pole(35, 50), 50, 0.25, rng)])
    assert suggest_k(unequal, 6, seed=0).k == 2


def test_suggestion_is_seeded_and_subsampled():
    rng = np.random.default_rng(5)
    v = np.vstack([_cap(plane_to_pole(30, 60), 1500, 10.0, rng),
                   _cap(plane_to_pole(200, 40), 1500, 10.0, rng)])
    a, b = suggest_k(v, 4, seed=1, max_points=500), suggest_k(v, 4, seed=1, max_points=500)
    assert a.n_used == 500 and a.k == 2 and a.gap == b.gap
