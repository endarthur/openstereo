"""Axial k-means (core/clustering.py): synthetic sets with known centres."""
import numpy as np
import pytest

from openstereo.core.clustering import (_watson_kappa, _watson_log_i, _watson_mean_cos2, axial_kmeans,
                                       fuzzy_kmeans, girdle_check, silhouette, suggest_k, terzaghi_weights,
                                       watson_mixture)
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


def _blob(center, n, sigma, rng):
    """n axes about ``center``, concentrated in the middle (isotropic normal
    deviations of s.d. ``sigma`` before normalising: close to a Watson
    distribution with kappa ~ 1 / (2 sigma^2)); random sign."""
    x = np.asarray(center, float) + rng.normal(scale=sigma, size=(n, 3))
    return x / np.linalg.norm(x, axis=1)[:, None] * rng.choice([-1.0, 1.0], n)[:, None]


def test_watson_normaliser():
    # log I(kappa), I = int_0^1 exp(kappa t^2) dt, and A = E[cos^2], against an
    # independent quadrature (trapezoid on 2e6 graded nodes); both branches of the series
    ref = {5.0: (2.843289338205, 0.764266221272), 50.0: (45.405093122144, 0.979789179926),
           199.9: (193.911552665762, 0.994984826788), 200.1: (194.110550133835, 0.994989852270),
           2000.0: (1991.706200516373, 0.999499874843)}
    k = np.array(list(ref))
    assert np.allclose(_watson_log_i(k), [r[0] for r in ref.values()], rtol=0, atol=1e-9)
    assert np.allclose(_watson_mean_cos2(k), [r[1] for r in ref.values()], rtol=0, atol=1e-9)
    assert abs(_watson_log_i(0.0)[0]) < 1e-12 and abs(_watson_mean_cos2(1e-9)[0] - 1 / 3) < 1e-9
    kk = np.array([0.5, 3.0, 40.0, 800.0])  # maximum-likelihood kappa: inverse of A
    assert np.allclose(_watson_kappa(_watson_mean_cos2(kk), 1e5), kk, rtol=1e-4)
    assert _watson_kappa(np.array([1.0]), 3000.0)[0] == 3000.0  # capped


def test_watson_mixture_recovers_sets_and_background():
    rng = np.random.default_rng(3)
    centers = [plane_to_pole(30, 60), plane_to_pole(150, 75)]
    v = np.vstack([_blob(centers[0], 120, 0.1, rng), _blob(centers[1], 60, 0.1, rng), _uniform(60, rng)])
    m = watson_mixture(v, 2, seed=0)
    assert m.sizes[0] >= m.sizes[1] and (m.centers[:, 2] <= 0).all()
    for c, t in zip(m.centers, centers):
        assert np.degrees(np.arccos(min(1.0, abs(c @ t)))) < 2.0
    # kappa ~ 1 / (2 sigma^2) = 50; relative s.e. ~ 1 / sqrt(n) (13 % for 60), and the background takes tails
    assert np.all(np.abs(m.kappas / 50.0 - 1.0) < 0.35)
    assert abs(m.background - 0.25) < 0.08  # 60 of 240 measurements are uniform
    assert (m.labels[:120] == 0).mean() > 0.95 and (m.labels[120:180] == 1).mean() > 0.95
    assert (m.labels[180:] == -1).mean() > 0.6  # most uniform ones go to the background (some fall on the sets)
    assert m.n_params == 8 and np.isclose(m.bic, -2 * m.loglik + 8 * np.log(240))
    again = watson_mixture(v * rng.choice([-1.0, 1.0], len(v))[:, None], 2, seed=0)  # axial signs do not matter
    assert (again.labels == m.labels).all()
    zero = watson_mixture(v, 0, seed=0)
    assert (zero.labels == -1).all() and zero.background == 1.0 and np.isclose(zero.loglik, -240 * np.log(4 * np.pi))
    with pytest.raises(ValueError):
        watson_mixture(v, 241, seed=0)
    with pytest.raises(ValueError):
        watson_mixture(v[:12], 6, seed=0)  # sets of fewer than 2 measurements


def test_repeated_readings_do_not_make_sets():
    # compass readings rounded to the degree repeat; the kappa cap and the minimum
    # set size keep a few identical readings from becoming a set
    from openstereo.core.orientation import vector_to_line
    rng = np.random.default_rng(1000)
    t, p = vector_to_line(_blob(plane_to_pole(30, 60), 200, 0.04, rng))
    assert suggest_k(line_to_vector(np.round(t), np.round(p)), 6, seed=0).k == 1


def test_suggested_k_finds_the_sets(three_sets):
    v, _, _ = three_sets
    s = suggest_k(v, 6, seed=0)
    assert s.k == 3 and not s.girdle and s.background < 0.05
    assert set(s.bic) == set(range(0, 7)) and s.n_used == len(v)
    # three orthogonal sets: isotropic eigenvalues (an eigenvalue test would call them uniform), still 3
    rng = np.random.default_rng(7)
    ortho = np.vstack([_blob(c, 50, 0.15, rng) for c in np.eye(3)])
    assert suggest_k(ortho, 6, seed=0).k == 3


# The suggestion is right in most synthetic samples (rates in the docstring of
# core/clustering.py): the tests below are regression checks on fixed samples,
# not proofs that it is always right.
def test_suggested_k_one_set_and_no_orientation():
    rng = np.random.default_rng(1000)
    one = _blob(plane_to_pole(30, 60), 200, 0.12, rng)
    assert suggest_k(one, 6, seed=0).k == 1
    s = suggest_k(_uniform(60, rng), 6, seed=0)
    assert s.k == 0 and s.background == 1.0  # no preferred orientation (the silhouette suggested 5-6 here)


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
    v = np.vstack([_blob(plane_to_pole(30, 60), 1500, 0.1, rng),
                   _blob(plane_to_pole(200, 40), 1500, 0.1, rng)])
    a, b = suggest_k(v, 4, seed=1, max_points=500), suggest_k(v, 4, seed=1, max_points=500)
    assert a.n_used == 500 and a.k == 2 and a.bic == b.bic
    # the mixture is fitted on a sample of max_points and classifies every measurement
    sampled, full = watson_mixture(v, 2, seed=1, max_points=500), watson_mixture(v, 2, seed=1)
    match = np.abs(sampled.centers @ full.centers.T).argmax(axis=1)  # equal sizes: numbering may differ
    relabelled = np.where(sampled.labels >= 0, match[np.maximum(sampled.labels, 0)], -1)
    assert len(sampled.labels) == len(v) and (relabelled == full.labels).mean() > 0.99


def test_terzaghi_weights():
    line = line_to_vector(0.0, 0.0)  # horizontal scanline to the north
    poles = np.array([line, line_to_vector(0.0, 30.0), line_to_vector(0.0, 60.0), line_to_vector(90.0, 0.0)])
    # 1 / |cos delta| for delta = 0, 30, 60 deg; a plane parallel to the line takes the cap
    assert np.allclose(terzaghi_weights(poles, line), [1.0, 1 / np.cos(np.radians(30)), 2.0, 10.0])
    assert np.allclose(terzaghi_weights(-poles, -line, max_weight=5.0), [1.0, 1 / np.cos(np.radians(30)), 2.0, 5.0])
    with pytest.raises(ValueError):
        terzaghi_weights(poles, line, max_weight=0.5)
    with pytest.raises(ValueError):
        watson_mixture(poles, 1, seed=0, weights=[1.0, 2.0])  # one weight per measurement
    with pytest.raises(ValueError):
        watson_mixture(poles, 1, seed=0, weights=[1.0, 2.0, 0.0, 1.0])


def test_terzaghi_weights_correct_the_sampling_bias():
    # two sets equally common in the rock mass, sampled by a scanline that cuts set A
    # nearly square (delta ~ 10 deg) and set B obliquely (delta ~ 70 deg): a plane is
    # kept with probability |cos delta|, so B is under-represented about 2.9 times
    rng = np.random.default_rng(11)
    line = line_to_vector(90.0, 0.0)
    a, b = _blob(line_to_vector(80.0, 0.0), 3000, 0.05, rng), _blob(line_to_vector(20.0, 0.0), 3000, 0.05, rng)
    v = np.vstack([a, b])
    kept = rng.uniform(size=len(v)) < np.abs(v @ line)
    v, truth = v[kept], np.repeat([0, 1], 3000)[kept]
    raw = watson_mixture(v, 2, seed=0)
    fixed = watson_mixture(v, 2, seed=0, weights=terzaghi_weights(v, line))
    share_b = lambda m: m.proportions[np.argmax(np.abs(m.centers @ line_to_vector(20.0, 0.0)))] / (1 - m.background)
    assert share_b(raw) < 0.3 and abs(share_b(fixed) - 0.5) < 0.05
    assert (fixed.labels >= 0).mean() > 0.99 and len(set(fixed.labels[truth == 1])) == 1


def test_weight_two_is_a_repeated_measurement(three_sets):
    v, _, _ = three_sets
    w = np.ones(len(v)); w[:10] = 2.0
    dup = np.vstack([v, v[:10]])
    for f in (lambda x, wt: axial_kmeans(x, 3, seed=0, weights=wt).centers,
              lambda x, wt: fuzzy_kmeans(x, 3, seed=0, weights=wt).centers):
        c1, c2 = f(v, w), f(dup, None)
        assert np.allclose(np.abs(np.sum(c1 * c2, axis=1)), 1.0, atol=1e-6)


def test_fuzzy_kmeans(three_sets):
    v, truth, centers = three_sets
    f = fuzzy_kmeans(v, 3, seed=0)
    assert f.sizes.tolist() == [60, 40, 30] and (f.labels == truth).all()
    assert np.allclose(f.memberships.sum(axis=1), 1.0) and f.memberships.shape == (len(v), 3)
    for c, t in zip(f.centers, centers):
        assert np.degrees(np.arccos(min(1.0, abs(c @ t)))) < 3.0
    assert (f.centers[:, 2] <= 0).all() and f.memberships.max(axis=1).min() > 0.8  # compact, distant sets
    # a measurement half-way between two sets has about equal memberships and is ambiguous
    mid = centers[0] + centers[1] * np.sign(centers[0] @ centers[1])
    g = fuzzy_kmeans(np.vstack([v, mid / np.linalg.norm(mid)]), 3, seed=0, min_membership=0.6)
    assert g.labels[-1] == -1 and np.sort(g.memberships[-1])[-2] > 0.4
    assert g.sizes.sum() == (g.labels >= 0).sum()
    # m close to 1 gives (nearly) hard memberships, as k-means
    assert fuzzy_kmeans(v, 3, seed=0, m=1.05).memberships.max(axis=1).min() > 0.999
    with pytest.raises(ValueError):
        fuzzy_kmeans(v, 3, seed=0, m=1.0)
    with pytest.raises(ValueError):
        fuzzy_kmeans(v, 3, seed=0, min_membership=1.5)
    with pytest.raises(ValueError):
        fuzzy_kmeans(v, len(v) + 1, seed=0)
