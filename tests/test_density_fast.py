"""Density of large datasets (S13 of the a36 test report, A. Endlein): only
nearby node-datum pairs are evaluated, and the interface computes large
densities in the background."""
import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

import openstereo.core.density as D  # noqa: E402
from openstereo.core.datasets import PlaneSet  # noqa: E402

CASES = [("fisher", {"k": 100.0}), ("fisher", {"k": 1000.0}), ("fisher", {"k": 5.0}),
         ("cosine", {"exponent": 100.0}), ("cosine", {"exponent": 7.5}),
         ("cone_area", {"area_percent": 1.0}), ("cone_angle", {"angle_deg": 10.0}), ("kamb", {"sigma": 3.0}),
         ("dips_fisher", {"area_percent": 2.0})]


def _data(n, seed=0):
    """Mixed sample: a cluster straddling the primitive, a girdle and noise."""
    rng = np.random.default_rng(seed)
    a = np.array([1.0, 0.2, 0.05]) + 0.15 * rng.normal(size=(n // 3, 3))
    t = rng.uniform(0, 2 * np.pi, n // 3)
    b = np.c_[np.cos(t), 0.1 * rng.normal(size=n // 3), np.sin(t)]
    c = rng.normal(size=(n - 2 * (n // 3), 3))
    v = np.vstack((a, b, c))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


@pytest.mark.parametrize("method, kw", CASES)
@pytest.mark.parametrize("weighted", [False, True])
def test_nearby_pairs_equal_all_pairs(monkeypatch, method, kw, weighted):
    v = _data(3000)
    w = np.random.default_rng(2).uniform(0.5, 3.0, len(v)) if weighted and method != "kamb" else None
    monkeypatch.setattr(D, "LOCAL_MIN_PAIRS", 0)
    fast = D.density(v, method, 1000, weights=w, **kw)
    monkeypatch.setattr(D, "LOCAL_MAX_ANGLE", -1.0)  # every pair
    ref = D.density(v, method, 1000, weights=w, **kw)
    if method in ("fisher", "cosine"):  # truncated below TRUNCATION (in MUD)
        assert np.max(np.abs(fast.values - ref.values)) < 10 * D.TRUNCATION
    else:  # exactly zero beyond the cut-off: identical counts
        assert np.array_equal(fast.counts, ref.counts) or np.allclose(fast.counts, ref.counts, rtol=0, atol=1e-12)


def test_integer_power():
    c = np.linspace(0, 1, 11)
    for m in (1, 2, 7, 20, 64):
        assert np.allclose(D._power(m)(c), c ** m)
    assert np.allclose(D._power(7.5)(c), c ** 7.5)


def test_deferred_density_in_the_renderer():
    from openstereo.plotting.stereonet import StereonetRenderer
    from openstereo.project import Project
    proj = Project()
    d = PlaneSet(*np.random.default_rng(3).uniform([0, 0], [360, 90], (6000, 2)).T)
    it = proj.add("big", d)
    it.layer("contours").visible = True
    r = StereonetRenderer(Figure())
    r.draw(proj)  # scripts and export: computed while drawing
    assert r.pending_density == [] and r.cax is not None
    d2 = PlaneSet(d.dipdir, d.dip)
    it.data = d2
    r.defer_density = True
    r.draw(proj)
    assert len(r.pending_density) == 1 and r.cax is None and r.errors == []
    assert any("computing" in t.get_text() for t in r.ax.get_legend().get_texts())
    item, method, n_nodes, weights, params = r.pending_density[0]
    key, compute = d2.density_job(method, n_nodes, weights, **params)
    d2.store_density(key, compute())
    r.draw(proj)
    assert r.pending_density == [] and r.cax is not None
    # a failure computed elsewhere is raised (and shown) when drawing
    d2.store_density(key, ValueError("bad parameter"))
    r.draw(proj)
    assert any("bad parameter" in e for e in r.errors)


def test_grid_coarser_than_kernel_warning():
    # a36 report (A. Endlein): with 2000 nodes a k = 1000 peak keeps about half its height
    from openstereo.core.orientation import line_to_vector
    from openstereo.project import GRID_DETAIL, grid_warning
    rng = np.random.default_rng(1)
    worst = {}
    for grid in ("medium", "very high"):
        ratios = []
        for _ in range(30):
            v = line_to_vector(rng.uniform(0, 360), rng.uniform(5, 85))[None]
            r = D.density(v, "fisher", GRID_DETAIL[grid], k=1000.0)
            ratios.append(r.maximum / (1000.0 / (1.0 - np.exp(-1000.0))))
        worst[grid] = min(ratios)
    assert worst["medium"] < 0.6 and worst["very high"] > 0.8
    v = line_to_vector([10.0, 20.0], [30.0, 40.0])
    r = D.density(v, "fisher", 2000, k=1000.0)
    w = grid_warning(r, 2, "medium")
    assert "coarser than the kernel (1.8°)" in w and 'use grid detail "very high"' in w
    assert grid_warning(D.density(v, "fisher", 2000, k=100.0), 2, "medium") is None
    assert grid_warning(D.density(v, "fisher", 500, k=100.0), 2, "crude") is not None  # 6.4° > 5.7°
    assert "finest grid" in grid_warning(D.density(v, "fisher", 2000, k=5000.0), 2, "medium")
    assert grid_warning(D.density(v, "cone_area", 2000, area_percent=1.0), 2, "medium") is None
    # Kamb: the cone shrinks as n grows
    assert D.kernel_scale_deg("kamb", (3.0,), 20000) < D.grid_spacing_deg(2000)
    assert D.kernel_scale_deg("kamb", (3.0,), 50) > D.grid_spacing_deg(500)
