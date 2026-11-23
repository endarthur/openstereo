"""Automatic smoothing of the Fisher kernel: Diggle & Fisher (1985)
cross-validation and Robin & Jowett (1986) (request of the a36 test report)."""
import numpy as np
import pytest

from openstereo.core.density import DIGGLE_FISHER_MAX_N, density, diggle_fisher_k, robin_jowett_k
from openstereo.core.io import read_table
from openstereo.importers import ImportSpec, build_dataset
from openstereo.project import ContourStyle
from test_core import DATA


def _tocher():
    return build_dataset(read_table(DATA / "tocher.txt"), ImportSpec("planes_dd", [0, 1]))


def _loo_loglik(v, k):
    """Leave-one-out log-likelihood written out directly (reference)."""
    c = np.abs(v @ v.T)
    K = k / (4 * np.pi * np.sinh(k)) * np.exp(k * c)
    np.fill_diagonal(K, 0.0)
    return np.sum(np.log(K.sum(axis=1) / (len(v) - 1)))


def test_diggle_fisher_tocher_and_optimality():
    v = _tocher().vectors
    k = diggle_fisher_k(v)
    assert k == pytest.approx(81.0, abs=0.2)  # OpenStereo 2 / auttitude optimize_k (A. Endlein's tests)
    best = _loo_loglik(v, k)
    for f in (0.9, 0.97, 1.03, 1.1):
        assert _loo_loglik(v, k * f) < best


def test_diggle_fisher_follows_concentration():
    rng = np.random.default_rng(4)
    tight = np.array([0, 0, -1.0]) + 0.05 * rng.normal(size=(150, 3))
    loose = np.array([0, 0, -1.0]) + 0.4 * rng.normal(size=(150, 3))
    assert diggle_fisher_k(tight) > 5 * diggle_fisher_k(loose)


def test_diggle_fisher_limits():
    with pytest.raises(ValueError, match="at least 3"):
        diggle_fisher_k(np.eye(3)[:2])
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="limited to"):
        diggle_fisher_k(rng.normal(size=(DIGGLE_FISHER_MAX_N + 1, 3)))


def test_robin_jowett():
    assert robin_jowett_k(200, 3.0) == pytest.approx(2 * (1 + 200 / 9))
    with pytest.raises(ValueError):
        robin_jowett_k(0, 3.0)


def test_density_with_k_rules_and_style():
    d = _tocher()
    st = ContourStyle(k_rule="diggle_fisher")
    res = d.density("fisher", 2000, **st.density_kwargs())
    assert res.params[1] == "diggle_fisher" and res.params[0] == pytest.approx(81.0, abs=0.2)
    fixed = density(d.vectors, "fisher", 2000, k=res.params[0])
    assert np.allclose(res.values, fixed.values)
    st = ContourStyle(k_rule="robin_jowett", sigma=3.0)
    res = d.density("fisher", 2000, **st.density_kwargs())
    assert res.params == (pytest.approx(2 * (1 + 200 / 9)), "robin_jowett")
    assert ContourStyle().density_kwargs() == {"k": 100.0}
    with pytest.raises(ValueError, match="unknown rule"):
        density(d.vectors, "fisher", 500, k="nonsense")
