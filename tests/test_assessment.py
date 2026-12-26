"""Conformance tests for the covariance-estimate assessor registry."""

import numpy as np
import pytest

from precise._linalg import make_pos_def
from precise.assessment import (
    FrobeniusToTruth,
    LogLikelihood,
    all_assessors,
    assessor_from_name,
)


def _setup(p=5, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((p, p))
    true_cov = a @ a.T + p * np.eye(p)
    good = true_cov.copy()  # oracle
    noise = rng.standard_normal((p, p))
    bad = make_pos_def(true_cov + 1.5 * np.linalg.norm(true_cov) * (noise + noise.T) / 2)
    X = rng.multivariate_normal(np.zeros(p), true_cov, size=n)
    return good, bad, true_cov, X


@pytest.mark.parametrize("assessor", all_assessors(), ids=lambda a: a.name)
def test_prefers_the_better_estimate(assessor):
    good, bad, true_cov, X = _setup()
    kw = {"X_test": X, "true_cov": true_cov}
    s_good = assessor.score(good, **kw)
    s_bad = assessor.score(bad, **kw)
    assert np.isfinite(s_good) and np.isfinite(s_bad)
    assert s_good > s_bad, f"{assessor.name}: oracle {s_good:.3f} should beat bad {s_bad:.3f}"


def test_capability_flags():
    assert LogLikelihood().usable(have_data=True, have_truth=False)
    assert not LogLikelihood().usable(have_data=False, have_truth=False)
    # truth-based assessor needs the true covariance
    assert FrobeniusToTruth().usable(have_data=False, have_truth=True)
    assert not FrobeniusToTruth().usable(have_data=True, have_truth=False)


def test_schur_likelihood_gamma_endpoints():
    from precise.assessment import LogLikelihood, SchurLikelihood

    good, _, _, X = _setup(p=8, n=3000, seed=2)
    # gamma=1 recovers the full Gaussian likelihood (LogLikelihood)
    full = LogLikelihood().score(good, X_test=X)
    schur_full = SchurLikelihood(gamma=1.0, n_blocks=4).score(good, X_test=X)
    assert schur_full == pytest.approx(full, rel=1e-6)
    # gamma=0 is the block-diagonal likelihood: strictly less than the full likelihood here
    schur_blockdiag = SchurLikelihood(gamma=0.0, n_blocks=4).score(good, X_test=X)
    assert schur_blockdiag < full
    # geodesic interpolation is finite and also reduces to the full likelihood at gamma=1
    schur_geo = SchurLikelihood(
        gamma=1.0, n_blocks=4, interpolation="geodesic"
    ).score(good, X_test=X)
    assert np.isfinite(schur_geo)
    assert schur_geo == pytest.approx(full, rel=1e-4)


def test_registry():
    assessors = all_assessors()
    assert len(assessors) >= 6
    assert assessor_from_name("BlockPseudoLikelihood").name == "BlockPseudoLikelihood"
    with pytest.raises(KeyError):
        assessor_from_name("NoSuchAssessor")


def test_gmv_variance_is_shift_invariant_and_preserves_ranking():
    from precise.assessment import GMVVariance

    X0 = np.array(
        [
            [np.sqrt(0.02), 0.0],
            [-np.sqrt(0.02), 0.0],
            [0.0, np.sqrt(2.0)],
            [0.0, -np.sqrt(2.0)],
        ]
    )
    X_shifted = X0 + np.array([2.0, 0.0])

    good = np.diag([0.01, 1.0])
    bad = np.diag([1.0, 0.01])
    judge = GMVVariance()

    s_good_0 = judge.score(good, X_test=X0)
    s_bad_0 = judge.score(bad, X_test=X0)
    s_good_shifted = judge.score(good, X_test=X_shifted)
    s_bad_shifted = judge.score(bad, X_test=X_shifted)

    assert s_good_0 == pytest.approx(-1.0 / 101.0)
    assert s_bad_0 == pytest.approx(-10000.01 / 10201.0)
    assert s_good_shifted == pytest.approx(s_good_0)
    assert s_bad_shifted == pytest.approx(s_bad_0)
    assert s_good_0 > s_bad_0
    assert s_good_shifted > s_bad_shifted
