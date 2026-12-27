"""Covariance estimates must not depend on the units of the input.

Two absolute epsilons in `_linalg.py` decided the answer whenever the data was small: an additive
`+ EPS` in the correlation denominator, and an absolute eigenvalue floor in `make_pos_def`. Both
have units of variance, so both stop being negligible at exactly the scale a user in basis points
or log-returns works at. Found by audit.
"""

import numpy as np
import pytest

from precise import (
    BlockCovariance,
    EwaCovariance,
    FactorCovariance,
    LedoitWolfCovariance,
    SchurCovariance,
    SchurLedoitWolfCovariance,
)

SCALES = [1e0, 1e-3, 1e-6, 1e-9]


def _stream(cls, X):
    est = cls()
    for row in X:
        est.partial_fit(row)
    return est


@pytest.mark.parametrize(
    "cls",
    [
        EwaCovariance,
        FactorCovariance,
        LedoitWolfCovariance,
        BlockCovariance,
        SchurCovariance,
        SchurLedoitWolfCovariance,
    ],
)
@pytest.mark.parametrize("scale", SCALES)
def test_correlation_keeps_its_unit_diagonal_at_any_scale(cls, scale):
    rng = np.random.default_rng(2)
    X = rng.standard_normal((200, 5)) * scale
    diagonal = np.diag(_stream(cls, X).correlation_)
    assert np.allclose(diagonal, 1.0, atol=1e-8), (
        f"{cls.__name__} at scale {scale:g}: correlation diagonal {diagonal.min():.4f}, "
        "which is a property of the units rather than of the data"
    )


@pytest.mark.parametrize(
    "cls", [BlockCovariance, FactorCovariance, SchurCovariance, SchurLedoitWolfCovariance]
)
@pytest.mark.parametrize("scale", [1e-6, 1e-9])
def test_the_estimate_tracks_the_data_scale(cls, scale):
    # These returned `1e-8 * I` below a data scale of about 1e-4 — up to nine thousand times the
    # true variance, carrying no correlation information at all.
    rng = np.random.default_rng(1)
    X = rng.standard_normal((300, 6)) * scale
    got = float(np.trace(_stream(cls, X).covariance_))
    truth = float(np.trace(np.cov(X.T)))
    assert 0.25 * truth <= got <= 4.0 * truth, (
        f"{cls.__name__} at scale {scale:g}: trace {got:.3e} against a true {truth:.3e}"
    )


@pytest.mark.parametrize("scale", [1e-3, 1e-6, 1e-7, 1e-9, -1e-9, 1e9, 1e-80, 1e80])
def test_factor_covariance_is_scale_equivariant(scale):
    rng = np.random.default_rng(42)
    f = rng.standard_normal(2_000)
    X = np.outer(f, np.ones(5)) + 0.3 * rng.standard_normal((2_000, 5))
    base = FactorCovariance(k=2, r=0.05).fit(X).covariance_
    rescaled = FactorCovariance(k=2, r=0.05).fit(scale * X).covariance_ / scale**2
    assert np.allclose(rescaled, base, rtol=1e-10, atol=1e-12)

    base_early = FactorCovariance(k=2, r=0.05).fit(X[:3]).covariance_
    rescaled_early = FactorCovariance(k=2, r=0.05).fit(scale * X[:3]).covariance_ / scale**2
    assert np.allclose(rescaled_early, base_early, rtol=1e-10, atol=1e-12)


def test_factor_covariance_handles_zero_and_rank_one_streams():
    zeros = np.zeros((10, 4))
    assert np.all(FactorCovariance(k=2, r=0.05).fit(zeros).covariance_ == 0.0)

    rng = np.random.default_rng(7)
    X = np.outer(rng.standard_normal(200), np.array([1.0, -2.0, 0.5, 1.5]))
    base = FactorCovariance(k=3, r=0.05).fit(X).covariance_
    rescaled = FactorCovariance(k=3, r=0.05).fit(1e-9 * X).covariance_ / 1e-18
    assert np.allclose(rescaled, base, rtol=1e-10, atol=1e-12)
