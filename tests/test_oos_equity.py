"""Smoke test for the real-data equity OOS harness (non-shipped research; needs pandas + data)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

pytest.importorskip("pandas")
oos_equity = pytest.importorskip("research.oos_equity")


def test_rolling_oos_runs():
    import pandas as pd

    if not oos_equity.DATA.exists():
        pytest.skip("bundled equity data not present")
    # small, fast subset
    R = pd.read_csv(oos_equity.DATA, index_col=0).values[:400, :12]
    fixed, rec, oracle, ew, counts = oos_equity.rolling_oos(
        R, train_len=40, test_len=21, step=42
    )
    assert all(v > 0 for v in (rec, oracle, ew))
    assert rec >= oracle - 1e-9  # the recommender cannot beat the per-window oracle
    assert sum(counts.values()) > 0
    assert "RECOMMENDER" in oos_equity.report(fixed, rec, oracle, ew, counts)


def test_rolling_oos_is_shift_invariant():
    import numpy as np

    rng = np.random.default_rng(0)
    R0 = rng.normal(0.0, 0.01, size=(90, 4))
    R_shifted = R0 + np.array([1.0, -0.5, 0.25, 0.0])

    fixed_0, _, _, ew_0, _ = oos_equity.rolling_oos(R0, train_len=40, test_len=21, step=21)
    fixed_shifted, _, _, ew_shifted, _ = oos_equity.rolling_oos(
        R_shifted, train_len=40, test_len=21, step=21
    )
    assert fixed_shifted["EmpiricalCovariance"] == pytest.approx(fixed_0["EmpiricalCovariance"])
    assert ew_shifted == pytest.approx(ew_0)
