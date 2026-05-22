"""Unit tests for hausman_test module."""

from __future__ import annotations

import math

import pytest

from cds_equity_bondflow_iv.hausman_test import hausman_single, HausmanResult


def test_hausman_rejection_when_2sls_differs_from_ols():
    """Strong rejection at p<0.05 when gamma_2sls - gamma_ols is large and
    Var(2SLS) > Var(OLS)."""
    r = hausman_single(
        gamma_ols=-0.001, gamma_2sls=-0.020,
        se_ols=0.002, se_2sls=0.005,
        horizon=5, n_obs=2000,
    )
    assert r.note == "ok"
    assert r.hausman_stat > 0
    assert r.hausman_p < 0.001
    assert r.rejected_at_5pct is True


def test_hausman_no_rejection_when_gammas_equal():
    """No rejection when gammas equal."""
    r = hausman_single(
        gamma_ols=-0.010, gamma_2sls=-0.010,
        se_ols=0.002, se_2sls=0.004,
        horizon=5, n_obs=2000,
    )
    assert r.hausman_stat == 0
    assert r.hausman_p == 1.0
    assert r.rejected_at_5pct is False


def test_hausman_inconclusive_when_var_2sls_le_var_ols():
    """When Var(2SLS) <= Var(OLS), Hausman is ill-defined (finite sample)."""
    r = hausman_single(
        gamma_ols=-0.010, gamma_2sls=-0.020,
        se_ols=0.005, se_2sls=0.002,
        horizon=5, n_obs=500,
    )
    assert "inconclusive" in r.note
    assert math.isnan(r.hausman_stat)
    assert math.isnan(r.hausman_p)
    assert r.rejected_at_5pct is False


def test_hausman_returns_hausmanresult_type():
    """Type contract."""
    r = hausman_single(0, 0, 1, 2, 1, 100)
    assert isinstance(r, HausmanResult)
    assert hasattr(r, "horizon")
    assert hasattr(r, "rejected_at_5pct")
