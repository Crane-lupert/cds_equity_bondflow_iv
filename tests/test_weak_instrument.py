"""Unit tests for weak_instrument_check module — synthetic data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cds_equity_bondflow_iv.weak_instrument_check import (
    FirstStageResult,
    STOCK_YOGO_10PCT_CRITICAL,
    STOCK_YOGO_5PCT_CRITICAL,
    run_stage1_ols,
)


def _make_synthetic_panel(
    n_firms: int = 30,
    n_periods: int = 60,
    beta_true: float = 0.5,
    sigma: float = 1.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Build a synthetic firm x period panel with known IV strength."""
    rng = np.random.default_rng(seed)
    rows = []
    for f in range(n_firms):
        for t in range(n_periods):
            shock = rng.standard_normal()
            delta = beta_true * shock + sigma * rng.standard_normal()
            rows.append({
                "issuer_cusip6": f"F{f:04d}",
                "year_month": f"M{t:03d}",
                "delta_cds": delta,
                "shock_raw": shock,
            })
    return pd.DataFrame(rows)


def test_strong_instrument_passes_stock_yogo_10pct():
    """beta_true=0.5 with sigma=1 over 30 firms x 60 periods -> high F."""
    panel = _make_synthetic_panel(n_firms=30, n_periods=60, beta_true=0.5, sigma=1.0)
    r = run_stage1_ols(panel, firm_fe=False, time_fe=False)
    assert isinstance(r, FirstStageResult)
    assert r.f_statistic >= STOCK_YOGO_10PCT_CRITICAL
    assert r.stock_yogo_10pct_pass is True


def test_weak_instrument_fails_stock_yogo_10pct():
    """beta_true=0.01 with sigma=2.0 small panel -> low F."""
    panel = _make_synthetic_panel(n_firms=8, n_periods=10, beta_true=0.01, sigma=2.0, seed=7)
    r = run_stage1_ols(panel, firm_fe=False, time_fe=False)
    assert r.f_statistic < STOCK_YOGO_10PCT_CRITICAL
    assert r.stock_yogo_10pct_pass is False


def test_f_stat_equals_t_squared():
    """For 1-instrument Stage 1, F-statistic = t^2."""
    panel = _make_synthetic_panel(n_firms=30, n_periods=30, beta_true=0.3)
    r = run_stage1_ols(panel, firm_fe=False, time_fe=False)
    assert abs(r.f_statistic - r.instrument_t ** 2) < 1e-6


def test_firm_fe_drops_within_firm_variance():
    """Firm FE specification yields different R² than no-FE."""
    panel = _make_synthetic_panel(n_firms=20, n_periods=40, beta_true=0.4)
    r_no_fe = run_stage1_ols(panel, firm_fe=False, time_fe=False)
    r_firm_fe = run_stage1_ols(panel, firm_fe=True, time_fe=False)
    assert r_firm_fe.r_squared >= r_no_fe.r_squared
