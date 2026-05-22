"""Unit tests for two_sls_estimator on synthetic IV data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cds_equity_bondflow_iv.two_sls_estimator import TwoSLSResult, run_2sls


def _make_synthetic_iv_panel(
    n_firms: int = 40,
    n_periods: int = 60,
    beta_first: float = 0.6,
    gamma_true: float = -1.5,
    sigma_eps: float = 1.0,
    sigma_u: float = 1.0,
    sigma_v: float = 1.0,
    confound: float = 0.8,
    seed: int = 1,
) -> pd.DataFrame:
    """Synthetic panel with a known endogeneity + valid IV."""
    rng = np.random.default_rng(seed)
    rows = []
    for f in range(n_firms):
        for t in range(n_periods):
            shock = rng.normal()        # Instrument (Coval-Stafford proxy)
            u = rng.normal() * sigma_u  # Confounding shock
            delta_cds = beta_first * shock + confound * u + sigma_eps * rng.normal()
            equity_T5 = gamma_true * delta_cds - confound * u + sigma_v * rng.normal()
            rows.append({
                "issuer_cusip6": f"F{f:04d}",
                "year_month": f"M{t:03d}",
                "shock_raw": shock,
                "delta_cds": delta_cds,
                "equity_ret_T_plus_5": equity_T5,
            })
    return pd.DataFrame(rows)


def test_iv2sls_recovers_gamma_true_when_iv_strong():
    """2SLS with valid IV recovers gamma_true closer than OLS does (which
    is biased by confounding)."""
    panel = _make_synthetic_iv_panel(n_firms=60, n_periods=120, gamma_true=-1.5)
    r = run_2sls(panel, y_col="equity_ret_T_plus_5", label="synthetic_iv_test")
    assert isinstance(r, TwoSLSResult)
    # 2SLS should be much closer to gamma_true=-1.5 than OLS (biased toward 0)
    assert abs(r.gamma_2sls - (-1.5)) < abs(r.gamma_ols - (-1.5))


def test_iv2sls_first_stage_f_positive():
    """First-stage F-statistic positive (instrument predicts endogenous)."""
    panel = _make_synthetic_iv_panel(n_firms=60, n_periods=120)
    r = run_2sls(panel, y_col="equity_ret_T_plus_5")
    assert r.first_stage_f > 0


def test_iv2sls_se_blow_up_ratio_bounded():
    """In a well-identified panel, 2SLS SE / OLS SE should be < 10 (P0-K4)."""
    panel = _make_synthetic_iv_panel(n_firms=80, n_periods=120, beta_first=0.6)
    r = run_2sls(panel, y_col="equity_ret_T_plus_5")
    assert r.se_blow_up_ratio < 10.0


def test_iv2sls_raises_on_insufficient_data():
    """ValueError when panel has fewer than 50 rows."""
    rows = [
        {"issuer_cusip6": "F0001", "year_month": "M001",
         "shock_raw": 0.5, "delta_cds": 0.3, "equity_ret_T_plus_5": -0.4}
    ] * 30
    panel = pd.DataFrame(rows)
    with pytest.raises(ValueError, match="insufficient panel"):
        run_2sls(panel, y_col="equity_ret_T_plus_5")
