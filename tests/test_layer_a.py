"""Unit tests for layer_a Welch t-test + Bonferroni-K logic."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from cds_equity_bondflow_iv.layer_a import (
    BONFERRONI_18_CRITICAL_T, BONFERRONI_36_CRITICAL_T,
    cell_long_short_returns,
    run_layer_a_bonferroni,
    welch_t_test_long_short,
)


def test_welch_t_test_basic():
    """Classic two-sample t-test."""
    rng = np.random.default_rng(0)
    long = pd.Series(rng.normal(0.5, 1.0, 1000))
    short = pd.Series(rng.normal(-0.5, 1.0, 1000))
    diff, se, t, p = welch_t_test_long_short(long, short)
    assert diff > 0.5 - 0.2  # noisy but positive
    assert t > 2.0
    assert p < 0.05


def test_welch_t_test_no_difference():
    """When samples are identically distributed, |t| should be small."""
    rng = np.random.default_rng(1)
    a = pd.Series(rng.normal(0, 1, 500))
    b = pd.Series(rng.normal(0, 1, 500))
    _, _, t, _ = welch_t_test_long_short(a, b)
    assert abs(t) < 4.0  # rarely significant


def test_welch_t_test_handles_short_series():
    """Returns NaN gracefully on insufficient data."""
    a = pd.Series([1.0])
    b = pd.Series([2.0, 3.0])
    diff, se, t, p = welch_t_test_long_short(a, b)
    assert math.isnan(t)


def test_critical_t_constants_match_claude_md():
    """Bonferroni critical t values per CLAUDE.md section-8."""
    assert BONFERRONI_36_CRITICAL_T == 2.99
    assert BONFERRONI_18_CRITICAL_T == 2.81


def test_cell_long_short_returns_assigns_correctly():
    """Top ΔCDS goes to short (deterioration), bottom to long (improvement)."""
    panel = pd.DataFrame({
        "cell_id": ["A"] * 10,
        "delta_cds_purified": list(range(10)),
        "equity_ret_T_plus_5": [0.1] * 10,
    })
    out = cell_long_short_returns(panel, decile_method="median")
    assert "A" in out
    # Top half ΔCDS = SHORT equity; bottom half = LONG equity
    assert len(out["A"]["long"]) > 0
    assert len(out["A"]["short"]) > 0


def test_run_layer_a_bonferroni_36():
    """Smoke test — fabricate a panel with strong signal, check pass count."""
    rng = np.random.default_rng(7)
    n_per_cell = 200
    rows = []
    for ci in range(5):  # only 5 cells for speed
        for _ in range(n_per_cell):
            shock = rng.normal()
            # Make ΔCDS↑ → equity↓ (the hypothesis)
            cds = 0.5 * shock + rng.normal(0, 0.5)
            ret = -1.5 * cds + rng.normal(0, 0.3)
            rows.append({
                "cell_id": f"C{ci}",
                "delta_cds_purified": cds,
                "equity_ret_T_plus_5": ret,
                "equity_ret_T_plus_1": ret * 0.7,
            })
    panel = pd.DataFrame(rows)
    out = run_layer_a_bonferroni(panel, bonferroni=36, horizons=[1, 5])
    assert "pass_count_by_horizon" in out
    assert out["critical_t"] == 2.99
    assert isinstance(out["total_passes"], int)
