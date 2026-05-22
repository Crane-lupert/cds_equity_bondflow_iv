"""Unit tests for pair_sufficiency_check module."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cds_equity_bondflow_iv.pair_sufficiency_check import (
    assign_quintiles,
    build_cell_assignments,
    check_pair_sufficiency,
)


def test_assign_quintiles_basic():
    """quintile labels span 1..4 for n_bins=4."""
    s = pd.Series(range(100))
    out = assign_quintiles(s, n_bins=4)
    unique = sorted(out.dropna().unique().tolist())
    assert unique == [1.0, 2.0, 3.0, 4.0]


def test_assign_quintiles_handles_nan():
    """NaN inputs preserved as NaN outputs."""
    s = pd.Series([1, 2, np.nan, 3, 4, np.nan, 5])
    out = assign_quintiles(s, n_bins=2)
    assert pd.isna(out.iloc[2])
    assert pd.isna(out.iloc[5])


def test_build_cell_assignments_36():
    """3 sectors x 4 CDS x 3 flow = 36 unique cells maximum."""
    rng = np.random.default_rng(0)
    n = 1200
    panel = pd.DataFrame({
        "issuer_cusip6": [f"F{i:04d}" for i in range(n)],
        "exec_dt": pd.date_range("2020-01-01", periods=n, freq="D"),
        "gics_sector_bucket": rng.choice(["Fin", "Ind", "Tech"], n),
        "delta_cds_purified": rng.standard_normal(n),
        "shock_raw": rng.standard_normal(n),
    })
    out = build_cell_assignments(panel, bonferroni=36)
    n_cells = out["cell_id"].nunique()
    assert n_cells > 0
    assert n_cells <= 36


def test_pair_sufficiency_pass_when_ample():
    """Panel with 60K firm-day tuples passes P0-K3 n_pair >= 50K."""
    rng = np.random.default_rng(0)
    n = 60_000
    panel = pd.DataFrame({
        "issuer_cusip6": np.repeat([f"F{i:04d}" for i in range(60)], 1000),
        "exec_dt": list(pd.date_range("2002-01-01", periods=1000, freq="D")) * 60,
        "gics_sector_bucket": rng.choice(["Fin", "Ind", "Tech"], n),
        "delta_cds_purified": rng.standard_normal(n),
        "shock_raw": rng.standard_normal(n),
    })
    r = check_pair_sufficiency(panel, persist=False)
    assert r["n_firm_day_tuples_dedup"] >= 50_000
    assert r["p0k3_n_pair_pass"] is True


def test_pair_sufficiency_fail_when_thin():
    """Panel with 1K firm-day tuples fails P0-K3 n_pair >= 50K."""
    rng = np.random.default_rng(0)
    n = 1000
    panel = pd.DataFrame({
        "issuer_cusip6": [f"F{i:04d}" for i in range(n)],
        "exec_dt": pd.date_range("2020-01-01", periods=n, freq="D"),
        "gics_sector_bucket": rng.choice(["Fin", "Ind", "Tech"], n),
        "delta_cds_purified": rng.standard_normal(n),
        "shock_raw": rng.standard_normal(n),
    })
    r = check_pair_sufficiency(panel, persist=False)
    assert r["n_firm_day_tuples_dedup"] < 50_000
    assert r["p0k3_n_pair_pass"] is False
