"""Unit tests for coval_stafford_instrument computational logic."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cds_equity_bondflow_iv.coval_stafford_instrument import (
    compute_fund_monthly_flows,
    compute_lagged_ownership_share,
)


def _make_tna_panel(n_funds: int = 3, n_months: int = 12, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for fund in range(n_funds):
        tna = 100.0
        for m in range(n_months):
            ret = rng.normal(0.005, 0.03)
            tna = tna * (1 + ret) + rng.normal(0, 2)
            rows.append({
                "crsp_fundno": f"FUND{fund:03d}",
                "dt": pd.Timestamp("2020-01-01") + pd.DateOffset(months=m),
                "tna_million": tna,
                "monthly_return": ret,
            })
    return pd.DataFrame(rows)


def test_compute_fund_monthly_flows_basic():
    """First month per fund should have NaN flow (no lag)."""
    panel = _make_tna_panel(n_funds=3, n_months=6)
    flows = compute_fund_monthly_flows(panel)
    first_month_per_fund = flows.groupby("crsp_fundno").head(1)
    assert first_month_per_fund["flow_pct"].isna().all()


def test_compute_fund_monthly_flows_redemption_non_negative():
    """redeem = max(-flow, 0) must be >= 0 always."""
    panel = _make_tna_panel(n_funds=3, n_months=6, seed=7)
    flows = compute_fund_monthly_flows(panel)
    assert (flows["redeem"].dropna() >= 0).all()


def test_compute_fund_monthly_flows_redemption_only_negative_flow():
    """redeem > 0 iff flow_pct < 0."""
    panel = _make_tna_panel(n_funds=3, n_months=6)
    flows = compute_fund_monthly_flows(panel)
    f = flows.dropna(subset=["flow_pct"])
    assert ((f["redeem"] > 0) == (f["flow_pct"] < 0)).all()


def test_compute_lagged_ownership_share_sums_to_one_within_portfolio():
    """For a single portfolio on a single report_dt, sum of own_share over
    issuers equals 1 (after normalizing by port_tna_proxy)."""
    rows = [
        {"crsp_portno": "P1", "report_dt": pd.Timestamp("2020-01-31"),
         "issuer_cusip6": "AAAA00", "market_val_usd": 500.0,
         "percent_tna": 25.0, "bond_cusip": "AAAA001AB"},
        {"crsp_portno": "P1", "report_dt": pd.Timestamp("2020-01-31"),
         "issuer_cusip6": "BBBB00", "market_val_usd": 1500.0,
         "percent_tna": 75.0, "bond_cusip": "BBBB001AB"},
    ]
    h = pd.DataFrame(rows)
    tna_ret = _make_tna_panel(n_funds=2, n_months=3)
    out = compute_lagged_ownership_share(h, tna_ret)
    p1_total_share = out[out["crsp_portno"] == "P1"]["own_share"].sum()
    assert abs(p1_total_share - 1.0) < 1e-9


def test_compute_lagged_ownership_share_year_month_format():
    """report_year_month follows YYYY-MM format."""
    rows = [{"crsp_portno": "P1", "report_dt": pd.Timestamp("2020-03-31"),
             "issuer_cusip6": "AAAA00", "market_val_usd": 1000.0,
             "percent_tna": 100.0, "bond_cusip": "AAAA001AB"}]
    h = pd.DataFrame(rows)
    tna_ret = _make_tna_panel(n_funds=1, n_months=3)
    out = compute_lagged_ownership_share(h, tna_ret)
    assert out["report_year_month"].iloc[0] == "2020-03"
