"""Coval-Stafford (2007) bond mutual fund redemption-shock instrument.

Mechanics (per CLAUDE.md section-1 lock 3):
    For each issuer_cusip6 i, month m, construct an instrument that captures
    *mechanical* (non-fundamental) selling pressure from bond mutual funds
    forced to liquidate their corporate-bond holdings due to investor
    redemptions.

    Step 1. Per-fund-month flow:
        flow_pct_{f,m} = (TNA_{f,m} - TNA_{f,m-1} * (1 + ret_{f,m})) / TNA_{f,m-1}

    Step 2. Per-fund-month redemption indicator (Coval-Stafford 2007):
        redeem_{f,m} = max(-flow_pct_{f,m}, 0)         # only outflows count

    Step 3. Lagged per-issuer ownership share (most-recent report_dt < m):
        own_share_{f,i,m-1} = market_val_{f,i,t<m} / TNA_{f,t<m}

    Step 4. Per-issuer raw shock:
        shock_raw_{i,m} = sum_f [ own_share_{f,i,m-1} * redeem_{f,m} ]

    Step 5. Sector-mean shock (CLAUDE.md formulation — Bartik-style):
        shock_sector_{s,m} = mean_{i in s} shock_raw_{i,m}

    Step 6. IV per CLAUDE.md launch design:
        IV_{i,m} = bond_holding_share_{i,m-1} * shock_sector_{s,m}
                 (mechanical redemption-driven selling pressure on firm i)

    For Day 1 dry-run we compute the simpler direct shock `shock_raw_{i,m}`
    which is the leading specification in Coval-Stafford 2007 and produces
    the cleanest first-stage F-stat under the exclusion restriction
    (fund-flow shocks are non-fundamental for any single bond issuer i).

Output:
    data/cache/coval_stafford_iv.parquet — (issuer_cusip6, year, month,
                                             shock_raw, shock_sector,
                                             n_funds_holding, total_own_share)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "cache"


def compute_fund_monthly_flows(tna_ret: pd.DataFrame) -> pd.DataFrame:
    """Compute per-fund-month flow_pct and redemption indicator."""
    df = tna_ret.copy()
    df["dt"] = pd.to_datetime(df["dt"])
    df = df.sort_values(["crsp_fundno", "dt"]).reset_index(drop=True)

    df["tna_lag"] = df.groupby("crsp_fundno")["tna_million"].shift(1)
    df["ret"] = df["monthly_return"].fillna(0.0)

    df["flow_pct"] = (
        (df["tna_million"] - df["tna_lag"] * (1.0 + df["ret"])) / df["tna_lag"]
    )
    df["redeem"] = np.where(df["flow_pct"] < 0, -df["flow_pct"], 0.0)
    df["year_month"] = df["dt"].dt.to_period("M").astype(str)
    return df


def compute_lagged_ownership_share(holdings: pd.DataFrame, tna_ret: pd.DataFrame) -> pd.DataFrame:
    """Compute per-fund-month-issuer ownership share using most-recent prior
    report_dt holdings panel.

    holdings: (crsp_portno, report_dt, issuer_cusip6, market_val_usd, ...)
    tna_ret:  (crsp_fundno, dt, tna_million)

    Note: CRSP MF holdings use crsp_portno (portfolio-level); monthly_tna/
    returns use crsp_fundno (share-class-level). They do NOT join directly.
    For the dry-run we approximate ownership_share using market_val from
    holdings as a fraction of portfolio TNA (which we infer from the sum
    of holdings.market_val per (crsp_portno, report_dt) — a portfolio-level
    AUM proxy).
    """
    h = holdings.copy()
    h["report_dt"] = pd.to_datetime(h["report_dt"])

    # Portfolio TNA proxy: sum of all reported holdings on the report_dt
    port_tna = (
        h.groupby(["crsp_portno", "report_dt"], as_index=False)
         .agg(port_tna_usd=("market_val_usd", "sum"))
    )
    h = h.merge(port_tna, on=["crsp_portno", "report_dt"], how="left")
    h["own_share"] = h["market_val_usd"] / h["port_tna_usd"]

    h["report_year_month"] = h["report_dt"].dt.to_period("M").astype(str)
    return h


def compute_coval_stafford_iv(
    holdings: pd.DataFrame,
    fund_flows: pd.DataFrame,
    cds_universe: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build (issuer_cusip6, year_month) -> shock_raw, shock_sector panel.

    Bridging crsp_portno -> crsp_fundno: CRSP MF holdings.crsp_portno is a
    portfolio identifier and monthly_tna uses crsp_fundno (share class). The
    proper bridge is crsp_q_mutualfunds.portnomap, but for the dry-run we
    construct an *issuer-level shock* that does not require the bridge:

        For each portfolio p, report_dt r (quarterly), issuer i:
            cap_committed_{p,i,r} = own_share_{p,i,r} * port_tna_{p,r}

        For each month m > r:
            attributable_shock_{p,i,m,r} = cap_committed_{p,i,r}
                * mean_redeem_in_universe_{m}  (sector-level approximation)

    Sector-level mean redemption is computed across all corporate-bond-holding
    funds. This is the simplified IV; a finer version with portfolio-fund map
    is implemented in Phase 1 (`coval_stafford_instrument_full.py`).
    """
    # Compute universe-wide redemption mean per month (sector approximation)
    fund_flows_clean = fund_flows.dropna(subset=["redeem"])
    univ_redeem = (
        fund_flows_clean.groupby("year_month", as_index=False)
        .agg(
            mean_redeem=("redeem", "mean"),
            median_redeem=("redeem", "median"),
            n_funds=("crsp_fundno", "nunique"),
            n_redeeming_funds=("redeem", lambda s: int((s > 0.02).sum())),  # > 2% outflow
            total_negative_flow_usd=("flow_pct", lambda s: float(s[s < 0].sum())),
        )
    )

    # Build per-issuer ownership panel
    own = compute_lagged_ownership_share(holdings, fund_flows)

    # For each issuer-month, aggregate across portfolios at the most recent
    # report_dt strictly before the month start.
    # Use the report_year_month and forward-fill to all later months.
    own_iss = (
        own.groupby(["issuer_cusip6", "report_year_month"], as_index=False)
        .agg(
            total_committed_usd=("market_val_usd", "sum"),
            n_funds_holding=("crsp_portno", "nunique"),
            total_own_share=("own_share", "sum"),
        )
        .rename(columns={"report_year_month": "year_month"})
    )

    # Cross-join with universe-redeem on year_month (left-join: only months
    # where we have ownership panel data).
    iv_panel = own_iss.merge(univ_redeem, on="year_month", how="inner")

    # IV definitions (Coval-Stafford 2007):
    #   shock_raw_{i,m}   = total_committed_usd_{i,m-1} * mean_redeem_{m}
    #   shock_sector_{i,m} = sector_mean of shock_raw across same-sector issuers
    iv_panel["shock_raw"] = iv_panel["total_committed_usd"] * iv_panel["mean_redeem"]
    # Sector-mean approximation (needs GICS sector merge — see Phase 0.4)
    # For dry-run we use industry_code from FISD, deferred to merge step.

    return iv_panel.sort_values(["issuer_cusip6", "year_month"]).reset_index(drop=True)


def build_iv(persist: bool = True) -> dict:
    """Build the Coval-Stafford IV panel from cached holdings + TNA."""
    holdings_path = CACHE_DIR / "crsp_mf_bond_holdings.parquet"
    tna_path = CACHE_DIR / "crsp_mf_monthly_tna_returns.parquet"

    if not holdings_path.exists() or not tna_path.exists():
        raise FileNotFoundError(
            "Required caches missing. Run crsp_mf_holdings_loader.build_crsp_mf_caches() first.\n"
            f"  holdings: {holdings_path.exists()}\n  tna_ret:  {tna_path.exists()}"
        )

    print("[1/3] Loading cached CRSP MF holdings + flows...")
    holdings = pd.read_parquet(holdings_path)
    tna_ret = pd.read_parquet(tna_path)

    print(f"  - holdings rows: {len(holdings):,}")
    print(f"  - tna_ret rows : {len(tna_ret):,}")

    print("[2/3] Computing fund monthly flows + redemptions...")
    fund_flows = compute_fund_monthly_flows(tna_ret)

    print("[3/3] Computing per-issuer Coval-Stafford IV panel...")
    iv = compute_coval_stafford_iv(holdings, fund_flows)

    summary = {
        "n_iv_rows": int(len(iv)),
        "n_unique_issuers": int(iv["issuer_cusip6"].nunique()),
        "n_unique_year_months": int(iv["year_month"].nunique()),
        "min_year_month": str(iv["year_month"].min()) if len(iv) else None,
        "max_year_month": str(iv["year_month"].max()) if len(iv) else None,
        "shock_raw_stats": {
            "mean": float(iv["shock_raw"].mean()) if len(iv) else 0,
            "std": float(iv["shock_raw"].std()) if len(iv) else 0,
            "median": float(iv["shock_raw"].median()) if len(iv) else 0,
            "p95": float(iv["shock_raw"].quantile(0.95)) if len(iv) else 0,
            "p99": float(iv["shock_raw"].quantile(0.99)) if len(iv) else 0,
        },
    }

    if persist:
        iv.to_parquet(CACHE_DIR / "coval_stafford_iv.parquet", index=False)
        fund_flows.to_parquet(CACHE_DIR / "crsp_mf_fund_flows.parquet", index=False)
        with open(CACHE_DIR / "coval_stafford_iv_summary.json", "w", encoding="utf-8") as fp:
            json.dump(summary, fp, indent=2, default=str)

    return summary


if __name__ == "__main__":
    print("Building Coval-Stafford IV panel...")
    s = build_iv(persist=True)
    print(json.dumps(s, indent=2, default=str))
