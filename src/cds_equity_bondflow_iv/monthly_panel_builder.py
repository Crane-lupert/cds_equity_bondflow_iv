"""Aggregate merged daily panel to (issuer_cusip6, year_month) monthly panel.

Coval-Stafford 2007 IV operates at monthly frequency (matches CRSP MF holdings
quarterly reporting + monthly TNA/returns). Daily ΔCDS adds intra-month noise
that dilutes Stage 1 F-statistic without adding identifying information.

Monthly aggregation:
    parspread_eom    = last(parspread) in month
    delta_cds_mon    = parspread_eom_{m} - parspread_eom_{m-1}  (in bp)
    equity_ret_T1m   = forward 1-month log return
    equity_ret_T2m   = forward 2-month log return
    ...
    equity_ret_T5m   = forward 5-month log return

Output:
    data/cache/monthly_iv_panel.parquet
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "cache"


def build_monthly_panel(persist: bool = True) -> dict:
    """Aggregate the daily merged panel to monthly frequency."""
    merged_path = CACHE_DIR / "merged_iv_panel.parquet"
    if not merged_path.exists():
        raise FileNotFoundError(f"missing {merged_path}; run merged_panel_builder first")

    df = pd.read_parquet(merged_path)
    df["dt"] = pd.to_datetime(df["dt"])
    df["year_month"] = df["dt"].dt.to_period("M").astype(str)

    # End-of-month CDS spread per (issuer_cusip6, month)
    df = df.sort_values(["issuer_cusip6", "dt"]).reset_index(drop=True)
    eom = (
        df.groupby(["issuer_cusip6", "year_month"], as_index=False)
        .agg(
            parspread_eom_bp=("parspread_bp", "last"),
            dt_eom=("dt", "max"),
            gsector=("gsector", "first"),
            ggroup=("ggroup", "first"),
            gsubind=("gsubind", "first"),
            markit_ticker=("markit_ticker", "first"),
            ret_d_count=("equity_ret_T_plus_1", "count"),
        )
    )

    # Monthly ΔCDS
    eom = eom.sort_values(["issuer_cusip6", "year_month"]).reset_index(drop=True)
    eom["delta_cds_mon"] = (
        eom.groupby("issuer_cusip6")["parspread_eom_bp"].diff()
    )

    # Compute monthly cumulative log equity return per (issuer_cusip6, month).
    # Read equity_returns_panel directly (merged panel doesn't carry ret_d).
    eq_path = CACHE_DIR / "equity_returns_panel.parquet"
    eq = pd.read_parquet(eq_path, columns=["issuer_cusip6", "dt", "ret_d"])
    eq["dt"] = pd.to_datetime(eq["dt"])
    eq["year_month"] = eq["dt"].dt.to_period("M").astype(str)
    eq["log_ret_d"] = np.log1p(eq["ret_d"].astype(float))
    monthly_logret = (
        eq.dropna(subset=["log_ret_d"])
        .groupby(["issuer_cusip6", "year_month"], as_index=False)
        .agg(mo_logret=("log_ret_d", "sum"))
    )
    eom = eom.merge(monthly_logret, on=["issuer_cusip6", "year_month"], how="left")

    # Forward h-month cumulative log returns
    eom = eom.sort_values(["issuer_cusip6", "year_month"]).reset_index(drop=True)
    for h in (1, 2, 3, 4, 5):
        eom[f"equity_ret_T_plus_{h}m"] = (
            eom.groupby("issuer_cusip6")["mo_logret"]
            .transform(lambda s: s.rolling(window=h, min_periods=h).sum().shift(-h))
        )

    # Attach Coval-Stafford IV (lagged 1 month)
    iv_path = CACHE_DIR / "coval_stafford_iv.parquet"
    iv = pd.read_parquet(iv_path)
    iv["year_month"] = iv["year_month"].astype(str)
    iv["year_month_use"] = (
        pd.to_datetime(iv["year_month"]).add(pd.offsets.MonthBegin(1))
        .dt.to_period("M").astype(str)
    )
    eom = eom.merge(
        iv[["issuer_cusip6", "year_month_use", "shock_raw",
            "total_committed_usd", "mean_redeem", "n_funds_holding"]],
        left_on=["issuer_cusip6", "year_month"],
        right_on=["issuer_cusip6", "year_month_use"],
        how="left",
    )

    # Add sector-mean redemption shock (sector-specific Bartik)
    eom = eom.dropna(subset=["gsector"]).copy()
    sec_avg = (
        eom.dropna(subset=["shock_raw"])
        .groupby(["gsector", "year_month"], as_index=False)
        .agg(sector_shock_mean=("shock_raw", "mean"))
    )
    eom = eom.merge(sec_avg, on=["gsector", "year_month"], how="left")

    summary = {
        "n_rows": int(len(eom)),
        "n_unique_issuer_cusip6": int(eom["issuer_cusip6"].nunique()),
        "n_unique_months": int(eom["year_month"].nunique()),
        "min_month": str(eom["year_month"].min()),
        "max_month": str(eom["year_month"].max()),
        "n_with_delta_cds_mon": int(eom["delta_cds_mon"].notna().sum()),
        "n_with_shock_raw": int(eom["shock_raw"].notna().sum()),
        "n_with_sector_shock_mean": int(eom["sector_shock_mean"].notna().sum()),
        "n_with_equity_T5m": int(eom["equity_ret_T_plus_5m"].notna().sum()),
        "complete_iv_rows": int(
            eom[["delta_cds_mon", "shock_raw", "equity_ret_T_plus_5m",
                 "gsector"]].notna().all(axis=1).sum()
        ),
    }

    if persist:
        eom.to_parquet(CACHE_DIR / "monthly_iv_panel.parquet", index=False)
        with open(CACHE_DIR / "monthly_iv_panel_summary.json", "w",
                  encoding="utf-8") as fp:
            json.dump(summary, fp, indent=2, default=str)
    return summary


if __name__ == "__main__":
    print("Building monthly IV panel from daily merged panel...")
    s = build_monthly_panel(persist=True)
    print(json.dumps(s, indent=2, default=str))
