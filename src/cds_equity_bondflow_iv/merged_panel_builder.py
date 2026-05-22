"""Merge CDS firm-day panel + Coval-Stafford IV + equity returns + GICS sector.

Output: data/cache/merged_iv_panel.parquet — one row per (issuer_cusip6, dt)
    with columns:
        - markit_ticker, issuer_cusip6, dt, year_month
        - parspread (CDS 5Y mid), delta_cds (1-day change in bp)
        - shock_raw (Coval-Stafford lag-1month redemption-driven shock)
        - gsector / ggroup / gsubind (GICS classification)
        - equity_ret_T_plus_1..5 (forward cumulative log return)

dedup-by-default per (issuer_cusip6, dt) — F6 Lock A enforced (CLAUDE.md).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "cache"


def build_merged_panel(persist: bool = True) -> dict:
    """Merge all components for IV2SLS Stage 1 + Stage 2."""
    paths = {
        "cds_firm_day": CACHE_DIR / "cds_firm_day.parquet",
        "bridge": CACHE_DIR / "ticker_to_issuer_cusip6.parquet",
        "iv": CACHE_DIR / "coval_stafford_iv.parquet",
        "equity": CACHE_DIR / "equity_returns_panel.parquet",
    }
    missing = [k for k, p in paths.items() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing caches: {missing}")

    print("[1/5] Loading cds_firm_day...", flush=True)
    cds = pd.read_parquet(paths["cds_firm_day"])
    cds["dt"] = pd.to_datetime(cds["dt"])

    print("[2/5] Loading ticker bridge...", flush=True)
    bridge = pd.read_parquet(paths["bridge"])
    bridge_min = bridge[["markit_ticker", "issuer_cusip6", "gsector", "ggroup",
                          "gsubind", "match_method"]].drop_duplicates("markit_ticker")

    print("[3/5] Loading Coval-Stafford IV...", flush=True)
    iv = pd.read_parquet(paths["iv"])

    print("[4/5] Loading equity returns panel...", flush=True)
    eq = pd.read_parquet(paths["equity"])
    eq["dt"] = pd.to_datetime(eq["dt"])

    print("[5/5] Merging panels...", flush=True)
    # 1) attach issuer_cusip6 + GICS to CDS firm-day
    cds = cds.merge(bridge_min, left_on="ticker", right_on="markit_ticker", how="left")

    # 2) compute delta_cds (1d change in bp; parspread is in decimal, *10000 = bp)
    cds = cds.sort_values(["ticker", "dt"]).reset_index(drop=True)
    cds["parspread_bp"] = cds["parspread"].astype(float) * 10000.0
    cds["delta_cds"] = cds.groupby("ticker")["parspread_bp"].diff()
    cds["year_month"] = cds["dt"].dt.to_period("M").astype(str)

    # 3) attach Coval-Stafford IV (issuer_cusip6, year_month) — lagged 1 month
    iv["year_month"] = iv["year_month"].astype(str)
    iv_lag = iv.copy()
    iv_lag["year_month_use"] = (
        pd.to_datetime(iv_lag["year_month"]).add(pd.offsets.MonthBegin(1))
        .dt.to_period("M").astype(str)
    )
    merged = cds.merge(
        iv_lag[["issuer_cusip6", "year_month_use", "shock_raw",
                 "total_committed_usd", "mean_redeem"]],
        left_on=["issuer_cusip6", "year_month"],
        right_on=["issuer_cusip6", "year_month_use"],
        how="left",
    )

    # 4) attach equity returns
    merged = merged.merge(
        eq[["issuer_cusip6", "dt", "equity_ret_T_plus_1", "equity_ret_T_plus_2",
            "equity_ret_T_plus_3", "equity_ret_T_plus_4", "equity_ret_T_plus_5"]],
        on=["issuer_cusip6", "dt"], how="left",
    )

    # 5) dedup by (issuer_cusip6, dt) — F6 Lock A
    pre_dedup_n = len(merged)
    merged = merged.dropna(subset=["issuer_cusip6"]).drop_duplicates(
        subset=["issuer_cusip6", "dt"], keep="first"
    ).reset_index(drop=True)

    summary = {
        "n_rows_pre_dedup": int(pre_dedup_n),
        "n_rows_post_dedup": int(len(merged)),
        "n_unique_issuer_cusip6": int(merged["issuer_cusip6"].nunique()),
        "n_unique_dt": int(merged["dt"].nunique()),
        "n_rows_with_delta_cds": int(merged["delta_cds"].notna().sum()),
        "n_rows_with_shock_raw": int(merged["shock_raw"].notna().sum()),
        "n_rows_with_equity_T5": int(merged["equity_ret_T_plus_5"].notna().sum()),
        "n_rows_with_gsector": int(merged["gsector"].notna().sum()),
        "complete_iv_rows": int(
            merged[["delta_cds", "shock_raw", "equity_ret_T_plus_5",
                    "gsector"]].notna().all(axis=1).sum()
        ),
        "min_dt": str(merged["dt"].min()),
        "max_dt": str(merged["dt"].max()),
    }

    if persist:
        merged.to_parquet(CACHE_DIR / "merged_iv_panel.parquet", index=False)
        with open(CACHE_DIR / "merged_iv_panel_summary.json", "w",
                  encoding="utf-8") as fp:
            json.dump(summary, fp, indent=2, default=str)

    return summary


if __name__ == "__main__":
    print("Building merged IV panel...")
    s = build_merged_panel(persist=True)
    print(json.dumps(s, indent=2, default=str))
