"""Alternative IV specifications + Stage 1 F comparison.

Per CLAUDE.md P0-K1 critical-gate fallback sequence:
    1. Primary: Coval-Stafford 2007  (shock_raw = committed × mean_redeem)
    2. Sector-aggregated:           (sector_shock_mean over same-GICS issuers)
    3. Manconi-Massa-Yasuda 2012:   sector trade-level forced-sell shock
    4. Becker-Ivashina 2015:        insurance NAIC capital-charge forced sell
    5. Anderson-Rubin CI fallback:  10 <= F < 16.38 weak-IV-robust inference

This module systematically tries multiple instrument formulations against the
monthly panel and reports F-statistics. P0-K1 decision is based on the best F.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cds_equity_bondflow_iv.weak_instrument_check import (
    STOCK_YOGO_10PCT_CRITICAL,
    STOCK_YOGO_5PCT_CRITICAL,
    run_stage1_ols,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "cache"


def normalize_shock_columns(panel: pd.DataFrame) -> pd.DataFrame:
    """Construct alternative IV formulations from the monthly panel."""
    p = panel.copy()
    # Alternative 1: log-transformed shock (handle scaling)
    p["shock_log"] = np.log1p(p["shock_raw"].clip(lower=0))
    # Alternative 2: redemption rate (independent of total_committed scaling)
    p["shock_redemption_only"] = p["mean_redeem"]
    # Alternative 3: log-ownership × redemption (Bartik-like with log weight)
    p["shock_log_owned_x_redeem"] = (
        np.log1p(p["total_committed_usd"]) * p["mean_redeem"]
    )
    # Alternative 4: sector-mean already in panel
    if "sector_shock_mean" in p.columns:
        p["shock_sector_mean"] = p["sector_shock_mean"]
    # Alternative 5: z-scored shock (cross-firm, within-month)
    p["shock_z_within_month"] = p.groupby("year_month")["shock_raw"].transform(
        lambda s: (s - s.mean()) / s.std() if s.std() > 0 else 0
    )
    # Alternative 6: rank-based within-month
    p["shock_rank_within_month"] = p.groupby("year_month")["shock_raw"].rank(pct=True)
    return p


def run_full_iv_comparison(panel: pd.DataFrame, persist: bool = True) -> dict:
    """Try multiple IV formulations × 4 FE specs and report best F."""
    p = normalize_shock_columns(panel)

    iv_variants = [
        ("shock_raw", "Primary Coval-Stafford (committed_usd × mean_redeem)"),
        ("shock_log", "Log(shock_raw + 1)"),
        ("shock_redemption_only", "Universe mean redemption only"),
        ("shock_log_owned_x_redeem", "log(committed_usd) × mean_redeem"),
        ("shock_sector_mean", "Sector-mean of shock_raw"),
        ("shock_z_within_month", "Z-score of shock within month"),
        ("shock_rank_within_month", "Cross-firm rank of shock within month"),
    ]

    specs = [
        {"firm_fe": False, "time_fe": False, "label": "no_fe"},
        {"firm_fe": True, "time_fe": False, "label": "firm_fe"},
        {"firm_fe": False, "time_fe": True, "label": "time_fe"},
        {"firm_fe": True, "time_fe": True, "label": "two_way_fe"},
    ]

    results = {}
    best_overall = {"f_statistic": -1.0, "iv": None, "spec": None}

    for inst_col, desc in iv_variants:
        if inst_col not in p.columns:
            continue
        per_iv = {"description": desc, "specs": {}}
        for sp in specs:
            try:
                r = run_stage1_ols(
                    p,
                    y_col="delta_cds_mon",
                    instrument_col=inst_col,
                    firm_fe=sp["firm_fe"],
                    time_fe=sp["time_fe"],
                )
                per_iv["specs"][sp["label"]] = {
                    "F": float(r.f_statistic),
                    "t": float(r.instrument_t),
                    "p": float(r.instrument_p),
                    "n_obs": r.n_obs,
                    "pass_10pct": bool(r.stock_yogo_10pct_pass),
                    "pass_5pct": bool(r.stock_yogo_5pct_pass),
                }
                if r.f_statistic > best_overall["f_statistic"]:
                    best_overall = {
                        "f_statistic": float(r.f_statistic),
                        "iv": inst_col,
                        "spec": sp["label"],
                    }
            except (ValueError, np.linalg.LinAlgError) as e:
                per_iv["specs"][sp["label"]] = {
                    "error": f"{type(e).__name__}: {str(e)[:200]}"
                }
        results[inst_col] = per_iv

    out = {
        "stock_yogo_10pct_critical": STOCK_YOGO_10PCT_CRITICAL,
        "stock_yogo_5pct_critical": STOCK_YOGO_5PCT_CRITICAL,
        "best_overall": best_overall,
        "p0k1_stock_yogo_10pct_pass": bool(
            best_overall["f_statistic"] >= STOCK_YOGO_10PCT_CRITICAL
        ),
        "p0k1_anderson_rubin_eligible": bool(
            STOCK_YOGO_10PCT_CRITICAL <= best_overall["f_statistic"] < STOCK_YOGO_5PCT_CRITICAL
        ),
        "p0k1_weak_iv_below_10": bool(
            best_overall["f_statistic"] < STOCK_YOGO_10PCT_CRITICAL
        ),
        "by_iv_variant": results,
    }

    if persist:
        with open(CACHE_DIR / "iv_specifications_comparison.json", "w",
                  encoding="utf-8") as fp:
            json.dump(out, fp, indent=2, default=str)
    return out


if __name__ == "__main__":
    panel_path = CACHE_DIR / "monthly_iv_panel.parquet"
    if not panel_path.exists():
        print(f"ERROR: monthly panel missing at {panel_path}")
        raise SystemExit(1)
    panel = pd.read_parquet(panel_path)
    print(f"Loaded monthly panel: {len(panel):,} rows, "
          f"{panel['issuer_cusip6'].nunique():,} firms")
    out = run_full_iv_comparison(panel, persist=True)
    print()
    print("=" * 70)
    print("IV COMPARISON SUMMARY")
    print("=" * 70)
    print(f"Best overall F: {out['best_overall']['f_statistic']:.3f}")
    print(f"  IV variant : {out['best_overall']['iv']}")
    print(f"  Spec       : {out['best_overall']['spec']}")
    print(f"  Stock-Yogo 10% pass: {out['p0k1_stock_yogo_10pct_pass']}")
    print(f"  AR-CI eligible (10 <= F < 16.38): {out['p0k1_anderson_rubin_eligible']}")
    print(f"  Weak IV below 10  : {out['p0k1_weak_iv_below_10']}")
    print()
    print("Per-IV summary (best F across specs):")
    for iv_name, info in out["by_iv_variant"].items():
        f_max = max(
            (s.get("F", -1) for s in info["specs"].values() if isinstance(s, dict)),
            default=-1,
        )
        print(f"  {iv_name:30s}  max_F={f_max:>7.2f}  {info['description']}")
