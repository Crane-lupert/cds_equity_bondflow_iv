"""Phase 1 Layer A — cross-section CAR computation + Bonferroni-K cell tests.

Per CLAUDE.md section-4 Step 1.5 and 1.6:
    Cells (Bonferroni-36 primary) = 3 GICS sector × 4 CDS-spread-quintile × 3
    bond-flow-shock-tier.

    Within each cell, sort observations by delta_cds_purified (Stage-1
    residual). Long = bottom decile (credit improvement), short = top decile
    (credit deterioration). Welch's t-test on (long_return - short_return).

    Bonferroni-36 critical |t| ≈ 2.99 at α=0.05 two-sided.
    Pass-count threshold ≥ 5 → Layer A PASS at that horizon (across all
    horizons collectively, ≥ 5 of 36*5 = 180 cell-horizon pairs).

Outputs:
    data/cache/phase1_layer_a_cells.parquet
    data/cache/phase1_layer_a_summary.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cds_equity_bondflow_iv.layer_a import (
    BONFERRONI_36_CRITICAL_T,
    BONFERRONI_18_CRITICAL_T,
    BONFERRONI_36_PASS_MIN,
    BONFERRONI_18_PASS_MIN,
    welch_t_test_long_short,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "cache"


# GICS sector code -> 3-bucket mapping (CLAUDE.md section-1 lock 12: 3 GICS buckets)
# 10 Energy / 15 Materials / 20 Industrials / 55 Utilities / 60 Real Estate -> "industrials_yields"
# 25 Consumer Disc / 30 Consumer Staples / 35 Health Care                    -> "consumer"
# 40 Financials / 45 IT / 50 Comm Svc                                        -> "fin_tech"
GICS_3_BUCKETS = {
    "10": "industrials_yields", "15": "industrials_yields", "20": "industrials_yields",
    "55": "industrials_yields", "60": "industrials_yields",
    "25": "consumer", "30": "consumer", "35": "consumer",
    "40": "fin_tech", "45": "fin_tech", "50": "fin_tech",
}


def map_gics_to_3_buckets(gsector: pd.Series) -> pd.Series:
    return gsector.astype(str).map(GICS_3_BUCKETS).fillna("other")


def compute_delta_cds_purified(panel: pd.DataFrame) -> pd.DataFrame:
    """Stage-1 residualized ΔCDS = (delta_cds_mon) - (predicted from IV).

    Stage-1 OLS regression: delta_cds_mon = a + b*shock + firm_FE + resid
    The fitted value b*shock_demean is the "IV-component"; the residual is
    the "endogeneity-affected" remainder. The PURIFIED ΔCDS is the FITTED
    Stage-1 component (Coval-Stafford 2007 framing), which is then the
    causally-clean ΔCDS signal for Stage 2 outcome regression.
    """
    p = panel.copy()
    # Compute within-firm demeaned shock
    p["shock_lo_demean"] = p.groupby("issuer_cusip6")["shock_log_owned_x_redeem"].transform(
        lambda s: s - s.mean()
    )
    p["delta_cds_demean"] = p.groupby("issuer_cusip6")["delta_cds_mon"].transform(
        lambda s: s - s.mean()
    )
    # Run a single OLS via numpy for performance
    valid = p.dropna(subset=["shock_lo_demean", "delta_cds_demean"])
    x = valid["shock_lo_demean"].values
    y = valid["delta_cds_demean"].values
    b = float(np.dot(x, y) / np.dot(x, x)) if np.dot(x, x) > 0 else 0.0
    p["delta_cds_purified"] = p["shock_lo_demean"] * b
    return p


def assign_buckets(panel: pd.DataFrame) -> pd.DataFrame:
    """Assign each observation to 3-sector × 4-CDS-quintile × 3-flow-tier cell."""
    p = panel.copy()
    p["sector_bucket"] = map_gics_to_3_buckets(p["gsector"])

    # 4 quintiles of monthly ΔCDS-purified across the cross-section
    p["cds_q"] = pd.qcut(
        p["delta_cds_purified"], q=4, labels=["Q1_lo", "Q2", "Q3", "Q4_hi"],
        duplicates="drop",
    ).astype(str)

    # 3 tertiles of bond-flow shock (Coval-Stafford raw shock_log_owned_x_redeem)
    p["flow_t"] = pd.qcut(
        p["shock_log_owned_x_redeem"], q=3, labels=["F1_lo", "F2_mid", "F3_hi"],
        duplicates="drop",
    ).astype(str)

    p["cell_id"] = (
        p["sector_bucket"] + "|" + p["cds_q"] + "|" + p["flow_t"]
    )
    return p


def run_phase1_layer_a(persist: bool = True) -> dict:
    """Layer A Phase 1 cell-level Welch t-test on monthly panel."""
    panel_path = CACHE_DIR / "monthly_iv_panel.parquet"
    if not panel_path.exists():
        raise FileNotFoundError(f"monthly panel missing at {panel_path}")
    p = pd.read_parquet(panel_path)
    p["shock_log_owned_x_redeem"] = (
        np.log1p(p["total_committed_usd"]) * p["mean_redeem"]
    )
    p = compute_delta_cds_purified(p)
    p = p.dropna(subset=["delta_cds_purified", "gsector"])
    p = assign_buckets(p)

    # F6 Lock A dedup-by-default (already deduped in merged panel, but enforce)
    p = p.drop_duplicates(subset=["issuer_cusip6", "year_month"], keep="first")

    # Cell membership counts (Bonferroni-36 expected)
    cell_counts = p.groupby("cell_id").size()

    all_results: list[dict] = []
    pass_count_by_horizon: dict[int, int] = {}
    horizons = (1, 2, 3, 4, 5)

    critical_36 = BONFERRONI_36_CRITICAL_T
    critical_18 = BONFERRONI_18_CRITICAL_T

    for h in horizons:
        ret_col = f"equity_ret_T_plus_{h}m"
        if ret_col not in p.columns:
            continue
        n_pass_36 = 0
        n_pass_18 = 0
        for cell_id, g in p.groupby("cell_id"):
            x = g.dropna(subset=[ret_col, "delta_cds_purified"])
            if len(x) < 20:
                continue
            # top/bottom decile by ΔCDS_purified within cell
            top_cut = x["delta_cds_purified"].quantile(0.9)
            bot_cut = x["delta_cds_purified"].quantile(0.1)
            short_leg = x.loc[x["delta_cds_purified"] >= top_cut, ret_col]
            long_leg = x.loc[x["delta_cds_purified"] <= bot_cut, ret_col]
            diff, se, t_stat, p_val = welch_t_test_long_short(long_leg, short_leg)
            pass_36 = abs(t_stat) >= critical_36 if not np.isnan(t_stat) else False
            pass_18 = abs(t_stat) >= critical_18 if not np.isnan(t_stat) else False
            if pass_36:
                n_pass_36 += 1
            if pass_18:
                n_pass_18 += 1
            all_results.append({
                "cell_id": str(cell_id),
                "horizon": h,
                "n_total": int(len(x)),
                "n_long": int(len(long_leg)),
                "n_short": int(len(short_leg)),
                "long_mean_ret": float(long_leg.mean()) if len(long_leg) else float("nan"),
                "short_mean_ret": float(short_leg.mean()) if len(short_leg) else float("nan"),
                "diff": float(diff) if not np.isnan(diff) else float("nan"),
                "se_diff": float(se) if not np.isnan(se) else float("nan"),
                "t_stat": float(t_stat) if not np.isnan(t_stat) else float("nan"),
                "p_two_sided": float(p_val) if not np.isnan(p_val) else float("nan"),
                "pass_bonferroni_36": bool(pass_36),
                "pass_bonferroni_18": bool(pass_18),
            })
        pass_count_by_horizon[h] = {
            "bonferroni_36": int(n_pass_36),
            "bonferroni_18": int(n_pass_18),
        }

    total_pass_36 = sum(v["bonferroni_36"] for v in pass_count_by_horizon.values())
    total_pass_18 = sum(v["bonferroni_18"] for v in pass_count_by_horizon.values())

    summary = {
        "panel_n_rows": int(len(p)),
        "panel_n_firms": int(p["issuer_cusip6"].nunique()),
        "n_cells_constructed": int(p["cell_id"].nunique()),
        "n_cells_with_n_ge_20": int((cell_counts >= 20).sum()),
        "horizons_tested": list(horizons),
        "bonferroni_36_critical_t": critical_36,
        "bonferroni_36_pass_min": BONFERRONI_36_PASS_MIN,
        "bonferroni_18_critical_t": critical_18,
        "bonferroni_18_pass_min": BONFERRONI_18_PASS_MIN,
        "pass_count_by_horizon": pass_count_by_horizon,
        "total_pass_bonferroni_36": int(total_pass_36),
        "total_pass_bonferroni_18": int(total_pass_18),
        "layer_a_pass_36": bool(total_pass_36 >= BONFERRONI_36_PASS_MIN),
        "layer_a_pass_18": bool(total_pass_18 >= BONFERRONI_18_PASS_MIN),
    }

    if persist:
        cells_df = pd.DataFrame(all_results)
        cells_df.to_parquet(CACHE_DIR / "phase1_layer_a_cells.parquet", index=False)
        with open(CACHE_DIR / "phase1_layer_a_summary.json", "w",
                  encoding="utf-8") as fp:
            json.dump(summary, fp, indent=2, default=str)
    return summary


if __name__ == "__main__":
    print("Running Phase 1 Layer A cell-level Welch t-test (Bonferroni-36)...")
    s = run_phase1_layer_a(persist=True)
    print(json.dumps(s, indent=2, default=str))
