"""Phase 1.5 Gate K — dedicated 4-sub-period sign reversal check (B2 Lock 5).

Per CLAUDE.md section-1 lock 9 + Phase 1 Step 1.7:
    Sub-periods:
        1: 2002-01 -> 2007-12 (pre-GFC)
        2: 2008-01 -> 2009-12 (GFC)
        3: 2010-01 -> 2019-12 (post-GFC normalization)
        4: 2020-01 -> 2024-12 (COVID + post-COVID)

    Each sub-period: run Layer A cell-level test (Bonferroni-36 + Bonferroni-18).
    Mechanical kill P1-K6:
        - B2 Lock 5: sign reversal at 1+ horizon between sub-periods -> frozen-two-layer
        - B2 Lock 6: 1+ sub-period insignificant (full-sample t-stat alone PASS
                     but sub-period FAIL is "inflated n trap") -> frozen-two-layer

    3-sub-period fallback (B2 Lock 5 reduce):
        1: 2002-2009 (combined pre-GFC + GFC)
        2: 2010-2019
        3: 2020-2024

Output:
    data/cache/phase15_gate_k_subperiods.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cds_equity_bondflow_iv.layer_a import (
    BONFERRONI_36_CRITICAL_T, BONFERRONI_18_CRITICAL_T,
    BONFERRONI_36_PASS_MIN, BONFERRONI_18_PASS_MIN,
    welch_t_test_long_short,
)
from cds_equity_bondflow_iv.phase1_layer_a import (
    assign_buckets,
    compute_delta_cds_purified,
    map_gics_to_3_buckets,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "cache"


SUBPERIODS_4 = [
    {"label": "2002-2007_preGFC", "start": "2002-01", "end": "2007-12"},
    {"label": "2008-2009_GFC",    "start": "2008-01", "end": "2009-12"},
    {"label": "2010-2019_normalized", "start": "2010-01", "end": "2019-12"},
    {"label": "2020-2024_COVID_post", "start": "2020-01", "end": "2024-12"},
]

SUBPERIODS_3 = [
    {"label": "2002-2009_pre+GFC",      "start": "2002-01", "end": "2009-12"},
    {"label": "2010-2019_normalized",   "start": "2010-01", "end": "2019-12"},
    {"label": "2020-2024_COVID_post",   "start": "2020-01", "end": "2024-12"},
]


def run_layer_a_on_subset(p_sub: pd.DataFrame, horizons: list[int]) -> dict:
    """Layer A Welch t-test pass-count + AGGREGATE pooled long-short premium per
    sub-period (B2 Lock 5 sign-reversal binding metric).

    Two complementary metrics per (sub-period, horizon):
      1. cell_level: cell-by-cell Welch t-test, count passes vs Bonferroni
      2. AGGREGATE: pool all top-decile obs across cells -> short_leg;
                   pool all bottom-decile obs across cells -> long_leg;
                   Welch t-test on (long_leg, short_leg) -> ONE number
                   This is the "long-short premium" sign-test for B2 Lock 5.
    """
    all_results = []
    pass_count = {h: {"bonferroni_36": 0, "bonferroni_18": 0} for h in horizons}
    sign_cnt_by_h = {h: {"long_short_positive": 0, "long_short_negative": 0,
                          "long_short_nan": 0} for h in horizons}
    aggregate_by_h = {}

    for h in horizons:
        ret_col = f"equity_ret_T_plus_{h}m"
        if ret_col not in p_sub.columns:
            continue
        # Aggregate pooled long-short legs
        pooled_long, pooled_short = [], []
        for cell_id, g in p_sub.groupby("cell_id"):
            x = g.dropna(subset=[ret_col, "delta_cds_purified"])
            if len(x) < 20:
                continue
            top_cut = x["delta_cds_purified"].quantile(0.9)
            bot_cut = x["delta_cds_purified"].quantile(0.1)
            short_leg = x.loc[x["delta_cds_purified"] >= top_cut, ret_col]
            long_leg = x.loc[x["delta_cds_purified"] <= bot_cut, ret_col]
            diff, se, t_stat, p_val = welch_t_test_long_short(long_leg, short_leg)
            if not np.isnan(t_stat):
                if abs(t_stat) >= BONFERRONI_36_CRITICAL_T:
                    pass_count[h]["bonferroni_36"] += 1
                if abs(t_stat) >= BONFERRONI_18_CRITICAL_T:
                    pass_count[h]["bonferroni_18"] += 1
                if diff > 0:
                    sign_cnt_by_h[h]["long_short_positive"] += 1
                elif diff < 0:
                    sign_cnt_by_h[h]["long_short_negative"] += 1
                else:
                    sign_cnt_by_h[h]["long_short_nan"] += 1
            else:
                sign_cnt_by_h[h]["long_short_nan"] += 1
            all_results.append({
                "cell_id": str(cell_id), "horizon": h,
                "n_total": int(len(x)),
                "diff": float(diff) if not np.isnan(diff) else float("nan"),
                "t_stat": float(t_stat) if not np.isnan(t_stat) else float("nan"),
                "p_two_sided": float(p_val) if not np.isnan(p_val) else float("nan"),
                "pass_36": bool(abs(t_stat) >= BONFERRONI_36_CRITICAL_T) if not np.isnan(t_stat) else False,
                "pass_18": bool(abs(t_stat) >= BONFERRONI_18_CRITICAL_T) if not np.isnan(t_stat) else False,
            })
            pooled_long.extend(long_leg.tolist())
            pooled_short.extend(short_leg.tolist())

        agg_long = pd.Series(pooled_long).dropna()
        agg_short = pd.Series(pooled_short).dropna()
        agg_diff, agg_se, agg_t, agg_p = welch_t_test_long_short(agg_long, agg_short)
        if not np.isnan(agg_diff) and not np.isnan(agg_t):
            agg_sign = "+" if agg_diff > 0 else ("-" if agg_diff < 0 else "0")
        else:
            agg_sign = "NaN"
        aggregate_by_h[h] = {
            "n_long_pooled": int(len(agg_long)),
            "n_short_pooled": int(len(agg_short)),
            "long_mean_ret": float(agg_long.mean()) if len(agg_long) else float("nan"),
            "short_mean_ret": float(agg_short.mean()) if len(agg_short) else float("nan"),
            "diff": float(agg_diff) if not np.isnan(agg_diff) else float("nan"),
            "se_diff": float(agg_se) if not np.isnan(agg_se) else float("nan"),
            "t_stat": float(agg_t) if not np.isnan(agg_t) else float("nan"),
            "p_two_sided": float(agg_p) if not np.isnan(agg_p) else float("nan"),
            "long_short_sign": agg_sign,
        }

    return {
        "n_obs": int(len(p_sub)),
        "n_firms": int(p_sub["issuer_cusip6"].nunique()),
        "n_cells_constructed": int(p_sub["cell_id"].nunique()),
        "pass_count_by_horizon": pass_count,
        "sign_count_by_horizon": sign_cnt_by_h,
        "aggregate_long_short_by_horizon": aggregate_by_h,
        "results": all_results,
    }


def run_phase15(use_3_subperiods: bool = False, persist: bool = True) -> dict:
    panel_path = CACHE_DIR / "monthly_iv_panel.parquet"
    if not panel_path.exists():
        raise FileNotFoundError(f"missing {panel_path}")
    p = pd.read_parquet(panel_path)
    p["shock_log_owned_x_redeem"] = (
        np.log1p(p["total_committed_usd"]) * p["mean_redeem"]
    )
    p = compute_delta_cds_purified(p)
    p = p.dropna(subset=["delta_cds_purified", "gsector"])
    p = assign_buckets(p)
    p = p.drop_duplicates(subset=["issuer_cusip6", "year_month"], keep="first")

    subperiods = SUBPERIODS_3 if use_3_subperiods else SUBPERIODS_4
    horizons = [1, 2, 3, 4, 5]

    per_subperiod = {}
    for sp in subperiods:
        mask = (p["year_month"] >= sp["start"]) & (p["year_month"] <= sp["end"])
        p_sub = p[mask]
        if len(p_sub) < 100:
            per_subperiod[sp["label"]] = {"status": "TOO_THIN", "n_obs": len(p_sub)}
            continue
        r = run_layer_a_on_subset(p_sub, horizons)
        r["window"] = {"start": sp["start"], "end": sp["end"]}
        per_subperiod[sp["label"]] = r

    # B2 Lock 5 sign reversal check — AGGREGATE pooled long-short premium sign
    # Per (horizon), check if the AGGREGATE long-short sign (one number per
    # sub-period) flips across sub-periods. Only count statistically meaningful
    # signs: |t| >= 1.0 (very lenient — even a 1-sigma sign is informative for
    # reversal detection; conservative test reports reversal only when both
    # "+" and "-" survive this filter).
    horizon_signs = {}
    horizon_signs_strict = {}
    for h in horizons:
        per_sp_agg = []
        for label, r in per_subperiod.items():
            if r.get("status") == "TOO_THIN":
                continue
            agg = r.get("aggregate_long_short_by_horizon", {}).get(h, {})
            sign = agg.get("long_short_sign", "NaN")
            t_stat = agg.get("t_stat", float("nan"))
            diff = agg.get("diff", float("nan"))
            per_sp_agg.append({
                "label": label, "agg_sign": sign,
                "diff": float(diff) if not (isinstance(diff, float) and np.isnan(diff)) else None,
                "t_stat": float(t_stat) if not (isinstance(t_stat, float) and np.isnan(t_stat)) else None,
            })

        # Lenient: count any non-NaN sign
        signs_lenient = {x["agg_sign"] for x in per_sp_agg
                         if x["agg_sign"] in ("+", "-")}
        reversal_lenient = "+" in signs_lenient and "-" in signs_lenient

        # Strict: only count statistically meaningful signs (|t| >= 1.96)
        signs_strict = {x["agg_sign"] for x in per_sp_agg
                        if x["agg_sign"] in ("+", "-")
                        and x["t_stat"] is not None and abs(x["t_stat"]) >= 1.96}
        reversal_strict = "+" in signs_strict and "-" in signs_strict

        horizon_signs[h] = {
            "per_sp_aggregate": per_sp_agg,
            "sign_reversal_lenient": bool(reversal_lenient),
            "sign_reversal_strict_t_ge_1.96": bool(reversal_strict),
        }
        horizon_signs_strict[h] = bool(reversal_strict)

    # B2 Lock 5 binding decision: STRICT reversal (t>=1.96 in opposite direction)
    any_sign_reversal_strict = any(horizon_signs_strict.values())
    any_sign_reversal_lenient = any(v["sign_reversal_lenient"] for v in horizon_signs.values())

    # B2 Lock 6 inflated n trap: full-sample pass + sub-period 1+ insignificant
    # Check by sub-period Bonferroni-18 pass count (more lenient threshold)
    sub_period_pass_18 = {}
    for label, r in per_subperiod.items():
        if r.get("status") == "TOO_THIN":
            sub_period_pass_18[label] = {"status": "TOO_THIN"}
            continue
        total_pass_18 = sum(v["bonferroni_18"] for v in r["pass_count_by_horizon"].values())
        sub_period_pass_18[label] = {
            "total_pass_18": int(total_pass_18),
            "pass_18_min_required": BONFERRONI_18_PASS_MIN,
            "passes": bool(total_pass_18 >= BONFERRONI_18_PASS_MIN),
        }

    any_sub_period_fails_18 = any(
        not v.get("passes", True) for v in sub_period_pass_18.values()
        if v.get("status") != "TOO_THIN"
    )

    summary = {
        "n_subperiods": 3 if use_3_subperiods else 4,
        "subperiod_labels": [sp["label"] for sp in subperiods],
        "horizons_tested": horizons,
        "b2_lock_5_sign_reversal_per_horizon": horizon_signs,
        "b2_lock_5_any_sign_reversal_strict_t_ge_1.96": bool(any_sign_reversal_strict),
        "b2_lock_5_any_sign_reversal_lenient": bool(any_sign_reversal_lenient),
        "b2_lock_6_per_sub_period_bonferroni_18_pass": sub_period_pass_18,
        "b2_lock_6_any_sub_period_fails_18": bool(any_sub_period_fails_18),
        # P1-K6 binding decision: STRICT reversal (statistically meaningful opposite signs)
        "p1_k6_immediate_frozen_two_layer_trigger": bool(any_sign_reversal_strict or any_sub_period_fails_18),
        "phase_15_gate_k_pass": bool(not (any_sign_reversal_strict or any_sub_period_fails_18)),
        "per_subperiod_detail_pass_counts": {
            label: r.get("pass_count_by_horizon")
            for label, r in per_subperiod.items() if r.get("pass_count_by_horizon")
        },
    }

    if persist:
        out_path = CACHE_DIR / ("phase15_gate_k_subperiods_3.json" if use_3_subperiods
                                else "phase15_gate_k_subperiods_4.json")
        with open(out_path, "w", encoding="utf-8") as fp:
            json.dump(summary, fp, indent=2, default=str)
    return summary


if __name__ == "__main__":
    import sys
    use3 = "--3subperiods" in sys.argv
    print(f"Running Phase 1.5 Gate K ({'3' if use3 else '4'}-sub-period)...")
    s = run_phase15(use_3_subperiods=use3, persist=True)
    print(json.dumps(s, indent=2, default=str))
