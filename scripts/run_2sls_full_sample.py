"""Full-sample monthly 2SLS estimation for Phase 0 Day 1 sanity check.

Uses the refined IV (`shock_log_owned_x_redeem`) on the full monthly panel
(~1,074 firms × ~280 months) with firm-FE applied via within-transformation.

Outputs per-horizon (h in 1..5) γ_2sls, γ_ols, F_first_stage, Hausman test.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from linearmodels.iv import IV2SLS
import statsmodels.api as sm

from cds_equity_bondflow_iv.hausman_test import hausman_single

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "cache"


def demean(df: pd.DataFrame, group_col: str, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    means = out.groupby(group_col)[cols].transform("mean")
    out[cols] = out[cols] - means
    return out


def run_horizon(panel: pd.DataFrame, h: int) -> dict:
    y_col = f"equity_ret_T_plus_{h}m"
    cols_needed = [y_col, "delta_cds_mon", "shock_log_owned_x_redeem", "issuer_cusip6"]
    data = panel.dropna(subset=cols_needed).copy()
    if len(data) < 1000:
        return {"horizon": h, "skip": f"insufficient n={len(data)}"}

    # Within-transformation for firm-FE
    demean_cols = [y_col, "delta_cds_mon", "shock_log_owned_x_redeem"]
    data = demean(data, "issuer_cusip6", demean_cols)

    dep = data[y_col].astype(float)
    endog = data[["delta_cds_mon"]].astype(float)
    instr = data[["shock_log_owned_x_redeem"]].astype(float)
    exog = pd.DataFrame({"const": np.ones(len(data))}, index=data.index)

    # 2SLS
    iv_res = IV2SLS(dep, exog, endog, instr).fit(cov_type="robust")
    g_2sls = float(iv_res.params["delta_cds_mon"])
    g_2sls_se = float(iv_res.std_errors["delta_cds_mon"])
    g_2sls_t = g_2sls / g_2sls_se if g_2sls_se > 0 else float("nan")
    g_2sls_p = float(iv_res.pvalues["delta_cds_mon"])
    fs_f = float(iv_res.first_stage.diagnostics.loc["delta_cds_mon", "f.stat"])
    r2_2sls = float(iv_res.rsquared)

    # OLS counterpart (within-firm)
    X_ols = pd.concat([endog, exog], axis=1)
    ols_res = sm.OLS(dep, X_ols).fit(cov_type="HC1")
    g_ols = float(ols_res.params["delta_cds_mon"])
    g_ols_se = float(ols_res.bse["delta_cds_mon"])
    g_ols_t = g_ols / g_ols_se if g_ols_se > 0 else float("nan")
    g_ols_p = float(ols_res.pvalues["delta_cds_mon"])

    hausman = hausman_single(g_ols, g_2sls, g_ols_se, g_2sls_se, horizon=h, n_obs=len(data))

    return {
        "horizon": h,
        "n_obs": int(len(data)),
        "n_firms": int(data["issuer_cusip6"].nunique()) if "issuer_cusip6" in data.columns else 0,
        "gamma_2sls": g_2sls, "gamma_2sls_se": g_2sls_se,
        "gamma_2sls_t": g_2sls_t, "gamma_2sls_p": g_2sls_p,
        "gamma_ols": g_ols, "gamma_ols_se": g_ols_se,
        "gamma_ols_t": g_ols_t, "gamma_ols_p": g_ols_p,
        "first_stage_f": fs_f,
        "rsquared_2sls": r2_2sls,
        "se_blow_up_ratio": g_2sls_se / g_ols_se if g_ols_se > 0 else float("inf"),
        "hausman": hausman.__dict__,
    }


def main() -> dict:
    panel = pd.read_parquet(CACHE_DIR / "monthly_iv_panel.parquet")
    panel["shock_log_owned_x_redeem"] = (
        np.log1p(panel["total_committed_usd"]) * panel["mean_redeem"]
    )

    out = {"freq": "monthly", "instrument": "shock_log_owned_x_redeem",
           "spec": "firm_fe_within_transform",
           "panel_n_rows": int(len(panel)),
           "panel_n_firms": int(panel["issuer_cusip6"].nunique()),
           "horizons": {}}

    for h in (1, 2, 3, 4, 5):
        r = run_horizon(panel, h)
        out["horizons"][h] = r

    out_path = CACHE_DIR / "two_sls_full_sample.json"
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(out, fp, indent=2, default=str)
    return out


if __name__ == "__main__":
    out = main()
    print(json.dumps(out, indent=2, default=str))
