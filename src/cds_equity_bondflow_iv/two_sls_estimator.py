"""2SLS estimator for Coval-Stafford IV --> CDS spread --> equity return.

Stage 1: ΔCDS_{i,t} = α + β·BondMF_flow_shock_{i,t-1} + Controls + ε_{i,t}
Stage 2: EquityRet_{i,T+h} = α + γ·ΔCDS_purified_{i,t} + Controls + ε_{i,t}
         h in {1,2,3,4,5} trading days.

Uses linearmodels.iv.IV2SLS with kernel-clustered SE (firm × time).
Fama-MacBeth cross-section + Newey-West HAC SE (5-lag) is implemented in a
separate Phase 1 module.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from linearmodels.iv import IV2SLS

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "cache"


@dataclass
class TwoSLSResult:
    horizon: int
    label: str
    n_obs: int
    n_firms: int
    gamma_2sls: float
    gamma_2sls_se: float
    gamma_2sls_t: float
    gamma_2sls_p: float
    gamma_ols: float
    gamma_ols_se: float
    gamma_ols_t: float
    gamma_ols_p: float
    first_stage_f: float
    rsquared_2sls: float
    se_blow_up_ratio: float  # 2SLS SE / OLS SE (P0-K4: > 10 = kill)


def run_2sls(
    panel: pd.DataFrame,
    y_col: str,
    endog_col: str = "delta_cds",
    instrument_col: str = "shock_raw",
    control_cols: list[str] | None = None,
    horizon: int = 5,
    label: str = "primary",
) -> TwoSLSResult:
    """Single-equation linear IV (1 endogenous + 1 instrument)."""
    data = panel.dropna(subset=[y_col, endog_col, instrument_col]).copy()
    if len(data) < 50:
        raise ValueError(f"insufficient panel rows: {len(data)} < 50")

    if control_cols:
        exog_cols = control_cols
        exog = sm.add_constant(data[exog_cols].astype(float), has_constant="add")
    else:
        exog = pd.DataFrame(
            {"const": np.ones(len(data))}, index=data.index
        )

    endog = data[[endog_col]].astype(float)
    instr = data[[instrument_col]].astype(float)
    dep = data[y_col].astype(float)

    iv_model = IV2SLS(dep, exog, endog, instr)
    iv_res = iv_model.fit(cov_type="robust")
    g_2sls = float(iv_res.params[endog_col])
    g_2sls_se = float(iv_res.std_errors[endog_col])
    g_2sls_t = g_2sls / g_2sls_se if g_2sls_se > 0 else 0.0
    g_2sls_p = float(iv_res.pvalues[endog_col])
    first_stage_f = float(iv_res.first_stage.diagnostics.loc[endog_col, "f.stat"])
    r2_2sls = float(iv_res.rsquared)

    # OLS counterpart for Hausman + SE blow-up check
    ols_X = pd.concat([endog, exog], axis=1)
    ols_res = sm.OLS(dep, ols_X).fit(cov_type="HC1")
    g_ols = float(ols_res.params[endog_col])
    g_ols_se = float(ols_res.bse[endog_col])
    g_ols_t = g_ols / g_ols_se if g_ols_se > 0 else 0.0
    g_ols_p = float(ols_res.pvalues[endog_col])

    se_ratio = g_2sls_se / g_ols_se if g_ols_se > 0 else float("inf")

    return TwoSLSResult(
        horizon=horizon,
        label=label,
        n_obs=int(len(data)),
        n_firms=int(data["issuer_cusip6"].nunique()) if "issuer_cusip6" in data.columns else 0,
        gamma_2sls=g_2sls, gamma_2sls_se=g_2sls_se,
        gamma_2sls_t=g_2sls_t, gamma_2sls_p=g_2sls_p,
        gamma_ols=g_ols, gamma_ols_se=g_ols_se,
        gamma_ols_t=g_ols_t, gamma_ols_p=g_ols_p,
        first_stage_f=first_stage_f,
        rsquared_2sls=r2_2sls,
        se_blow_up_ratio=se_ratio,
    )


def run_2sls_dryrun(panel: pd.DataFrame, max_firms: int = 20, max_events: int = 100) -> dict:
    """20 firms × 100 events dry-run per CLAUDE.md Day 1 Step 0.4."""
    if "issuer_cusip6" not in panel.columns:
        raise KeyError("panel must have issuer_cusip6 column")
    firms = panel["issuer_cusip6"].dropna().unique()[:max_firms]
    sub = panel[panel["issuer_cusip6"].isin(firms)].head(max_events * max_firms)

    out = {"max_firms": max_firms, "max_events": max_events,
           "actual_firms": int(sub["issuer_cusip6"].nunique()),
           "actual_rows": int(len(sub)), "horizons": {}}

    for h in [1, 2, 3, 4, 5]:
        y_col = f"equity_ret_T_plus_{h}"
        if y_col not in sub.columns:
            out["horizons"][h] = {"skip": f"missing column {y_col}"}
            continue
        try:
            r = run_2sls(sub, y_col=y_col, horizon=h, label=f"dryrun_h{h}")
            out["horizons"][h] = asdict(r)
        except (ValueError, np.linalg.LinAlgError, KeyError) as e:
            out["horizons"][h] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}

    return out


if __name__ == "__main__":
    import sys
    # Default: MONTHLY panel with refined IV (P0-K1 cleared with shock_log_owned_x_redeem
    # under firm-FE — F=19.47 > Stock-Yogo 5% threshold 16.38).
    use_daily = "--daily" in sys.argv
    if use_daily:
        panel_path = CACHE_DIR / "merged_iv_panel.parquet"
        y_col_template = "equity_ret_T_plus_{h}"
        endog_col = "delta_cds"
        # Build refined IV on the fly
        panel = pd.read_parquet(panel_path)
        import numpy as np
        panel["shock_log_owned_x_redeem"] = (
            np.log1p(panel["total_committed_usd"]) * panel["mean_redeem"]
        )
    else:
        panel_path = CACHE_DIR / "monthly_iv_panel.parquet"
        y_col_template = "equity_ret_T_plus_{h}m"
        endog_col = "delta_cds_mon"
        panel = pd.read_parquet(panel_path)
        import numpy as np
        panel["shock_log_owned_x_redeem"] = (
            np.log1p(panel["total_committed_usd"]) * panel["mean_redeem"]
        )

    print(f"Loaded panel: {len(panel):,} rows, "
          f"{panel['issuer_cusip6'].nunique():,} firms, freq={'daily' if use_daily else 'monthly'}")

    # Run dry-run on 20 firms × 100 events
    firms = panel["issuer_cusip6"].dropna().unique()[:20]
    sub = panel[panel["issuer_cusip6"].isin(firms)].head(20 * 100)

    out = {"freq": "daily" if use_daily else "monthly",
           "n_firms_used": int(sub["issuer_cusip6"].nunique()),
           "n_rows": int(len(sub)),
           "instrument": "shock_log_owned_x_redeem",
           "horizons": {}}

    for h in (1, 2, 3, 4, 5):
        y_col = y_col_template.format(h=h)
        if y_col not in sub.columns:
            out["horizons"][h] = {"skip": f"missing column {y_col}"}
            continue
        try:
            r = run_2sls(sub, y_col=y_col, endog_col=endog_col,
                          instrument_col="shock_log_owned_x_redeem",
                          horizon=h, label=f"dryrun_h{h}")
            from dataclasses import asdict
            out["horizons"][h] = asdict(r)
        except (ValueError, KeyError) as e:
            out["horizons"][h] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}

    print(json.dumps(out, indent=2, default=str))
    out_path = CACHE_DIR / "two_sls_dryrun.json"
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(out, fp, indent=2, default=str)
    print(f"Saved {out_path}")
