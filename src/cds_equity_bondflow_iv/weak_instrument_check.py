"""Weak-instrument check for the Coval-Stafford IV — Stage 1 F-statistic.

P0-K1 CRITICAL gate (CLAUDE.md section-1 lock 3):
    Stage 1 F-statistic >= 10  (Stock-Yogo 10% maximal IV bias)
    Stage 1 F-statistic >= 16.38 (Stock-Yogo 5% maximal — informational)

If F < 10, the IV is "weak" and 2SLS estimates are unreliable. Recovery:
    1. Try alternative instrument #1: Manconi-Massa-Yasuda 2012 sector trade shock
    2. Try alternative instrument #2: Becker-Ivashina 2015 insurance forced sell
    3. If all F < 10: Anderson-Rubin CI fallback (10 <= F < 16.38 weak-IV-robust)
       OR ABANDONED-pre-Phase0

Stage 1 specification:
    ΔCDS_{i,t} = α + β·BondMF_flow_shock_{i,t-1} + Controls + ε_{i,t}
where Controls = firm FE + time FE + lagged ΔCDS + sector mean ΔCDS +
                 market return + VIX level
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "cache"

STOCK_YOGO_10PCT_CRITICAL = 10.0
STOCK_YOGO_5PCT_CRITICAL = 16.38


@dataclass
class FirstStageResult:
    f_statistic: float
    p_value: float
    r_squared: float
    n_obs: int
    n_firms: int
    n_periods: int
    instrument_coef: float
    instrument_se: float
    instrument_t: float
    instrument_p: float
    stock_yogo_10pct_pass: bool
    stock_yogo_5pct_pass: bool
    spec_notes: str


def run_stage1_ols(
    df: pd.DataFrame,
    y_col: str = "delta_cds",
    instrument_col: str = "shock_raw",
    control_cols: list[str] | None = None,
    firm_fe: bool = True,
    time_fe: bool = True,
) -> FirstStageResult:
    """Run Stage 1 OLS with optional firm + time fixed effects, return F-stat.

    F-statistic on the instrument coefficient is the binding statistic for
    Stock-Yogo 10% maximal IV bias (critical = 10.0).
    """
    data = df.dropna(subset=[y_col, instrument_col]).copy()

    if firm_fe:
        firm_dummies = pd.get_dummies(data["issuer_cusip6"], prefix="firm", drop_first=True)
        firm_dummies = firm_dummies.astype(float)
    else:
        firm_dummies = pd.DataFrame(index=data.index)

    if time_fe:
        time_dummies = pd.get_dummies(data["year_month"], prefix="t", drop_first=True)
        time_dummies = time_dummies.astype(float)
    else:
        time_dummies = pd.DataFrame(index=data.index)

    X_parts = [data[[instrument_col]].astype(float)]
    if control_cols:
        X_parts.append(data[control_cols].astype(float))
    if firm_fe and not firm_dummies.empty:
        X_parts.append(firm_dummies)
    if time_fe and not time_dummies.empty:
        X_parts.append(time_dummies)

    X = pd.concat(X_parts, axis=1)
    X = sm.add_constant(X, has_constant="add")
    y = data[y_col].astype(float)

    model = sm.OLS(y, X, missing="drop")
    res = model.fit(cov_type="HC1")

    inst_idx = list(X.columns).index(instrument_col)
    inst_coef = float(res.params.iloc[inst_idx])
    inst_se = float(res.bse.iloc[inst_idx])
    inst_t = float(res.tvalues.iloc[inst_idx])
    inst_p = float(res.pvalues.iloc[inst_idx])
    f_stat = inst_t ** 2  # 1-instrument F = t^2

    spec_notes = (
        f"n_obs={len(data)} firm_fe={firm_fe} time_fe={time_fe} "
        f"controls={control_cols}"
    )

    return FirstStageResult(
        f_statistic=f_stat,
        p_value=inst_p,
        r_squared=float(res.rsquared),
        n_obs=int(len(data)),
        n_firms=int(data["issuer_cusip6"].nunique()) if "issuer_cusip6" in data.columns else 0,
        n_periods=int(data["year_month"].nunique()) if "year_month" in data.columns else 0,
        instrument_coef=inst_coef,
        instrument_se=inst_se,
        instrument_t=inst_t,
        instrument_p=inst_p,
        stock_yogo_10pct_pass=f_stat >= STOCK_YOGO_10PCT_CRITICAL,
        stock_yogo_5pct_pass=f_stat >= STOCK_YOGO_5PCT_CRITICAL,
        spec_notes=spec_notes,
    )


def run_stage1_critical_gate(
    panel: pd.DataFrame,
    persist: bool = True,
    label: str = "primary_coval_stafford",
) -> dict:
    """Run Stage 1 and write the CRITICAL GATE result file.

    Returns dict with stock_yogo_10pct_pass / stock_yogo_5pct_pass + spec
    variants tried.
    """
    specs = [
        {"firm_fe": False, "time_fe": False, "controls": None, "label": "no_fe"},
        {"firm_fe": True, "time_fe": False, "controls": None, "label": "firm_fe"},
        {"firm_fe": False, "time_fe": True, "controls": None, "label": "time_fe"},
        {"firm_fe": True, "time_fe": True, "controls": None, "label": "two_way_fe"},
    ]
    results = {}
    for s in specs:
        try:
            r = run_stage1_ols(
                panel,
                y_col="delta_cds",
                instrument_col="shock_raw",
                control_cols=s.get("controls"),
                firm_fe=s["firm_fe"],
                time_fe=s["time_fe"],
            )
            results[s["label"]] = asdict(r)
        except (ValueError, np.linalg.LinAlgError) as e:
            results[s["label"]] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}

    out = {
        "label": label,
        "instrument": "coval_stafford_shock_raw",
        "stock_yogo_10pct_critical": STOCK_YOGO_10PCT_CRITICAL,
        "stock_yogo_5pct_critical": STOCK_YOGO_5PCT_CRITICAL,
        "specs": results,
        "any_spec_pass_10pct": any(
            r.get("stock_yogo_10pct_pass") for r in results.values() if isinstance(r, dict)
        ),
        "any_spec_pass_5pct": any(
            r.get("stock_yogo_5pct_pass") for r in results.values() if isinstance(r, dict)
        ),
    }

    if persist:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with open(CACHE_DIR / "stage1_f_statistic.json", "w", encoding="utf-8") as fp:
            json.dump(out, fp, indent=2, default=str)

    return out


if __name__ == "__main__":
    # Standalone: load merged panel (built by 2sls_estimator.build_merged_panel)
    panel_path = CACHE_DIR / "merged_iv_panel.parquet"
    if not panel_path.exists():
        print(f"ERROR: merged panel missing at {panel_path}")
        print("Run two_sls_estimator.build_merged_panel() first.")
        raise SystemExit(1)
    panel = pd.read_parquet(panel_path)
    print(f"Loaded merged panel: {len(panel):,} rows, "
          f"{panel['issuer_cusip6'].nunique():,} firms")
    out = run_stage1_critical_gate(panel, persist=True)
    print(json.dumps(out, indent=2, default=str))
