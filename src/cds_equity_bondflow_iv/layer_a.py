"""Layer A — cell-level cross-section CAR statistics with Bonferroni-K control.

For each cell (sector x CDS-quintile x bond-flow-tier) and each forward horizon
h in {1,2,3,4,5}, compute the long-short equity-level return between top decile
ΔCDS_purified (credit improvement) vs bottom decile (credit deterioration).

Bonferroni-36 primary (3 sectors × 4 CDS-quintiles × 3 bond-flow-tiers = 36
cells, critical |t| ~ ±2.99 at α=0.05 two-sided).
Bonferroni-18 relax (3 × 3 × 2 = 18 cells, critical |t| ~ ±2.81).

dedup-by-default per (issuer_cusip6, dt) — F6 Lock A.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


# CLAUDE.md section-8 Lock numbers
BONFERRONI_36_CRITICAL_T = 2.99
BONFERRONI_18_CRITICAL_T = 2.81
BONFERRONI_36_PASS_MIN = 5
BONFERRONI_18_PASS_MIN = 3


@dataclass
class CellResult:
    cell_id: str
    horizon: int
    n_long: int
    n_short: int
    mean_long: float
    mean_short: float
    diff: float
    se_diff: float
    t_stat: float
    p_two_sided: float
    passes_bonferroni: bool


def welch_t_test_long_short(
    long_returns: pd.Series, short_returns: pd.Series
) -> tuple[float, float, float, float]:
    """Welch's t-test on long minus short returns. Returns (diff, se, t, p)."""
    n_l, n_s = len(long_returns), len(short_returns)
    if n_l < 2 or n_s < 2:
        return float("nan"), float("nan"), float("nan"), float("nan")
    mu_l, mu_s = float(long_returns.mean()), float(short_returns.mean())
    var_l, var_s = float(long_returns.var(ddof=1)), float(short_returns.var(ddof=1))
    diff = mu_l - mu_s
    se = (var_l / n_l + var_s / n_s) ** 0.5
    t_stat = diff / se if se > 0 else 0.0
    # Two-sided p-value with Welch-Satterthwaite df
    if se > 0:
        df_num = (var_l / n_l + var_s / n_s) ** 2
        df_den = ((var_l / n_l) ** 2) / (n_l - 1) + ((var_s / n_s) ** 2) / (n_s - 1)
        df = df_num / df_den if df_den > 0 else (n_l + n_s - 2)
        p = 2.0 * (1.0 - stats.t.cdf(abs(t_stat), df=df))
    else:
        p = float("nan")
    return diff, se, t_stat, p


def cell_long_short_returns(
    panel: pd.DataFrame,
    cell_id_col: str = "cell_id",
    delta_cds_col: str = "delta_cds_purified",
    return_col: str = "equity_ret_T_plus_5",
    decile_method: str = "median",  # "median" -> top/bottom half; "decile" -> top/bottom 10%
) -> dict[str, pd.DataFrame]:
    """Group panel by cell_id; within each cell split top vs bottom by delta_cds.

    Returns dict of {"long": DataFrame, "short": DataFrame} per cell.
    """
    out: dict[str, dict] = {}
    for cell_id, g in panel.groupby(cell_id_col):
        if len(g) < 4:
            continue
        x = g[delta_cds_col].dropna()
        if len(x) < 4:
            continue
        if decile_method == "median":
            cutoff = x.median()
            top_mask = g[delta_cds_col] > cutoff
            bot_mask = g[delta_cds_col] < cutoff
        elif decile_method == "decile":
            top_cut = x.quantile(0.9)
            bot_cut = x.quantile(0.1)
            top_mask = g[delta_cds_col] >= top_cut
            bot_mask = g[delta_cds_col] <= bot_cut
        else:
            raise ValueError(f"unknown decile_method: {decile_method}")
        # In CDS land: high ΔCDS = credit deterioration = SHORT equity
        # Low ΔCDS = credit improvement = LONG equity
        out[str(cell_id)] = {
            "short": g.loc[top_mask, return_col].dropna(),
            "long": g.loc[bot_mask, return_col].dropna(),
        }
    return out


def run_layer_a_bonferroni(
    panel: pd.DataFrame,
    bonferroni: int = 36,
    horizons: list[int] = (1, 2, 3, 4, 5),
    cell_id_col: str = "cell_id",
    delta_cds_col: str = "delta_cds_purified",
    decile_method: str = "median",
) -> dict:
    """Cell-level long-short tests at each horizon; report Bonferroni K pass count."""
    critical_t = (
        BONFERRONI_36_CRITICAL_T if bonferroni == 36 else BONFERRONI_18_CRITICAL_T
    )
    pass_min = BONFERRONI_36_PASS_MIN if bonferroni == 36 else BONFERRONI_18_PASS_MIN

    all_results: list[CellResult] = []
    pass_count_by_horizon: dict[int, int] = {}

    for h in horizons:
        ret_col = f"equity_ret_T_plus_{h}"
        if ret_col not in panel.columns:
            continue
        cells = cell_long_short_returns(
            panel, cell_id_col=cell_id_col, delta_cds_col=delta_cds_col,
            return_col=ret_col, decile_method=decile_method,
        )
        n_pass = 0
        for cell_id, dct in cells.items():
            diff, se, t, p = welch_t_test_long_short(dct["long"], dct["short"])
            passes = abs(t) >= critical_t if not np.isnan(t) else False
            if passes:
                n_pass += 1
            all_results.append(CellResult(
                cell_id=cell_id, horizon=h,
                n_long=len(dct["long"]), n_short=len(dct["short"]),
                mean_long=float(dct["long"].mean()) if len(dct["long"]) else float("nan"),
                mean_short=float(dct["short"].mean()) if len(dct["short"]) else float("nan"),
                diff=float(diff), se_diff=float(se),
                t_stat=float(t), p_two_sided=float(p),
                passes_bonferroni=bool(passes),
            ))
        pass_count_by_horizon[h] = n_pass

    total_passes = sum(pass_count_by_horizon.values())
    return {
        "bonferroni": bonferroni,
        "critical_t": critical_t,
        "pass_min_required": pass_min,
        "horizons": list(horizons),
        "pass_count_by_horizon": pass_count_by_horizon,
        "total_passes": total_passes,
        "layer_a_pass": total_passes >= pass_min,
        "cell_results": [r.__dict__ for r in all_results],
    }
