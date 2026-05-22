"""Hausman test — OLS γ vs 2SLS γ endogeneity confirmation.

Per CLAUDE.md section-1 lock 5: 2SLS framework + Hausman test obligatory.
H0 (no endogeneity): OLS γ == 2SLS γ
H1 (endogeneity):     OLS γ != 2SLS γ
Rejection (p < 0.05) → bond-flow confounding confirmed (validates IV cleaner
identification).

Hausman statistic for a single endogenous regressor:
    H = (γ_2sls - γ_ols)^2 / (Var(γ_2sls) - Var(γ_ols))
distributed χ²(1) under H0.
"""

from __future__ import annotations

from dataclasses import dataclass

from scipy import stats


@dataclass
class HausmanResult:
    horizon: int
    n_obs: int
    gamma_ols: float
    gamma_2sls: float
    var_ols: float
    var_2sls: float
    hausman_stat: float
    hausman_p: float
    rejected_at_5pct: bool
    note: str


def hausman_single(
    gamma_ols: float,
    gamma_2sls: float,
    se_ols: float,
    se_2sls: float,
    horizon: int,
    n_obs: int,
) -> HausmanResult:
    """Compute Hausman test on a single endogenous-regressor 2SLS spec."""
    var_ols = se_ols ** 2
    var_2sls = se_2sls ** 2
    var_diff = var_2sls - var_ols

    if var_diff <= 0:
        # Var(2SLS) <= Var(OLS): Hausman statistic ill-defined (negative
        # variance). Common in finite samples; report as inconclusive.
        return HausmanResult(
            horizon=horizon, n_obs=n_obs,
            gamma_ols=gamma_ols, gamma_2sls=gamma_2sls,
            var_ols=var_ols, var_2sls=var_2sls,
            hausman_stat=float("nan"), hausman_p=float("nan"),
            rejected_at_5pct=False,
            note=("inconclusive_var_diff_<=0 — Var(2SLS) <= Var(OLS), "
                  "Hausman ill-defined in finite sample"),
        )

    stat = (gamma_2sls - gamma_ols) ** 2 / var_diff
    p = 1.0 - stats.chi2.cdf(stat, df=1)

    return HausmanResult(
        horizon=horizon, n_obs=n_obs,
        gamma_ols=gamma_ols, gamma_2sls=gamma_2sls,
        var_ols=var_ols, var_2sls=var_2sls,
        hausman_stat=float(stat), hausman_p=float(p),
        rejected_at_5pct=bool(p < 0.05),
        note="ok",
    )


if __name__ == "__main__":
    # Self-test
    r = hausman_single(
        gamma_ols=-0.005, gamma_2sls=-0.012,
        se_ols=0.002, se_2sls=0.004, horizon=5, n_obs=1000,
    )
    print(r)
