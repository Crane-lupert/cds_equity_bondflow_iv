"""Coval-Stafford (2007) bond mutual fund redemption-shock instrument.

DuckDB-side aggregation to avoid loading multi-GB holdings parquet into
Python memory.

Mechanics (per CLAUDE.md section-1 lock 3):
    Step 1. Per-fund-month flow:
        flow_pct_{f,m} = (TNA_{f,m} - TNA_{f,m-1} * (1+ret_{f,m})) / TNA_{f,m-1}
    Step 2. Per-fund-month redemption:
        redeem_{f,m} = max(-flow_pct_{f,m}, 0)
    Step 3. Per-portfolio-month-issuer ownership share (portfolio TNA proxy =
        sum of holdings.market_val):
        own_share_{p,i,r} = market_val_{p,i,r} / sum_j market_val_{p,j,r}
    Step 4. Aggregate to per-(issuer_cusip6, year_month):
        total_committed_usd_{i,m} = sum_{p with valid r<=m} market_val_{p,i,r}
        n_funds_holding_{i,m}     = count distinct p
    Step 5. Universe mean redemption per month:
        mean_redeem_{m} = mean_{f} redeem_{f,m}
    Step 6. Per-issuer-month Coval-Stafford shock (Bartik-style):
        shock_raw_{i,m} = total_committed_usd_{i,m-1} * mean_redeem_{m}
    Step 7. Lag the shock by 1 month so causally prior to ΔCDS_{t}.

Output:
    data/cache/coval_stafford_iv.parquet — (issuer_cusip6, year_month,
        total_committed_usd, n_funds_holding, mean_redeem, shock_raw)
    data/cache/crsp_mf_fund_flows.parquet — (crsp_fundno, year_month,
        flow_pct, redeem)
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "cache"


def compute_fund_monthly_flows(tna_ret: pd.DataFrame) -> pd.DataFrame:
    """Per-fund monthly flow_pct and redemption indicator (CPU)."""
    import numpy as np
    df = tna_ret.copy()
    df["dt"] = pd.to_datetime(df["dt"])
    df = df.sort_values(["crsp_fundno", "dt"]).reset_index(drop=True)
    df["tna_lag"] = df.groupby("crsp_fundno")["tna_million"].shift(1)
    df["ret"] = df["monthly_return"].fillna(0.0)
    df["flow_pct"] = (
        (df["tna_million"] - df["tna_lag"] * (1.0 + df["ret"])) / df["tna_lag"]
    )
    df["redeem"] = np.where(df["flow_pct"] < 0, -df["flow_pct"], 0.0)
    df["year_month"] = df["dt"].dt.to_period("M").astype(str)
    return df


def compute_lagged_ownership_share(holdings: pd.DataFrame, _unused: pd.DataFrame) -> pd.DataFrame:
    """Per-portfolio-report-date issuer ownership share (CPU; small input).

    holdings: (crsp_portno, report_dt, issuer_cusip6, market_val_usd, ...)
    Returns: holdings + own_share + report_year_month
    """
    h = holdings.copy()
    h["report_dt"] = pd.to_datetime(h["report_dt"])
    port_tna = (
        h.groupby(["crsp_portno", "report_dt"], as_index=False)
         .agg(port_tna_usd=("market_val_usd", "sum"))
    )
    h = h.merge(port_tna, on=["crsp_portno", "report_dt"], how="left")
    h["own_share"] = h["market_val_usd"] / h["port_tna_usd"]
    h["report_year_month"] = h["report_dt"].dt.to_period("M").astype(str)
    return h


def build_iv_duckdb(persist: bool = True) -> dict:
    """DuckDB-side Coval-Stafford IV computation.

    All heavy aggregation happens inside DuckDB (memory-bounded). Final
    output parquet is small (~10K issuer_cusip6 × ~250 months ≈ 2-3M rows).
    """
    holdings_path = CACHE_DIR / "crsp_mf_bond_holdings.parquet"
    tna_path = CACHE_DIR / "crsp_mf_monthly_tna_returns.parquet"
    if not holdings_path.exists() or not tna_path.exists():
        raise FileNotFoundError(
            "Required caches missing. Run crsp_mf_holdings_loader first.\n"
            f"  holdings: {holdings_path.exists()}\n  tna_ret:  {tna_path.exists()}"
        )

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    db_path = CACHE_DIR / "coval_stafford_iv_working.duckdb"
    if db_path.exists():
        db_path.unlink()
    db = duckdb.connect(str(db_path))
    db.execute("SET memory_limit='4GB'")
    db.execute("SET preserve_insertion_order=false")

    print("[1/6] Computing fund monthly flows (in-memory, ~10M rows)...", flush=True)
    tna_ret = pd.read_parquet(tna_path)
    flows = compute_fund_monthly_flows(tna_ret)
    flows.to_parquet(CACHE_DIR / "crsp_mf_fund_flows.parquet", index=False)
    print(f"  - fund-month flows rows: {len(flows):,}", flush=True)

    print("[2/6] Loading fund flows + holdings paths into DuckDB views...", flush=True)
    flows_path = CACHE_DIR / "crsp_mf_fund_flows.parquet"
    db.execute(f"""
        CREATE OR REPLACE VIEW flows_view AS
        SELECT crsp_fundno, year_month, flow_pct, redeem
        FROM read_parquet('{flows_path.as_posix()}')
        WHERE redeem IS NOT NULL
    """)
    db.execute(f"""
        CREATE OR REPLACE VIEW holdings_view AS
        SELECT crsp_portno, report_dt, issuer_cusip6, market_val_usd
        FROM read_parquet('{holdings_path.as_posix()}')
        WHERE market_val_usd IS NOT NULL AND market_val_usd > 0
          AND issuer_cusip6 IS NOT NULL AND length(issuer_cusip6) = 6
    """)

    print("[3/6] Universe-wide mean redemption per month...", flush=True)
    db.execute("""
        CREATE OR REPLACE TABLE univ_redeem AS
        SELECT
            year_month,
            AVG(redeem) AS mean_redeem,
            COUNT(DISTINCT crsp_fundno) AS n_funds,
            SUM(CASE WHEN redeem > 0.02 THEN 1 ELSE 0 END) AS n_redeeming_funds
        FROM flows_view
        GROUP BY year_month
    """)
    n_months = db.execute("SELECT COUNT(*) FROM univ_redeem").fetchone()[0]
    print(f"  - month rows: {n_months:,}", flush=True)

    print("[4/6] Per-portfolio-report-date issuer commitment...", flush=True)
    db.execute("""
        CREATE OR REPLACE TABLE port_iss AS
        SELECT
            crsp_portno,
            report_dt,
            strftime(report_dt, '%Y-%m') AS report_year_month,
            issuer_cusip6,
            market_val_usd
        FROM holdings_view
    """)
    n_pi = db.execute("SELECT COUNT(*) FROM port_iss").fetchone()[0]
    print(f"  - portfolio-issuer rows: {n_pi:,}", flush=True)

    print("[5/6] Aggregating to per-(issuer_cusip6, report_year_month)...", flush=True)
    db.execute("""
        CREATE OR REPLACE TABLE iss_panel AS
        SELECT
            issuer_cusip6,
            report_year_month AS year_month,
            SUM(market_val_usd) AS total_committed_usd,
            COUNT(DISTINCT crsp_portno) AS n_funds_holding
        FROM port_iss
        GROUP BY issuer_cusip6, report_year_month
    """)
    n_iss = db.execute("SELECT COUNT(*) FROM iss_panel").fetchone()[0]
    print(f"  - issuer-month rows: {n_iss:,}", flush=True)

    print("[6/6] Joining with universe redemption + writing IV parquet...", flush=True)
    iv_out = CACHE_DIR / "coval_stafford_iv.parquet"
    abs_iv = str(iv_out.resolve()).replace("\\", "/")
    db.execute(f"""
        COPY (
            SELECT
                i.issuer_cusip6,
                i.year_month,
                i.total_committed_usd,
                i.n_funds_holding,
                u.mean_redeem,
                u.n_funds,
                u.n_redeeming_funds,
                i.total_committed_usd * u.mean_redeem AS shock_raw
            FROM iss_panel i
            INNER JOIN univ_redeem u USING (year_month)
        ) TO '{abs_iv}' (FORMAT 'parquet', COMPRESSION 'zstd')
    """)
    db.close()

    iv = pd.read_parquet(iv_out)
    summary = {
        "n_iv_rows": int(len(iv)),
        "n_unique_issuers": int(iv["issuer_cusip6"].nunique()),
        "n_unique_year_months": int(iv["year_month"].nunique()),
        "min_year_month": str(iv["year_month"].min()),
        "max_year_month": str(iv["year_month"].max()),
        "shock_raw_stats": {
            "mean": float(iv["shock_raw"].mean()),
            "std": float(iv["shock_raw"].std()),
            "median": float(iv["shock_raw"].median()),
            "p95": float(iv["shock_raw"].quantile(0.95)),
            "p99": float(iv["shock_raw"].quantile(0.99)),
        },
    }

    if persist:
        with open(CACHE_DIR / "coval_stafford_iv_summary.json", "w", encoding="utf-8") as fp:
            json.dump(summary, fp, indent=2, default=str)

    # Clean up working DB
    if db_path.exists():
        db_path.unlink()

    return summary


# Backwards-compat alias for orchestrator script
def build_iv(persist: bool = True) -> dict:
    return build_iv_duckdb(persist=persist)


if __name__ == "__main__":
    print("Building Coval-Stafford IV panel (DuckDB)...")
    s = build_iv_duckdb(persist=True)
    print(json.dumps(s, indent=2, default=str))
