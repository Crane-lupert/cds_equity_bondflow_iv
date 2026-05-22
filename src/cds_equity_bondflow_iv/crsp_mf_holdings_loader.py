"""CRSP Mutual Fund holdings loader for Coval-Stafford instrument.

Loads crsp_q_mutualfunds.holdings (per-fund-quarter security holdings), filters
to bond holdings in our FISD US corporate universe, and joins with
crsp_q_mutualfunds.monthly_tna for fund flow computation.

Coval-Stafford 2007 IV construction depends on:
    1. Per-fund monthly TNA timeseries (monthly_tna)
    2. Per-fund monthly returns (monthly_returns) — for flow_{f,m} =
       TNA_{f,m} - TNA_{f,m-1} * (1 + ret_{f,m})
    3. Per-fund-report-date bond holdings (holdings) — for ownership share
       per issuer_cusip6

Output:
    data/cache/crsp_mf_bond_holdings.parquet — fund × bond cusip × report_dt
    data/cache/crsp_mf_monthly_tna_returns.parquet — fund × month × tna × ret
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd

from cds_equity_bondflow_iv import wrds_courier_adapter as wca

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "cache"


def build_bond_holdings_parquet() -> Path:
    """Filter CRSP MF holdings to bonds in our FISD US corporate universe.

    Writes the filtered slice to data/cache/crsp_mf_bond_holdings.parquet via
    DuckDB COPY. Does NOT load it into Python memory (post-filter parquet can
    still exceed 2GB; downstream consumers should query it via DuckDB SQL).
    """
    fisd_path = CACHE_DIR / "fisd_issue_us_corp.parquet"
    if not fisd_path.exists():
        raise FileNotFoundError(
            f"FISD cache missing: {fisd_path}. Run fisd_metadata_loader first."
        )

    out_path = CACHE_DIR / "crsp_mf_bond_holdings.parquet"
    if out_path.exists():
        # Idempotent: file already written by a prior run
        return out_path

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    db = duckdb.connect(str(wca.PROJECT_DB_PATH), read_only=False)
    db.execute("SET memory_limit='4GB'")
    db.execute("SET preserve_insertion_order=false")

    db.execute(f"""
        CREATE OR REPLACE TEMP VIEW fisd_universe AS
        SELECT DISTINCT issuer_cusip
        FROM read_parquet('{fisd_path.as_posix()}')
        WHERE issuer_cusip IS NOT NULL
    """)

    abs_out = str(out_path.resolve()).replace("\\", "/")
    sql_copy = f"""
    COPY (
        SELECT
            h.crsp_portno,
            TRY_CAST(h.report_dt AS DATE)  AS report_dt,
            TRY_CAST(h.eff_dt AS DATE)     AS eff_dt,
            h.cusip                        AS bond_cusip,
            substr(h.cusip, 1, 6)          AS issuer_cusip6,
            TRY_CAST(h.percent_tna AS DOUBLE)  AS percent_tna,
            TRY_CAST(h.market_val AS DOUBLE)   AS market_val_usd,
            TRY_CAST(h.nbr_shares AS DOUBLE)   AS face_amount,
            h.security_name,
            h.coupon,
            TRY_CAST(h.maturity_dt AS DATE) AS maturity_dt
        FROM crsp_q_mutualfunds.holdings h
        WHERE h.cusip IS NOT NULL
          AND length(h.cusip) >= 6
          AND substr(h.cusip, 1, 6) IN (SELECT issuer_cusip FROM fisd_universe)
          AND TRY_CAST(h.report_dt AS DATE) IS NOT NULL
          AND TRY_CAST(h.market_val AS DOUBLE) > 0
    ) TO '{abs_out}' (FORMAT 'parquet', COMPRESSION 'zstd', ROW_GROUP_SIZE 100000)
    """
    db.execute(sql_copy)
    db.close()
    return out_path


def load_bond_holdings() -> pd.DataFrame:
    """Backward-compat: ensure parquet exists then read back (may OOM for full
    multi-GB filter result). Prefer DuckDB SQL access at consumer."""
    out = build_bond_holdings_parquet()
    return pd.read_parquet(out)


def load_fund_monthly_tna_and_returns() -> pd.DataFrame:
    """Load per-fund monthly TNA and returns for flow computation.

    Uses DuckDB COPY-to-parquet pattern to avoid loading large intermediate
    into Python memory.
    """
    out_path = CACHE_DIR / "crsp_mf_monthly_tna_returns.parquet"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    db = duckdb.connect(str(wca.PROJECT_DB_PATH), read_only=False)
    db.execute("SET memory_limit='4GB'")
    db.execute("SET preserve_insertion_order=false")

    abs_out = str(out_path.resolve()).replace("\\", "/")
    sql_copy = f"""
    COPY (
        SELECT
            t.crsp_fundno,
            TRY_CAST(t.caldt AS DATE) AS dt,
            TRY_CAST(t.mtna AS DOUBLE) AS tna_million,
            TRY_CAST(r.mret AS DOUBLE) AS monthly_return
        FROM crsp_q_mutualfunds.monthly_tna t
        LEFT JOIN crsp_q_mutualfunds.monthly_returns r
          ON t.crsp_fundno = r.crsp_fundno AND t.caldt = r.caldt
        WHERE TRY_CAST(t.caldt AS DATE) IS NOT NULL
          AND TRY_CAST(t.mtna AS DOUBLE) IS NOT NULL
          AND TRY_CAST(t.mtna AS DOUBLE) > 0
    ) TO '{abs_out}' (FORMAT 'parquet', COMPRESSION 'zstd')
    """
    db.execute(sql_copy)
    db.close()
    return pd.read_parquet(out_path)


def build_corporate_bond_fund_universe(
    fund_holdings: pd.DataFrame,
    bond_share_threshold: float = 0.30,
) -> pd.DataFrame:
    """Identify CRSP MFs with substantial corporate bond holdings.

    Per CLAUDE.md section-8: 'Bond MF holding share threshold | 1% AUM' is
    the per-firm bond share for IV qualification, not the per-fund bond-MF
    flag. Here we identify funds whose AGGREGATE corporate bond holdings
    exceed `bond_share_threshold` (e.g., 30%) of TNA — these are the funds
    whose flow shocks have meaningful spillover to corporate bond prices.
    """
    agg = (
        fund_holdings.groupby(["crsp_portno", "report_dt"], as_index=False)
        .agg(total_pct_in_corp_bonds=("percent_tna", "sum"))
    )
    qualifying = agg[agg["total_pct_in_corp_bonds"] >= bond_share_threshold * 100]
    return qualifying


def build_crsp_mf_caches(persist: bool = True) -> dict:
    """Build the CRSP MF holdings + flow caches via DuckDB (memory-bounded).

    Holdings parquet may exceed 2GB; we compute summary stats and qualifying
    fund-quarters via DuckDB SQL rather than loading the whole table into
    Python memory.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/4] Writing bond holdings parquet (DuckDB COPY)...", flush=True)
    holdings_path = build_bond_holdings_parquet()
    print(f"  - holdings parquet: {holdings_path.stat().st_size / 1e6:.1f} MB", flush=True)

    print("[2/4] Loading fund monthly TNA + returns parquet (DuckDB COPY)...", flush=True)
    tna_ret = load_fund_monthly_tna_and_returns()
    print(f"  - tna_ret rows: {len(tna_ret):,}", flush=True)

    print("[3/4] Aggregating holdings summary via DuckDB...", flush=True)
    db = duckdb.connect(":memory:")
    db.execute("SET memory_limit='4GB'")
    db.execute("SET preserve_insertion_order=false")

    abs_hold = str(holdings_path.resolve()).replace("\\", "/")
    row = db.execute(f"""
        SELECT
            COUNT(*) AS n_rows,
            COUNT(DISTINCT crsp_portno) AS n_portfolios,
            COUNT(DISTINCT issuer_cusip6) AS n_issuer_cusip6,
            COUNT(DISTINCT report_dt) AS n_report_dts,
            MIN(report_dt) AS min_report_dt,
            MAX(report_dt) AS max_report_dt
        FROM read_parquet('{abs_hold}')
    """).fetchone()
    n_rows, n_ports, n_iss, n_dts, mn, mx = row
    print(f"  - rows={n_rows:,} portfolios={n_ports:,} "
          f"issuer_cusip6={n_iss:,} report_dts={n_dts}", flush=True)

    print("[4/4] Building qualifying corporate-bond fund-quarter table...", flush=True)
    qual_out = CACHE_DIR / "crsp_mf_qualifying_fund_quarters.parquet"
    abs_qual = str(qual_out.resolve()).replace("\\", "/")
    db.execute(f"""
        COPY (
            SELECT
                crsp_portno,
                report_dt,
                SUM(percent_tna) AS total_pct_in_corp_bonds
            FROM read_parquet('{abs_hold}')
            WHERE percent_tna IS NOT NULL
            GROUP BY crsp_portno, report_dt
            HAVING SUM(percent_tna) >= 30.0
        ) TO '{abs_qual}' (FORMAT 'parquet', COMPRESSION 'zstd')
    """)
    n_qual = db.execute(
        f"SELECT COUNT(*) FROM read_parquet('{abs_qual}')"
    ).fetchone()[0]
    db.close()

    summary = {
        "n_bond_holdings_rows": int(n_rows),
        "n_unique_funds_in_holdings": int(n_ports),
        "n_unique_issuer_cusip6_in_holdings": int(n_iss),
        "n_unique_report_dates": int(n_dts),
        "min_report_dt": str(mn),
        "max_report_dt": str(mx),
        "n_fund_month_tna_rows": int(len(tna_ret)),
        "n_unique_funds_in_tna": int(tna_ret["crsp_fundno"].nunique()) if len(tna_ret) else 0,
        "n_qualifying_fund_quarter_pairs": int(n_qual),
        "holdings_parquet_mb": round(holdings_path.stat().st_size / 1e6, 1),
    }

    if persist:
        with open(CACHE_DIR / "crsp_mf_summary.json", "w", encoding="utf-8") as fp:
            json.dump(summary, fp, indent=2, default=str)

    return summary


if __name__ == "__main__":
    print("Building CRSP MF bond holdings + flow caches...")
    s = build_crsp_mf_caches(persist=True)
    print(json.dumps(s, indent=2, default=str))
