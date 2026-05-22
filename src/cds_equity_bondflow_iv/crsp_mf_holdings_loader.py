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


def load_bond_holdings() -> pd.DataFrame:
    """Filter CRSP MF holdings to bonds in our FISD US corporate universe.

    Uses DuckDB-side COPY to parquet to avoid pulling 450M-row intermediate
    into Python memory. Reads back the (much smaller) filtered parquet.
    """
    fisd_path = CACHE_DIR / "fisd_issue_us_corp.parquet"
    if not fisd_path.exists():
        raise FileNotFoundError(
            f"FISD cache missing: {fisd_path}. Run fisd_metadata_loader first."
        )

    out_path = CACHE_DIR / "crsp_mf_bond_holdings.parquet"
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

    # Read back the filtered parquet (small now)
    return pd.read_parquet(out_path)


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
    """Build the CRSP MF holdings + flow caches."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/3] Loading bond holdings (filter on FISD US corp universe)...")
    holdings = load_bond_holdings()

    print("[2/3] Loading fund monthly TNA + returns...")
    tna_ret = load_fund_monthly_tna_and_returns()

    print("[3/3] Identifying corporate bond fund universe...")
    qualifying = build_corporate_bond_fund_universe(holdings)

    summary = {
        "n_bond_holdings_rows": int(len(holdings)),
        "n_unique_funds_in_holdings": int(holdings["crsp_portno"].nunique()) if len(holdings) else 0,
        "n_unique_issuer_cusip6_in_holdings": int(holdings["issuer_cusip6"].nunique()) if len(holdings) else 0,
        "n_unique_report_dates": int(holdings["report_dt"].nunique()) if len(holdings) else 0,
        "min_report_dt": str(holdings["report_dt"].min()) if len(holdings) else None,
        "max_report_dt": str(holdings["report_dt"].max()) if len(holdings) else None,
        "n_fund_month_tna_rows": int(len(tna_ret)),
        "n_unique_funds_in_tna": int(tna_ret["crsp_fundno"].nunique()) if len(tna_ret) else 0,
        "n_qualifying_fund_quarter_pairs": int(len(qualifying)),
    }

    if persist:
        # holdings + tna_ret parquets already written by DuckDB COPY in their
        # respective load_* functions; just persist auxiliary outputs.
        qualifying.to_parquet(CACHE_DIR / "crsp_mf_qualifying_fund_quarters.parquet", index=False)
        with open(CACHE_DIR / "crsp_mf_summary.json", "w", encoding="utf-8") as fp:
            json.dump(summary, fp, indent=2, default=str)

    return summary


if __name__ == "__main__":
    print("Building CRSP MF bond holdings + flow caches...")
    s = build_crsp_mf_caches(persist=True)
    print(json.dumps(s, indent=2, default=str))
