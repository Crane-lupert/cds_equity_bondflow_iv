"""TRACE corporate bond transaction loader.

Filters trace_enhanced.trace_enhanced to corporate bond transactions on the
FISD US-corporate issue universe (joined via cusip_id == fisd_issue.issue_cusip
or fisd_issue.complete_cusip). Aggregates to per (issuer_cusip6, trd_exctn_dt)
daily transactions panel (volume-weighted average price, total volume, n_trades).

Per CLAUDE.md section-1 (post-2003 transparency, post-2014 ATS reporting),
note structural breaks at 2003-Q3 and 2014. Acknowledged in P0-K6 trigger.

Output:
    data/cache/trace_bond_panel.parquet — (issuer_cusip6, trd_exctn_dt,
                                            vw_price, total_volume_par,
                                            n_trades, n_unique_bonds)
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd

from cds_equity_bondflow_iv import wrds_courier_adapter as wca

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "cache"


def build_trace_panel(persist: bool = True, year_start: int = 2002, year_end: int = 2024) -> dict:
    """Build (issuer_cusip6, date) corporate bond transaction panel."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    fisd_path = CACHE_DIR / "fisd_issue_us_corp.parquet"
    if not fisd_path.exists():
        raise FileNotFoundError(
            f"FISD issue cache missing: {fisd_path}. "
            "Run fisd_metadata_loader.build_fisd_metadata() first."
        )

    db = duckdb.connect(str(wca.PROJECT_DB_PATH), read_only=True)

    # Register the FISD issue universe as a DuckDB view (parquet read).
    # We use both issue_cusip (8-char) and complete_cusip (9-char with checksum)
    # to maximize join coverage with TRACE.cusip_id (which is 9-char with checksum).
    db.execute(f"""
        CREATE OR REPLACE TEMP VIEW fisd_issue_universe AS
        SELECT
            issue_id,
            issuer_id,
            issuer_cusip,
            issue_cusip,
            complete_cusip,
            maturity_dt,
            offering_dt,
            offering_amt,
            principal_amt
        FROM read_parquet('{fisd_path.as_posix()}')
    """)

    # Filter trace_enhanced to corporate bond transactions on our FISD universe.
    # trc_st = 'T' means trade (not cancel/correct).
    # Key columns: cusip_id (9-char), trd_exctn_dt, rptd_pr (price as % of par),
    # entrd_vol_qt (volume in par $), trc_st, scrty_type_cd
    sql = f"""
    WITH trace_filtered AS (
        SELECT
            cusip_id,
            CAST(trd_exctn_dt AS DATE) AS exec_dt,
            TRY_CAST(rptd_pr AS DOUBLE) AS price,
            TRY_CAST(entrd_vol_qt AS DOUBLE) AS volume,
            substr(cusip_id, 1, 6) AS issuer_cusip6
        FROM trace_enhanced.trace_enhanced
        WHERE trc_st = 'T'
          AND cusip_id IS NOT NULL
          AND TRY_CAST(rptd_pr AS DOUBLE) IS NOT NULL
          AND TRY_CAST(entrd_vol_qt AS DOUBLE) IS NOT NULL
          AND TRY_CAST(rptd_pr AS DOUBLE) > 0
          AND TRY_CAST(entrd_vol_qt AS DOUBLE) > 0
          AND CAST(trd_exctn_dt AS DATE) >= DATE '{year_start}-01-01'
          AND CAST(trd_exctn_dt AS DATE) <= DATE '{year_end}-12-31'
    ),
    trace_in_fisd AS (
        SELECT t.*
        FROM trace_filtered t
        WHERE EXISTS (
            SELECT 1 FROM fisd_issue_universe f
            WHERE f.issue_cusip = t.cusip_id
               OR f.complete_cusip = t.cusip_id
               OR f.issuer_cusip = t.issuer_cusip6
        )
    )
    SELECT
        issuer_cusip6,
        exec_dt,
        SUM(price * volume) / SUM(volume)   AS vw_price,
        SUM(volume)                         AS total_volume_par,
        COUNT(*)                            AS n_trades,
        COUNT(DISTINCT cusip_id)            AS n_unique_bonds
    FROM trace_in_fisd
    GROUP BY issuer_cusip6, exec_dt
    """

    df = db.execute(sql).fetch_df()
    db.close()

    summary = {
        "n_issuer_day_rows": int(len(df)),
        "n_unique_issuers_cusip6": int(df["issuer_cusip6"].nunique()) if len(df) else 0,
        "n_unique_dates": int(df["exec_dt"].nunique()) if len(df) else 0,
        "min_date": str(df["exec_dt"].min()) if len(df) else None,
        "max_date": str(df["exec_dt"].max()) if len(df) else None,
        "total_volume_par_USD": float(df["total_volume_par"].sum()) if len(df) else 0.0,
        "year_range": [year_start, year_end],
    }

    if persist:
        df.to_parquet(CACHE_DIR / "trace_bond_panel.parquet", index=False)
        with open(CACHE_DIR / "trace_bond_panel_summary.json", "w", encoding="utf-8") as fp:
            json.dump(summary, fp, indent=2, default=str)

    return summary


if __name__ == "__main__":
    import sys
    yr_start = int(sys.argv[1]) if len(sys.argv) > 1 else 2002
    yr_end = int(sys.argv[2]) if len(sys.argv) > 2 else 2024
    print(f"Building TRACE bond panel for {yr_start}-{yr_end}...")
    s = build_trace_panel(persist=True, year_start=yr_start, year_end=yr_end)
    print(json.dumps(s, indent=2, default=str))
