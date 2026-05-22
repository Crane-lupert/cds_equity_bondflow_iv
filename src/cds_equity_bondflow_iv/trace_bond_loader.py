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

    db = duckdb.connect(str(wca.PROJECT_DB_PATH), read_only=False)

    # Issuer-level pre-filter is cheaper than per-row EXISTS subquery — use
    # issuer_cusip6 IN (...) which prunes via predicate pushdown.
    db.execute(f"""
        CREATE OR REPLACE TEMP VIEW fisd_issuer_cusip6_set AS
        SELECT DISTINCT issuer_cusip AS issuer_cusip6
        FROM read_parquet('{fisd_path.as_posix()}')
        WHERE issuer_cusip IS NOT NULL
    """)

    sql = f"""
    SELECT
        substr(cusip_id, 1, 6) AS issuer_cusip6,
        CAST(trd_exctn_dt AS DATE) AS exec_dt,
        SUM(TRY_CAST(rptd_pr AS DOUBLE) * TRY_CAST(entrd_vol_qt AS DOUBLE))
            / SUM(TRY_CAST(entrd_vol_qt AS DOUBLE)) AS vw_price,
        SUM(TRY_CAST(entrd_vol_qt AS DOUBLE)) AS total_volume_par,
        COUNT(*) AS n_trades,
        COUNT(DISTINCT cusip_id) AS n_unique_bonds
    FROM trace_enhanced.trace_enhanced
    WHERE trc_st = 'T'
      AND cusip_id IS NOT NULL
      AND TRY_CAST(rptd_pr AS DOUBLE) IS NOT NULL
      AND TRY_CAST(entrd_vol_qt AS DOUBLE) IS NOT NULL
      AND TRY_CAST(rptd_pr AS DOUBLE) > 0
      AND TRY_CAST(entrd_vol_qt AS DOUBLE) > 0
      AND CAST(trd_exctn_dt AS DATE) >= DATE '{year_start}-01-01'
      AND CAST(trd_exctn_dt AS DATE) <= DATE '{year_end}-12-31'
      AND substr(cusip_id, 1, 6) IN (SELECT issuer_cusip6 FROM fisd_issuer_cusip6_set)
    GROUP BY issuer_cusip6, exec_dt
    """

    # DuckDB COPY-to-parquet pattern (avoid OOM on 447M-row trace_enhanced)
    out_path = CACHE_DIR / "trace_bond_panel.parquet"
    abs_out = str(out_path.resolve()).replace("\\", "/")
    db.execute("SET memory_limit='4GB'")
    db.execute("SET preserve_insertion_order=false")
    db.execute(f"COPY ({sql}) TO '{abs_out}' (FORMAT 'parquet', COMPRESSION 'zstd', ROW_GROUP_SIZE 100000)")
    db.close()

    # Read back summary stats only (small)
    db2 = duckdb.connect(":memory:")
    row = db2.execute(
        f"SELECT COUNT(*) n, COUNT(DISTINCT issuer_cusip6) ni, "
        f"COUNT(DISTINCT exec_dt) nd, MIN(exec_dt) mn, MAX(exec_dt) mx, "
        f"SUM(total_volume_par) tv "
        f"FROM read_parquet('{abs_out}')"
    ).fetchone()
    db2.close()
    n_rows, n_iss, n_dts, mn, mx, total_vol = row

    summary = {
        "n_issuer_day_rows": int(n_rows),
        "n_unique_issuers_cusip6": int(n_iss) if n_iss else 0,
        "n_unique_dates": int(n_dts) if n_dts else 0,
        "min_date": str(mn) if mn else None,
        "max_date": str(mx) if mx else None,
        "total_volume_par_USD": float(total_vol) if total_vol else 0.0,
        "year_range": [year_start, year_end],
        "trace_panel_parquet_mb": round(out_path.stat().st_size / 1e6, 1),
    }

    if persist:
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
