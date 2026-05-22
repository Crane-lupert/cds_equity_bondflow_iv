"""Markit CDS 5Y senior unsecured liquid quote universe builder (2002-2024).

Filters (per CLAUDE.md section-1 lock 11, ample universe):
    - region   = 'N.Amer'
    - country  = 'United States'
    - tier     = 'SNRFOR'  (Senior Unsecured Foreign, primary corporate convention)
    - currency = 'USD'
    - tenor    = '5Y'
    - parspread IS NOT NULL  (active quote)

Optimization: aggregation runs entirely inside DuckDB (per (ticker, date) →
one row), so each year returns ~50K firm-day rows instead of ~10M raw rows.
Per-year parquet written incrementally to data/cache/cds_year_<YYYY>.parquet.
Universe roll-up reads back the per-year parquets (small, parallelizable).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import duckdb
import pandas as pd

from cds_equity_bondflow_iv import wrds_courier_adapter as wca

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "cache"

YEARS = list(range(2002, 2025))

FILTER_TIER = "SNRFOR"
FILTER_CURRENCY = "USD"
FILTER_TENOR = "5Y"
FILTER_REGION = "N.Amer"
FILTER_COUNTRY = "United States"


def _table_exists(db: duckdb.DuckDBPyConnection, schema: str, table: str) -> bool:
    row = db.execute(
        "SELECT COUNT(*) FROM information_schema.tables "
        f"WHERE table_schema = '{schema}' AND table_name = '{table}'"
    ).fetchone()
    return bool(row and row[0] > 0)


def aggregate_year_in_duckdb(db: duckdb.DuckDBPyConnection, year: int, out_path: Path) -> dict:
    """Aggregate one year inside DuckDB to (ticker, date) panel; write parquet."""
    table = f"cds{year}"
    if not _table_exists(db, "markit_cds", table):
        return {"year": year, "rows": 0, "firms": 0, "skipped": "missing_table"}

    abs_out = str(out_path.resolve()).replace("\\", "/")

    sql = f"""
    COPY (
        SELECT
            ticker,
            CAST(date AS DATE) AS dt,
            -- first-value (deterministic via min/max for redcode/shortname/sector consistency)
            MIN(redcode) AS redcode,
            MIN(shortname) AS shortname,
            MIN(sector) AS sector,
            MIN(avrating) AS avrating,
            AVG(TRY_CAST(parspread AS DOUBLE)) AS parspread,
            AVG(TRY_CAST(convspreard AS DOUBLE)) AS convspread,
            COUNT(*) AS n_raw_rows
        FROM markit_cds.{table}
        WHERE region = '{FILTER_REGION}'
          AND country = '{FILTER_COUNTRY}'
          AND tier = '{FILTER_TIER}'
          AND currency = '{FILTER_CURRENCY}'
          AND tenor = '{FILTER_TENOR}'
          AND ticker IS NOT NULL
          AND ticker <> ''
          AND (TRY_CAST(parspread AS DOUBLE) IS NOT NULL
               OR TRY_CAST(convspreard AS DOUBLE) IS NOT NULL)
        GROUP BY ticker, CAST(date AS DATE)
    ) TO '{abs_out}' (FORMAT 'parquet')
    """
    t0 = time.monotonic()
    db.execute(sql)
    elapsed = time.monotonic() - t0

    # Read back small stats only
    row_count = db.execute(
        f"SELECT COUNT(*) c, COUNT(DISTINCT ticker) f, MIN(dt) mn, MAX(dt) mx "
        f"FROM read_parquet('{abs_out}')"
    ).fetchone()
    rows, firms, mn, mx = row_count

    return {
        "year": year,
        "rows": int(rows),
        "firms": int(firms),
        "min_date": str(mn),
        "max_date": str(mx),
        "elapsed_s": round(elapsed, 2),
    }


def build_universe(persist: bool = True, force_rebuild: bool = False) -> dict:
    """Build the full 2002-2024 Markit CDS firm universe via DuckDB-side aggregation."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    db = duckdb.connect(str(wca.PROJECT_DB_PATH), read_only=False)

    per_year_stats: list[dict] = []

    for year in YEARS:
        out_path = CACHE_DIR / f"cds_year_{year}.parquet"
        if out_path.exists() and not force_rebuild:
            row_count = db.execute(
                f"SELECT COUNT(*) c, COUNT(DISTINCT ticker) f, MIN(dt) mn, MAX(dt) mx "
                f"FROM read_parquet('{out_path.as_posix()}')"
            ).fetchone()
            rows, firms, mn, mx = row_count
            stat = {"year": year, "rows": int(rows), "firms": int(firms),
                    "min_date": str(mn), "max_date": str(mx), "cached": True}
        else:
            print(f"[year {year}] aggregating...", flush=True)
            stat = aggregate_year_in_duckdb(db, year, out_path)
            print(f"[year {year}] rows={stat.get('rows')} firms={stat.get('firms')} "
                  f"elapsed={stat.get('elapsed_s')}s", flush=True)
        per_year_stats.append(stat)

    # Roll-up across per-year parquets — all aggregated, tiny
    print("[rollup] reading per-year parquets + computing universe...", flush=True)
    parquet_glob = (CACHE_DIR / "cds_year_*.parquet").as_posix()
    daily = db.execute(f"""
        SELECT ticker, dt, redcode, shortname, sector, avrating,
               parspread, convspread, n_raw_rows
        FROM read_parquet('{parquet_glob}')
    """).fetch_df()

    universe = (
        daily.groupby("ticker", as_index=False)
        .agg(
            redcode=("redcode", lambda s: s.dropna().mode().iloc[0] if not s.dropna().empty else None),
            shortname=("shortname", lambda s: s.dropna().mode().iloc[0] if not s.dropna().empty else None),
            sector=("sector", lambda s: s.dropna().mode().iloc[0] if not s.dropna().empty else None),
            avrating_modal=("avrating", lambda s: s.dropna().mode().iloc[0] if not s.dropna().empty else None),
            period_start=("dt", "min"),
            period_end=("dt", "max"),
            cds_traded_days=("dt", "nunique"),
            avg_parspread_bp=("parspread", "mean"),
        )
        .sort_values("cds_traded_days", ascending=False)
        .reset_index(drop=True)
    )

    summary = {
        "status": "OK",
        "n_firms_total": int(len(universe)),
        "n_firms_traded_>= 250_days": int((universe["cds_traded_days"] >= 250).sum()),
        "n_firms_traded_>= 1000_days": int((universe["cds_traded_days"] >= 1000).sum()),
        "n_firms_traded_>= 2000_days": int((universe["cds_traded_days"] >= 2000).sum()),
        "n_firm_day_tuples": int(len(daily)),
        "n_years_covered": len([s for s in per_year_stats if s.get("rows", 0) > 0]),
        "per_year_stats": per_year_stats,
        "filter": {
            "region": FILTER_REGION,
            "country": FILTER_COUNTRY,
            "tier": FILTER_TIER,
            "currency": FILTER_CURRENCY,
            "tenor": FILTER_TENOR,
        },
    }

    if persist:
        universe.to_parquet(CACHE_DIR / "cds_universe.parquet", index=False)
        daily.to_parquet(CACHE_DIR / "cds_firm_day.parquet", index=False)
        with open(CACHE_DIR / "cds_universe_summary.json", "w", encoding="utf-8") as fp:
            json.dump(summary, fp, indent=2, default=str)

    db.close()
    return summary


if __name__ == "__main__":
    force = "--force" in sys.argv
    print("Building Markit CDS US Senior 5Y USD firm universe 2002-2024...")
    print(f"Force rebuild: {force}")
    s = build_universe(persist=True, force_rebuild=force)
    print()
    print("=== summary ===")
    print(json.dumps({k: v for k, v in s.items() if k != "per_year_stats"}, indent=2, default=str))
    print()
    print("=== per-year ===")
    for stat in s.get("per_year_stats", []):
        ws = "cached" if stat.get("cached") else ("skipped" if stat.get("skipped") else "fresh")
        print(f"  {stat['year']}: rows={stat['rows']:>10d} firms={stat['firms']:>5d} "
              f"{stat.get('min_date','?')} -> {stat.get('max_date','?')} [{ws}]")
