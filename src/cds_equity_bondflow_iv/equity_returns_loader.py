"""CRSP daily equity returns loader for Stage 2 outcome variable.

For each (issuer_cusip6, trade_date) in the CDS-IV panel, computes T+h
cumulative log returns for h in {1,2,3,4,5} via CRSP daily stock file (dsf).

Bridges:
    issuer_cusip6 → crsp_a_stock.dsenames.ncusip[0:6] → permno
    permno × date → crsp_a_stock.dsf.ret  (1d simple return)

Output:
    data/cache/equity_returns_panel.parquet — (permno, issuer_cusip6, dt,
        ret_d, ret_T1..ret_T5)  (one row per firm-day; forward returns
        computed as cumulative log return T+1..T+h)
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd

from cds_equity_bondflow_iv import wrds_courier_adapter as wca

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "cache"


def load_permno_to_issuer_cusip6_map() -> pd.DataFrame:
    """crsp_a_stock.dsenames -> (permno, issuer_cusip6, namedt, nameendt)."""
    db = duckdb.connect(str(wca.PROJECT_DB_PATH), read_only=True)
    sql = """
    SELECT
        CAST(permno AS BIGINT) AS permno,
        TRY_CAST(namedt AS DATE) AS namedt,
        TRY_CAST(nameendt AS DATE) AS nameendt,
        ncusip,
        ticker,
        comnam,
        substr(ncusip, 1, 6) AS issuer_cusip6
    FROM crsp_a_stock.dsenames
    WHERE ncusip IS NOT NULL AND length(ncusip) >= 6
      AND permno IS NOT NULL
    """
    df = db.execute(sql).fetch_df()
    db.close()
    return df


def build_equity_returns_panel(
    issuer_cusip6_list: list[str] | None = None,
    date_start: str = "2002-01-01",
    date_end: str = "2024-12-31",
    persist: bool = True,
) -> dict:
    """Build daily equity returns + T+1..T+5 forward cumulative log returns."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    db = duckdb.connect(str(wca.PROJECT_DB_PATH), read_only=True)

    # Subset filter via temp table
    if issuer_cusip6_list:
        ids_sql = ",".join("'" + i + "'" for i in issuer_cusip6_list if isinstance(i, str))
        if ids_sql:
            issuer_filter = f"AND substr(ncusip, 1, 6) IN ({ids_sql})"
        else:
            issuer_filter = ""
    else:
        issuer_filter = ""

    # DuckDB COPY-to-parquet pattern to avoid loading 107M-row dsf intermediate
    # into Python memory. Reads back the small filtered parquet.
    raw_out_path = CACHE_DIR / "equity_returns_raw.parquet"
    abs_raw_out = str(raw_out_path.resolve()).replace("\\", "/")

    db.close()
    db = duckdb.connect(str(wca.PROJECT_DB_PATH), read_only=False)
    db.execute("SET memory_limit='4GB'")
    db.execute("SET preserve_insertion_order=false")

    sql_copy = f"""
    COPY (
        WITH names AS (
            SELECT
                CAST(permno AS BIGINT) AS permno,
                TRY_CAST(namedt AS DATE) AS namedt,
                TRY_CAST(nameendt AS DATE) AS nameendt,
                substr(ncusip, 1, 6) AS issuer_cusip6
            FROM crsp_a_stock.dsenames
            WHERE ncusip IS NOT NULL AND length(ncusip) >= 6
              AND permno IS NOT NULL
              {issuer_filter}
        )
        SELECT
            CAST(d.permno AS BIGINT) AS permno,
            n.issuer_cusip6,
            TRY_CAST(d.date AS DATE) AS dt,
            TRY_CAST(d.ret AS DOUBLE) AS ret_d,
            TRY_CAST(d.prc AS DOUBLE) AS prc,
            TRY_CAST(d.vol AS DOUBLE) AS vol
        FROM crsp_a_stock.dsf d
        JOIN names n
          ON CAST(d.permno AS BIGINT) = n.permno
         AND TRY_CAST(d.date AS DATE) BETWEEN n.namedt AND COALESCE(n.nameendt, DATE '2099-12-31')
        WHERE TRY_CAST(d.date AS DATE) BETWEEN DATE '{date_start}' AND DATE '{date_end}'
          AND TRY_CAST(d.ret AS DOUBLE) IS NOT NULL
    ) TO '{abs_raw_out}' (FORMAT 'parquet', COMPRESSION 'zstd', ROW_GROUP_SIZE 100000)
    """
    print(f"[1/2] Pulling dsf returns rows (date {date_start}..{date_end}) via COPY...",
          flush=True)
    db.execute(sql_copy)
    db.close()

    df = pd.read_parquet(raw_out_path)
    print(f"  - rows: {len(df):,}", flush=True)

    if not len(df):
        return {"status": "EMPTY", "n_rows": 0}

    # Compute T+1..T+5 forward cumulative log returns per (permno) timeseries
    print("[2/2] Computing T+1..T+5 forward returns...", flush=True)
    import numpy as np
    df = df.sort_values(["permno", "dt"]).reset_index(drop=True)
    df["log_ret_d"] = np.log1p(df["ret_d"].astype(float))

    for h in (1, 2, 3, 4, 5):
        # Forward cumulative log return from t+1 to t+h
        # equiv: sum of log_ret_d_{t+1} .. log_ret_d_{t+h}
        rolling = (
            df.groupby("permno")["log_ret_d"]
            .transform(lambda s: s.shift(-h).rolling(window=h, min_periods=h).sum().shift(-(h - 1)))
        )
        # Simpler: rolling sum of next h returns
        rolling2 = (
            df.groupby("permno")["log_ret_d"]
            .transform(lambda s: s.rolling(window=h, min_periods=h).sum().shift(-h))
        )
        df[f"equity_ret_T_plus_{h}"] = rolling2

    summary = {
        "n_rows": int(len(df)),
        "n_unique_permno": int(df["permno"].nunique()),
        "n_unique_issuer_cusip6": int(df["issuer_cusip6"].nunique()),
        "min_dt": str(df["dt"].min()),
        "max_dt": str(df["dt"].max()),
        "n_T1_nonnull": int(df["equity_ret_T_plus_1"].notna().sum()),
        "n_T5_nonnull": int(df["equity_ret_T_plus_5"].notna().sum()),
    }

    if persist:
        df[["permno", "issuer_cusip6", "dt", "ret_d", "prc", "vol",
            "equity_ret_T_plus_1", "equity_ret_T_plus_2",
            "equity_ret_T_plus_3", "equity_ret_T_plus_4",
            "equity_ret_T_plus_5"]].to_parquet(
            CACHE_DIR / "equity_returns_panel.parquet", index=False
        )
        with open(CACHE_DIR / "equity_returns_panel_summary.json", "w",
                  encoding="utf-8") as fp:
            json.dump(summary, fp, indent=2, default=str)

    return summary


if __name__ == "__main__":
    import sys
    # Optional: use bridge issuer_cusip6 list to subset
    bridge_path = CACHE_DIR / "ticker_to_issuer_cusip6.parquet"
    if bridge_path.exists():
        bridge = pd.read_parquet(bridge_path)
        ids = bridge["issuer_cusip6"].dropna().unique().tolist()
        print(f"Filtering to {len(ids)} issuer_cusip6 from bridge", flush=True)
    else:
        ids = None
    s = build_equity_returns_panel(issuer_cusip6_list=ids, persist=True)
    print(json.dumps(s, indent=2, default=str))
