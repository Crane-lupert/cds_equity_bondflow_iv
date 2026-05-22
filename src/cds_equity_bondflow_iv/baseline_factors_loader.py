"""Layer D baseline factor loader — FF5 + Momentum + GICS sector ETF.

Per CLAUDE.md section-8 lock 15:
    FF5 + Mom + GICS sector ETF (XLF/XLI/XLY/XLK)
    + Acharya-Johnson 2007 OLS lead-lag + Han-Zhou 2020 RFS risk-adjusted CDS

Sources:
    - Ken French data library (CSV download, daily 5-factor + momentum)
    - yfinance (XLF/XLI/XLY/XLK GICS sector ETF historical close)

Output:
    data/cache/ff5_mom_daily.parquet — (date, mktrf, smb, hml, rmw, cma, umd, rf)
    data/cache/sector_etf_daily.parquet — (date, XLF_ret, XLI_ret, XLY_ret, XLK_ret)
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "cache"

FF5_DAILY_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip"
)
MOM_DAILY_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Momentum_Factor_daily_CSV.zip"
)
SECTOR_ETF_TICKERS = ["XLF", "XLI", "XLY", "XLK"]


def _download_zip_csv(url: str, timeout: int = 60) -> bytes:
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    return r.content


def _parse_kf_daily_csv(zip_bytes: bytes, factor_cols: list[str]) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = zf.namelist()
        csv_name = next((n for n in names if n.lower().endswith(".csv")), None)
        if not csv_name:
            raise ValueError(f"No CSV in zip — names: {names}")
        raw = zf.read(csv_name).decode("latin-1")

    # KF daily CSV: skip header rows until the date column appears
    lines = raw.splitlines()
    data_start = 0
    for i, line in enumerate(lines):
        s = line.strip()
        if not s:
            continue
        first_tok = s.split(",")[0].strip()
        if first_tok.isdigit() and len(first_tok) == 8:
            data_start = i
            break

    if data_start == 0:
        raise ValueError("Could not locate data section start")

    data_lines = []
    for line in lines[data_start:]:
        s = line.strip()
        if not s:
            break  # FF files have a blank line separating monthly section
        first_tok = s.split(",")[0].strip()
        if not (first_tok.isdigit() and len(first_tok) == 8):
            break
        data_lines.append(line)

    df = pd.read_csv(io.StringIO("\n".join(data_lines)), header=None)
    df.columns = ["date"] + factor_cols[: df.shape[1] - 1]
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    for c in factor_cols[: df.shape[1] - 1]:
        df[c] = pd.to_numeric(df[c], errors="coerce") / 100.0
    return df


def build_ff5_mom_daily(persist: bool = True) -> dict:
    """Download FF5 daily + Momentum daily, merge to single panel."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    ff5_bytes = _download_zip_csv(FF5_DAILY_URL)
    ff5 = _parse_kf_daily_csv(
        ff5_bytes,
        factor_cols=["mktrf", "smb", "hml", "rmw", "cma", "rf"],
    )

    mom_bytes = _download_zip_csv(MOM_DAILY_URL)
    mom = _parse_kf_daily_csv(mom_bytes, factor_cols=["umd"])

    merged = ff5.merge(mom, on="date", how="left")
    summary = {
        "ff5_rows": int(len(ff5)),
        "mom_rows": int(len(mom)),
        "merged_rows": int(len(merged)),
        "min_date": str(merged["date"].min()),
        "max_date": str(merged["date"].max()),
        "missing_umd_rows": int(merged["umd"].isna().sum()),
    }

    if persist:
        merged.to_parquet(CACHE_DIR / "ff5_mom_daily.parquet", index=False)
        with open(CACHE_DIR / "ff5_mom_daily_summary.json", "w", encoding="utf-8") as fp:
            json.dump(summary, fp, indent=2, default=str)
    return summary


def build_sector_etf_daily(
    tickers: list[str] | None = None,
    start: str = "2002-01-01",
    end: str = "2024-12-31",
    persist: bool = True,
) -> dict:
    """Download daily sector ETF close + compute log returns."""
    import yfinance as yf
    if tickers is None:
        tickers = SECTOR_ETF_TICKERS

    print(f"Downloading {tickers} from yfinance ({start} -> {end})...", flush=True)
    raw = yf.download(tickers, start=start, end=end, progress=False, auto_adjust=True)

    # Reshape: multi-level columns -> single 'date' index + 'TICKER_close', 'TICKER_ret'
    out = pd.DataFrame(index=raw.index)
    out.index.name = "date"
    for t in tickers:
        if ("Close", t) in raw.columns:
            close = raw[("Close", t)].astype(float)
            out[f"{t}_close"] = close
            out[f"{t}_logret"] = np.log(close / close.shift(1))
            out[f"{t}_ret"] = close / close.shift(1) - 1.0
    out = out.reset_index()

    summary = {
        "tickers": tickers,
        "rows": int(len(out)),
        "min_date": str(out["date"].min()),
        "max_date": str(out["date"].max()),
        "n_nonnull_per_ticker": {
            t: int(out.get(f"{t}_ret", pd.Series(dtype=float)).notna().sum())
            for t in tickers
        },
    }

    if persist:
        out.to_parquet(CACHE_DIR / "sector_etf_daily.parquet", index=False)
        with open(CACHE_DIR / "sector_etf_daily_summary.json", "w", encoding="utf-8") as fp:
            json.dump(summary, fp, indent=2, default=str)
    return summary


if __name__ == "__main__":
    print("Downloading Ken French FF5 + momentum daily...")
    s1 = build_ff5_mom_daily(persist=True)
    print(json.dumps(s1, indent=2, default=str))
    print()
    print("Downloading sector ETF (XLF/XLI/XLY/XLK) daily...")
    s2 = build_sector_etf_daily(persist=True)
    print(json.dumps(s2, indent=2, default=str))
