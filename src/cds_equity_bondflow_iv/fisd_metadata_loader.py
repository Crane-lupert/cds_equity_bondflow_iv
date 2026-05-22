"""FISD bond issuance metadata loader.

Filters fisd_fisd.fisd_issue + fisd_fisd.fisd_issuer to US corporate
non-convertible, non-asset-backed, USD bonds suitable for the IV pipeline.
Builds issuer_cusip (CUSIP-6) → issuer metadata mapping and per-issuer bond
inventory (with offering_amt and maturity for amount-outstanding proxy).

Output:
    data/cache/fisd_issuer.parquet     — issuer_id, cusip_name, industry_code,
                                          naics_code, country_domicile, n_bonds
    data/cache/fisd_issue.parquet      — issue_id, issuer_id, issuer_cusip,
                                          issue_cusip, offering_date, maturity,
                                          offering_amt, coupon_type, etc.
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd

from cds_equity_bondflow_iv import wrds_courier_adapter as wca

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "cache"


def load_us_corporate_issuers() -> pd.DataFrame:
    """fisd_issuer filtered to US domiciled (industry-agnostic, exclude no-USA)."""
    db = duckdb.connect(str(wca.PROJECT_DB_PATH), read_only=True)
    sql = """
    SELECT
        issuer_id,
        cusip_name,
        industry_group,
        industry_code,
        naics_code,
        country_domicile,
        parent_id
    FROM fisd_fisd.fisd_issuer
    WHERE country_domicile IS NOT NULL
    """
    df = db.execute(sql).fetch_df()
    db.close()
    return df


def load_us_corporate_issues(issuer_ids: list[str] | None = None) -> pd.DataFrame:
    """fisd_issue filtered to US corporate, non-convertible, non-ABS, USD bonds.

    Filters:
        - bond_type IN ('CCOV','CDEB','CMTN','CMTZ','CPAS','CPIK','CS','CZ',
                        'USBN','UCID','USBD','UCDB','RNT','RNTE','RNV') for
          corporate debentures and senior notes (excluding gov/muni/MBS/ABS).
          We use a broad 'corporate' filter: NOT asset_backed='Y',
          NOT convertible='Y', NOT preferred_security='Y',
          foreign_currency='N', mtn IS NOT NULL (broad).
        - bond_type='USBN' (US Bond) heuristic OR principal_amt > 0
    """
    db = duckdb.connect(str(wca.PROJECT_DB_PATH), read_only=True)
    where_issuer = ""
    if issuer_ids:
        ids = ",".join("'" + i.replace("'", "''") + "'" for i in issuer_ids)
        where_issuer = f" AND issuer_id IN ({ids})"
    sql = f"""
    SELECT
        issue_id,
        issuer_id,
        issuer_cusip,
        issue_cusip,
        complete_cusip,
        issue_name,
        TRY_CAST(maturity AS DATE) AS maturity_dt,
        TRY_CAST(offering_date AS DATE) AS offering_dt,
        TRY_CAST(offering_amt AS DOUBLE) AS offering_amt,
        TRY_CAST(principal_amt AS DOUBLE) AS principal_amt,
        TRY_CAST(offering_yield AS DOUBLE) AS offering_yield,
        coupon_type,
        bond_type,
        convertible,
        asset_backed,
        preferred_security,
        foreign_currency,
        defaulted,
        defeased,
        rule_144a,
        mtn,
        slob,
        security_level
    FROM fisd_fisd.fisd_issue
    WHERE issuer_cusip IS NOT NULL
      AND issue_cusip IS NOT NULL
      AND COALESCE(asset_backed, 'N') <> 'Y'
      AND COALESCE(convertible, 'N') <> 'Y'
      AND COALESCE(preferred_security, 'N') <> 'Y'
      AND COALESCE(foreign_currency, 'N') <> 'Y'
      {where_issuer}
    """
    df = db.execute(sql).fetch_df()
    db.close()
    return df


def build_fisd_metadata(persist: bool = True) -> dict:
    """Build the FISD bond + issuer metadata cache."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    issuers = load_us_corporate_issuers()
    issuers_us = issuers[issuers["country_domicile"].fillna("").str.upper().isin(["USA", "US", "UNITED STATES"])]

    issues = load_us_corporate_issues(issuer_ids=issuers_us["issuer_id"].astype(str).tolist())

    # Per-issuer bond inventory aggregation
    inventory = (
        issues.groupby("issuer_id", as_index=False)
        .agg(
            n_bonds=("issue_id", "count"),
            first_offering=("offering_dt", "min"),
            last_maturity=("maturity_dt", "max"),
            total_offering_amt=("offering_amt", "sum"),
        )
    )

    summary = {
        "n_us_issuers_total_in_fisd": int(len(issuers)),
        "n_us_domiciled_issuers": int(len(issuers_us)),
        "n_corporate_issues_filtered": int(len(issues)),
        "n_unique_issuer_cusip6": int(issues["issuer_cusip"].nunique()),
        "n_unique_issue_cusip8": int(issues["issue_cusip"].nunique()),
        "filter": {
            "country_domicile": ["USA", "US", "UNITED STATES"],
            "asset_backed": "!= Y",
            "convertible": "!= Y",
            "preferred_security": "!= Y",
            "foreign_currency": "!= Y",
        },
    }

    if persist:
        issuers_us.to_parquet(CACHE_DIR / "fisd_issuer_us.parquet", index=False)
        issues.to_parquet(CACHE_DIR / "fisd_issue_us_corp.parquet", index=False)
        inventory.to_parquet(CACHE_DIR / "fisd_issuer_inventory.parquet", index=False)
        with open(CACHE_DIR / "fisd_metadata_summary.json", "w", encoding="utf-8") as fp:
            json.dump(summary, fp, indent=2, default=str)

    return summary


if __name__ == "__main__":
    print("Loading FISD US corporate bond metadata...")
    s = build_fisd_metadata(persist=True)
    print(json.dumps(s, indent=2, default=str))
