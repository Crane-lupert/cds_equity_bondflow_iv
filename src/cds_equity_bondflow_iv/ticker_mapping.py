"""Bridge: Markit CDS ticker -> issuer_cusip6 mapping.

Markit CDS uses ticker symbols (often the equity ticker but not always).
To merge with FISD bonds (keyed on issuer_cusip6) we need a cross-walk.

Strategy:
    1. Take Markit (ticker, shortname) pairs from the CDS universe
    2. Match against comp_na_daily_all.names (gvkey + ticker + cusip + name)
       on ticker first, fall back to fuzzy name match on shortname
    3. Extract issuer_cusip6 = substr(comp_names.cusip, 1, 6)

Output:
    data/cache/ticker_to_issuer_cusip6.parquet — (markit_ticker, gvkey,
        comp_tic, comp_cusip, issuer_cusip6, comp_name, match_method, score)
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd
from rapidfuzz import fuzz, process

from cds_equity_bondflow_iv import wrds_courier_adapter as wca

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "cache"


def load_comp_names() -> pd.DataFrame:
    """Pull comp_na_daily_all.names (ticker + cusip + name)."""
    db = duckdb.connect(str(wca.PROJECT_DB_PATH), read_only=True)
    sql = """
    SELECT gvkey, tic, cusip, conm, year1, year2, cik, gsubind, gind
    FROM comp_na_daily_all.names
    WHERE tic IS NOT NULL
      AND cusip IS NOT NULL
      AND length(cusip) >= 6
    """
    df = db.execute(sql).fetch_df()
    db.close()
    return df


def load_comp_company_gics() -> pd.DataFrame:
    """Pull comp_na_daily_all.company GICS sector + sub-industry mapping."""
    db = duckdb.connect(str(wca.PROJECT_DB_PATH), read_only=True)
    sql = """
    SELECT gvkey, conm, gsector, ggroup, gind, gsubind, sic, naics, state, loc
    FROM comp_na_daily_all.company
    WHERE loc = 'USA'
    """
    df = db.execute(sql).fetch_df()
    db.close()
    return df


def _normalize_name(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.upper().strip()
    for suf in (" INC", " CORP", " LTD", " CO", " PLC", " LLC", " THE ",
                " GROUP", " HOLDINGS", " HLDGS", " GP", " LP"):
        s = s.replace(suf, " ")
    s = " ".join(s.split())
    return s


def bridge_markit_to_cusip(
    universe_path: Path | None = None,
    persist: bool = True,
    fuzzy_threshold: int = 85,
) -> dict:
    """Build markit_ticker -> issuer_cusip6 bridge via 2-stage match."""
    if universe_path is None:
        universe_path = CACHE_DIR / "cds_universe.parquet"
    if not universe_path.exists():
        raise FileNotFoundError(f"CDS universe missing: {universe_path}")

    universe = pd.read_parquet(universe_path)
    names = load_comp_names()
    company = load_comp_company_gics()

    # Stage 1 — exact ticker match (Markit ticker == comp tic, case-insensitive)
    universe["mk_tic_up"] = universe["ticker"].astype(str).str.upper().str.strip()
    names["tic_up"] = names["tic"].astype(str).str.upper().str.strip()
    names["issuer_cusip6"] = names["cusip"].astype(str).str.slice(0, 6)

    # For names with multiple period entries per (tic, cusip), take most-recent
    names_dedup = (
        names.sort_values(["tic_up", "year2"], na_position="first")
        .drop_duplicates(["tic_up"], keep="last")
    )

    s1 = universe.merge(
        names_dedup[["tic_up", "gvkey", "tic", "cusip", "conm", "issuer_cusip6"]],
        left_on="mk_tic_up", right_on="tic_up", how="left",
    )
    s1["match_method"] = s1["gvkey"].apply(
        lambda x: "exact_ticker" if isinstance(x, str) and x else None
    )
    s1["match_score"] = s1["match_method"].apply(lambda m: 100 if m else None)

    # Stage 2 — fuzzy name match for unmatched
    unmatched_mask = s1["gvkey"].isna() | (s1["gvkey"].astype(str) == "")
    unmatched = s1[unmatched_mask].copy()

    if len(unmatched):
        # Build name -> (gvkey, cusip, ...) lookup from comp_na_daily_all.names
        names_unique = names.dropna(subset=["conm"]).drop_duplicates("gvkey")
        names_unique["conm_norm"] = names_unique["conm"].apply(_normalize_name)
        name_to_row = {row["conm_norm"]: row for _, row in names_unique.iterrows()}
        choices = [k for k in name_to_row.keys() if k]

        fuzzy_results = []
        for _, row in unmatched.iterrows():
            target = _normalize_name(row.get("shortname", ""))
            if not target or not choices:
                fuzzy_results.append((None, None, None, None, None, 0))
                continue
            best = process.extractOne(target, choices, scorer=fuzz.token_sort_ratio)
            if best and best[1] >= fuzzy_threshold:
                src = name_to_row[best[0]]
                fuzzy_results.append((
                    src["gvkey"], src.get("tic"), src["cusip"], src["conm"],
                    src["issuer_cusip6"], int(best[1])
                ))
            else:
                fuzzy_results.append((None, None, None, None, None,
                                      int(best[1]) if best else 0))

        fz = pd.DataFrame(
            fuzzy_results,
            columns=["gvkey_f", "tic_f", "cusip_f", "conm_f", "issuer_cusip6_f", "score_f"],
            index=unmatched.index,
        )
        unmatched_filled = unmatched.assign(
            gvkey=fz["gvkey_f"], tic=fz["tic_f"], cusip=fz["cusip_f"],
            conm=fz["conm_f"], issuer_cusip6=fz["issuer_cusip6_f"],
            match_method=fz["gvkey_f"].apply(
                lambda x: "fuzzy_name" if isinstance(x, str) and x else None
            ),
            match_score=fz["score_f"],
        )
        s1.update(unmatched_filled[["gvkey", "tic", "cusip", "conm",
                                     "issuer_cusip6", "match_method", "match_score"]])

    # Attach GICS sector via gvkey
    out = s1.merge(
        company[["gvkey", "gsector", "ggroup", "gind", "gsubind"]],
        on="gvkey", how="left",
    )

    out = out[[
        "ticker", "shortname", "sector",
        "gvkey", "tic", "cusip", "conm", "issuer_cusip6",
        "gsector", "ggroup", "gind", "gsubind",
        "match_method", "match_score",
    ]].rename(columns={
        "ticker": "markit_ticker",
        "shortname": "markit_shortname",
        "sector": "markit_sector",
        "tic": "comp_tic",
        "cusip": "comp_cusip",
        "conm": "comp_conm",
    })

    summary = {
        "n_markit_firms": int(len(out)),
        "n_matched_exact_ticker": int((out["match_method"] == "exact_ticker").sum()),
        "n_matched_fuzzy_name": int((out["match_method"] == "fuzzy_name").sum()),
        "n_unmatched": int(out["match_method"].isna().sum()),
        "fuzzy_threshold": fuzzy_threshold,
        "n_with_issuer_cusip6": int(out["issuer_cusip6"].notna().sum()),
        "n_with_gics_sector": int(out["gsector"].notna().sum()),
    }

    if persist:
        out.to_parquet(CACHE_DIR / "ticker_to_issuer_cusip6.parquet", index=False)
        with open(CACHE_DIR / "ticker_to_issuer_cusip6_summary.json", "w",
                  encoding="utf-8") as fp:
            json.dump(summary, fp, indent=2, default=str)

    return summary


if __name__ == "__main__":
    print("Building Markit ticker -> issuer_cusip6 bridge...")
    s = bridge_markit_to_cusip(persist=True)
    print(json.dumps(s, indent=2, default=str))
