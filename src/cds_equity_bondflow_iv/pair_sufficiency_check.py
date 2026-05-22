"""Pair sufficiency check — Phase 0 Day 1 P0-K3 gate.

P0-K3 mechanical kill conditions (CLAUDE.md section-1):
    - (firm, day) tuple count < 50,000  -> universe expand OR Bonferroni-18 relax
    - per-cell n_min < 20                -> Bonferroni-18 relax
    - effective cells < 18               -> abandon

Cells (Bonferroni-36 primary):
    3 GICS-sector buckets × 4 CDS-spread quintiles × 3 bond-flow-shock tiers
Cells (Bonferroni-18 relax):
    3 GICS-sector × 2 bond-flow × 3 CDS-tier

dedup-by-default per (firm_id, trade_date) unique tuple (F6 Lock A).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "cache"


def assign_quintiles(s: pd.Series, n_bins: int = 4) -> pd.Series:
    """Assign quantile bin labels 1..n_bins (lowest=1). Returns NaN where input NaN."""
    valid = s.dropna()
    if len(valid) == 0:
        return pd.Series(index=s.index, dtype="float64")
    try:
        bins = pd.qcut(valid, q=n_bins, labels=list(range(1, n_bins + 1)), duplicates="drop")
    except ValueError:
        return pd.Series(index=s.index, dtype="float64")
    return pd.Series(index=s.index, dtype="float64").combine_first(
        bins.reindex(s.index).astype("float64")
    )


def build_cell_assignments(
    panel: pd.DataFrame,
    sector_col: str = "gics_sector_bucket",
    cds_col: str = "delta_cds_purified",
    flow_col: str = "shock_raw",
    bonferroni: int = 36,
) -> pd.DataFrame:
    """Assign each (firm, day) observation to its Bonferroni cell."""
    if bonferroni == 36:
        n_sec, n_cds, n_flow = 3, 4, 3
    elif bonferroni == 18:
        n_sec, n_cds, n_flow = 3, 3, 2
    else:
        raise ValueError(f"unsupported bonferroni K={bonferroni}")

    out = panel.copy()
    if sector_col not in out.columns:
        out[sector_col] = np.nan
    out["sector_bin"] = out[sector_col].astype("category").cat.codes % n_sec
    out["cds_bin"] = assign_quintiles(out[cds_col], n_bins=n_cds)
    out["flow_bin"] = assign_quintiles(out[flow_col], n_bins=n_flow)
    out["cell_id"] = (
        out["sector_bin"].astype("Int64").astype(str)
        + "_" + out["cds_bin"].astype("Int64").astype(str)
        + "_" + out["flow_bin"].astype("Int64").astype(str)
    )
    return out


def check_pair_sufficiency(panel: pd.DataFrame, persist: bool = True) -> dict:
    """Run P0-K3 pair sufficiency check + cell-power analysis.

    Returns dict with:
        n_firm_day_tuples (dedup-by-default)
        per_cell_n_min / per_cell_n_p50 / per_cell_n_p95
        effective_cells_36 / effective_cells_18
        p0k3_pass / scope_reduce_to_18_needed
    """
    if "issuer_cusip6" not in panel.columns or "exec_dt" not in panel.columns:
        # Allow CDS-side panel naming
        firm_key = "ticker" if "ticker" in panel.columns else "issuer_cusip6"
        day_key = "dt" if "dt" in panel.columns else "exec_dt"
    else:
        firm_key, day_key = "issuer_cusip6", "exec_dt"

    deduped = panel.drop_duplicates(subset=[firm_key, day_key])
    n_pairs = int(len(deduped))

    out = {
        "n_firm_day_tuples_dedup": n_pairs,
        "p0k3_n_pair_threshold": 50_000,
        "p0k3_n_pair_pass": n_pairs >= 50_000,
        "firm_key": firm_key,
        "day_key": day_key,
        "n_unique_firms": int(deduped[firm_key].nunique()),
        "n_unique_days": int(deduped[day_key].nunique()) if day_key in deduped.columns else 0,
    }

    # Cell assignment for both Bonferroni-36 and Bonferroni-18
    for k in (36, 18):
        try:
            cells = build_cell_assignments(deduped, bonferroni=k)
            counts = cells.groupby("cell_id").size()
            counts_valid = counts[~cells["cell_id"].str.contains("<NA>|nan", na=True).reindex(counts.index, fill_value=False)]
            counts_valid = counts[counts.index.notna() & ~counts.index.astype(str).str.contains("<NA>", na=False)]
            n_cells_total = len(counts_valid)
            per_cell_n_min = int(counts_valid.min()) if n_cells_total else 0
            per_cell_n_p50 = int(counts_valid.median()) if n_cells_total else 0
            per_cell_n_p95 = int(counts_valid.quantile(0.95)) if n_cells_total else 0
            effective_cells = int((counts_valid >= 20).sum())
            out[f"bonferroni_{k}"] = {
                "n_cells_total": n_cells_total,
                "per_cell_n_min": per_cell_n_min,
                "per_cell_n_p50": per_cell_n_p50,
                "per_cell_n_p95": per_cell_n_p95,
                "effective_cells_n20plus": effective_cells,
                "p0k3_cell_pass": per_cell_n_min >= 20,
                "p0k3_effective_cells_pass": effective_cells >= (k // 2),
            }
        except (ValueError, KeyError) as e:
            out[f"bonferroni_{k}"] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}

    out["p0k3_pass"] = (
        out["p0k3_n_pair_pass"]
        and out.get("bonferroni_36", {}).get("p0k3_cell_pass", False)
        and out.get("bonferroni_36", {}).get("effective_cells_n20plus", 0) >= 18
    )
    out["scope_reduce_to_18_needed"] = (
        not out["p0k3_pass"]
        and out.get("bonferroni_18", {}).get("p0k3_cell_pass", False)
    )

    if persist:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with open(CACHE_DIR / "pair_sufficiency_day1.json", "w", encoding="utf-8") as fp:
            json.dump(out, fp, indent=2, default=str)

    return out


if __name__ == "__main__":
    panel_path = CACHE_DIR / "merged_iv_panel.parquet"
    if not panel_path.exists():
        # Fall back to CDS firm-day panel (just for n_pair pre-check)
        panel_path = CACHE_DIR / "cds_firm_day.parquet"
    if not panel_path.exists():
        print(f"ERROR: no panel at {panel_path}")
        raise SystemExit(1)
    panel = pd.read_parquet(panel_path)
    print(f"Loaded panel: {len(panel):,} rows from {panel_path.name}")
    out = check_pair_sufficiency(panel, persist=True)
    print(json.dumps(out, indent=2, default=str))
