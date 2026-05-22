"""Phase 0 Day 1 OBLIGATORY pipeline runner.

Sequential execution:
    Step 0.1   Markit CDS firm universe (cds_universe_builder)
    Step 0.2a  TRACE corporate bond panel (trace_bond_loader)
    Step 0.2b  CRSP MF holdings + flows  (crsp_mf_holdings_loader)
    Step 0.2c  Markit ticker -> issuer_cusip6 bridge (ticker_mapping)
    Step 0.2d  Equity returns panel (equity_returns_loader)
    Step 0.2e  Coval-Stafford IV  (coval_stafford_instrument)
    Step 0.2f  Merged panel  (merged_panel_builder)
    Step 0.3   Stage 1 F-statistic CRITICAL GATE (weak_instrument_check)
    Step 0.4   2SLS dry-run 20 firms x 100 events (two_sls_estimator)
    Step 0.5   Pair sufficiency check (pair_sufficiency_check)
    Step 0.6   Hausman pilot (hausman_test on dry-run)
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "cache"


def step(label: str, fn, *args, **kwargs) -> dict:
    t0 = time.monotonic()
    try:
        out = fn(*args, **kwargs)
        elapsed = time.monotonic() - t0
        return {"label": label, "ok": True, "elapsed_s": round(elapsed, 2), "result": out}
    except Exception as e:
        elapsed = time.monotonic() - t0
        return {
            "label": label, "ok": False, "elapsed_s": round(elapsed, 2),
            "error": f"{type(e).__name__}: {str(e)[:300]}",
            "traceback": traceback.format_exc()[-2000:],
        }


def main(skip_universe: bool = False) -> dict:
    log: list[dict] = []
    timeline = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%S")}

    if not skip_universe:
        from cds_equity_bondflow_iv.cds_universe_builder import build_universe
        log.append(step("0.1_cds_universe", build_universe, persist=True, force_rebuild=False))
        if not log[-1]["ok"]:
            timeline["final_step"] = "0.1"
            timeline["status"] = "FAILED"
            timeline["log"] = log
            return timeline

    # FISD metadata may already be cached; safe to re-run (idempotent)
    if not (CACHE_DIR / "fisd_issue_us_corp.parquet").exists():
        from cds_equity_bondflow_iv.fisd_metadata_loader import build_fisd_metadata
        log.append(step("0.2_fisd_metadata", build_fisd_metadata, persist=True))
        if not log[-1]["ok"]:
            timeline["final_step"] = "0.2"; timeline["status"] = "FAILED"
            timeline["log"] = log; return timeline

    from cds_equity_bondflow_iv.ticker_mapping import bridge_markit_to_cusip
    log.append(step("0.2c_ticker_bridge", bridge_markit_to_cusip, persist=True))
    if not log[-1]["ok"]:
        timeline["final_step"] = "0.2c"; timeline["status"] = "FAILED"
        timeline["log"] = log; return timeline

    from cds_equity_bondflow_iv.crsp_mf_holdings_loader import build_crsp_mf_caches
    log.append(step("0.2b_crsp_mf_holdings", build_crsp_mf_caches, persist=True))
    if not log[-1]["ok"]:
        timeline["final_step"] = "0.2b"; timeline["status"] = "FAILED"
        timeline["log"] = log; return timeline

    from cds_equity_bondflow_iv.coval_stafford_instrument import build_iv
    log.append(step("0.2e_coval_stafford_iv", build_iv, persist=True))
    if not log[-1]["ok"]:
        timeline["final_step"] = "0.2e"; timeline["status"] = "FAILED"
        timeline["log"] = log; return timeline

    # Equity returns subset to bridged issuer_cusip6
    from cds_equity_bondflow_iv.equity_returns_loader import build_equity_returns_panel
    import pandas as pd
    bridge = pd.read_parquet(CACHE_DIR / "ticker_to_issuer_cusip6.parquet")
    ids = bridge["issuer_cusip6"].dropna().unique().tolist()
    log.append(step("0.2d_equity_returns", build_equity_returns_panel,
                    issuer_cusip6_list=ids, persist=True))
    if not log[-1]["ok"]:
        timeline["final_step"] = "0.2d"; timeline["status"] = "FAILED"
        timeline["log"] = log; return timeline

    from cds_equity_bondflow_iv.merged_panel_builder import build_merged_panel
    log.append(step("0.2f_merge_panel", build_merged_panel, persist=True))
    if not log[-1]["ok"]:
        timeline["final_step"] = "0.2f"; timeline["status"] = "FAILED"
        timeline["log"] = log; return timeline

    panel = pd.read_parquet(CACHE_DIR / "merged_iv_panel.parquet")
    print(f"\n=== Merged panel ready: {len(panel):,} rows ===\n", flush=True)

    from cds_equity_bondflow_iv.pair_sufficiency_check import check_pair_sufficiency
    log.append(step("0.5_pair_sufficiency", check_pair_sufficiency, panel, persist=True))

    from cds_equity_bondflow_iv.weak_instrument_check import run_stage1_critical_gate
    log.append(step("0.3_stage1_f_stat", run_stage1_critical_gate, panel,
                    persist=True, label="primary_coval_stafford"))

    from cds_equity_bondflow_iv.two_sls_estimator import run_2sls_dryrun
    log.append(step("0.4_2sls_dryrun", run_2sls_dryrun, panel,
                    max_firms=20, max_events=100))

    timeline["status"] = "OK" if all(e["ok"] for e in log) else "PARTIAL_OK"
    timeline["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    timeline["log"] = log

    # Persist whole timeline
    with open(CACHE_DIR / "phase0_day1_timeline.json", "w", encoding="utf-8") as fp:
        json.dump(timeline, fp, indent=2, default=str)
    return timeline


if __name__ == "__main__":
    skip = "--skip-universe" in sys.argv
    timeline = main(skip_universe=skip)
    print("\n" + "=" * 70)
    print("PHASE 0 DAY 1 PIPELINE COMPLETE — status:", timeline.get("status"))
    print("=" * 70)
    for entry in timeline["log"]:
        ok = "OK " if entry["ok"] else "FAIL"
        print(f"  {ok}  {entry['label']:30s} {entry['elapsed_s']:>7.1f}s")
        if not entry["ok"]:
            print(f"        error: {entry.get('error')}")
