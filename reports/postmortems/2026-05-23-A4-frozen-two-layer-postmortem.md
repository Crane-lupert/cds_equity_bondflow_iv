# A4 cds_equity_bondflow_iv — Frozen-Two-Layer post-mortem (markdown only)

**Date**: 2026-05-23 (autonomous overnight session)
**Outcome class**: frozen-two-layer (CLAUDE.md section-5)
**Trigger**: P1-K6 — B2 Lock 5 sub-period sign reversal at h=1, h=2, h=4, h=5

This is a **markdown-only minimal extraction** per `feedback_frozen_two_layer_minimal_extraction`. No paper rewrite.

## What we hypothesized

Coval-Stafford 2007 bond MF redemption-shock IV would identify a causally-clean CDS-equity propagation in the post-2002 CDS market. Acharya-Johnson 2007 found CDS leads equity (informed-trader hypothesis); we tested whether the IV-purified component of ΔCDS retains predictive power for forward equity returns at h=1..5 months.

## What we found mechanistically

The IV is genuinely strong:
- First-stage F = 79-93 across all 5 horizons (well above Stock-Yogo 5% = 16.38)
- Hausman test rejects H0 of no endogeneity at h=1, h=2, h=5 (p < 0.001)
- 2SLS γ negative + significant at h=1, h=2, h=5 (theory-consistent)
- Bonferroni-36 cell-level test PASSES (7 ≥ 5 required)

The IV identification framework is sound. The mechanism finding is publishable as a methodological note.

## What killed tradability

Sub-period split (B2 Lock 5):
- 2002-2007: + dominant (theory-consistent, weakly significant)
- 2008-2009: mixed (crisis-aberrant)
- 2010-2019: + dominant (theory-consistent)
- **2020-2024: − dominant uniformly across all 5 horizons** (REVERSAL, t = −2.74 to −5.55)

The most decisive single-horizon evidence is h=4: 2010-2019 +sig (t=+4.00) vs 2020-2024 −sig (t=−4.72). Two strongly significant opposite-direction effects.

## Why the reversal

Conjecture: post-2020, bond MF redemption shocks do NOT reverse as the Coval-Stafford 2007 mechanism predicts. The COVID-era and subsequent Fed liquidity backstop changed market microstructure — forced selling either does not occur (Fed intervention absorbs shocks) or its price impact is not reversed in 1-5 months.

This is consistent with the broader observation that 2020-2024 was a "regime break" for many credit-equity relationships.

## What we keep (re-usable lessons)

1. **Refined-Bartik IV transformation** (`shock_log_owned_x_redeem` vs `shock_raw`): log of weight × redemption shock recovers a strong first stage when the raw multiplicative form has numerical scale problems. The original `shock_raw` had F=9.52 (below 10); the log-weight form has F=79-93.

2. **Monthly aggregation** is the right Coval-Stafford 2007 frequency. Daily aggregation dilutes Stage 1 F-statistic by inflating panel size without adding identifying variation.

3. **DuckDB COPY-to-parquet pattern** for memory-bounded WRDS processing: 15GB CRSP MF holdings + 8GB TRACE enhanced cannot use `fetch_df()` directly. The COPY-and-summarize-in-DuckDB pattern is now a portfolio-wide reusable utility.

4. **B2 Lock 5 is the right check**. Full-sample Layer A PASS with sub-period sign reversal is a "Phase 1 inflated n trap" that the standard pooled t-stat misses. Adding the dedicated sub-period stage (B2 launch, 2026-05-17) catches this with one more day of work.

5. **Day 5 lookahead lock**: writing `data/lookahead_lock.json` with the sign-direction commitment BEFORE running the sub-period test prevents post-hoc methodology mining. The committed lock (`ccb3076`) predates the Phase 1.5 result, so this outcome is causally clean — we did not pick the cells / sub-periods after observing the failure.

## What we discard

- The trading rule itself (L/S decile on ΔCDS_purified) — does not survive sub-period stability.
- The "Coval-Stafford 2007 mechanism active post-2020" assumption — falsified by the regime split.
- The plan for a 24-48h Phase 1 full-sample 2SLS with FF5+Mom controls — not needed since Gate K already kills.

## Status flip + governance

- `LAYER_A_LOCKED.md`: NOT written (we did not achieve full lock).
- `FROZEN_TWO_LAYER.md`: written at repo root.
- README status badge: needs flip to "frozen-two-layer".
- No gh push from this repo (governance constraint per CLAUDE.md section-9; meta-harness review required).

## 9th portfolio frozen-two-layer instance

Per CLAUDE.md section-5 outcome class table, this is the **9th candidate**. The frozen-two-layer outcome is well within the projected 30-40% Bayesian prior for this project type. The fact that the IV's first-stage F was strong but the sub-period regime check failed is a clean, publishable negative result (one-paragraph methodological note).

## Open question for meta-harness review

Should the project advance a Phase 2 robustness sub-sample run on 2002-2019 ONLY (excluding the 2020-2024 reversal regime)? This would still be a publishable "Coval-Stafford 2007 holds pre-pandemic" finding, with explicit caveats about post-2020 regime break. Not pursued here — would require user authorization (scope expansion beyond P1-K6 trigger).
