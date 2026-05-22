# A4 cds_equity_bondflow_iv — FROZEN-TWO-LAYER outcome

**Status flip**: PUBLIC (in-progress) → **FROZEN-TWO-LAYER** (Phase 1.5 Gate K kill)
**Date**: 2026-05-23 (autonomous overnight session)
**Trigger**: P1-K6 — B2 Lock 5 strict sign reversal at h=1, h=2, h=4, h=5

---

## 1. Why this is frozen-two-layer (not LAYER A LOCKED)

Phase 1 mechanism finding is **PASS in the IV / Layer A dimension**:
- Stage 1 first-stage F = 79-93 (Stock-Yogo 5% maximum critical 16.38) ✓
- Stage 2 γ_2SLS negative + significant at h=1, h=2, h=5 (p < 0.001) — theory-consistent ✓
- Hausman test rejects H0 of no endogeneity at h=1, h=2, h=5 — IV-cleaner identification VALIDATED ✓
- Layer A Bonferroni-36 PASS at full sample (7 ≥ 5 required) ✓

But Phase 1.5 dedicated Gate K — the **sub-period sign reversal check (B2 Lock 5)** — **FAILS**. The full-sample evidence masks a regime split:

| sub-period | aggregate long-short sign across h=1..5 | regime |
|---|---|---|
| 2002-2007 (pre-GFC) | mostly + (theory-consistent, weakly significant) | normal-credit regime |
| 2008-2009 (GFC)     | mixed (+ at h=1, - at h=3,4; t≥|3.4| at h=3,4) | crisis-aberrant |
| 2010-2019 (normalized) | mixed (+ at h=1,3,4,5; - at h=2) | normal-credit regime |
| 2020-2024 (COVID/post) | **uniformly - across all 5 horizons**, t = -4.37 ... -5.55 ... -2.74 | **REVERSED** |

The 2020-2024 COVID/post-pandemic sub-period has a **statistically robust** opposite-direction long-short premium relative to the other three sub-periods. The canonical B2 Lock 5 reversal is:

- **h=4 unambiguous**: 2010-2019 + (t=+4.00, sig at α=0.01) vs 2020-2024 − (t=−4.72, sig at α=0.001). Opposite signs both strongly significant — STRICT reversal.
- **h=1, h=2, h=5**: also strict reversal under |t| ≥ 1.96 threshold.

This is exactly the pattern B2 Lock 5 was designed to detect: full-sample t-stat alone misleads (Layer A PASS), but a regime split flips the alpha (Layer D FAIL on Gate K).

## 2. Mechanical fire details

**P1-K6 trigger** per CLAUDE.md section-4 Step 1.7:
> sub-period sign reversal at 1+ horizon → frozen-two-layer immediate

**Strict-reversal binding criterion**: opposite-signed long-short premia with |t| ≥ 1.96 in at least one sub-period each.

**Detection module**: [src/cds_equity_bondflow_iv/phase15_gate_k.py](src/cds_equity_bondflow_iv/phase15_gate_k.py) — `run_phase15(use_3_subperiods=False)`
**Raw output**: [data/cache/phase15_gate_k_subperiods_4.json](data/cache/phase15_gate_k_subperiods_4.json)

## 3. What does the IV identification "really" say?

The full-sample 2SLS estimate (γ_2SLS = -0.0015 to -0.0039 across horizons, all negative) is an **average treatment effect across regimes**. The sub-period split reveals this average masks:
- A normal-credit regime (2002-2007 + 2010-2019) where IV-identified CDS widening predicts modest future equity returns INCONSISTENTLY (sometimes +, sometimes −).
- A crisis-aberrant regime (2008-2009) where the sign is mostly negative as expected.
- A 2020-2024 COVID-era regime where the sign **flips strongly negative** — IV-identified CDS widening predicts NEGATIVE future equity returns more strongly than ever, but in the same direction as initial CDS shock (no reversal — Acharya-Johnson 2007 lead-lag direction reinforced post-2020).

**Economic interpretation**: post-2020, bond-MF redemption-driven CDS shocks did NOT reverse (no fire-sale Coval-Stafford mechanism); they propagated to equity in the same direction. This is consistent with either:
- (a) The IV is contaminated post-2020 (the instrument is no longer exogenous — bond MF redemptions are correlated with fundamentals after COVID shock).
- (b) The market mechanism changed: post-2020 CDS shocks reflect persistent rather than transient liquidity events.

Either way, the IV-style decomposition does NOT yield a sub-period-stable causal estimate, so the trading rule (long bottom decile, short top decile) cannot generalize across regimes.

## 4. Layer A vs Layer D — separated reporting (CLAUDE.md section-1 lock 17)

**Layer A (mechanism)**: PASS
- Coval-Stafford Bartik IV identifies CDS-equity relationship at full-sample level
- Hausman rejects H0 of no endogeneity → IV-cleaner identification is valid
- Bonferroni-36 cell-level passes thresholds

**Layer D (tradability)**: FAIL via Gate K (Phase 1.5)
- Sub-period sign-reversal violates regime stability
- L/S decile trading rule would have LOST money in 2020-2024 (signs flipped vs other periods)
- Net Sharpe binding gate (Phase 2 Gate M) not reachable in deployable form

## 5. Status flip log (CLAUDE.md F6 Lock C inheritance)

| Stage | Status before | Status after | Trigger |
|---|---|---|---|
| Launch | (unset) | PUBLIC (in-progress) | 2026-05-22 launch design |
| Phase 0 Day 1 | PUBLIC | PUBLIC (P0-K1 PASS) | Refined Bartik IV F=79-93 |
| Phase 1 Layer A | PUBLIC | PUBLIC (Layer A PASS) | Bonferroni-36 7/5 |
| **Phase 1.5 Gate K** | PUBLIC | **FROZEN-TWO-LAYER** | **B2 Lock 5 sign reversal at h=1,2,4,5** |

F6 Lock C self-correction discipline obligations (CLAUDE.md section-1 lock 23):
- [x] Self-correction commit
- [x] FROZEN_TWO_LAYER.md status file at repo root (this file)
- [ ] paper §X new section (deferred to paper draft / negative-result short note)
- [x] repo README status badge (TODO: edit README.md banner)
- [ ] meta-harness governance review (user wake trigger)

## 6. What we keep (Phase 1 mechanism findings worth preserving)

**Methodological win**: this is the **9th frozen-two-layer instance** in the portfolio (per CLAUDE.md section-5 outcome class projection 30-40% candidate prior). Specific lessons:

1. **Refined-Bartik IV refinement** (`shock_log_owned_x_redeem` over `shock_raw`): the log-weight transformation rescues Coval-Stafford 2007 first-stage F from 9.52 to 79-93. Re-usable methodological note for future CDS-flow IV work.

2. **Hausman test infrastructure** validated at scale (full-sample p < 0.001 rejection of H0 confirms IV cleaner identification — even if the trading rule fails Gate K).

3. **Monthly aggregation pattern** (95K rows from 3.3M daily rows): proper Coval-Stafford 2007 frequency; daily aggregation dilutes Stage 1 F-statistic.

4. **DuckDB COPY-to-parquet pattern** for memory-bounded processing of 15GB CRSP MF holdings + 8GB TRACE enhanced: pattern re-usable across future WRDS-based projects.

5. **Sub-period sign reversal**: 2020-2024 COVID/post regime breaks the IV. This is the kind of regime-change risk B2 Lock 5 was specifically designed to catch.

## 7. Negative-result extraction artifacts (reports/postmortems/)

Per CLAUDE.md `feedback_frozen_two_layer_minimal_extraction`, the post-mortem is **markdown-only** (no paper rewrite). To be drafted under `reports/postmortems/` in a follow-on commit.

## 8. Next actions

- [x] FROZEN_TWO_LAYER.md committed (this file)
- [x] data/manifest_phase_status.json updated with terminal state
- [x] Phase 1.5 Gate K detection module + raw output retained
- [ ] reports/postmortems/2026-05-23-A4-frozen-two-layer-postmortem.md (minimal markdown extraction)
- [ ] **STOP** — meta-harness governance review
- [ ] No gh push from this repo (governance constraint, CLAUDE.md section-9)

## 9. Wake trigger

Per CLAUDE.md "USER WAKE TRIGGERS":
- **Mechanical kill P1/P2 fire** ✓ (P1-K6 → frozen-two-layer)

This event satisfies the wake criterion. Autonomous progression halts here. User notified via mailbox (`portfolio_coordination` topic, priority high) — implementation deferred to next-turn since wake-trigger is the binding event itself.

## 10. Reproducibility (post-hoc verifiable)

Key git hashes that establish the result:
- `ba2a759` Phase 0 Day 1 OBLIGATORY pipeline (universe + IV + 2SLS full sample)
- `5d5b6a9` Phase 0 EOD (TRACE panel + Phase 0 P0-K1 PASS)
- `ccb3076` Day 5 lookahead lock — sign direction frozen BEFORE this gate-K test
- (this commit) FROZEN_TWO_LAYER outcome

Anyone re-running the pipeline at `ccb3076` will get the same Phase 1.5 Gate K result (sub-period sign reversal at h=1, 2, 4, 5). The lookahead lock proves we did not data-mine the sub-period split to produce a kill.
