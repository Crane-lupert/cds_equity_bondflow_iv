# cds_equity_bondflow_iv (A4)

Markit CDS 5Y daily spread × TRACE corporate bond transaction × fisd issuance metadata — Coval-Stafford 2007 sector-mean bond mutual fund redemption shock × bond holding share as instrumental variable for mechanical bond-flow-driven CDS spread change. 2SLS Stage 1 `ΔCDS = α + β·BondMF_flow_shock + Controls + ε`, Stage 2 `EquityRet_{T+1..T+5} = α + γ·ΔCDS_purified + Controls + ε`. Acharya-Johnson 2007 CDS-leads-equity 재검정 IV-style with Hausman test endogeneity confirmation. Market-neutral L/S decile via GICS sector ETF hedge (XLF/XLI/XLY/XLK). **ZERO-LLM architecture** (A3 critique direct response — vendor model deprecation / re-training drift / API retire fragility 회피). Pod: Credit/Equity Relative Value (NEW — S1 sector-level / B2 firm-level credit spillover / D11 internal regulatory / J11 bank-level 와 distinct). Bonferroni-36 (or 18 cell-power relax). F6 escape 6/6 명시. F1-1 n_min 20 strict (universe ample, ~550K firm-day tuple base).

## 0. ZERO-LLM ARCHITECTURE (A3 critique direct response)

A3 critique 의 직접 응답 — vendor model deprecation (Gemma 2 → 3 → 4 / Llama 3.1 → 3.3 → 4 / DeepSeek V3 → V3.2 → V4) / re-training drift / API retire 등 LLM-as-feature 의 backtest 재현 fragility 회피. **NO LLM dependency on critical path**:
1. Primary signal = pure structured + IV (Markit CDS + Coval-Stafford bond MF flow instrument + 2SLS regression)
2. NO LLM-as-feature in alpha generation pipeline
3. Emergency LLM cap $3 only for FISD prospectus edge-case text classification (≤ 5% events) — default spend $0
4. **P0-K10 trigger**: LLM-as-feature usage detected (other than emergency text classification) → immediate audit + restart

## 1. 강제 규칙 (QR Scout discovery, zero-LLM + causal IV)

1. **LLM cap=$3 emergency-only** — `shared_utils.openrouter_client(project="cds_equity_bondflow_iv" cap=$3)`. API key load 는 portfolio-coordination 중앙 config 가 처리. **Default $0 spend expected** (zero-LLM design, A3 critique direct response).
2. **Zero-LLM architecture Lock** — Anthropic Claude / Gemma / Llama / DeepSeek / Qwen 등 **모든 LLM 의 critical-path 사용 금지**. emergency text classification (FISD prospectus edge-case) 만 허용, $3 cap covers.
3. **Coval-Stafford 2007 IV primary Lock — Stage 1 F-statistic ≥ 10**: sector-mean bond mutual fund redemption shock × per-firm bond holding share (lagged 1m). Stock-Yogo 10% maximal IV bias critical. 미충족 시 alternative-instrument recovery.
4. **Alternative instrument fallback sequence pre-declared**: (a) Manconi-Massa-Yasuda 2012 JFE sector trade-level shock → (b) Becker-Ivashina 2015 J Mon Econ insurance forced sell → (c) Anderson-Rubin CI fallback (10 ≤ F < 16.38 weak-instrument-robust inference).
5. **2SLS framework Lock — Stage 1 + Stage 2 + Hausman test 의무**: Stage 1 `ΔCDS = α + β·BondMF_flow_shock + Controls + ε`, Stage 2 `EquityRet_{T+1..T+5} = α + γ·ΔCDS_purified + Controls + ε`. Hausman test OLS γ vs 2SLS γ — different → bond-flow confounding confirmed (validates IV cleaner identification).
6. **Acharya-Johnson 2007 OLS lead-lag baseline absorb (Layer D control)** — IV re-test 차별 명확화. Layer D 5-component baseline: FF5 + Mom + GICS sector ETF return + Acharya-Johnson 2007 OLS lead-lag + Han-Zhou 2020 RFS risk-adjusted CDS.
7. **Fama-MacBeth cross-section with Newey-West HAC SE (5-lag)** — daily horizon time-series autocorrelation 처리.
8. **F1-1 minority-class n_min 20 strict** (universe ample): per (sector × CDS-quintile × bond-flow-tier) cell n_with_CAR ≥ 20 events (live-safe floor strict). dedup-by-default per (firm_id, trade_date) unique tuple (F6 downgrade Lock A).
9. **B2 lesson Lock 5 — dedicated Phase 1.5 Gate K**: 4 sub-period sign reversal check (2002-2007 pre-GFC / 2008-2009 GFC / 2010-2019 / 2020-2024), separate from Phase 1 Layer A + Phase 2 Gate K. 3 sub-period if scope reduce (merge 2002-2009 + 2010-2019 + 2020-2024).
10. **B2 lesson Lock 6 — Phase 1 inflated n trap warning**: sub-period 1+ insignificant 시 frozen-two-layer warning (full-sample n inflated 때문에 t-stat 만 보면 PASS 가능).
11. **Universe lock — 100+ US CDS-traded firms**: Markit CDS 5Y senior unsecured liquid quote (IG + crossover, post-2002 ISDA standardization, 22-year period 2002-2024). (firm, day) tuple ~550K base, /36 cell ≈ 15K/cell average.
12. **Forward horizons lock** — {1, 2, 3, 4, 5 trading day} post-purified-ΔCDS equity drift window, Acharya-Johnson 2007 1-week lead-lag baseline. 5 horizons. Bonferroni-K = 4 CDS-spread-quintile × 3 bond-flow-shock-tier × 3 GICS-sector-bucket = **36 cells**, critical t ≈ **2.99** 양측 α=0.05. **Bonferroni-18 cell-power relax**: 3 CDS-tier × 2 bond-flow × 3 sector = **18 cells**, critical t ≈ **2.81**.
13. **F6 escape mechanism 6 명시** — event-study CAR spread (firm-level ΔCDS_purified-window equity) ✓ / firm pre-strat (sector × CDS-quintile × bond-flow-tier) ✓ / minority n ≥ 20 strict (universe ample) ✓ / CDS publication + IV-purified + bond flow baseline-外 component ✓ / **NEW item 5: causal IV identification (Coval-Stafford + Hausman) — pod-defining novelty** ✓ / **NEW item 6: market-neutral L/S via GICS sector ETF hedge** (D8 architecture 답습 + sector-GICS-map 정밀화) ✓.
14. **Cross-vehicle dedup-by-default rule (F6 downgrade Lock A)** — per (firm_id, trade_date) unique tuple dedup DEFAULT. Welch/t-test/Bonferroni-K 모두 dedup tuple 단위. row-iteration aggregation 사용 시 *explicit* `pre_dedup_raw_for_audit` key 분리 의무 + paper §methodology disclosure.
15. **Layer D 5-component baseline lock** — **FF5 + Mom + GICS sector ETF (XLF/XLI/XLY/XLK) + Acharya-Johnson 2007 OLS lead-lag + Han-Zhou 2020 RFS risk-adjusted CDS**. Day 5 commit hash 안 박힘.
16. **F6 absorption gate Δ Sharpe ≥ 0.40** — daily horizon aggressive, sector-ETF-hedged net Sharpe binding.
17. **Layer A vs Layer D 분리 보고** — F1-6 inheritance. mechanism PASS / tradability FAIL 가 valid frozen-two-layer.
18. **Walk-forward 5-fold CV 의무** — 5-fold chronological split (2002-2007 / 2008-2009 / 2010-2014 / 2015-2019 / 2020-2024), ≥ 4/5 fold positive net-cost Sharpe.
19. **Gate L lookahead shift sweep** — shift = 1 → 2×forward_horizon (1→2, 2→4, 3→6, 4→8, 5→10). Sharpe ratio decay ≥ 0.5 PASS. `<` 0.5 시 honest shift 재산출.
20. **Gate K multi-year sub-period reproduction (Phase 1.5 + Phase 2)** — 4 sub-period sign 동일 + Sharpe ratio ≥ 0.5 of full. Phase 1.5 dedicated stage (B2 Lock 5) + Phase 2 reconfirm.
21. **Gate M net-of-cost** — equity decile L/S sector-ETF hedge. equity rebalance ~5bp + 2bp market impact + 50bp borrow ~ **12bp roundtrip cost** (daily horizon aggressive, cost-wall risk MED). gross_alpha / annual_cost ≥ 2 strict.
22. **Day 5 lookahead lock** — Phase 1 Day 5 EOD 안 ΔCDS_purified-sign-direction + decile-cutoff 모두 `data/lookahead_lock.json` commit. git hash 안 박힘 (C1/C1.1/V1/D8/J11 cross-repo invariant). post-hoc verifiable via `git log -p data/lookahead_lock.json`. 위반 시 P1-K5 immediate frozen-two-layer. **추가**: dedup-by-default Lock A/B + B2 Lock 5/6 + zero-LLM architecture violation 도 P1-K5 trigger.
23. **F6 downgrade audit Lock C inheritance** — PUBLIC + LAYER A LOCKED status 변경 시 self-correction commit + paper §X new section + repo front page status flip + repo README status badge 정합 모두 의무.
24. **Phase 0 #8 Product-market trigger 강화 (Lee-Hong 2024 RFS scoop monitor)** — weekly Day 1 + Day 5 + Day 12 자동 search: "Lee Hong 2024-2026 CDS-equity IV instrumental variable" / "Acharya Johnson 2024-2026 CDS lead-lag IV re-test" / "Coval Stafford 2024-2026 corporate bond CDS extension" / "Manconi Massa Yasuda 2024-2026 sector trade CDS" / "Becker Ivashina 2024-2026 insurance forced sell CDS" / "Han Zhou 2024-2026 CDS bank corporate cross-section" / "Friewald Wagner Zechner 2024-2026 CDS cross-section IV". 출현 시 즉시 freeze. Scoop risk MED (Lee-Hong 2024 RFS recent baseline 2-year age).
25. **LT-1 declare** — Phase 1 2SLS full-sample estimation (~550K firm-day tuple) protected long task. declared duration max 168h hard cap + heartbeat 3-hour interval (LT-2) + actual vs declared (LT-3) at Phase EOD + early termination audit (LT-4) + fake validator block (LT-5).
26. **Karpathy 4원칙** + drift-watchdog 매 phase + abandon-criteria 매 phase + karpathy-guidelines 신규 task + protected-long-task (2SLS full estimation) + repo-autonomy-overnight + tdd.
27. **Tests 의무** — 모듈마다 unit test, total ≥ 40 tests Day 14 까지. uv-pytest.
28. **Resume harness** — `shared_utils.checkpoint` atomic save 매 step. WRDS courier fetch + 2SLS estimation manifest 누적.

## 2. 데이터 sources

- **WRDS courier (Tier-2)**: `e:/wrds-data-courier/src/wrds_courier_client` DuckDB views over csv.gz dump (read-only). Pattern: S1/D8/J11 답습.
  - `markit_cds`: CDS 5Y daily mid spread (sr unsecured, liquid quote IG + crossover)
  - `trace`: corporate bond transaction (post-2003 transparency rule, post-2014 ATS reporting)
  - `fisd`: bond issuance metadata (issuer + CUSIP + maturity + coupon)
  - `crsp_a_stock`: dsf + msf + dsenames — equity returns (target cross-section L/S)
  - `comp_na_daily_all`: company + names + funda — firm fundamentals + GICS sector mapping
  - `crsp_a_indexes`: index returns — sector ETF benchmark
  - `crsp_mf`: mutual fund holding (Coval-Stafford instrument computation)
- **yfinance (Tier-0, free public)**: XLF / XLI / XLY / XLK GICS-mapped sector ETF historical price (backup baseline)
- **Ken French data library (Tier-0, free public CSV)**: FF5 + Momentum factors

## 3. Project type / Pod

- **Project type**: discovery-form alpha-research. Gate G v1.2 lock.
- **Pod**: Credit/Equity Relative Value pod **신규 first instance** (S1 sector-level / B2 firm-level credit spillover / D11 internal regulatory / J11 bank-level 와 distinct)
- **Daemon-free**: ✓ (WRDS courier daemon-free + yfinance free + Ken French CSV)
- **Sample window**: 2002-2024 primary (~22 year), 4 sub-period split (B2 Lock 5)

## 4. Phase 0/1/2 plan (14d hard cap, ~68-168h overnight autopilot)

| Day | Task | Trigger / Gate |
|---|---|---|
| 1 | **Day 1 OBLIGATORY FIRST TASK**: (a) WRDS markit_cds 3-schema USAGE-PASS verify (5-step) + sample firm universe (100+ CDS-traded) + (b) TRACE corporate bond transaction extract + fisd issuance metadata + bond MF holding share computation + (c) **CRITICAL** Coval-Stafford 2007 instrument validity (Stage 1 F-statistic ≥ 10 Stock-Yogo) + (d) 2SLS 2-stage estimation dry-run for 20 firms × 100 events + (e) pair sufficiency (firm, day) tuple ≥ 50,000 + per-cell n_min ≥ 20 + scoop re-check #1 | **P0-K1 CRITICAL, P0-K2, P0-K3, P0-K4, P0-#8** |
| 2 | Alternative-instrument feasibility (conditional) + Hausman pilot + Phase 0 EOD audit | P0-K5, P0-K7 |
| 3-4 | Full sample 2SLS estimation Stage 1 + Stage 2 (~550K firm-day tuple, Fama-MacBeth + Newey-West HAC SE 5-lag) | (computation) |
| 5 | Hausman test (OLS γ vs 2SLS γ endogeneity confirm) + Cell construction + dedup audit + **Day 5 lookahead lock commit** + scoop re-check #2 | P1-K5, P0-#8 |
| 6-7 | CDS + bond flow + (firm, day) pair + Bonferroni-36 (or 18) + F-test | P1-K1, P1-K2 |
| 8 | **Phase 1.5 dedicated Gate K (B2 Lock 5)** 4 sub-period sign reversal + B2 Lock 6 inflated n trap check + Phase 1 EOD audit + outcome decision | P1-K6, (governance) |
| 9-11 | Long-short equity decile + GICS sector ETF hedge + cost adjustment + Gate K + Gate L + Gate M | P2-K1, P2-K2, P2-K3, P2-K4 |
| 12 | Walk-forward 5-fold CV + scoop re-check #3 | P2-K6, P0-#8 |
| 13 | Phase 2 EOD audit + LAYER A LOCKED OR frozen-two-layer 결정 | (governance) |
| 14 | paper_v1 draft (~300-400 lines) + reproducibility README + status file → **STOP, no gh push from cds_equity_bondflow_iv** (governance review at meta-harness) | hard cap |

## 5. Outcome class (QR Scout discovery)

A4 안에서는 **status file + draft artifacts 까지만** 작성. **GitHub public push 본 repo 안 직접 수행 X** — Day 14 후 사용자 meta-harness 복귀, governance review 후 meta-harness 에서 gh public push 결정/실행. **F6 downgrade audit Lock C self-correction discipline 의무 적용**.

- **LAYER A LOCKED**: 13-gate strict + B2 Lock 5/6 + Hausman test + Coval-Stafford F maintained + zero-LLM invariance (≥ 5 Bonferroni-36 OR ≥ 3 Bonferroni-18 PASS + F-test ≥ 3/5 + Net Sharpe ≥ 0.40 binding sector-ETF-hedged + Phase 1.5 Gate K + B2 Lock 6 + Phase 2 Gate K + Gate L + Gate M + WF 5-fold + Day 5 lookahead + dedup-by-default Lock A/B/C + Hausman test significant + Coval-Stafford F ≥ 10 across all sub-period + zero-LLM architecture) → `LAYER_A_LOCKED.md` + paper_v1 draft + reproducibility README → **STOP** → 사용자 meta-harness 복귀 → governance review → **Credit/Equity Relative Value pod first LOCKED instance** 결정 → meta-harness 에서 gh public push 실행
- **frozen-two-layer**: Layer A PASS + Layer D FAIL → `FROZEN_TWO_LAYER.md` + post-mortem-negative-result-template draft → **STOP** → meta-harness review. 9th frozen-two-layer instance candidate.
- **ABANDONED-pre-Phase0**: P0-K1 CRITICAL fire (Coval-Stafford F < 10 + alternative-instrument #1+#2 모두 fail) → `ABANDONED.md` → STOP → meta-harness review. weak-instrument sub-mode 신설 candidate.
- **Scoop trigger**: weekly monitor → 14d 안 freeze 가능 → STOP → meta-harness review (Lee-Hong 2024 RFS forthcoming IV re-test 가능성 MED).

## 6. 비대상

- Live-trading deployment (A4 = QR Scout discovery, NOT live-trading-research)
- S1 SLOOS sector-level cross-section (A4 = firm-level CDS-equity)
- B2 firm-level subsidiary credit spillover (A4 = CDS-equity informed flow, NOT parent-subsidiary)
- D11 FRY-9C internal regulatory (A4 = public market CDS + bond + equity)
- J11 CCAR bank-level published stress test (A4 = corporate firm-level, NOT bank stress test)
- D8 sector-level passive-active flow disagreement (A4 = firm-level CDS-equity, distinct mechanism)
- LLM-as-feature in alpha generation pipeline (zero-LLM architecture by design, A3 critique direct response — vendor model deprecation fragility 회피)
- Continuous CDS-equity OLS regression as primary (A4 = IV-style 2SLS only, Lee-Hong 2024 RFS OLS-only territory 와 차별)
- Bank-only cross-section (A4 = corporate cross-section, Han-Zhou 2020 RFS 와 차별)
- GitHub public push 본 repo 안 직접 수행 (governance review at meta-harness 후 결정)
- OpenRouter API key 본 repo `.env` 직접 명시 (portfolio-coordination 중앙 config 가 처리)
- GITHUB_TOKEN 본 repo `.env` 직접 명시 (governance gate at meta-harness)

## 7. 참고 audit

- launch design + Change Manifest §0: `D:/vscode/meta-harness/audits/2026-05-22-launch-A4-design.md`
- reference validation: `D:/vscode/meta-harness/audits/2026-05-22-A4-reference-validation.md`
- prior-art strict 5-stage applied: `D:/vscode/meta-harness/audits/2026-05-22-A4-prior-art-strict-5-stage.md`
- settings.json template: `D:/vscode/meta-harness/audits/2026-05-22-A4-settings.json.template.md`
- bootstrap instructions: `D:/vscode/meta-harness/audits/2026-05-22-A4-cp-bootstrap-instructions.md`
- overnight start prompt: `D:/vscode/meta-harness/audits/2026-05-22-A4-overnight-start-prompt.md`
- **D8 LAYER A LOCKED 2026-05-20 (sector-ETF hedge architecture 답습)**: `D:/vscode/passive_active_flow_disagreement_llm/LAYER_A_LOCKED.md`
- **D8 launch design**: `D:/vscode/meta-harness/audits/2026-05-18-launch-D8-passive-active-flow-disagreement-llm.md`
- **B2 launch (Lock 5/6 source)**: `D:/vscode/meta-harness/audits/2026-05-17-launch-B2-subsidiary-credit-spillover-llm.md`
- F6 downgrade audit (Lock A/B/C inheritance): `D:/vscode/meta-harness/audits/2026-05-17-F6-layer-a-downgrade-propagation.md`
- F1 lessons: `D:/vscode/meta-harness/audits/2026-04-27-fda-adcomm-frozen-postmortem.md`
- S1 / S3 LAYER A LOCKED thin-event-study class precedent: `D:/vscode/meta-harness/audits/2026-05-05-S1-*` + `2026-05-06-S3-*`
- C1 Day 5 lookahead lock: `D:/vscode/meta-harness/audits/2026-05-05-C1-cot-producer-cross-section-frozen-two-layer-close.md`
- Gate K/L/M (informed_flow inheritance): `D:/vscode/meta-harness/audits/2026-05-04-informed-flow-crypto-perp-retraction.md`
- epa USAGE 5-step lesson: `D:/vscode/meta-harness/audits/2026-05-11-epa-enforcement-llm-mechanical-kill-postmortem.md`
- A3 critique (zero-LLM architecture origin): `D:/vscode/meta-harness/audits/2026-05-19-fresh-candidate-inventory-J1-J12.md` Track A append
- J11 launch design (sample-thin + sub-period split precedent): `D:/vscode/meta-harness/audits/2026-05-22-launch-J11-design.md`
- WRDS courier: `E:\wrds-data-courier\INTERFACE.md`

## 8. Lock numbers (CLAUDE.md propagation registry — §0.5 cross-audit consumer)

| Lock | Value | Source audit |
|---|---|---|
| (firm, day) tuple n_min | 50,000 | launch §0.5 |
| Per-cell n_min (F1-1 strict) | 20 | launch §0.5 |
| Effective cells minimum | 18 | launch §0.5 |
| Coval-Stafford F-statistic (Stock-Yogo 10% maximal IV bias) | 10 | launch §0.5 (P0-K1 CRITICAL) |
| Coval-Stafford F-statistic (Stock-Yogo 5% maximal — informational) | 16.38 | launch §0.5 (narrative strength) |
| Stage 1 R² target (informational) | 0.05 | launch §0.5 |
| 2SLS γ SE blow-up threshold | 10× OLS SE | launch §0.5 (P0-K4) |
| **ZERO-LLM architecture** | ON | launch §0.5 (A3 critique direct response) |
| Emergency LLM cap (text classification only) | $3 | launch §0.5 |
| Firm universe (CDS-traded primary) | 100+ US firms | launch §0.5 |
| Sample period | 2002-2024 | launch §0.5 |
| Bond MF holding share threshold | 1% AUM | launch §0.5 |
| Bonferroni cells primary | 36 | launch §0.5 |
| Bonferroni cells relax (cell-power reduce) | 18 | launch §0.5 |
| Bonferroni-36 critical t | ±2.99 | launch §0.5 |
| Bonferroni-18 critical t | ±2.81 | launch §0.5 |
| Bonferroni-36 PASS min | 5 | launch §0.5 |
| Bonferroni-18 PASS min | 3 | launch §0.5 |
| Net Sharpe binding (sector-ETF-hedged) | 0.40 | launch §0.5 |
| Net Sharpe kill | 0.25 | launch §0.5 |
| Gate L ratio min | 0.50 | launch §0.5 |
| Gate L forward horizon max | 10 trading days | launch §0.5 |
| Gate M ratio min | 2.0 | launch §0.5 |
| WF fold PASS min | 4 of 5 | launch §0.5 |
| Sub-period split #1 | 2007-12-31 | launch §0.5 (B2 Lock 5) |
| Sub-period split #2 | 2009-12-31 | launch §0.5 (B2 Lock 5) |
| Sub-period split #3 | 2019-12-31 | launch §0.5 (B2 Lock 5) |
| LLM cost target | $0 | launch §0.5 (zero-LLM default) |
| LLM cost overflow | $3 | launch §0.5 (emergency-only cap) |
| LT-1 max | 168h | launch §0.5 |
| Heartbeat | 3h | launch §0.5 |
| F6 Lock A dedup-by-default | ON | F6 downgrade audit §9 |
| F6 Lock B unique count cross-check | ON | F6 downgrade audit §9 |
| F6 Lock C self-correction discipline | ON | F6 downgrade audit §9 |
| B2 Lock 5 dedicated Phase 1.5 Gate K | ON | B2 launch §0.5 |
| B2 Lock 6 Phase 1 inflated n trap warning | ON | B2 launch §0.5 |
| Hausman test obligatory | ON | launch §0.5 |
| Anderson-Rubin CI fallback (10 ≤ F < 16.38) | conditional | launch §0.5 |

## 9. Governance 비대상 / fence

- OpenRouter API key 본 repo `.env` 명시 금지 (portfolio-coordination 중앙 처리)
- GitHub public push 본 repo 안 직접 수행 금지 (meta-harness governance review 후)
- WRDS courier read-only (Edit/Write 금지)
- portfolio-coordination Read-only (Edit/Write 금지, shared_utils import 만)
- meta-harness Read-only (audit / docs / templates 참조만)
- D11 FRY-9C internal regulatory scope creep 금지 (A4 = public market CDS + bond + equity)
- S1 SLOOS sector-level scope creep 금지 (A4 = firm-level CDS-equity)
- B2 parent-subsidiary credit spillover scope creep 금지 (A4 = CDS-equity informed flow)
- J11 bank-level CCAR scope creep 금지 (A4 = corporate firm-level)
- LLM-as-feature in alpha generation creep 금지 (zero-LLM architecture by design — A3 critique direct response)
- Continuous CDS-equity OLS regression as primary 금지 (A4 = IV-style 2SLS only)
- Bank-only cross-section scope creep 금지 (A4 = corporate cross-section)
- Anthropic API endpoint access 금지 (WebFetch deny: api.anthropic.com / claude.ai / console.anthropic.com — zero-LLM infrastructure enforcement)