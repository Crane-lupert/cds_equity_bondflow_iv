# cds_equity_bondflow_iv

QR Scout alpha-research repo — Credit/Equity Relative Value pod 신설 1st instance (A4, **zero-LLM causal IV framework**, A3 vendor fragility critique direct response).

**Hypothesis**: Markit CDS 5Y daily spread × TRACE corporate bond transaction × fisd issuance metadata — **Coval-Stafford 2007 sector-mean mutual fund redemption shock × bond holding share** as instrumental variable for mechanical bond-flow-driven CDS spread change. **IV-purified CDS innovation residual** (Acharya-Johnson 2007 lead-lag re-test, IV-style) × cross-section equity drift T+1 ~ T+5 L/S decile. Market-neutral via sector ETF (XLF / XLI / XLY / XLK GICS-mapped) hedge.

**Status**: **FROZEN-TWO-LAYER** (2026-05-23) — Layer A mechanism PASS (Stage 1 F=79-93, Hausman rejects H0), but Phase 1.5 Gate K **B2 Lock 5 sub-period sign reversal** fired (P1-K6) → trading rule not regime-stable. 9th portfolio frozen-two-layer instance. See [FROZEN_TWO_LAYER.md](FROZEN_TWO_LAYER.md) + [reports/postmortems/2026-05-23-A4-frozen-two-layer-postmortem.md](reports/postmortems/2026-05-23-A4-frozen-two-layer-postmortem.md).

**Zero-LLM architecture (A3 critique direct response)**: NO LLM dependency. Vendor model deprecation / re-training drift / API retire 회피. WebFetch deny for `api.anthropic.com` / `claude.ai` / `console.anthropic.com` 인프라 수준 enforcement.

**Causal IV framework**:
- Stage 1: `ΔCDS = α + β·BondMF_flow_shock + Controls + ε` (mechanical 추정)
- Stage 2: `EquityRet = α + γ·ΔCDS_purified + Controls + ε` (informed-trading α)
- Hausman test: OLS γ ≠ 2SLS γ → bond-flow confounding confirmed
- Anderson-Rubin CI fallback if 10 ≤ F < 16.38 (Stock-Yogo weak-instrument)

**Pod**: Credit/Equity Relative Value (NEW) — distinct from S1 (sloos sector-level macro), B2 (subsidiary credit firm-level parent-subsidiary), D11 (FRY-9C bank internal), J11 (CCAR bank-level stress).

**Sample**: Markit CDS 100+ US firms × 22년 (2002-2024) = ~500K firm-days. Bonferroni-36, critical t ≈ ±2.78, PASS min ≥ 9 cells. F1-1 n_min ≥ 20 strict (universe ample).

**Day 1 OBLIGATORY FIRST TASK** (5 sub-tasks): WRDS 3-schema USAGE-PASS verify + TRACE bond flow extract + **Coval-Stafford instrument validity F-stat ≥ 10** + 2SLS dry-run 20 firms × 100 events + pair sufficiency (tuple ≥ 50,000 + per-cell n_min ≥ 20).

**Bayesian prior**:
- LAYER A LOCKED ✅: 20-25% (zero-LLM + causal IV + WRDS asset reuse — elevated)
- frozen-two-layer: 30-40%
- ABANDONED-pre-Phase0: 10-15% (Coval-Stafford instrument weak risk)

Governance (§4.7):
- `.env` OPENROUTER_API_KEY 명시 금지
- `.claude/settings.json` Bash(gh*) + git push* + WebFetch(api.anthropic.com|claude.ai|console.anthropic.com) 모두 deny
- public push 시 사용자 meta-harness 복귀 + governance review

**3-lesson 통합**:
- A3 critique direct response: ZERO-LLM architecture (vendor fragility lesson 정확 회피)
- B1 Lock D-H 변형: structured first / NO LLM dependency
- B2 Lock 5-6: Phase 1.5 dedicated Gate K (4 sub-period 2002-2007 pre-GFC / 2008-2009 GFC / 2010-2019 / 2020-2024)
- D8 LAYER A LOCKED architecture: structured primary + market-neutral L/S (D8 보다 더 보수적 — zero-LLM)
- **Coval-Stafford 2007 instrument validity F-stat ≥ 10 hard** (Stock-Yogo 10% maximal IV bias)

Reference: D:/vscode/meta-harness/audits/2026-05-22-A4-*
See CLAUDE.md.
