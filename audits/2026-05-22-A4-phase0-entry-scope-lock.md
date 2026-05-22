# A4 cds_equity_bondflow_iv — Phase 0 Entry Scope Lock (2026-05-22)

Equivalent of karpathy-guidelines + drift-watchdog + abandon-criteria + protected-long-task skill invocations (those skills not installed in current session; content embedded directly).

## 1. Think Before Coding (karpathy 4원칙 핵심)

**Phase 0 design before code**:
1. WRDS USAGE → 7-schema 5-step verify
2. Firm universe build (Markit CDS 5Y, IG + crossover, 2002-2024)
3. TRACE bond extract + FISD metadata + CRSP MF holding share
4. Coval-Stafford instrument computation (sector-mean redemption shock × holding share)
5. **CRITICAL F-statistic gate (P0-K1)** — Stage 1 F ≥ 10 (Stock-Yogo 10% maximal IV bias)
6. 2SLS dry-run (20 firms × 100 events)
7. Pair sufficiency (firm, day) tuple ≥ 50,000 + per-cell n_min ≥ 20

**Surgical scope**: minimal Python modules, no premature notebook. One module per concern; tests follow.

## 2. Hypothesis Lock (drift-watchdog)

**Hypothesis** (verbatim from CLAUDE.md §1):
- Stage 1: ΔCDS = α + β·BondMF_flow_shock + Controls + ε
- Stage 2: EquityRet_{T+1..T+5} = α + γ·ΔCDS_purified + Controls + ε
- Acharya-Johnson 2007 CDS-leads-equity 재검정 IV-style
- Hausman test endogeneity confirmation
- Market-neutral L/S decile via GICS sector ETF hedge (XLF/XLI/XLY/XLK)

**Scope (binding)**:
- Corporate cross-section equity outcome, sector-ETF-hedged
- NO live trading deployment
- NO LLM-as-feature in alpha generation pipeline (zero-LLM architecture — A3 critique direct response)
- NO S1/B2/D11/J11/D8 scope creep (see CLAUDE.md §6)

**Metrics (P0 binding)**:
- Coval-Stafford Stage 1 F ≥ 10 (Stock-Yogo 10% maximal IV bias)
- (firm, day) tuple n_pair ≥ 50,000
- Per-cell n_min ≥ 20 (F1-1 strict, universe ample)
- Effective cells ≥ 18 (Bonferroni-18 minimum)
- WRDS USAGE 7 schemas all PASS

## 3. Abandon Criteria (abandon-criteria)

**Phase 0 mechanical kill triggers — 10 stop conditions**:

| Code | Trigger | Action |
|---|---|---|
| P0-K1 CRITICAL | Coval-Stafford Stage 1 F < 10 + alternative #1 F < 10 + alternative #2 F < 10 | ABANDONED-pre-Phase0 OR Anderson-Rubin CI fallback (10 ≤ F < 16.38) |
| P0-K2 | WRDS markit_cds/trace/fisd/crsp 7-schema USAGE-PASS fail | WRDS sanity escalation |
| P0-K3 | (firm, day) tuple < 50,000 OR per-cell n_min < 20 OR effective cells < 18 | universe expand OR Bonferroni-18 scope reduce |
| P0-K4 | 2SLS γ SE > 10× OLS SE (high-leverage IV blow-up) | Anderson-Rubin CI fallback |
| P0-K5 | Phase 0 budget > $1 | abandon (zero-LLM default overspend) |
| P0-K6 | TRACE post-2003 transparency/2014 ATS coverage change > 30% structural break | sub-period or scope reduce |
| P0-K7 | total budget overflow > $3 | kill (emergency LLM cap) |
| P0-#8 | scoop new direct match paper 출현 | freeze |
| P0-K9 | Markit CDS universe selection bias > 80% market-cap weight skew | universe diversify + audit |
| P0-K10 | LLM-as-feature usage detected (other than emergency text classification) | immediate audit + restart (zero-LLM violation) |

## 4. LT-1 Declared Protected Long Task

**Task**: Phase 1 2SLS full-sample estimation (~550K firm-day tuple)

**Parameters**:
- LT-1 max duration: **168 hours** wall-clock hard cap
- LT-2 heartbeat: **3 hour** interval mailbox notify
- LT-3 actual vs declared: enforce at Phase EOD
- LT-4 early termination audit: any < 12h completion warrants explicit explanation
- LT-5 fake validator block: all statistical results git-commit-hash locked

**Declared at**: 2026-05-22T00:00:00Z (Phase 0 Day 1 bootstrap entry)
**Wake on**: cumulative ≥ 144h warning + Phase 2 EOD + mechanical kill

## 5. Lock Numbers Cross-Audit (CLAUDE.md section-8)

35 lock entries declared in CLAUDE.md section-8; consumers must verify per audit:

| Lock | Value |
|---|---|
| (firm, day) tuple n_min | 50,000 |
| Per-cell n_min | 20 |
| Effective cells minimum | 18 |
| Coval-Stafford F (Stock-Yogo 10%) | 10 |
| ZERO-LLM architecture | ON |
| Bonferroni cells primary / relax | 36 / 18 |
| Net Sharpe binding (sector-ETF-hedged) | 0.40 |
| Gate L ratio min | 0.50 |
| Gate M ratio min | 2.0 |
| WF fold PASS min | 4 of 5 |
| LLM cost target / overflow | $0 / $3 |
| LT-1 max | 168h |

(full table in CLAUDE.md section-8)

## 6. Phase 0 Day 1 Status

- Bootstrap Step 1 (repo structure): **PASS**
- Bootstrap Step 2 (uv sync + linearmodels IV2SLS): **PASS**
- Bootstrap Step 3 (governance gh deny + WebFetch zero-LLM deny + .env empty): **PASS**
- Bootstrap Step 4 (WRDS 7-schema USAGE 5-step, 18 representative tables, ALL PASS, manifest 1490, InsufficientPrivilege count 0): **PASS**
- Bootstrap Step 5 (yfinance XLF/XLI/XLY/XLK 5788 rows + Ken French FF5 daily zip 149KB reachable): **PASS**
- Bootstrap Step 6 (scoop re-check #1 7 queries, no direct match 2024-2026): **PASS** (no freeze)

Day 1 OBLIGATORY FIRST TASK proceeding next: firm universe build + TRACE bond + Coval-Stafford IV.
