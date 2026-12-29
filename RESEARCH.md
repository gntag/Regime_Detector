# Regime Detector — Research Summary

> **Purpose:** Complete context for any researcher or AI model continuing this project.
> Covers the research foundation, data, methodology, all empirical results, key
> findings, rejected approaches, current signal state, and open questions.

> **Correction, December 2026.** No rule in this project passes the multiple-testing
> correction, so nothing below is reliable evidence that switching beats holding stocks.
> The 5y and 10y returns also leave out stock dividends and assume that bonds earn their
> starting yield, with no price falls, downgrades or defaults in a crisis. Both flatter
> bonds or hide their risk. See [Results in the README](README.md#results) for the size of
> each effect. The results below are kept as they were first recorded.

---

## 1. Project Overview

**Goal:** Build a transparent, rule-based regime-switching model that allocates
between US equities (SPY) and BAA corporate bonds based on macro and technical
signals, and test whether it earns a higher real return than buy-and-hold equities
over 5- and 10-year holding periods.

**Approach:** Exhaustive search over simple percentile-threshold rules using annual
macro and valuation features, evaluated in a purged walk-forward framework. The
best individual rules are then combined into a three-rule ensemble.

**Key constraint:** All decisions are point-in-time. Percentile thresholds are
estimated only from the training window inside each fold — never from future data.

---

## 2. Research Foundation

Based on: *"Rule-Based Mining for Financial Regime Switching and Excess-Return
Trading Strategies"* (`Rule-Based Mining for Financial Regime Switching and
Excess-Return Trading Strategies.docx`).

### Four-band reading of the evidence

1. **Simple momentum rules have the deepest empirical support.** Moving-average
   filters (Faber 2007) and time-series momentum (Hurst, Ooi & Pedersen 2012)
   deliver improved Sharpe ratios and lower max drawdowns across decades and asset
   classes. This is the baseline any complex model must beat.

2. **Direct rule mining (GP/GA) is fragile.** Genetic programming and technical
   rule mining can find patterns in-sample but most results weaken after
   transaction costs and multiple-testing corrections.

3. **Valuation-based stock-bond switching is economically sound but under-replicated.**
   High CAPE predicting poor future equity returns is supported by the data, but
   fewer modern replications exist versus trend-following.

4. **Modern interpretable rule learners (RuleFit, BRL, RIPPER) have not been shown
   to systematically beat simpler TAA baselines.** On small annual datasets they
   degrade to near-constant predictors.

### Protocol requirements (from the literature)

- Use at least one literature-credible baseline (Faber TAA).
- Build features only from data available at decision time (lag macro variables).
- Use purged walk-forward for overlapping labels; never IID k-fold.
- Tune thresholds only on the training window.
- Apply multiple-testing corrections before acting on sweep rankings.
  Done since, see section 11. No rule passes.

---

## 3. Data

### Primary dataset

| File | Content | Frequency | Range |
|---|---|---|---|
| `all_data.xlsx` | Monthly macro + market data, 38 columns | Monthly | 1962-01 to 2026-05 |
| `all_data_annual.xlsx` | Last December snapshot of each year | Annual | 1962 to 2025 |

Built by `src/build_annual_data.py` from `all_data.xlsx`.

### Key columns

| Column | Description |
|---|---|
| `spx` | S&P 500 price index |
| `cape` | Shiller CAPE (cyclically adjusted P/E) |
| `cpi_yoy` | CPI year-on-year inflation rate (%) |
| `unrate` | US unemployment rate (%) |
| `slope_10y1y` | Yield curve slope: DGS10 minus DGS1 (%) |
| `aaa_baa_spread` | Credit spread: BAA minus AAA yield (%) |
| `dgs10` | 10-year Treasury yield (%) |
| `dgs1` | 1-year Treasury yield (%) |
| `baa` | Moody's BAA corporate bond yield (%) |
| `fedfunds` | Federal funds rate (%) |
| `spx_real_5y/10y` | Annualised real SPX price return over next 5/10 years, without dividends (pp/yr) |
| `baa_real_5y/10y` | Real BAA starting yield over next 5/10 years, without price changes or defaults (pp/yr) |
| `dgs10_real_5y/10y` | Annualised real DGS10 return over 5/10 years |
| `dgs1_real_5y/10y` | Annualised real DGS1 return over 5/10 years |
| `aaa_real_5y/10y` | Annualised real AAA return over 5/10 years |

### EU data (not yet integrated)

Located in `EU_Data/`. Contains ECB portal CSVs with Euro Area 10Y/2Y benchmark
bond yields and Svensson yield curve parameters. Potential use: cross-market
validation of the top rules.

---

## 4. Feature Engineering (`src/rule_data_utils.py`)

Eight core features at each annual observation:

```
cape               — Shiller CAPE (level)
lag1_cpi_yoy       — CPI YoY lagged 1 year
slope_10y1y        — Yield curve slope (level)
aaa_baa_spread     — Credit spread BAA-AAA (level)
dgs10              — 10-year Treasury yield (level)
lag1_fedfunds      — Fed funds rate lagged 1 year
lag1_unrate        — Unemployment rate lagged 1 year
baa                — BAA yield (level)
```

Macro variables (`cpi_yoy`, `fedfunds`, `unrate`) are shifted one year to avoid
look-ahead bias. For each feature a **5-year rolling deviation** variant is also
computed (`{feature}_minus_prev5avg`), doubling the feature count to 16 and
producing 17,664 one- and two-condition rules per horizon.

---

## 5. Methodology

### 5.1 Walk-forward validation with purging

For a test observation at date `t` with forward return ending at `t + H`:
- **Training set:** All observations `s < t` where label end `s + H < t`.
  Purges any overlap between training labels and the test date.
- **Minimum training size:** 20 observations (`MIN_TRAIN_OBS`).
- Produces **34 OOS folds** for 5y and **24 OOS folds** for 10y (~1987–2020).

### 5.2 Rule mining (`src/annual_rule_deep_dive.py`)

Each rule defaults to SPY and switches to one alternative asset when 1–2
conditions fire. Conditions take the form `{feature} {> | <} Q{p}` where
`Q{p}` is the p-th percentile of that feature in the current fold's training
window.

**Search space:** 4 assets × (6 high + 6 low thresholds) × 8 features +
all pairs = **17,664 rules per horizon**.

**Evaluation metrics:** `mean_excess_vs_spx` (pp/yr), `precision_switch_beats_by_1`
(fraction of switches where BAA beats SPY by >1pp), `switch_count`.

### 5.3 Faber TAA baseline (`src/faber_baseline.py`)

Faber (2007): hold SPY when SPX > 10-month SMA; otherwise hold DGS1.

**Monthly native (1962–2026):**
- CAGR: **8.27%** vs buy-and-hold SPY 7.96%
- Sharpe: **0.78** vs 0.54
- Max drawdown: **-23.7%** vs -52.6%
- 12.5% of months switch

**Key finding:** Faber's edge is drawdown reduction at monthly frequency. At
5y/10y forward-return horizons it produces -0.48pp (5y) and -0.003pp (10y) vs
SPY. It is a drawdown protection tool, not a return-enhancement tool. This makes
it a *confirming signal* in the ensemble rather than a standalone allocator.

### 5.4 Three-rule ensemble (`src/combined_rules.py`)

The primary model. Three rules, each targeting BAA as the alternative asset:

| # | Name | Conditions | Signal type |
|---|---|---|---|
| 1 | Faber 10m SMA | `SPX < 10-month SMA` | Technical/momentum |
| 2 | Goldilocks macro | `lag1_cpi_yoy < Q20 AND lag1_unrate < Q20` | Macro (best 5y rule) |
| 3 | CAPE overvaluation | `cape > Q60 AND lag1_unrate < Q40` | Valuation (best 10y rule) |

Macro thresholds (Rules 2 and 3) re-estimated inside each purged fold.
The Faber signal requires no training — pure price comparison.

**Eight allocation strategies evaluated:**

| Strategy | Logic |
|---|---|
| Always SPY | Benchmark — 0% BAA |
| Rule 1 only — Faber | 100% BAA when Rule 1 fires |
| Rule 2 only — Macro | 100% BAA when Rule 2 fires |
| Rule 3 only — CAPE | 100% BAA when Rule 3 fires |
| OR — any fires | 100% BAA when at least 1 rule fires |
| Majority — 2+ fire | 100% BAA when at least 2 rules agree |
| AND — all 3 fire | 100% BAA only when all 3 agree |
| Count scaled — n/3 | n_firing/3 BAA weight (0%, 33%, 67%, 100%) |

---

## 6. Results

### 6.1 Top rules from mining sweep — 5-year horizon

Rules with `switch_count >= 3`, sorted by `mean_excess_vs_spx`:

| Rule | Asset | Switches | Excess (pp/yr) | Precision >1pp |
|---|---|---|---|---|
| `lag1_cpi_yoy < Q20 AND lag1_unrate < Q20` | BAA | 4 | **+1.08** | 1.00 |
| `lag1_cpi_yoy < Q20 AND lag1_unrate < Q20` | AAA | 4 | +0.97 | 1.00 |
| `cape > Q80 AND aaa_baa_spread_minus_prev5avg > Q60` | BAA | 7 | +0.81 | 0.71 |
| `dgs10_minus_prev5avg < Q30 AND lag1_unrate_minus_prev5avg < Q20` | BAA | 7 | +0.81 | 0.57 |
| `lag1_cpi_yoy < Q20 AND lag1_unrate < Q20` | DGS10 | 4 | +0.80 | 1.00 |

### 6.2 Top rules from mining sweep — 10-year horizon

| Rule | Asset | Switches | Excess (pp/yr) | Precision >1pp |
|---|---|---|---|---|
| `cape > Q60 AND lag1_unrate < Q40` | BAA | 8 | **+1.76** | 0.875 |
| `cape > Q70 AND lag1_unrate < Q40` | BAA | 8 | +1.76 | 0.875 |
| `cape > Q80 AND lag1_unrate < Q40` | BAA | 8 | +1.76 | 0.875 |
| `lag1_cpi_yoy < Q40 AND lag1_unrate < Q40` | BAA | 8 | +1.76 | 0.875 |
| `lag1_unrate < Q40` | BAA | 9 | +1.66 | 0.778 |

### 6.3 Rules positive in both horizons (cross-horizon robust)

| Rule | Asset | 5y excess | 10y excess |
|---|---|---|---|
| `lag1_cpi_yoy < Q20 AND lag1_unrate < Q20` | BAA | +1.08 | +1.23 |
| `lag1_cpi_yoy < Q20 AND lag1_unrate < Q20` | AAA | +0.97 | +1.08 |
| `dgs10_minus_prev5avg < Q30 AND lag1_unrate_minus_prev5avg < Q20` | BAA | +0.81 | +0.94 |
| `lag1_cpi_yoy < Q20 AND lag1_unrate < Q20` | DGS10 | +0.80 | +0.83 |
| `slope_10y1y_minus_prev5avg < Q30 AND dgs10_minus_prev5avg < Q30` | BAA | +0.65 | +0.94 |

### 6.4 Three-rule ensemble results (PRIMARY RESULTS)

Alternative asset: BAA. 34 OOS folds (5y) and 24 OOS folds (10y).
Signal firing counts: Faber 10/34 (5y), Macro 4/34, CAPE 15/34.

#### 5-year horizon

| Strategy | BAA weight | Switches | Excess (pp/yr) | Info ratio | Precision >1pp |
|---|---|---|---|---|---|
| **Rule 2 only — Macro** | 11.8% | 4 | **+1.08** | 0.35 | **1.00** |
| **Majority — 2+ fire** | 17.6% | 6 | **+0.94** | 0.27 | **0.83** |
| Rule 3 only — CAPE | 44.1% | 15 | +0.56 | 0.10 | 0.60 |
| AND — all 3 fire | 5.9% | 2 | +0.47 | 0.24 | 1.00 |
| Count scaled — n/3 | 28.4% | 21 | +0.39 | 0.12 | 0.43 |
| Always SPY | 0% | 0 | 0.00 | — | — |
| OR — any fires | 61.8% | 21 | -0.26 | -0.04 | 0.43 |
| Rule 1 only — Faber | 29.4% | 10 | -0.48 | -0.14 | 0.30 |

#### 10-year horizon

| Strategy | BAA weight | Switches | Excess (pp/yr) | Info ratio | Precision >1pp |
|---|---|---|---|---|---|
| **Rule 3 only — CAPE** | 33.3% | 8 | **+1.76** | 0.51 | **0.875** |
| **Majority — 2+ fire** | 20.8% | 5 | **+1.52** | 0.44 | **0.80** |
| Rule 2 only — Macro | 16.7% | 4 | +1.23 | 0.37 | 0.75 |
| OR — any fires | 50.0% | 12 | +1.10 | 0.25 | 0.67 |
| Count scaled — n/3 | 26.4% | 12 | +0.99 | 0.36 | 0.67 |
| AND — all 3 fire | 8.3% | 2 | +0.37 | 0.22 | 0.50 |
| Always SPY | 0% | 0 | 0.00 | — | — |
| Rule 1 only — Faber | 29.2% | 7 | -0.003 | -0.001 | 0.43 |

#### Signal co-occurrence (5y, 34 folds)

| Combination | Count |
|---|---|
| Only Rule 1 (Faber) | 6 |
| Only Rule 3 (CAPE) | 9 |
| Rules 2+3 | 2 |
| Rules 1+3 | 2 |
| All 3 fire | 2 |
| None fire | 13 |

#### Signal co-occurrence (10y, 24 folds)

| Combination | Count |
|---|---|
| Only Rule 1 (Faber) | 4 |
| Only Rule 3 (CAPE) | 3 |
| Rules 2+3 | 2 |
| Rules 1+3 | 1 |
| All 3 fire | 2 |
| None fire | 12 |

### 6.5 Comparing the voting schemes

- **OR** fires too often (21/34 folds at 5y), catching many folds where SPY wins.
  Precision collapses.
- **AND** fires only twice, leaving most opportunities on the table.
- **Majority (2+)** lies between them: 6 switches at 5y with 83% precision, 5 switches
  at 10y with 80% precision.
- At 10y Majority earned +1.52 pp/yr with 80% precision, versus +1.76 and 87.5% for CAPE
  alone. Neither predictive reliability nor a benefit from combining signals has been
  established.

---

## 7. Current Signal State (as of June 2026)

Data last available: SPX May 2026, CPI March 2026, Unemployment April 2026.

| Signal | Current value | Threshold | Fires? |
|---|---|---|---|
| Rule 1 — Faber (SPX vs 10m SMA) | 7,365 vs SMA ~6,860 | SPX < SMA | **NO** |
| Rule 2 — lag1_cpi_yoy | 3.29% | < Q20 = 1.68% | **NO** — 2x threshold |
| Rule 2 — lag1_unrate | 4.3% | < Q20 = 4.6% | YES |
| **Rule 2 — Goldilocks (both)** | — | both conditions | **DOES NOT FIRE** |
| Rule 3 — CAPE | 41.8 | > Q60 = 22.2 | **YES** — top 5% of history |
| Rule 3 — lag1_unrate | 4.3% | < Q40 = 5.4% | **YES** |
| **Rule 3 — CAPE overvaluation (both)** | — | both conditions | **FIRES** |
| **n_firing** | 1 of 3 | — | Rule 3 only |

### What each strategy's rule would hold (not a recommendation)

| Strategy | Current allocation |
|---|---|
| Rule 3 only — CAPE | **100% BAA** |
| OR — any fires | **100% BAA** |
| Count scaled | **33% BAA / 67% SPY** |
| Majority — 2+ fire | **HOLD SPY** (only 1 rule fires) |
| AND — all 3 fire | **HOLD SPY** |
| Rule 2 only — Macro | **HOLD SPY** |
| Rule 1 only — Faber | **HOLD SPY** |

### Summary by horizon (what the rules say, not investment advice)

- **5-year rule:** Holds SPY. The best 5y rule (Goldilocks macro) does not
  fire — CPI at 3.29% is nearly double the Q20 threshold of 1.68%.

- **10-year CAPE rule or OR strategy:** Holds BAA. CAPE at 41.8
  (historically extreme) combined with tight labor market fires the top 10y rule.
  All CAPE threshold variants (Q60/Q70/Q80) fire simultaneously.

- **Majority ensemble:** Holds SPY until a second rule confirms.
  Currently only CAPE fires — no technical or macro confirmation.

**Caveat:** CPI for April–May 2026 is missing from the dataset. If inflation has
dropped substantially, the 5y picture could shift.

---

## 8. Key Findings and Lessons

1. **Simple exhaustive search beats complex models on small annual data.** With
   ~55 training observations, RuleFit produced near-constant predictions and
   large negative excess. Interpretable rule learners require more data.

2. **The best rules are macro-valuation hybrids, not pure technicals.** The top
   5y rule combines inflation and unemployment. The top 10y rule combines CAPE
   and unemployment. Pure technical signals (Faber) produce negative or near-zero
   long-horizon excess.

3. **Faber's edge is risk-adjusted, not return-based.** At monthly frequency:
   Sharpe 0.78 vs 0.54, max DD -23.7% vs -52.6%. At 5y/10y forward returns: adds
   no excess. Whether it helps as a confirming signal has not been established.

4. **The Goldilocks rule fires rarely.** Four switches in 34+ years, all four ahead by
   >1pp/yr. Four cases are too few to support a conclusion, and no rule passes the
   multiple-testing correction.

5. **High CAPE gave the best annual 10y result.** The CAPE >Q60 + low
   unemployment rule fires 8 times in 24 folds with 87.5% precision and +1.76pp
   excess. Multiple CAPE threshold variants (Q60/Q70/Q80) produce identical results
   because they switch in the same folds. Eight switches do not establish that the signal
   is reliable.

6. **Majority voting did not improve on the best single rule at 10y.** It earned +1.52pp
   with 80% precision, versus +1.76pp and 87.5% for the CAPE rule alone.

7. **Confidence scaling adds no value.** The macro rule fires rarely but very
   strongly — there is no gradient to scale. Binary all-or-nothing outperforms
   continuous allocation.

8. **Data snooping is the primary risk.** White's Reality Check, Hansen's SPA and the
   Holm correction have since been run. No rule passes, so the best rules may be
   products of the search.

---

## 9. Rejected Approaches

### RuleFit

`imodels.RuleFitRegressor` inside the same purged walk-forward folds.
At 5y: mean excess -1.4pp to -1.8pp, switching 16–23 out of 34 folds.
At 10y: BAA showed +0.34pp but only by switching 23 of 24 folds (essentially
always in BAA). The ~55 training observations are too few for tree-based rule
learning to produce selective rules.

**Lesson:** Tree-based learners need far more observations than a 60-row annual
dataset. Better suited to monthly or weekly data.

### Confidence-scaled allocation (Option 3)

Scaling BAA allocation by how far the indicator exceeds its threshold (percentile
rank distance) underperformed binary allocation at both horizons. The macro rule
is binary in practice — it fires rarely and very strongly. Continuous scaling adds
noise without improving precision.

---

## 10. Codebase

```
src/
  rule_data_utils.py        Shared constants, feature engineering, walk-forward
                             fold generator, data loaders (annual + monthly),
                             markdown table helper.
  build_annual_data.py      Converts all_data.xlsx (monthly) to all_data_annual.xlsx
                             (annual, last December snapshot).
  annual_rule_deep_dive.py  Exhaustive rule mining: 17,664 rules per horizon,
                             purged walk-forward, markdown + CSV outputs.
                             --save-fold-matrix: saves (n_rules x n_folds) excess
                             matrix .npz for use by multiple_testing.py.
  faber_baseline.py         Faber (2007) TAA baseline: monthly native strategy
                             performance metrics.
  combined_rules.py         Three-rule ensemble (Faber + Macro + CAPE) with 8
                             allocation strategies. PRIMARY MODEL. Now includes
                             bootstrap 95% CI, bootstrap p-value, and net-of-costs
                             (10bp round-trip) in every strategy row.
  multiple_testing.py       White's Reality Check + Hansen SPA global test.
                             Per-rule bootstrap p-values with Holm correction.
                             Accepts any fold matrix .npz (annual or monthly).
  monthly_rule_sweep.py     501,504-rule sweep run on monthly observations
                             (~756 rows). Supports 1y, 5y, 10y horizons.
                             1y returns computed from SPX price + CPI level.
                             5y/10y use pre-computed columns from all_data.xlsx.
                             --save-fold-matrix: saves monthly fold matrices for
                             multiple_testing.py.

results/
  combined_signals_report.md              THREE-RULE ENSEMBLE RESULTS (primary)
  combined_signals_detail.csv             Fold-level signal state
  annual_rule_deep_dive_report.md         Top annual rules, cross-horizon robust
  annual_rule_deep_dive_baselines.csv
  annual_rule_deep_dive_robust_rules.csv
  faber_baseline_report.md                Faber monthly performance metrics
  faber_monthly_metrics.csv
  fold_excess_matrix_5y.npz               Annual fold matrix for multiple testing
  fold_excess_matrix_10y.npz
  multiple_testing_report_5y.md           White RC + SPA results (annual 5y)
  multiple_testing_report_10y.md          White RC + SPA results (annual 10y)
  multiple_testing_top_rules_5y.csv
  multiple_testing_top_rules_10y.csv
  monthly_rule_sweep_report.md            Monthly sweep top rules
  monthly_rule_sweep_top_rules.csv
  monthly_rule_sweep_robust.csv
  monthly_fold_excess_matrix_1y.npz       Monthly fold matrices for multiple testing
  monthly_fold_excess_matrix_5y.npz
  monthly_fold_excess_matrix_10y.npz
```

### Running order

```bash
# 1. Rebuild annual data (only if all_data.xlsx has been updated)
python src/build_annual_data.py

# 2. Annual rule mining sweep + save fold matrix for multiple testing
python src/annual_rule_deep_dive.py --write-all-rules --save-fold-matrix

# 3. Faber monthly baseline metrics
python src/faber_baseline.py

# 4. Three-rule ensemble with bootstrap CIs and transaction costs (PRIMARY)
python src/combined_rules.py

# 5. Multiple-testing correction on annual rules (White RC + Hansen SPA)
python src/multiple_testing.py --years 5
python src/multiple_testing.py --years 10

# 6. Monthly frequency rule sweep (1y/5y/10y) + save fold matrices
python src/monthly_rule_sweep.py --save-fold-matrix

# 7. Multiple-testing correction on monthly rules (use block-size = horizon months)
python src/multiple_testing.py --fold-matrix-path results/monthly_fold_excess_matrix_5y.npz --years 5 --label monthly --block-size 60
python src/multiple_testing.py --fold-matrix-path results/monthly_fold_excess_matrix_10y.npz --years 10 --label monthly --block-size 120
python src/multiple_testing.py --fold-matrix-path results/monthly_fold_excess_matrix_1y.npz --years 1 --label monthly --block-size 12
```

---

## 11. Open Questions and Next Steps

### Completed

1. **Multiple-testing correction. DONE.**
   `src/multiple_testing.py` implements White's Reality Check and Hansen's SPA test.
   Annual results (34/24 folds): 5y RC p=0.89 (no global significance),
   10y RC p=0.30 / SPA p=0.10. The limited number of overlapping annual
   observations may restrict statistical power. The results do not establish why the tests
   failed to reject the null.
   Monthly results (630/510 folds) provide more power; see reports in results/.

2. **Transaction costs. DONE.**
   `combined_rules.py` now reports `net_excess_10bp` (deducts 10 bp round-trip per
   switch, spread over the holding period). With 4–8 switches over 34 years the
   impact is < 0.03 pp/yr — confirms negligible effect.

3. **Bootstrap CIs. DONE.**
   `combined_rules.py` now reports 95% bootstrap CI (`ci_95`) and one-sided
   bootstrap p-value (`p_boot`) for each strategy. Key results:
   - 10y CAPE rule: CI [0.55, 3.15], p=0.008 before any correction for the search that picked the rule.
   - 5y Macro rule: CI [0.21, 2.24], p=0.030 before correction, with only 4 switches.
   - 5y Majority: CI [-0.12, 2.11], p=0.062 before correction.

4. **Monthly frequency rule sweep. DONE.**
   `src/monthly_rule_sweep.py` evaluates 501,504 candidate rules per horizon on monthly
   data (1y, 5y, 10y; 726/630/510 OOS folds), retaining 300,264 to 362,148 for multiple
   testing after the minimum-switch filter.
   **New 1y finding:** Best rule = BAA when yield curve slope > Q70 AND slope
   deviation > Q60 (+1.27 pp/yr, 224/726 switches = 31%).
   **New 5y finding:** Best rule = BAA when BAA yield > Q60 (+1.43 pp/yr, 276/630).
   All 276 are consecutive months, September 1968 to August 1991, so this is one bet.
   **10y monthly confirmation:** Low unemployment still dominates — lag1_unrate < Q20
   gives +0.90pp, 95% precision (82/510 switches).

   **Monthly multiple testing (block bootstrap, B=2000):**
   - 1y (block_size=12): RC p=0.860, SPA p=0.506. Best rule p_raw=0.043. Holm = 1.0.
   - 5y (block_size=60): RC p=0.496, SPA p=0.263. Best rule p_raw=0.036. Holm = 1.0.
   - 10y (block_size=120): RC p=0.630, SPA p=0.266. Best rule p_raw=0.075. Holm = 1.0.
   No rule survives Holm correction. Block bootstrap accounts for label autocorrelation
   (effective ~10–20 independent periods after blocking). Top rules have p_raw 0.03–0.08,
   which is no evidence of skill after a search of this size.

### Remaining high priority

5. **EU market validation.**
   Run the same rule sweep on the EU data in `EU_Data/`. Yields are available;
   requires sourcing EU CAPE, CPI, and unemployment. If CAPE + unemployment holds
   in European data, that is genuine cross-market out-of-sample confirmation.

### Medium priority

6. **Backtest overfitting diagnostic (PBO).**
   Compute Probability of Backtest Overfitting using combinatorial purged CV
   (Lopez de Prado 2018) to quantify whether the rule ranking is robust to the
   specific OOS sample.

7. **ALFRED vintage data.**
   Replace revised FRED macro series with real-time ALFRED vintages to eliminate
   look-ahead in CPI and unemployment readings.

### Low priority

8. **Regime labeling.**
   Assign discrete regime labels (goldilocks, overheated, stagflation, deflation)
   and train RIPPER or BRL on those labels.

---

## 12. Key Parameters

| Parameter | Value | Location | Note |
|---|---|---|---|
| `MIN_TRAIN_OBS` | 20 | `rule_data_utils.py` | Minimum fold training size |
| `SWITCH_THRESHOLD` | 1.0 pp | `rule_data_utils.py` | Min excess to count as a win |
| `ROLLING_AVG_YEARS` | 5 | `rule_data_utils.py` | Window for deviation features |
| `HIGH_QUANTILES` | [0.60, 0.70, 0.80] | `annual_rule_deep_dive.py` | Tested high quantile thresholds |
| `LOW_QUANTILES` | [0.20, 0.30, 0.40] | `annual_rule_deep_dive.py` | Tested low quantile thresholds |
| `MIN_RANK_SWITCHES` | 3 | `annual_rule_deep_dive.py` | Min switches to be "viable" (annual) |
| `MONTHLY_ROLLING_WINDOW` | 60 | `rule_data_utils.py` | 5-year rolling window in months |
| `ROUNDTRIP_COST` | 0.001 (10 bp) | `combined_rules.py` | Round-trip cost for net excess calc |
| `MIN_RANK_SWITCHES` (monthly) | 6 | `monthly_rule_sweep.py` | Min switches to be "viable" (monthly) |
| `FABER_LOOKBACK` | 10 months | `combined_rules.py` | Faber SMA window |
| `Rule 2 CPI quantile` | 0.20 | `combined_rules.py` | Goldilocks macro low threshold |
| `Rule 2 UNRATE quantile` | 0.20 | `combined_rules.py` | Goldilocks macro low threshold |
| `Rule 3 CAPE quantile` | 0.60 | `combined_rules.py` | CAPE overvaluation threshold |
| `Rule 3 UNRATE quantile` | 0.40 | `combined_rules.py` | Labor market threshold |
