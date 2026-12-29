# Regime Detector — Research Summary

> **Purpose:** Complete context for any researcher or AI model continuing this project.
> Covers the research foundation, data, methodology, all empirical results, key
> findings, rejected approaches, current signal state, and open questions.

> **Rerun, December 2026.** The rule searches, ensemble and Faber baseline were rerun with total
> returns, which include dividends for stocks and price changes for bonds. The first version left
> both out. RuleFit and confidence scaling were earlier experiments and have not been revalidated
> with these returns. No rule passes the multiple-testing correction, so nothing below is reliable evidence
> that switching beats holding stocks. Defaults and downgrades are still left out, so bond
> losses in a crisis are understated. See [Results in the README](README.md#results).

---

## 1. Project Overview

**Goal:** Build a transparent, rule-based regime-switching model that allocates
between US equities (SPY) and BAA corporate bonds based on macro and technical
signals, and test whether it earns a higher real return than buy-and-hold equities
over 5- and 10-year holding periods.

**Approach:** Exhaustive search over simple percentile-threshold rules using annual
macro and valuation features, evaluated in a purged walk-forward framework. The
best individual rules are then combined into a three-rule ensemble.

**Key constraint:** Percentile thresholds are estimated only from the training window
inside each fold. The macro series contain later revisions, so the inputs are not exactly
what was known at the time.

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
| `all_data.xlsx` | Monthly macro + market data, 773 rows and 39 columns | Monthly | 1962-01 to 2026-05 |
| `all_data_annual.xlsx` | Last month of each year, 65 snapshots | Annual | 1962 to May 2026 |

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
| `dividend` | S&P 500 dividends per year in index points |
| `*_real_5y/10y` | First version's forward returns, replaced by `src/forward_returns.py` when the data are loaded |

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

**Search space:** 4 assets × (16 features × 6 thresholds, plus all pairs of conditions on
different features) = **17,664 rules per horizon**.

**Evaluation metrics:** `mean_excess_vs_spx` (pp/yr), `precision_switch_beats_by_1`
(fraction of switches where the selected alternative beats stocks by more than 1 pp/yr),
`switch_count`.

### 5.3 Faber TAA baseline (`src/faber_baseline.py`)

Faber (2007): hold SPY when SPX > 10-month SMA; otherwise hold DGS1.

**Monthly native (1962–2026):**
- CAGR: **10.6%** vs buy-and-hold SPY 11.0% (total returns)
- CAGR divided by volatility: **0.99** vs 0.74
- Max drawdown: **-23.5%** vs -51.0%
- 12.5% of months switch

**Key finding:** The monthly rule, with DGS1 as the bond leg, reduced drawdowns and did not
raise returns. In the annual framework it earns -0.70 (5y) and -0.52 (10y) pp/yr against SPY
with BAA bonds, and -2.60 and -2.15 pp/yr with DGS1.

### 5.4 Three-rule ensemble (`src/combined_rules.py`)

The primary model. Three rules, each targeting BAA as the alternative asset:

| # | Name | Conditions | Signal type |
|---|---|---|---|
| 1 | Faber 10m SMA | `SPX < 10-month SMA` | Technical/momentum |
| 2 | Goldilocks macro | `lag1_cpi_yoy < Q20 AND lag1_unrate < Q20` | Macro (best annual 5y rule) |
| 3 | CAPE overvaluation | `cape > Q60 AND lag1_unrate < Q40` | Valuation (tied for third among annual 10y rules) |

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
| Count scaled — n/3 | n_firing/3 initial BAA weight (0%, 33%, 67%, 100%), then buy and hold |

---

## 6. Results

### 6.1 Top rules from mining sweep — 5-year horizon

Rules with `switch_count >= 3`, sorted by `mean_excess_vs_spx`:

| Rule | Asset | Switches | Excess (pp/yr) | Precision >1pp |
|---|---|---|---|---|
| `lag1_cpi_yoy < Q20 AND lag1_unrate < Q20` | BAA | 4 | +1.13 | 1.00 |
| `lag1_cpi_yoy < Q20 AND lag1_unrate < Q20` | AAA | 4 | +1.00 | 1.00 |
| `lag1_cpi_yoy < Q20 AND lag1_unrate < Q30` | BAA | 5 | +0.79 | 0.80 |
| `lag1_cpi_yoy < Q20 AND lag1_unrate < Q20` | DGS10 | 4 | +0.76 | 1.00 |
| `dgs10_minus_prev5avg < Q30 AND lag1_unrate_minus_prev5avg < Q20` | BAA | 7 | +0.71 | 0.57 |

### 6.2 Top rules from mining sweep — 10-year horizon

| Rule | Asset | Switches | Excess (pp/yr) | Precision >1pp |
|---|---|---|---|---|
| `lag1_cpi_yoy < Q30 AND lag1_unrate < Q40` | BAA | 6 | +1.26 | 0.83 |
| `lag1_unrate < Q40 AND lag1_unrate_minus_prev5avg < Q40` | BAA | 6 | +1.26 | 0.83 |
| `cape > Q60 AND lag1_unrate < Q40` | BAA | 8 | +1.23 | 0.62 |
| `cape > Q70 AND lag1_unrate < Q40` | BAA | 8 | +1.23 | 0.62 |
| `cape > Q80 AND lag1_unrate < Q40` | BAA | 8 | +1.23 | 0.62 |

### 6.3 Rules positive in both horizons

| Rule | Asset | 5y excess | 10y excess |
|---|---|---|---|
| `lag1_cpi_yoy < Q20 AND lag1_unrate < Q20` | BAA | +1.13 | +0.94 |
| `lag1_cpi_yoy < Q20 AND lag1_unrate < Q20` | AAA | +1.00 | +0.84 |
| `lag1_cpi_yoy < Q20 AND lag1_unrate < Q30` | BAA | +0.79 | +0.94 |
| `dgs10_minus_prev5avg < Q30 AND lag1_unrate_minus_prev5avg < Q20` | BAA | +0.71 | +0.67 |
| `lag1_cpi_yoy < Q20 AND lag1_unrate < Q30` | AAA | +0.62 | +0.84 |

### 6.4 Three-rule ensemble results (PRIMARY RESULTS)

Alternative asset: BAA. 34 OOS folds (5y) and 24 OOS folds (10y).
Signal firing counts: Faber 10/34 (5y), Macro 4/34, CAPE 15/34.

#### 5-year horizon

| Strategy | BAA weight | Switches | Excess (pp/yr) | Info ratio | Precision >1pp | Raw p |
|---|---|---|---|---|---|---|
| Rule 2 only — Macro | 11.8% | 4 | +1.13 | 0.35 | 1.00 | 0.025 |
| Majority — 2+ fire | 17.6% | 6 | +0.89 | 0.23 | 0.83 | 0.071 |
| AND — all 3 fire | 5.9% | 2 | +0.48 | 0.24 | 1.00 | 0.110 |
| Count scaled — n/3 | 28.4% | 21 | +0.30 | 0.08 | 0.38 | 0.303 |
| Always SPY | 0% | 0 | 0.00 | — | — | — |
| Rule 3 only — CAPE | 44.1% | 15 | -0.03 | -0.01 | 0.60 | 0.531 |
| Rule 1 only — Faber | 29.4% | 10 | -0.70 | -0.18 | 0.30 | 0.858 |
| OR — any fires | 61.8% | 21 | -0.98 | -0.15 | 0.43 | 0.813 |

#### 10-year horizon

| Strategy | BAA weight | Switches | Excess (pp/yr) | Info ratio | Precision >1pp | Raw p |
|---|---|---|---|---|---|---|
| Rule 3 only — CAPE | 33.3% | 8 | +1.23 | 0.42 | 0.62 | 0.037 |
| Majority — 2+ fire | 20.8% | 5 | +1.18 | 0.41 | 0.80 | 0.039 |
| Rule 2 only — Macro | 16.7% | 4 | +0.94 | 0.35 | 0.75 | 0.062 |
| Count scaled — n/3 | 26.4% | 12 | +0.70 | 0.28 | 0.33 | 0.109 |
| AND — all 3 fire | 8.3% | 2 | +0.24 | 0.17 | 0.50 | 0.261 |
| OR — any fires | 50.0% | 12 | +0.23 | 0.05 | 0.50 | 0.409 |
| Always SPY | 0% | 0 | 0.00 | — | — | — |
| Rule 1 only — Faber | 29.2% | 7 | -0.52 | -0.14 | 0.43 | 0.776 |

Raw p ignores that Rules 2 and 3 were picked from 17,664 rules on the same data.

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
- At 10y Majority earned +1.18 pp/yr with 80% precision, versus +1.23 and 62.5% for CAPE
  alone. At 5y the CAPE rule alone lost 0.03 pp/yr. Neither predictive reliability nor a benefit from combining signals has been
  established.

---

## 7. Signal State for 2026

For 2026 allocations, the December 2025 signals use December 2024 inflation (2.87%) and
unemployment (4.1%), CAPE of 39.84 and SPX of 6,845.50 versus its 10-month average of 6,332.
Only the CAPE rule fires. Majority therefore holds stocks. This describes the rules and is
not investment advice.

---

## 8. Key Findings and Lessons

1. **RuleFit was not competitive in the first version.** It produced near-constant
   predictions from the small annual training sets (20 to 53 observations at 5y, 20 to 43
   at 10y). It was not rerun.

2. **The best annual rules use inflation and unemployment.** That holds at both
   horizons. The pure technical signal (Faber) has negative excess at 5y and 10y.

3. **Faber's edge is risk-adjusted, not return-based.** At monthly frequency:
   CAGR divided by volatility 0.99 vs 0.74, max DD -23.5% vs -51.0%, with a slightly
   lower return. At 5y/10y forward returns: adds no excess. Whether it helps as a confirming signal has not been established.

4. **The Goldilocks rule fires rarely.** Four switches in 34+ years, all four ahead by
   >1pp/yr at 5y. Four cases are too few to support a conclusion, and no rule passes the
   multiple-testing correction.

5. **The CAPE rule had a positive excess at one horizon only.** CAPE >Q60 + low unemployment fires 8
   times in 24 folds at 10y with 62.5% precision and +1.23pp excess, and loses 0.03pp
   at 5y. Multiple CAPE threshold variants (Q60/Q70/Q80) produce identical results
   because they switch in the same folds. Eight switches do not establish that the signal
   is reliable.

6. **Majority voting did not improve on the best single rule at 10y.** It earned +1.18pp
   with 80% precision, versus +1.23pp and 62.5% for the CAPE rule alone.

7. **Confidence scaling** did not help in the first version. It was not rerun.

8. **Data snooping is the primary risk.** White's Reality Check, Hansen's SPA and the
   Holm correction have since been run. No rule passes, so the best rules may be
   products of the search.

---

## 9. Rejected Approaches

### RuleFit

`imodels.RuleFitRegressor` inside the same purged walk-forward folds. In the first version it
switched either too often or almost always, and the annual training sets were small for it. It has not been tested with total returns.

### Confidence-scaled allocation (Option 3)

Scaling the BAA allocation by how far the indicator exceeds its threshold (percentile rank
distance) did not improve on binary allocation in the first version. It has not been tested
with total returns.

---

## 10. Codebase

```
src/
  forward_returns.py        Total returns of stocks and bonds, used by every step.
  check_return_assumptions.py  First version's returns compared with total returns.
  rule_data_utils.py        Shared constants, feature engineering, walk-forward
                             fold generator, data loaders (annual + monthly),
                             Excel writer.
  build_annual_data.py      Converts all_data.xlsx (monthly) to all_data_annual.xlsx
                             (annual, last month of each year).
  annual_rule_deep_dive.py  Exhaustive rule mining: 17,664 rules per horizon,
                             purged walk-forward, CSV + Excel outputs.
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
                             (773 rows). Supports 1y, 5y, 10y horizons.
                             Total returns come from forward_returns.py.
                             --save-fold-matrix: saves monthly fold matrices for
                             multiple_testing.py.

results/
  combined_signals_summary.csv            Ensemble results
  combined_signals_detail.csv             Fold-level signal state
  annual_rule_deep_dive.xlsx              Top annual rules
  annual_rule_deep_dive_baselines.csv
  annual_rule_deep_dive_robust_rules.csv
  faber_monthly_metrics.csv               Faber monthly performance metrics
  faber_annual_comparison.csv
  fold_excess_matrix_5y.npz               Annual fold matrix for multiple testing
  fold_excess_matrix_10y.npz
  multiple_testing_global_monthly_*.csv   White RC + SPA results
  multiple_testing_top_rules_monthly_*.csv  Top rules with raw and Holm-adjusted p-values
  monthly_rule_sweep_top_rules.csv        Monthly sweep top rules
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
   Annual results (34/24 folds): 5y RC p=0.95 / SPA p=0.40,
   10y RC p=0.84 / SPA p=0.21. The limited number of overlapping annual
   observations may restrict statistical power. The results do not establish why the tests
   failed to reject the null.
   These tests resample single folds although their labels overlap. The monthly tests
   below use blocks as long as the horizon.

2. **Transaction costs. DONE.**
   `combined_rules.py` now reports `net_excess_10bp`. It assumes a 10 bp round trip on the
   amount allocated to bonds, spread over the holding period. The estimated impact is below
   0.03 pp/yr for every ensemble strategy.

3. **Bootstrap CIs. DONE.**
   `combined_rules.py` now reports 95% bootstrap CI (`ci_95`) and one-sided
   bootstrap p-value (`p_boot`) for each strategy. Key results:
   - 10y CAPE rule: CI [0.21, 2.57], p=0.037 before any correction for the search that picked the rule.
   - 5y Macro rule: CI [0.22, 2.25], p=0.025 before correction, with only 4 switches.
   - 5y Majority: CI [-0.43, 2.25], p=0.071 before correction.

4. **Monthly frequency rule sweep. DONE.**
   `src/monthly_rule_sweep.py` evaluates 501,504 candidate rules per horizon on monthly
   data (1y, 5y, 10y; 726/630/510 OOS folds), retaining 300,264 to 361,732 for multiple
   testing after the minimum-switch filter.
   **New 1y finding:** Best rule = BAA when yield curve slope > Q70 AND slope
   deviation > Q60 (+1.07 pp/yr, 224/726 switches = 31%).
   **New 5y finding:** Best rule = BAA when CAPE minus its 5y average > Q80, DGS10
   minus its 5y average < Q40 and lag1_unrate < Q30 (+0.48 pp/yr, 35/630). All 35 months
   lie between 1996 and 2000.
   **New 10y finding:** Best rule = BAA when lag1_cpi_yoy < Q40 AND lag1_unrate < Q20
   (+0.62 pp/yr, 75% precision, 61/510). Four variants with a third condition tie with it.
   The months fall in 1997–2001 and 2006–2007.

   **Monthly multiple testing (block bootstrap, B=2000):**
   - 1y (block_size=12): RC p=0.951, SPA p=0.600. Best rule p_raw=0.069. Holm = 1.0.
   - 5y (block_size=60): RC p=0.989, SPA p=0.687. Best rule p_raw=0.111. Holm = 1.0.
   - 10y (block_size=120): RC p=0.927, SPA p=0.269. Best rule p_raw=0.146. Holm = 1.0.
   No rule survives Holm correction. Block bootstrap accounts for label autocorrelation
   (the effective number of independent periods is uncertain). The best rules have p_raw 0.07–0.15,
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
