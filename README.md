# Regime Detector

A rule-mining system that tests whether macro and valuation signals can tell an investor when to switch from US equities (SPY) to BAA corporate bonds.

The idea is simple: hold SPY by default and switch to BAA when a rule fires. The project searches 501,504 candidate rules on 60+ years of monthly US data with walk-forward testing, and then asks whether the best ones are better than luck.

---

## Results

**No rule passes the multiple-testing correction.** The search gives no reliable evidence that switching to bonds beats holding stocks. The best rule at each horizon is shown below because it won the search, and winning a search this large is expected even when no rule works.

| Horizon | Best rule (all switch to BAA) | Excess as published | Excess with dividends and bond prices | Published returns: raw p | Published returns: Holm-adjusted p |
|---------|------|------|------|------|------|
| 1y | Steep yield curve, steeper than its 5y average | +1.27 pp/yr | +1.49 pp/yr | 0.043 | 1.0 |
| 5y | BAA yield above its 60th percentile | +1.43 pp/yr | +0.82 pp/yr | 0.036 | 1.0 |
| 10y | Unemployment below its 20th percentile | +0.90 pp/yr | +0.62 pp/yr | 0.075 | 1.0 |

**Excess** is the annualised mean excess over buy-and-hold SPY across all out-of-sample folds.
**Raw p** ignores that the rule was picked from hundreds of thousands, so it cannot be read as evidence of a real signal.

The tests of the whole search agree. White's Reality Check gives p = 0.86, 0.50 and 0.63 for the 1, 5 and 10 year horizons, and Hansen's SPA gives 0.51, 0.26 and 0.27. With so few independent 5 and 10 year periods the tests have little power, so this does not prove that every rule is worthless either.

> **Correction, December 2026.** Earlier versions of this page said that three rules "survive scrutiny" and that their uncorrected p-values "represent genuine signal". Both statements were wrong. The 1y row showed the third best rule, which had a lower p-value than the winner. The 10y row mixed figures from two rules and named a CAPE condition that the best 10y rule does not have.

### Bond prices can fall in a crisis

**The published 5y and 10y results assume that a BAA bond earns its starting yield every year, whatever happens.** They leave out price falls, downgrades and defaults, so they make bonds look safer than they are, above all in a crisis. The 1y results use an approximate price change (duration of 7 years) and also leave out defaults.

This matters because credit spreads widen when stocks crash, so bonds can lose money at the same time as the stocks they replace. With the same 7 year duration, a BAA fund would have returned

| Period | BAA yield | Return including interest |
|---|---|---|
| August 1979 to March 1980 | 10.35% to 14.45% | -20.1% |
| May to November 2008 | 6.93% to 9.21% | -12.1% |
| July 2021 to October 2022 | 3.24% to 6.26% | -14.9% |

Actual losses could be larger. The BAA series covers bonds with long maturities, whose prices usually react more than a 7 year duration implies, and selling in a crisis costs more. On average over this sample the constant-duration fund does slightly better than the starting yield. It changes both the interest earned and the price of the bonds, so the difference cannot be put down to falling yields alone, and an average hides the losses above.

### Dividends are missing from the 5y and 10y stock returns

The 5y and 10y stock returns contain price changes only, which favours bonds. The 1y returns add a constant 2% dividend. Adding the same 2% to the longer horizons cuts the 5y excess from +1.43 to +0.60 and the 10y excess from +0.90 to +0.59, before any change to the bonds.

Even 2% is generous to the 5y rule. Actual dividend yields averaged about 4% in the months when it fired, and with actual dividends and bond price changes its excess falls to about -0.1 pp/yr. The dividend series is not part of this repository, so that last figure cannot be reproduced from it.

There are two further problems with the 5y rule. It buys bonds when their yield is high, and the published bond return is that same yield, so part of its result is true by construction. It also fired in 276 consecutive months, from September 1968 to August 1991. That is a single bet on one period and not 276 separate successes.

The revised excess returns and estimated bond losses come from the script below. The Holm-adjusted p-values come from the original search.

```bash
python src/check_return_assumptions.py
python -m unittest tests/test_check_return_assumptions.py
```

The script keeps every switching decision and replaces only the returns. The search itself and its corrections have not been rerun with the fuller returns. The three-rule ensemble uses the same 5y and 10y columns and has the same limitations.

This is a research exercise and not investment advice.

📓 **[`results_summary.ipynb`](results_summary.ipynb)** walks through every result in detail —
the best rule at each horizon, the multiple-testing correction, the ensemble, and the economic
interpretation — with tables and charts loaded live from `results/`. Start there for the full story.

---

## Quick start

```bash
pip install -r requirements.txt
python pipeline.py
```

The only input the code needs is **`all_data.xlsx`** in the repository root — a single
monthly dataset (1962–present) that ships with the repo. Everything else in `results/`
is generated by the pipeline. See [Data](#data) for the exact columns it must contain.

The full pipeline runs in 20–40 minutes (dominated by the monthly rule sweep). Subsequent runs can skip completed steps:

```bash
python pipeline.py --skip-existing   # skip steps whose CSV output already exists
python pipeline.py --fast            # skip sweep + multiple testing (use existing matrices)
python pipeline.py --no-plots        # skip visualization steps
```

---

## Pipeline

`pipeline.py` in the repository root orchestrates all steps in dependency order.

```
all_data.xlsx  (monthly, 1962–present)
      │
      ├─ 1 · build_annual_data.py      → all_data_annual.xlsx
      │
      ├─ 2 · monthly_rule_sweep.py     → monthly_rule_sweep_top_rules.csv
      │       501,504 rules                monthly_rule_sweep_robust.csv
      │       × 510–726 OOS folds          monthly_fold_excess_matrix_{1,5,10}y.npz
      │
      ├─ 3 · multiple_testing.py ×3    → multiple_testing_top_rules_monthly_{1,5,10}y.csv
      │       White RC + Hansen SPA        multiple_testing_global_monthly_{1,5,10}y.csv
      │       + Holm per-rule p-values
      │
      ├─ 4 · annual_rule_deep_dive.py  → annual_rule_deep_dive_robust_rules.csv
      │       17,664 rules                 annual_rule_deep_dive_baselines.csv
      │
      ├─ 5 · combined_rules.py         → combined_signals_summary.csv
      │       Faber + macro + CAPE          combined_signals_detail.csv
      │
      ├─ 6 · faber_baseline.py         → faber_monthly_metrics.csv
      │                                    faber_annual_comparison.csv
      │
      ├─ 7 · plot_ensemble_signals.py  → results/ensemble_signals.png
      └─ 8 · plot_returns.py           → results/plot_returns.png
                                          results/plot_allocation.png
```

### Pipeline flags

| Flag | Effect |
|------|--------|
| `--skip-existing` | Skip steps whose primary CSV output already exists |
| `--force` | Re-run all steps regardless of existing outputs |
| `--fast` | Skip monthly sweep + multiple testing |
| `--annual-only` | Run annual deep-dive only (skips monthly sweep) |
| `--no-plots` | Skip visualization steps |
| `--horizons 1 5 10` | Return horizons for the monthly sweep (default: all three) |
| `--n-bootstrap 2000` | Bootstrap draws for multiple-testing correction |
| `--max-conditions 3` | Maximum AND conditions per rule (1, 2, or 3) |
| `--min-switches 6` | Minimum OOS switch count for a rule to qualify |

### Running individual steps

Each module can also be run directly from the repository root:

```bash
# Step 1
python src/build_annual_data.py

# Step 2 (~20–40 min)
python src/monthly_rule_sweep.py --horizons 1 5 10 --save-fold-matrix

# Step 3 (one per horizon)
python src/multiple_testing.py --years 1 --fold-matrix-path results/monthly_fold_excess_matrix_1y.npz --block-size 12 --label monthly
python src/multiple_testing.py --years 5 --fold-matrix-path results/monthly_fold_excess_matrix_5y.npz --block-size 60 --label monthly
python src/multiple_testing.py --years 10 --fold-matrix-path results/monthly_fold_excess_matrix_10y.npz --block-size 120 --label monthly

# Step 4
python src/annual_rule_deep_dive.py --save-fold-matrix

# Step 5
python src/combined_rules.py

# Step 6
python src/faber_baseline.py

# Steps 7–8
python src/plot_ensemble_signals.py
python src/plot_returns.py
```

---

## Method

### Data

`all_data.xlsx` — monthly US macroeconomic and financial data from 1962 to present. This
single Excel workbook (sheet `Raw Data`) is the **only file required to run the code**; the
pipeline derives `all_data_annual.xlsx` and every `results/` artifact from it. It is compiled
from public sources (Shiller, FRED, multpl); the raw per-indicator downloads used to build it
are not tracked in the repo. It must contain the following columns.

| Column | Description |
|--------|-------------|
| `spx` | S&P 500 price level (Shiller) |
| `cape` | Shiller CAPE ratio |
| `cpi` | CPI price level; `cpi_yoy` = year-over-year inflation |
| `baa`, `aaa` | Moody's corporate bond yields (%) |
| `dgs10`, `dgs1` | 10-year and 1-year Treasury yields (%) |
| `fedfunds` | Federal Funds rate (%) |
| `unrate` | US civilian unemployment rate (%) |
| `slope_10y1y` | Yield curve slope: DGS10 − DGS1 |
| `spx_real_{1,5,10}y` | Annualised real SPX forward returns. 5y and 10y are price only, without dividends |
| `baa_real_{1,5,10}y` | Annualised real BAA forward returns. 5y and 10y are the starting yield, without price changes or defaults |
| `aaa_real_{1,5,10}y` | As above for AAA |
| `dgs10_real_{1,5,10}y` | As above for the 10y Treasury |
| `dgs1_real_{1,5,10}y` | Pre-computed annualised real 1y Treasury forward returns |

#### Where each series comes from

`all_data.xlsx` is compiled from the following public sources. All series are free to
access; the `_real_*` return columns and `slope_10y1y` are computed, not downloaded.

| Column(s) | Source | Series / dataset |
|-----------|--------|------------------|
| `spx`, `cape`, `cpi` | Robert Shiller, Yale | Online Data — `ie_data.xls` (S&P Composite, CAPE, CPI) |
| `cape` (cross-check), `pe`, dividend yield | multpl.com | Shiller PE, S&P 500 PE, S&P 500 dividend yield by month |
| `baa`, `aaa` | FRED (Moody's) | `BAA`, `AAA` seasoned corporate bond yields |
| `dgs10`, `dgs1` | FRED (US Treasury) | `DGS10`, `DGS1` constant-maturity yields |
| `fedfunds` | FRED | `FEDFUNDS` effective federal funds rate |
| `unrate` | FRED (BLS) | `UNRATE` civilian unemployment rate |
| `cpi_yoy` | Derived | Year-over-year change of `cpi` |
| `slope_10y1y` | Derived | `dgs10` − `dgs1` |
| `*_real_{5,10}y` | Derived | Forward returns deflated by `cpi`, with the limits described under [Results](#results) |
| `*_real_1y` | Derived in the code | Includes a 2% dividend and an approximate bond price change |

FRED: <https://fred.stlouisfed.org> · Shiller: <http://www.econ.yale.edu/~shiller/data.htm>
· multpl: <https://www.multpl.com>

### Features (16 total)

Eight core features plus eight 5-year rolling-deviation counterparts:

| Feature | Description |
|---------|-------------|
| `cape` | Shiller CAPE ratio |
| `lag1_cpi_yoy` | Year-over-year CPI inflation (lagged 1 period) |
| `slope_10y1y` | 10y − 1y yield curve slope |
| `aaa_baa_spread` | Credit spread: AAA − BAA yields |
| `dgs10` | 10-year Treasury yield |
| `lag1_fedfunds` | Federal Funds rate (lagged 1 period) |
| `lag1_unrate` | Unemployment rate (lagged 1 period) |
| `baa` | BAA corporate bond yield |
| `*_minus_prev5avg` | Each feature minus its 5-year prior rolling average (×8) |

Macro variables (`cpi_yoy`, `fedfunds`, `unrate`) are lagged 1 period to reflect real-time availability.

### Rule structure

Each rule holds SPY by default and switches to one alternative asset (BAA, AAA, DGS10, or DGS1) when 1–3 percentile conditions simultaneously fire:

```
switch_to_BAA  if  feature_A > train_Q70          [condition 1, required]
               AND feature_B < train_Q30           [condition 2, optional]
               AND feature_C > train_Q60           [condition 3, optional]
```

Quantile thresholds (`train_Qxx`) are estimated **only from the training window** inside each fold — no look-ahead.

**Rule space:** 4 assets × 16 features × 6 quantile levels × (1-, 2-, 3-condition combinations) = **501,504 candidate rules** per horizon (monthly sweep). Rules that fire in fewer than 6 folds are dropped, which leaves 300,264 to 362,148 rules for the multiple-testing step.

### Walk-forward purging

Standard cross-validation leaks information when return labels overlap across folds. The framework eliminates this by computing a purge gap equal to the label horizon:

```
For each test date t:
  label_end(t) = t + H months
  Training set = { s : s < t  AND  s + H < t }
```

No training observation has its label bleeding into the test window.

| Horizon | Approximate OOS folds |
|---------|----------------------|
| 1y | ~726 |
| 5y | ~630 |
| 10y | ~510 |

### Multiple-testing correction

With hundreds of thousands of rules, naive p-values are meaningless. Three tests ask whether the best rules are better than luck:

**White's Reality Check (White 2000)**  
Global H₀: no rule in the universe has a positive expected excess return.  
Test statistic: `T = √n · max_j mean(excess_j)`.  
A circular block bootstrap (block size = horizon in months) generates the null distribution. The p-value is the fraction of bootstrap draws that exceed the observed statistic.

**Hansen's SPA test (Hansen 2005)**  
Like RC but centers rules with negative sample mean at zero before resampling, making the test more powerful against the single best rule.

**Per-rule Holm step-down (Holm 1979)**  
Individual H₀: `E[excess_j] ≤ 0` for each rule. Bootstrap p-values are computed under this null and then Holm-corrected across all rules to control the family-wise error rate without assuming independence.

### Three-rule ensemble

Three rules are combined into one model, each targeting a distinct regime. The two macro and valuation rules were selected from the annual search on this same data, so the ensemble's results are not independent evidence. Faber was the predefined technical baseline:

| Rule | Signal condition | Regime |
|------|-----------------|--------|
| Rule 1 — Faber TAA | `SPX < 10-month SMA` | Price momentum downturn |
| Rule 2 — Goldilocks macro | `lag1_cpi_yoy < Q20` AND `lag1_unrate < Q20` | Low inflation + tight labour market |
| Rule 3 — CAPE overvaluation | `cape > Q60` AND `lag1_unrate < Q40` | High valuation + tight labour market |

All three switch to BAA corporate bonds. Macro thresholds (Rules 2 and 3) are re-estimated inside each walk-forward fold — no look-ahead. The Faber signal requires no training.

Eight allocation strategies are evaluated:

| Strategy | BAA weight |
|----------|-----------|
| Always SPY | 0% (benchmark) |
| Rule 1 only — Faber | 100% when Rule 1 fires |
| Rule 2 only — Macro | 100% when Rule 2 fires |
| Rule 3 only — CAPE | 100% when Rule 3 fires |
| OR — any rule fires | 100% when at least one fires |
| Majority — 2+ rules fire | 100% when two or more fire |
| AND — all 3 rules fire | 100% when all three fire |
| Count scaled — n/3 weight | n/3 BAA weight (0%, 33%, 67%, or 100%) |

---

## Output files

### CSV (primary structured outputs)

| File | Contents |
|------|----------|
| `monthly_rule_sweep_top_rules.csv` | Top 25 rules per horizon sorted by mean excess vs SPY |
| `monthly_rule_sweep_robust.csv` | Rules with positive excess across all evaluated horizons |
| `multiple_testing_top_rules_monthly_{1,5,10}y.csv` | Top 30 rules with raw and Holm-corrected bootstrap p-values |
| `multiple_testing_global_monthly_{1,5,10}y.csv` | White RC and Hansen SPA global test statistics and p-values |
| `combined_signals_summary.csv` | Strategy-level metrics for 8 ensemble strategies × 2 horizons |
| `combined_signals_detail.csv` | Per-fold signal flags and returns for both horizons |
| `faber_monthly_metrics.csv` | Faber TAA vs buy-and-hold SPY and bonds: CAGR, Sharpe, drawdown |
| `faber_monthly_signals.csv` | Full monthly Faber signal series: SMA, signal, strategy returns |
| `faber_annual_comparison.csv` | Faber TAA vs all alternative assets on 5y and 10y horizons |
| `annual_rule_deep_dive_robust_rules.csv` | Cross-horizon robust rules from the annual sweep |
| `annual_rule_deep_dive_baselines.csv` | Always-hold baselines for all assets (5y and 10y) |

### Excel (formatted reports, for human review)

| File | Sheets |
|------|--------|
| `monthly_rule_sweep_summary.xlsx` | Top 25 rules per horizon + cross-horizon robust rules |
| `multiple_testing_{1,5,10}y.xlsx` | Global test statistics + top 30 rules with Holm correction |
| `combined_signals.xlsx` | Strategy summaries + fold detail + rule-overlap crosstab |
| `annual_rule_deep_dive.xlsx` | Baselines + top rules per horizon + cross-horizon analysis |
| `faber_baseline.xlsx` | Monthly performance metrics + annual framework comparison |

### Visualizations

| File | Contents |
|------|----------|
| `ensemble_signals.png` | 4-panel chart: SPX + SMA, CAPE, CPI/UNRATE, BAA excess bars |
| `plot_allocation.png` | Allocation timeline showing when each rule fires (1983–present) |
| `plot_returns.png` | Cumulative $1 growth: SPY vs ensemble strategies (1983–present) |

### Internal (not for direct use)

| File | Contents |
|------|----------|
| `monthly_fold_excess_matrix_{1,5,10}y.npz` | (n_rules × n_folds) excess matrix for monthly multiple testing |
| `fold_excess_matrix_{5,10}y.npz` | Same, for the annual deep-dive sweep |

---

## Repository layout

```
Regime_Detector/
├── pipeline.py                      master pipeline — run this
├── all_data.xlsx                    monthly input data, 1962–present (the only tracked dataset)
│                                    all_data_annual.xlsx + all results/ files are generated
│
├── src/
│   ├── rule_data_utils.py           shared: data loading, walk-forward folds, write_excel
│   ├── build_annual_data.py         monthly → annual conversion
│   ├── annual_rule_deep_dive.py     annual rule sweep (17,664 rules, exploratory)
│   ├── monthly_rule_sweep.py        monthly rule sweep (501,504 rules)  ← primary
│   ├── multiple_testing.py          White RC + Hansen SPA + Holm correction
│   ├── combined_rules.py            three-rule ensemble
│   ├── faber_baseline.py            Faber (2007) TAA baseline comparison
│   ├── check_return_assumptions.py  best rules re-scored with dividends and bond prices
│   ├── plot_ensemble_signals.py     4-panel signal visualisation
│   └── plot_returns.py              allocation timeline + cumulative returns
│
├── tests/                           checks of the return assumptions
│
└── results/                         generated outputs (Excel reports tracked;
                                     CSV / PNG / .npz are regenerated locally)
```

The raw per-indicator source downloads (FRED, Shiller, multpl) and multi-GB international
datasets used to originally compile `all_data.xlsx` are not tracked — see `.gitignore`.

---

## References

White, H. (2000). "A Reality Check for Data Snooping." *Econometrica* 68(5), 1097–1126.

Hansen, P. R. (2005). "A Test for Superior Predictive Ability." *Journal of Business & Economic Statistics* 23(4), 365–380.

Holm, S. (1979). "A Simple Sequentially Rejective Multiple Test Procedure." *Scandinavian Journal of Statistics* 6(2), 65–70.

Faber, M. T. (2007). "A Quantitative Approach to Tactical Asset Allocation." *Journal of Wealth Management* 9(4), 65–79.

López de Prado, M. (2018). *Advances in Financial Machine Learning.* Wiley. (Purged walk-forward cross-validation, Chapter 7.)
