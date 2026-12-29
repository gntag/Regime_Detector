# Regime Detector

A rule-mining system that tests whether macro and valuation signals can tell an investor when to switch from US equities (SPY) to BAA corporate bonds.

The idea is simple: hold SPY by default and switch to BAA when a rule fires. The project searches 501,504 candidate rules on 60+ years of monthly US data with walk-forward testing, and then asks whether the best ones are better than luck.

---

## Results

**No rule passes the multiple-testing correction.** The search gives no reliable evidence that switching to bonds beats holding stocks. The best rule at each horizon is shown below because it won the search, and winning a search this large is expected even when no rule works.

| Horizon | Best rule (all switch to BAA) | Mean excess | Periods in bonds | Raw p | Holm-adjusted p |
|---|---|---|---|---|---|
| 1y | Yield curve slope above Q70 and its deviation above Q60 | +1.07 pp/yr | 224 of 726 months, spread over 1970 to 2013 | 0.069 | 1.0 |
| 5y | CAPE deviation above Q80, 10y yield deviation below Q40 and lagged unemployment below Q30 | +0.48 pp/yr | 35 of 630 months, all between 1996 and 2000 | 0.111 | 1.0 |
| 10y | Lagged inflation below Q40 and lagged unemployment below Q20 | +0.62 pp/yr | 61 of 510 months, in 1997 to 2001 and 2006 to 2007 | 0.146 | 1.0 |

**Q70** is the 70th percentile of the training data, and a **deviation** is the difference from the prior five-year average.
**Mean excess** is the annualised real return above buy-and-hold SPY, averaged over all out-of-sample folds.
**Raw p** ignores that the rule was picked from hundreds of thousands, so it cannot be read as evidence of a real signal.

| Test of the whole search | 1y | 5y | 10y |
|---|---|---|---|
| White's Reality Check, p | 0.95 | 0.99 | 0.93 |
| Hansen's SPA, p | 0.60 | 0.69 | 0.27 |

The 5y and 10y winners rest on two episodes, the dot-com bubble and the years before 2008. With so few independent periods the tests have little power, so this does not prove that every rule is worthless either.

### How returns are measured

- **Stocks** earn the price change plus dividends. The monthly dividend is one twelfth of the latest annual figure.
- **Bonds** are a fund with constant duration (7 years for BAA and AAA, 8 for the 10y Treasury, 1 for the 1y Treasury). It earns its yield and loses value when yields rise.
- `src/forward_returns.py` computes the returns for every step. The search and the ensemble use returns after inflation. The monthly Faber results, the crisis losses below and the cumulative chart are nominal.

### Bonds can lose money in a crisis

Credit spreads usually widen when stocks crash, so bonds can fall at the same time as the stocks they replace. In this model a BAA fund returned

| Period | BAA yield | Return including interest |
|---|---|---|
| August 1979 to March 1980 | 10.35% to 14.45% | -20.1% |
| May to November 2008 | 6.93% to 9.21% | -12.1% |
| July 2021 to October 2022 | 3.24% to 6.26% | -14.9% |

**Actual losses could be larger.** Defaults, downgrades and the cost of selling in a crisis are left out. The BAA series also covers bonds with long maturities, whose prices usually react more than a 7 year duration implies.

### Corrections, December 2026

The first version of this page said that three rules "survive scrutiny" and that their uncorrected p-values "represent genuine signal". Both statements were wrong, and the returns behind them were incomplete. The 5y and 10y stock returns left out dividends, and the bond returns were simply the starting yield, whatever happened to prices. The whole search was run again with total returns.

| First version's winner | First version | With total returns |
|---|---|---|
| 5y, BAA yield above its 60th percentile | +1.43 pp/yr | -0.12 pp/yr |
| 10y, unemployment below its 20th percentile | +0.90 pp/yr | +0.58 pp/yr |

The first 5y winner was also a single bet. It was in bonds for 276 consecutive months, from September 1968 to August 1991. The comparison and the crisis losses come from

```bash
python src/check_return_assumptions.py
python -m unittest discover tests
```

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

The key results are stored in `results/`, so you can read them without running anything.
The only input the code needs is **`all_data.xlsx`** in the repository root — a single
monthly dataset (1962–present) that ships with the repo. The pipeline generates
everything in `results/`. See [Data](#data) for the exact columns it must contain.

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
| `dividend` | S&P 500 dividends per year in index points (Shiller). The last known value is carried forward |
| `*_real_{5,10}y` | Forward returns of the first version, kept for comparison only. They leave out dividends and bond price changes |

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
| `dividend` | Robert Shiller, Yale | Online Data — `ie_data.xls` |
| `*_real_{5,10}y` | Derived | Superseded by `src/forward_returns.py` |

FRED: <https://fred.stlouisfed.org> · Shiller: <http://www.econ.yale.edu/~shiller/data.htm>
· multpl: <https://www.multpl.com>

### Features (16 total)

Eight core features plus eight 5-year rolling-deviation counterparts:

| Feature | Description |
|---------|-------------|
| `cape` | Shiller CAPE ratio |
| `lag1_cpi_yoy` | Year-over-year CPI inflation (lagged 1 period) |
| `slope_10y1y` | 10y − 1y yield curve slope |
| `aaa_baa_spread` | Credit spread: BAA − AAA yields |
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

**Rule space:** 4 assets × 16 features × 6 quantile levels × (1-, 2-, 3-condition combinations) = **501,504 candidate rules** per horizon (monthly sweep). Rules that fire in fewer than 6 folds are dropped, which leaves 300,264 to 361,732 rules for the multiple-testing step.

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
Like RC, but rules with a negative sample mean are not recentred. This is the lower-bound version, which gives the smallest p-value of Hansen's three.

**Per-rule Holm step-down (Holm 1979)**  
Individual H₀: `E[excess_j] ≤ 0` for each rule. Bootstrap p-values are computed under this null and then Holm-corrected across all rules to control the family-wise error rate without assuming independence.

### Three-rule ensemble

Three rules are combined into one model, each targeting a distinct regime. The two macro and valuation rules were selected from the annual search on this same data, so the ensemble's results are not independent evidence. Faber was the predefined technical baseline. In the December 2026 rerun Rule 2 is still the best annual 5y rule, and Rule 3 is tied for third at 10y:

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
| Count scaled — n/3 weight | n/3 initial BAA weight (0%, 33%, 67%, or 100%), then buy and hold |

---

## Output files

### CSV (primary structured outputs)

| File | Contents |
|------|----------|
| `monthly_rule_sweep_top_rules.csv` | Top 25 rules per horizon sorted by mean excess vs SPY |
| `monthly_rule_sweep_robust.csv` | Rules evaluated at every horizon, ranked by their lowest excess (which can be negative) |
| `multiple_testing_top_rules_monthly_{1,5,10}y.csv` | Top 30 rules with raw and Holm-corrected bootstrap p-values |
| `multiple_testing_global_monthly_{1,5,10}y.csv` | White RC and Hansen SPA global test statistics and p-values |
| `combined_signals_summary.csv` | Strategy-level metrics for 8 ensemble strategies × 2 horizons |
| `combined_signals_detail.csv` | Per-fold signal flags and returns for both horizons |
| `faber_monthly_metrics.csv` | Faber TAA vs buy-and-hold SPY and bonds: CAGR, CAGR / volatility (`sharpe`), drawdown |
| `faber_monthly_signals.csv` | Full monthly Faber signal series: SMA, signal, strategy returns |
| `faber_annual_comparison.csv` | Faber TAA vs all alternative assets on 5y and 10y horizons |
| `annual_rule_deep_dive_robust_rules.csv` | Cross-horizon robust rules from the annual sweep |
| `annual_rule_deep_dive_baselines.csv` | Always-hold baselines for all assets (5y and 10y) |

### Excel (formatted reports, for human review)

| File | Sheets |
|------|--------|
| `monthly_rule_sweep_summary.xlsx` | Top 25 rules per horizon + cross-horizon robust rules |
| `multiple_testing_monthly_{1,5,10}y.xlsx` | Global test statistics + top 30 rules with Holm correction |
| `combined_signals.xlsx` | Strategy summaries + fold detail + rule-overlap crosstab |
| `annual_rule_deep_dive.xlsx` | Baselines + top rules per horizon + cross-horizon analysis |
| `faber_baseline.xlsx` | Monthly performance metrics + annual framework comparison |

### Visualizations

| File | Contents |
|------|----------|
| `ensemble_signals.png` | 4-panel chart: SPX + SMA, CAPE, CPI/UNRATE, BAA excess bars |
| `plot_allocation.png` | Allocation timeline showing when each rule fires (1983–present) |
| `plot_returns.png` | Cumulative $1 growth: SPY vs ensemble strategies (1983–present). The ensemble's rules were chosen on this same history, so its lead is not evidence that it works |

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
│   ├── forward_returns.py           total returns of stocks and bonds, used by every step
│   ├── check_return_assumptions.py  first version's returns compared with total returns
│   ├── plot_ensemble_signals.py     4-panel signal visualisation
│   └── plot_returns.py              allocation timeline + cumulative returns
│
├── tests/                           checks of the returns and of the first version's results
│
└── results/                         generated outputs (key CSV tables and charts tracked;
                                     Excel, .npz and large CSV files are regenerated locally)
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
