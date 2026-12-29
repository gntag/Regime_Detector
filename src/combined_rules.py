"""
Three-rule ensemble: Faber TAA + 5y macro rule + 10y CAPE rule.

Three rules are combined. Rules 2 and 3 were picked from the annual search on
this same data, so their results are not independent evidence.
Each rule captures a distinct regime type:

  Rule 1 — Faber (technical/momentum)
    Fires when SPX < 10-month SMA.
    Signals market downtrend; reduces drawdown.

  Rule 2 — Goldilocks macro (best annual 5y rule)
    Fires when lag1_cpi_yoy < Q20 AND lag1_unrate < Q20.
    Idea: low inflation + low unemployment -> BAA beats SPY over 5 years.
    Out of sample: +1.13pp excess at 5y, 4 switches in 34 folds.

  Rule 3 — CAPE overvaluation (tied for third among annual 10y rules)
    Fires when cape > Q60 AND lag1_unrate < Q40.
    Idea: high valuation + tight labour market -> BAA beats SPY over 10 years.
    Out of sample: +1.23pp excess at 10y, 8 switches in 24 folds.

All three switch to BAA corporate bonds as the alternative asset.

Allocation strategies evaluated:

  always_spx   : 0% BAA — benchmark.
  rule1_faber  : 100% BAA when Rule 1 fires.
  rule2_macro  : 100% BAA when Rule 2 fires.
  rule3_cape   : 100% BAA when Rule 3 fires.
  any_fires    : 100% BAA when ANY rule fires (OR).
  majority     : 100% BAA when 2 or more rules fire.
  all_fire     : 100% BAA when ALL 3 rules fire (AND).
  count_scaled : n_firing / 3 initial BAA weight (0%, 33%, 67%, 100%), then buy and hold.

Macro thresholds (Rules 2 and 3) are re-estimated inside each purged
walk-forward fold from the training window — no look-ahead.
The Faber signal requires no training (pure price comparison).

Run from the repository root:
    python src/combined_rules.py
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from rule_data_utils import (
    DEFAULT_DATA_PATH,
    DEFAULT_OUTPUT_DIR,
    MIN_TRAIN_OBS,
    SWITCH_THRESHOLD,
    SHEET_NAME,
    horizon_config,
    label_ends,
    load_annual_data,
    make_features,
    walk_forward_folds,
    write_excel,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MONTHLY_PATH = ROOT / "all_data.xlsx"

# Alternative asset for all three rules
ALT_ASSET = "baa"

# Faber lookback
FABER_LOOKBACK = 10  # months


# ---------------------------------------------------------------------------
# Rule definitions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Condition:
    feature: str
    direction: str   # "low" (< threshold) or "high" (> threshold)
    quantile: float


@dataclass(frozen=True)
class PercentileRule:
    """A rule that fires when all its conditions meet in-fold percentile thresholds."""
    name: str
    display: str
    conditions: tuple[Condition, ...]


RULE_FABER_NAME = "rule1_faber"
RULE_MACRO_NAME = "rule2_macro"
RULE_CAPE_NAME  = "rule3_cape"

PERCENTILE_RULES: list[PercentileRule] = [
    PercentileRule(
        name=RULE_MACRO_NAME,
        display="Rule 2: Low CPI + Low Unemployment (best 5y)",
        conditions=(
            Condition("lag1_cpi_yoy", "low", 0.20),
            Condition("lag1_unrate",  "low", 0.20),
        ),
    ),
    PercentileRule(
        name=RULE_CAPE_NAME,
        display="Rule 3: High CAPE + Low Unemployment (tied for third at 10y)",
        conditions=(
            Condition("cape",        "high", 0.60),
            Condition("lag1_unrate", "low",  0.40),
        ),
    ),
]

RULE_DISPLAY = {
    RULE_FABER_NAME: "Rule 1: Faber 10m SMA",
    RULE_MACRO_NAME: "Rule 2: Low CPI + Low Unemployment",
    RULE_CAPE_NAME:  "Rule 3: High CAPE + Low Unemployment",
}

N_RULES = 3

# Round-trip transaction cost (SPY + BAA ETF bid-ask + commission), decimal
ROUNDTRIP_COST = 0.001   # 10 basis points


# ---------------------------------------------------------------------------
# Bootstrap confidence intervals
# ---------------------------------------------------------------------------

def block_bootstrap_ci(
    values: np.ndarray,
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
    block_size: int = 1,
    rng_seed: int = 42,
) -> tuple[float, float, float]:
    """
    Block bootstrap CI and one-sided p-value for H0: mean <= 0.
    Returns (ci_lower, ci_upper, p_value).
    """
    n = len(values)
    if n < 4:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(rng_seed)
    obs_mean = float(values.mean())
    boot_means = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        if block_size <= 1:
            idx = rng.integers(0, n, size=n)
        else:
            n_blocks = int(np.ceil(n / block_size))
            starts = rng.integers(0, n, size=n_blocks)
            idx = np.concatenate([np.arange(s, s + block_size) % n for s in starts])[:n]
        boot_means[b] = float(values[idx].mean())
    alpha = 1.0 - confidence
    ci_lower = float(np.percentile(boot_means, 100 * alpha / 2))
    ci_upper = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    # one-sided p-value for H0: mean <= 0 (centred bootstrap under H0)
    centred = boot_means - obs_mean          # impose H0
    p_value = float((centred >= obs_mean).mean())
    return (round(ci_lower, 4), round(ci_upper, 4), round(p_value, 4))


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------

def load_monthly_spx(path: Path) -> pd.Series:
    df = pd.read_excel(path, sheet_name=SHEET_NAME)
    dates = (
        pd.to_datetime({"year": df["Year"].astype(int), "month": df["Month"].astype(int), "day": 1})
        + pd.offsets.MonthEnd(0)
    )
    return df.assign(date=dates).set_index("date").sort_index()["spx"].astype(float)


# ---------------------------------------------------------------------------
# Signal computation
# ---------------------------------------------------------------------------

def build_faber_signals(monthly_spx: pd.Series, dates: pd.DatetimeIndex) -> dict[pd.Timestamp, bool]:
    """fires=True when SPX is BELOW its 10-month SMA at each annual date."""
    sma = monthly_spx.rolling(FABER_LOOKBACK).mean()
    below_sma = (monthly_spx < sma).where(sma.notna())
    result: dict[pd.Timestamp, bool] = {}
    for d in dates:
        idx = sma.index.get_indexer([d], method="nearest")[0]
        result[d] = bool(below_sma.iloc[idx]) if idx >= 0 and pd.notna(below_sma.iloc[idx]) else False
    return result


def percentile_rule_fires(rule: PercentileRule, X_train: pd.DataFrame, x_test: pd.Series) -> bool:
    """
    Returns True when ALL conditions in the rule meet their in-fold thresholds.
    Thresholds are computed only from X_train — no look-ahead.
    """
    for cond in rule.conditions:
        if cond.feature not in X_train.columns:
            return False
        threshold = float(X_train[cond.feature].dropna().quantile(cond.quantile))
        value = x_test.get(cond.feature, np.nan)
        if pd.isna(value):
            return False
        value = float(value)
        if cond.direction == "low" and value >= threshold:
            return False
        if cond.direction == "high" and value <= threshold:
            return False
    return True


# ---------------------------------------------------------------------------
# Walk-forward evaluation
# ---------------------------------------------------------------------------

class FoldResult(NamedTuple):
    date: pd.Timestamp
    fold: str
    faber_fires: bool
    macro_fires: bool
    cape_fires:  bool
    spx_return:  float
    baa_return:  float
    baa_excess:  float


def evaluate_all_folds(
    annual_df: pd.DataFrame,
    features: pd.DataFrame,
    monthly_spx: pd.Series,
    years: int,
) -> list[FoldResult]:
    config = horizon_config(years)
    asset_col = f"{ALT_ASSET}_real_{years}y"

    target = annual_df[[config.spx_return_col, asset_col]].dropna().copy()
    target["label_end"] = label_ends(target.index, years)
    X = features.reindex(target.index)

    folds = walk_forward_folds(X.index, target["label_end"], MIN_TRAIN_OBS)
    faber_dict = build_faber_signals(monthly_spx, X.index)

    results: list[FoldResult] = []
    for train_idx, test_idx, fold_name in folds:
        test_pos  = test_idx[0]
        test_date = X.index[test_pos]

        spx_r = float(target.iloc[test_pos][config.spx_return_col])
        baa_r = float(target.iloc[test_pos][asset_col])

        X_train   = X.iloc[train_idx]
        x_test    = X.iloc[test_pos]
        f_fires   = faber_dict.get(test_date, False)
        m_fires   = percentile_rule_fires(PERCENTILE_RULES[0], X_train, x_test)
        c_fires   = percentile_rule_fires(PERCENTILE_RULES[1], X_train, x_test)

        results.append(FoldResult(
            date        = test_date,
            fold        = fold_name,
            faber_fires = f_fires,
            macro_fires = m_fires,
            cape_fires  = c_fires,
            spx_return  = round(spx_r, 4),
            baa_return  = round(baa_r, 4),
            baa_excess  = round(baa_r - spx_r, 4),
        ))
    return results


def to_detail_frame(results: list[FoldResult], horizon: str) -> pd.DataFrame:
    rows = []
    for r in results:
        n = int(r.faber_fires) + int(r.macro_fires) + int(r.cape_fires)
        rows.append({
            "date":         r.date,
            "fold":         r.fold,
            "horizon":      horizon,
            "faber_fires":  r.faber_fires,
            "macro_fires":  r.macro_fires,
            "cape_fires":   r.cape_fires,
            "n_firing":     n,
            "w_faber":      float(r.faber_fires),
            "w_macro":      float(r.macro_fires),
            "w_cape":       float(r.cape_fires),
            "w_any":        float(r.faber_fires or r.macro_fires or r.cape_fires),
            "w_majority":   float(n >= 2),
            "w_all":        float(n == N_RULES),
            "w_count":      round(n / N_RULES, 4),
            "spx_return":   r.spx_return,
            "baa_return":   r.baa_return,
            "baa_excess":   r.baa_excess,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Performance metrics
# ---------------------------------------------------------------------------

STRATEGIES: list[tuple[str, str]] = [
    ("Always SPY",                    "w_faber"),   # weight overridden to zeros
    ("Rule 1 only — Faber",           "w_faber"),
    ("Rule 2 only — Low CPI+UNRATE",  "w_macro"),
    ("Rule 3 only — High CAPE+UNRATE","w_cape"),
    ("OR  — any rule fires",          "w_any"),
    ("Majority — 2+ rules fire",      "w_majority"),
    ("AND — all 3 rules fire",        "w_all"),
    ("Count scaled — n/3 weight",     "w_count"),
]


def portfolio_returns(stocks: np.ndarray, bonds: np.ndarray, weights: np.ndarray, years: int) -> np.ndarray:
    """Annualised percent return of a buy-and-hold mix with the given initial bond weights."""
    growth = (1 - weights) * (1 + stocks / 100) ** years + weights * (1 + bonds / 100) ** years
    return (growth ** (1 / years) - 1) * 100


def strategy_metrics(
    df: pd.DataFrame,
    weight_col: str,
    label: str,
    years: int = 5,
    n_bootstrap: int = 1000,
) -> dict:
    weights  = np.zeros(len(df)) if label == "Always SPY" else df[weight_col].to_numpy(dtype=float)
    stocks   = df["spx_return"].to_numpy()
    selected = portfolio_returns(stocks, df["baa_return"].to_numpy(), weights, years)
    excess   = np.round(selected - stocks, 10) + 0.0   # no floating-point noise where nothing switched

    n            = len(df)
    switch_count = int((weights > 0).sum())
    switch_rate  = float(weights.mean())
    std_excess   = float(np.std(excess, ddof=1)) if n > 1 else np.nan
    info_ratio   = float(excess.mean() / std_excess) if std_excess else np.nan

    active        = weights > 0
    opportunities = df["baa_excess"].to_numpy() > SWITCH_THRESHOLD

    # Transaction costs: round-trip cost spread over the holding period, per fold
    cost_per_year = ROUNDTRIP_COST * 100 / years   # convert to pp/yr
    net_excess    = round(float(excess.mean()) - switch_rate * cost_per_year, 4)

    # Bootstrap CI and p-value on mean_excess (uses i.i.d. resample — annual data)
    ci_lower, ci_upper, p_boot = block_bootstrap_ci(
        excess, n_bootstrap=n_bootstrap
    )

    return {
        "strategy":            label,
        "n_oos":               n,
        "mean_baa_weight":     round(float(weights.mean()), 3),
        "switch_count":        switch_count,
        "mean_selected_ret":   round(float(selected.mean()), 4),
        "mean_spx_ret":        round(float(df["spx_return"].mean()), 4),
        "mean_excess":         round(float(excess.mean()), 4),
        "ci_95":               f"[{ci_lower}, {ci_upper}]",
        "p_boot":              p_boot,
        "net_excess_10bp":     net_excess,
        "median_excess":       round(float(np.median(excess)), 4),
        "info_ratio":          round(info_ratio, 3) if not np.isnan(info_ratio) else np.nan,
        "hit_rate":            (
            round(float((excess[active] > 0).mean()), 3)
            if switch_count else 0.0
        ),
        "precision_beat_1pp":  (
            round(float((excess[active] > SWITCH_THRESHOLD).mean()), 3)
            if switch_count else 0.0
        ),
        "recall_opportunity":  (
            round(float((active & opportunities).sum() / opportunities.sum()), 3)
            if opportunities.sum() else 0.0
        ),
    }


def summarise(detail: pd.DataFrame, years: int = 5) -> pd.DataFrame:
    rows = [strategy_metrics(detail, col, label, years=years) for label, col in STRATEGIES]
    return (
        pd.DataFrame(rows)
        .sort_values("mean_excess", ascending=False)
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _overlap_table(detail: pd.DataFrame) -> pd.DataFrame:
    f, m, c = detail["faber_fires"], detail["macro_fires"], detail["cape_fires"]
    rows = [
        ("Only Rule 1 — Faber",    int(( f & ~m & ~c).sum())),
        ("Only Rule 2 — Macro",    int((~f &  m & ~c).sum())),
        ("Only Rule 3 — CAPE",     int((~f & ~m &  c).sum())),
        ("Rules 1 + 2",            int(( f &  m & ~c).sum())),
        ("Rules 1 + 3",            int(( f & ~m &  c).sum())),
        ("Rules 2 + 3",            int((~f &  m &  c).sum())),
        ("All 3 fire",             int(( f &  m &  c).sum())),
        ("None fire",              int((~f & ~m & ~c).sum())),
    ]
    return pd.DataFrame(rows, columns=["combination", "count"])


def write_excel_report(
    summary_5y: pd.DataFrame,
    summary_10y: pd.DataFrame,
    detail_5y: pd.DataFrame,
    detail_10y: pd.DataFrame,
    output_dir: Path,
) -> None:
    detail_cols = ["date", "fold", "faber_fires", "macro_fires", "cape_fires",
                   "n_firing", "w_count", "spx_return", "baa_return", "baa_excess"]
    write_excel(output_dir / "combined_signals.xlsx", {
        "Summary 5y":   summary_5y.round(4),
        "Summary 10y":  summary_10y.round(4),
        "Detail 5y":    detail_5y[detail_cols].round(4),
        "Detail 10y":   detail_10y[detail_cols].round(4),
        "Overlap 5y":   _overlap_table(detail_5y),
        "Overlap 10y":  _overlap_table(detail_10y),
    })


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annual-data",  type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--monthly-data", type=Path, default=DEFAULT_MONTHLY_PATH)
    parser.add_argument("--output-dir",   type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    annual_df   = load_annual_data(args.annual_data)
    features    = make_features(annual_df)
    monthly_spx = load_monthly_spx(args.monthly_data)

    summaries: dict[str, pd.DataFrame] = {}
    details:   dict[str, pd.DataFrame] = {}

    for years in [5, 10]:
        print(f"Evaluating {years}y horizon...")
        fold_results = evaluate_all_folds(annual_df, features, monthly_spx, years)
        detail = to_detail_frame(fold_results, f"{years}y")
        summaries[f"{years}y"] = summarise(detail, years=years)
        details[f"{years}y"]   = detail

        # Print signal firing counts
        n = len(detail)
        for col, name in [("faber_fires","Faber"), ("macro_fires","Macro"), ("cape_fires","CAPE")]:
            print(f"  {name}: {detail[col].sum()}/{n} folds fired")

    pd.concat(details.values(), ignore_index=True).to_csv(
        args.output_dir / "combined_signals_detail.csv", index=False
    )

    pd.concat(
        [summaries["5y"].assign(horizon="5y"), summaries["10y"].assign(horizon="10y")],
        ignore_index=True,
    ).to_csv(args.output_dir / "combined_signals_summary.csv", index=False)

    write_excel_report(
        summaries["5y"], summaries["10y"],
        details["5y"], details["10y"],
        args.output_dir,
    )

    for horizon, summary in summaries.items():
        print(f"\n{'='*74}")
        print(f"RESULTS: {horizon}  |  alternative: BAA  |  3-rule ensemble")
        print("=" * 74)
        cols = ["strategy", "mean_baa_weight", "switch_count",
                "mean_excess", "ci_95", "p_boot", "net_excess_10bp",
                "info_ratio", "precision_beat_1pp"]
        print(summary[cols].to_string(index=False))

    print(f"\nOutputs written to: {args.output_dir}")


if __name__ == "__main__":
    main()
