"""
Show what the first published version of this project left out.

The *_real_5y and *_real_10y columns in all_data.xlsx were used until December
2026. They leave out dividends for stocks, and price changes and defaults for
bonds (the starting yield is earned every year). forward_returns.py replaces them.

This script takes the winning rules of the first version, keeps every switching
decision and compares the two sets of returns. It also shows what the bond fund
lost in three periods of rising yields.

Run from the repository root:
    python src/check_return_assumptions.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from forward_returns import add_forward_returns, total_wealth
from monthly_rule_sweep import DEFAULT_MONTHLY_PATH, Condition, condition_fires, make_monthly_features
from multiple_testing import per_rule_bootstrap_pvalues
from rule_data_utils import MIN_TRAIN_OBS, label_ends, read_monthly_data, walk_forward_folds

# The best 5y and 10y rules of the first version. Both switch to BAA bonds.
FIRST_WINNERS = {
    5: Condition("baa", "high", 0.60),
    10: Condition("lag1_unrate", "low", 0.20),
}

# Periods in which BAA yields rose sharply
STRESS_PERIODS = [("1979-08", "1980-03"), ("2008-05", "2008-11"), ("2021-07", "2022-10")]


def rule_fires(df: pd.DataFrame, years: int, condition: Condition) -> pd.Series:
    """Walk-forward switching decisions, with the folds used by the monthly sweep."""
    columns = [f"{asset}_real_{years}y" for asset in ("spx", "baa", "aaa", "dgs10", "dgs1")]
    index = df[columns].dropna().index
    feature = make_monthly_features(df)[condition.feature].reindex(index)
    decisions = {
        index[test[0]]: condition_fires(condition, feature.iloc[train], feature.iloc[test[0]])
        for train, test, _ in walk_forward_folds(index, label_ends(index, years), MIN_TRAIN_OBS)
    }
    return pd.Series(decisions)


def score(fires: pd.Series, df: pd.DataFrame, years: int) -> tuple[float, float]:
    """Mean excess of the rule over always holding stocks, and its bootstrap p-value."""
    bond_minus_stock = df[f"baa_real_{years}y"] - df[f"spx_real_{years}y"]
    excess = np.where(fires, bond_minus_stock.reindex(fires.index), 0.0)
    p_value = per_rule_bootstrap_pvalues(excess[None, :], block_size=12 * years)[0]
    return float(excess.mean()), float(p_value)


def main() -> None:
    first = read_monthly_data(DEFAULT_MONTHLY_PATH)
    corrected = add_forward_returns(first)
    print("Winning rules of the first version, mean excess over stocks in pp/yr (raw bootstrap p-value)")
    print(f"{'rule':<32}{'switches':>9}{'first version':>16}{'total returns':>16}")
    for years, condition in FIRST_WINNERS.items():
        fires = rule_fires(corrected, years, condition)
        cells = [f"{mean:+.2f} ({p:.3f})" for mean, p in (score(fires, df, years) for df in (first, corrected))]
        name = f"{years}y: {condition.name}"
        print(f"{name:<32}{fires.sum():>9}{cells[0]:>16}{cells[1]:>16}")

    print("\nBAA fund in periods of rising yields, nominal return including interest")
    wealth = total_wealth(first)["baa"]
    for start, end in STRESS_PERIODS:
        change = wealth[end].iloc[0] / wealth[start].iloc[0] - 1
        print(f"{start} to {end}: yield {first['baa'][start].iloc[0]:.2f}% to "
              f"{first['baa'][end].iloc[0]:.2f}%, return {change:+.1%}")


if __name__ == "__main__":
    main()
