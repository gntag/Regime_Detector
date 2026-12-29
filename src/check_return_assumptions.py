"""
Re-score the headline rules under fuller return assumptions.

The 5y and 10y return columns in all_data.xlsx leave out two things:
  - stocks : dividends (price change only)
  - bonds  : price changes and defaults (the starting yield is earned every year)

This script keeps every switching decision unchanged and replaces the returns:
  stocks : add DIV_YIELD (2% a year), as the 1y sweep does
  bonds  : a fund with constant duration that earns yield / 12 each month and
           loses duration x yield change, as plot_returns.py does

Defaults, downgrades and wider trading spreads are still left out.

Run from the repository root:
    python src/check_return_assumptions.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from monthly_rule_sweep import (
    DEFAULT_MONTHLY_PATH,
    DIV_YIELD,
    DURATION,
    Condition,
    add_1y_forward_returns,
    condition_fires,
    make_monthly_features,
)
from multiple_testing import per_rule_bootstrap_pvalues
from rule_data_utils import MIN_TRAIN_OBS, load_monthly_data, walk_forward_folds

# The best rule of the monthly sweep at each horizon. All three switch to BAA bonds.
HEADLINE_RULES = {
    1: [Condition("slope_10y1y", "high", 0.70), Condition("slope_10y1y_minus_prev5avg", "high", 0.60)],
    5: [Condition("baa", "high", 0.60)],
    10: [Condition("lag1_unrate", "low", 0.20)],
}

# Periods in which BAA yields rose sharply.
STRESS_PERIODS = [("1979-08", "1980-03"), ("2008-05", "2008-11"), ("2021-07", "2022-10")]


def annual_inflation(df: pd.DataFrame, years: int) -> pd.Series:
    """Annualised CPI inflation over the next `years` years, as a decimal."""
    return (df["cpi"].shift(-12 * years) / df["cpi"]) ** (1 / years) - 1


def stock_returns(df: pd.DataFrame, years: int, dividend: float) -> pd.Series:
    """Annualised real stock return in percent, with a constant dividend yield."""
    price = (df["spx"].shift(-12 * years) / df["spx"]) ** (1 / years) - 1
    return ((1 + price + dividend) / (1 + annual_inflation(df, years)) - 1) * 100


def bond_wealth(df: pd.DataFrame) -> pd.Series:
    """Value of $1 in a BAA fund with constant duration, before inflation."""
    bond_yield = df["baa"] / 100
    monthly = bond_yield.shift(1) / 12 - DURATION["baa"] * bond_yield.diff()
    return (1 + monthly.fillna(0.0)).cumprod()


def bond_returns(df: pd.DataFrame, years: int) -> pd.Series:
    """Annualised real return in percent of the BAA fund over the next `years` years."""
    wealth = bond_wealth(df)
    nominal = (wealth.shift(-12 * years) / wealth) ** (1 / years) - 1
    if years == 1:  # the 1y sweep subtracts inflation instead of dividing by it
        return (nominal - annual_inflation(df, years)) * 100
    return ((1 + nominal) / (1 + annual_inflation(df, years)) - 1) * 100


def rule_fires(df: pd.DataFrame, years: int, conditions: list[Condition]) -> pd.Series:
    """Walk-forward switching decisions, with the folds used by the monthly sweep."""
    columns = [f"{asset}_real_{years}y" for asset in ("spx", "baa", "aaa", "dgs10", "dgs1")]
    index = df[columns].dropna().index
    label_end = pd.Series(index + pd.DateOffset(months=12 * years), index=index)
    features = make_monthly_features(df).reindex(index)
    decisions = {}
    for train, test, _ in walk_forward_folds(index, label_end, MIN_TRAIN_OBS):
        today = features.iloc[test[0]]
        decisions[index[test[0]]] = all(
            condition_fires(c, features[c.feature].iloc[train], today[c.feature]) for c in conditions
        )
    return pd.Series(decisions)


def score(fires: pd.Series, stocks: pd.Series, bonds: pd.Series, block_size: int) -> tuple[float, float]:
    """Mean excess over always holding stocks, and its bootstrap p-value."""
    excess = np.where(fires, (bonds - stocks).reindex(fires.index), 0.0)
    p_value = per_rule_bootstrap_pvalues(excess[None, :], block_size=block_size)[0]
    return float(excess.mean()), float(p_value)


def main() -> None:
    df = add_1y_forward_returns(load_monthly_data(DEFAULT_MONTHLY_PATH))
    print("Mean excess over stocks in pp/yr (bootstrap p-value before multiple-testing correction)")
    print(f"{'horizon':<9}{'as published':>16}{'+ dividends':>16}{'+ bond prices':>16}{'+ both':>16}")
    for years, conditions in HEADLINE_RULES.items():
        fires = rule_fires(df, years, conditions)
        stocks, bonds = df[f"spx_real_{years}y"], df[f"baa_real_{years}y"]
        # The 1y stock return already contains the 2% dividend.
        with_dividends = stocks if years == 1 else stock_returns(df, years, DIV_YIELD)
        with_prices = bond_returns(df, years)
        cells = []
        for pair in ((stocks, bonds), (with_dividends, bonds), (stocks, with_prices), (with_dividends, with_prices)):
            mean, p_value = score(fires, *pair, block_size=12 * years)
            cells.append(f"{mean:+.2f} ({p_value:.3f})")
        print(f"{f'{years}y':<9}" + "".join(f"{cell:>16}" for cell in cells))

    print("\nBAA fund in periods of rising yields, nominal return including interest")
    wealth = bond_wealth(df)
    for start, end in STRESS_PERIODS:
        change = wealth[end].iloc[0] / wealth[start].iloc[0] - 1
        print(f"{start} to {end}: yield {df['baa'][start].iloc[0]:.2f}% to {df['baa'][end].iloc[0]:.2f}%, "
              f"return {change:+.1%}")


if __name__ == "__main__":
    main()
