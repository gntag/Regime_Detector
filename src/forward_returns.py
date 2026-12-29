"""
Total returns of stocks and bonds, computed from the raw monthly series.

Stocks: price change plus one twelfth of the annual dividend.
Bonds : a fund with constant duration. Each month it earns yield / 12 and its
        price moves by -duration x yield change.

Left out: defaults, downgrades, convexity, trading costs and taxes.

These returns replace the precomputed *_real_* columns of all_data.xlsx, which
ignore dividends and bond price changes.
"""

from __future__ import annotations

import pandas as pd

# Duration of each bond fund in years
BONDS = {"baa": 7.0, "aaa": 7.0, "dgs10": 8.0, "dgs1": 1.0}


def monthly_total_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Nominal total return of each asset over the month that ends at each date."""
    # Dividends are reported later than prices, so the last known value is carried forward.
    dividend = df["dividend"].ffill()
    returns = {"spx": (df["spx"] + dividend.shift(1) / 12) / df["spx"].shift(1) - 1}
    for bond, duration in BONDS.items():
        bond_yield = df[bond] / 100
        returns[bond] = bond_yield.shift(1) / 12 - duration * bond_yield.diff()
    return pd.DataFrame(returns)


def total_wealth(df: pd.DataFrame) -> pd.DataFrame:
    """Value over time of $1 invested in each asset at the first date."""
    returns = monthly_total_returns(df)
    returns.iloc[0] = 0.0
    for asset, series in returns.items():
        if series.loc[: series.last_valid_index()].isna().any():
            raise ValueError(f"{asset} has a gap inside the data")
    return (1 + returns).cumprod()


def add_forward_returns(df: pd.DataFrame, horizons: tuple[int, ...] = (1, 5, 10)) -> pd.DataFrame:
    """Set {asset}_real_{years}y to the annualised real return over the next years, in percent."""
    wealth = total_wealth(df)
    columns = {}
    for years in horizons:
        inflation = df["cpi"].shift(-12 * years) / df["cpi"]
        growth = wealth.shift(-12 * years) / wealth
        for asset in wealth:
            columns[f"{asset}_real_{years}y"] = ((growth[asset] / inflation) ** (1 / years) - 1) * 100
    return df.assign(**columns)
