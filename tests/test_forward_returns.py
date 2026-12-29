"""Check the total returns by hand and against the raw columns of the data file."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forward_returns import BONDS, add_forward_returns, monthly_total_returns
from rule_data_utils import label_ends, load_monthly_data, read_monthly_data


def constant_market(months):
    """A market in which nothing changes: price 100, dividend 3 a year, yields 6%."""
    dates = pd.date_range("2000-01-31", periods=months, freq="ME")
    return pd.DataFrame({"spx": 100.0, "dividend": 3.0, "cpi": 100.0, **dict.fromkeys(BONDS, 6.0)}, index=dates)


class ForwardReturnsTest(unittest.TestCase):
    def test_constant_market_earns_only_income(self):
        result = add_forward_returns(constant_market(61), horizons=(1, 5))
        for years in (1, 5):
            self.assertAlmostEqual(result[f"spx_real_{years}y"].iloc[0], (1.0025**12 - 1) * 100)
            self.assertAlmostEqual(result[f"baa_real_{years}y"].iloc[0], (1.005**12 - 1) * 100)

    def test_stock_return_adds_the_dividend_to_the_price_change(self):
        market = constant_market(3)
        market.iloc[1, market.columns.get_loc("spx")] = 110.0
        returns = monthly_total_returns(market)["spx"]
        self.assertAlmostEqual(returns.iloc[1], 0.10 + 0.0025)
        self.assertAlmostEqual(returns.iloc[2], -10 / 110 + 3 / 12 / 110)

    def test_bond_price_falls_when_the_yield_rises(self):
        market = constant_market(2)
        market.loc[market.index[1], list(BONDS)] = 8.0
        returns = monthly_total_returns(market).iloc[1]
        for bond, duration in BONDS.items():
            self.assertAlmostEqual(returns[bond], 0.005 - duration * 0.02)

    def test_inflation_is_divided_out(self):
        market = constant_market(13)
        market.iloc[-1, market.columns.get_loc("cpi")] = 110.0
        result = add_forward_returns(market, horizons=(1,))
        self.assertAlmostEqual(result["baa_real_1y"].iloc[0], (1.005**12 / 1.10 - 1) * 100)

    def test_gap_inside_the_data_is_an_error(self):
        for column in ("spx", "baa"):
            market = constant_market(20)
            market.iloc[5, market.columns.get_loc(column)] = np.nan
            with self.subTest(column=column), self.assertRaises(ValueError):
                add_forward_returns(market, horizons=(1,))

    def test_label_ends_fall_on_month_ends(self):
        ends = label_ends(pd.DatetimeIndex(["1999-02-28", "2000-02-29", "2001-12-31"]), 1)
        self.assertEqual([str(day.date()) for day in ends], ["2000-02-29", "2001-02-28", "2002-12-31"])

    def test_loaded_data_replaces_the_old_columns(self):
        raw = read_monthly_data(ROOT / "all_data.xlsx")
        loaded = load_monthly_data(ROOT / "all_data.xlsx")
        for years, rows in ((1, 758), (5, 710), (10, 650)):
            for asset in ("spx", *BONDS):
                self.assertEqual(loaded[f"{asset}_real_{years}y"].notna().sum(), rows)
        # Dividends can only add to the price return that the file holds.
        gap = (loaded["spx_real_10y"] - raw["spx_real_10y"]).dropna()
        self.assertGreater(gap.min(), 1.0)
        self.assertLess(gap.max(), 6.0)
        dividend_yield = (raw["dividend"] / raw["spx"]).dropna()
        self.assertTrue(dividend_yield.between(0.01, 0.07).all())


if __name__ == "__main__":
    unittest.main()
