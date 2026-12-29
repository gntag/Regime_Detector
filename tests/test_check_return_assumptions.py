"""Check the return assumptions against the data file, hand values and published results."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import check_return_assumptions as cra
from monthly_rule_sweep import add_1y_forward_returns
from rule_data_utils import load_monthly_data


class ReturnAssumptionsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = add_1y_forward_returns(load_monthly_data(ROOT / "all_data.xlsx"))

    def test_shipped_stock_returns_leave_out_dividends(self):
        for years in (5, 10):
            shipped = self.data[f"spx_real_{years}y"].dropna()
            price_only = cra.stock_returns(self.data, years, dividend=0.0).reindex(shipped.index)
            np.testing.assert_allclose(shipped, price_only, atol=1e-9)

    def test_shipped_bond_returns_are_the_starting_yield(self):
        for years in (5, 10):
            shipped = self.data[f"baa_real_{years}y"].dropna()
            inflation = cra.annual_inflation(self.data, years)
            starting_yield = ((1 + self.data["baa"] / 100) / (1 + inflation) - 1) * 100
            np.testing.assert_allclose(shipped, starting_yield.reindex(shipped.index), atol=1e-9)

    def test_bond_fund_by_hand(self):
        dates = pd.date_range("2000-01-31", periods=14, freq="ME")
        flat = pd.DataFrame({"cpi": 100.0, "baa": 6.0}, index=dates)
        self.assertAlmostEqual(cra.bond_returns(flat, 1).iloc[0], (1.005**12 - 1) * 100, places=9)
        jump = flat.copy()
        jump.loc[dates[1]:, "baa"] = 8.0  # two points up in the first month, duration 7
        expected = (1 + 0.005 - 0.14) * (1 + 0.08 / 12) ** 11 - 1
        self.assertAlmostEqual(cra.bond_returns(jump, 1).iloc[0], expected * 100, places=9)

    def test_one_year_returns_subtract_inflation_like_the_sweep(self):
        dates = pd.date_range("2000-01-31", periods=13, freq="ME")
        data = pd.DataFrame({"cpi": 100.0, "baa": 6.0}, index=dates)
        data.loc[dates[-1], "cpi"] = 110.0
        self.assertAlmostEqual(cra.bond_returns(data, 1).iloc[0], (1.005**12 - 1 - 0.10) * 100, places=9)

    def test_decisions_reproduce_the_published_results(self):
        published = {1: (1.2742, 224, 726, 0.0425), 5: (1.4259, 276, 630, 0.0360), 10: (0.8988, 82, 510, 0.0750)}
        for years, (mean, switches, folds, p_value) in published.items():
            fires = cra.rule_fires(self.data, years, cra.HEADLINE_RULES[years])
            stocks, bonds = self.data[f"spx_real_{years}y"], self.data[f"baa_real_{years}y"]
            found_mean, found_p = cra.score(fires, stocks, bonds, block_size=12 * years)
            with self.subTest(years=years):
                self.assertEqual((int(fires.sum()), len(fires)), (switches, folds))
                self.assertAlmostEqual(found_mean, mean, places=4)
                self.assertAlmostEqual(found_p, p_value, delta=0.001)


if __name__ == "__main__":
    unittest.main()
