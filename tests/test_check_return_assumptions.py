"""Check what the first version's return columns contain and that its results reproduce."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import check_return_assumptions as cra
from rule_data_utils import read_monthly_data


class ReturnAssumptionsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first = read_monthly_data(ROOT / "all_data.xlsx")

    def deflated(self, growth, years):
        """Turn an annual growth factor into a real return in percent."""
        inflation = (self.first["cpi"].shift(-12 * years) / self.first["cpi"]) ** (1 / years)
        return (growth / inflation - 1) * 100

    def test_old_stock_columns_leave_out_dividends(self):
        for years in (5, 10):
            price_only = (self.first["spx"].shift(-12 * years) / self.first["spx"]) ** (1 / years)
            old = self.first[f"spx_real_{years}y"].dropna()
            np.testing.assert_allclose(old, self.deflated(price_only, years).reindex(old.index), atol=1e-9)

    def test_old_bond_columns_are_the_starting_yield(self):
        for years in (5, 10):
            old = self.first[f"baa_real_{years}y"].dropna()
            starting_yield = self.deflated(1 + self.first["baa"] / 100, years)
            np.testing.assert_allclose(old, starting_yield.reindex(old.index), atol=1e-9)

    def test_first_version_results_reproduce(self):
        published = {5: (1.4259, 276, 630, 0.0360), 10: (0.8988, 82, 510, 0.0750)}
        for years, (mean, switches, folds, p_value) in published.items():
            fires = cra.rule_fires(self.first, years, cra.FIRST_WINNERS[years])
            found_mean, found_p = cra.score(fires, self.first, years)
            with self.subTest(years=years):
                self.assertEqual((int(fires.sum()), len(fires)), (switches, folds))
                self.assertAlmostEqual(found_mean, mean, places=4)
                self.assertAlmostEqual(found_p, p_value, delta=0.001)


if __name__ == "__main__":
    unittest.main()
